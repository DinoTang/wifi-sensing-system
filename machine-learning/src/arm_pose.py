"""Estimate arm offsets from the current VHT20 window at several time scales."""

import numpy as np
import torch
from torch import nn

try:
    from .presence import active_link_amplitudes
except ImportError:
    from presence import active_link_amplitudes


ARM_FORMAT = "shoulder_offsets_v1"
ARMS = tuple(range(13, 23))  # elbows, wrists, pinkies, index fingers and thumbs
SHOULDERS = (11, 12) * 5
BANDS = 4 * 13
FEATURES = 8 * BANDS
OFFSET_SCALE = .16


def arm_features(windows: np.ndarray) -> np.ndarray:
    """Retain relative link strengths while cancelling common per-packet gain."""
    links = active_link_amplitudes(windows)
    rms = np.sqrt((links * links).mean((2, 3), keepdims=True))
    links = links / np.maximum(rms, 1.)
    bands = links.reshape(len(links), 20, 4, 13, 4).mean(-1).reshape(len(links), 20, BANDS)
    recent = bands[:, -2:].mean(1)
    middle = bands[:, -6:-2].mean(1)
    earlier = bands[:, -12:-6].mean(1)
    start = bands[:, :8].mean(1)
    return np.column_stack((
        recent, recent - middle, middle - earlier, earlier - start,
        bands.std(1), bands[:, -4:].std(1), bands[:, -8:].std(1), bands[:, -1] - bands[:, -2],
    ))


def arm_network():
    # The last two training outputs predict torso position to help distinguish
    # whole-body travel from movement of the hands relative to the shoulders.
    return nn.Sequential(
        nn.Linear(FEATURES, 160), nn.LayerNorm(160), nn.SiLU(), nn.Dropout(.22),
        nn.Linear(160, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 22),
    )


class ArmRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(FEATURES))
        self.register_buffer("scale", torch.ones(FEATURES))
        self.heads = nn.ModuleList(arm_network() for _ in range(4))

    def forward(self, features, pose):
        features = ((features - self.center) / self.scale).clamp(-5, 5)
        estimates = torch.stack([head(features)[:, :20] for head in self.heads])
        offsets = estimates.mean(0).reshape(-1, 10, 2) * OFFSET_SCALE
        anchors = pose[:, SHOULDERS]
        base = pose[:, ARMS] - anchors
        # When the temporal network clearly separates the two wrist heights,
        # retain more of that asymmetry. Use a continuous blend on the entire arm.
        separation = (base[:, 2, 1] - base[:, 3, 1]).abs()
        weight = .2 + .4 * ((separation - .1) / .15).clamp(0., 1.)
        result = pose.clone()
        result[:, ARMS] = (anchors + torch.lerp(offsets, base, weight[:, None, None])).clamp(0., 1.)
        return result
