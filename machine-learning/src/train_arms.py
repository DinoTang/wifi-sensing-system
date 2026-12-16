"""Train the shoulder-relative regressor using synchronized, visible landmarks."""

import numpy as np
import torch
from torch.nn import functional as F

from arm_pose import ARMS, BANDS, OFFSET_SCALE, SHOULDERS, ArmRefiner, arm_features, arm_network

ARM_EPOCHS = 34


def fit_arms(rounds):
    mask = np.concatenate([g["mask"] for g in rounds])
    poses = np.concatenate([g["poses"] for g in rounds])
    features = arm_features(np.concatenate([g["amplitudes"] for g in rounds]))
    labeled = features[mask.any(1)]
    if not len(labeled):
        raise ValueError("No synchronized poses for arm supervision")
    center = labeled.mean(0)
    scale = labeled.std(0).clip(.002, None)
    inputs = torch.from_numpy(((features - center) / scale).astype(np.float32).clip(-5, 5))
    offsets = poses[:, ARMS] - poses[:, SHOULDERS]
    target = torch.from_numpy(np.nan_to_num(offsets).astype(np.float32))
    visible = torch.from_numpy(mask[:, ARMS] & mask[:, SHOULDERS])
    torso = [11, 12, 23, 24]
    body = torch.from_numpy(np.nan_to_num(poses[:, torso]).mean(1).astype(np.float32))
    body_visible = torch.from_numpy(mask[:, torso].all(1))
    chosen = torch.where(visible[:, 2:4].any(1))[0]
    if not len(chosen):
        raise ValueError("No synchronized visible shoulder and wrist pairs")
    wrist_y = target[:, 2:4, 1]
    raised = wrist_y < -.015
    bilateral = torch.where(raised.all(1) & visible[:, 2:4].all(1))[0]
    importance = torch.tensor([1., 1., 2., 2., .15, .15, .15, .15, .15, .15])
    refiner = ArmRefiner()
    refiner.center.copy_(torch.from_numpy(center))
    refiner.scale.copy_(torch.from_numpy(scale))

    # Average two seeds for each regime. The first prioritizes precision on
    # ordinary motion, the other keeps the few true bilateral raises represented.
    for head, (seed, repeats, positive_weight) in enumerate(
        [(42, 1, 1.5), (43, 1, 1.5), (42, 5, 3.), (43, 5, 3.)]
    ):
        torch.manual_seed(seed)
        net = arm_network()
        indices = torch.cat((chosen, bilateral.repeat(repeats)))
        optimizer = torch.optim.AdamW(net.parameters(), lr=.0018)
        for epoch in range(ARM_EPOCHS):
            for idx in indices[torch.randperm(len(indices))].split(64):
                x = inputs[idx]
                x = x + .28 * torch.randn_like(x)
                x[:, :BANDS] += .5 * torch.randn(len(x), BANDS)
                x = F.dropout(x, p=.25)
                output = net(x + .13 * torch.randn_like(x)) * OFFSET_SCALE
                prediction = output[:, :20].reshape(-1, 10, 2)
                valid = visible[idx]
                distance = F.smooth_l1_loss(prediction, target[idx], beta=.04, reduction="none")
                loss = 5 * (distance.mean(-1) * valid * importance).mean()
                sides = valid[:, 2:4] & (wrist_y[idx].abs() >= .015)
                weights = 1 + (positive_weight - 1) * raised[idx]
                lift = F.binary_cross_entropy_with_logits(
                    -17 * prediction[:, 2:4, 1], raised[idx].float(), reduction="none",
                )
                loss += .15 * (weights * sides * lift).mean()
                torso_loss = F.smooth_l1_loss(output[:, 20:] + .5, body[idx], beta=.04, reduction="none")
                loss += (torso_loss * body_visible[idx, None]).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            if epoch == int(ARM_EPOCHS * .75):
                optimizer.param_groups[0]["lr"] *= .35
        refiner.heads[head] = net
    return refiner.eval()
