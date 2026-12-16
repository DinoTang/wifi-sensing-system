"""Regression tests for the recorder boundary and frontend event contract."""

import asyncio
from dataclasses import replace
from hashlib import sha256
import gzip
import json
import sys
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend.app import create_app
from backend import intel_capture
from backend.intel_capture import IntelCaptureSettings
from backend.model import DEFAULT_CHECKPOINT, DEFAULT_NORMALIZER, load_model
from backend.report import SessionMetrics, TIMING_SAMPLE_LIMIT
from backend.session import MOTION_STD_THRESHOLD, Session, Settings, Subscriber, Window, sustained_motion
from backend.source import CaptureError, CaptureReader, ROOT
from parse_intel_csi import convert_session

CAPTURES = ROOT / "hardware" / "csi_extracted" / "labeled"
EMPTY = CAPTURES / "empty_01_20261025-052422_4eki"
WALKING = CAPTURES / "walking_01_20261025-053626_PiI7"
SMN = ROOT / "signal-processing" / "SMN-20261105T143709Z-1-001" / "SMN" / "csi-data-lan3"
SMN_WALKING = SMN / "video-sessions" / "P01_trial03_20261105-112653_fKOx" / "walking" / "csi"
SMN_STANDING = SMN / "labeled" / "test_2026110511304425340_20261105-113047_skHz"


def receive_until(socket, condition, limit=100):
    for _ in range(limit):
        message = socket.receive_json()
        if condition(message):
            return message
        if message.get("status") in {"ended", "stopped", "source_error", "model_error"}:
            pytest.fail(f"Session ended before the expected event: {message}")
    pytest.fail("Expected WebSocket event was not received")


def wait_for_status(client, state):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        status = client.get("/api/status").json()
        if status["status"] == state:
            return status
        time.sleep(0.02)
    pytest.fail(f"Did not reach {state}: {status}")


@pytest.fixture(scope="module")
def model():
    return load_model(DEFAULT_CHECKPOINT, DEFAULT_NORMALIZER)


@pytest.mark.parametrize("capture", [EMPTY, WALKING], ids=["empty", "walking"])
def test_real_replay_matches_offline_parser_and_model(capture, model, monkeypatch):
    monkeypatch.setattr("backend.session.load_model", lambda *_: model)
    parsed, _ = convert_session(capture, "vht", include_test=True)
    indices = {frame["ts"] // 1_000_000: i for i, (_, frame, _) in enumerate(parsed["kept"])}

    with TestClient(create_app(Settings(capture, "replay", speed=8))) as client:
        assert "WebSocket" in client.get("/").text
        assert "Dashboard CSI" in client.get("/dashboard/").text
        assert "javascript" in client.get("/dashboard/dashboard.js").headers["content-type"]
        assert client.get("/api/session/report").status_code == 404
        with client.websocket_connect("/ws") as socket:
            assert socket.receive_json()["status"] == "idle"
            assert client.post("/api/session/start", params={"duration_s": 30}).status_code == 422
            response = client.post("/api/session/start")
            assert response.status_code == 202
            assert client.post("/api/session/start").status_code == 409
            chart = None

            def matches_chart(item):
                nonlocal chart
                if item["type"] == "chart":
                    chart = item
                return (item["type"] == "pose" and not item.get("presence_pending") and chart is not None
                        and item["timestamp_ms"] == chart["timestamp_ms"])

            pose = receive_until(socket, matches_chart)
            assert len(chart["points"]) == 20
            assert chart["quantity"] == "mean_raw_csi_amplitude"
            assert pose["session_id"] == response.json()["session_id"]
            assert pose["source"] == "replay"
            assert pose["server_sent_ms"] > pose["timestamp_ms"]
            end = indices[pose["timestamp_ms"]] + 1
            window = np.asarray([
                [float(f"{(real * real + imag * imag) ** 0.5:.4f}") for real, imag in points]
                for _, _, points in parsed["kept"][end - 20:end]
            ], dtype=np.float16).astype(np.float32)
            offline = model.predict_window(window, timestamp=pose["timestamp_ms"])
            assert pose["person_present"] == offline["person_present"]
            assert pose["person_present"] == (capture == WALKING)
            assert pose["pose_reason"] == offline["pose_reason"]
            assert pose["presence_probability"] == offline["presence_probability"]
            assert pose["confidence_method"] == "csi_supported_motion_score"
            assert pose["pose_calibration"] == offline["pose_calibration"]
            assert pose["keypoints"] == [
                {key: value for key, value in joint.items() if key != "confidence"}
                for joint in offline["keypoints"]
            ]
            motion = float(window.std(axis=0).mean())
            assert pose["motion"] == {
                "score": round(motion, 3), "level": "high" if motion >= MOTION_STD_THRESHOLD else "low",
            }
            with client.websocket_connect("/ws") as reconnected:
                receive_until(reconnected, lambda item: item["type"] == "status" and item["status"] == "ready")
                assert receive_until(reconnected, lambda item: item["type"] == "pose")["session_id"] == pose["session_id"]
            assert client.post("/api/session/stop", params={"session_id": "previous-session"}).status_code == 409
            client.post("/api/session/stop", params={"session_id": pose["session_id"]}).raise_for_status()
            stopped = receive_until(socket, lambda item: item.get("status") == "stopped")
            assert stopped["person_present"] is None and stopped["keypoints"] == []
            report = client.get("/api/session/report").json()
            assert report["session_id"] == pose["session_id"] and report["status"] == "stopped"
            assert report["finished_ms"] >= report["started_ms"]
            assert report["model"]["artifact_sha256"]["checkpoint"] == sha256(DEFAULT_CHECKPOINT.read_bytes()).hexdigest()
            counts = report["counts"]
            assert counts["predictions"] == (
                counts["present_predictions"] + counts["empty_predictions"] + counts["confirming_predictions"]
            )
            assert counts["present_predictions"] == counts["pose_predictions"] + counts["pose_suppressed"]
            assert report["timing_ms"]["backend"]["samples"] == counts["predictions"]
            assert report["configuration"]["presence_threshold"] == model.presence_threshold
            trace = report["presence_trace"]
            assert len(trace) == counts["predictions"]
            assert sum(row["joints"] == 33 for row in trace) == counts["pose_predictions"]
            assert all(row["joints"] == 0 for row in trace if row["decision"] != "present")
            assert report["websocket"]["sent"] >= 3
            with client.websocket_connect("/ws") as reconnected:
                assert reconnected.receive_json()["status"] == "stopped"


@pytest.mark.parametrize("capture,minimum_positions,maximum_positions,zero_fill", [
    (SMN_WALKING, 250, 610, False),
    (SMN_STANDING, 0, 65, False),
    (SMN_WALKING, 250, 610, True),
], ids=["walking", "standing", "walking-zero-fill"])
def test_default_pose_varies_with_real_csi(capture, minimum_positions, maximum_positions, zero_fill, model):
    session = Session(Settings(capture, "replay"))
    hips = []
    with CaptureReader(capture, live=False) as reader:
        while (record := reader.read()) is not None:
            window = session.ingest(record, 0)
            if window is None:
                continue
            if zero_fill:
                window.amplitudes[:, model.pose_reference_tones] = 0
            prediction = model.predict_window(window.amplitudes)
            if prediction["person_present"] and prediction["pose_reason"] is None:
                assert len(prediction["keypoints"]) == 33
                hips.append(sum(prediction["keypoints"][index]["x_pixel"] for index in (23, 24)) / 2)
    assert model.version == "smn-csiposenet-1.7"
    assert len(hips) >= 160
    spread = np.percentile(hips, 95) - np.percentile(hips, 5)
    assert minimum_positions <= spread <= maximum_positions


@pytest.mark.parametrize("folder,allow_both", [
    (ROOT / "signal-processing/csi-data/labeled/test_202611030258593111_20261103-025903_6TUB", False),
    (SMN_WALKING.parent.parent / "mixed/csi", True),
], ids=["walking-with-arm-errors", "mixed-with-real-raises"])
def test_wrist_offsets_after_presence_filter(folder, allow_both, model, tmp_path):
    if allow_both:
        # The tracked mixed capture lacks its log. Pair it with the original
        # packet metadata (MACs removed), without changing the source folder.
        raw = (folder / "raw.csi").read_bytes()
        assert sha256(raw).hexdigest() == "029181e3d0e78c3b94bb87ea1df88f0a98a3a3c58766bba9bb9b93902690657e"
        (tmp_path / "raw.csi").write_bytes(raw)
        metadata = ROOT / "backend/fixtures/lan3-mixed.log.gz"
        (tmp_path / "recorder.log").write_bytes(gzip.decompress(metadata.read_bytes()))
        folder = tmp_path

    async def run():
        stream = Session(Settings(folder, "live"))
        stream.metrics = SessionMetrics()
        with CaptureReader(folder, live=True, skip_existing=False) as reader:
            while (record := reader.read()) is not None:
                window = stream.ingest(record, 0.)
                if window is None:
                    continue
                await stream.predict(model, window)
                event = stream.latest["pose"]
                trace = stream.metrics.presence_trace[-1]
                assert trace["timestamp_ms"] == event["timestamp_ms"] == stream.latest["chart"]["timestamp_ms"]
                if event["keypoints"]:
                    joints = event["keypoints"]
                    assert len(joints) == 33
                    assert trace["wrist_lift_norm"] == pytest.approx(
                        [joints[i]["y_norm"] - joints[i + 4]["y_norm"] for i in (11, 12)], abs=1e-5)
                else:
                    assert trace["wrist_lift_norm"] is None
        trace = stream.metrics.presence_trace
        offsets = {p["timestamp_ms"]: p["wrist_lift_norm"] for p in trace if p["wrist_lift_norm"]}
        assert len(offsets) >= 160 and any(p["motion_recovered"] for p in trace)
        assert sum(max(pair) < 0 for pair in offsets.values()) >= 60
        if allow_both:
            assert sum(min(pair) > .015 for pair in offsets.values()) >= 25
        else:
            # Three observed false raises in the original capture. Check that
            # all three still have estimates, not just that the pose disappeared.
            assert {1793692802584, 1793692824345, 1793692824445} <= offsets.keys()
            assert all(min(pair) <= 0 for pair in offsets.values())

    asyncio.run(run())


def test_recovery_rejects_isolated_bursts_and_gain_changes():
    rng = np.random.default_rng(4)
    active = rng.uniform(25, 200, (20, 224)).astype(np.float32)
    quiet = np.tile(active[0], (20, 1))
    assert sustained_motion(active)
    assert not sustained_motion(quiet * np.linspace(.3, 3, 20)[:, None])
    for start in range(0, 20, 5):
        short = quiet.copy()
        short[start:start+5] = active[start:start+5]
        assert not sustained_motion(short)


def test_recovery_uses_only_fresh_motion_and_expires_after_a_long_gap(tmp_path):
    async def run():
        active = np.random.default_rng(9).uniform(20, 200, (20, 224)).astype(np.float32)
        joints = [{"id": i, "x_norm": .4, "y_norm": .6} for i in range(33)]
        for gap, prob, moving, expected in [
            (600, .99, True, True), (1600, .99, True, False),
            (600, .8, True, False), (600, .99, False, False), (600, .1, True, False),
        ]:
            session = Session(Settings(tmp_path, "live"))
            session.set_state("ready")
            session.person_present = True
            session.presence_timestamp = 10000
            session.invalidate_window("insufficient_data", "CSI_GAP")
            assert session.person_present is None and "pose" not in session.latest
            model = SimpleNamespace(predict_window=lambda x, timestamp: {
                "status": "success", "person_present": prob >= .65, "presence_probability": prob,
                "coordinate_system": {}, "confidence_method": "test", "keypoints": joints,
            })
            times = tuple(10000 + gap + 100 * i for i in range(20))
            now = time.perf_counter()
            window = Window(session.generation, times, active if moving else np.ones_like(active),
                            (15.,) * 20, now, now, 0.)
            await session.predict(model, window)
            assert session.latest["pose"]["person_present"] is expected
            assert bool(session.latest["pose"]["keypoints"]) is expected
            assert session.recovery_from_ms is None

    asyncio.run(run())


def test_recorder_clock_resumes_on_reconnect_and_stops(tmp_path, monkeypatch):
    session = Session(Settings(tmp_path, "live"))
    session.capture_started_monotonic = 100.
    session.capture_started_ms = 123456789
    session.set_state("warming_up")
    monkeypatch.setattr("backend.session.time.monotonic", lambda: 115.)
    subscriber = session.subscribe()
    assert subscriber.pending["status"]["capture"]["elapsed_ms"] == 15000
    session.capture_stopped_monotonic = 110.
    assert session.status()["capture"]["elapsed_ms"] == 10000


def test_partial_binary_and_log_then_verify_pairing(tmp_path):
    original = (EMPTY / "raw.csi").read_bytes()
    log = (EMPTY / "recorder.log").read_bytes()
    first_end = 4 + int.from_bytes(original[:4], "big")
    log_end = log.index(b"\n", log.index(b"rate_bw(")) + 1
    raw_path, log_path = tmp_path / "raw.csi", tmp_path / "recorder.log"
    raw_path.touch()
    log_path.touch()
    with CaptureReader(tmp_path, live=True) as reader:
        with raw_path.open("ab") as raw, log_path.open("ab") as metadata:
            raw.write(original[:first_end - 1])
            raw.flush()
            metadata.write(log[:log_end - 1])
            metadata.flush()
            assert reader.read() is None
            raw.write(original[first_end - 1:first_end])
            raw.flush()
            assert reader.read() is None
            metadata.write(log[log_end - 1:log_end])
            metadata.flush()
            record = reader.read()
            assert record is not None and record.sequence == 130 and not record.backlog
            assert reader.read() is None
            raw.write(original[:first_end])
            raw.flush()
            second_end = log.index(b"\n", log.index(b"rate_bw(", log_end)) + 1
            metadata.write(log[log_end:second_end])
            metadata.flush()
            with pytest.raises(CaptureError, match="disagree"):
                reader.read()


def test_live_app_times_out_recovers_and_stops(tmp_path, monkeypatch, model):
    monkeypatch.setattr("backend.session.load_model", lambda *_: model)
    raw_path, log_path = tmp_path / "raw.csi", tmp_path / "recorder.log"
    raw_path.touch()
    log_path.touch()
    app = create_app(Settings(tmp_path, "live", timeout=0.8))
    with TestClient(app) as client:
        assert client.post("/api/session/start").status_code == 202
        wait_for_status(client, "disconnected")
        with client.websocket_connect("/ws") as socket:
            assert socket.receive_json()["status"] == "disconnected"
            with CaptureReader(WALKING, live=False) as reader:
                for _ in range(100):
                    reader.read()
                raw_end, log_end = reader.raw.tell(), reader.log.tell()
            with raw_path.open("ab") as raw, log_path.open("ab") as log:
                raw.write((WALKING / "raw.csi").read_bytes()[:raw_end])
                log.write((WALKING / "recorder.log").read_bytes()[:log_end])
            wait_for_status(client, "ready")
            pose = receive_until(socket, lambda item: item["type"] == "pose")
            assert pose["source"] == "live" and pose["timing_ms"]["backend"] >= 0
            disconnected = wait_for_status(client, "disconnected")
            assert disconnected["reason"] == "CSI_TIMEOUT"
            assert disconnected["person_present"] is None and disconnected["keypoints"] == []
            assert disconnected["counts"]["accepted"] > 20
            assert client.post("/api/session/stop").json()["status"] == "stopped"
            report = client.get("/api/session/report").json()
            assert report["source"] == "live" and report["status"] == "stopped"
            assert report["counts"]["dropped_windows"] > 0
            assert report["finished_ms"] is not None
            assert "CSI_TIMEOUT" in {transition["reason"] for transition in report["transitions"]}


def test_live_signal_continues_before_and_without_pose(tmp_path, monkeypatch, model):
    def fail(*args, **kwargs):
        raise RuntimeError("Injected model failure")

    monkeypatch.setattr("backend.session.load_model", lambda *_: model)
    monkeypatch.setattr(model, "predict_window", fail)
    raw_path, log_path = tmp_path / "raw.csi", tmp_path / "recorder.log"
    raw_path.touch()
    log_path.touch()
    raw, log = (WALKING / "raw.csi").read_bytes(), (WALKING / "recorder.log").read_bytes()
    probe = Session(Settings(WALKING, "replay"))
    first = None
    with CaptureReader(WALKING, live=False) as reader:
        while (record := reader.read()) is not None:
            if record.compatible and first is None:
                first = record
                raw_start, log_start = reader.raw.tell(), reader.log.tell()
            if (window := probe.ingest(record, 0)) is not None:
                break
        assert first is not None and window is not None
        raw_middle, log_middle = reader.raw.tell(), reader.log.tell()

    async def run():
        session = Session(Settings(tmp_path, "live"))
        subscriber = session.subscribe(include_signal=True)

        async def receive(condition):
            for _ in range(100):
                event = await asyncio.wait_for(subscriber.get(), timeout=2)
                if condition(event):
                    return event
            pytest.fail("Expected CSI event was not received")

        try:
            assert await session.start()
            await receive(lambda item: item.get("status") == "warming_up")
            raw_path.write_bytes(raw[:raw_start])
            log_path.write_bytes(log[:log_start])
            signal = await receive(lambda item: item["type"] == "signal")
            assert signal["session_id"] == session.session_id and signal["source"] == "live"
            assert signal["points"] == [{"timestamp_ms": first.timestamp_ns // 1_000_000,
                                         "value": round(float(first.amplitude().mean()), 4)}]
            assert session.status()["counts"]["predictions"] == 0

            for path, data in ((raw_path, raw[raw_start:raw_middle]), (log_path, log[log_start:log_middle])):
                with path.open("ab") as handle:
                    handle.write(data)
            failed = await receive(lambda item: item.get("reason") == "MODEL_INFERENCE_FAILED")
            assert failed["person_present"] is None and not failed["keypoints"]
            for path, data in ((raw_path, raw[raw_middle:]), (log_path, log[log_middle:])):
                with path.open("ab") as handle:
                    handle.write(data)
            await receive(lambda item: item["type"] == "signal" and item["timestamp_ms"] > window.timestamps[-1])
        finally:
            await session.stop()

    asyncio.run(run())


@pytest.fixture
def automatic_capture(tmp_path, monkeypatch):
    iax = tmp_path / "iax"
    recorder = iax / "csi" / "iaxcsi" / "cpp" / "iaxcsi"
    activation = iax / "tools" / "iaxcsi-activate.sh"
    for path in (recorder, activation):
        path.parent.mkdir(parents=True)
        path.touch(mode=0o700)

    async def prepare(capture, log, script):
        assert script == activation

    monkeypatch.setattr(intel_capture, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(intel_capture, "shutil", SimpleNamespace(which=lambda name: name))
    monkeypatch.setattr(intel_capture.IntelCapture, "prepare", prepare)
    return Settings(tmp_path / "captures", "live", intel_capture=IntelCaptureSettings(iax))


def test_automatic_capture_start_stop_and_restart(automatic_capture, monkeypatch, model):
    monkeypatch.setattr("backend.session.load_model", lambda *_: model)
    spawn = intel_capture.spawn
    children = []
    recorder_durations = []
    ping_deadlines = []
    # Write a real Intel fixture before the reader opens, just as a fast recorder can.
    recorder_script = """
from pathlib import Path
import sys
import time

raw, fixture = map(Path, sys.argv[1:])
raw.write_bytes((fixture / 'raw.csi').read_bytes())
sys.stdout.buffer.write((fixture / 'recorder.log').read_bytes())
sys.stdout.buffer.flush()
ready = raw.with_name('writer-ready')
ready.touch()
while not raw.with_name('writer-finished').exists():
    time.sleep(0.02)
sys.exit(124)
"""

    async def start_child(*args, stdout):
        if args[0] == "ping":
            assert args[2:9] == ("-I", "wlp0s20f3", "-s", "56", "-i", "0.1", "-w")
            assert args[-1] == "192.168.0.1"
            ping_deadlines.append(int(args[9]))
            process = await spawn(sys.executable, "-c", "import time; time.sleep(60)", stdout=stdout)
        else:
            assert args[:8] == ("sudo", "-n", "--", "timeout", "-k", "5s", "-s", "INT")
            assert args[9:13] == ("stdbuf", "-oL", "-eL", automatic_capture.intel_capture.iax_dir /
                                  "csi" / "iaxcsi" / "cpp" / "iaxcsi")
            recorder_durations.append(args[8])
            raw = args[-1]
            process = await spawn(sys.executable, "-c", recorder_script, raw, WALKING, stdout=stdout)
            deadline = time.monotonic() + 5
            while not raw.with_name("writer-ready").exists():
                if process.returncode is not None or time.monotonic() >= deadline:
                    await intel_capture.stop_process(process)
                    pytest.fail("Test recorder did not write its fixture")
                await asyncio.sleep(0.01)
        children.append(process)
        return process

    monkeypatch.setattr(intel_capture, "spawn", start_child)
    with TestClient(create_app(automatic_capture)) as client:
        assert not automatic_capture.session_dir.exists()
        assert client.get("/api/status").json()["capture"]["duration_options_s"] == [30, 60, 120]
        assert client.post("/api/session/start", params={"duration_s": 31}).status_code == 422
        first = client.post("/api/session/start").json()["session_id"]
        ready = wait_for_status(client, "ready")
        assert ready["capture"]["automatic"]
        assert ready["capture"]["duration_s"] == 60
        assert 0 < ready["capture"]["started_ms"] <= ready["server_sent_ms"]
        assert ready["capture"]["elapsed_ms"] >= 0
        assert ready["counts"]["backlog"] == 0
        assert ready["counts"]["predictions"] > 0
        assert client.post("/api/session/stop", params={"session_id": first}).json()["status"] == "stopped"
        assert all(process.returncode is not None for process in children)
        first_raw = automatic_capture.session_dir / first / "raw.csi"
        assert first_raw.stat().st_size > 0
        saved = json.loads(first_raw.with_name("session-report.json").read_text(encoding="utf-8"))
        assert saved["session_id"] == first and saved["status"] == "stopped"
        assert saved["model"]["artifact_sha256"]["checkpoint"] == sha256(DEFAULT_CHECKPOINT.read_bytes()).hexdigest()

        for duration in (30, 120):
            response = client.post("/api/session/start", params={"duration_s": duration})
            assert response.status_code == 202
            session_id = response.json()["session_id"]
            assert session_id != first
            assert client.post("/api/session/stop", params={"session_id": first}).status_code == 409
            assert wait_for_status(client, "ready")["capture"]["duration_s"] == duration
            assert client.post("/api/session/start", params={"duration_s": 60}).status_code == 409
            (automatic_capture.session_dir / session_id / "writer-finished").touch()
            assert wait_for_status(client, "ended")["reason"] == "CAPTURE_COMPLETE"
            assert client.get("/api/session/report").json()["configuration"]["automatic_capture_s"] == duration
            deadline = time.monotonic() + 5
            report_file = automatic_capture.session_dir / session_id / "session-report.json"
            while not report_file.exists() and time.monotonic() < deadline:
                time.sleep(.01)
            saved = json.loads(report_file.read_text(encoding="utf-8"))
            assert saved["session_id"] == session_id and saved["reason"] == "CAPTURE_COMPLETE"
            assert saved["finished_ms"] is not None
            assert all(process.returncode is not None for process in children)
        assert recorder_durations == ["60s", "30s", "120s"]
        assert ping_deadlines == [66, 36, 126]
        assert first_raw.stat().st_size == (WALKING / "raw.csi").stat().st_size


def test_automatic_capture_waits_for_the_final_inference(automatic_capture, monkeypatch, model):
    ingest = Session(Settings(WALKING, "replay"))
    with CaptureReader(WALKING, live=False) as reader:
        while not ingest.ingest(reader.read(), 0):
            pass
        raw_end, log_end = reader.raw.tell(), reader.log.tell()

    class CompletedCapture:
        def __init__(self, settings, directory):
            self.directory = directory

        async def __aenter__(self):
            self.directory.mkdir(parents=True)
            for file, length in (("raw.csi", raw_end), ("recorder.log", log_end)):
                (self.directory / file).write_bytes((WALKING / file).read_bytes()[:length])
            self.started_ms = time.time_ns() // 1_000_000
            return self

        async def __aexit__(self, *exc):
            pass

        def finished(self):
            return True

    def predict_late(amplitudes, timestamp):
        time.sleep(.1)
        return model.predict_window(amplitudes, timestamp=timestamp)

    monkeypatch.setattr("backend.session.IntelCapture", CompletedCapture)
    monkeypatch.setattr("backend.session.load_model", lambda *_: SimpleNamespace(
        version=model.version, predict_window=predict_late,
    ))
    with TestClient(create_app(automatic_capture)) as client:
        client.post("/api/session/start", params={"duration_s": 30}).raise_for_status()
        completed = wait_for_status(client, "ended")
        assert completed["reason"] == "CAPTURE_COMPLETE"
        assert completed["counts"]["window_candidates"] == completed["counts"]["predictions"] == 1
        assert completed["counts"]["dropped_windows"] == 0
        assert client.get("/api/session/report").json()["finished_ms"] is not None


def test_automatic_capture_reports_recorder_failure(automatic_capture, monkeypatch, model):
    monkeypatch.setattr("backend.session.load_model", lambda *_: model)
    spawn = intel_capture.spawn
    children = []

    async def start_child(*args, stdout):
        code = "import time; time.sleep(60)" if args[0] == "ping" else (
            "import sys; print('sudo: a password is required', file=sys.stderr); sys.exit(1)"
        )
        process = await spawn(sys.executable, "-c", code, stdout=stdout)
        children.append(process)
        return process

    monkeypatch.setattr(intel_capture, "spawn", start_child)
    with TestClient(create_app(automatic_capture)) as client:
        started = client.post("/api/session/start").json()["session_id"]
        assert wait_for_status(client, "source_error")["reason"] == "CAPTURE_SUDO"
        assert all(process.returncode is not None for process in children)
        assert (automatic_capture.session_dir / started / "raw.csi").stat().st_size == 0


@pytest.mark.parametrize("fixture,present", [(EMPTY, False), (WALKING, True)], ids=["empty", "walking"])
def test_live_start_detects_presence_without_calibration(automatic_capture, monkeypatch, model, fixture, present):
    monkeypatch.setattr("backend.session.load_model", lambda *_: model)

    class RecordedPackets:
        def __init__(self, settings, directory):
            self.directory = directory

        async def __aenter__(self):
            self.directory.mkdir(parents=True)
            (self.directory / "raw.csi").touch()
            (self.directory / "recorder.log").touch()
            self.started_ms = time.time_ns() // 1_000_000
            self.writer = asyncio.create_task(self.write_packets())
            return self

        async def write_packets(self):
            raw, log = (fixture / "raw.csi").read_bytes(), (fixture / "recorder.log").read_bytes()
            raw_start = log_start = 0
            with CaptureReader(fixture, live=False) as source:
                while True:
                    count = 0
                    for _ in range(6):
                        if source.read() is None:
                            break
                        count += 1
                    if not count:
                        break
                    raw_end, log_end = source.raw.tell(), source.log.tell()
                    for name, block in (("raw.csi", raw[raw_start:raw_end]), ("recorder.log", log[log_start:log_end])):
                        with (self.directory / name).open("ab") as destination:
                            destination.write(block)
                    raw_start, log_start = raw_end, log_end
                    await asyncio.sleep(.06)

        def finished(self):
            return self.writer.done()

        async def __aexit__(self, *exc):
            self.writer.cancel()
            await asyncio.gather(self.writer, return_exceptions=True)

    monkeypatch.setattr("backend.session.IntelCapture", RecordedPackets)
    with TestClient(create_app(automatic_capture)) as client:
        with client.websocket_connect("/ws") as websocket:
            assert websocket.receive_json()["status"] == "idle"
            accepted = client.post("/api/session/start", params={"duration_s": 30})
            assert accepted.status_code == 202
            detected = receive_until(websocket, lambda event: event["type"] == "pose"
                                     and not event.get("presence_pending") and event["person_present"] is present)
            assert detected["source"] == "live" and detected["session_id"] == accepted.json()["session_id"]
            assert len(detected["keypoints"]) == (33 if present else 0)
            assert detected.get("presence_reason") != "EMPTY_REFERENCE_REQUIRED"
            assert client.post("/api/session/stop").json()["status"] == "stopped"


def test_model_load_failure_is_distinct_from_empty(tmp_path):
    settings = Settings(EMPTY, "replay", checkpoint=tmp_path / "missing.pt")
    with TestClient(create_app(settings)) as client:
        with client.websocket_connect("/ws") as socket:
            client.post("/api/session/start").raise_for_status()
            message = receive_until(socket, lambda item: item.get("status") == "model_error")
            assert message["reason"] == "MODEL_LOAD_FAILED"
            assert message["person_present"] is None and message["keypoints"] == []


def test_gap_bad_configuration_and_inference_error(tmp_path, monkeypatch, model):
    with CaptureReader(EMPTY, live=False) as reader:
        records = [record for _ in range(100) if (record := reader.read()).compatible]
    session = Session(Settings(tmp_path, "replay"))
    for record in records[:8]:
        session.ingest(record, 0)
    gap = replace(records[8], timestamp_ns=records[7].timestamp_ns + 400_000_000)
    assert session.ingest(gap, 0) is None
    assert session.status()["reason"] == "CSI_GAP"
    assert session.status()["window"]["filled"] == 1
    assert session.ingest(replace(gap, rate="VHT,80,VHT80"), 0) is None
    assert session.status()["status"] == "incompatible"
    assert session.status()["window"]["filled"] == 0

    def fail(*args, **kwargs):
        raise RuntimeError("Injected model failure")

    monkeypatch.setattr(model, "predict_window", fail)
    with TestClient(create_app(Settings(EMPTY, "replay", speed=16))) as client:
        monkeypatch.setattr("backend.session.load_model", lambda *_: model)
        client.post("/api/session/start").raise_for_status()
        message = wait_for_status(client, "model_error")
        assert message["reason"] == "MODEL_INFERENCE_FAILED"
        assert message["person_present"] is None and message["keypoints"] == []


def test_slow_subscriber_keeps_latest_and_invalidates_pose():
    async def run():
        subscriber = Subscriber()
        for sequence in range(500):
            subscriber.put({"type": "pose", "sequence": sequence})
        assert (await subscriber.get())["sequence"] == 499
        subscriber.put({"type": "pose", "sequence": 500})
        subscriber.put({"type": "status", "sequence": 501, "status": "disconnected"})
        assert (await subscriber.get())["status"] == "disconnected"
        assert not subscriber.pending

    asyncio.run(run())


def test_empty_prediction_suppresses_keypoints():
    class EmptyPredictor:
        def predict_window(self, amplitudes, timestamp):
            return {
                "status": "success", "person_present": False, "presence_probability": 0.1,
                "confidence_method": "model_presence_sigmoid_probability",
                "coordinate_system": {}, "keypoints": [{"id": 0}],
            }

    async def run():
        session = Session(Settings(EMPTY, "replay"))
        with CaptureReader(EMPTY, live=False) as reader:
            window = None
            while (record := reader.read()) is not None:
                window = session.ingest(record, 0)
                if window is not None:
                    break
        assert window is not None
        await session.predict(EmptyPredictor(), window)
        assert session.latest["pose"]["person_present"] is False
        assert session.latest["pose"]["keypoints"] == []

    asyncio.run(run())


def test_isolated_packet_spike_does_not_report_presence_in_empty_capture(model):
    session = Session(Settings(EMPTY, "replay"))
    with CaptureReader(EMPTY, live=False) as reader:
        while (record := reader.read()) is not None:
            window = session.ingest(record, 0)
            if window is not None:
                break
    assert window is not None
    noisy = window.amplitudes.copy()
    noisy[9] *= 1.8
    assert model.predict_window(noisy)["person_present"] is False
    shifted = window.amplitudes.reshape(20, 4, 56).copy()
    shifted *= np.linspace(.5, 2, 80).reshape(20, 4, 1)
    shifted = shifted.reshape(20, 224)
    shifted[:, model.pose_reference_tones] = 32700
    assert model.predict_window(shifted)["person_present"] is False

    # A smooth, low-amplitude drift on several adjacent tones can be highly correlated.
    # It must not be enough on its own to declare a person in an unfamiliar channel.
    rng = np.random.default_rng(32)
    spectrum = rng.uniform(50, 180, (1, 4, 56)).astype(np.float32)
    trend = np.linspace(-1, 1, 20).reshape(20, 1, 1)
    band_shape = np.sin(np.arange(56) / 5)
    quiet = spectrum * (1 + .012 * trend * band_shape)
    assert model.predict_window(quiet.reshape(20, 224))["person_present"] is False


def test_fill_only_packet_clears_previous_result_and_restarts_window():
    session = Session(Settings(WALKING, "live"))
    with CaptureReader(WALKING, live=False) as reader:
        while (record := reader.read()) is not None:
            if session.ingest(record, 0) is not None:
                break
        assert session.frames and record is not None
        session.set_state("ready")
        session.person_present = True
        session.emit("pose", keypoints=[{"id": 0}])
        fill = np.zeros((4, 56, 2), dtype="<i2")
        fill[:, [7, 21, 34, 48], :] = 1000
        assert session.ingest(replace(record, payload=fill.tobytes()), 0) is None
        assert session.status()["reason"] == "CSI_NO_ENERGY"
        assert session.person_present is None and not session.frames and "pose" not in session.latest
        assert session.counts["no_signal_records"] == 1
        assert session.ingest(record, 0) is None
        assert len(session.frames) == 1


def test_stitched_real_empty_walking_empty_clears_skeleton(model):
    def first_windows(folder):
        source = Session(Settings(folder, "replay"))
        windows = []
        with CaptureReader(folder, live=False) as reader:
            while len(windows) < 6 and (packet := reader.read()) is not None:
                window = source.ingest(packet, 0)
                if window is not None:
                    windows.append(window)
        assert len(windows) == 6
        return windows

    async def run():
        empty, walking = first_windows(EMPTY), first_windows(SMN_WALKING)
        session = Session(Settings(EMPTY, "replay"))
        now = 1_790_000_000_000
        for windows, present in ((empty, False), (walking, True), (empty, False)):
            for i, window in enumerate(windows):
                # Stitch the recorded amplitudes onto one continuous test clock.
                now += 200
                timestamps = tuple(t + now - window.timestamps[-1] for t in window.timestamps)
                await session.predict(model, replace(window, generation=session.generation, timestamps=timestamps))
                pose = session.latest["pose"]
                assert pose["timestamp_ms"] == session.latest["chart"]["timestamp_ms"] == now
                assert pose["person_present"] is (present and i >= 2)
                assert len(pose["keypoints"]) == (33 if pose["person_present"] else 0)
                assert pose["presence_pending"] is (present and i < 2)
    asyncio.run(run())


def test_presence_needs_fresh_consecutive_windows_and_hides_joints(tmp_path):
    async def run():
        session = Session(Settings(tmp_path, "live"))
        keypoints = [{"id": i, "x_norm": .5, "y_norm": .3} for i in range(33)]
        candidate = False

        def predict_window(amplitudes, timestamp):
            return {
                "status": "success", "person_present": candidate,
                "presence_probability": .95 if candidate else .05,
                "confidence_method": "test", "coordinate_system": {}, "keypoints": keypoints,
            }

        model = SimpleNamespace(predict_window=predict_window)
        amplitudes = np.full((20, 224), 100, dtype=np.float32)
        # Two isolated positives, three sustained ones, a long gap and an empty result.
        cases = [
            (0, True, True, False), (200, True, True, False), (400, False, False, False),
            (600, True, True, False), (800, True, True, False), (1000, True, False, True),
            (2000, True, True, False), (2200, False, False, False),
        ]
        for offset, candidate, confirming, present in cases:
            target = 1_790_000_000_000 + offset
            now = time.perf_counter()
            window = Window(session.generation, tuple(range(target - 1900, target + 1, 100)),
                            amplitudes, (100.,) * 20, now, now, 0.)
            await session.predict(model, window)
            event = session.latest["pose"]
            assert event["timestamp_ms"] == session.latest["chart"]["timestamp_ms"] == target
            assert event["presence_pending"] is confirming and event["person_present"] is present
            assert event["keypoints"] == (keypoints if present else [])
            assert session.status()["person_present"] is (None if confirming else present)
        assert session.counts["confirming_predictions"] == 5
        assert session.counts["present_predictions"] == 1
        assert session.counts["empty_predictions"] == 2

    asyncio.run(run())


def test_replay_gap_clears_snapshot_before_next_record():
    async def run():
        session = Session(Settings(EMPTY, "replay"))
        with CaptureReader(EMPTY, live=False) as reader:
            record = reader.read()
        assert record is not None
        target = record.timestamp_ns // 1_000_000
        session.target_ms = target
        session.timestamps.append(target)
        session.set_state("ready")
        session.emit("chart")
        session.emit("pose")
        subscriber = session.subscribe()
        assert [(await subscriber.get())["type"] for _ in range(3)] == ["status", "chart", "pose"]

        late_record = replace(record, timestamp_ns=record.timestamp_ns + 2_000_000_000)
        task = asyncio.create_task(session.wait_for_replay_record(
            late_record, time.perf_counter() - .31, record.timestamp_ns,
        ))
        try:
            message = await asyncio.wait_for(subscriber.get(), timeout=.5)
            assert message["reason"] == "CSI_GAP" and not task.done()
            snapshot = session.subscribe()
            assert set(snapshot.pending) == {"status"}
            assert snapshot.pending["status"]["person_present"] is None
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


def test_report_bounds_timing_samples():
    metrics = SessionMetrics()
    for value in range(TIMING_SAMPLE_LIMIT + 100):
        metrics.record_prediction({"backend": float(value)}, completed=float(value))
    snapshot = metrics.snapshot(TIMING_SAMPLE_LIMIT + 100)
    assert snapshot["timing_ms"]["backend"]["samples"] == TIMING_SAMPLE_LIMIT
    assert snapshot["timing_ms"]["backend"]["max"] == TIMING_SAMPLE_LIMIT + 99
    assert snapshot["prediction_rate_hz"] == 1


def test_stop_keeps_a_completed_replay_report(tmp_path, model, monkeypatch):
    monkeypatch.setattr("backend.session.load_model", lambda *_: model)
    (tmp_path / "raw.csi").touch()
    (tmp_path / "recorder.log").touch()
    with TestClient(create_app(Settings(tmp_path, "replay"))) as client:
        client.post("/api/session/start").raise_for_status()
        wait_for_status(client, "ended")
        before = client.get("/api/session/report").json()
        assert client.post("/api/session/stop").json()["status"] == "ended"
        assert before == client.get("/api/session/report").json()
