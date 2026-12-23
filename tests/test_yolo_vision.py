from pathlib import Path

import cv2
import numpy as np
import pytest

from yukivla.contracts import FramePacket, PerceptionStatus, Source
from yukivla.contracts_v2 import (
    DetectedEntity,
    PolicyInput,
    VerificationInput,
    VerificationStatus,
)
from yukivla.hk_dirtmouth import (
    DirtmouthRulePolicy,
    DirtmouthTaskVerifier,
    dirtmouth_task_spec,
)
from yukivla.recorder import Recorder
from yukivla.yolo_data import evaluate_detections, export_dataset
from yukivla.yolo_vision import CLASSES, YoloOnnxPerceptor, decode, letterbox


def output(*labels):
    raw = np.zeros((1, 15, len(labels)), np.float32)
    for j, k in enumerate(labels):
        raw[0, :4, j] = [320, 320, 100, 60]
        raw[0, 4 + CLASSES.index(k), j] = 0.95
    return raw


@pytest.mark.parametrize("h,w", [(720, 1280), (1080, 1920), (768, 1024), (721, 513)])
def test_geometry(h, w):
    tensor, (x, y, nw, nh) = letterbox(np.full((h, w, 3), (0, 127, 255), np.uint8))
    assert tensor.shape == (1, 3, 640, 640) and tensor.dtype == np.float32
    assert tensor[0, :, 320, 320] == pytest.approx([1, 127 / 255, 0])
    raw = output("knight")
    raw[0, :4, 0] = [x + 0.4 * nw, y + 0.6 * nh, 0.4 * nw, 0.6 * nh]
    assert decode(raw, (x, y, nw, nh))[0].bbox == pytest.approx((0.2, 0.3, 0.6, 0.9))


def test_policy_and_verification():
    frame = FramePacket(1, 0, Source.REPLAY, np.full((720, 1280, 3), 20, np.uint8))
    raw = output("knight", "knight", "elderbug", "listen", "bench")
    raw[0, -9:, 4] = 0.1
    model = YoloOnnxPerceptor(session=lambda x: raw)
    obs = model(frame)
    assert len(obs.meta["detections"]) == 3
    assert {e.label for e in obs.entities} == {"knight", "elderbug"}
    assert obs.prompts == ("listen",)
    task = dirtmouth_task_spec("elderbug")
    decision = DirtmouthRulePolicy(model).decide(
        PolicyInput(task, task.instruction, frames=(frame,))
    )
    assert decision.action_chunk.steps[0].taps[0].key == "UP"
    raw = output("knight", "elderbug", "dialogue_flourish", "elderbug_nameplate")
    result = DirtmouthTaskVerifier(model).verify(
        VerificationInput(
            task,
            200,
            frame=FramePacket(2, 200, Source.REPLAY, frame.image),
            context={
                "interact_attempts": 1,
                "last_tap_frame_id": 1,
                "last_tap_completed_at_ms": 100,
            },
        )
    )
    assert result.status == VerificationStatus.VERIFIED_SUCCESS
    failed = model(FramePacket(3, 300, Source.REPLAY, np.zeros_like(frame.image)))
    assert (
        failed.perception_status == PerceptionStatus.FAILED
        and failed.perception_error == "BLACK_FRAME"
    )


@pytest.mark.parametrize("leak", [True, False])
def test_export(tmp_path, leak):
    image = cv2.imread(
        str(
            Path(__file__).resolve().parents[1]
            / "replays/hollow_knight_dirtmouth/bench_prompt.png"
        )
    )
    root = tmp_path / "episodes"
    for session in ("a", "a", "b"):
        r = Recorder(
            root,
            dirtmouth_task_spec("bench"),
            None,
            mode="human",
            window_identity={"hwnd": 1},
            recording_session_id=session,
            parent_trajectory_id="shared" if leak else session,
        )
        (r.path / "frames").mkdir(parents=True)
        r.meta.update(duration_ms=100, outcome="duration")
        for i, pixels in enumerate((image, np.zeros_like(image))):
            r.submit(FramePacket(i, 50 * i, Source.REPLAY, pixels), 50 * i, 50 * i + 1)
        r.queue.put(None)
        r._writer()
    dest = tmp_path / "data"
    if leak:
        with pytest.raises(ValueError, match="parent_trajectory_id"):
            export_dataset(root, dest)
        assert not dest.exists()
        return
    manifest = export_dataset(root, dest)
    assert len({x["split"] for x in manifest.values() if x["session"] == "a"}) == 1
    assert {x["split"] for x in manifest.values()} == {"train", "val"}
    for x in manifest.values():
        labels = list((dest / "labels" / x["split"]).glob(x["prefix"] + "*.txt"))
        assert len(labels) == 1
        assert x["skipped_frames"] == 1
        assert (
            len(list((dest / "images" / x["split"]).glob(x["prefix"] + "*.png"))) == 1
        )
        assert {0, 2, 5} <= {
            int(line.split()[0]) for line in labels[0].read_text().splitlines()
        }
    assert (dest / "data.yaml").exists()


def test_ap():
    def box(score):
        return DetectedEntity("bench", 0.5, 0.5, (0.2, 0.2, 0.8, 0.8), score)

    result = evaluate_detections(
        {1: [box(0.9), box(0.8)], 2: [box(0.7)]}, {1: [box(1)], 2: [box(1)]}
    )
    m = result["per_class"]["bench"]
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == 1
    assert m["ap50"] == result["map50"] == pytest.approx(5 / 6)


def test_score_roundoff():
    raw = output("bench")
    raw[0, 6, 0] = np.nextafter(np.float32(1), np.float32(2))
    assert decode(raw, (0, 0, 640, 640))[0].confidence == 1


def test_cli_independent_verifier(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from yukivla import hk_dirtmouth as hk
    from yukivla import yolo_vision

    model = YoloOnnxPerceptor(
        session=lambda x: output(
            "knight", "elderbug", "dialogue_flourish", "elderbug_nameplate"
        )
    )
    monkeypatch.setattr(yolo_vision, "YoloOnnxPerceptor", lambda path: model)
    monkeypatch.setattr(hk, "resolve_hwnd", lambda **k: 1)
    monkeypatch.setattr(hk, "get_window_identity", lambda hwnd: {"hwnd": hwnd})
    monkeypatch.setattr(hk, "_wait_focus", lambda *a: True)
    monkeypatch.setattr(
        hk, "sample_os_keys", lambda *a, **k: {"verified": True, "down_keys": []}
    )
    monkeypatch.setattr(hk, "Win32Backend", lambda *a, **k: nullcontext(Mock()))

    def run(self):
        assert self.policy.perceptor is self.perception is model
        assert isinstance(self.verifier.perceptor, hk.DirtmouthPerceptor)
        root = Path(__file__).resolve().parents[1] / "replays/hollow_knight_elderbug"
        frame = FramePacket(
            2, 200, Source.LIVE, cv2.imread(str(root / "002_prompt.png"))
        )
        inputs = VerificationInput(
            self.default_task,
            200,
            frame=frame,
            observation=model(frame),
            context={
                "interact_attempts": 1,
                "last_tap_frame_id": 1,
                "last_tap_completed_at_ms": 100,
            },
        )
        assert (
            DirtmouthTaskVerifier().verify(inputs).status
            == VerificationStatus.VERIFIED_SUCCESS
        )
        assert self.verifier.verify(inputs).status == VerificationStatus.PENDING
        summary = Mock(outcome_status=hk.OutcomeStatus.FAILED)
        summary.to_dict.return_value = {}
        return summary

    monkeypatch.setattr(hk.LiveRunnerV2, "run", run)
    assert hk.main(["--perceptor", "yolo", "--yolo-model", "mock.onnx"]) == 1
