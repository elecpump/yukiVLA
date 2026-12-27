import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from yukivla import stage2_capture as stage
from yukivla.contracts import FramePacket, Source
from yukivla.recorder import Recorder


def make_episode(rec, *, move=True, reverse=False, taps=(400,), goal=None):
    (rec.path / "frames").mkdir(parents=True)
    rec.meta.update(duration_ms=1200, outcome="duration")
    if move:
        rec.sample(0, {"LEFT"})
        if reverse:
            rec.sample(150, {"RIGHT"})
        rec.sample(300, set())
    for at in taps:
        rec.sample(at, {"UP"})
        rec.sample(at + 90, set())
    for i, t in enumerate(range(0, 1200, 100)):
        image = np.zeros((36, 64, 3), np.uint8)
        if t == 500 and goal:
            image = cv2.imread(
                str(
                    Path(__file__).parents[1]
                    / "replays"
                    / "hollow_knight_dirtmouth"
                    / f"{goal}.png"
                )
            )
        rec.submit(FramePacket(i, t, Source.REPLAY, image), t, t + 1)
    rec.queue.put(None)
    rec._writer()
    return rec.path


def episode(tmp_path, **kwargs):
    return make_episode(
        Recorder(
            tmp_path,
            stage.dirtmouth_task_spec("bench"),
            None,
            mode="human",
            window_identity={"title": "mock"},
        ),
        **kwargs,
    )


@pytest.mark.parametrize("mode", ["teacher", "human"])
def test_guard(tmp_path, mode):
    side = tmp_path / "side.json"
    stage.ds._write(
        side,
        stage.ds._seal(
            [
                {
                    "episode_id": "held",
                    "recording_session_id": "locked",
                    "parent_trajectory_id": "parent",
                }
            ]
        ),
    )
    for options in (
        {"frozen_holdout": side, "recording_session_id": "locked"},
        {"blocked_spawn_buckets": ["edge"], "spawn_bucket": "edge"},
        {"frozen_holdout": side, "instruction_family_id": "bench.holdout.0"},
    ):
        with pytest.raises(ValueError, match="holdout"):
            Recorder(
                tmp_path,
                stage.dirtmouth_task_spec("bench"),
                None,
                mode=mode,
                window_identity={},
                **options,
            )


@pytest.mark.parametrize("reverse", [True, False])
def test_quality(tmp_path, reverse):
    p = episode(tmp_path, reverse=reverse)
    scenario = "recovery" if reverse else "standard"
    r = stage.audit_stage2_episode(p, scenario=scenario, expected_init_dir="LEFT")
    assert r["accepted"] and r["move_ms"] == 300
    assert r["stop_pre_up_ms"] == 100 and r["stop_pre_up_frames"] == 1
    assert r["up_hold_ms"] == 90 and r["stop_support"] == 1
    assert r["reversal_support"] == int(reverse)
    assert r["max_frame_gap_ms"] == r["frame_dt_p50_ms"] == r["frame_dt_p95_ms"] == 100
    other = "paired" if reverse else "recovery"
    assert (
        "reversal_support" in stage.audit_stage2_episode(p, scenario=other)["reasons"]
    )
    assert json.loads(
        json.dumps(stage.audit_stage2_dir(tmp_path, scenario=scenario))
    ) == [r]


@pytest.mark.parametrize(
    "data,options,reason",
    [
        ({"move": False}, {}, "move_ms"),
        ({}, {"expected_init_dir": "RIGHT"}, "actual_init_dir"),
        ({"taps": (800,)}, {}, "stop_pre_up_ms"),
        ({"taps": ()}, {}, "missing_up"),
        ({"taps": (400, 600)}, {}, "multiple_up"),
        ({"reverse": True}, {}, "reversal_support"),
        ({}, {"min_up_hold_ms": 100}, "up_hold_ms"),
        ({"goal": "mapshop_open"}, {"verify_stock": True}, "wrong_task_success_count"),
    ],
)
def test_reject(tmp_path, data, options, reason):
    r = stage.audit_stage2_episode(episode(tmp_path, **data), **options)
    assert not r["accepted"] and reason in r["reasons"]
    if options.get("verify_stock"):
        assert not r["stock_verified"] and r["wrong_task_success_count"] == 1


@pytest.mark.parametrize("good", [True, False])
def test_routing(tmp_path, monkeypatch, good):
    backend = SimpleNamespace(
        is_focused=lambda: True,
        preflight=lambda: SimpleNamespace(ok=True),
        api=SimpleNamespace(client_rect=lambda h: (0, 0, 1280, 720)),
    )
    monkeypatch.setattr(stage, "resolve_hwnd", lambda **kw: 123)
    monkeypatch.setattr(stage, "get_window_identity", lambda h: {"title": "mock"})
    monkeypatch.setattr(stage, "Win32Backend", lambda h: nullcontext(backend))
    monkeypatch.setattr(
        stage, "sample_os_keys", lambda *a, **k: {"verified": True, "down_keys": []}
    )

    def capture(self, duration_s):
        assert self.meta["fps"] == 35 and duration_s == 6.5
        return make_episode(self, move=good, goal="bench_seated")

    monkeypatch.setattr(Recorder, "run", capture)
    r = stage.record_stage2_episode(
        tmp_path, task="bench", session="offline", spawn_bucket="center"
    )
    assert r["accepted"] == good
    assert Path(r["path"]).parent == tmp_path / ("accepted" if good else "review")
    assert (Path(r["path"]) / "meta.json").exists()
    assert json.loads((tmp_path / "audit_log.jsonl").read_text()) == r


def test_dirty_outcome_and_drops(tmp_path):
    path = episode(tmp_path)
    meta = path / "meta.json"
    stage.ds._write(
        meta,
        stage.ds.read_json(meta)
        | {
            "outcome": {"residual_keys": ["LEFT"], "uncertain_keys": ["UP"]},
            "dropped_frames": 1,
        },
    )
    r = stage.audit_stage2_episode(path)
    assert not r["accepted"]
    assert set(r["reasons"]) == {"residual_keys", "uncertain_keys", "dropped_frames"}


def test_reserved_before_window_access(tmp_path, monkeypatch):
    monkeypatch.setattr(
        stage, "resolve_hwnd", lambda **kw: pytest.fail("window access")
    )
    with pytest.raises(ValueError, match="reserved"):
        stage.record_stage2_episode(
            tmp_path,
            task="bench",
            session="test",
            spawn_bucket="center",
            instruction_family_id="bench.holdout.1",
        )
