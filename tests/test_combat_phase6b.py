import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from yukivla.combat_bindings import CombatBindings
from yukivla.combat_config import CombatVLAConfig
from yukivla.combat_dataset import (
    build_combat_manifest,
    build_combat_samples,
    combat_dataset_stats,
    validate_combat_episode,
    verify_combat_manifest,
)
from yukivla.combat_eval import evaluate_combat_manifest_split
from yukivla.combat_model import CombatLinearStubEngine
from yukivla.combat_recorder import CombatRecorder, State
from yukivla.combat_timeline import CombatTimeline
from yukivla.combat_train import evaluate_combat_holdout_gate, train_combat_bc

CFG = CombatVLAConfig(backend="linear_stub")
B = CombatBindings()
WASD = CombatBindings(left="A", right="D", up="W", down="S", focus="Q")


def edge(t, key, down=True, *, poll=None, eof=False):
    return {
        "at_ms": t,
        "key": key,
        "event_type": "KEY_DOWN" if down else "KEY_UP",
        "poll_index": t if poll is None else poll,
        "same_poll_ambiguous": poll is not None,
        "synthetic_eof": eof,
        "source": "human",
    }


def timeline(*events, bindings=B, **kw):
    return CombatTimeline(
        dict(bindings=bindings.to_dict(), duration_ms=500, **kw), events
    )


def test_between_frames():
    tl = timeline(
        edge(4, "Z"), edge(5, "X"), edge(11, "X", False), edge(21, "Z", False)
    )
    assert tl.sample(0, CFG)[0]["attack"] == [1, 0, 0, 0]
    assert tl.short_hop_count == 1
    assert tl.jumps == [{"onset_ms": 4, "release_ms": 21, "duration_ms": 17}]


def test_held_attack_one_edge_and_grid_boundary():
    tl = timeline(
        edge(0, "Z"),
        edge(50, "Z", False),
        edge(50, "X", poll=51),
        edge(251, "X", False),
    )
    y, _ = tl.sample(0, CFG)
    assert y["jump"] == [1, 0, 0, 0]
    assert y["attack"] == [0, 1, 0, 0]
    assert len(tl.attacks) == 1
    assert tl.sample(10, CFG, 40)[0]["attack"] == [1, 0, 0, 0]


@pytest.mark.parametrize("key,index", [("UP", 1), ("DOWN", 2)])
def test_aim_at_attack(key, index):
    tl = timeline(edge(41, key), edge(44, "X"), edge(45, key, False))
    alt = timeline(
        edge(41, getattr(WASD, key.lower())),
        edge(44, "X"),
        edge(45, getattr(WASD, key.lower()), False),
        bindings=WASD,
    )
    assert tl.sample(0, CFG) == alt.sample(0, CFG)
    assert tl.sample(0, CFG)[0]["aim"] == [index, 0, 0, 0]


@pytest.mark.parametrize("axis,a,b", [("move", "LEFT", "RIGHT"), ("aim", "UP", "DOWN")])
def test_opposition_and_dropped_frame_preroll(axis, a, b):
    tl = timeline(edge(10, a), edge(11, b), edge(210, b, False))
    assert tl.sample(200, CFG)[0][axis][:2] == [2, 1]
    tl = timeline(edge(10, a, poll=1), edge(10, b, poll=1), edge(210, b, False))
    assert tl.sample(200, CFG)[1][axis][:2] == [0, 1]


def test_gaps_invalid_and_eof():
    tl = timeline(
        edge(4, "Z"),
        edge(500, "Z", False, eof=True),
        long_poll_gaps=[[60, 98]],
        excluded_intervals=[[100, 145]],
        takeover_ms=10,
    )
    assert all(m == [0, 0, 0, 1] for m in tl.sample(0, CFG)[1].values())
    assert tl.jumps[0]["release_ms"] is None and not tl.jump_edge_in(450, 501)
    assert tl.sample(450, CFG)[1]["jump"] == [1, 0, 0, 0]


class Backend:
    focused = True
    stop = False
    registered = True

    def __init__(self):
        self.captured = Event()
        self.sent = []

    def preflight(self):
        return SimpleNamespace(
            ok=self.registered, emergency_stop_available=self.registered
        )

    def is_emergency_stopped(self):
        return self.stop

    def is_focused(self):
        return self.focused

    def capture_frame(self, i, t):
        self.captured.set()
        return SimpleNamespace(image=np.zeros((24, 32, 3), np.uint8))

    def send_key(self, *args):
        self.sent.append(args)


def recorder(tmp, b, poller, **kw):
    return CombatRecorder(tmp, b, session="a", spawn_bucket="one", poller=poller, **kw)


def test_rising_edge_gap_and_simultaneous(tmp_path):
    seq = iter([{"F8"}, {"F8", "LEFT", "RIGHT"}, {"F8"}, set(), {"F8"}])
    ticks = iter([0, 0.002, 0.004, 0.045, 0.050])
    r = recorder(tmp_path, Backend(), lambda: next(seq), clock=lambda: next(ticks))
    r.arm()
    for _ in range(4):
        r.poll_once()
        assert r.state == State.RECORDING
    r.poll_once()
    assert r.state == State.FINALIZING and r.result == State.SAVED
    assert r.events[0]["same_poll_ambiguous"]
    assert r.meta["long_poll_gaps"] == [[4, 45]]


def test_armed_unfocused_waits_without_invalidating(tmp_path):
    b = Backend()
    b.focused = False
    seq = iter([{"F8"}, {"F8"}])
    ticks = iter([0.0, 0.01])
    r = recorder(tmp_path, b, lambda: next(seq), clock=lambda: next(ticks))
    r.arm()
    # Unfocused while ARMED ignores F8 and stays ARMED rather than aborting.
    r.poll_once()
    assert r.state == State.ARMED
    b.focused = True
    r.poll_once()
    assert r.state == State.RECORDING


@pytest.mark.parametrize(
    "status", [State.DISCARDED, State.INVALID, State.EMERGENCY_STOP, State.SAVED]
)
def test_threaded_capture(tmp_path, status):
    b = Backend()
    seq = iter([{"F8"}, {"Z", "X"}])

    def poll():
        sample = next(seq, None)
        if sample is not None:
            return sample
        if not b.captured.wait(2):
            raise RuntimeError("capture timeout")
        b.stop = status == State.EMERGENCY_STOP
        b.focused = status != State.INVALID
        return (
            {"Z", "F8"}
            if status == State.SAVED
            else {"F9"}
            if status == State.DISCARDED
            else set()
        )

    r = recorder(tmp_path, b, poll)
    assert r.run() == status
    assert not b.sent
    if status != State.SAVED:
        assert not list(tmp_path.iterdir())
    else:
        path = tmp_path / r.meta["episode_id"]
        assert validate_combat_episode(path)["valid"]
        assert r.meta["outcome"] == "SUCCESS"
        assert r.events[-1]["synthetic_eof"] and r.events[-1]["key"] == "Z"


def test_no_registration_no_arm(tmp_path):
    b = Backend()
    b.registered = False
    r = recorder(tmp_path, b, set)
    with pytest.raises(RuntimeError):
        r.run()
    assert r.state == State.IDLE


@pytest.mark.parametrize("key", ["F8", "F9", "F10", "ESC", "X"])
def test_validate_inactive_overrides(tmp_path, key):
    with pytest.raises(ValueError):
        recorder(tmp_path, Backend(), set, bindings=CombatBindings(dash=key))


def episode(root, name, **updates):
    path = root / name
    path.mkdir(parents=True)
    meta = recorder(root, Backend(), set).base
    meta.update(
        episode_id=name,
        recording_session_id=name,
        spawn_bucket=name,
        duration_ms=500,
        outcome="SUCCESS",
    )
    meta.update(updates)
    (path / "meta.json").write_text(json.dumps(meta))
    frames = []
    for i in range(10):
        filename = f"{i}.png"
        assert cv2.imwrite(str(path / filename), np.full((24, 32, 3), i * 20, np.uint8))
        frames.append({"frame_id": i, "at_ms": i * 50, "path": filename})
    events = [
        edge(4, "Z"),
        edge(19, "Z", False),
        edge(41, "DOWN"),
        edge(44, "X"),
        edge(65, "X", False),
        edge(75, "DOWN", False),
        edge(100, "Z"),
        edge(200, "Z", False),
        edge(310, "X"),
        edge(330, "X", False),
    ]
    for file, rows in (("frames", frames), ("input_events", events)):
        (path / f"{file}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    return path


@pytest.fixture
def manifest(tmp_path):
    for name in ("a", "b", "c"):
        episode(tmp_path / "data", name)
    return build_combat_manifest(
        tmp_path / "data",
        tmp_path / "m.json",
        train_sessions=["a"],
        val_sessions=["b"],
        blocked_spawn_buckets=["blocked"],
    )


def test_stats_and_weights(manifest):
    assert combat_dataset_stats(manifest)["train"]["short_hop_count"] == 1
    samples = build_combat_samples(manifest, config=CFG)
    assert samples[0].sample_weight > samples[1].sample_weight
    assert samples[2].sample_weight == samples[4].sample_weight > 1
    assert samples[1].targets["attack"][0] == 0


@pytest.mark.parametrize(
    "leak",
    [
        {"parent_trajectory_id": "c"},
        {"spawn_bucket": "blocked"},
        {"spawn_bucket": "c"},
        {"recording_session_id": "c"},
    ],
)
def test_dagger_and_frozen(tmp_path, manifest, monkeypatch, leak):
    held = tmp_path / "data" / "c"
    original = Path.open

    def guard(path, *args, **kwargs):
        assert not path.is_relative_to(held)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    m = build_combat_manifest(
        tmp_path / "data", tmp_path / "m.json", reuse_frozen_holdout=True
    )
    assert verify_combat_manifest(m)["holdout_sha256"] == manifest["holdout_sha256"]
    train_combat_bc(m, tmp_path / "model", CFG, calibrate_thresholds=True)
    episode(tmp_path / "extra", "d", collection_source="dagger", **leak)
    with pytest.raises(ValueError, match="frozen"):
        build_combat_manifest(
            tmp_path / "data",
            tmp_path / "m.json",
            extra_episode_dirs=[tmp_path / "extra"],
            reuse_frozen_holdout=True,
        )


def test_gate_physical_metrics(manifest):
    e = CombatLinearStubEngine(CFG)
    e.weights.fill(0)
    raw = evaluate_combat_manifest_split(manifest, engine=e, execution_aware=False)[
        "overall"
    ]
    live = evaluate_combat_manifest_split(manifest, engine=e)["overall"]
    late = evaluate_combat_manifest_split(manifest, engine=e, latency_ms=220)["overall"]
    assert live["suppressed_attack_rate"] == 0.8
    assert live["attack_event_f1_50ms"] == 1
    assert raw["false_attacks_per_min"] > live["false_attacks_per_min"] == 0
    assert late["fallback_holds_only_rate"] == 1
    assert late["attack_recall_100ms"] == 0


def test_end_to_end(tmp_path, manifest):
    out = tmp_path / "model"
    metrics = train_combat_bc(
        manifest,
        out,
        CFG,
        epochs=2,
        lr=0.01,
        history_dt_range=(30, 70),
        aug_shift_x_frac=0.1,
        dir_class_balance=True,
        attack_pos_weight=100,
        aim_at_attack_weight=3.0,
        calibrate_thresholds=True,
    )
    assert len(metrics) == 2 and metrics == json.loads(
        (out / "train_metrics.json").read_text()
    )
    checkpoint = out / "best"
    for aware in (True, False):
        report = evaluate_combat_manifest_split(
            manifest, checkpoint, execution_aware=aware
        )
        assert report["overall"]["short_hop_fraction"] == 0.5
    with pytest.raises(ValueError):
        evaluate_combat_manifest_split(manifest, checkpoint, split="holdout")
    assert evaluate_combat_holdout_gate(manifest, checkpoint)["status"] == "complete"
    with pytest.raises(ValueError, match="already"):
        evaluate_combat_holdout_gate(manifest, checkpoint)


def test_failed_holdout_stays_sealed(tmp_path, manifest):
    train_combat_bc(manifest, tmp_path, CFG)
    (tmp_path / "data/c/0.png").write_bytes(b"bad")
    with pytest.raises(ValueError):
        evaluate_combat_holdout_gate(manifest, tmp_path / "best")
    with pytest.raises(ValueError, match="already"):
        evaluate_combat_holdout_gate(manifest, tmp_path / "best")


def test_attack_aim_uncertain_regardless_of_same_poll_sort_order():
    x = edge(20, "X", poll=4)
    up = edge(20, "UP", poll=4)
    for pair in ((x, up), (up, x)):
        y, m = timeline(*pair).sample(0, CFG)
        assert y["attack"][0] and m["attack"][0]
        assert m["aim"][:2] == [0, 1]


def test_drop_hole_counts_misses_and_jump_timing(manifest):
    from yukivla.combat_action import CombatAction
    from yukivla.combat_dataset import episode_samples
    from yukivla.combat_eval import Metrics

    samples, tl = episode_samples(manifest["splits"]["val"][0], CFG)
    # No frames around the second attack. A jump lasts 150ms instead of 100ms.
    meter = Metrics()
    meter.add(
        samples[:6],
        tl,
        [
            CombatAction(
                attack=i == 0, aim="DOWN" if i == 0 else "NEUTRAL", jump=2 <= i < 5
            )
            for i in range(6)
        ],
        50,
    )
    result = meter.report()
    assert result["attack_recall_50ms"] == 0.5
    assert result["joint_down_attack_recall"] == 1
    assert result["jump_release_mae_ms"] == result["jump_duration_mae_ms"] == 50


@pytest.mark.parametrize("defect", ["balance", "frame", "order", "schema", "bindings"])
def test_validation_rejects_corruption(tmp_path, defect):
    path = episode(tmp_path, "a")
    if defect == "balance":
        with (path / "input_events.jsonl").open("a") as stream:
            stream.write(json.dumps(edge(400, "Z")))
    elif defect == "frame":
        (path / "1.png").write_bytes(b"broken")
    elif defect == "order":
        file = path / "frames.jsonl"
        file.write_text("\n".join(reversed(file.read_text().splitlines())))
    else:
        file = path / "meta.json"
        m = json.loads(file.read_text())
        if defect == "schema":
            m["schema_version"] = 2
        else:
            m["bindings"]["attack"] = "F8"
        file.write_text(json.dumps(m))
    assert not validate_combat_episode(path)["valid"]


def test_optional_abilities():
    cfg = CombatVLAConfig(enable_dash=True, enable_focus=True)
    tl = timeline(
        edge(0, "A"),
        edge(40, "C"),
        edge(51, "C", False),
        enable_dash=True,
        enable_focus=True,
    )
    y, _ = tl.sample(0, cfg)
    assert y["dash"] == [0, 1, 0, 0] and y["focus"] == [1] * 4


def test_legitimate_dagger_import(tmp_path, manifest):
    path = episode(
        tmp_path / "extra",
        "d",
        collection_source="dagger",
        parent_trajectory_id="a",
        takeover_ms=100,
    )
    file = path / "input_events.jsonl"
    rows = [json.loads(x) for x in file.read_text().splitlines()]
    for row in rows:
        if row["at_ms"] < 100:
            row["source"] = "policy"
    file.write_text("".join(json.dumps(x) + "\n" for x in rows))
    m = build_combat_manifest(
        tmp_path / "data",
        tmp_path / "m.json",
        extra_episode_dirs=[tmp_path / "extra"],
        reuse_frozen_holdout=True,
        train_sessions=["a"],
        val_sessions=["b"],
    )
    assert {e["episode_id"] for e in m["splits"]["train"]} == {"a", "d"}
    s = next(x for x in build_combat_samples(m, config=CFG) if x.episode_id == "d")
    assert s.masks["attack"] == [0, 0, 1, 1]


def test_calibrate_works_with_readonly_config_property(manifest):
    from dataclasses import replace

    from yukivla.combat_train import _calibrate

    class ReadOnlyConfigEngine:
        def __init__(self, inner):
            self._state = SimpleNamespace(config=inner.config)
            self._inner = inner

        @property
        def config(self):
            return self._state.config

        def set_thresholds(self, **changes):
            if changes:
                self._state.config = replace(
                    self.config, **changes, offline_gate_passed=False
                )

        def predict_step(self, frames, instruction, *, reset_cache=False):
            return self._inner.predict_step(
                frames, instruction, reset_cache=reset_cache
            )

    engine = ReadOnlyConfigEngine(CombatLinearStubEngine(CFG))
    val = build_combat_samples(manifest, "val", config=CFG)
    _calibrate(engine, val)
    assert 0.35 <= engine.config.jump_threshold <= 0.65
    assert 0.30 <= engine.config.attack_threshold <= 0.70


def test_trim_leading_stop_combat(tmp_path):
    # First 3 frames (0, 50, 100 ms) are idle; first movement starts at 150 ms.
    ep = episode(tmp_path / "data", "a")
    ev_path = ep / "input_events.jsonl"
    ev_path.write_text(
        "".join(
            json.dumps(x) + "\n"
            for x in (
                edge(150, "LEFT"),
                edge(300, "LEFT", False),
                edge(320, "X"),
                edge(360, "X", False),
            )
        ),
        encoding="utf8",
    )
    episode(tmp_path / "data", "b")
    episode(tmp_path / "data", "c")
    m = build_combat_manifest(
        tmp_path / "data",
        tmp_path / "m.json",
        train_sessions=["a"],
        val_sessions=["b"],
        holdout_sessions=["c"],
    )
    base = build_combat_samples(m, "train", config=CFG)
    trimmed = build_combat_samples(m, "train", config=CFG, trim_leading_stop=True)
    assert [s.at_ms for s in trimmed] == [s.at_ms for s in base if s.at_ms >= 150]
    # First trimmed sample still keeps its real preceding stationary frame in history!
    assert trimmed[0].frame_paths == base[3].frame_paths
    with pytest.raises(ValueError, match="train-only"):
        build_combat_samples(m, "val", config=CFG, trim_leading_stop=True)
