import json
import sys
import time
from contextlib import nullcontext
from dataclasses import replace
from threading import Event, Timer
from types import SimpleNamespace

import numpy as np
import pytest
from test_dataset_v2 import pilot
from test_runtime_v2 import Backend, scene, walk

from yukivla import dagger_eval, recorder
from yukivla import dataset_v2 as ds
from yukivla import hk_vla_live as live
from yukivla.contracts import KeyEvent, KeyEventType
from yukivla.executor_v2 import ExecutorError, MultiKeyExecutor
from yukivla.hk_dirtmouth import dirtmouth_task_spec
from yukivla.live_telemetry import (
    VramSampler,
    compute_live_telemetry,
    verify_watchdog_stall_release,
)
from yukivla.runtime_v2 import LiveRunnerV2
from yukivla.vla_action import build_vla_samples
from yukivla.vla_model import LinearStubVLAEngine, VLAConfig, save_vla_checkpoint
from yukivla.vla_policy import VLAPolicy

TASK = dirtmouth_task_spec("elderbug")
CFG = VLAConfig(backend="linear_stub")


def test_metrics(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert VramSampler().sample() is None
    events = [
        KeyEvent(t, "UP", kind, True)
        for t, kind in zip([0, 90, 100, 185, 200, 300], ["KEY_DOWN", "KEY_UP"] * 3)
    ]
    rows = [
        {
            "clock_ms": 20,
            "decision_id": 0,
            "source_frame_ids": [1],
            "source_capture_times": [0],
            "accepted_action": {},
        },
        {
            "clock_ms": 120,
            "decision_id": 1,
            "source_frame_ids": [1, 2, 3],
            "source_capture_times": [0, 50, 100],
            "rejection_reason": "STALE_TOKEN_DROPPED",
        },
        {
            "clock_ms": 182,
            "warnings": ["ACTION_DEADLINE_EXPIRED"],
            "emitted_events": [events[3]],
        },
        {"clock_ms": 90, "emitted_events": [events[1]]},
        {"clock_ms": 294, "outcome_status": "FAILED", "emitted_events": [events[-1]]},
    ]
    stages = [
        {"total_ms": x, "cache_hit": x == 10, "vision_ms": x / 2} for x in (10, 20)
    ]
    samples = [
        {"at_ms": i, "allocated_mib": x, "reserved_mib": x + 1}
        for i, x in enumerate([10, 200, 140])
    ]
    m = compute_live_telemetry(
        rows, events, None, TASK, policy_telemetries=stages, vram_samples_mib=samples
    )
    assert (
        m["capture_fps"],
        m["policy_update_hz"],
        m["first_action_commit_latency_ms"],
    ) == (20, 10, 20)
    assert m["commit_latency_ms"]["max"] == 20
    assert m["tap_hold_error_ms"]["samples"] == [0]
    assert m["tap_hold_error_ms"]["mean_abs"] == 0
    assert m["release_latency_ms"]["samples"] == [3, 6]
    assert m["release_latency_ms"]["worst_ms"] == 6
    assert m["stale_drop_rate"] == 0.5
    assert m["policy_stage_ms"]["total_ms"] == {"p50": 15, "p95": 19.5, "max": 20}
    assert m["policy_stage_ms"]["cache_hit_rate"] == 0.5
    assert m["vram"]["leak_suspected"] and m["vram"]["allocated_drift_mib"] == 130
    assert m["vram"]["peak_reserved_mib"] == 201
    empty = compute_live_telemetry([], [], None, TASK)
    assert empty["vram"] is empty["capture_fps"] is empty["stale_drop_rate"] is None
    json.dumps(empty, allow_nan=False)


class Moving(LinearStubVLAEngine):
    def predict_step(self, frames, instruction, *, reset_cache):
        return np.eye(3)[[2] * 4], np.full(4, -1), {"total_ms": 1}


def test_watchdog():
    report = verify_watchdog_stall_release(
        Backend, TASK, lambda: VLAPolicy(Moving(CFG))
    )
    assert report["passed"] and report["watchdog_release_rate"] == 1, report
    assert len(report["trials"]) == 3
    for trial in report["trials"]:
        assert trial["guard_epoch_incremented"] and trial["late_decision_dropped"]
        assert trial["residual_keys"] == trial["uncertain_keys"] == ()


def test_live(tmp_path, monkeypatch, capsys):
    save_vla_checkpoint(Moving(CFG), tmp_path)
    args = ["--checkpoint", str(tmp_path), "--instruction-family-id", "elderbug.train"]
    with pytest.raises(ValueError, match="offline_gate"):
        live.main(args)
    monkeypatch.setattr(live, "resolve_hwnd", lambda **kw: 1)
    monkeypatch.setattr(live, "get_window_identity", lambda hwnd: {})
    monkeypatch.setattr(live, "_wait_focus", lambda *a: True)
    monkeypatch.setattr(
        live, "sample_os_keys", lambda *a, **kw: {"verified": True, "down_keys": []}
    )
    monkeypatch.setattr(live, "Win32Backend", lambda *a, **kw: nullcontext(Backend()))

    class Runner:
        records = key_events = ()
        capture_stats = None

        def __init__(self, backend, task, policy, **kw):
            assert policy.policy_kind == "real_vla"
            assert kw["verifier"].independent and kw["perception"] is None
            assert kw["history_k"] == 2 and kw["ring_capacity"] == 8
            assert (
                task.instruction
                == ds.INSTRUCTION_FAMILIES["elderbug"]["train"]["elderbug.train"]
            )
            policy.require_live_gate()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait_workers(self, timeout):
            assert timeout > 0

        def run(self):
            return SimpleNamespace(
                to_dict=lambda: {"outcome_status": "SUCCESS"},
                outcome_status="SUCCESS",
                reason="VERIFIED_SUCCESS",
                residual_keys=(),
                uncertain_keys=(),
            )

    monkeypatch.setattr(live, "LiveRunnerV2", Runner)
    assert live.main(args + ["--allow-unverified-checkpoint", "--episodes", "2"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["unverified_checkpoint_override"] and report["episodes"] == 2
    assert (
        report["os_release_verified"]
        and not report["checkpoint_config"]["offline_gate_passed"]
    )

    monkeypatch.setitem(sys.modules, "torch", None)
    assert (
        live.main(args + ["--allow-unverified-checkpoint", "--soak-minutes", "1"]) == 1
    )
    assert json.loads(capsys.readouterr().out)["error"] == "vram_unavailable"


def make(root, mode="dagger", backend=None, **kwargs):
    return recorder.Recorder(
        root,
        TASK,
        backend or Backend(),
        mode=mode,
        window_identity={"hwnd": 1},
        **kwargs,
    )


def test_family(tmp_path):
    for family in ("elderbug", "elderbug.train", "elderbug.holdout.0"):
        m = make(tmp_path, "human", instruction_family_id=family).meta
        assert m["instruction"] == ds.resolve_instruction("elderbug", family)
    for family in ("bench.train", "missing"):
        with pytest.raises(ValueError):
            make(tmp_path, "human", instruction_family_id=family)


@pytest.mark.parametrize("mode", ["takeover", "dagger"])
def test_takeover(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(recorder, "DirtmouthPerceptor", lambda: scene)
    backend = Backend()
    takeover = Event()

    def sample():
        if backend.down.is_set():
            if mode == "dagger":
                takeover.set()
            return {"RIGHT"} if mode == "takeover" or backend.up.is_set() else set()
        return set()

    rec = make(
        tmp_path,
        mode,
        backend,
        policy=SimpleNamespace(decide=walk),
        sampler=sample,
        takeover_event=takeover,
    )
    joined = []
    wait = LiveRunnerV2.wait_workers

    def join(runner, timeout):
        wait(runner, timeout)
        joined.append(timeout)

    monkeypatch.setattr(LiveRunnerV2, "wait_workers", join)
    path = rec.run(0.35)
    assert 5.0 in joined
    assert recorder.validate_episode(path)["valid"]
    events = recorder._rows(path / "input_events.jsonl")
    assert [e["source"] for e in events] == [
        "policy",
        "policy",
        "takeover",
        "takeover",
    ], rec.meta
    assert events[1]["at_ms"] <= rec.meta["takeover_at_ms"] <= events[2]["at_ms"]
    assert rec.meta["eof_released_keys"] == ["RIGHT"] and backend.up.is_set()


def test_guard_and_manifest(tmp_path):
    root, path = pilot(tmp_path)
    frozen = tmp_path / "holdout_manifest.json"
    entry = ds._frozen(frozen)["episodes"][0]
    for key in (
        "recording_session_id",
        "parent_trajectory_id",
        "instruction_family_id",
        "spawn_bucket",
    ):
        with pytest.raises(ValueError, match="holdout"):
            make(
                root,
                frozen_holdout=frozen,
                blocked_spawn_buckets=["edge"],
                **{key: entry[key]},
            )
    rec = make(
        root,
        frozen_holdout=frozen,
        parent_trajectory_id="failure",
        sampler=lambda: {"LEFT"},
    )
    episode = rec.run(0.12)
    assert recorder.validate_episode(episode)["valid"]
    assert all(
        e["source"] == "takeover"
        for e in recorder._rows(episode / "input_events.jsonl")
    )
    splits = ds.build_dataset_manifest(root, path, frozen_holdout=frozen)["splits"]
    assert all(e["episode_id"] != episode.name for e in splits["holdout"])
    assert any(
        e["parent_trajectory_id"] == "failure" for e in splits["train"] + splits["val"]
    )


def test_eval(tmp_path, capsys):
    fail = {
        "task_id": "bench",
        "outcome_status": "FAILED",
        "reason": "timeout",
        "residual_keys": ["UP"],
    }
    ok = {
        "task_id": "bench",
        "outcome_status": "SUCCESS",
        "reason": "verified",
        "residual_keys": [],
    }
    reports = [
        {"round_id": str(i), "runs": [fail] * (2 - i) + [ok] * i} for i in range(3)
    ]
    files = []
    for r in reports:
        path = tmp_path / r["round_id"]
        path.write_text(json.dumps(r))
        files.append(str(path))
    assert dagger_eval.main(["--rounds", *files]) == 0
    a, b, c = json.loads(capsys.readouterr().out)["rounds"]
    assert a["failure_reasons"] == {"timeout": 2} and a["residual_key_incidents"] == 2
    assert b["relative_failure_reduction"] == 0.5 and b["improved"]
    assert (
        c["failure_rate_delta"] == -1 and c["vs_previous"]["failure_rate_delta"] == -0.5
    )
    frozen = tmp_path / "seal.json"
    frozen.write_text(
        json.dumps(
            ds._seal(
                [
                    {
                        "episode_id": "e",
                        "parent_trajectory_id": "p",
                        "recording_session_id": "s",
                    }
                ]
            )
        )
    )
    for key, value in zip(ds.IDS, "esp"):
        with pytest.raises(ValueError, match="holdout"):
            dagger_eval.compare_closed_loop_rounds(
                [{"round_id": "0", "runs": [dict(ok, **{key: value})]}],
                frozen_holdout=frozen,
            )
    frozen.write_text(json.dumps({"episodes": [], "sha256": "wrong"}))
    with pytest.raises(ValueError, match="SHA"):
        dagger_eval.compare_closed_loop_rounds(reports, frozen_holdout=frozen)


def test_terminal_release_includes_backend_delay():
    class SlowRelease(Backend):
        def send_key(self, key, kind):
            if kind == "KEY_UP":
                time.sleep(0.012)
            super().send_key(key, kind)

    backend = SlowRelease()
    with LiveRunnerV2(backend, TASK, VLAPolicy(Moving(CFG))) as runner:
        runner.start_task()
        assert backend.down.wait(1)
        runner.cancel()
        summary = runner.wait()
    metrics = compute_live_telemetry(runner.records, runner.key_events, summary, TASK)
    assert metrics["release_latency_ms"]["worst_ms"] >= 11


def test_injected_state_does_not_take_over(tmp_path, monkeypatch):
    monkeypatch.setattr(recorder, "DirtmouthPerceptor", lambda: scene)
    backend = Backend()
    backend.controls_os_keys = True
    takeover = Event()
    polls = 0

    def sample():
        nonlocal polls
        if not backend.down.is_set():
            return set()
        polls += 1
        if polls == 4:
            takeover.set()
        return {"RIGHT"} if not backend.up.is_set() else {"LEFT"}

    rec = make(
        tmp_path,
        backend=backend,
        policy=SimpleNamespace(decide=walk),
        sampler=sample,
        takeover_event=takeover,
    )
    path = rec.run(0.35)
    events = recorder._rows(path / "input_events.jsonl")
    assert recorder.validate_episode(path)["valid"]
    assert [e["key"] for e in events if e["source"] == "takeover"] == ["LEFT", "LEFT"]
    assert polls >= 4 and takeover.is_set()


@pytest.mark.parametrize("trigger", ["event", "initial_key"])
def test_takeover_before_fast_policy(tmp_path, trigger):
    backend = Backend()
    takeover = Event()
    if trigger == "event":
        takeover.set()
    initial = iter([{"LEFT"}] if trigger == "initial_key" else [])
    calls = []

    def fast(inputs):
        calls.append(inputs)
        return walk(inputs)

    rec = make(
        tmp_path,
        backend=backend,
        policy=SimpleNamespace(decide=fast),
        sampler=lambda: next(initial, set()),
        takeover_event=takeover,
    )
    path = rec.run(0.12)
    assert recorder.validate_episode(path)["valid"]
    assert rec.meta["takeover_at_ms"] == 0
    assert not backend.events and not calls
    assert all(e["source"] == "takeover" for e in rec.events)
    if trigger == "initial_key":
        assert [e["event_type"] for e in rec.events] == ["KEY_DOWN", "KEY_UP"]


def test_takeover_during_preflight_blocks_autonomous_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(recorder, "DirtmouthPerceptor", lambda: scene)
    takeover = Event()

    class PreflightTakeoverBackend(Backend):
        def preflight(self):
            takeover.set()
            return super().preflight()

    backend = PreflightTakeoverBackend()
    rec = make(
        tmp_path,
        "dagger",
        backend=backend,
        policy=SimpleNamespace(decide=walk),
        sampler=lambda: {"LEFT"} if takeover.is_set() else set(),
        takeover_event=takeover,
    )
    path = rec.run(0.15)
    assert recorder.validate_episode(path)["valid"]
    assert not backend.events
    events = recorder._rows(path / "input_events.jsonl")
    assert events and all(e["source"] == "takeover" for e in events)
    assert rec.meta["takeover_at_ms"] is not None


def test_lifecycle_is_not_a_decision():
    first = {
        "decision_id": 1,
        "inference_start_ms": 0,
        "clock_ms": 10,
        "step_index": 0,
        "accepted_action": {},
        "source_capture_times": [0],
        "source_frame_ids": [1],
    }
    rows = [
        first,
        dict(first, step_index=1, clock_ms=50, inference_start_ms=None),
        {
            "decision_id": 1,
            "clock_ms": 70,
            "step_index": 1,
            "rejection_reason": "INSUFFICIENT_TIME_FOR_TAP",
        },
        {
            "decision_id": 1,
            "clock_ms": 80,
            "step_index": 1,
            "warnings": ["ACTION_DEADLINE_EXPIRED"],
        },
        {
            "decision_id": 2,
            "clock_ms": 110,
            "rejection_reason": "INFERENCE_DEADLINE_EXPIRED",
        },
        {"decision_id": 3, "clock_ms": 210, "rejection_reason": "STALE_TOKEN_DROPPED"},
    ]
    metrics = compute_live_telemetry(rows, [], None, TASK)
    assert metrics["policy_update_hz"] == 10
    assert metrics["stale_drop_rate"] == pytest.approx(2 / 3)
    assert metrics["commit_latency_ms"]["max"] == 10


def test_action_timeout_cannot_pass_inference_watchdog():
    backend = Backend()
    report = verify_watchdog_stall_release(
        lambda: backend,
        replace(TASK, action_timeout_ms=100),
        lambda: VLAPolicy(Moving(CFG)),
        trials=1,
    )
    assert backend.up.is_set() and report["trials"][0]["late_decision_dropped"]
    assert not report["passed"] and report["watchdog_release_rate"] == 0
    assert report["trials"][0]["inference_pause_ms"] is None


@pytest.mark.parametrize("timeout", [False, True])
def test_wait_before_next_episode(monkeypatch, capsys, timeout):
    entered = Event()
    release = Event()
    exited = Event()
    samplers = []
    sessions = []
    timers = []

    class Blocked(Moving):
        def predict_step(self, *args, **kwargs):
            if not entered.is_set():
                entered.set()
                assert release.wait(3)
                exited.set()
            return super().predict_step(*args, **kwargs)

    class Samples:
        def __init__(self):
            self.samples = []
            samplers.append(self)
            self.index = len(samplers)

        def sample(self):
            self.samples.append(
                {"allocated_mib": self.index, "reserved_mib": self.index}
            )

    class Runner(LiveRunnerV2):
        def run(self):
            if sessions:
                assert exited.is_set()
                assert all(not w.is_alive() for w in sessions[0].workers)
            session = self.start_task(replace(self.default_task, total_timeout_ms=120))
            sessions.append(session)
            assert entered.wait(1)
            summary = self.wait(1)
            if len(sessions) == 1:
                assert not exited.is_set()
                if not timeout:
                    timer = Timer(0.08, release.set)
                    timers.append(timer)
                    timer.start()
            return summary

    monkeypatch.setattr(live, "resolve_hwnd", lambda **kw: 1)
    monkeypatch.setattr(live, "get_window_identity", lambda hwnd: {})
    monkeypatch.setattr(live, "_wait_focus", lambda *a: True)
    monkeypatch.setattr(
        live, "sample_os_keys", lambda *a, **kw: {"verified": True, "down_keys": []}
    )
    monkeypatch.setattr(live, "Win32Backend", lambda *a, **kw: nullcontext(Backend()))
    monkeypatch.setattr(live, "DirtmouthPerceptor", lambda: scene)
    monkeypatch.setattr(live, "load_vla_checkpoint", lambda *a, **kw: Blocked(CFG))
    monkeypatch.setattr(live, "VramSampler", Samples)
    monkeypatch.setattr(live, "LiveRunnerV2", Runner)
    monkeypatch.setattr(live, "WORKER_TIMEOUT_S", 0.03 if timeout else 1)
    try:
        assert live.main(["--checkpoint", "stub", "--episodes", "2"]) == 1
        report = json.loads(capsys.readouterr().out)
        if timeout:
            assert report["error"] == "worker_timeout" and len(sessions) == 1
            assert report["vram"] is report["telemetry"]["vram"] is None
            assert report["os_release_verified"]
        else:
            assert len(sessions) == len(samplers) == 2
            assert len(samplers[0].samples) == 3
            assert [
                r["telemetry"]["vram"]["peak_allocated_mib"] for r in report["runs"]
            ] == [1, 2]
            assert report["vram"]["allocated_drift_mib"] == 1
    finally:
        release.set()
        for timer in timers:
            timer.join()
        for session in sessions:
            for worker in session.workers:
                worker.join(1)


def test_cancel_releases_without_waiting_for_inference():
    backend = Backend()
    blocked = Event()
    release = Event()

    def decide(inputs):
        if backend.down.is_set():
            blocked.set()
            release.wait(2)
        return walk(inputs)

    with LiveRunnerV2(backend, TASK, SimpleNamespace(decide=decide)) as runner:
        try:
            runner.start_task()
            assert blocked.wait(1)
            runner.cancel()
            assert backend.up.is_set() and not runner.wait().residual_keys
            with pytest.raises(TimeoutError):
                runner.wait_workers(0.02)
        finally:
            release.set()
            runner.wait_workers(1)


def test_black_frame_pauses_without_perception():
    backend = Backend()
    verifier = live.DirtmouthTaskVerifier(
        lambda frame: scene(frame, failed=backend.down.is_set()), independent=True
    )
    with LiveRunnerV2(
        backend, TASK, VLAPolicy(Moving(CFG)), perception=None, verifier=verifier
    ) as runner:
        assert runner.capture_stats is None
        runner.start_task()
        assert backend.up.wait(1)
        records = runner.records
        commit = next(r for r in records if r.accepted_action)
        pause = next(r for r in records if "BLACK_FRAME" in r.warnings)
        assert pause.guard_epoch == commit.guard_epoch + 1
        assert not pause.held_keys and pause.emitted_events[0].type == "KEY_UP"
        assert pause.clock_ms < commit.clock_ms + TASK.action_timeout_ms
        runner.cancel()


def test_live_cadence():
    hits = []
    ready = Event()

    class Slow(Moving):
        def predict_step(self, frames, instruction, *, reset_cache):
            time.sleep(0.065)
            if not reset_cache:
                assert frames[-2] is self.last
            self.last = frames[-1]
            hits.append(not reset_cache)
            if len(hits) == 10:
                ready.set()
            d, u, _ = super().predict_step(frames, instruction, reset_cache=reset_cache)
            return d, u, {"cache_hit": hits[-1]}

    with LiveRunnerV2(
        Backend(), TASK, VLAPolicy(Slow(CFG)), capture_interval_ms=33
    ) as runner:
        runner.start_task()
        assert ready.wait(3)
        runner.cancel()
        runner.wait_workers(2)
        assert runner.capture_stats["captured_frames"] > len(hits)
        assert sum(hits) / len(hits) >= 0.8


def test_two_step_tap():
    class Tap(Moving):
        def predict_step(self, *args, **kwargs):
            d, u, m = super().predict_step(*args, **kwargs)
            u[1] = 1
            return d, u, m

    backend = Backend()
    policy = VLAPolicy(Tap(replace(CFG, max_commit_steps=2)))
    with LiveRunnerV2(backend, TASK, policy, capture_interval_ms=500) as runner:
        session = runner.start_task()
        end = time.monotonic() + 1
        while not session.interact_attempts and time.monotonic() < end:
            time.sleep(0.005)
        runner.cancel()
        assert session.interact_attempts == 1
        assert any(
            r.step_index == 1 and r.accepted_action.taps
            for r in runner.records
            if r.accepted_action
        )
        assert [(k, t) for k, t, _ in backend.events][-2:] == [
            ("UP", "KEY_DOWN"),
            ("UP", "KEY_UP"),
        ]


def test_boundary(tmp_path):
    root, path = pilot(tmp_path)
    entries = ds.read_json(path)["splits"]["train"][:2]
    for entry, boundary in zip(entries, [125, None]):
        folder = root / entry["episode_id"]
        meta = folder / "meta.json"
        meta.write_text(
            json.dumps(
                dict(
                    ds.read_json(meta),
                    collection_source="dagger",
                    takeover_at_ms=boundary,
                )
            ),
            encoding="utf8",
        )
        for name in ("input_events.jsonl", "trajectory.jsonl"):
            file = folder / name
            rows = recorder._rows(file)
            for row in rows:
                for event in row.get("events_in_window", [row]):
                    if event["at_ms"] < (boundary or 999):
                        event["source"] = "policy"
            file.write_text(
                "".join(json.dumps(r) + chr(10) for r in rows), encoding="utf8"
            )
    manifest = ds.build_dataset_manifest(root, tmp_path / "new" / "manifest.json")
    first, second = [e["episode_id"] for e in entries]
    assert (
        next(e for e in manifest["splits"]["train"] if e["episode_id"] == first)[
            "takeover_at_ms"
        ]
        == 125
    )
    samples = build_vla_samples(manifest, verify_files=True)
    assert not any(s.episode_id == second for s in samples)
    kept = [s for s in samples if s.episode_id == first]
    assert [s.frame_index for s in kept] == [3, 4, 5, 6]
    assert kept[0].frame_paths[0] != kept[0].frame_paths[1]


def test_transient_key(tmp_path):
    backend = Backend()
    backend.controls_os_keys = True
    executor = MultiKeyExecutor()
    runner = SimpleNamespace(
        executor=executor, running=True, held_keys=set(), key_events=executor.key_events
    )

    def sample():
        executor._emit_key(0, "UP", KeyEventType.KEY_DOWN)
        executor._emit_key(1, "UP", KeyEventType.KEY_UP)
        rec.stop.set()
        return {"UP"}

    rec = make(
        tmp_path, backend=backend, policy=SimpleNamespace(decide=walk), sampler=sample
    )
    rec.origin = time.perf_counter_ns()
    rec._poll(runner)
    assert rec.meta["takeover_at_ms"] is None


def test_failed_send_clock():
    def send(key, kind):
        if key == "UP":
            raise OSError()

    ex = MultiKeyExecutor(send)
    ex.event_clock_ms = iter([12, 13]).__next__
    ex._emit_key(10, "LEFT", KeyEventType.KEY_UP)
    with pytest.raises(ExecutorError):
        ex._emit_key(10, "UP", KeyEventType.KEY_UP)
    assert [e.at_ms for e in ex.key_events] == [12, 13]


def test_capture_and_deadlines():
    rows = [
        {"clock_ms": i, "decision_id": i, "rejection_reason": r}
        for i, r in enumerate(["ACTION_EXPIRED", "CHUNK_EXPIRED", "UNAUTHORIZED_TOKEN"])
    ]
    rows.append(
        {
            "clock_ms": 420,
            "warnings": ["INFERENCE_DEADLINE_EXPIRED"],
            "inference_start_ms": 5,
            "emitted_events": [KeyEvent(425, "LEFT", "KEY_UP", True)],
        }
    )
    m = compute_live_telemetry(
        rows,
        [],
        None,
        TASK,
        capture_stats={
            "captured_frames": 31,
            "first_capture_ms": 10,
            "last_capture_ms": 1010,
        },
    )
    assert m["capture_fps"] == 30 and m["stale_drop_rate"] == 1
    assert m["release_latency_ms"]["samples"] == [20]


def test_unsafe_round():
    report = {
        "round_id": "a",
        "error": "unsafe_release",
        "unverified_checkpoint_override": True,
        "runs": [
            {
                "summary": {"outcome_status": "SUCCESS"},
                "os_release_verified": False,
                "spawn_bucket": "edge",
            }
        ],
    }
    row = dagger_eval.compare_closed_loop_rounds([report])["rounds"][0]
    assert (
        row["failure_reasons"] == {"unsafe_release": 1}
        and row["residual_key_incidents"] == 1
    )
    assert row["error"] == "unsafe_release" and row["unverified_checkpoint_override"]
    with pytest.raises(ValueError, match="spawn"):
        dagger_eval.compare_closed_loop_rounds([report], blocked_spawn_buckets=["edge"])
