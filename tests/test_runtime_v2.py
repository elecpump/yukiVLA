from dataclasses import replace
from threading import Event
import time
from types import SimpleNamespace

import numpy as np
import pytest

from yukivla.contracts import (
    EOFPolicy, FramePacket, KeyEventType, OutcomeStatus, PerceptionStatus, Source,
)
from yukivla.contracts_v2 import (
    ActionChunk, ActionSpec, DecisionToken, KeyTapSpec, PolicyOutput, RunSummaryV2,
    SceneObservation, TaskSpec, TickLogRecordV2, VerificationResult, VerificationStatus,
)
from yukivla.live_backend import PreflightReport
from yukivla.runtime_v2 import CapturedSample, FrameRingBuffer, LiveRunnerV2, _SessionV2

TASK = TaskSpec(1000, 1000, 1000, 1000, "walk", "move", "move1",
                ("LEFT", "RIGHT", "UP", "Z"), (("LEFT", "RIGHT"),),
                200, 3000, 20, 3, 500, EOFPolicy.STOP_ON_EOF)
PENDING = VerificationResult(VerificationStatus.PENDING, None, None, None, {})
STOP = PolicyOutput(None, stop_requested=True)
DOWN, UP = KeyEventType.KEY_DOWN, KeyEventType.KEY_UP


def packet(i, t):
    return FramePacket(i, t, Source.LIVE, np.zeros((8, 8, 3), dtype=np.uint8))


def scene(frame, failed=False):
    return SceneObservation(frame.frame_id, frame.captured_at_ms, frame.source,
                            PerceptionStatus.FAILED if failed else PerceptionStatus.OK,
                            "BLACK_FRAME" if failed else None, (), False, (), {})


class Backend:
    focused = True
    emergency = cancelled = False
    capture_frame = staticmethod(packet)

    def __init__(self):
        self.events = []
        self.down = Event()
        self.up = Event()

    def preflight(self):
        return PreflightReport(*([True] * 7))

    def send_key(self, key, kind):
        self.events.append((key, kind, time.monotonic()))
        (self.up if kind == UP else self.down).set()

    def is_focused(self):
        return self.focused

    def is_emergency_stopped(self):
        return self.emergency

    def is_cancelled(self):
        return self.cancelled


def output(i, frame, steps=None):
    steps = steps or (ActionSpec(("RIGHT",), (), "walk", frame.captured_at_ms + 1500),)
    return PolicyOutput(ActionChunk(f"chunk{i}", i, frame.frame_id, frame.captured_at_ms,
                                    steps[-1].valid_until_ms, steps))


def walk(data):
    return output(data.progress_snapshot["decision_id"], data.frames[-1])


def check_logs(session):
    assert session.records
    for rec in session.records:
        assert TickLogRecordV2.from_json(rec.to_json()) == rec
    assert RunSummaryV2.from_json(session.summary.to_json()) == session.summary


@pytest.fixture
def make():
    runners = []

    def create(task=TASK, decide=walk, backend=None, **kwargs):
        runner = LiveRunnerV2(backend or Backend(), task, SimpleNamespace(decide=decide), **kwargs)
        runners.append(runner)
        return runner

    yield create
    for runner in runners:
        runner.close()
        if runner._session:
            check_logs(runner._session)
            assert [e for r in runner.records for e in r.emitted_events] == runner.key_events


def test_ring_bounds_and_order():
    with pytest.raises(ValueError):
        FrameRingBuffer(0)
    ring = FrameRingBuffer(2)
    for i, t in [(1, 0), (2, 1), (3, 1)]:
        assert ring.push(CapturedSample(packet(i, t), None, t))
    for i, t in [(2, 2), (3, 2), (4, 0)]:
        assert not ring.push(CapturedSample(packet(i, t), None, t))
    assert len(ring) == 2 and ring.latest().frame.frame_id == 3
    assert [s.frame.frame_id for s in ring.recent(5)] == [2, 3]
    ring.clear()
    assert not ring.recent(1) and ring.latest() is None
    assert ring.push(CapturedSample(packet(1, 0), None, 0))


def success(data):
    return VerificationResult(VerificationStatus.VERIFIED_SUCCESS, "seen", data.frame.frame_id,
                              data.clock_ms, {"marker": True})


@pytest.mark.parametrize("stage,budget", [
    ("capture", "observation"), ("perception", "observation"),
    ("policy", "inference"), ("verifier", "inference"),
    ("policy", "decision"), ("policy", "action"),
])
def test_watchdog_during_500ms_stall(make, stage, budget):
    backend = Backend()
    entered, returned, submitted = Event(), Event(), Event()
    starts = []

    def stall(where):
        if stage == where and backend.down.is_set() and not entered.is_set():
            starts.append(time.monotonic())
            entered.set()
            time.sleep(0.5)
            returned.set()
            return True
        return False

    def capture(i, t):
        stall("capture")
        return packet(i, t)

    def perceive(frame):
        stall("perception")
        return scene(frame)

    def verify(data):
        return success(data) if stall("verifier") else PENDING

    def decide(data):
        if stall("policy") or not entered.is_set():
            return walk(data)
        return STOP

    backend.capture_frame = capture
    task = replace(TASK, **{budget + "_timeout_ms": 100})
    runner = make(task, decide, backend, perception=perceive, verifier=SimpleNamespace(verify=verify))
    submit = runner.submit_decision

    def observe_submit(*args, **kwargs):
        result = submit(*args, **kwargs)
        if returned.is_set():
            submitted.set()
        return result

    runner.submit_decision = observe_submit
    session = runner.start_task()
    assert entered.wait(1)
    assert backend.up.wait(0.3) and not returned.is_set()
    assert backend.events[1][2] - starts[0] < 0.3
    assert runner.executor.guard_epoch == 1
    assert any(budget.upper() + "_DEADLINE_EXPIRED" in r.warnings for r in runner.records)
    if budget in ("decision", "action", "inference"):
        assert session.last_sample_frame_id > 2
    assert submitted.wait(1)
    assert runner.running and not runner.held_keys
    assert [(k, t) for k, t, _ in backend.events] == [("RIGHT", DOWN), ("RIGHT", UP)]
    if budget in ("inference", "decision", "action"):
        assert any(r.rejection_reason == "STALE_TOKEN_DROPPED" for r in runner.records)


@pytest.fixture
def manual(make):
    # Drive stage 3 and watchdog rounds at exact boundary times without worker races.
    clock = SimpleNamespace(ms=0)
    runner = make(clock_ns=lambda: clock.ms * 1_000_000)
    sid, _, _ = runner.executor.start_session()
    session = _SessionV2(sid, 0, TASK, FrameRingBuffer())
    runner._session = session

    def submit(i=1, steps=None, result=None, captured=0):
        token = DecisionToken(sid, runner.executor.guard_epoch, i, i, captured, 0)
        return runner.submit_decision(session, token, output(i, packet(i, captured), steps),
                                      result, captured, clock.ms)

    def advance(ms):
        clock.ms = ms
        with runner.executor.lock:
            runner._protection_round_locked(session)

    return runner, session, clock, submit, advance


def test_reverse_order_and_old_verification(manual):
    runner, session, _, submit, _ = manual
    assert submit(2)
    assert not submit(1, (ActionSpec(("LEFT",), (), "old", 200),))
    assert not submit(1, result=VerificationResult(VerificationStatus.VERIFIED_SUCCESS,
                                                   "seen", 1, 0, {"proof": True}))
    assert runner.records[-1].rejection_reason == "OUT_OF_ORDER_DECISION_DROPPED"
    assert runner.held_keys == {"RIGHT"} and session.summary is None
    assert len(runner.key_events) == 1


HORIZON = tuple(ActionSpec((key,), (), f"s{i}", (i + 1) * 50)
                for i, key in enumerate(("RIGHT", "LEFT", "UP", "Z")))


@pytest.mark.parametrize("start,accepted", [(0, [0, 1]), (50, [1]), (100, [])])
def test_horizon_skip_and_cap(manual, start, accepted):
    runner, _, clock, submit, advance = manual
    clock.ms = start
    assert submit(steps=HORIZON) == bool(accepted)
    if start == 0:
        assert runner.held_keys == {"RIGHT"}
        advance(50)
    if accepted:
        assert runner.held_keys == {"LEFT"}
    advance(100)
    advance(200)
    assert not runner.held_keys
    assert [r.step_index for r in runner.records if r.accepted_action] == accepted


def test_new_chunk_overwrites_remaining_steps(manual):
    runner, _, clock, submit, advance = manual
    assert submit(steps=HORIZON)
    clock.ms = 30
    assert submit(2, (ActionSpec(("UP",), (), "replacement", 150),))
    advance(60)
    assert runner.held_keys == {"UP"}
    assert all(e.key != "LEFT" for e in runner.key_events)


def test_action_budget_is_for_whole_chunk(manual):
    runner, session, _, submit, advance = manual
    session.task = replace(TASK, action_timeout_ms=60)
    assert submit(steps=HORIZON)
    advance(50)
    assert runner.held_keys == {"LEFT"}
    advance(60)
    assert not runner.held_keys


@pytest.mark.parametrize("budget", ["inference", "decision", "observation"])
def test_commit_rechecks_before_watchdog_and_recovers(manual, budget):
    runner, session, clock, submit, _ = manual
    session.task = replace(TASK, **{budget + "_timeout_ms": 40})
    assert submit()
    clock.ms = 40
    assert not submit(2)
    assert not runner.held_keys and runner.executor.guard_epoch == 1
    assert runner.executor.resume_armed()
    session.last_sample_captured_at_ms = 40
    assert submit(3, captured=40)


def test_tap_rejection_and_log_provenance(manual):
    runner, session, clock, submit, advance = manual
    assert submit()
    clock.ms = 10
    tap = KeyTapSpec("Z", 20, "jump")
    assert not submit(2, (ActionSpec((), (tap,), "late", 29),))
    assert runner.records[-1].rejection_reason == "INSUFFICIENT_TIME_FOR_TAP"
    assert runner.held_keys == {"RIGHT"}
    assert submit(3, (ActionSpec(("RIGHT",), (tap,), "ok", 100),))
    session.last_sample_captured_at_ms = 25
    advance(30)
    assert runner.records[-1].source_capture_times == (0,)
    assert session.interact_attempts == 1 and runner.held_keys == {"RIGHT"}


@pytest.mark.parametrize("control,reason", [
    ("focused", "WINDOW_FOCUS_LOST"), ("emergency", "EMERGENCY_STOP"),
    ("cancelled", "USER_CANCELLED"), ("close", "USER_CANCELLED"),
])
def test_controls(make, control, reason):
    runner = make()
    runner.start_task()
    assert runner.backend.down.wait(1)
    if control == "close":
        runner.close()
        runner.close()
        with pytest.raises(RuntimeError):
            runner.start_task()
    else:
        setattr(runner.backend, control, control != "focused")
    assert runner.wait(1).reason == reason
    assert not runner.held_keys


def test_failed_perception_while_policy_blocked(make):
    blocked, resume = Event(), Event()

    def decide(data):
        if data.progress_snapshot["decision_id"] == 2:
            blocked.set()
            resume.wait(1)
        return walk(data)

    runner = make(decide=decide, perception=lambda f: scene(f, blocked.is_set()))
    runner.start_task()
    try:
        assert blocked.wait(1) and runner.backend.up.wait(0.3)
        assert not runner.held_keys
        assert "BLACK_FRAME" in runner.records[-1].warnings
    finally:
        resume.set()


def test_session_isolation(make):
    runner = make()
    old = runner.start_task()
    assert runner.backend.down.wait(1)
    runner.cancel()
    check_logs(old)
    runner.backend.down.clear()
    current = runner.start_task()
    assert runner.backend.down.wait(1)
    with runner.executor.lock:
        assert current.buffer is not old.buffer
        assert current.buffer.recent(8)[0].frame.frame_id == 1
        before = runner.records
        token = DecisionToken(old.session_id, 0, 1, 1, 0, 0)
        assert not runner.submit_decision(old, token, STOP, None, 0, 0)
        assert runner.records == before and runner.held_keys == {"RIGHT"}
        assert current.summary is None and old.stale_drops == [(1, "STALE_SESSION_DROPPED")]


@pytest.mark.parametrize("persistent", [False, True])
def test_failed_release_overrides_focus_loss(make, persistent):
    backend = Backend()
    send = backend.send_key
    failed = False

    def fail(key, kind):
        nonlocal failed
        if kind == UP and (persistent or not failed):
            failed = True
            raise OSError("release failed")
        send(key, kind)

    backend.send_key = fail
    runner = make(backend=backend)
    runner.start_task()
    assert backend.down.wait(1)
    backend.focused = False
    summary = runner.wait(1)
    assert summary.outcome_status == OutcomeStatus.FAILED and summary.reason == "EXECUTOR_ERROR"
    assert summary.uncertain_keys == summary.residual_keys == (("RIGHT",) if persistent else ())
    if persistent:
        with pytest.raises(RuntimeError):
            runner.start_task()
        with pytest.raises(RuntimeError):
            runner.executor.start_session()


def test_image_only_stop_then_verified_success(make):
    history = []

    def decide(data):
        assert data.observation is None
        history.append(data.frames)
        return STOP

    def verify(data):
        assert data.observation is None
        return success(data) if len(history) == 2 else PENDING

    runner = make(decide=decide, perception=None, verifier=SimpleNamespace(verify=verify))
    runner.start_task()
    summary = runner.wait(1)
    assert summary.outcome_status == OutcomeStatus.SUCCESS
    assert summary.verifier_result.status == VerificationStatus.VERIFIED_SUCCESS
    assert len(history[-1]) == 2 and history[0][-1] is history[1][0]
    assert all(isinstance(f, FramePacket) for f in history[-1])
    assert all(r.outcome_status == OutcomeStatus.RUNNING and "POLICY_STOP_REQUESTED" in r.warnings
               for r in runner.records[:-1])
    assert not runner.key_events

def test_stop_aborts_tap_without_success(manual):
    runner, session, _, submit, _ = manual
    assert submit(steps=(ActionSpec(("RIGHT",), (KeyTapSpec("Z", 50, "jump"),), "walk", 100),))
    token = DecisionToken(1, 0, 2, 2, 0, 0)
    assert runner.submit_decision(session, token, STOP, None, 0, 0)
    assert not runner.held_keys and not runner.executor.active_taps
    assert runner.running and session.summary is None
    assert session.aborted_tap_count == 1
    runner.cancel()
    assert runner.wait().outcome_status == OutcomeStatus.CANCELLED


def test_chunk_cannot_extend_source_time(manual):
    runner, session, clock, _, _ = manual
    clock.ms = 10
    token = DecisionToken(1, 0, 1, 1, 0, 0)
    assert not runner.submit_decision(session, token, output(1, packet(1, 10)), None, 0, 10)
    assert runner.records[-1].rejection_reason == "CHUNK_TOKEN_MISMATCH"
    assert not runner.key_events


def test_expired_second_step_not_backfilled(manual):
    runner, _, _, submit, advance = manual
    assert submit(steps=HORIZON)
    advance(110)
    assert [e.key for e in runner.key_events] == ["RIGHT", "RIGHT"]
    assert not runner.held_keys


def test_rejected_second_step_releases_first(manual):
    runner, _, _, submit, advance = manual
    second = ActionSpec((), (KeyTapSpec("Z", 20, "jump"),), "late", 60)
    assert submit(steps=(HORIZON[0], second))
    advance(50)
    assert runner.records[-1].rejection_reason == "INSUFFICIENT_TIME_FOR_TAP"
    assert not runner.held_keys


def test_pause_failed_release_locks_out(manual):
    runner, session, _, submit, advance = manual
    assert submit()

    def fail(key, kind):
        raise OSError("cannot release")

    runner.executor.key_backend = fail
    advance(1000)
    assert session.summary.reason == "EXECUTOR_ERROR"
    assert session.summary.residual_keys == session.summary.uncertain_keys == ("RIGHT",)
    with pytest.raises(RuntimeError):
        runner.start_task()


def test_verification_failure(make):
    failure = VerificationResult(VerificationStatus.VERIFIED_FAILURE, "wrong target", None, None, {})
    runner = make(verifier=SimpleNamespace(verify=lambda data: failure))
    runner.start_task()
    summary = runner.wait(1)
    assert summary.outcome_status == OutcomeStatus.FAILED
    assert summary.verifier_result == failure and not runner.key_events
