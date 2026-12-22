"""Stage 3 integration, real-thread protection and Windows adapter contracts."""

from dataclasses import replace
from threading import Event, Lock
import signal
from math import ceil
import time

import numpy as np
import pytest

from yukivla.contracts import (
    ActionIntent, Color, ExecutorGuardState, FaultPoint, KeyEvent, KeyEventType,
    OutcomeStatus, Phase, Reason, RunSummary, Source, TaskConfig,
)
from yukivla.live import LiveRunner
from yukivla.live_backend import PreflightError, PreflightReport
from yukivla.live_scene import LAYOUTS, Live2DEnv, SimLiveBackend
from yukivla.metrics import FrameKeyEvent, Metrics, latency_samples, p95
from yukivla.vision import perceive
from yukivla.win32_backend import Win32Backend, virtual_key


def until(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail("condition did not become true before timeout")
        Event().wait(0.001)


class Gate:
    """Block the worker until the test explicitly releases it."""

    def __init__(self):
        self.entered = Event()
        self.release = Event()

    def block(self):
        self.entered.set()
        if not self.release.wait(5):
            raise TimeoutError("test did not release gate")


class ManualClock:
    def __init__(self):
        self.lock = Lock()
        self.ms = 0

    def __call__(self):
        with self.lock:
            return self.ms * 1_000_000

    def set(self, ms):
        with self.lock:
            assert ms >= self.ms
            self.ms = ms


def clean(runner, backend, reason):
    result = runner.wait(3)
    assert result.reason == reason
    assert result.residual_keys == []
    assert runner.held_keys == backend.env.held_keys == set()
    assert runner.executor.guard_state == ExecutorGuardState.DISARMED_TERMINAL
    assert runner.board.progress.phase == Phase.TERMINATED
    assert [event for record in runner.records for event in record.key_events] == runner.key_events
    return result


def warnings(runner):
    with runner.executor.lock:
        return [warning for record in runner.records for warning in record.warnings]


def key_downs(runner, key):
    with runner.executor.lock:
        return [event for event in runner.key_events
                if event.key == key and event.type == KeyEventType.KEY_DOWN and event.ok]


def test_T02_live_four_combinations():
    metrics = Metrics()
    samples_by_group = {}
    for layout in LAYOUTS:
        for color in Color:
            goal = TaskConfig(target_color=color)
            backend = SimLiveBackend(Live2DEnv(layout, goal=goal))
            with LiveRunner(backend, goal) as runner:
                summary = runner.run()
                clean(runner, backend, Reason.DOOR_OPENED)
                assert summary.outcome_status == OutcomeStatus.SUCCESS
                assert backend.env.opened_doors == {color}
                assert summary.interact_attempts == 1
                assert len(key_downs(runner, goal.interact_key)) == 1
                events = runner.frame_key_events
                taps = [item for item in events if item.event.key == goal.interact_key]
                assert [item.event.type for item in taps] == ["KEY_DOWN", "KEY_UP"]
                assert taps[0].frame_id == taps[1].frame_id
                assert taps[0].captured_at_ms == taps[1].captured_at_ms
                assert taps[1].event.at_ms - taps[0].event.at_ms >= goal.interact_tap_hold_ms
                metrics.add(layout, color, summary, events)
                samples_by_group[layout, color] = sorted(latency_samples(events))
    groups = metrics.groups()
    assert {(item.layout, item.target_color) for item in groups} == {
        (layout, color) for layout in LAYOUTS for color in Color}
    for item in groups:
        assert item.run_count == item.success_count == item.interact_attempts == 1
        assert item.duration_ms[0] > 0
        samples = samples_by_group[item.layout, item.target_color]
        assert item.latency_sample_count == len(samples) >= 4
        assert item.p95_latency_ms == samples[ceil(0.95 * len(samples)) - 1]


@pytest.mark.parametrize("control,reason", [
    ("cancelled", Reason.USER_CANCELLED),
    ("focus_lost", Reason.WINDOW_FOCUS_LOST),
    ("emergency_stop", Reason.EMERGENCY_STOP),
])
def test_T08_live_control_while_moving(control, reason):
    backend = SimLiveBackend(Live2DEnv(speed=0.1))
    gate = Gate()
    backend.capture_hook = lambda frame_id: gate.block() if frame_id == 2 else None
    with LiveRunner(backend) as runner:
        try:
            runner.start_task()
            assert gate.entered.wait(3)
            assert runner.held_keys == {"D"}
            getattr(backend, control).set()
            clean(runner, backend, reason)
            assert not gate.release.is_set()
            assert runner.frame_key_events[-1].captured_at_ms is None
        finally:
            gate.release.set()


@pytest.mark.parametrize("point", list(FaultPoint))
def test_T08_live_backend_faults(point):
    backend = SimLiveBackend()
    backend.inject_fault(point)
    with LiveRunner(backend) as runner:
        summary = runner.run()
        clean(runner, backend, Reason.EXECUTOR_ERROR)
        assert summary.interact_attempts == 0
        failed = [event for event in runner.key_events if not event.ok]
        assert len(failed) == 1
        if point == FaultPoint.ON_TAP_RELEASE:
            assert [(event.type, event.ok) for event in runner.key_events if event.key == "E"] == [
                ("KEY_DOWN", True), ("KEY_UP", False), ("KEY_UP", True)]
            assert runner.frame_key_events[-1].frame_id is None


@pytest.mark.parametrize("block", ["capture", "perception"])
def test_T17_independent_watchdog_drops_late_tick_and_recovers(block):
    backend = SimLiveBackend(Live2DEnv(speed=0.5))
    gate = Gate()
    recovery = Gate()
    if block == "capture":
        backend.capture_hook = lambda frame_id: gate.block() if frame_id == 2 else (
            recovery.block() if frame_id == 3 else None)
    else:
        backend.capture_hook = lambda frame_id: recovery.block() if frame_id == 3 else None

    def vision(frame):
        if block == "perception" and frame.frame_id == 2:
            gate.block()
        return perceive(frame)

    with LiveRunner(backend, perception=vision) as runner:
        try:
            runner.start_task()
            assert gate.entered.wait(3)
            started = time.monotonic()
            assert runner.held_keys == {"D"}
            until(lambda: runner.executor.guard_state == ExecutorGuardState.PAUSED_STALE)
            assert runner.held_keys == backend.env.held_keys == set()
            assert runner.executor.guard_epoch == 1
            assert not gate.release.is_set()
            # The worker stays blocked past the full timeout; repeated watchdog
            # checks must neither increment the generation nor emit another UP.
            until(lambda: time.monotonic() - started >= 0.23)
            assert runner.executor.guard_epoch == 1
            assert len(runner.key_events) == 2
            gate.release.set()
            assert recovery.entered.wait(3)
            assert "STALE_TICK_DROPPED" in warnings(runner)
            assert runner.held_keys == set()
            recovery.release.set()
            clean(runner, backend, Reason.DOOR_OPENED)
            assert any(record.guard_state == "ARMED" and record.guard_epoch == 1
                       for record in runner.records)
        finally:
            gate.release.set()
            recovery.release.set()


@pytest.mark.parametrize("control,reason,status", [
    ("emergency_stop", Reason.EMERGENCY_STOP, OutcomeStatus.CANCELLED),
    ("focus_lost", Reason.WINDOW_FOCUS_LOST, OutcomeStatus.FAILED),
])
def test_T18a_control_interrupts_real_tap_hold(control, reason, status):
    clock = ManualClock()
    backend = SimLiveBackend(Live2DEnv(position=0.32, clock_ns=clock))
    pressed = Event()
    backend.key_hook = lambda key, event: pressed.set() if (key, event) == ("E", "KEY_DOWN") else None
    with LiveRunner(backend, clock_ns=clock) as runner:
        runner.start_task()
        assert pressed.wait(3)
        clock.set(25)
        getattr(backend, control).set()
        summary = clean(runner, backend, reason)
        assert summary.outcome_status == status
        assert summary.aborted_tap_count == 1
        assert summary.interact_attempts == 0
        assert not runner.board.progress.waiting_confirm
        assert [(event.at_ms, event.key, event.type) for event in runner.key_events] == [
            (0, "E", "KEY_DOWN"), (25, "E", "KEY_UP")]
        assert runner.frame_key_events[-1].frame_id is None


@pytest.mark.parametrize("opened", [True, False])
def test_T18b_stale_during_tap_and_no_reentry(opened):
    clock = ManualClock()
    env = Live2DEnv(position=0.32, clock_ns=clock, open_on_interact=opened)
    backend = SimLiveBackend(env)
    first, second = Gate(), Gate()
    pressed = Event()

    def frame_hook(frame):
        if frame.frame_id == 1:
            first.block()
        if frame.frame_id == 2:
            second.block()
        return frame

    backend.frame_hook = frame_hook

    def key_hook(key, event):
        if (key, event) == ("E", "KEY_DOWN"):
            env.set_prompt_enabled(False)
            pressed.set()

    backend.key_hook = key_hook
    with LiveRunner(backend, clock_ns=clock) as runner:
        try:
            runner.start_task()
            assert first.entered.wait(3)
            clock.set(170)
            first.release.set()
            assert pressed.wait(3)
            with runner.executor.lock:
                assert runner.pending_tap is not None
                assert runner.pending_tap.due_at_ms == 220
            clock.set(200)
            until(lambda: runner.executor.guard_state == ExecutorGuardState.PAUSED_STALE)
            assert runner.held_keys == backend.env.held_keys == set()
            assert runner.executor.guard_epoch == 1
            assert runner.board.progress.aborted_tap_count == 1
            assert runner.board.progress.interact_attempts == 0
            assert not runner.board.progress.waiting_confirm
            assert [(event.at_ms, event.type) for event in runner.key_events] == [
                (170, "KEY_DOWN"), (200, "KEY_UP")]
            assert "INTERRUPTED_BY_STALE_PAUSE" in warnings(runner)
            assert runner.frame_key_events[-1].frame_id is None
            assert second.entered.wait(3)
            clock.set(201)
            second.release.set()
            until(lambda: runner.executor.guard_state == ExecutorGuardState.ARMED)
            with runner.executor.lock:
                assert runner.board.progress.phase == Phase.WAITING_PROMPT
                assert runner.board.observation.opened_doors == ((Color.BLUE,) if opened else ())
                assert not runner.board.observation.interact_prompt_visible
                assert len(key_downs(runner, "E")) == 1
            runner.cancel()
            clean(runner, backend, Reason.USER_CANCELLED)
        finally:
            first.release.set()
            second.release.set()


@pytest.mark.parametrize("new_session", [True, False])
def test_T18c_delayed_callback_cannot_release_current_direction(new_session):
    clock = ManualClock()
    goal = TaskConfig(interact_tap_hold_ms=300)
    env = Live2DEnv(position=0.32, clock_ns=clock, open_on_interact=False, goal=goal)
    backend = SimLiveBackend(env)
    next_capture, following_capture = Gate(), Gate()

    def block_recovery(frame_id):
        if frame_id == 2:
            next_capture.block()
        elif frame_id == 3:
            following_capture.block()

    backend.capture_hook = block_recovery
    with LiveRunner(backend, goal, clock_ns=clock) as runner:
        try:
            runner.start_task()
            until(lambda: runner.pending_tap is not None)
            with runner.executor.lock:
                old = runner.pending_tap
                old_board = runner.board
            if new_session:
                clock.set(25)
                runner.cancel()
                clean(runner, backend, Reason.USER_CANCELLED)
                env.reset()
                runner.start_task()
                assert runner.board is not old_board
                assert runner.executor.session_id == old.authorization.session_id + 1
                assert next_capture.entered.wait(3)
            else:
                clock.set(200)
                until(lambda: runner.executor.guard_state == ExecutorGuardState.PAUSED_STALE)
                assert next_capture.entered.wait(3)
                env.set_position(0)
                clock.set(201)
                next_capture.release.set()
                assert following_capture.entered.wait(3)
                assert runner.executor.session_id == old.authorization.session_id
                assert runner.executor.guard_epoch == old.authorization.guard_epoch + 1

            with runner.executor.lock:
                before = runner.board.progress
                assert runner.held_keys == {"D"}
                assert not runner.complete_tap(old)
                assert "STALE_CALLBACK_DROPPED" in runner.records[-1].warnings
                assert not runner.submit_intent(old.authorization, ActionIntent.WAIT, old.frame_id)
                assert "STALE_TICK_DROPPED" in runner.records[-1].warnings
                assert runner.held_keys == backend.env.held_keys == {"D"}
                assert runner.board.progress == before
            runner.cancel()
            clean(runner, backend, Reason.USER_CANCELLED)
        finally:
            next_capture.release.set()
            following_capture.release.set()


def test_old_blocked_session_cannot_publish_or_fail_new_session():
    backend = SimLiveBackend(Live2DEnv(speed=0.1))
    old_gate, new_gate = Gate(), Gate()

    def old_capture(frame_id):
        if frame_id == 2:
            old_gate.block()
            raise OSError("late capture failure")

    backend.capture_hook = old_capture
    with LiveRunner(backend) as runner:
        try:
            runner.start_task()
            assert old_gate.entered.wait(3)
            runner.cancel()
            clean(runner, backend, Reason.USER_CANCELLED)
            backend.capture_hook = lambda frame_id: new_gate.block() if frame_id == 2 else None
            backend.env.reset()
            runner.start_task()
            assert new_gate.entered.wait(3)
            with runner.executor.lock:
                before = runner.board.progress
            old_gate.release.set()
            until(lambda: "STALE_TICK_DROPPED" in warnings(runner))
            with runner.executor.lock:
                assert runner.board.progress == before
                assert runner.held_keys == {"D"}
                assert runner.running
            runner.cancel()
            clean(runner, backend, Reason.USER_CANCELLED)
        finally:
            old_gate.release.set()
            new_gate.release.set()


def test_total_timeout_while_capture_blocked_and_signal_restoration():
    backend = SimLiveBackend()
    gate = Gate()
    backend.capture_hook = lambda _: gate.block()
    goal = TaskConfig(total_timeout_ms=60)
    previous = {signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)}
    with LiveRunner(backend, goal) as runner:
        try:
            assert runner.run().reason == Reason.TOTAL_TIMEOUT
            clean(runner, backend, Reason.TOTAL_TIMEOUT)
            assert gate.entered.is_set()
            assert not gate.release.is_set()
            assert all(signal.getsignal(signum) == handler for signum, handler in previous.items())
        finally:
            gate.release.set()


def test_failed_compensation_is_reported_and_blocks_restart():
    backend = SimLiveBackend(Live2DEnv(position=0.32))
    original = backend.send_key

    def send(key, event):
        if event == KeyEventType.KEY_UP:
            raise OSError("release failed")
        original(key, event)

    backend.send_key = send
    with LiveRunner(backend) as runner:
        result = runner.run()
        assert result.reason == Reason.EXECUTOR_ERROR
        assert result.residual_keys == ["E"]
        assert runner.held_keys == backend.env.held_keys == {"E"}
        with pytest.raises(RuntimeError):
            runner.start_task()
        # Restore the simulator for process-level cleanup.
        runner.executor.key_backend = original


def test_uncertain_press_is_compensated_or_reported():
    backend = SimLiveBackend()
    original = backend.send_key

    def uncertain(key, event):
        if event == KeyEventType.KEY_DOWN:
            original(key, event)
        raise OSError("injection outcome unknown")

    backend.send_key = uncertain
    with LiveRunner(backend) as runner:
        result = runner.run()
        assert result.reason == Reason.EXECUTOR_ERROR
        assert result.residual_keys == ["D"]
        assert runner.held_keys == set()
        assert backend.env.held_keys == {"D"}
        with pytest.raises(RuntimeError):
            runner.start_task()
        runner.executor.key_backend = original



class MockWin32:
    def __init__(self):
        self.windowed = True
        self.rect = (0, 0, 400, 220)
        self.dpi = True
        self.foreground = 42
        self.capture = np.zeros((220, 400, 3), dtype=np.uint8)
        self.permission = True
        self.hotkey = True
        self.emergency = False
        self.calls = []
        self.result = 1

    def is_windowed(self, hwnd):
        return self.windowed

    def client_rect(self, hwnd):
        return self.rect

    def dpi_valid(self, hwnd):
        return self.dpi

    def foreground_window(self):
        return self.foreground

    def capture_client(self, hwnd):
        if isinstance(self.capture, Exception):
            raise self.capture
        return self.capture

    def input_allowed(self, hwnd):
        return self.permission

    def register_emergency_hotkey(self):
        return self.hotkey

    def emergency_stopped(self):
        return self.emergency

    def send_input(self, vk, flags):
        self.calls.append((vk, flags))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    def close(self):
        self.calls.append("closed")


@pytest.mark.parametrize("attribute,value,failure", [
    ("windowed", False, "windowed"),
    ("rect", (0, 0, 0, 220), "client_rect"),
    ("dpi", False, "dpi"),
    ("foreground", 13, "focused"),
    ("capture", OSError("denied"), "capture_allowed"),
    ("capture", np.zeros((1, 1, 3), dtype=np.uint8), "capture_allowed"),
    ("permission", False, "input_allowed"),
    ("hotkey", False, "emergency_stop_available"),
])
def test_win32_preflight_each_failure(attribute, value, failure):
    api = MockWin32()
    setattr(api, attribute, value)
    backend = Win32Backend(42, api)
    assert failure in backend.preflight().failures
    with LiveRunner(backend) as runner:
        with pytest.raises(PreflightError):
            runner.start_task()
    assert api.calls == []


def test_win32_preflight_success_capture_input_focus_and_stop():
    api = MockWin32()
    with Win32Backend(42, api) as backend:
        assert backend.preflight() == PreflightReport(True, True, True, True, True, True, True)
        frame = backend.capture_frame(7, 100)
        assert (frame.frame_id, frame.captured_at_ms, frame.source) == (7, 100, Source.LIVE)
        assert frame.image is api.capture
        backend.send_key("a", KeyEventType.KEY_DOWN)
        backend.send_key("A", KeyEventType.KEY_UP)
        backend.send_key("LEFT", KeyEventType.KEY_DOWN)
        backend.send_key("LEFT", KeyEventType.KEY_UP)
        assert api.calls == [(65, 0), (65, 2), (0x25, 1), (0x25, 3)]
        api.foreground = 999
        assert not backend.is_focused()
        with pytest.raises(OSError):
            backend.send_key("D", KeyEventType.KEY_DOWN)
        backend.send_key("D", KeyEventType.KEY_UP)
        assert api.foreground == 999
        assert api.calls[-1] == (68, 2)
        assert not backend.is_emergency_stopped()
        api.emergency = True
        assert backend.is_emergency_stopped()
        backend.cancelled.set()
        assert backend.is_cancelled()
    assert api.calls[-1] == "closed"


@pytest.mark.parametrize("result", [0, OSError("SendInput error")])
def test_win32_input_error_propagates(result):
    api = MockWin32()
    api.result = result
    backend = Win32Backend(42, api)
    with pytest.raises(OSError):
        backend.send_key("E", KeyEventType.KEY_DOWN)
    assert api.calls == [(69, 0)]
    api.capture = OSError("capture error")
    with pytest.raises(OSError, match="capture error"):
        backend.capture_frame(1, 0)
    with pytest.raises(ValueError):
        virtual_key("invalid")


@pytest.mark.parametrize("values,expected", [
    ([], None), ([42], 42), (list(range(1, 21)), 19), (list(range(21, 0, -1)), 20),
])
def test_metrics_nearest_rank_p95(values, expected):
    assert p95(values) == expected


def test_metrics_groups_and_frame_attribution():
    events = [
        FrameKeyEvent(KeyEvent(120, "E", "KEY_DOWN", True), 1, 100),
        FrameKeyEvent(KeyEvent(170, "E", "KEY_UP", True), 1, 100),
        FrameKeyEvent(KeyEvent(200, "E", "KEY_UP", False), 1, 100),
        FrameKeyEvent(KeyEvent(300, "E", "KEY_UP", True), None, None),
    ]
    assert latency_samples(events) == [20, 70]
    summary = RunSummary("a", 1, 200, 1, 0, "SUCCESS", "DOOR_OPENED", [])
    metrics = Metrics()
    metrics.add("red_left", Color.BLUE, summary, events)
    metrics.add("red_left", Color.BLUE, replace(summary, duration_ms=300,
                outcome_status=OutcomeStatus.CANCELLED, reason=Reason.USER_CANCELLED), [])
    metrics.add("blue_left", Color.RED, summary, [])
    empty, populated = metrics.groups()
    assert empty.p95_latency_ms is None
    assert populated.run_count == 2 and populated.success_count == 1
    assert populated.interact_attempts == 2
    assert populated.duration_ms == (200, 300)
    assert populated.latency_sample_count == 2 and populated.p95_latency_ms == 70
