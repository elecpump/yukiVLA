"""Live scheduling with independent protection and interruptible key taps."""

import argparse
import atexit
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
import json
import signal
from threading import Event, Thread, current_thread, main_thread
import time

from .contracts import (
    ActionIntent, Color, ExecutorGuardState, FramePacket, KeyEvent, KeyEventType,
    Observation, OutcomeStatus, Phase, Reason, RunSummary, Source, TaskConfig,
    TaskOutcome,
)
from .executor import Authorization, Executor, ExecutorError, PendingTap
from .live_backend import LiveBackend, PreflightError
from .live_scene import LAYOUTS, Live2DEnv, SimLiveBackend
from .metrics import FrameKeyEvent, Metrics
from .scheduler import Scheduler
from .vision import perceive


class _LiveExecutor(Executor):
    """Use the actual emission clock and retain frame attribution per call."""

    def __init__(self, backend: LiveBackend, clock: Callable[[], int]):
        super().__init__(backend.send_key)
        self.clock = clock
        self.frame_events: list[FrameKeyEvent] = []
        self.trigger: tuple[int, int] | None = None
        self.uncertain_keys: set[str] = set()

    def start_session(self) -> Authorization:
        if self.uncertain_keys:
            raise RuntimeError("previous session has unconfirmed key releases")
        authorization = super().start_session()
        self.frame_events = []
        self.trigger = None
        return authorization

    @property
    def residual_keys(self) -> set[str]:
        return self.held_keys | self.uncertain_keys

    def _key(self, at_ms, key, event_type, fault_point):
        count = len(self.key_events)
        try:
            super()._key(at_ms, key, event_type, fault_point)
            if event_type == KeyEventType.KEY_UP:
                self.uncertain_keys.discard(key)
        except BaseException:
            # The backend may fail after injection. Keep uncertainty separate
            # from the set updated by successful key events.
            if event_type == KeyEventType.KEY_DOWN:
                self.uncertain_keys.add(key)
            raise
        finally:
            if len(self.key_events) > count:
                event = self.key_events[-1]
                event = KeyEvent(self.clock(), event.key, event.type, event.ok)
                self.key_events[-1] = event
                frame_id, captured = self.trigger or (None, None)
                self.frame_events.append(FrameKeyEvent(event, frame_id, captured))

    def _release_all(self, at_ms, goal):
        ok = True
        for key in sorted(self.residual_keys):
            try:
                self._release(at_ms, key, goal)
            except ExecutorError:
                ok = False
        return ok

    def submit(self, authorization, at_ms, intent, goal, frame_id):
        tap = super().submit(authorization, at_ms, intent, goal, frame_id)
        if tap is not None:
            emitted = self.key_events[-1].at_ms
            return replace(tap, submitted_at_ms=emitted,
                           due_at_ms=emitted + goal.interact_tap_hold_ms)
        return None


@dataclass(slots=True)
class _Session:
    session_id: int
    origin_ns: int
    done: Event = field(default_factory=Event)
    wake_tap: Event = field(default_factory=Event)
    cancel: Event = field(default_factory=Event)
    inflight_since_ms: int | None = None
    summary: RunSummary | None = None


class LiveRunner(Scheduler):
    """Run one pull-based capture/decision worker and an independent watchdog.

    All scheduler rounds and input changes share Executor.lock. The only frame
    in flight is local to the worker; perception and tap waits never hold the
    lock. A blocked worker can outlive a terminal session but its token cannot
    authorize any action in a later session.
    """

    def __init__(self, backend: LiveBackend, goal: TaskConfig | None = None, *,
                 perception: Callable[[FramePacket], Observation] = perceive,
                 clock_ns: Callable[[], int] = time.monotonic_ns,
                 frame_interval_ms: int = 15, watchdog_interval_ms: int = 2):
        if frame_interval_ms <= 0 or watchdog_interval_ms <= 0:
            raise ValueError("poll intervals must be positive")
        self.backend = backend
        self.default_goal = goal or TaskConfig()
        self.perception = perception
        self.clock_ns = clock_ns
        self.frame_interval_ms = frame_interval_ms
        self.watchdog_interval_ms = watchdog_interval_ms
        self._session: _Session | None = None
        self.executor = _LiveExecutor(backend, self._now)
        self._closed = False
        atexit.register(self.close)

    def _now(self) -> int:
        assert self._session is not None
        return (self.clock_ns() - self._session.origin_ns) // 1_000_000

    @property
    def running(self) -> bool:
        return self._session is not None and super().running

    @property
    def frame_key_events(self) -> list[FrameKeyEvent]:
        with self.executor.lock:
            return list(self.executor.frame_events)

    def start_task(self, goal: TaskConfig | None = None, task_id: str = "live") -> _Session:
        with self.executor.lock:
            if self._closed or self.running or self.executor.residual_keys:
                raise RuntimeError("runner must be open with no active task or held keys")
        report = self.backend.preflight()
        if not report.ok:
            raise PreflightError(report)
        with self.executor.lock:
            if self._closed:
                raise RuntimeError("runner is closed")
            super().start_task(goal or self.default_goal, task_id)
            session = _Session(self.executor.session_id, self.clock_ns())
            self._session = session
            try:
                Thread(target=self._watchdog, args=(session,), daemon=True,
                       name=f"live-watchdog-{session.session_id}").start()
                Thread(target=self._worker, args=(session,), daemon=True,
                       name=f"live-worker-{session.session_id}").start()
            except BaseException:
                self._begin_round()
                self._fail(Reason.EXECUTOR_ERROR)
                self._record()
                raise
            return session

    def _active(self, session: _Session) -> bool:
        return self._session is session and self.running

    def _record(self) -> None:
        self.clock_ms = max(self.clock_ms, self._now())
        super()._record()
        session = self._session
        if session is not None and self.summary is not None:
            session.summary = self.summary
            session.done.set()

    def _finish(self, outcome: TaskOutcome) -> None:
        super()._finish(outcome)
        if self.summary is not None:
            self.clock_ms = self._now()
            self.summary = replace(
                self.summary, duration_ms=self.clock_ms,
                residual_keys=sorted(self.executor.residual_keys))
        self._session.wake_tap.set()

    def _pause_stale(self, *, preserve_phase=False) -> None:
        if self.executor.guard_state == ExecutorGuardState.ARMED:
            super()._pause_stale(preserve_phase=preserve_phase)
            self._session.wake_tap.set()
        elif not preserve_phase and self.running:
            self._update_progress(target_lost_anchor_ms=None, phase=Phase.PAUSED_STALE)

    def _submit(self, authorization, intent, frame_id) -> bool:
        if not self.executor.authorized(authorization):
            self._warnings.append("STALE_TICK_DROPPED")
            return False
        if self.pending_tap is not None:
            raise RuntimeError("cannot submit while a tap is pending")
        obs = self.board.observation
        self.executor.trigger = (frame_id, obs.captured_at_ms)
        try:
            self.pending_tap = self.executor.submit(
                authorization, self.clock_ms, intent, self.board.goal, frame_id)
        except ExecutorError:
            self.executor.trigger = None
            self._fail(Reason.EXECUTOR_ERROR)
            return False
        finally:
            self.executor.trigger = None
        if self.pending_tap is not None:
            self._session.wake_tap.clear()
        return True

    def _complete_tap(self, tap: PendingTap) -> bool:
        if not self.executor.authorized(tap.authorization) or self.pending_tap != tap:
            self._warnings.append("STALE_CALLBACK_DROPPED")
            return False
        self.executor.trigger = (tap.frame_id, self.board.observation.captured_at_ms)
        try:
            self.executor.complete(tap, self.clock_ms, self.board.goal)
        except ExecutorError:
            self.executor.trigger = None
            self.pending_tap = None
            self._fail(Reason.EXECUTOR_ERROR)
            return False
        finally:
            self.executor.trigger = None
        self.pending_tap = None
        self.clock_ms = self.executor.key_events[-1].at_ms
        self._update_progress(
            interact_attempts=self.board.progress.interact_attempts + 1,
            last_interact_frame_id=tap.frame_id,
            last_interact_submitted_at_ms=tap.submitted_at_ms,
            last_interact_completed_at_ms=self.clock_ms,
            waiting_confirm=True, phase=Phase.WAITING_CONFIRM,
        )
        return True

    def _check_controls(self, session: _Session) -> bool:
        if self.clock_ms >= self.board.goal.total_timeout_ms:
            self._fail(Reason.TOTAL_TIMEOUT)
        elif self.backend.is_emergency_stopped():
            self._finish(TaskOutcome(OutcomeStatus.CANCELLED, Reason.EMERGENCY_STOP))
        elif not self.backend.is_focused():
            self._fail(Reason.WINDOW_FOCUS_LOST)
        elif session.cancel.is_set() or self.backend.is_cancelled():
            self._finish(TaskOutcome(OutcomeStatus.CANCELLED, Reason.USER_CANCELLED))
        return self.running

    def _observation_expired(self, session: _Session) -> bool:
        timeout = self.board.goal.obs_stale_timeout_ms
        obs = self.board.observation
        age = self.clock_ms - (obs.captured_at_ms if obs else 0)
        return (age >= timeout or
                (session.inflight_since_ms is not None
                 and self.clock_ms - session.inflight_since_ms >= timeout))

    def _protection_round(self, session: _Session) -> bool:
        """Under the shared lock, check safety without depending on the worker."""
        if not self._active(session):
            return False
        self.clock_ms = self._now()
        self._begin_round()
        try:
            if not self._check_controls(session):
                self._record()
                return False
            expired = self._observation_expired(session)
            progress = self.board.progress
            # Give a frame arriving at the exact cutoff a chance to confirm.
            confirm_due = (progress.waiting_confirm and self.clock_ms >
                           progress.last_interact_completed_at_ms + self.board.goal.confirm_timeout_ms)
            if confirm_due:
                self._confirmation_expired(None)
            if self.running and expired and self.executor.guard_state == ExecutorGuardState.ARMED:
                self._pause_stale(preserve_phase=confirm_due)
            if confirm_due or self._warnings or not self.running:
                self._record()
        except Exception as exc:
            self._warnings.append(f"PROTECTION_ERROR: {exc}")
            self._fail(Reason.EXECUTOR_ERROR)
            self._record()
        return self.running

    def _watchdog(self, session: _Session) -> None:
        while not session.done.is_set():
            with self.executor.lock:
                if not self._protection_round(session):
                    return
            session.done.wait(self.watchdog_interval_ms / 1000)

    def _drop(self, warning: str) -> None:
        self.clock_ms = self._now()
        self._begin_round()
        self._warnings.append(warning)
        self._record()

    def _accept(self, session: _Session, authorization: Authorization,
                obs: Observation) -> PendingTap | None:
        with self.executor.lock:
            if not self._active(session) or authorization != self.executor.authorization():
                session.inflight_since_ms = None
                self._drop("STALE_TICK_DROPPED")
                return None
            self.clock_ms = self._now()
            self._begin_round()
            if self._check_controls(session):
                if (self.clock_ms - session.inflight_since_ms >=
                        self.board.goal.obs_stale_timeout_ms):
                    self._pause_stale()
                    self._warnings.append("STALE_TICK_DROPPED")
                else:
                    self._decide(self._load_observation(obs))
            session.inflight_since_ms = None
            self._record()
            return self.pending_tap if self.running else None

    def _wait_tap(self, session: _Session, tap: PendingTap) -> None:
        while not session.wake_tap.is_set():
            remaining = tap.due_at_ms - (self.clock_ns() - session.origin_ns) // 1_000_000
            if remaining <= 0:
                break
            session.wake_tap.wait(remaining / 1000)
        self.complete_tap(tap)

    def complete_tap(self, tap: PendingTap) -> bool:
        with self.executor.lock:
            if not self.executor.authorized(tap.authorization) or self.pending_tap != tap:
                self._drop("STALE_CALLBACK_DROPPED")
                return False
            session = self._session
            if not self._protection_round(session):
                return False
            if not self.executor.authorized(tap.authorization):
                self._drop("STALE_CALLBACK_DROPPED")
                return False
            if self.clock_ms < tap.due_at_ms:
                return False
            self._begin_round()
            ok = self._complete_tap(tap)
            self._record()
            return ok

    def submit_intent(self, authorization: Authorization, intent: ActionIntent,
                      frame_id: int) -> bool:
        """Only the frame worker may submit new actions; delayed tokens are logged."""
        with self.executor.lock:
            if not self.executor.authorized(authorization):
                self._drop("STALE_TICK_DROPPED")
                return False
            raise RuntimeError("live intents must be submitted by a fresh frame tick")

    def _worker(self, session: _Session) -> None:
        frame_id = 0
        try:
            while not session.done.is_set():
                with self.executor.lock:
                    if not self._active(session):
                        return
                    authorization = self.executor.authorization()
                    captured_at = self._now()
                    session.inflight_since_ms = captured_at
                frame_id += 1
                try:
                    frame = self.backend.capture_frame(frame_id, captured_at)
                    obs = self.perception(frame)
                    if (obs.source != Source.LIVE or frame.source != Source.LIVE
                            or (obs.frame_id, obs.captured_at_ms) !=
                            (frame.frame_id, frame.captured_at_ms)):
                        raise ValueError("live perception changed frame provenance")
                except Exception:
                    with self.executor.lock:
                        if (not self._active(session)
                                or authorization != self.executor.authorization()):
                            session.inflight_since_ms = None
                            self._drop("STALE_TICK_DROPPED")
                            continue
                        raise
                tap = self._accept(session, authorization, obs)
                if tap is not None:
                    self._wait_tap(session, tap)
                session.done.wait(self.frame_interval_ms / 1000)
        except Exception as exc:
            with self.executor.lock:
                if self._active(session):
                    self.clock_ms = self._now()
                    self._begin_round()
                    self._warnings.append(f"LIVE_WORKER_ERROR: {exc}")
                    self._fail(Reason.EXECUTOR_ERROR)
                    self._record()
        finally:
            with self.executor.lock:
                if self._active(session):
                    self.clock_ms = self._now()
                    self._begin_round()
                    self._fail(Reason.EXECUTOR_ERROR)
                    self._record()

    def advance(self, *events) -> None:
        raise RuntimeError("live sessions use the monotonic clock and backend controls")

    def cancel(self) -> None:
        with self.executor.lock:
            if self.running:
                self._session.cancel.set()
                self._protection_round(self._session)

    def wait(self, timeout: float | None = None) -> RunSummary:
        with self.executor.lock:
            session = self._session
        if session is None:
            raise RuntimeError("start a session first")
        if not session.done.wait(timeout):
            raise TimeoutError("live session is still running")
        assert session.summary is not None
        return session.summary

    def run(self, goal: TaskConfig | None = None, task_id: str = "live") -> RunSummary:
        handlers = {}
        signal_cancel = Event()
        session = None

        def stop(signum, frame):
            signal_cancel.set()

        try:
            if current_thread() is main_thread():
                for signum in (signal.SIGINT, signal.SIGTERM):
                    handlers[signum] = signal.signal(signum, stop)
            session = self.start_task(goal, task_id)
            while not session.done.wait(0.01):
                if signal_cancel.is_set():
                    with self.executor.lock:
                        if self._active(session):
                            self.cancel()
            assert session.summary is not None
            return session.summary
        finally:
            with self.executor.lock:
                if session is not None and self._active(session):
                    self.cancel()
            for signum, handler in handlers.items():
                signal.signal(signum, handler)

    def close(self) -> None:
        with self.executor.lock:
            self.cancel()
            if self.executor.residual_keys:
                self._begin_round()
                self.clock_ms = self._now()
                self.executor._release_all(self.clock_ms, self.board.goal)
                self._record()
            self._closed = True
            if not self.executor.residual_keys:
                atexit.unregister(self.close)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run live 2D door tasks")
    parser.add_argument("--layout", choices=LAYOUTS)
    parser.add_argument("--target-color", choices=list(Color))
    parser.add_argument("--speed", type=float, default=0.8)
    args = parser.parse_args(argv)
    if bool(args.layout) != bool(args.target_color):
        parser.error("--layout and --target-color must be supplied together")
    combinations = ([(args.layout, Color(args.target_color))] if args.layout else
                    [(layout, color) for layout in LAYOUTS for color in Color])
    metrics = Metrics()
    summaries = []
    for layout, color in combinations:
        goal = TaskConfig(target_color=color)
        backend = SimLiveBackend(Live2DEnv(layout, speed=args.speed, goal=goal))
        with LiveRunner(backend, goal) as runner:
            summary = runner.run(task_id=f"{layout}-{color}")
            assert summary.residual_keys == [] and not backend.env.held_keys
            metrics.add(layout, color, summary, runner.frame_key_events)
            summaries.append(asdict(summary))
    print(json.dumps({"runs": summaries, "groups": [asdict(item) for item in metrics.groups()]}))
    return 0 if all(item["outcome_status"] == OutcomeStatus.SUCCESS for item in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
