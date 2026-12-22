"""Simulated key execution with short, shared guard critical sections."""

from collections.abc import Callable
from dataclasses import dataclass
from threading import RLock

from .contracts import (
    ActionIntent, ExecutorGuardState, FaultPoint, KeyEvent, KeyEventType, TaskConfig,
)


class ExecutorError(RuntimeError):
    """A simulated or backend key operation failed."""


@dataclass(frozen=True, slots=True)
class Authorization:
    session_id: int
    guard_epoch: int


@dataclass(frozen=True, slots=True)
class PendingTap:
    authorization: Authorization
    frame_id: int
    submitted_at_ms: int
    due_at_ms: int


class Executor:
    def __init__(self, key_backend: Callable[[str, KeyEventType], None] | None = None):
        self.lock = RLock()
        self.session_id = 0
        self.guard_epoch = 0
        self.guard_state = ExecutorGuardState.DISARMED_TERMINAL
        self.held_keys: set[str] = set()
        self.key_events: list[KeyEvent] = []
        self.fault_point: FaultPoint | None = None
        self.key_backend = key_backend

    def start_session(self) -> Authorization:
        with self.lock:
            if self.held_keys or self.guard_state != ExecutorGuardState.DISARMED_TERMINAL:
                raise RuntimeError("previous session must be terminal with no held keys")
            self.session_id += 1
            self.guard_epoch = 0
            self.guard_state = ExecutorGuardState.ARMED
            self.fault_point = None
            self.key_events = []
            return self.authorization()

    def authorization(self) -> Authorization:
        with self.lock:
            return Authorization(self.session_id, self.guard_epoch)

    def authorized(self, authorization: Authorization) -> bool:
        with self.lock:
            return (self.guard_state == ExecutorGuardState.ARMED
                    and authorization == self.authorization())

    def inject_fault(self, point: FaultPoint) -> None:
        with self.lock:
            self.fault_point = FaultPoint(point)

    def _key(self, at_ms: int, key: str, event_type: KeyEventType,
             fault_point: FaultPoint) -> None:
        try:
            if self.fault_point == fault_point:
                self.fault_point = None
                raise ExecutorError(fault_point.value)
            if self.key_backend is not None:
                self.key_backend(key, event_type)
        except Exception as exc:
            self.key_events.append(KeyEvent(at_ms, key, event_type, False))
            raise ExecutorError(f"failed {event_type} {key}") from exc
        self.key_events.append(KeyEvent(at_ms, key, event_type, True))
        if event_type == KeyEventType.KEY_DOWN:
            self.held_keys.add(key)
        else:
            self.held_keys.discard(key)

    def _release(self, at_ms: int, key: str, goal: TaskConfig) -> None:
        point = (FaultPoint.ON_TAP_RELEASE if key == goal.interact_key
                 else FaultPoint.ON_RELEASE)
        self._key(at_ms, key, KeyEventType.KEY_UP, point)

    def _set_desired(self, at_ms: int, desired: set[str], goal: TaskConfig) -> None:
        for key in sorted(self.held_keys - desired):
            self._release(at_ms, key, goal)
        for key in sorted(desired - self.held_keys):
            self._key(at_ms, key, KeyEventType.KEY_DOWN, FaultPoint.ON_PRESS)

    def submit(self, authorization: Authorization, at_ms: int, intent: ActionIntent,
               goal: TaskConfig, frame_id: int) -> PendingTap | None:
        with self.lock:
            if not self.authorized(authorization):
                raise PermissionError("STALE_TICK_DROPPED")
            desired = {
                ActionIntent.MOVE_LEFT: {goal.move_left_key},
                ActionIntent.MOVE_RIGHT: {goal.move_right_key},
                ActionIntent.WAIT: set(),
                ActionIntent.INTERACT: set(),
            }[intent]
            self._set_desired(at_ms, desired, goal)
            if intent == ActionIntent.INTERACT:
                self._key(at_ms, goal.interact_key, KeyEventType.KEY_DOWN,
                          FaultPoint.ON_TAP_PRESS)
                return PendingTap(authorization, frame_id, at_ms,
                                  at_ms + goal.interact_tap_hold_ms)
            return None

    def complete(self, tap: PendingTap, at_ms: int, goal: TaskConfig) -> None:
        with self.lock:
            if not self.authorized(tap.authorization):
                raise PermissionError("STALE_CALLBACK_DROPPED")
            if at_ms < tap.due_at_ms:
                raise ValueError("tap is not yet due")
            self._release(at_ms, goal.interact_key, goal)

    def _release_all(self, at_ms: int, goal: TaskConfig) -> bool:
        ok = True
        for key in sorted(self.held_keys):
            try:
                self._release(at_ms, key, goal)
            except ExecutorError:
                ok = False
        return ok

    def pause(self, at_ms: int, goal: TaskConfig) -> bool:
        with self.lock:
            if self.guard_state != ExecutorGuardState.ARMED:
                return True
            self.guard_state = ExecutorGuardState.PAUSED_STALE
            self.guard_epoch += 1
            return self._release_all(at_ms, goal)

    def resume(self) -> None:
        with self.lock:
            if self.guard_state == ExecutorGuardState.PAUSED_STALE:
                self.guard_state = ExecutorGuardState.ARMED

    def disarm(self, at_ms: int, goal: TaskConfig, *, compensating: bool = False) -> bool:
        with self.lock:
            if self.guard_state == ExecutorGuardState.DISARMED_TERMINAL:
                return not self.held_keys
            self.guard_state = ExecutorGuardState.DISARMED_TERMINAL
            self.guard_epoch += 1
            ok = self._release_all(at_ms, goal)
            if not ok and not compensating:
                # A normal cleanup operation failed. Try compensation once.
                self._release_all(at_ms, goal)
            return ok
