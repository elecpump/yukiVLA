"""Multi-key guarded executor with per-key ownership, mutex protection, and tap lifecycles."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from threading import RLock

from .contracts import ExecutorGuardState, KeyEvent, KeyEventType
from .contracts_v2 import (
    ActionSpec, DecisionToken, TaskSpec, validate_action_against_task,
)
from .executor import ExecutorError


class ActionRejected(ValueError):
    """Raised when an action violates task rules, authorization, or remaining deadlines."""

    def __init__(self, reason: str, message: str = ""):
        self.reason = reason
        super().__init__(message or reason)


@dataclass(frozen=True, slots=True)
class ActiveTap:
    session_id: int
    guard_epoch: int
    policy_generation: int
    action_id: str
    key: str
    source_frame_id: int
    submitted_at_ms: int
    due_at_ms: int
    valid_until_ms: int
    source_captured_at_ms: int = 0


class MultiKeyExecutor:
    """Thread-safe key actuator supporting concurrent holds, taps, and mutex groups.

    Invariants:
    - Mutually exclusive keys are never simultaneously pressed (release before press).
    - Every held key has an explicit owning action_id so stale tap callbacks cannot
      release a key now owned by a newer action.
    - Failed KEY_DOWN or KEY_UP operations are tracked in uncertain_keys and reported
      honestly in residual_keys; a new session cannot start until residual_keys is empty.
    """

    def __init__(self, key_backend: Callable[[str, KeyEventType], None] | None = None):
        self.key_backend = key_backend
        self.event_clock_ms: Callable[[], int] | None = None
        self.lock = RLock()
        self.session_id = 0
        self.guard_epoch = 0
        self.policy_generation = 0
        self.guard_state = ExecutorGuardState.DISARMED_TERMINAL
        self._held_owners: dict[str, str] = {}
        self._active_taps: dict[str, ActiveTap] = {}
        self._pending: dict[str, tuple[DecisionToken, ActionSpec, TaskSpec]] = {}
        self.uncertain_keys: set[str] = set()
        self.key_events: list[KeyEvent] = []

    @property
    def held_keys(self) -> set[str]:
        with self.lock:
            return set(self._held_owners)

    @property
    def held_owners(self) -> dict[str, str]:
        with self.lock:
            return dict(self._held_owners)

    @property
    def active_taps(self) -> tuple[ActiveTap, ...]:
        with self.lock:
            return tuple(self._active_taps.values())

    @property
    def residual_keys(self) -> list[str]:
        with self.lock:
            return sorted(set(self._held_owners) | self.uncertain_keys)

    def start_session(self) -> tuple[int, int, int]:
        with self.lock:
            if (self._held_owners or self.uncertain_keys
                    or self.guard_state != ExecutorGuardState.DISARMED_TERMINAL):
                raise RuntimeError("previous session must be terminal with no residual keys")
            self.session_id += 1
            self.guard_epoch = 0
            self.policy_generation = 0
            self.guard_state = ExecutorGuardState.ARMED
            self._active_taps.clear()
            self.key_events = []
            return (self.session_id, self.guard_epoch, self.policy_generation)

    def bump_policy_generation(self, at_ms: int = 0) -> int:
        with self.lock:
            if not self._release_all_locked(at_ms):
                self._fail_and_compensate(at_ms, ExecutorError('generation release failed'))
            self.policy_generation += 1
            return self.policy_generation

    def is_authorized(self, token: DecisionToken) -> bool:
        with self.lock:
            return (
                self.guard_state == ExecutorGuardState.ARMED
                and token.is_authorized(self.session_id, self.guard_epoch, self.policy_generation)
            )

    def _emit_key(self, at_ms: int, key: str, event_type: KeyEventType) -> None:
        ok = False
        try:
            if self.key_backend is not None:
                self.key_backend(key, event_type)
            ok = True
        except BaseException as exc:
            self.uncertain_keys.add(key)
            sent_ms = self.event_clock_ms() if self.event_clock_ms else at_ms
            self.key_events.append(KeyEvent(sent_ms, key, event_type, False))
            raise ExecutorError(str(exc)) from exc
        else:
            # Live sessions timestamp completed sends. Replay keeps logical time.
            sent_ms = self.event_clock_ms() if self.event_clock_ms else at_ms
            self.key_events.append(KeyEvent(sent_ms, key, event_type, ok))
            if event_type == KeyEventType.KEY_UP:
                self.uncertain_keys.discard(key)

    def _press_key(self, at_ms: int, key: str, owner_id: str) -> None:
        if key in self._held_owners:
            self._held_owners[key] = owner_id
            return
        self._emit_key(at_ms, key, KeyEventType.KEY_DOWN)
        self._held_owners[key] = owner_id

    def _release_key(self, at_ms: int, key: str) -> None:
        self._emit_key(at_ms, key, KeyEventType.KEY_UP)
        self._held_owners.pop(key, None)

    def _release_all_locked(self, at_ms: int) -> bool:
        ok = True
        self._active_taps.clear()
        self._pending.clear()
        for key in sorted(set(self._held_owners) | self.uncertain_keys):
            try:
                self._release_key(at_ms, key)
            except ExecutorError:
                ok = False
        return ok

    def _fail_and_compensate(self, at_ms: int, exc: ExecutorError) -> None:
        self.guard_epoch += 1
        self.guard_state = ExecutorGuardState.DISARMED_TERMINAL
        self._release_all_locked(at_ms)
        raise exc

    def _conflicts_with(self, key: str, target_keys: set[str], task: TaskSpec) -> bool:
        for group in task.mutex_key_groups:
            if key in group and any(other in group and other != key for other in target_keys):
                return True
        return False

    def apply_action(self, token: DecisionToken, action: ActionSpec, task: TaskSpec,
                     at_ms: int) -> list[ActiveTap]:
        """Apply hold-key diff and launch any timed taps atomically under lock."""
        with self.lock:
            if not self.is_authorized(token):
                raise ActionRejected("UNAUTHORIZED_TOKEN")
            if at_ms >= action.valid_until_ms:
                raise ActionRejected("ACTION_EXPIRED")
            try:
                validate_action_against_task(action, task)
            except ValueError as exc:
                raise ActionRejected("INVALID_ACTION", str(exc)) from exc

            if at_ms + sum(t.hold_ms for t in action.taps) > action.valid_until_ms:
                raise ActionRejected("INSUFFICIENT_TIME_FOR_TAP")

            # Only the first edge starts now. Later taps follow successful KEY_UP.
            first = action.taps[:1]
            any_release_first = bool(first and first[0].release_held_first)
            target_holds = set() if any_release_first else set(action.hold_keys)
            all_requested = target_holds | {tap.key for tap in first}
            if action.action_id in self._active_taps and self._active_taps[action.action_id].key not in all_requested:
                raise ActionRejected("DUPLICATE_TAP_ID")
            if any(t.action_id in self._active_taps
                   and self._active_taps[t.action_id].key != t.key for t in action.taps):
                raise ActionRejected("DUPLICATE_TAP_ID")
            self._pending.clear()  # New decisions supersede unstarted edges.

            # Preserve in-flight non-conflicting taps unless release_held_first is requested
            # or the new action explicitly takes over or conflicts with that tap key.
            preserved_tap_keys: set[str] = set()
            if not any_release_first:
                for tap in list(self._active_taps.values()):
                    if (tap.key not in all_requested
                            and not self._conflicts_with(tap.key, all_requested, task)):
                        preserved_tap_keys.add(tap.key)

            keys_to_release = sorted(
                key for key in list(self._held_owners)
                if key not in target_holds and key not in preserved_tap_keys
            )

            # Drop active_taps for keys we are about to release or take over.
            for action_id, tap in list(self._active_taps.items()):
                if tap.key in keys_to_release or tap.key in all_requested:
                    self._active_taps.pop(action_id, None)

            created_taps: list[ActiveTap] = []
            try:
                # Phase 1: release before press (strict mutex & clean transitions).
                for key in keys_to_release:
                    self._release_key(at_ms, key)

                # Phase 2: apply sustained holds.
                for key in sorted(target_holds):
                    self._press_key(at_ms, key, action.action_id)

                # Phase 3: start timed taps.
                for tap in first:
                    if tap.key in self._held_owners:
                        self._release_key(at_ms, tap.key)
                    self._press_key(at_ms, tap.key, tap.action_id)
                    active = ActiveTap(
                        session_id=self.session_id,
                        guard_epoch=self.guard_epoch,
                        policy_generation=self.policy_generation,
                        action_id=tap.action_id,
                        key=tap.key,
                        source_frame_id=token.source_frame_id,
                        source_captured_at_ms=token.source_captured_at_ms,
                        submitted_at_ms=at_ms,
                        due_at_ms=at_ms + tap.hold_ms,
                        valid_until_ms=action.valid_until_ms,
                    )
                    self._active_taps[tap.action_id] = active
                    created_taps.append(active)
                    if len(action.taps) > 1:
                        remaining = ActionSpec(tuple(sorted(target_holds)), action.taps[1:],
                                               action.action_id, action.valid_until_ms)
                        self._pending[tap.action_id] = (token, remaining, task)
            except ExecutorError as exc:
                self._fail_and_compensate(at_ms, exc)

            return created_taps

    def complete_tap(self, tap: ActiveTap, at_ms: int) -> bool:
        """Complete a timed tap only if session/epoch/generation and key ownership still match."""
        with self.lock:
            if (self.guard_state != ExecutorGuardState.ARMED
                    or (tap.session_id, tap.guard_epoch, tap.policy_generation)
                    != (self.session_id, self.guard_epoch, self.policy_generation)):
                return False
            current = self._active_taps.get(tap.action_id)
            if current is not tap or at_ms < tap.due_at_ms:
                return False
            # Key ownership guard: never release a key now owned by another action.
            if self._held_owners.get(tap.key) != tap.action_id:
                self._active_taps.pop(tap.action_id, None)
                return False
            self._active_taps.pop(tap.action_id, None)
            try:
                self._release_key(at_ms, tap.key)
            except ExecutorError as exc:
                self._fail_and_compensate(at_ms, exc)
            pending = self._pending.pop(tap.action_id, None)
            if pending is not None:
                token, remaining, task = pending
                if at_ms + sum(t.hold_ms for t in remaining.taps) <= remaining.valid_until_ms:
                    self.apply_action(token, remaining, task, at_ms)
            return True

    def complete_due_taps(self, at_ms: int) -> list[ActiveTap]:
        """Complete all active taps whose due_at_ms <= at_ms."""
        with self.lock:
            due = [tap for tap in self._active_taps.values() if at_ms >= tap.due_at_ms]
            completed: list[ActiveTap] = []
            for tap in due:
                if self.complete_tap(tap, at_ms):
                    completed.append(tap)
            return completed

    def release_action_keys(self, action_id: str, at_ms: int) -> list[str]:
        """Release only keys currently owned by action_id (e.g., when a step expires)."""
        with self.lock:
            owned = sorted(key for key, owner in self._held_owners.items() if owner == action_id)
            self._active_taps.pop(action_id, None)
            self._pending.pop(action_id, None)
            if not owned:
                return []
            try:
                for key in owned:
                    self._release_key(at_ms, key)
            except ExecutorError as exc:
                self._fail_and_compensate(at_ms, exc)
            return owned

    def stop_actions(self, at_ms: int) -> int:
        """Cancel all holds and taps without ending the session."""
        with self.lock:
            aborted = len(self._active_taps)
            if not self._release_all_locked(at_ms):
                self._fail_and_compensate(at_ms, ExecutorError("stop release failed"))
            return aborted

    def pause_stale(self, at_ms: int) -> int:
        """Transition ARMED -> PAUSED_STALE, bump guard_epoch, and release all held keys."""
        with self.lock:
            if self.guard_state != ExecutorGuardState.ARMED:
                return 0
            aborted_taps = len(self._active_taps)
            self.guard_epoch += 1
            self.guard_state = ExecutorGuardState.PAUSED_STALE
            if not self._release_all_locked(at_ms):
                self.guard_state = ExecutorGuardState.DISARMED_TERMINAL
                self._release_all_locked(at_ms)
            return aborted_taps

    def resume_armed(self) -> bool:
        """Restore PAUSED_STALE -> ARMED only when no residual keys exist."""
        with self.lock:
            if self.guard_state != ExecutorGuardState.PAUSED_STALE:
                return False
            if self._held_owners or self.uncertain_keys:
                return False
            self.guard_state = ExecutorGuardState.ARMED
            return True

    def disarm_terminal(self, at_ms: int) -> tuple[int, bool]:
        """Permanently disarm this session and release all held/uncertain keys."""
        with self.lock:
            aborted_taps = len(self._active_taps)
            if self.guard_state != ExecutorGuardState.DISARMED_TERMINAL:
                self.guard_epoch += 1
                self.guard_state = ExecutorGuardState.DISARMED_TERMINAL
            ok = self._release_all_locked(at_ms)
            if not ok:
                self._release_all_locked(at_ms)
            return aborted_taps, ok
