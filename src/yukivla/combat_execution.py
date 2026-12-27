"""Pass executor_factory=AttackGate.factory(config, bindings) to LiveRunnerV2."""

from dataclasses import replace
from functools import partial

from .combat_bindings import DEFAULT_BINDINGS
from .combat_config import CombatVLAConfig
from .contracts import KeyEventType
from .contracts_v2 import validate_action_against_task
from .executor import ExecutorError
from .executor_v2 import ActionRejected, MultiKeyExecutor

_DEFAULT_CONFIG = CombatVLAConfig()


class AttackGate(MultiKeyExecutor):
    """Single-edge combat adapter. All state transitions use the executor lock."""

    @classmethod
    def factory(cls, config, bindings=DEFAULT_BINDINGS):
        return partial(cls, config=config, bindings=bindings)

    def __init__(
        self, key_backend=None, *, config=_DEFAULT_CONFIG, bindings=DEFAULT_BINDINGS
    ):
        super().__init__(key_backend)
        self.attack_key = bindings.attack
        self.min_release_gap_ms = config.attack_min_release_gap_ms
        self.cooldown_ms = config.attack_cooldown_ms
        self._reset_attack()

    def _reset_attack(self):
        self.last_down_ms = self.last_up_ms = None
        self.last_applied_action = None
        self.suppressed_attacks = self.fallback_holds_only_commits = 0
        self.emitted_attacks = self.rejected_attacks = 0

    def start_session(self):
        with self.lock:
            identity = super().start_session()
            self._reset_attack()
            return identity

    @property
    def attack_active(self):
        return any(t.key == self.attack_key for t in self.active_taps)

    def _emit_key(self, at_ms, key, event_type):
        super()._emit_key(at_ms, key, event_type)
        if key == self.attack_key:
            sent = self.key_events[-1].at_ms
            if event_type == KeyEventType.KEY_DOWN:
                self.last_down_ms = sent
                self.emitted_attacks += 1
            else:
                self.last_up_ms = sent

    def _blocked(self, now):
        return (
            self.attack_active
            or self.last_up_ms is not None
            and now - self.last_up_ms < self.min_release_gap_ms
            or self.last_down_ms is not None
            and now - self.last_down_ms < self.cooldown_ms
        )

    def apply_action(self, token, action, task, at_ms):
        with self.lock:
            requested = bool(action.taps)
            fallback = suppressed = False
            try:
                if not self.is_authorized(token):
                    raise ActionRejected("UNAUTHORIZED_TOKEN")
                if at_ms >= action.valid_until_ms:
                    raise ActionRejected("ACTION_EXPIRED")
                if self.attack_key in action.hold_keys:
                    raise ActionRejected("INVALID_ACTION")
                if requested:
                    # Validate the original chord before dropping any optional edge.
                    try:
                        validate_action_against_task(action, task)
                    except ValueError as exc:
                        raise ActionRejected("INVALID_ACTION", str(exc)) from exc
                    tap = action.taps[0]
                    if (
                        len(action.taps) != 1
                        or tap.key != self.attack_key
                        or tap.release_held_first
                    ):
                        raise ActionRejected("INVALID_ACTION")
                    suppressed = self._blocked(at_ms)
                    fallback = (
                        not suppressed and at_ms + tap.hold_ms > action.valid_until_ms
                    )
                    if suppressed or fallback:
                        action = replace(action, taps=())
                created = super().apply_action(token, action, task, at_ms)
            except (ActionRejected, ExecutorError):
                self.rejected_attacks += int(requested)
                raise
            self.last_applied_action = action
            self.suppressed_attacks += int(suppressed)
            self.fallback_holds_only_commits += int(fallback)
            return created
