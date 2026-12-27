"""Crossroads task and capture-side safety interface."""

from dataclasses import dataclass
from typing import Protocol

from .combat_bindings import DEFAULT_BINDINGS
from .contracts import EOFPolicy
from .contracts_v2 import TaskSpec


@dataclass(frozen=True, slots=True)
class CombatSafetyStatus:
    stop_requested: bool = False
    reason: str | None = None


class SafetyStopLatch(Protocol):
    def request_stop(self, reason: str) -> None: ...
    def snapshot(self) -> CombatSafetyStatus: ...


def crossroads_task_spec(
    task_id="crossroads_mob",
    *,
    instruction="Defeat the enemy in the Forgotten Crossroads.",
    bindings=DEFAULT_BINDINGS,
    enable_dash=False,
    enable_focus=False,
    safety_meta=None,
    **budgets,
):
    defaults = {
        "observation_timeout_ms": 250,
        "decision_timeout_ms": 250,
        "action_timeout_ms": 150,
        "inference_timeout_ms": 200,
        "confirm_timeout_ms": 1000,
        "total_timeout_ms": 120000,
        "default_tap_hold_ms": 45,
        "max_interact_attempts": 999,
        "target_lost_timeout_ms": 3000,
        "eof_policy": EOFPolicy.STOP_ON_EOF,
    }
    return TaskSpec(
        task_id=task_id,
        instruction=instruction,
        instruction_id=task_id,
        allowed_keys=bindings.allowed_keys(
            enable_dash=enable_dash, enable_focus=enable_focus
        ),
        mutex_key_groups=bindings.mutex_key_groups(),
        meta={"safety": safety_meta or {}},
        **(defaults | budgets),
    )
