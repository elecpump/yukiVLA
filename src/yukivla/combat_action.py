"""Decode independent logical heads into one concurrently held chord and sword tap."""

from dataclasses import dataclass

import numpy as np

from .combat_bindings import DEFAULT_BINDINGS
from .combat_config import CombatVLAConfig
from .contracts_v2 import (
    ActionChunk,
    ActionSpec,
    KeyTapSpec,
    validate_chunk_against_task,
)

HORIZONTAL = ("STOP", "LEFT", "RIGHT")
VERTICAL = ("NEUTRAL", "UP", "DOWN")


@dataclass(frozen=True, slots=True)
class CombatAction:
    move: str = "STOP"
    aim: str = "NEUTRAL"
    jump: bool = False
    attack: bool = False
    dash: bool = False
    focus: bool = False

    def __post_init__(self):
        if self.move not in HORIZONTAL or self.aim not in VERTICAL:
            raise ValueError("invalid combat direction")


@dataclass(frozen=True, slots=True)
class CombatStepPrediction:
    action: CombatAction
    move_probs: tuple[float, ...]
    aim_probs: tuple[float, ...]
    jump_prob: float
    attack_prob: float
    dash_prob: float | None = None
    focus_prob: float | None = None


def decode_combat_logits_to_chunk(
    move_logits,
    aim_logits,
    jump_logits,
    attack_logits,
    *,
    dash_logits=None,
    focus_logits=None,
    task,
    decision_id,
    source_frame_id,
    source_captured_at_ms,
    config=None,
    bindings=DEFAULT_BINDINGS,
):
    move, aim, jump, attack = (
        np.asarray(x, dtype=float)
        for x in (move_logits, aim_logits, jump_logits, attack_logits)
    )
    h = jump.size
    if not h or move.shape != (h, 3) or aim.shape != (h, 3):
        raise ValueError("expected [H,3] move and aim")
    cfg = config or CombatVLAConfig(horizon_h=h)
    if (
        h != cfg.horizon_h
        or cfg.enable_dash != (dash_logits is not None)
        or cfg.enable_focus != (focus_logits is not None)
    ):
        raise ValueError("combat head mismatch")
    binary = {"jump": jump, "attack": attack}
    if cfg.enable_dash:
        binary["dash"] = np.asarray(dash_logits, dtype=float)
    if cfg.enable_focus:
        binary["focus"] = np.asarray(focus_logits, dtype=float)
    if any(x.shape != (h,) for x in binary.values()) or not all(
        np.isfinite(x).all() for x in (move, aim, *binary.values())
    ):
        raise ValueError("expected finite logits and [H] binary heads")
    mapping = bindings.active_mapping(
        enable_dash=cfg.enable_dash, enable_focus=cfg.enable_focus
    )

    def softmax(x):
        p = np.exp(x - x.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)

    with np.errstate(over="ignore", under="ignore"):
        mp, ap = softmax(move), softmax(aim)
        probs = {k: np.exp(-np.logaddexp(0, -x)) for k, x in binary.items()}
    steps = []
    predictions = []
    chunk_id = f"combat-{decision_id}-{source_frame_id}"
    # Only step zero is executable. Its lifetime includes inference latency.
    deadline = source_captured_at_ms + task.decision_timeout_ms
    for i in range(h):
        flags = {
            k: bool(p[i] >= getattr(cfg, k + "_threshold")) for k, p in probs.items()
        }
        action = CombatAction(
            HORIZONTAL[mp[i].argmax()], VERTICAL[ap[i].argmax()], **flags
        )
        predictions.append(
            CombatStepPrediction(
                action,
                tuple(mp[i].tolist()),
                tuple(ap[i].tolist()),
                **{k + "_prob": float(p[i]) for k, p in probs.items()},
            )
        )
        keys = [mapping[k] for k in (action.move, action.aim) if k in mapping]
        keys.extend(
            mapping[k.upper()] for k, on in flags.items() if on and k != "attack"
        )
        aid = f"{chunk_id}-{i}"
        taps = (
            (
                KeyTapSpec(
                    bindings.attack,
                    cfg.attack_tap_hold_ms,
                    aid + "-attack",
                    release_held_first=False,
                ),
            )
            if action.attack
            else ()
        )
        steps.append(ActionSpec(tuple(keys), taps, aid, deadline))
    chunk = ActionChunk(
        chunk_id,
        decision_id,
        source_frame_id,
        source_captured_at_ms,
        deadline,
        tuple(steps),
        cfg.max_commit_steps,
    )
    validate_chunk_against_task(chunk, task)
    return chunk, {
        "predictions": tuple(predictions),
        "actions": tuple(p.action for p in predictions),
        "confidence": float(min(mp[0].max(), ap[0].max())),
    }
