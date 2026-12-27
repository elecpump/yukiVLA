"""Strict, independent combat checkpoint schema."""

import json
import re
from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True, slots=True)
class CombatVLAConfig:
    schema_family: str = "yukivla.combat.v1"
    schema_version: int = 1
    backend: str = "smolvlm2"
    base_model_path: str = ".venv-gpu/smol"
    history_k: int = 2
    horizon_h: int = 4
    max_commit_steps: int = 1
    width: int = 448
    height: int = 252
    lora_r: int = 16
    lora_alpha: int = 32
    freeze_vision: bool = False
    hidden_dim: int = 256
    enable_dash: bool = False
    enable_focus: bool = False
    step_duration_ms: int = 50
    attack_tap_hold_ms: int = 45
    attack_min_release_gap_ms: int = 35
    attack_cooldown_ms: int = 260
    jump_threshold: float = 0.5
    attack_threshold: float = 0.5
    dash_threshold: float = 0.5
    focus_threshold: float = 0.5
    offline_gate_passed: bool = False
    manifest_holdout_sha256: str | None = None

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name == "manifest_holdout_sha256":
                if value is not None and (
                    type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value)
                ):
                    raise ValueError(f.name)
                continue
            if type(value) is not f.type:
                raise ValueError(f.name)
            if f.type is int and value < (
                0
                if f.name in ("attack_min_release_gap_ms", "attack_cooldown_ms")
                else 1
            ):
                raise ValueError(f.name)
            if f.type is float and not 0 <= value <= 1:
                raise ValueError(f.name)
        if (
            self.schema_family != "yukivla.combat.v1"
            or self.schema_version != 1
            or self.max_commit_steps != 1
        ):
            raise ValueError("combat v1 requires a single commit")
        if (
            self.backend not in ("linear_stub", "smolvlm2")
            or not self.base_model_path.strip()
        ):
            raise ValueError("invalid backend or model path")

    @property
    def binary_heads(self):
        return (
            ("jump", "attack")
            + (("dash",) if self.enable_dash else ())
            + (("focus",) if self.enable_focus else ())
        )

    @property
    def logits_per_step(self):
        return 6 + len(self.binary_heads)

    def to_dict(self):
        return asdict(self)

    def to_json(self):
        return json.dumps(self.to_dict(), indent=2, allow_nan=False)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or set(data) != {f.name for f in fields(cls)}:
            raise ValueError("invalid combat config fields")
        return cls(**data)

    @classmethod
    def from_json(cls, raw):
        return cls.from_dict(json.loads(raw))
