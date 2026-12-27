"""Combat BC engines. Targets and masks are mappings from head name to [B,H]."""

from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from .combat_config import CombatVLAConfig
from .vla_model import (
    LinearStubVLAEngine,
    SmolVLM2VLAEngine,
    _telemetry,
    validate_weights,
)


def _split(y):
    return (y[..., :3], y[..., 3:6], *(y[..., i] for i in range(6, y.shape[-1])))


def _supervision(
    config, batch, targets, *, masks=None, class_weights=None, aim_at_attack_weight=1.0
):
    """Prepare labels and loss coefficients once for both numerical backends."""
    names = ("move", "aim", *config.binary_heads)
    masks = {} if masks is None else masks
    class_weights = {} if class_weights is None else class_weights
    if set(targets) != set(names) or (set(masks) | set(class_weights)) - set(names):
        raise ValueError("invalid combat heads")
    if not np.isfinite(aim_at_attack_weight) or aim_at_attack_weight < 1:
        raise ValueError("invalid aim boost")
    shape = (batch, config.horizon_h)
    result = {}
    for name in names:
        n = 3 if name in ("move", "aim") else 2
        labels = np.asarray(targets[name], dtype=float)
        mask = np.asarray(masks.get(name, np.ones(shape)), dtype=float)
        if (
            labels.shape != shape
            or mask.shape != shape
            or not np.isin(mask, [0, 1]).all()
        ):
            raise ValueError(name)
        labels = np.where(mask, labels, 0)
        if not np.isin(labels, np.arange(n)).all():
            raise ValueError(name)
        labels = labels.astype(np.int64)
        weights = np.asarray(class_weights.get(name, np.ones(n)), dtype=float)
        if (
            weights.shape != (n,)
            or not np.isfinite(weights).all()
            or (weights <= 0).any()
        ):
            raise ValueError(name)
        result[name] = (labels, mask * weights[labels] / max(1, mask.sum()))
    result["aim"][1][:] *= np.where(result["attack"][0], aim_at_attack_weight, 1.0)
    return result


class _CombatCheckpoint:
    def save(self, path):
        save_combat_checkpoint(self, path)

    @classmethod
    def load(cls, path, **kwargs):
        engine = load_combat_checkpoint(path, **kwargs)
        if not isinstance(engine, cls):
            raise TypeError("wrong combat backend")
        return engine


class CombatLinearStubEngine(_CombatCheckpoint, LinearStubVLAEngine):
    def __init__(self, config, seed=42):
        if not isinstance(config, CombatVLAConfig) or config.backend != "linear_stub":
            raise ValueError("expected combat stub config")
        self.config = config
        self.weights = np.random.default_rng(seed).normal(
            0,
            0.05,
            (config.history_k * 48 + 65, config.horizon_h * config.logits_per_step),
        )

    def set_thresholds(self, **changes):
        if changes:
            self.config = replace(
                self.config, **changes, offline_gate_passed=False
            )

    def predict_step(self, frames, instruction, *, reset_cache=False):
        start = perf_counter()
        x = self._features(frames, instruction)
        ready = perf_counter()
        outputs = _split((x @ self.weights).reshape(-1, self.config.logits_per_step))
        return (
            *outputs,
            _telemetry([start, ready, ready, ready, perf_counter()], False),
        )

    def train_step(self, frames, instructions, targets, *, lr=0.01, **options):
        if (
            len(frames) != len(instructions)
            or not len(frames)
            or not np.isfinite(lr)
            or lr <= 0
        ):
            raise ValueError("invalid batch or lr")
        supervision = _supervision(self.config, len(frames), targets, **options)
        x = np.stack([self._features(f, t) for f, t in zip(frames, instructions)])
        y = (x @ self.weights).reshape(len(x), -1, self.config.logits_per_step)
        losses = {}
        gradients = []
        for logits, (name, (labels, coeff)) in zip(
            _split(y), supervision.items(), strict=True
        ):
            if logits.ndim == 3:
                logp = logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True)
                truth = np.eye(3)[labels]
                loss = -(truth * logp).sum(-1)
                grad = (np.exp(logp) - truth) * coeff[..., None]
            else:
                loss = np.logaddexp(0, logits) - labels * logits
                grad = ((np.exp(-np.logaddexp(0, -logits)) - labels) * coeff)[..., None]
            gradients.append(grad)
            losses[name + "_loss"] = float((loss * coeff).sum())
        update = x.T @ np.concatenate(gradients, axis=-1).reshape(len(x), -1)
        new = self.weights - lr * update
        if not np.isfinite(new).all() or not np.isfinite(sum(losses.values())):
            raise ValueError("nonfinite training update")
        self.weights = new
        self.config = replace(self.config, offline_gate_passed=False)
        return dict(losses, loss=sum(losses.values()))


class CombatSmolVLM2Engine(_CombatCheckpoint, SmolVLM2VLAEngine):
    def __init__(self, config):
        if not isinstance(config, CombatVLAConfig) or config.backend != "smolvlm2":
            raise ValueError("expected combat smolvlm2 config")
        super().__init__(config)

    def set_thresholds(self, **changes):
        if changes:
            self._state.config = replace(
                self.config, **changes, offline_gate_passed=False
            )

    @staticmethod
    def _make_head(hidden_size, config):
        from torch import nn

        return nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.horizon_h * config.logits_per_step),
        )

    def _head(self, hidden):
        return _split(
            self.action_head(hidden.float()).reshape(
                len(hidden), -1, self.config.logits_per_step
            )
        )

    def train_step(
        self, frames, instructions, targets, *, lr=1e-4, vision_lr=None, **options
    ):
        import torch
        from torch.nn import functional as F

        if (
            len(frames) != len(instructions)
            or not len(frames)
            or any(
                not np.isfinite(r) or r <= 0
                for r in (lr, vision_lr if vision_lr is not None else lr)
            )
        ):
            raise ValueError("invalid batch or lr")
        supervision = _supervision(self.config, len(frames), targets, **options)
        self._begin_update(lr, vision_lr)
        losses = {}
        for logits, (name, (labels, coeff)) in zip(
            self.forward(frames, instructions), supervision.items(), strict=True
        ):
            target = torch.as_tensor(labels, device="cuda")
            if logits.ndim == 3:
                loss = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
            else:
                loss = F.binary_cross_entropy_with_logits(
                    logits, target.float(), reduction="none"
                )
            losses[name + "_loss"] = (
                loss * torch.as_tensor(coeff, device="cuda", dtype=torch.float32)
            ).sum()
        total = sum(losses.values())
        self._finish_update(total)
        return {k: v.item() for k, v in dict(losses, loss=total).items()}


def read_combat_checkpoint_config(path):
    path = Path(path)
    if (path / "vla_config.json").exists():
        raise ValueError("Dirtmouth checkpoint")
    return CombatVLAConfig.from_json(
        (path / "combat_config.json").read_text(encoding="utf8")
    )


def save_combat_checkpoint(engine, path):
    path = Path(path)
    if (
        not isinstance(engine, _CombatCheckpoint)
        or (path / "vla_config.json").exists()
        or (path / "holdout_gate.json").exists()
    ):
        raise ValueError("invalid combat checkpoint destination or engine")
    path.mkdir(parents=True, exist_ok=True)
    if engine.config.backend == "linear_stub":
        if not np.isfinite(engine.weights).all():
            raise ValueError("invalid weights")
        np.savez(path / "combat_stub.npz", weights=engine.weights)
    else:
        import torch
        from peft import get_peft_model_state_dict

        state = {
            "adapter": get_peft_model_state_dict(
                engine.model, save_embedding_layers=False
            ),
            "head": engine.action_head.state_dict(),
        }
        if not engine.config.freeze_vision:
            state["vision"] = engine.base.vision_model.state_dict()
        for weights in state.values():
            validate_weights(weights)
        torch.save(state, path / "combat.pt")
    (path / "combat_config.json").write_text(engine.config.to_json(), encoding="utf8")


def load_combat_checkpoint(path, *, require_live_gate=False):
    path = Path(path)
    config = read_combat_checkpoint_config(path)
    if require_live_gate and not config.offline_gate_passed:
        raise ValueError("live combat requires offline_gate_passed=True")
    if config.backend == "linear_stub":
        engine = CombatLinearStubEngine(config)
        with np.load(path / "combat_stub.npz", allow_pickle=False) as data:
            w = data["weights"]
            if (
                w.shape != engine.weights.shape
                or w.dtype != engine.weights.dtype
                or not np.isfinite(w).all()
            ):
                raise ValueError("invalid combat stub weights")
            engine.weights = w
        return engine
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    engine = CombatSmolVLM2Engine(config)
    state = torch.load(path / "combat.pt", weights_only=True, map_location="cpu")
    for weights in state.values():
        validate_weights(weights)
    if (
        state["adapter"].keys()
        != get_peft_model_state_dict(engine.model, save_embedding_layers=False).keys()
    ):
        raise ValueError("invalid combat adapter")
    set_peft_model_state_dict(engine.model, state["adapter"])
    engine.action_head.load_state_dict(state["head"])
    if not config.freeze_vision:
        engine.base.vision_model.load_state_dict(state["vision"])
    engine.model.eval()
    return engine
