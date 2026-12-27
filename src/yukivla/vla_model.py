"""BC engines. GPU dependencies are loaded only for SmolVLM2."""

import itertools
import json
import re
from collections import OrderedDict, deque
from copy import copy, deepcopy
from dataclasses import asdict, dataclass, fields, replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from zlib import crc32

import cv2
import numpy as np

from .vla_action import format_vla_instruction


@dataclass(frozen=True)
class VLAConfig:
    schema_version: int = 2
    backend: str = "smolvlm2"
    base_model_path: str = ".venv-gpu/smol"
    history_k: int = 2
    horizon_h: int = 4
    max_commit_steps: int = 1
    up_threshold: float = 0.5
    width: int = 448
    height: int = 252
    lora_r: int = 16
    lora_alpha: int = 32
    freeze_vision: bool = True
    hidden_dim: int = 256
    manifest_holdout_sha256: str | None = None
    offline_gate_passed: bool = False
    up_cooldown_ms: int = 0

    def __post_init__(self):
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "manifest_holdout_sha256":
                if v is not None and (
                    not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v)
                ):
                    raise ValueError(f.name)
            elif f.name == "up_cooldown_ms":
                if type(v) is not int or v < 0:
                    raise ValueError(f.name)
            elif type(v) is not f.type or (f.type is int and v < 1):
                raise ValueError(f.name)
        if self.schema_version != 2 or self.backend not in ("linear_stub", "smolvlm2"):
            raise ValueError("invalid schema_version or backend")
        if not self.base_model_path.strip() or not 0 <= self.up_threshold <= 1:
            raise ValueError("invalid model path or threshold")
        if self.max_commit_steps > min(2, self.horizon_h):
            raise ValueError("invalid commit cap")

    def to_dict(self):
        return asdict(self)

    def to_json(self):
        return json.dumps(self.to_dict(), indent=2, allow_nan=False)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or set(data) | {"up_cooldown_ms"} != {
            f.name for f in fields(cls)
        }:
            raise ValueError("invalid VLA config fields")
        return cls(**data)

    @classmethod
    def from_json(cls, raw):
        return cls.from_dict(json.loads(raw))


def _frames(frames, k):
    if not len(frames):
        raise ValueError("frames required")
    return [frames[0]] * max(0, k - len(frames)) + list(frames[-k:])


def _telemetry(times, hit):
    result = dict(
        zip(
            ("preprocess_ms", "vision_ms", "llm_ms", "action_head_ms"),
            (1000 * (b - a) for a, b in itertools.pairwise(times)),
        )
    )
    return dict(result, total_ms=1000 * (times[-1] - times[0]), cache_hit=hit)


def _class_weights(values):
    if values is None:
        return None
    w = np.asarray(values, dtype=float)
    if w.shape != (3,) or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("expected three positive finite direction weights")
    return w


class LinearStubVLAEngine:
    def set_up_threshold(self, threshold):
        self.config = replace(
            self.config, up_threshold=threshold, offline_gate_passed=False
        )

    def for_session(self):
        session = copy(self)
        session.weights = self.weights.copy()
        return session

    def __init__(self, config, seed=42):
        self.config = config
        self.weights = np.random.default_rng(seed).normal(
            0, 0.05, (config.history_k * 48 + 65, config.horizon_h * 4)
        )

    def reset_cache(self):
        pass  # No persistent features.

    def _features(self, frames, instruction):
        text = format_vla_instruction(instruction)
        language = np.zeros(64)
        for n in (1, 2, 3):
            for i in range(len(text) - n + 1):
                language[crc32(text[i : i + n].encode()) % 64] += 1
        language /= np.linalg.norm(language)
        visual = [
            cv2.resize(x, (4, 4), interpolation=cv2.INTER_AREA).flatten() / 255
            for x in _frames(frames, self.config.history_k)
        ]
        return np.concatenate([*visual, language, [1.0]])

    def predict_step(self, frames, instruction, *, reset_cache=False):
        start = perf_counter()
        x = self._features(frames, instruction)
        ready = perf_counter()
        y = (x @ self.weights).reshape(-1, 4)
        return (
            y[:, :3],
            y[:, 3],
            _telemetry([start, ready, ready, ready, perf_counter()], False),
        )

    def train_step(
        self,
        frames,
        instructions,
        directions,
        ups,
        mask,
        weights,
        *,
        lr=1e-4,
        up_pos_weight=4.0,
        up_loss_weight=1.0,
        up_mask=None,
        direction_class_weights=None,
    ):
        x = np.stack(
            [self._features(f, t) for f, t in zip(frames, instructions, strict=True)]
        )
        y = (x @ self.weights).reshape(len(x), -1, 4)
        d, u = y[:, :, :3], y[:, :, 3]
        logp = d - np.logaddexp.reduce(d, axis=-1, keepdims=True)
        target = np.eye(3)[directions]
        scale = mask * np.asarray(weights)[:, None] / np.sum(mask)
        factor = up_loss_weight * (1 + (up_pos_weight - 1) * ups)
        ce = -(target * logp).sum(-1)
        class_weights = _class_weights(direction_class_weights)
        if class_weights is not None:
            ce *= class_weights[directions]
        # Reuse the common step scale, correcting BCE for its own valid count.
        if up_mask is not None:
            valid = np.minimum(mask, up_mask)
            factor *= valid * (np.sum(mask) / max(1, valid.sum()))
        loss = ce + factor * np.logaddexp(0, (1 - 2 * ups) * u)
        grad = np.empty_like(y)
        grad[:, :, :3] = np.exp(logp) - target
        if class_weights is not None:
            grad[:, :, :3] *= class_weights[directions, None]
        grad[:, :, 3] = factor * (np.exp(-np.logaddexp(0, -u)) - ups)
        if self.config.offline_gate_passed:
            self.config = replace(self.config, offline_gate_passed=False)
        self.weights -= lr * x.T @ (grad * scale[:, :, None]).reshape(len(x), -1)
        return float((loss * scale).sum())


def ActionHead(hidden_size, config):
    from torch import nn

    return nn.Sequential(
        nn.LayerNorm(hidden_size),
        nn.Linear(hidden_size, config.hidden_dim),
        nn.GELU(),
        nn.Linear(config.hidden_dim, config.horizon_h * 4),
    )


@dataclass
class _SharedModelState:
    # All inference sessions share the same weights and their gate qualification.
    config: VLAConfig


@lru_cache(maxsize=32)
def _resize_filter(src, dst, lanczos):
    """Separable Pillow-compatible antialiasing weights for one CUDA axis."""
    import torch

    scale = src / dst
    width = max(scale, 1.0)
    radius = (3 if lanczos else 2) * width
    center = (np.arange(dst)[:, None] + 0.5) * scale
    indices = np.floor(center - radius + 0.5).astype(int) + np.arange(
        int(np.ceil(2 * radius))
    )
    x = np.abs((indices + 0.5 - center) / width)
    if lanczos:
        weights = np.where(x < 3, np.sinc(x) * np.sinc(x / 3), 0)
    else:
        # Bicubic (a=-0.5) for the checkpoint's initial camera resize.
        weights = np.where(
            x < 1,
            ((1.5 * x - 2.5) * x) * x + 1,
            np.where(x < 2, -0.5 * (((x - 5) * x + 8) * x - 4), 0),
        )
    weights[(indices < 0) | (indices >= src)] = 0
    weights /= weights.sum(axis=1, keepdims=True)
    # Pillow's uint8 resampler rounds after each axis with 22 fractional bits.
    fixed = np.rint(weights * (1 << 22)).astype(np.int32)
    return torch.as_tensor(indices.clip(0, src - 1), device="cuda"), torch.as_tensor(
        fixed, device="cuda"
    )


def _resize_axis(image, dst, lanczos):
    import torch

    if image.shape[-1] == dst:
        return image
    indices, weights = _resize_filter(image.shape[-1], dst, lanczos)
    values = (image[..., indices] * weights).sum(-1, dtype=torch.int32)
    return ((values + (1 << 21)) >> 22).clamp_(0, 255)


class SmolVLM2VLAEngine:
    _make_head = staticmethod(ActionHead)

    @property
    def config(self):
        return self._state.config

    def __init__(self, config):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from transformers.models.smolvlm.image_processing_smolvlm import (
            get_resize_output_image_size,
        )

        self._state = _SharedModelState(config)
        path = config.base_model_path
        self.processor = AutoProcessor.from_pretrained(
            path, use_fast=True, local_files_only=True
        )
        self.processor.image_processor.do_image_splitting = False
        self.processor.tokenizer.padding_side = "left"
        proc = self.processor.image_processor
        # Preserve intermediate uint8 rounding: a direct OpenCV reduction
        # changes threshold decisions on existing checkpoints.
        size = (config.height, config.width)
        self._intermediate = get_resize_output_image_size(
            np.empty((*size, 3), np.uint8), proc.size["longest_edge"]
        )
        if not proc.do_resize or proc.resample != 1:
            raise ValueError("expected SmolVLM Lanczos image processor")

        base = AutoModelForImageTextToText.from_pretrained(
            path,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
            local_files_only=True,
        ).model
        adapter = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            target_modules=r"text_model\.layers\.\d+\.(self_attn|mlp)\.(q|k|v|o|gate|up|down)_proj",
        )
        self.model = get_peft_model(base, adapter, autocast_adapter_dtype=True)
        self.base = base
        base.vision_model.requires_grad_(not config.freeze_vision)
        if not config.freeze_vision:
            base.vision_model.float()
        self.action_head = self._make_head(base.config.text_config.hidden_size, config).to(
            "cuda", torch.float32
        )
        self._token_cache = OrderedDict()
        self.optimizer = None
        self.reset_cache()

    def for_session(self):
        session = copy(self)
        # Tokenizers have mutable padding/truncation state. Only share model weights.
        session.processor = deepcopy(self.processor)
        session._token_cache = self._token_cache.copy()
        session.optimizer = None
        session.reset_cache()
        return session

    def reset_cache(self):
        self.cache = deque(maxlen=self.config.history_k)
        self.window = ()
        self.prompt = self.tokens = None

    def _prepare_pixels(self, windows, k):
        import torch

        proc = self.processor.image_processor
        # Without splitting, SmolVLM squares the global image at max_image_size.
        edge = proc.max_image_size["longest_edge"]

        size = (self.config.height, self.config.width)
        images = []
        for window in windows:
            for frame in _frames(window, k):
                image = torch.as_tensor(
                    np.ascontiguousarray(frame), device="cuda"
                ).permute(2, 0, 1)
                for (h, w), lanczos in (
                    (size, False),
                    (self._intermediate, True),
                    ((edge, edge), True),
                ):
                    image = _resize_axis(image, w, lanczos)
                    image = _resize_axis(image.transpose(1, 2), h, lanczos).transpose(
                        1, 2
                    )
                images.append(image)
        pixels = torch.stack(images).view(len(windows), k, 3, edge, edge).flip(2)
        if proc.do_rescale:
            pixels = (pixels.double() * proc.rescale_factor).float()
        else:
            pixels = pixels.float()
        if proc.do_normalize:
            pixels -= pixels.new_tensor(proc.image_mean)[:, None, None]
            pixels /= pixels.new_tensor(proc.image_std)[:, None, None]
        return SimpleNamespace(
            pixel_values=pixels,
            pixel_attention_mask=torch.ones((), dtype=torch.long, device="cuda").expand(
                len(windows), k, edge, edge
            ),
        )

    def _tokenize(self, instructions, k):
        proc = self.processor
        text = [proc.image_token * k + format_vla_instruction(t) for t in instructions]
        if any(t.count(proc.image_token) != k for t in text):
            raise ValueError("unexpected image token in instruction")
        grid = [[0] * k for _ in text]
        prompts = proc.expand_text_with_image_tokens(text, grid, grid)
        tokens = proc.tokenizer(prompts, padding=True, return_tensors="pt")
        return tokens.input_ids.cuda(), tokens.attention_mask.cuda()

    def _session_tokens(self, instruction, k):
        key = instruction, k
        if key not in self._token_cache:
            self._token_cache[key] = self._tokenize([instruction], k)
            if len(self._token_cache) > 16:
                self._token_cache.popitem(last=False)
        self._token_cache.move_to_end(key)
        return self._token_cache[key]

    def _vision(self, data, images=slice(None)):
        import torch

        return self.base.get_image_features(
            data.pixel_values[:, images].to("cuda", torch.bfloat16),
            data.pixel_attention_mask[:, images].cuda(),
        )

    def _language(self, tokens, features):
        ids, mask = tokens
        embeds = self.base.get_input_embeddings()(ids)
        embeds = embeds.masked_scatter(
            (ids == self.base.config.image_token_id).unsqueeze(-1), features
        )
        return self.base.text_model(
            inputs_embeds=embeds, attention_mask=mask, use_cache=False
        ).last_hidden_state[:, -1]

    def _head(self, hidden):
        out = self.action_head(hidden.float()).reshape(len(hidden), -1, 4)
        return out[:, :, :3], out[:, :, 3]

    def forward(self, frames, instructions):
        import torch

        data = self._prepare_pixels(frames, self.config.history_k)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hidden = self._language(
                self._tokenize(instructions, self.config.history_k), self._vision(data)
            )
        return self._head(hidden)

    def set_up_threshold(self, threshold):
        self._state.config = replace(
            self.config, up_threshold=threshold, offline_gate_passed=False
        )

    def _optimizer_groups(self):
        vision = (
            []
            if self.config.freeze_vision
            else list(self.base.vision_model.parameters())
        )
        ids = {id(p) for p in vision}
        params = [
            p for p in self.model.parameters() if p.requires_grad and id(p) not in ids
        ]
        groups = [{"params": params + list(self.action_head.parameters())}]
        if vision:
            groups.append({"params": vision, "vision": True})
        return groups

    def _begin_update(self, lr, vision_lr):
        import torch

        self.reset_cache()
        self.model.train()
        if self.config.freeze_vision:
            self.base.vision_model.eval()
        if self.optimizer is None:
            self.optimizer = torch.optim.AdamW(self._optimizer_groups(), lr=lr)
        vision_rate = lr * 0.1 if vision_lr is None else vision_lr
        for group in self.optimizer.param_groups:
            group["lr"] = vision_rate if group.get("vision") else lr
        self.optimizer.zero_grad(set_to_none=True)

    def _finish_update(self, loss):
        import torch

        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        params = [p for group in self.optimizer.param_groups for p in group["params"]]
        if not torch.stack(
            [torch.isfinite(p.grad).all() for p in params if p.grad is not None]
        ).all():
            raise ValueError("nonfinite gradients")
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0, error_if_nonfinite=True)
        if self.config.offline_gate_passed:
            self._state.config = replace(self.config, offline_gate_passed=False)
        self.optimizer.step()

    def train_step(
        self,
        frames,
        instructions,
        directions,
        ups,
        mask,
        weights,
        *,
        lr=1e-4,
        up_pos_weight=4.0,
        up_loss_weight=1.0,
        up_mask=None,
        direction_class_weights=None,
        vision_lr=None,
    ):
        import torch
        import torch.nn.functional as F

        self._begin_update(lr, vision_lr)
        d, u = self.forward(frames, instructions)

        def tensor(x):
            return torch.as_tensor(x, device="cuda", dtype=torch.float32)

        class_weights = _class_weights(direction_class_weights)
        ce = F.cross_entropy(
            d.transpose(1, 2),
            torch.as_tensor(directions, device="cuda", dtype=torch.long),
            weight=None if class_weights is None else tensor(class_weights),
            reduction="none",
        )
        bce = F.binary_cross_entropy_with_logits(
            u, tensor(ups), pos_weight=tensor(up_pos_weight), reduction="none"
        )
        valid = tensor(mask)
        if up_mask is not None:
            up_valid = torch.minimum(valid, tensor(up_mask))
            bce = bce * up_valid * (valid.sum() / up_valid.sum().clamp_min(1))
        loss = (
            (ce + up_loss_weight * bce) * valid * tensor(weights)[:, None]
        ).sum() / valid.sum()
        self._finish_update(loss)
        return loss.item()

    def predict_step(self, frames, instruction, *, reset_cache=False):
        import torch

        start = perf_counter()
        instruction = format_vla_instruction(instruction)
        window = _frames(frames, self.config.history_k)
        if (
            reset_cache
            or self.prompt != instruction
            or not all(
                np.array_equal(a, b) for a, b in zip(self.window[1:], window[:-1])
            )
        ):
            self.reset_cache()
        hit = self.config.history_k > 1 and bool(self.cache)
        if self.model.training:
            self.model.eval()
        with torch.inference_mode():
            data = self._prepare_pixels([frames], 1 if hit else self.config.history_k)
            if not hit:
                self.tokens = self._session_tokens(instruction, self.config.history_k)
            torch.cuda.synchronize()
            ready = perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # Fixed ViT batch shape avoids BF16 rounding differences on cold windows.
                for i in range(data.pixel_values.shape[1]):
                    features = self._vision(data, slice(i, i + 1))
                    self.cache.extend(features.unbind(0))
            # Retain the actual overlap, even if the capture backend reuses buffers.
            self.window = (
                (*self.window[1:], window[-1].copy())
                if hit
                else tuple(image.copy() for image in window)
            )
            self.prompt = instruction
            combined = torch.stack(tuple(self.cache))
            torch.cuda.synchronize()
            vision = perf_counter()
            hidden = self._language(self.tokens, combined)
            torch.cuda.synchronize()
            language = perf_counter()
            outputs = self._head(hidden)
            return (
                *(head[0].cpu().numpy() for head in outputs),
                _telemetry([start, ready, vision, language, perf_counter()], hit),
            )


def read_vla_checkpoint_config(path):
    return VLAConfig.from_json(
        (Path(path) / "vla_config.json").read_text(encoding="utf8")
    )


def validate_weights(weights):
    import torch

    if not weights or not all(
        isinstance(t, torch.Tensor)
        and t.dtype in (torch.float32, torch.bfloat16)
        and torch.isfinite(t).all()
        for t in weights.values()
    ):
        raise ValueError("invalid checkpoint weights")


def save_vla_checkpoint(engine, path):
    path = Path(path)
    if (path / "holdout_gate.json").exists():
        raise ValueError("cannot replace an evaluated checkpoint")
    path.mkdir(parents=True, exist_ok=True)
    if engine.config.backend == "linear_stub":
        np.savez(path / "stub_weights.npz", weights=engine.weights)
    else:
        import torch
        from peft import get_peft_model_state_dict

        validate_weights(
            get_peft_model_state_dict(engine.model, save_embedding_layers=False)
        )
        validate_weights(engine.action_head.state_dict())
        if not engine.config.freeze_vision:
            validate_weights(engine.base.vision_model.state_dict())
        engine.model.save_pretrained(path / "adapter", save_embedding_layers=False)
        torch.save(engine.action_head.state_dict(), path / "action_head.pt")
        if not engine.config.freeze_vision:
            torch.save(engine.base.vision_model.state_dict(), path / "vision.pt")
    (path / "vla_config.json").write_text(engine.config.to_json(), encoding="utf8")


def load_vla_checkpoint(path, *, require_live_gate=False):
    path = Path(path)
    config = read_vla_checkpoint_config(path)
    if require_live_gate and not config.offline_gate_passed:
        raise ValueError("live VLA requires offline_gate_passed=True")
    if config.backend == "linear_stub":
        engine = LinearStubVLAEngine(config)
        with np.load(path / "stub_weights.npz", allow_pickle=False) as data:
            weights = data["weights"]
            if (
                weights.shape != engine.weights.shape
                or weights.dtype != engine.weights.dtype
                or not np.isfinite(weights).all()
            ):
                raise ValueError("invalid stub weights")
            engine.weights = weights
        return engine
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    engine = SmolVLM2VLAEngine(config)
    adapter = path / "adapter"
    meta = json.loads((adapter / "adapter_config.json").read_text(encoding="utf8"))
    state = load_file(adapter / "adapter_model.safetensors")
    head = torch.load(path / "action_head.pt", weights_only=True, map_location="cpu")

    validate_weights(state)
    validate_weights(head)
    if (
        meta["r"] != config.lora_r
        or meta["lora_alpha"] != config.lora_alpha
        or state.keys()
        != get_peft_model_state_dict(engine.model, save_embedding_layers=False).keys()
    ):
        raise ValueError("invalid adapter")
    set_peft_model_state_dict(engine.model, state)
    engine.action_head.load_state_dict(head)
    if not config.freeze_vision:
        vision = torch.load(path / "vision.pt", weights_only=True, map_location="cpu")
        validate_weights(vision)
        engine.base.vision_model.load_state_dict(vision)
    engine.model.eval()
    return engine
