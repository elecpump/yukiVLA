"""Weighted behavior cloning, validation selection and explicit sealed evaluation."""

import argparse
import csv
import itertools
import json
import math
import random
from collections import Counter, deque
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from . import dataset_v2 as ds
from . import eval_offline
from .contracts import FramePacket, Source, load_json
from .contracts_v2 import VerificationInput
from .hk_dirtmouth import (
    DirtmouthPerceptor,
    DirtmouthTaskId,
    DirtmouthTaskVerifier,
    dirtmouth_task_spec,
)
from .vla_action import CausalUpCooldown, build_vla_samples, format_vla_instruction
from .vla_model import (
    LinearStubVLAEngine,
    SmolVLM2VLAEngine,
    VLAConfig,
    load_vla_checkpoint,
    read_vla_checkpoint_config,
    save_vla_checkpoint,
)
from .vla_policy import VLAPolicy


def load_recovery_boundaries(paths):
    """Merge train-only reversal times without modifying episode metadata."""
    boundaries = {}

    def add(key, value):
        if (
            not isinstance(key, str)
            or not key.strip()
            or type(value) is not int
            or value < 0
        ):
            raise ValueError(f"invalid recovery boundary: {key!r} = {value!r}")
        if boundaries.setdefault(key, value) != value:
            raise ValueError(f"conflicting recovery boundaries for {key}")

    for path in map(Path, paths):
        with path.open(encoding="utf-8-sig", newline="") as f:
            if path.suffix.lower() == ".csv":
                rows = csv.DictReader(f)
                if not {"episode_id", "recovery_start_ms"}.issubset(
                    rows.fieldnames or ()
                ):
                    raise ValueError(f"missing recovery columns in {path}")
                for row in rows:
                    raw = row["recovery_start_ms"]
                    if raw is None:
                        raise ValueError(f"incomplete recovery row in {path}")
                    if raw.strip():
                        add(
                            row["episode_id"],
                            int(raw) if raw.strip().isdecimal() else raw,
                        )
                continue
            match load_json(f.read()):
                case {"accepted": list(rows)}:
                    for row in rows:
                        if not isinstance(row, dict) or not row.get("episode_id"):
                            raise ValueError(f"invalid accepted row in {path}")
                        value = row.get("recovery_start_ms")
                        if value is not None and value != "":
                            add(row["episode_id"], value)
                case dict(data):
                    for key, value in data.items():
                        add(key, value)
                case _:
                    raise ValueError(f"invalid recovery summary in {path}")
    return boundaries


def _history_paths(sample, rng):
    k = len(sample.frame_paths)
    if not sample.history_candidates or k == 1:
        return sample.frame_paths
    if rng is None:
        raise ValueError("rng required for history_dt_range sampling")
    dt = rng.uniform(*sample.history_dt_range)
    past = []
    for slot in range(k - 1, 0, -1):
        target = sample.capture_start_ms - slot * dt
        _, path = min(sample.history_candidates, key=lambda pair: abs(pair[0] - target))
        past.append(path)
    return (*past, sample.frame_paths[-1])


def _batch(samples, *, rng=None, aug_shift_x_frac=0.0):
    if aug_shift_x_frac and rng is None:
        raise ValueError("rng required for horizontal shift augmentation")
    images = {}
    windows = []
    for s in samples:
        paths = _history_paths(s, rng)
        for path in paths:
            if path not in images:
                images[path] = cv2.imread(str(path))
                if images[path] is None:
                    raise ValueError(f"unreadable frame {path}")
        window = [images[p] for p in paths]
        if aug_shift_x_frac:
            dx = round(
                rng.uniform(-aug_shift_x_frac, aug_shift_x_frac) * window[0].shape[1]
            )
            transform = np.float32([[1, 0, dx], [0, 1, 0]])
            window = [
                cv2.warpAffine(
                    img, transform, img.shape[1::-1], borderMode=cv2.BORDER_REPLICATE
                )
                for img in window
            ]
        windows.append(window)
    return (
        windows,
        [s.instruction for s in samples],
        np.array([s.direction_targets for s in samples]),
        np.array([s.up_targets for s in samples]),
        np.array([s.step_mask for s in samples]),
        np.array([s.sample_weight for s in samples]),
    )


def _val_score(overall):
    if overall.get("direction_macro_f1") is None:
        raise ValueError("no validation directions")
    if overall.get("illegal_action_count", 0) > 0:
        return -1.0
    parts = [
        overall[k]
        for k in (
            "direction_macro_f1",
            "up_event_f1",
            "stop_event_recall",
            "reversal_event_recall",
        )
        if overall.get(k) is not None
    ]
    false_rate = overall.get("false_interact_rate") or 0.0
    return sum(parts) / len(parts) - false_rate


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")


def _direction_weights(samples, mode):
    if mode == "none":
        return None
    counts = Counter(
        d
        for sample in samples
        for d, valid in zip(sample.direction_targets, sample.step_mask)
        if valid
    )
    exponent = {"inv": -1, "sqrt_inv": -0.5}[mode]
    raw = {d: n**exponent for d, n in counts.items()}
    mean = sum(raw.values()) / len(raw)
    return [raw.get(d, mean) / mean for d in range(3)]


def _lr_multiplier(step, total, schedule, warmup_ratio, min_lr_ratio):
    """Zero-based update. Warmup ends at peak, cosine ends at the floor."""
    warmup = math.ceil(total * warmup_ratio)
    if step < warmup:
        return (step + 1) / warmup
    if schedule == "constant" or total == 1:
        return 1.0
    peak = max(0, warmup - 1)
    progress = (step - peak) / (total - 1 - peak)
    return min_lr_ratio + (1 - min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2


def _calibrate(engine, manifest):
    cfg = engine.config
    sessions = {i / 20: {} for i in range(1, 19)}
    for entry in manifest["splits"]["val"]:
        rows = ds.trajectory(entry)
        task = dirtmouth_task_spec(entry["task_id"])
        annotated = list(ds.labels(rows))
        truth = [eval_offline._action(d, bool(up)) for d, up in annotated]
        times = [row["capture_start_ms"] for row in rows]
        frames = deque(maxlen=cfg.history_k)
        logits = []
        engine.reset_cache()
        instruction = format_vla_instruction(entry["instruction"])
        for i, row in enumerate(rows):
            reset = (
                i == 0
                or row["frame_id"] <= rows[i - 1]["frame_id"]
                or not 0 <= times[i] - times[i - 1] <= task.observation_timeout_ms
            )
            frames.append(cv2.imread(str(Path(entry["path"]) / row["image_path"])))
            d, u, _ = engine.predict_step(list(frames), instruction, reset_cache=reset)
            logits.append((d, u, reset))
        for threshold, by_session in sessions.items():
            cooldown = CausalUpCooldown()
            preds = []
            for row, t, (d, u, reset) in zip(rows, times, logits):
                if reset:
                    cooldown.reset()
                chunk, _ = cooldown.decode(
                    d,
                    u,
                    cooldown_ms=cfg.up_cooldown_ms,
                    task=task,
                    decision_id=row["frame_id"],
                    source_frame_id=row["frame_id"],
                    source_captured_at_ms=t,
                    max_commit_steps=cfg.max_commit_steps,
                    up_threshold=threshold,
                )
                preds.append(chunk.steps)
            counts = eval_offline.episode_counts(entry, annotated, truth, times, preds)
            by_session.setdefault(entry["recording_session_id"], Counter()).update(
                counts
            )

    def overall(by_session):
        total = Counter()
        for counts in by_session.values():
            total.update(counts)
        return eval_offline._report(total)

    def rank(item):
        threshold, overall = item
        safe = (overall.get("false_interact_rate") or 0) <= 0.01
        return safe, _val_score(overall), -abs(round(threshold * 20) - 10)

    threshold, report = max(((t, overall(c)) for t, c in sessions.items()), key=rank)
    return (
        threshold,
        report,
        {k: eval_offline._report(c) for k, c in sessions[threshold].items()},
    )


def train_bc(
    manifest,
    output,
    config=None,
    *,
    epochs=3,
    batch_size=4,
    lr=1e-4,
    subset_size=None,
    up_pos_weight=4.0,
    up_loss_weight=1.0,
    seed=42,
    history_dt_range: tuple[int, int] | None = None,
    aug_shift_x_frac: float = 0.0,
    zero_move_pre_up_frames: int | None = None,
    exclude_zero_move=False,
    trim_leading_stop=False,
    max_post_up_frames=None,
    up_dilate_pre=0,
    up_ignore_pre=0,
    up_ignore_post=0,
    dir_class_balance="none",
    unfreeze_vision=False,
    vision_lr=None,
    lr_schedule="constant",
    warmup_ratio=0.0,
    min_lr_ratio=0.1,
    calibrate_up_threshold=False,
    recovery_boundaries=None,
):
    if not 0 <= aug_shift_x_frac <= 0.2:
        raise ValueError("aug_shift_x_frac must be in [0, 0.2]")
    if min(epochs, batch_size) < 1 or not all(
        math.isfinite(v) and v > 0 for v in (lr, up_pos_weight, up_loss_weight)
    ):
        raise ValueError("invalid training parameters")
    if dir_class_balance not in ("none", "sqrt_inv", "inv"):
        raise ValueError("invalid direction class balance")
    if (
        lr_schedule not in ("constant", "cosine")
        or not 0 <= warmup_ratio <= 0.5
        or not 0 < min_lr_ratio <= 1
    ):
        raise ValueError("invalid learning rate schedule")
    if vision_lr is not None and (not math.isfinite(vision_lr) or vision_lr <= 0):
        raise ValueError("invalid vision learning rate")
    config = config or VLAConfig()
    if unfreeze_vision:
        config = replace(config, freeze_vision=False)
    output = Path(output)
    best = output / "best"
    if (best / "holdout_gate.json").exists():
        raise ValueError("use a fresh output directory after holdout evaluation")
    # The default full-file audit would read frozen episodes during selection.
    m = ds.verify_manifest(manifest, verify_files=False)
    for split in ("train", "val"):
        ds.audit_entries(m["splits"][split])
    config = replace(
        config, manifest_holdout_sha256=m["holdout_sha256"], offline_gate_passed=False
    )
    samples = build_vla_samples(
        m,
        "train",
        history_k=config.history_k,
        horizon_h=config.horizon_h,
        subset_size=subset_size,
        history_dt_range=history_dt_range,
        zero_move_pre_up_frames=zero_move_pre_up_frames,
        exclude_zero_move=exclude_zero_move,
        trim_leading_stop=trim_leading_stop,
        max_post_up_frames=max_post_up_frames,
        up_dilate_pre=up_dilate_pre,
        up_ignore_pre=up_ignore_pre,
        up_ignore_post=up_ignore_post,
        recovery_boundaries=recovery_boundaries,
        verify_files=False,
    )
    if not samples:
        raise ValueError(
            "no supervised training samples in the selected split or subset"
        )
    rng = random.Random(seed)
    if config.backend == "linear_stub":
        engine = LinearStubVLAEngine(config, seed)
    else:
        import torch

        torch.manual_seed(seed)
        engine = SmolVLM2VLAEngine(config)
    metrics = {
        "seed": seed,
        "subset_size": subset_size,
        "epochs": [],
        "best_epoch": None,
    }
    class_weights = _direction_weights(samples, dir_class_balance)
    if class_weights is not None:
        metrics["direction_class_weights"] = class_weights
    total_steps = epochs * math.ceil(len(samples) / batch_size)
    step = 0
    best_score = float("-inf")
    for epoch in range(1, epochs + 1):
        rng.shuffle(samples)
        losses = []
        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]
            multiplier = _lr_multiplier(
                step, total_steps, lr_schedule, warmup_ratio, min_lr_ratio
            )
            step += 1
            options = {}
            if up_ignore_pre or up_ignore_post:
                options["up_mask"] = np.array([s.up_mask or s.step_mask for s in batch])
            if class_weights is not None:
                options["direction_class_weights"] = class_weights
            if config.backend == "smolvlm2" and not config.freeze_vision:
                options["vision_lr"] = (
                    vision_lr if vision_lr is not None else lr * 0.1
                ) * multiplier
            loss = engine.train_step(
                *_batch(batch, rng=rng, aug_shift_x_frac=aug_shift_x_frac),
                **options,
                lr=lr * multiplier,
                up_pos_weight=up_pos_weight,
                up_loss_weight=up_loss_weight,
            )
            if not math.isfinite(loss):
                raise ValueError("nonfinite loss")
            losses.append(loss)
        if calibrate_up_threshold:
            threshold, overall, val_by_session = _calibrate(engine, m)
            engine.set_up_threshold(threshold)
        else:
            report = eval_offline.evaluate_manifest_split(
                m,
                split="val",
                predictor=VLAPolicy(engine),
                history=config.history_k,
                horizon=config.horizon_h,
            )
            overall = report["overall"]
            val_by_session = report["per_session"]
        score = _val_score(overall)
        if score > best_score:
            best_score = score
            save_vla_checkpoint(engine, best)
            metrics["best_epoch"] = epoch
            metrics["up_threshold"] = engine.config.up_threshold
        metrics["epochs"].append(
            {
                "epoch": epoch,
                "up_threshold": engine.config.up_threshold,
                "loss": sum(losses) / len(losses),
                "val_score": score,
                "val": overall,
                "val_by_session": val_by_session,
            }
        )
        _write(output / "train_metrics.json", metrics)
    return metrics


def _wrong_targets(entry):
    # Supply a completed interaction so the verifier must discriminate the goal.
    wrong = [dirtmouth_task_spec(t) for t in DirtmouthTaskId if t != entry["task_id"]]
    rows = ds.trajectory(entry)
    for previous, row in itertools.pairwise(rows):
        t = row["capture_start_ms"]
        image = cv2.imread(str(Path(entry["path"]) / row["image_path"]))
        frame = FramePacket(row["frame_id"], t, Source.REPLAY, image)
        for task in wrong:
            yield VerificationInput(
                task,
                t,
                frame,
                context={
                    "session_id": entry["episode_id"],
                    "interact_attempts": 1,
                    "last_tap_frame_id": previous["frame_id"],
                    "last_tap_completed_at_ms": previous["capture_start_ms"],
                },
            )


def evaluate_holdout_gate(manifest, checkpoint):
    path = Path(checkpoint)
    config = read_vla_checkpoint_config(path)
    gate = path / "holdout_gate.json"
    if gate.exists() or config.offline_gate_passed:
        raise ValueError("holdout already evaluated")
    m = ds.verify_manifest(manifest, verify_files=False)
    if config.manifest_holdout_sha256 != m["holdout_sha256"]:
        raise ValueError("holdout seal mismatch")
    policy = VLAPolicy(load_vla_checkpoint(path))
    # Reserve the evaluation before accessing any frozen episode. Fail closed on interruption.
    with gate.open("x", encoding="utf8") as f:
        json.dump({"status": "started", "offline_gate_passed": False}, f)
    ds.audit_entries(m["splits"]["holdout"])
    report = eval_offline.evaluate_manifest_split(
        m,
        split="holdout",
        verifier=DirtmouthTaskVerifier(DirtmouthPerceptor(), independent=True),
        negatives_by_episode={
            e["episode_id"]: _wrong_targets(e) for e in m["splits"]["holdout"]
        },
        predictor=policy,
        history=config.history_k,
        horizon=config.horizon_h,
    )
    overall = report["overall"]
    gates = overall["gates"]
    passed = (
        set(overall.get("present_directions", ())) == {"LEFT", "RIGHT", "STOP"}
        and overall["wrong_task_checks"] > 0
        and gates.get("up_event_f1") is True
        and gates.get("stop_event_recall") is True
        and gates.get("false_interact_rate") is True
        and (
            not overall["reversal_support"]
            or gates.get("reversal_event_recall") is True
        )
        and gates.get("direction_macro_f1") is True
        and all(v is None or v is True for v in gates.values())
        and overall["illegal_action_count"] == overall["wrong_task_success_count"] == 0
    )
    report.update(
        offline_gate_passed=passed, manifest_holdout_sha256=m["holdout_sha256"]
    )
    _write(gate, report)
    (path / "vla_config.json").write_text(
        replace(config, offline_gate_passed=passed).to_json(), encoding="utf8"
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--backend", choices=("linear_stub", "smolvlm2"), default="smolvlm2"
    )
    parser.add_argument("--base-model", default=VLAConfig.base_model_path)
    parser.add_argument("--history-dt-range", nargs=2, type=int, metavar=("MIN", "MAX"))
    parser.add_argument("--aug-shift-x-frac", type=float, default=0.0)
    parser.add_argument("--zero-move-pre-up-frames", type=int)
    parser.add_argument("--history", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--max-commit-steps", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--subset-size", type=int)
    parser.add_argument("--up-pos-weight", type=float, default=4.0)
    parser.add_argument("--up-loss-weight", type=float, default=1.0)
    parser.add_argument("--eval-holdout", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exclude-zero-move", action="store_true")
    parser.add_argument("--trim-leading-stop", action="store_true")
    parser.add_argument("--max-post-up-frames", type=int, default=None)
    parser.add_argument("--up-dilate-pre", type=int, default=0)
    parser.add_argument("--up-ignore-pre", type=int, default=0)
    parser.add_argument("--up-ignore-post", type=int, default=0)
    parser.add_argument(
        "--dir-class-balance", choices=("none", "sqrt_inv", "inv"), default="none"
    )
    parser.add_argument("--unfreeze-vision", action="store_true")
    parser.add_argument("--vision-lr", type=float, default=None)
    parser.add_argument(
        "--lr-schedule", choices=("constant", "cosine"), default="constant"
    )
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--calibrate-up-threshold", action="store_true")
    parser.add_argument("--recovery-summary", action="extend", nargs="+", type=Path)
    parser.add_argument("--up-cooldown-ms", type=int, default=0)
    args = parser.parse_args(argv)
    config = VLAConfig(
        backend=args.backend,
        freeze_vision=not args.unfreeze_vision,
        base_model_path=args.base_model,
        history_k=args.history,
        horizon_h=args.horizon,
        max_commit_steps=args.max_commit_steps,
        up_cooldown_ms=args.up_cooldown_ms,
    )
    metrics = train_bc(
        args.manifest,
        args.output,
        config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        subset_size=args.subset_size,
        up_pos_weight=args.up_pos_weight,
        up_loss_weight=args.up_loss_weight,
        seed=args.seed,
        recovery_boundaries=(
            load_recovery_boundaries(args.recovery_summary)
            if args.recovery_summary
            else None
        ),
        history_dt_range=tuple(args.history_dt_range)
        if args.history_dt_range
        else None,
        aug_shift_x_frac=args.aug_shift_x_frac,
        zero_move_pre_up_frames=args.zero_move_pre_up_frames,
        exclude_zero_move=args.exclude_zero_move,
        trim_leading_stop=args.trim_leading_stop,
        max_post_up_frames=args.max_post_up_frames,
        up_dilate_pre=args.up_dilate_pre,
        up_ignore_pre=args.up_ignore_pre,
        up_ignore_post=args.up_ignore_post,
        dir_class_balance=args.dir_class_balance,
        vision_lr=args.vision_lr,
        lr_schedule=args.lr_schedule,
        warmup_ratio=args.warmup_ratio,
        min_lr_ratio=args.min_lr_ratio,
        calibrate_up_threshold=args.calibrate_up_threshold,
    )
    print(json.dumps(metrics))
    if args.eval_holdout:
        print(json.dumps(evaluate_holdout_gate(args.manifest, args.output / "best")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
