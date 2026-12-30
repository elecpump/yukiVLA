"""Behaviour cloning and one-shot offline scoring for combat v1."""

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .combat_config import CombatVLAConfig
from .combat_dataset import build_combat_samples, verify_combat_manifest
from .combat_eval import _evaluate_entries, evaluate_combat_manifest_split
from .combat_model import (
    CombatLinearStubEngine,
    CombatSmolVLM2Engine,
    load_combat_checkpoint,
    read_combat_checkpoint_config,
    save_combat_checkpoint,
)
from .vla_train import _lr_multiplier


def _frames(sample, rng=None, dt_range=None, shift=0):
    paths = sample.frame_paths
    if dt_range:
        dt = rng.uniform(*dt_range)
        paths = [
            min(
                sample.history_candidates,
                key=lambda pair: abs(pair[0] - (sample.at_ms - i * dt)),
            )[1]
            for i in reversed(range(len(paths)))
        ]
    images = [cv2.imread(str(p)) for p in paths]
    if shift:
        h, w = images[0].shape[:2]
        dx = round(rng.uniform(-shift, shift) * w)
        images = [
            cv2.warpAffine(
                x,
                np.float32([[1, 0, dx], [0, 1, 0]]),
                (w, h),
                borderMode=cv2.BORDER_REPLICATE,
            )
            for x in images
        ]
    return images


def _weights(samples, balance, positive):
    weights = {"attack": [1, min(20.0, positive)]}
    if balance:
        for k in ("move", "aim"):
            counts = np.bincount(
                [v for s in samples for v, m in zip(s.targets[k], s.masks[k]) if m],
                minlength=3,
            )
            weights[k] = np.clip(counts.sum() / np.maximum(1, 3 * counts), 0.25, 5.0)
    return weights


def _calibrate(engine, samples):
    # Cache first-step probabilities once. Never calibrate on masked negatives.
    rows = {"jump": [], "attack": []}
    previous = None
    for s in samples:
        logits = engine.predict_step(
            _frames(s), s.instruction, reset_cache=s.episode_id != previous
        )
        previous = s.episode_id
        for i, name in enumerate(rows, 2):
            if s.masks[name][0]:
                rows[name].append(
                    (float(np.exp(-np.logaddexp(0, -logits[i][0]))), s.targets[name][0])
                )
    grids = {
        "jump": tuple(i / 20 for i in range(7, 14)),
        "attack": tuple(i / 20 for i in range(6, 15)),
    }
    changes = {}
    for name, pairs in rows.items():
        if not pairs or len({y for _, y in pairs}) < 2:
            continue
        prob, y = np.array(pairs).T

        def score(t, prob=prob, y=y):
            pred = prob >= t
            denom = pred.sum() + y.sum()
            return (2 * (pred * y).sum() / denom if denom else 0.0), -abs(t - 0.5)

        changes[name + "_threshold"] = max(grids[name], key=score)
    engine.set_thresholds(**changes)


def train_combat_bc(
    manifest,
    output,
    config,
    *,
    epochs=1,
    batch_size=8,
    lr=1e-4,
    vision_lr=None,
    lr_schedule="cosine",
    warmup_ratio=0.05,
    min_lr_ratio=0.1,
    history_dt_range=None,
    aug_shift_x_frac=0.0,
    aim_at_attack_weight=3.0,
    attack_pos_weight=5.0,
    dir_class_balance=False,
    calibrate_thresholds=False,
    trim_leading_stop=False,
    seed=42,
    latency_offset_ms=0,
):
    if (
        epochs < 1
        or batch_size < 1
        or lr_schedule not in ("cosine", "constant")
        or not 0 <= warmup_ratio < 1
        or not 0 < min_lr_ratio <= 1
        or not 0 <= aug_shift_x_frac < 1
        or not math.isfinite(attack_pos_weight)
        or attack_pos_weight <= 0
    ):
        raise ValueError("training settings")
    output = Path(output)
    best = output / "best"
    if (best / "holdout_gate.json").exists():
        raise ValueError("sealed checkpoint")
    m = verify_combat_manifest(manifest, False)
    config = replace(
        config, offline_gate_passed=False, manifest_holdout_sha256=m["holdout_sha256"]
    )
    samples = build_combat_samples(
        m,
        config=config,
        history_dt_range=history_dt_range,
        latency_offset_ms=latency_offset_ms,
        trim_leading_stop=trim_leading_stop,
    )
    if not samples:
        raise ValueError("empty training data")
    if calibrate_thresholds:
        val = build_combat_samples(
            m, "val", config=config, latency_offset_ms=latency_offset_ms
        )
    rng = np.random.default_rng(seed)
    engine = (
        CombatLinearStubEngine(config, seed)
        if config.backend == "linear_stub"
        else CombatSmolVLM2Engine(config)
    )
    weights = _weights(samples, dir_class_balance, attack_pos_weight)
    indices = np.repeat(
        np.arange(len(samples)), [int(s.sample_weight) for s in samples]
    )
    total = epochs * math.ceil(len(indices) / batch_size)
    step = 0
    high = -1
    metrics = []
    for epoch in range(epochs):
        rng.shuffle(indices)
        losses = []
        for start in range(0, len(indices), batch_size):
            batch = [samples[i] for i in indices[start : start + batch_size]]
            scale = _lr_multiplier(step, total, lr_schedule, warmup_ratio, min_lr_ratio)
            opts = {}
            if config.backend == "smolvlm2" and vision_lr is not None:
                opts["vision_lr"] = vision_lr * scale
            result = engine.train_step(
                [_frames(s, rng, history_dt_range, aug_shift_x_frac) for s in batch],
                [s.instruction for s in batch],
                {k: [s.targets[k] for s in batch] for k in batch[0].targets},
                masks={k: [s.masks[k] for s in batch] for k in batch[0].masks},
                class_weights=weights,
                aim_at_attack_weight=aim_at_attack_weight,
                lr=lr * scale,
                **opts,
            )
            losses.append(result["loss"])
            step += 1
        if config.backend == "smolvlm2":
            engine.model.eval()
        if calibrate_thresholds:
            _calibrate(engine, val)
        report = evaluate_combat_manifest_split(m, engine=engine)["overall"]
        if not report["frames"]:
            raise ValueError("no valid validation frames")
        score = (
            sum(
                report[k]
                for k in (
                    "move_macro_f1",
                    "aim_macro_f1",
                    "jump_onset_f1_100ms",
                    "attack_event_f1_100ms",
                )
            )
            / 4
        )
        if score > high:
            save_combat_checkpoint(engine, best)
            high = score
        metrics.append(
            {
                "epoch": epoch + 1,
                "loss": float(np.mean(losses)),
                "val": report,
                "score": score,
                "best_score": high,
                "jump_threshold": engine.config.jump_threshold,
                "attack_threshold": engine.config.attack_threshold,
            }
        )
        (output / "train_metrics.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False), encoding="utf8"
        )
    return metrics


def evaluate_combat_holdout_gate(manifest, checkpoint, *, minimum_scores=None):
    """No implicit live authorization. Supply predeclared minimum F1 scores to enable it."""
    path = Path(checkpoint)
    gate = path / "holdout_gate.json"
    cfg = read_combat_checkpoint_config(path)
    if gate.exists() or cfg.offline_gate_passed:
        raise ValueError("holdout already evaluated")
    m = verify_combat_manifest(manifest, False)
    if cfg.manifest_holdout_sha256 != m["holdout_sha256"]:
        raise ValueError("holdout seal mismatch")
    required = {
        "move_macro_f1",
        "aim_macro_f1",
        "jump_onset_f1_100ms",
        "attack_event_f1_100ms",
    }
    if minimum_scores is not None and (
        set(minimum_scores) != required
        or not all(0 < v <= 1 for v in minimum_scores.values())
    ):
        raise ValueError("invalid gate thresholds")
    engine = load_combat_checkpoint(path)
    with gate.open("x", encoding="utf8") as file:
        json.dump(
            {
                "status": "started",
                "offline_gate_passed": False,
                "minimum_scores": minimum_scores,
            },
            file,
        )
    report = _evaluate_entries(m["splits"]["holdout"], engine)
    scores = report["overall"]
    passed = bool(
        minimum_scores
        and scores["frames"]
        and all(scores[k] >= v for k, v in minimum_scores.items())
    )
    report.update(
        status="complete",
        minimum_scores=minimum_scores,
        offline_gate_passed=passed,
        manifest_holdout_sha256=m["holdout_sha256"],
    )
    gate.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    (path / "combat_config.json").write_text(
        replace(cfg, offline_gate_passed=passed).to_json(), encoding="utf8"
    )
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--backend", choices=("linear_stub", "smolvlm2"), default="smolvlm2")
    p.add_argument("--base-model", default=CombatVLAConfig().base_model_path)
    p.add_argument("--freeze-vision", action="store_true")
    p.add_argument("--unfreeze-vision", dest="freeze_vision", action="store_false")
    for flag in (
        "enable-dash",
        "enable-focus",
        "dir-class-balance",
        "calibrate-thresholds",
        "trim-leading-stop",
    ):
        p.add_argument("--" + flag, action="store_true")
    for flag, default in (
        ("epochs", 1),
        ("batch-size", 8),
        ("latency-offset-ms", 0),
        ("seed", 42),
    ):
        p.add_argument("--" + flag, type=int, default=default)
    for flag, default in (
        ("lr", 1e-4),
        ("vision-lr", None),
        ("warmup-ratio", 0.05),
        ("min-lr-ratio", 0.1),
        ("aug-shift-x-frac", 0.0),
        ("aim-at-attack-weight", 3.0),
        ("attack-pos-weight", 5.0),
    ):
        p.add_argument("--" + flag, type=float, default=default)
    p.add_argument("--lr-schedule", choices=("cosine", "constant"), default="cosine")
    p.add_argument("--history-dt-range", nargs=2, type=int)
    opts = vars(p.parse_args(argv))
    cfg = CombatVLAConfig(
        base_model_path=opts.pop("base_model"),
        **{
            k: opts.pop(k)
            for k in ("backend", "freeze_vision", "enable_dash", "enable_focus")
        },
    )
    print(json.dumps(train_combat_bc(config=cfg, **opts)[-1], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
