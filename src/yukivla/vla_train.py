"""Weighted behavior cloning, validation selection and explicit sealed evaluation."""

import argparse
import itertools
import json
import math
import random
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from . import dataset_v2 as ds
from . import eval_offline
from .contracts import FramePacket, Source
from .contracts_v2 import VerificationInput
from .hk_dirtmouth import (
    DirtmouthPerceptor,
    DirtmouthTaskId,
    DirtmouthTaskVerifier,
    dirtmouth_task_spec,
)
from .vla_action import build_vla_samples
from .vla_model import (
    LinearStubVLAEngine,
    SmolVLM2VLAEngine,
    VLAConfig,
    load_vla_checkpoint,
    read_vla_checkpoint_config,
    save_vla_checkpoint,
)
from .vla_policy import VLAPolicy


def _batch(samples):
    images = {}
    for s in samples:
        for path in s.frame_paths:
            if path not in images:
                images[path] = cv2.imread(str(path))
                if images[path] is None:
                    raise ValueError(f"unreadable frame {path}")
    return (
        [[images[p] for p in s.frame_paths] for s in samples],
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
):
    if min(epochs, batch_size) < 1 or not all(
        math.isfinite(v) and v > 0 for v in (lr, up_pos_weight, up_loss_weight)
    ):
        raise ValueError("invalid training parameters")
    config = config or VLAConfig()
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
    best_score = float("-inf")
    for epoch in range(1, epochs + 1):
        rng.shuffle(samples)
        losses = []
        for start in range(0, len(samples), batch_size):
            loss = engine.train_step(
                *_batch(samples[start : start + batch_size]),
                lr=lr,
                up_pos_weight=up_pos_weight,
                up_loss_weight=up_loss_weight,
            )
            if not math.isfinite(loss):
                raise ValueError("nonfinite loss")
            losses.append(loss)
        report = eval_offline.evaluate_manifest_split(
            m,
            split="val",
            predictor=VLAPolicy(engine),
            history=config.history_k,
            horizon=config.horizon_h,
        )
        overall = report["overall"]
        score = _val_score(overall)
        if score > best_score:
            best_score = score
            save_vla_checkpoint(engine, best)
            metrics["best_epoch"] = epoch
        metrics["epochs"].append(
            {
                "epoch": epoch,
                "loss": sum(losses) / len(losses),
                "val_score": score,
                "val": overall,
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
    args = parser.parse_args(argv)
    config = VLAConfig(
        backend=args.backend,
        base_model_path=args.base_model,
        history_k=args.history,
        horizon_h=args.horizon,
        max_commit_steps=args.max_commit_steps,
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
    )
    print(json.dumps(metrics))
    if args.eval_holdout:
        print(json.dumps(evaluate_holdout_gate(args.manifest, args.output / "best")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
