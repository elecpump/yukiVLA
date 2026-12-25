"""CPU-only frame windows and factorized action decoding."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import dataset_v2 as ds
from .contracts_v2 import (
    ActionChunk,
    ActionSpec,
    KeyTapSpec,
    validate_chunk_against_task,
)

DIRECTIONS = ("STOP", "LEFT", "RIGHT")


def format_vla_instruction(instruction):
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("expected nonempty instruction")
    return instruction.strip()


def decode_logits_to_chunk(
    dir_logits,
    up_logits,
    *,
    task,
    decision_id,
    source_frame_id,
    source_captured_at_ms,
    max_commit_steps=1,
    up_threshold=0.5,
    step_duration_ms=50,
    chunk_id=None,
) -> tuple[ActionChunk, dict]:
    d, u = (np.asarray(x, dtype=np.float64) for x in (dir_logits, up_logits))
    if u.ndim != 1 or not u.size or d.shape != (u.size, 3):
        raise ValueError("expected [H,3] and [H]")
    if not np.isfinite(d).all() or not np.isfinite(u).all():
        raise ValueError("nonfinite logits")
    if type(max_commit_steps) is not int or not 1 <= max_commit_steps <= min(2, u.size):
        raise ValueError("invalid max_commit_steps")
    if (
        type(step_duration_ms) is not int
        or step_duration_ms < 1
        or not 0 <= up_threshold <= 1
    ):
        raise ValueError("invalid step duration or threshold")
    with np.errstate(over="ignore", under="ignore"):
        probs = np.exp(d - d.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        up = np.exp(-np.logaddexp(0, -u))
    if chunk_id is None:
        chunk_id = f"vla-{decision_id}-{source_frame_id}"
    deadline = source_captured_at_ms + task.decision_timeout_ms
    first = chunk_end = deadline
    if max_commit_steps > 1:
        chunk_end = min(deadline, source_captured_at_ms + task.action_timeout_ms)
        budget = chunk_end - source_captured_at_ms
        # The first deadline includes inference. Only the second step starts
        # at a scheduled boundary, potentially one watchdog tick late.
        hold = task.default_tap_hold_ms
        first_hold = hold if up[0] >= up_threshold else 0
        reserve = hold + 20 if up[1] >= up_threshold else 1
        inference_allowance = min(150, task.inference_timeout_ms)
        first_duration = max(
            inference_allowance + first_hold, min(step_duration_ms, budget // 2)
        )
        first = source_captured_at_ms + max(1, min(first_duration, budget - reserve))
    steps = []
    for i, index in enumerate(d.argmax(axis=1)):
        action_id = f"{chunk_id}-{i}"
        taps = ()
        if up[i] >= up_threshold:
            taps = (
                KeyTapSpec(
                    "UP",
                    task.default_tap_hold_ms,
                    f"{action_id}-tap",
                    release_held_first=True,
                ),
            )
        steps.append(
            ActionSpec(
                (DIRECTIONS[index],) if index and not taps else (),
                taps,
                action_id,
                first if i == 0 else chunk_end,
            )
        )
    chunk = ActionChunk(
        chunk_id,
        decision_id,
        source_frame_id,
        source_captured_at_ms,
        deadline,
        tuple(steps),
        max_commit_steps,
    )
    validate_chunk_against_task(chunk, task)
    return chunk, {
        "direction_probs": probs.tolist(),
        "up_probs": up.tolist(),
        "confidence": float(probs[0].max()),
    }


@dataclass(frozen=True)
class VLASample:
    episode_id: str
    frame_index: int
    frame_id: int
    capture_start_ms: int
    frame_paths: tuple[Path, ...]
    instruction: str
    direction_targets: tuple[int, ...]
    up_targets: tuple[float, ...]
    step_mask: tuple[float, ...]
    sample_weight: float


def build_vla_samples(
    manifest,
    split="train",
    *,
    history_k=2,
    horizon_h=4,
    subset_size=None,
    allow_holdout=False,
    verify_files=False,
    transition_radius=1,
    transition_boost=4.0,
):
    if split not in ("train", "val", "holdout") or (
        split == "holdout" and allow_holdout is not True
    ):
        raise ValueError("invalid split or unauthorized holdout")
    if min(history_k, horizon_h) < 1:
        raise ValueError("invalid window")
    m = ds.verify_manifest(manifest, verify_files=verify_files)
    entries = m["splits"][split]
    if subset_size is not None:
        if split != "train" or str(subset_size) not in m["subsets"]:
            raise ValueError("invalid train subset")
        ids = set(m["subsets"][str(subset_size)])
        entries = [e for e in entries if e["episode_id"] in ids]
    samples = []
    for e in entries:
        boundary = 0
        if e["collection_source"] in ("dagger", "takeover"):
            meta = (
                e
                if "takeover_at_ms" in e
                else ds.read_json(Path(e["path"]) / "meta.json")
            )
            boundary = meta.get("takeover_at_ms")
            if boundary is None:
                continue
            if type(boundary) is not int or boundary < 0:
                raise ValueError("invalid takeover boundary")
        rows = ds.trajectory(e)
        paths = [Path(e["path"]) / r["image_path"] for r in rows]
        weights, _ = ds.compute_transition_weights(
            rows, radius=transition_radius, boost=transition_boost
        )
        targets = [
            (DIRECTIONS.index(d), float(bool(up)), 1.0) for d, up in ds.labels(rows)
        ]
        targets.extend([(0, 0.0, 0.0)] * (horizon_h - 1))
        for i, row in enumerate(rows):
            if row["capture_start_ms"] < boundary:
                continue
            samples.append(
                VLASample(
                    e["episode_id"],
                    i,
                    row["frame_id"],
                    row["capture_start_ms"],
                    tuple(paths[max(0, j)] for j in range(i - history_k + 1, i + 1)),
                    format_vla_instruction(e["instruction"]),
                    *zip(*targets[i : i + horizon_h]),
                    weights[i],
                )
            )
    return samples
