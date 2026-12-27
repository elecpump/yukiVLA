"""CPU-only frame windows and factorized action decoding."""

from bisect import bisect_left
from collections.abc import Mapping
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
    suppress_up_ms=0,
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
    emit_up = up >= up_threshold
    if suppress_up_ms > 0:
        emit_up[: (suppress_up_ms + step_duration_ms - 1) // step_duration_ms] = False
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
        first_hold = hold if emit_up[0] else 0
        reserve = hold + 20 if emit_up[1] else 1
        inference_allowance = min(150, task.inference_timeout_ms)
        first_duration = max(
            inference_allowance + first_hold, min(step_duration_ms, budget // 2)
        )
        first = source_captured_at_ms + max(1, min(first_duration, budget - reserve))
    steps = []
    for i, index in enumerate(d.argmax(axis=1)):
        action_id = f"{chunk_id}-{i}"
        taps = ()
        if emit_up[i]:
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


@dataclass
class CausalUpCooldown:
    """Only step zero is an emitted decision. Later steps are forecasts."""

    last_up_ms: int | None = None

    def reset(self):
        self.last_up_ms = None

    def decode(self, d, u, *, source_captured_at_ms, cooldown_ms, **kwargs):
        t = source_captured_at_ms
        if self.last_up_ms is not None and t < self.last_up_ms:
            self.reset()
        remaining = (
            0 if self.last_up_ms is None else cooldown_ms - (t - self.last_up_ms)
        )
        chunk, info = decode_logits_to_chunk(
            d, u, source_captured_at_ms=t, suppress_up_ms=remaining, **kwargs
        )
        if any(tap.key == "UP" for tap in chunk.steps[0].taps):
            self.last_up_ms = t
        return chunk, info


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
    up_mask: tuple[float, ...] = ()
    history_candidates: tuple[tuple[int, Path], ...] = ()
    history_dt_range: tuple[int, int] | None = None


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
    history_dt_range: tuple[int, int] | None = None,
    zero_move_pre_up_frames: int | None = None,
    exclude_zero_move: bool = False,
    trim_leading_stop: bool = False,
    max_post_up_frames: int | None = None,
    up_dilate_pre: int = 0,
    up_ignore_pre: int = 0,
    up_ignore_post: int = 0,
    recovery_boundaries: Mapping[str, int] | None = None,
):
    if split not in ("train", "val", "holdout") or (
        split == "holdout" and allow_holdout is not True
    ):
        raise ValueError("invalid split or unauthorized holdout")
    windows = (up_dilate_pre, up_ignore_pre, up_ignore_post)
    if history_dt_range is not None and (
        not isinstance(history_dt_range, tuple)
        or len(history_dt_range) != 2
        or any(type(n) is not int for n in history_dt_range)
        or not 0 < history_dt_range[0] <= history_dt_range[1]
    ):
        raise ValueError("expected positive ordered history dt range")
    if zero_move_pre_up_frames is not None:
        if exclude_zero_move:
            raise ValueError("zero_move_pre_up_frames conflicts with exclude_zero_move")
        windows += (zero_move_pre_up_frames,)
    if max_post_up_frames is not None:
        windows += (max_post_up_frames,)
    if any(type(n) is not int or n < 0 for n in windows):
        raise ValueError("frame counts must be nonnegative integers")
    if split != "train" and (
        exclude_zero_move
        or trim_leading_stop
        or history_dt_range is not None
        or zero_move_pre_up_frames is not None
        or max_post_up_frames is not None
        or any(windows)
        or recovery_boundaries is not None
    ):
        raise ValueError("sample filtering and UP windows are train-only")
    if recovery_boundaries is not None and (
        not isinstance(recovery_boundaries, Mapping)
        or any(type(v) is not int or v < 0 for v in recovery_boundaries.values())
    ):
        raise ValueError("invalid recovery boundary")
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
        if recovery_boundaries is not None:
            boundary = max(boundary, recovery_boundaries.get(e["episode_id"], 0))
        rows = ds.trajectory(e)
        paths = [Path(e["path"]) / r["image_path"] for r in rows]
        weights, _ = ds.compute_transition_weights(
            rows, radius=transition_radius, boost=transition_boost
        )
        targets = [
            (DIRECTIONS.index(d), float(bool(up)), 1.0) for d, up in ds.labels(rows)
        ]
        first_move = next((i for i, (d, _, _) in enumerate(targets) if d), None)
        stationary = first_move is None
        if exclude_zero_move and stationary:
            continue
        events = [i for i, (_, up, _) in enumerate(targets) if up]
        first = 0
        if stationary:
            if zero_move_pre_up_frames is not None:
                if not events:
                    continue
                first = max(0, events[0] - zero_move_pre_up_frames)
        elif trim_leading_stop:
            first = (
                min(first_move, max(0, events[0] - up_dilate_pre))
                if events
                else first_move
            )
        end = len(rows)
        if events and max_post_up_frames is not None:
            end = min(end, events[-1] + 1 + max_post_up_frames)

        # Work in episode coordinates so overlapping horizons agree. Positives
        # win over ignored neighbors even for closely spaced interactions.
        up_valid = [1.0] * len(rows)
        for i in events:
            start = max(0, i - up_dilate_pre)
            for j in range(start, i + 1):
                targets[j] = (targets[j][0], 1.0, 1.0)
            for j in range(max(0, start - up_ignore_pre), start):
                up_valid[j] = 0.0
            for j in range(i + 1, min(len(rows), i + 1 + up_ignore_post)):
                up_valid[j] = 0.0
        up_valid = [max(v, target[1]) for v, target in zip(up_valid, targets)]
        up_valid.extend([0.0] * (horizon_h - 1))
        targets.extend([(0, 0.0, 0.0)] * (horizon_h - 1))
        timeline = ()
        if history_dt_range and history_k > 1:
            times = [r["capture_start_ms"] for r in rows]
            timeline = tuple(zip(times, paths))
        for i, row in enumerate(rows[first:end], first):
            if row["capture_start_ms"] < boundary:
                continue
            candidates = ()
            if timeline:
                earliest = row["capture_start_ms"] - history_dt_range[1] * (
                    history_k - 1
                )
                # Include the preceding neighbor for nearest-time selection across gaps.
                left = max(0, bisect_left(times, earliest) - 1)
                candidates = timeline[left:i] or timeline[:1]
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
                    tuple(up_valid[i : i + horizon_h]),
                    candidates,
                    history_dt_range,
                )
            )
    return samples
