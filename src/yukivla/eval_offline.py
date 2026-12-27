"""Offline replay only. Pool counts after matching events inside each episode."""

import argparse
import itertools
import json
import random
from bisect import bisect_left
from collections import Counter, deque
from dataclasses import replace
from pathlib import Path

import cv2

from .contracts import FramePacket, Source
from .contracts_v2 import (
    ActionChunk,
    ActionSpec,
    KeyTapSpec,
    PolicyInput,
    PolicyOutput,
    VerificationStatus,
    validate_action_against_task,
)
from .dataset_v2 import (
    SLICES,
    labels,
    read_json,
    trajectory,
    transitions,
    verify_manifest,
)
from .hk_dirtmouth import DirtmouthRulePolicy, dirtmouth_task_spec

DIRECTIONS = ("LEFT", "RIGHT", "STOP")
MINIMUM = {
    "direction_macro_f1": 0.85,
    "up_event_f1": 0.85,
    "stop_event_recall": 0.90,
    "reversal_event_recall": 0.85,
}
MAXIMUM = {
    "false_interact_rate": 0.01,
    "illegal_action_count": 0,
    "wrong_task_success_count": 0,
}


def _action(direction="STOP", up=False):
    taps = (KeyTapSpec("UP", 90, "interact"),) if up else ()
    return ActionSpec(() if direction == "STOP" else (direction,), taps, "offline", 1)


def _steps(pred):
    if isinstance(pred, PolicyOutput):
        pred = pred.action_chunk
    if isinstance(pred, ActionChunk):
        return pred.steps
    if isinstance(pred, ActionSpec):
        return (pred,)
    if pred is None:
        return (_action(),)
    return tuple(pred)


def _direction(action):
    moves = (set(action.hold_keys) | {tap.key for tap in action.taps}) & {
        "LEFT",
        "RIGHT",
    }
    return "INVALID" if len(moves) > 1 else next(iter(moves), "STOP")


def _up(action, previous):
    return any(t.key == "UP" for t in action.taps) or (
        "UP" in action.hold_keys and "UP" not in previous
    )


def _near(times, t, tolerance):
    i = bisect_left(times, t - tolerance)
    return i < len(times) and times[i] <= t + tolerance


def _match(gt, pred, tolerance):
    # Closest first, consuming both endpoints even when timestamps coincide.
    candidates = []
    for i, t in enumerate(gt):
        for j in range(bisect_left(pred, t - tolerance), len(pred)):
            if pred[j] > t + tolerance:
                break
            candidates.append((abs(t - pred[j]), i, j))
    used_gt, used_pred = set(), set()
    for _, i, j in sorted(candidates):
        if i not in used_gt and j not in used_pred:
            used_gt.add(i)
            used_pred.add(j)
    return len(used_gt)


def _counts(truth, predictions, times, task, tolerance, gt_up, duration):
    n = len(truth)
    if (
        not n
        or len(predictions) != n
        or len(times) != n
        or any(a >= b for a, b in itertools.pairwise(times))
    ):
        raise ValueError("need aligned nonempty sequences with increasing times")
    c = Counter(steps=n, duration=duration)
    directions = list(map(_direction, truth))
    targets = [_up(a, truth[i - 1].hold_keys if i else ()) for i, a in enumerate(truth)]
    edges = (
        sorted(gt_up) if gt_up is not None else [t for t, u in zip(times, targets) if u]
    )
    predicted = []
    ups = []
    previous = ()
    for i, (t, pred) in enumerate(zip(times, predictions)):
        chunk = _steps(pred)
        if not chunk:
            raise ValueError("empty chunk")
        held = previous
        for h, a in enumerate(chunk, 1):
            try:
                validate_action_against_task(a, task)
            except ValueError:
                c["illegal_action_count"] += 1
            direction = _direction(a)
            edge = _up(a, held)
            held = a.hold_keys
            if h == 1:
                predicted.append(direction)
                previous = held
                if edge:
                    ups.append(t)
                if not _near(edges, t, tolerance):
                    c["negative"] += 1
                    c["false"] += edge
            j = i + h - 1
            if j < n:
                c[h, "n"] += 1
                c[h, directions[j], direction] += 1
                # Compare action keys, excluding runtime IDs and deadlines.
                c[h, "exact"] += (
                    set(held) == set(truth[j].hold_keys)
                    and tuple(tap.key for tap in a.taps)
                    == tuple(tap.key for tap in truth[j].taps)
                    and edge == targets[j]
                )
    c["tp"] = _match(edges, ups, tolerance)
    c["fp"] = len(ups) - c["tp"]
    c["fn"] = len(edges) - c["tp"]
    for kind in ("stop", "reversal"):
        gt = [times[i] for i, k in transitions(directions) if k == kind]
        found = [times[i] for i, k in transitions(predicted) if k == kind]
        c[kind] = len(gt)
        c[kind, "tp"] = _match(gt, found, tolerance)
        if kind == "reversal":
            c["jitter"] = len(found) - c[kind, "tp"]
    return c


def _report(c):
    def ratio(a, b):
        return a / b if b else None

    def macro(h):
        classes = (*DIRECTIONS, "INVALID")
        scores = {}
        for d in DIRECTIONS:
            support = sum(c[h, d, p] + c[h, p, d] for p in classes)
            if support:
                scores[d] = 2 * c[h, d, d] / support
        return {
            "present_directions": list(scores),
            "direction_macro_f1": ratio(sum(scores.values()), len(scores)),
        }

    horizons = {
        str(h): {
            "steps": c[h, "n"],
            **macro(h),
            "exact_match_accuracy": c[h, "exact"] / c[h, "n"],
        }
        for h in sorted(k[0] for k in c if isinstance(k, tuple) and k[1] == "n")
    }
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    r = {
        "steps": c["steps"],
        **macro(1),
        "stop_support": c["stop"],
        "reversal_support": c["reversal"],
        "up_support": tp + fn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "up_precision": ratio(tp, tp + fp),
        "up_recall": ratio(tp, tp + fn),
        "up_event_f1": ratio(2 * tp, 2 * tp + fp + fn),
        "stop_event_recall": ratio(c["stop", "tp"], c["stop"]),
        "reversal_event_recall": ratio(c["reversal", "tp"], c["reversal"]),
        "negative_windows": c["negative"],
        "false_interact_rate": ratio(c["false"], c["negative"]),
        "illegal_action_count": c["illegal_action_count"],
        "wrong_task_success_count": c["wrong_task_success_count"],
        "wrong_task_checks": c["wrong_task_checks"],
        "jitter_reversals_per_min": ratio(60000 * c["jitter"], c["duration"]),
        "horizon_metrics": horizons,
    }
    r["gates"] = {
        **{k: None if r[k] is None else r[k] >= v for k, v in MINIMUM.items()},
        **{k: None if r[k] is None else r[k] <= v for k, v in MAXIMUM.items()},
    }
    return r


def _check_negatives(counts, task, verifier, negatives):
    """Replay caller-supplied VerificationInputs for known wrong-task cases."""
    for case in negatives:
        if case.task.task_id == task.task_id or verifier is None:
            raise ValueError("expected a verifier and a different task")
        counts["wrong_task_checks"] += 1
        counts["wrong_task_success_count"] += (
            verifier.verify(case).status == VerificationStatus.VERIFIED_SUCCESS
        )


def evaluate_predictions(
    ground_truth,
    predictions,
    timestamps_ms=None,
    task=None,
    *,
    tolerance_ms=100,
    gt_up_times=None,
    wrong_task_success_count=0,
    verifier=None,
    negatives=(),
):
    """Aligned ActionSpecs at 20 Hz by default. Predictions may also be chunks.
    Supply exact GT edge times for sub-frame pulses. Each tap is a fresh edge.
    """
    times = (
        list(range(0, 50 * len(ground_truth), 50))
        if timestamps_ms is None
        else list(timestamps_ms)
    )
    if not times or tolerance_ms < 0:
        raise ValueError("invalid timeline")
    duration = times[-1] - times[0] + (times[-1] - times[-2] if len(times) > 1 else 50)
    task = task or dirtmouth_task_spec("elderbug")
    c = _counts(
        ground_truth,
        predictions,
        times,
        task,
        tolerance_ms,
        gt_up_times,
        duration,
    )
    c["wrong_task_success_count"] = wrong_task_success_count
    _check_negatives(c, task, verifier, negatives)
    return _report(c)


class CopyPreviousActionBaseline:
    def predict(self, truth):
        return [_action(), *truth[:-1]]


class InstructionOnlyBaseline:
    def __init__(self, train):
        counts = {}
        for e in train:
            votes = counts.setdefault(e["task_id"], Counter())
            votes.update((d, bool(up)) for d, up in labels(trajectory(e)))
        self.majority = {
            task: _action(*votes.most_common(1)[0][0]) for task, votes in counts.items()
        }

    def decide(self, inputs):
        return self.majority.get(inputs.task.task_id, _action())


class ShuffledInstructionPolicy:
    """Permute complete language conditions, including the rule's task selector."""

    def __init__(self, policy, seed=42):
        self.policy, self.seed = policy, seed

    def shuffle(self, entries):
        # Rotate contiguous task blocks by the largest block size. Only a
        # strict majority can overlap itself, in exactly 2 * size - n slots.
        indices = list(range(len(entries)))
        random.Random(self.seed).shuffle(indices)
        indices.sort(key=lambda i: entries[i]["task_id"])
        sizes = Counter(e["task_id"] for e in entries)
        shift = max(sizes.values()) if len(sizes) > 1 else 1
        shuffled = list(entries)
        for dst, src in zip(indices, indices[shift:] + indices[:shift]):
            shuffled[dst] = entries[src]
        return shuffled

    def decide(self, inputs):
        return _decide(self.policy, inputs)

    def reset(self):
        if hasattr(self.policy, "reset"):
            self.policy.reset()


def _decide(policy, inputs):
    return getattr(policy, "decide", policy)(inputs)


def _predict(policy, condition, entry, rows, history):
    task = replace(
        dirtmouth_task_spec(condition["task_id"]),
        instruction=condition["instruction"],
        instruction_id=condition["instruction_id"],
    )
    frames = deque(maxlen=history)
    attempts = 0
    completed = None
    for row in rows:
        t = row["capture_start_ms"]
        image = cv2.imread(str(Path(entry["path"]) / row["image_path"]))
        frames.append(FramePacket(row["frame_id"], t, Source.REPLAY, image))
        progress = {
            "interact_attempts": attempts,
            "last_tap_completed_at_ms": completed,
            "tap_in_progress": completed is not None and completed > t,
        }
        pred = _decide(
            policy,
            PolicyInput(
                task, task.instruction, frames=tuple(frames), progress_snapshot=progress
            ),
        )
        for tap in _steps(pred)[0].taps:
            if tap.key == "UP":
                attempts += 1
                completed = t + tap.hold_ms
        yield pred


def episode_counts(e, annotated, truth, times, preds):
    """Score a replay or cached predictions against the original event timestamps."""
    duration = max(
        1, read_json(Path(e["path"]) / "meta.json")["duration_ms"] - times[0]
    )
    return _counts(
        truth,
        preds,
        times,
        dirtmouth_task_spec(e["task_id"]),
        100,
        [t for _, up in annotated for t in up],
        duration,
    )


def evaluate_manifest_split(
    manifest,
    split,
    predictor,
    *,
    history=1,
    horizon=4,
    no_language=False,
    verifier=None,
    negatives_by_episode=None,
    verify_files: bool = False,
):
    if (
        split not in ("val", "holdout")
        or type(history) is not int or history < 1
        or type(horizon) is not int or horizon < 1
    ):
        raise ValueError("invalid replay configuration")
    entries = verify_manifest(manifest, verify_files=verify_files)["splits"][split]
    conditions = (
        predictor.shuffle(entries)
        if isinstance(predictor, ShuffledInstructionPolicy)
        else entries
    )
    if no_language:
        # Constant task metadata also masks the task selector used by the rule.
        conditions = [
            {"task_id": "elderbug", "instruction": "[MASK]", "instruction_id": "masked"}
        ] * len(entries)
    total = Counter()
    slices = {k: Counter() for k in SLICES}
    tasks = {}
    sessions = {}
    for e, condition in zip(entries, conditions):
        if hasattr(predictor, "reset"):
            predictor.reset()
        rows = trajectory(e)
        annotated = list(labels(rows))
        truth = [_action(d, bool(up)) for d, up in annotated]
        times = [r["capture_start_ms"] for r in rows]
        if isinstance(predictor, CopyPreviousActionBaseline):
            preds = predictor.predict(truth)
        else:
            preds = [
                _steps(p)[:horizon]
                for p in _predict(predictor, condition, e, rows, history)
            ]
        counts = episode_counts(e, annotated, truth, times, preds)
        if negatives_by_episode:
            _check_negatives(
                counts,
                dirtmouth_task_spec(e["task_id"]),
                verifier,
                negatives_by_episode.get(e["episode_id"], ()),
            )
        total.update(counts)
        slices[e["slice"]].update(counts)
        sessions.setdefault(e["recording_session_id"], Counter()).update(counts)
        tasks.setdefault(e["task_id"], Counter()).update(counts)
    report = {
        "split": split,
        "overall": _report(total),
        "per_slice": {k: _report(c) if c else None for k, c in slices.items()},
        "per_session": {k: _report(c) for k, c in sessions.items()},
        "per_task": {k: _report(c) for k, c in tasks.items()},
    }
    if isinstance(predictor, ShuffledInstructionPolicy):
        report["same_task_rate"] = sum(
            e["task_id"] == condition["task_id"]
            for e, condition in zip(entries, conditions)
        ) / len(entries)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--verify-files",
        action="store_true",
        help="Audit episode files and recompute near-duplicates before replay",
    )
    parser.add_argument("--split", choices=("val", "holdout"), required=True)
    parser.add_argument(
        "--baseline",
        choices=(
            "copy_prev",
            "instruction_only",
            "rule",
            "rule_shuffled",
            "rule_no_language",
            "vla",
            "vla_shuffled",
            "vla_no_language",
        ),
        required=True,
    )
    parser.add_argument("--vla-checkpoint")
    parser.add_argument("--history", type=int, choices=(1, 2, 4))
    parser.add_argument("--horizon", type=int, choices=(1, 4))
    args = parser.parse_args(argv)
    if args.baseline.startswith("vla") and not args.vla_checkpoint:
        parser.error("VLA requires --vla-checkpoint")
    m = read_json(args.manifest)
    if args.baseline.startswith("vla"):
        from .vla_model import load_vla_checkpoint
        from .vla_policy import VLAPolicy

        engine = load_vla_checkpoint(args.vla_checkpoint)
        args.history = args.history or engine.config.history_k
        args.horizon = args.horizon or engine.config.horizon_h
        policy = VLAPolicy(engine)
        if args.baseline == "vla_shuffled":
            policy = ShuffledInstructionPolicy(policy)
    elif args.baseline == "copy_prev":
        policy = CopyPreviousActionBaseline()
    elif args.baseline == "instruction_only":
        policy = InstructionOnlyBaseline(m["splits"]["train"])
    else:
        policy = DirtmouthRulePolicy()
        if args.baseline == "rule_shuffled":
            policy = ShuffledInstructionPolicy(policy)
    report = evaluate_manifest_split(
        m,
        args.split,
        policy,
        history=args.history or 1,
        horizon=args.horizon or 4,
        no_language=args.baseline.endswith("_no_language"),
        verify_files=args.verify_files,
    )
    print(json.dumps(dict(report, baseline=args.baseline)))
    return 0
