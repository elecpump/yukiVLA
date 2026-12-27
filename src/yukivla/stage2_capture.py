"""Offline Stage 2 quality gates and opt-in Dirtmouth recording."""

import argparse
import json
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from . import dataset_v2 as ds
from . import recorder
from .contracts import FramePacket, Source
from .contracts_v2 import VerificationInput, VerificationStatus
from .hk_dirtmouth import (
    PERCEPTOR_VERSION,
    DirtmouthPerceptor,
    DirtmouthTaskVerifier,
    dirtmouth_task_spec,
)
from .hk_elderbug import _wait_focus
from .win32_backend import Win32Backend
from .win32_window import get_window_identity, resolve_hwnd, sample_os_keys

SCENARIOS = ("standard", "paired", "recovery")


def _metrics(rows, events):
    """Measure key intervals from edges and transition support from training labels."""
    directions = [d for d, _ in ds.labels(rows)]
    transitions = [kind for _, kind in ds.transitions(directions)]
    starts = [r["capture_start_ms"] for r in rows]
    gaps = [b - a for a, b in pairwise(starts)] or [0]
    downs, ups = [], []
    moves = []
    active = {}
    for e in events:
        at, key = e["at_ms"], e["key"]
        pressed = e["event_type"] == "KEY_DOWN"
        if key == "UP":
            (downs if pressed else ups).append(at)
        elif key in ("LEFT", "RIGHT"):
            if pressed:
                active[key] = at
            else:
                moves.append((active.pop(key), key, at))
    # Human polls can emit the new press before the old release at the same ms.
    moves.sort()
    if any(a[2] > b[0] for a, b in pairwise(moves)):
        raise ValueError("ambiguous recorded direction")
    # Continuous idle interval ending at the first UP, clipped to recorded frames
    # for the frame count. A simultaneous release and UP has zero stall.
    stall = frames = None
    if downs:
        tap = downs[0]
        stop = max(
            (min(end, tap) for start, _, end in moves if start <= tap), default=0
        )
        stall = tap - stop
        frames = sum(
            stop <= t < tap and d == "STOP" for t, d in zip(starts, directions)
        )
    holds = [b - a for a, b in zip(downs, ups)]
    return {
        "move_ms": sum(end - start for start, _, end in moves),
        "actual_init_dir": moves[0][1] if moves else None,
        "stop_pre_up_frames": frames,
        "stop_pre_up_ms": stall,
        "up_down_count": len(downs),
        "up_up_count": len(ups),
        "up_hold_ms": holds[0] if holds else None,
        "up_holds_ms": holds,
        "stop_support": transitions.count("stop"),
        "reversal_support": transitions.count("reversal"),
        "frame_dt_p50_ms": float(np.percentile(gaps, 50)),
        "frame_dt_p95_ms": float(np.percentile(gaps, 95)),
        "max_frame_gap_ms": max(gaps),
    }


def _replay(path, rows, events, target):
    """Replay raw pixels, advancing interaction context only from recorded UP edges."""
    tasks = [dirtmouth_task_spec(t) for t in ds.INSTRUCTION_FAMILIES]
    verifiers = {
        t.task_id: DirtmouthTaskVerifier(DirtmouthPerceptor(), independent=True)
        for t in tasks
    }
    edges = [e for e in events if e["key"] == "UP"]
    cursor = 0
    previous = None
    ctx = {"interact_attempts": 0}
    successes = set()
    for row in rows:
        at = row["capture_start_ms"]
        while cursor < len(edges) and edges[cursor]["at_ms"] < at:
            edge = edges[cursor]
            cursor += 1
            if edge["event_type"] == "KEY_DOWN":
                ctx.update(
                    interact_attempts=ctx["interact_attempts"] + 1,
                    last_tap_frame_id=previous,
                    last_tap_completed_at_ms=None,
                )
            else:
                ctx["last_tap_completed_at_ms"] = edge["at_ms"]
        previous = row["frame_id"]
        if ctx["interact_attempts"] and ctx["last_tap_completed_at_ms"] is None:
            continue
        frame = FramePacket(
            previous, at, Source.REPLAY, cv2.imread(str(path / row["image_path"]))
        )
        for task in tasks:
            if task.task_id in successes:
                continue
            result = verifiers[task.task_id].verify(
                VerificationInput(task, at, frame=frame, context=ctx)
            )
            if result.status == VerificationStatus.VERIFIED_SUCCESS:
                successes.add(task.task_id)
    return target in successes, len(successes - {target})


def audit_stage2_episode(
    path,
    *,
    scenario="standard",
    min_move_ms=200,
    expected_init_dir=None,
    max_pre_up_stall_ms=400,
    single_up=True,
    min_up_hold_ms=50,
    max_up_hold_ms=200,
    verify_stock=False,
):
    if scenario not in SCENARIOS or expected_init_dir not in (None, "LEFT", "RIGHT"):
        raise ValueError("invalid scenario or initial direction")
    path = Path(path)
    validation = recorder.validate_episode(path)
    reasons = list(validation["errors"])
    report = {
        "path": str(path),
        "scenario": scenario,
        "accepted": False,
        "reasons": reasons,
        "stock_verified": None,
        "wrong_task_success_count": None,
        "perceptor_version": PERCEPTOR_VERSION,
    }
    if not validation["valid"]:
        return report
    meta, _, events = recorder._load(path)
    rows = recorder._rows(path / "trajectory.jsonl")
    report.update(
        episode_id=meta["episode_id"],
        task_id=meta["task_id"],
        dropped_frames=meta["dropped_frames"],
    )
    if meta["dropped_frames"]:
        reasons.append("dropped_frames")
    outcome = meta["outcome"]
    if isinstance(outcome, dict):
        reasons.extend(k for k in ("residual_keys", "uncertain_keys") if outcome.get(k))
    elif outcome in ("error", "focus_lost", "interrupted"):
        reasons.append(outcome)
    if meta.get("eof_released_keys"):
        reasons.append("eof_released_keys")
    try:
        report.update(_metrics(rows, events))
    except ValueError as exc:
        reasons.append(str(exc))
        return report
    if report["move_ms"] < min_move_ms:
        reasons.append("move_ms")
    if expected_init_dir and report["actual_init_dir"] != expected_init_dir:
        reasons.append("actual_init_dir")
    if not report["up_down_count"]:
        reasons.append("missing_up")
    elif single_up and report["up_down_count"] != 1:
        reasons.append("multiple_up")
    if any(not min_up_hold_ms <= h <= max_up_hold_ms for h in report["up_holds_ms"]):
        reasons.append("up_hold_ms")
    if (
        report["stop_pre_up_ms"] is not None
        and report["stop_pre_up_ms"] > max_pre_up_stall_ms
    ):
        reasons.append("stop_pre_up_ms")
    if report["reversal_support"] != int(scenario == "recovery"):
        reasons.append("reversal_support")
    if scenario == "recovery" and report["stop_support"] < 1:
        reasons.append("stop_support")
    if verify_stock:
        ok, wrong = _replay(path, rows, events, meta["task_id"])
        report.update(stock_verified=ok, wrong_task_success_count=wrong)
        if not ok:
            reasons.append("stock_verified")
        if wrong:
            reasons.append("wrong_task_success_count")
    report["accepted"] = not reasons
    return report


def audit_stage2_dir(root, **options):
    return [
        audit_stage2_episode(p, **options)
        for p in sorted(Path(root).iterdir())
        if p.is_dir()
    ]


def record_stage2_episode(
    output_root,
    *,
    task,
    session,
    spawn_bucket,
    mode="teacher",
    instruction_family_id=None,
    scenario="standard",
    expected_init_dir=None,
    frozen_holdout=None,
    blocked_spawn_buckets=(),
    fps=35,
    total_timeout_ms=None,
    window_title="Hollow Knight",
    focus_wait=30,
):
    if mode not in ("teacher", "human") or scenario not in SCENARIOS:
        raise ValueError("invalid capture mode or scenario")
    if (
        expected_init_dir not in (None, "LEFT", "RIGHT")
        or not session.strip()
        or not spawn_bucket.strip()
    ):
        raise ValueError("invalid direction, session or spawn bucket")
    family = instruction_family_id if instruction_family_id is not None else task
    ds.resolve_instruction(task, family)
    blocked_spawn_buckets = set(blocked_spawn_buckets)
    recorder.assert_no_holdout_leakage(
        {
            "recording_session_id": session,
            "spawn_bucket": spawn_bucket,
            "instruction_family_id": family,
        },
        frozen_holdout,
        blocked_spawn_buckets=blocked_spawn_buckets,
    )
    if total_timeout_ms is None:
        total_timeout_ms = 8500 if scenario == "recovery" else 6500
    spec = replace(dirtmouth_task_spec(task), total_timeout_ms=total_timeout_ms)
    root = Path(output_root)

    def sample():
        state = sample_os_keys(spec.allowed_keys, samples=1, interval_s=0.0)
        if not state["verified"]:
            raise RuntimeError("unverified OS keys")
        return state["down_keys"]

    hwnd = resolve_hwnd(window_title=window_title)
    with Win32Backend(hwnd) as backend:
        if not _wait_focus(backend, focus_wait) or not backend.preflight().ok:
            raise RuntimeError("focus or preflight failed")
        if backend.api.client_rect(hwnd) != (0, 0, 1280, 720):
            raise RuntimeError("expected 1280x720 client")
        if sample():
            raise RuntimeError("release control keys before recording")
        rec = recorder.Recorder(
            root / "review",
            spec,
            backend,
            mode=mode,
            window_identity=get_window_identity(hwnd),
            fps=fps,
            sampler=sample,
            recording_session_id=session,
            spawn_bucket=spawn_bucket,
            instruction_family_id=family,
            frozen_holdout=frozen_holdout,
            blocked_spawn_buckets=blocked_spawn_buckets,
        )
        rec.meta.update(
            perceptor_version=PERCEPTOR_VERSION,
            scenario=scenario,
            expected_init_dir=expected_init_dir,
        )
        try:
            path = rec.run(duration_s=total_timeout_ms / 1000)
        finally:
            post = sample_os_keys(spec.allowed_keys, samples=3, interval_s=0.02)
    report = audit_stage2_episode(
        path, scenario=scenario, expected_init_dir=expected_init_dir, verify_stock=True
    )
    unsafe = not post["verified"] or bool(post["down_keys"])
    if unsafe:
        report["accepted"] = False
        report["reasons"].append("post_os_keys")
    if report["accepted"]:
        dest = root / "accepted" / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        report["path"] = str(path.rename(dest))
    with (root / "audit_log.jsonl").open("a", encoding="utf8") as log:
        print(json.dumps(report), file=log)
    if unsafe:
        raise RuntimeError("control keys not verified up after capture")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("path", type=Path)
    audit.add_argument("--verify-stock", action="store_true")
    for name, default in (
        ("min-move-ms", 200),
        ("max-pre-up-stall-ms", 400),
        ("min-up-hold-ms", 50),
        ("max-up-hold-ms", 200),
    ):
        audit.add_argument("--" + name, type=int, default=default)
    audit.add_argument(
        "--single-up", action=argparse.BooleanOptionalAction, default=True
    )
    live = sub.add_parser("record")
    for cmd in (live, audit):
        cmd.add_argument("--scenario", choices=SCENARIOS, default="standard")
        cmd.add_argument(
            "--expected-init-dir", type=str.upper, choices=("LEFT", "RIGHT")
        )
    live.add_argument("--mode", choices=("teacher", "human"), default="teacher")
    live.add_argument("--task", choices=ds.INSTRUCTION_FAMILIES, required=True)
    for flag in ("--session", "--spawn-bucket", "--output-root"):
        live.add_argument(flag, required=True)
    live.add_argument("--instruction-family-id")
    live.add_argument("--frozen-holdout")
    live.add_argument(
        "--blocked-spawn-buckets",
        action="extend",
        type=lambda s: s.split(","),
        default=[],
    )
    live.add_argument("--fps", type=int, default=35)
    live.add_argument("--total-timeout-ms", type=int)
    options = vars(parser.parse_args(argv))
    if options.pop("cmd") == "record":
        result = record_stage2_episode(**options)
    else:
        path = options.pop("path")
        result = (
            audit_stage2_episode if (path / "meta.json").exists() else audit_stage2_dir
        )(path, **options)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
