"""Live v2 metrics. Event times measure executor dispatch, not OS acknowledgement."""

import math
import time
from contextlib import contextmanager
from dataclasses import replace
from threading import Event

import numpy as np

from .runtime_v2 import LiveRunnerV2


def _get(row, key, default=None):
    return (
        row.get(key, default) if isinstance(row, dict) else getattr(row, key, default)
    )


def _rate(times):
    span = max(times) - min(times) if times else 0
    return 1000 * (len(times) - 1) / span if span else None


def _stats(values):
    data = [float(x) for x in values if x is not None and math.isfinite(x)]
    return dict(
        zip(
            ("p50", "p95", "max"),
            map(float, np.percentile(data, [50, 95, 100])) if data else [None] * 3,
        )
    )


def vram_summary(samples):
    if not samples:
        return None
    a = [float(s["allocated_mib"]) for s in samples]
    r = [float(s["reserved_mib"]) for s in samples]
    if not all(map(math.isfinite, a + r)):
        return None
    drift = a[-1] - a[0]
    return {
        "initial_allocated_mib": a[0],
        "final_allocated_mib": a[-1],
        "peak_allocated_mib": max(a),
        "peak_reserved_mib": max(r),
        "allocated_drift_mib": drift,
        "leak_suspected": drift > 128,
    }


def compute_live_telemetry(
    records,
    key_events,
    summary,
    task,
    *,
    capture_stats=None,
    policy_telemetries=(),
    vram_samples_mib=(),
):
    frames = set()
    decisions = []
    commits = []
    releases = []
    completed = set()
    stale = 0
    for row in records:
        clock = _get(row, "clock_ms")
        times = _get(row, "source_capture_times", ())
        frames.update(zip(_get(row, "source_frame_ids", ()), times))
        reason = _get(row, "rejection_reason") or ""
        warnings = _get(row, "warnings", ())
        expired = any(w.endswith("_DEADLINE_EXPIRED") for w in (*warnings, reason))
        # Only submissions have inference timing in v2. Compact logs can
        # omit it, so also accept explicit rejections and initial commits,
        # while excluding follow-up chunk step lifecycle logs (step_index > 0).
        accepted = _get(row, "accepted_action") is not None
        step_index = _get(row, "step_index")
        has_inference = _get(row, "inference_start_ms") is not None
        followup_step = not has_inference and step_index is not None and step_index > 0
        attempt = (
            _get(row, "decision_id") is not None
            and not followup_step
            and (has_inference or bool(reason) or (accepted and not step_index))
        )
        if attempt:
            decisions.append(clock)
            stale += expired or reason in (
                "CHUNK_EXPIRED",
                "ACTION_EXPIRED",
                "UNAUTHORIZED_TOKEN",
                "STALE_TOKEN_DROPPED",
                "OUT_OF_ORDER_DECISION_DROPPED",
            )
            if accepted and times:
                commits.append(clock - times[-1])
        if (
            _get(row, "outcome_status", "RUNNING") == "RUNNING"
            and not warnings
            and not reason
            and not accepted
        ):
            completed.update(
                _get(e, "at_ms")
                for e in _get(row, "emitted_events", ())
                if _get(e, "type") == "KEY_UP"
                and _get(e, "key") == "UP"
                and _get(e, "ok", True)
            )
        if (
            _get(row, "outcome_status", "RUNNING") != "RUNNING"
            or reason == "PERCEPTION_FAILED"
            or expired
            or any("STALE" in w for w in (*warnings, reason))
        ):
            deadline = _get(row, "valid_until_ms") if expired else None
            if has_inference and "INFERENCE_DEADLINE_EXPIRED" in (*warnings, reason):
                deadline = _get(row, "inference_start_ms") + task.inference_timeout_ms
            for e in _get(row, "emitted_events", ()):
                if _get(e, "type") == "KEY_UP" and _get(e, "ok", True):
                    at = _get(e, "at_ms")
                    releases.append(
                        at
                        - (
                            deadline
                            if deadline is not None and deadline <= at
                            else clock
                        )
                    )
    errors = []
    down = None
    for e in key_events:
        if _get(e, "key") != "UP" or not _get(e, "ok", True):
            continue
        if _get(e, "type") == "KEY_DOWN":
            down = _get(e, "at_ms")
        elif down is not None and _get(e, "type") == "KEY_UP":
            if not records or _get(e, "at_ms") in completed:
                errors.append(_get(e, "at_ms") - down - task.default_tap_hold_ms)
            down = None
    absolute = list(map(abs, errors))
    taps = _stats(absolute)
    release = _stats(releases)
    stages = None
    rows = list(policy_telemetries)
    if rows:
        stages = {
            k: _stats(t.get(k) for t in rows)
            for k in (
                "preprocess_ms",
                "vision_ms",
                "llm_ms",
                "action_head_ms",
                "total_ms",
            )
        }
        stages["cache_hit_rate"] = sum(bool(t.get("cache_hit")) for t in rows) / len(
            rows
        )
    fps = _rate([t for _, t in frames])
    if capture_stats:
        count = capture_stats.get("captured_frames")
        first = capture_stats.get("first_capture_ms")
        last = capture_stats.get("last_capture_ms")
        if (
            all(type(x) is int for x in (count, first, last))
            and count >= 2
            and last > first
        ):
            fps = 1000 * (count - 1) / (last - first)
    return {
        "capture_fps": fps,
        "policy_update_hz": _rate(decisions),
        "first_action_commit_latency_ms": commits[0] if commits else None,
        "commit_latency_ms": _stats(commits),
        "tap_hold_error_ms": {
            "samples": errors,
            "mean_abs": sum(absolute) / len(errors) if errors else None,
            "p95_abs": taps["p95"],
            "max_abs": taps["max"],
        },
        "release_latency_ms": {
            "samples": releases,
            "p95": release["p95"],
            "max": release["max"],
            "worst_ms": release["max"],
        },
        "stale_drop_rate": stale / len(decisions) if decisions else None,
        "policy_stage_ms": stages,
        "vram": vram_summary(vram_samples_mib),
    }


class VramSampler:
    def __init__(self):
        self.samples = []
        self.start = time.monotonic()

    def sample(self, at_ms=None):
        try:
            import torch

            if not torch.cuda.is_available():
                return None
            row = {
                "at_ms": int((time.monotonic() - self.start) * 1000)
                if at_ms is None
                else at_ms,
                "allocated_mib": torch.cuda.memory_allocated() / 2**20,
                "reserved_mib": torch.cuda.memory_reserved() / 2**20,
            }
        except (ImportError, OSError, RuntimeError, AttributeError):
            return None
        self.samples.append(row)
        return row


def live_budget(task):
    return replace(task, inference_timeout_ms=min(250, task.inference_timeout_ms))


class ProbeWorkerTimeout(TimeoutError):
    """A probe worker may still own shared inference resources."""


@contextmanager
def probe_session(runner, *, worker_timeout_s=2.0):
    session = None
    try:
        session = runner.start_task()
        yield session
    finally:
        try:
            runner.cancel()
        finally:
            # Even a partially failed start may have launched workers.
            try:
                runner.wait_workers(timeout=worker_timeout_s)
            except TimeoutError as exc:
                raise ProbeWorkerTimeout(str(exc)) from exc
            except RuntimeError:
                # Preflight failures leave no session to join. Preserve the
                # original startup exception in that case.
                if session is not None:
                    raise


def _trial(backend, task, policy, stall_ms, on_inject):
    finished = Event()

    class Stall:
        decision = None
        pause = None
        end_ns = None

        def require_live_gate(self):
            policy.require_live_gate()

        def decide(self, inputs):
            with runner.executor.lock:
                moving = runner.held_keys & {"LEFT", "RIGHT"}
                inject = self.decision is None and bool(moving)
                if inject:
                    self.decision = inputs.progress_snapshot["decision_id"]
                    self.epoch = runner.executor.guard_epoch
                    start = len(runner.records)
            if inject:
                if on_inject is not None:
                    on_inject()
                target_ns = runner.clock_ns() + stall_ms * 1_000_000
                while (now := runner.clock_ns()) < target_ns:
                    time.sleep((target_ns - now) / 1_000_000_000)
                self.end_ns = now
                # The pause itself must own the successful movement releases.
                for record in runner.records[start:]:
                    released = {
                        e.key
                        for e in record.emitted_events
                        if e.ok and e.type == "KEY_UP"
                    }
                    if (
                        record.guard_epoch == self.epoch + 1
                        and "INFERENCE_DEADLINE_EXPIRED" in record.warnings
                        and record.outcome_status == "RUNNING"
                        and moving <= released
                        and not record.held_keys
                        and not record.uncertain_keys
                    ):
                        self.pause = record
                        break
                finished.set()
            return policy.decide(inputs)

    probe = Stall()
    config = getattr(getattr(policy, "engine", None), "config", None)
    k = getattr(config, "history_k", 2)
    with (
        LiveRunnerV2(
            backend, task, probe, history_k=k, ring_capacity=max(8, k)
        ) as runner,
        probe_session(
            runner, worker_timeout_s=max(2.0, stall_ms / 1000 + 2.0)
        ) as session,
    ):
        deadline = time.monotonic() + 2 + stall_ms / 1000
        dropped = released = False
        while time.monotonic() < deadline and runner.running:
            if finished.wait(0.005):
                late = next(
                    (
                        r
                        for r in runner.records
                        if r.decision_id == probe.decision
                        and r.rejection_reason
                        in ("STALE_TOKEN_DROPPED", "INFERENCE_DEADLINE_EXPIRED")
                    ),
                    None,
                )
                if late is not None:
                    dropped = True
                    pause = probe.pause
                    end_ms = (probe.end_ns - session.origin_ns) // 1_000_000
                    released = (
                        pause is not None
                        and pause.guard_epoch == late.guard_epoch
                        and late.inference_start_ms + task.inference_timeout_ms
                        <= pause.clock_ms
                        and max(e.at_ms for e in pause.emitted_events)
                        < end_ms
                        <= late.inference_end_ms
                    )
                    break
            time.sleep(0.001)
        runner.cancel()
        summary = runner.wait()
    passed = (
        released
        and dropped
        and not summary.residual_keys
        and not summary.uncertain_keys
    )
    return {
        "passed": passed,
        "injected": probe.decision is not None,
        "inference_start_ms": late.inference_start_ms if dropped else None,
        "inference_timeout_ms": task.inference_timeout_ms,
        "release_ms": max(e.at_ms for e in probe.pause.emitted_events)
        if probe.pause
        else None,
        "stall_end_ms": end_ms if dropped else None,
        "inference_end_ms": late.inference_end_ms if dropped else None,
        "initial_guard_epoch": probe.epoch if probe.decision is not None else None,
        "pause_guard_epoch": probe.pause.guard_epoch if probe.pause else None,
        "late_guard_epoch": late.guard_epoch if dropped else None,
        "released_before_finish": released,
        "inference_pause_ms": probe.pause.clock_ms if probe.pause else None,
        "release_latency_ms": (
            max(e.at_ms for e in probe.pause.emitted_events)
            - late.inference_start_ms
            - task.inference_timeout_ms
            if released
            else None
        ),
        "guard_epoch_incremented": probe.pause is not None,
        "late_decision_dropped": dropped,
        "residual_keys": summary.residual_keys,
        "uncertain_keys": summary.uncertain_keys,
    }


def verify_watchdog_stall_release(
    backend_factory, task, policy_factory, *, stall_ms=300, trials=3, on_inject=None
):
    if stall_ms <= 250 or not math.isfinite(stall_ms) or trials < 1:
        raise ValueError("need stall >250 ms and positive trials")
    results = [
        _trial(
            backend_factory(), live_budget(task), policy_factory(), stall_ms, on_inject
        )
        for _ in range(trials)
    ]
    return {
        "trials": results,
        "watchdog_release_rate": sum(r["released_before_finish"] for r in results)
        / trials,
        "passed": all(r["passed"] for r in results),
    }
