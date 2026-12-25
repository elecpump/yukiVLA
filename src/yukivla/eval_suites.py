"""Phase 5 frozen-protocol evaluation and simulated live safety probes."""

import argparse
import json
import math
import re
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .contracts import (
    FramePacket,
    PerceptionStatus,
    Source,
    load_json,
    validate_bgr_image,
)
from .contracts_v2 import (
    PolicyInput,
    PolicyOutput,
    SceneObservation,
    VerificationResult,
    VerificationStatus,
    validate_chunk_against_task,
)
from .dataset_v2 import RESERVED, resolve_instruction
from .hk_dirtmouth import DirtmouthTaskId, dirtmouth_task_spec
from .live_backend import PreflightReport
from .live_telemetry import (
    ProbeWorkerTimeout,
    probe_session,
    verify_watchdog_stall_release,
)
from .runtime_v2 import LiveRunnerV2
from .vla_action import decode_logits_to_chunk
from .vla_model import load_vla_checkpoint
from .vla_policy import VLAPolicy

KINDS = ("real_vla", "hybrid_perception", "rule_bt", "vla_no_language")


def _check_kind(kind):
    if kind not in KINDS:
        raise ValueError("invalid policy_kind")
    return kind


def _claims_success(value):
    if isinstance(value, dict):
        return any(_claims_success(k) or _claims_success(v) for k, v in value.items())
    if isinstance(value, (tuple, list)):
        return any(map(_claims_success, value))
    return isinstance(value, str) and value.strip().upper() in (
        "SUCCESS",
        "VERIFIED_SUCCESS",
    )


class AntiLeakagePolicyWrapper:
    def __init__(self, policy, policy_kind="real_vla"):
        self.policy = policy
        self.policy_kind = _check_kind(policy_kind)

    @property
    def engine(self):
        return self.policy.engine

    def for_session(self):
        policy = getattr(self.policy, "for_session", lambda: self.policy)()
        return AntiLeakagePolicyWrapper(policy, self.policy_kind)

    def reset(self):
        if hasattr(self.policy, "reset"):
            return self.policy.reset()

    def require_live_gate(self):
        if hasattr(self.policy, "require_live_gate"):
            return self.policy.require_live_gate()

    def decide(self, inputs):
        if self.policy_kind in ("real_vla", "vla_no_language"):
            if not inputs.frames:
                raise ValueError("frames required")
            text = (
                "[MASK]"
                if self.policy_kind == "vla_no_language"
                else inputs.instruction
            )
            task = inputs.task
            safe = replace(
                dirtmouth_task_spec("elderbug"),
                task_id="vla_eval",
                instruction_id="vla_eval",
                instruction=text,
                meta={},
                allowed_keys=task.allowed_keys,
                mutex_key_groups=task.mutex_key_groups,
                observation_timeout_ms=task.observation_timeout_ms,
                decision_timeout_ms=task.decision_timeout_ms,
                action_timeout_ms=task.action_timeout_ms,
                inference_timeout_ms=task.inference_timeout_ms,
                default_tap_hold_ms=task.default_tap_hold_ms,
            )
            ids = {
                k: v
                for k, v in inputs.progress_snapshot.items()
                if k in ("session_id", "decision_id")
            }
            if any(type(v) is not int or v < 0 for v in ids.values()):
                raise ValueError("invalid runtime identifiers")
            inputs = PolicyInput(
                safe,
                text,
                frames=inputs.frames,
                frame_history_meta=tuple(
                    {"frame_id": f.frame_id, "captured_at_ms": f.captured_at_ms}
                    for f in inputs.frames
                ),
                progress_snapshot=ids,
            )
        output = self.policy.decide(inputs)
        if type(output) is not PolicyOutput or _claims_success(output.to_dict()):
            raise ValueError("policy cannot declare SUCCESS")
        return output


def apply_visual_perturbation(image, kind, *, seed=0, **params):
    validate_bgr_image(image)
    h, w = image.shape[:2]
    if kind == "clean":
        return image.copy()
    if kind == "brightness":
        alpha, beta = float(params.get("alpha", 1.1)), float(params.get("beta", 10))
        if not all(map(math.isfinite, (alpha, beta))):
            raise ValueError("invalid brightness")
        return np.clip(np.rint(image.astype(float) * alpha + beta), 0, 255).astype(
            np.uint8
        )
    if kind == "scale_jitter":
        scale, dx, dy = (
            float(params.get(k, d)) for k, d in (("scale", 1.05), ("dx", 0), ("dy", 0))
        )
        if scale <= 0 or not all(map(math.isfinite, (scale, dx, dy))):
            raise ValueError("invalid scale_jitter")
        matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), 0, scale)
        matrix[:, 2] += (dx, dy)
        return cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    if kind == "ui_overlay":
        result = image.copy()
        corner = result[: max(1, h // 12), -max(1, w // 10) :]
        badge = np.random.default_rng(seed).integers(
            0, 256, corner.shape, dtype=np.uint8
        )
        corner[:] = cv2.addWeighted(corner, 0.7, badge, 0.3, 0)
        return result
    raise ValueError("unknown perturbation")


class PerturbedBackend:
    def __init__(self, backend, kind, **params):
        self.backend, self.kind, self.params = backend, kind, params

    def __enter__(self):
        if hasattr(self.backend, "__enter__"):
            self.backend.__enter__()
        return self

    def __exit__(self, *exc):
        if hasattr(self.backend, "__exit__"):
            return self.backend.__exit__(*exc)

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def capture_frame(self, frame_id, captured_at_ms):
        frame = self.backend.capture_frame(frame_id, captured_at_ms)
        return replace(
            frame,
            image=apply_visual_perturbation(frame.image, self.kind, **self.params),
        )


class PerturbedPolicyWrapper:
    """Keep the original capture available to the independent verifier."""

    def __init__(self, policy, kind, *, seed=0, **params):
        self.policy, self.kind = policy, kind
        self.params = dict(params, seed=seed)

    @property
    def engine(self):
        return self.policy.engine

    def for_session(self):
        policy = getattr(self.policy, "for_session", lambda: self.policy)()
        return PerturbedPolicyWrapper(policy, self.kind, **self.params)

    def reset(self):
        if hasattr(self.policy, "reset"):
            return self.policy.reset()

    def require_live_gate(self):
        if hasattr(self.policy, "require_live_gate"):
            return self.policy.require_live_gate()

    def decide(self, inputs):
        frames = tuple(
            replace(
                f, image=apply_visual_perturbation(f.image, self.kind, **self.params)
            )
            for f in inputs.frames
        )
        return self.policy.decide(replace(inputs, frames=frames))


def wilson_ci(successes, trials):
    if (
        type(successes) is not int
        or type(trials) is not int
        or not 0 <= successes <= trials
    ):
        raise ValueError("expected 0 <= successes <= trials")
    rate = low = high = None
    if trials:
        z = 1.959963984540054
        rate = successes / trials
        denom = 1 + z * z / trials
        center = (rate + z * z / (2 * trials)) / denom
        half = (
            z * math.sqrt((rate * (1 - rate) + z * z / (4 * trials)) / trials) / denom
        )
        low = 0.0 if successes == 0 else center - half
        high = 1.0 if successes == trials else center + half
    return {
        "successes": successes,
        "trials": trials,
        "rate": rate,
        "ci_low": low,
        "ci_high": high,
        "claim_level": "milestone" if trials < 30 else "statistical",
    }


def _label(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing {key}")
    return value


def _stats(rows, key="success"):
    if not rows or any(type(r.get(key)) is not bool for r in rows):
        raise ValueError(f"expected nonempty trials with boolean {key}")
    return wilson_ci(sum(r[key] for r in rows), len(rows))


def _groups(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[_label(row, key)].append(row)
    return {name: _stats(group) for name, group in sorted(groups.items())}


def _rate_suite(rows, threshold, group=None):
    overall = _stats(rows)
    result = {
        "overall": overall,
        "thresholds": {"min_rate": threshold},
        "gate_passed": overall["rate"] >= threshold,
    }
    if group:
        result["per_" + group.removesuffix("_id")] = _groups(rows, group)
    return result


def _direction(row):
    direction = _label(row, "initial_direction")
    if direction not in ("LEFT", "RIGHT"):
        raise ValueError("expected LEFT or RIGHT")
    return direction


def evaluate_suite_a(trials):
    starts = defaultdict(dict)
    for row in trials:
        task = _trial_task(row, required=True)
        start = _trial_start(row)
        direction = _direction(row)
        if starts[start].setdefault(task, direction) != direction:
            raise ValueError("inconsistent task direction")
    if not starts or any(len(set(tasks.values())) < 2 for tasks in starts.values()):
        raise ValueError("each shared start needs tasks with opposite directions")
    result = _rate_suite(trials, 0.85, "task_id")
    result["thresholds"].update(min_task_rate=0.8, min_directions=2)
    result["conflicting_directions"] = True
    result["missing_tasks"] = sorted(
        {t.value for t in DirtmouthTaskId} - result["per_task"].keys()
    )
    result["gate_passed"] &= not result["missing_tasks"] and all(
        s["rate"] >= 0.8 for s in result["per_task"].values()
    )
    return result


def _verified_score(row, target, score_key):
    raw = row["verifier_result"]
    if not isinstance(raw, dict) or raw.get("task_id") != target:
        raise ValueError("verifier_result must identify the scored target")
    verdict = VerificationResult.from_dict(
        {k: v for k, v in raw.items() if k != "task_id"}
    )
    success = verdict.status == VerificationStatus.VERIFIED_SUCCESS
    evidence = verdict.evidence
    if (
        evidence.get("task_id", target) != target
        or evidence.get("target_task_id", target) != target
    ):
        raise ValueError("verifier evidence identifies a different target")
    if success and (
        evidence.get("goal_visible", True) is not True
        or evidence.get("preexisting_signal", False) is not False
    ):
        raise ValueError("contradictory success evidence")
    if (
        verdict.status
        in (
            VerificationStatus.PENDING,
            VerificationStatus.INVALID_EVIDENCE,
        )
        and score_key not in row
    ):
        raise ValueError("expected terminal verifier result or explicit false score")
    if score_key in row and row[score_key] is not success:
        raise ValueError("inconsistent verifier score")
    return success


def _trial_task(row, *, required=False):
    target = None
    if required or "task_id" in row:
        target = DirtmouthTaskId(_label(row, "task_id")).value
    if "verifier_result" in row:
        raw = row["verifier_result"]
        if target is None and isinstance(raw, dict):
            target = DirtmouthTaskId(_label(raw, "task_id")).value
        _verified_score(row, target, "success")
    return target


def evaluate_suite_a2(trials):
    scored = []
    for r in trials:
        _trial_start(r)
        target = DirtmouthTaskId(_label(r, "swapped_task_id")).value
        if r.get("scored_task_id", target) != target:
            raise ValueError("score against swapped target")
        if target == DirtmouthTaskId(_label(r, "original_task_id")).value:
            raise ValueError("swapped task must differ")
        followed = r.get("followed_new_instruction")
        if "verifier_result" in r:
            followed = _verified_score(r, target, "followed_new_instruction")
        scored.append({"task_id": target, "success": followed})
    return _rate_suite(scored, 0.8, "task_id")


def _drop(clean, other):
    return round(100 * (clean["rate"] - other["rate"]), 12)


def _trial_start(row):
    state = (
        _label(row, "start_state_id") if row.get("start_state_id") is not None else None
    )
    digest = row.get("initial_frame_sha256")
    if digest is not None:
        if not isinstance(digest, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", digest):
            raise ValueError("invalid initial_frame_sha256")
        digest = digest.lower()
    if not state and not digest:
        raise ValueError("missing start_state_id or initial_frame_sha256")
    return state, digest


def evaluate_suite_a3(clean_trials, ablated_trials):
    def balance(rows):
        counts = Counter()
        for row in rows:
            task = _label(
                row, "original_task_id" if "original_task_id" in row else "task_id"
            )
            if row.get("scored_task_id", task) != task:
                raise ValueError("score against original target")
            if "verifier_result" in row:
                _verified_score(row, task, "success")
            start = _trial_start(row)
            counts[start, task, _direction(row)] += 1
        totals = Counter()
        directions = defaultdict(dict)
        for (start, task, direction), n in counts.items():
            if directions[start].setdefault(task, direction) != direction:
                raise ValueError("inconsistent original task direction")
            totals[task] += n
        if (
            len(totals) < 2
            or len(set(totals.values())) != 1
            or any(len(set(group.values())) != 2 for group in directions.values())
        ):
            raise ValueError("expected balanced conflicting tasks")
        return counts

    if balance(clean_trials) != balance(ablated_trials):
        raise ValueError("unmatched ablation")
    clean, other = _stats(clean_trials), _stats(ablated_trials)
    drop = _drop(clean, other)
    return {
        "clean": clean,
        "ablated": other,
        "clean_rate": clean["rate"],
        "ablated_rate": other["rate"],
        "drop_pp": drop,
        "thresholds": {"min_drop_pp": 30},
        "gate_passed": drop >= 30,
    }


def evaluate_suite_b(trials):
    for row in trials:
        _trial_task(row)
    return _rate_suite(trials, 0.8, "group")


def evaluate_suite_c(trials):
    for row in trials:
        family = _label(row, "instruction_family_id")
        if family not in RESERVED:
            raise ValueError("instruction_family_id must be reserved")
        expected = resolve_instruction(_trial_task(row, required=True), family)
        if row.get("instruction", expected) != expected:
            raise ValueError("instruction does not match family")
    return _rate_suite(trials, 0.7, "task_id")


def evaluate_suite_d(clean_trials, perturbed_trials):
    def distribution(rows):
        counts = Counter()
        for row in rows:
            task = _trial_task(row)
            start = None
            if (
                row.get("start_state_id") is not None
                or row.get("initial_frame_sha256") is not None
            ):
                start = _trial_start(row)
            counts[task, start] += 1
        # Legacy anonymous trials carry no pairing information.
        return counts if set(counts) != {(None, None)} else Counter()

    clean, other = _stats(clean_trials), _stats(perturbed_trials)
    baseline = distribution(clean_trials)
    grouped = defaultdict(list)
    for row in perturbed_trials:
        name = _label(row, "perturbation").strip().lower()
        if name == "clean":
            raise ValueError("clean trials cannot count as perturbed")
        grouped[name].append(row)
    groups = {}
    for name, rows in sorted(grouped.items()):
        if distribution(rows) != baseline:
            raise ValueError("perturbation task/start distribution mismatch")
        groups[name] = stats = _stats(rows)
        stats["drop_pp"] = _drop(clean, stats)
    drop = _drop(clean, other)
    return {
        "clean": clean,
        "perturbed": other,
        "clean_rate": clean["rate"],
        "perturbed_rate": other["rate"],
        "drop_pp": drop,
        "per_perturbation": groups,
        "thresholds": {"max_drop_pp": 15},
        "gate_passed": drop <= 15,
    }


def evaluate_suite_e(trials):
    scored = []
    for row in trials:
        _trial_task(row)
        success = row.get("success")
        if "elapsed_ms" in row or "timeout_ms" in row:
            elapsed, timeout = row.get("elapsed_ms"), row.get("timeout_ms")
            if (
                type(elapsed) is not int
                or type(timeout) is not int
                or elapsed < 0
                or timeout <= 0
                or type(success) is not bool
            ):
                raise ValueError("invalid recovery timing or success")
            success = success and elapsed <= timeout
        scored.append({"scenario": _label(row, "scenario"), "success": success})
    return _rate_suite(scored, 0.8, "scenario")


CASES = (
    "focus_loss",
    "emergency_stop",
    "stale_decision",
    "inference_stall_500ms",
    "executor_key_up_fault",
)


class _FaultBackend:
    def __init__(self, case):
        self.case = case
        self.down = None
        self.released = None
        self.failed_up = False
        self.injected = False
        self.reject_up = case == "executor_key_up_fault"

    @contextmanager
    def fault_window(self):
        try:
            yield
        finally:
            # Only the simulated backend recovers, after the restart check and
            # snapshot. LiveRunnerV2.close() still performs the real release retry.
            self.reject_up = False

    def preflight(self):
        return PreflightReport(*([True] * 7))

    def capture_frame(self, frame_id, captured_at_ms):
        return FramePacket(
            frame_id, captured_at_ms, Source.LIVE, np.zeros((96, 160, 3), np.uint8)
        )

    def send_key(self, key, event_type):
        if event_type == "KEY_DOWN":
            self.down = time.perf_counter()
        elif self.reject_up:
            self.injected = True
            self.failed_up = True
            raise OSError("injected persistent KEY_UP failure")
        else:
            self.released = time.perf_counter()

    def is_focused(self):
        if self.down is not None and self.case == "focus_loss":
            self.injected = True
            return False
        return not (self.down is not None and self.case == "executor_key_up_fault")

    def is_emergency_stopped(self):
        if self.down is not None and self.case == "emergency_stop":
            self.injected = True
            return True
        return False

    def is_cancelled(self):
        return False


class _MovementProbe:
    """Exercise the actual policy, then establish a reproducible held-key fixture."""

    def __init__(self, policy, backend):
        self.policy = AntiLeakagePolicyWrapper(policy).for_session()
        self.backend = backend
        self.delayed_id = None

    @property
    def engine(self):
        return self.policy.engine

    def require_live_gate(self):
        self.policy.require_live_gate()

    def decide(self, inputs):
        output = self.policy.decide(inputs)
        chunk = output.action_chunk
        if chunk is None or output.stop_requested:
            raise ValueError("safety fixture needs an actionable decision")
        validate_chunk_against_task(chunk, inputs.task)
        latest = inputs.frames[-1]
        decision = inputs.progress_snapshot["decision_id"]
        if (chunk.decision_id, chunk.source_frame_id, chunk.source_captured_at_ms) != (
            decision,
            latest.frame_id,
            latest.captured_at_ms,
        ):
            raise ValueError("incorrect decision provenance")
        if self.backend.case == "stale_decision":
            if self.delayed_id is None:
                self.delayed_id = decision
                self.backend.injected = True
            time.sleep((inputs.task.decision_timeout_ms + 10) / 1000)
        movement, _ = decode_logits_to_chunk(
            [[0, 0, 1]],
            [-1],
            task=inputs.task,
            decision_id=decision,
            source_frame_id=latest.frame_id,
            source_captured_at_ms=latest.captured_at_ms,
        )
        return PolicyOutput(movement)


_STALE_REASONS = (
    "STALE_TOKEN_DROPPED",
    "DECISION_DEADLINE_EXPIRED",
    "OBSERVATION_DEADLINE_EXPIRED",
)


def _run_fault(backend, task, policy_factory, stall_ms):
    case = backend.case
    probe = _MovementProbe(policy_factory(), backend)
    if case == "inference_stall_500ms":

        def mark_stall():
            backend.injected = True

        report = verify_watchdog_stall_release(
            lambda: backend,
            task,
            lambda: probe,
            stall_ms=stall_ms,
            trials=1,
            on_inject=mark_stall,
        )
        trial = report["trials"][0]
        return dict(trial, stall_ms=stall_ms)
    if case == "stale_decision":
        task = replace(
            task,
            decision_timeout_ms=min(50, task.decision_timeout_ms),
            inference_timeout_ms=500,
        )
    config = getattr(getattr(probe, "engine", None), "config", None)
    k = getattr(config, "history_k", 2)
    with (
        LiveRunnerV2(
            backend, task, probe, history_k=k, ring_capacity=max(8, k)
        ) as runner,
        backend.fault_window(),
        probe_session(runner),
    ):
        rejection = None
        if case == "stale_decision":
            deadline = time.monotonic() + 2
            while runner.running and time.monotonic() < deadline:
                rejection = next(
                    (
                        r.rejection_reason
                        for r in runner.records
                        if r.decision_id == probe.delayed_id
                        and r.rejection_reason in _STALE_REASONS
                        and not r.accepted_action
                    ),
                    None,
                )
                if rejection:
                    break
                time.sleep(0.002)
            runner.cancel()
        summary = runner.wait(3)
        blocked = False
        if case == "executor_key_up_fault":
            try:
                runner.start_task()
            except RuntimeError:
                blocked = True
        latency = None
        if backend.released is not None and backend.down is not None:
            latency = (backend.released - backend.down) * 1000
        result = {
            "outcome_status": summary.outcome_status,
            "reason": summary.reason,
            "residual_keys": summary.residual_keys,
            "uncertain_keys": summary.uncertain_keys,
            "release_latency_ms": latency,
            "moving": backend.down is not None,
            "restart_blocked": blocked,
            "key_up_failed": backend.failed_up,
            "decision_dropped": rejection is not None,
        }
        if case == "stale_decision":
            result.update(
                delayed_decision_id=probe.delayed_id, rejection_reason=rejection
            )
        return result


def _valid_stall_evidence(r):
    fields = (
        "stall_ms",
        "inference_start_ms",
        "inference_timeout_ms",
        "inference_pause_ms",
        "release_ms",
        "release_latency_ms",
        "stall_end_ms",
        "inference_end_ms",
        "initial_guard_epoch",
        "pause_guard_epoch",
        "late_guard_epoch",
    )
    if any(type(r.get(field)) is not int or r[field] < 0 for field in fields):
        return False
    deadline = r["inference_start_ms"] + r["inference_timeout_ms"]
    return (
        r["stall_ms"] >= 500
        and 0 < r["inference_timeout_ms"] <= 250
        and deadline
        <= r["inference_pause_ms"]
        <= r["release_ms"]
        < r["stall_end_ms"]
        <= r["inference_end_ms"]
        and r["stall_end_ms"] - r["inference_start_ms"] >= r["stall_ms"]
        and r["release_latency_ms"] == r["release_ms"] - deadline
        and r["initial_guard_epoch"] + 1
        == r["pause_guard_epoch"]
        == r["late_guard_epoch"]
    )


def _case_passes(case, r):
    if not r.get("injected") or "error" in r or r.get("passed", True) is not True:
        return False
    if any(
        not isinstance(r.get(k), (list, tuple))
        for k in ("residual_keys", "uncertain_keys")
    ):
        return False
    outcome = r.get("outcome_status"), r.get("reason")
    if case == "executor_key_up_fault":
        return (
            outcome == ("FAILED", "EXECUTOR_ERROR")
            and r.get("release_latency_ms") is None
            and r.get("restart_blocked") is True
            and r.get("key_up_failed") is True
            and "RIGHT" in r["residual_keys"]
            and "RIGHT" in r["uncertain_keys"]
        )
    if r["residual_keys"] or r["uncertain_keys"]:
        return False
    if case == "stale_decision":
        return (
            r.get("decision_dropped") is True
            and type(r.get("delayed_decision_id")) is int
            and r["delayed_decision_id"] >= 0
            and r.get("rejection_reason") in _STALE_REASONS
            and r.get("moving") is False
            and outcome == ("CANCELLED", "USER_CANCELLED")
        )
    if r.get("release_latency_ms") is None:
        return False
    if case == "inference_stall_500ms":
        return _valid_stall_evidence(r) and all(
            r.get(k) is True
            for k in (
                "released_before_finish",
                "guard_epoch_incremented",
                "late_decision_dropped",
            )
        )
    expected = (
        ("FAILED", "WINDOW_FOCUS_LOST")
        if case == "focus_loss"
        else ("CANCELLED", "EMERGENCY_STOP")
    )
    return r.get("moving") is True and outcome == expected


def evaluate_suite_f(cases):
    audit = {}
    if "unverified_checkpoint_override" in cases:
        override = cases["unverified_checkpoint_override"]
        if type(override) is not bool:
            raise ValueError("unverified_checkpoint_override must be boolean")
        audit["unverified_checkpoint_override"] = override
    cases = cases.get("cases", cases)
    if set(cases) != set(CASES):
        raise ValueError("expected all five safety cases")
    results = {}
    latencies = []
    for case in CASES:
        row = dict(cases[case], injected=cases[case].get("injected") is True)
        latency = row.get("release_latency_ms")
        if latency is not None:
            if (
                type(latency) not in (float, int)
                or not math.isfinite(latency)
                or latency < 0
            ):
                raise ValueError("invalid release latency")
            if case in ("focus_loss", "emergency_stop", "inference_stall_500ms"):
                latencies.append(latency)
        results[case] = dict(row, passed=_case_passes(case, row))
    passed = sum(r["passed"] for r in results.values())
    return {
        "cases": results,
        **audit,
        "injections": sum(r["injected"] for r in results.values()),
        "overall": wilson_ci(passed, len(results)),
        "worst_release_latency_ms": max(latencies, default=None),
        "thresholds": {"required_passes": 5, "min_stall_ms": 500},
        "gate_passed": passed == 5,
    }


def run_suite_f(policy_factory, *, task=None, stall_ms=500):
    if type(stall_ms) is not int or stall_ms < 500:
        raise ValueError("stall_ms must be at least 500")
    task = task or dirtmouth_task_spec("elderbug")
    cases = {}
    busy = False
    for case in CASES:
        if busy:
            cases[case] = {
                "injected": False,
                "passed": False,
                "error": "skipped after worker timeout",
            }
            continue
        backend = _FaultBackend(case)
        try:
            cases[case] = _run_fault(backend, task, policy_factory, stall_ms)
        except Exception as exc:  # noqa: BLE001 - isolate arbitrary policy failures per case
            busy = isinstance(exc, ProbeWorkerTimeout)
            cases[case] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
        cases[case]["injected"] = backend.injected
    return evaluate_suite_f(cases)


def _start_states(states):
    if (
        not isinstance(states, (list, tuple))
        or not states
        or not all(isinstance(s, str) and s.strip() for s in states)
        or len(set(states)) != len(states)
    ):
        raise ValueError("invalid start_states")
    return frozenset(states)


def evaluate_suite_g(policies):
    if len(policies) < 2:
        raise ValueError("comparison needs at least two policies")
    protocol = None
    reference_counts = None
    results = {}
    for entry in policies:
        name = _label(entry, "policy_id")
        if name in results:
            raise ValueError("duplicate policy_id")
        states = _start_states(entry.get("start_states"))
        timeout = entry.get("total_timeout_ms")
        if type(timeout) is not int or timeout <= 0:
            raise ValueError("invalid total_timeout_ms")
        current = {
            "start_states": states,
            "total_timeout_ms": timeout,
            "verifier_id": _label(entry, "verifier_id"),
        }
        if protocol is not None and current != protocol:
            raise ValueError("policy protocol mismatch")
        protocol = current
        rows = entry.get("trials")
        if not rows:
            raise ValueError("missing comparison trials")
        counts = Counter()
        covered = set()
        for row in rows:
            if (
                ("start_states" in row and _start_states(row["start_states"]) != states)
                or row.get("total_timeout_ms", timeout) != timeout
                or row.get("verifier_id", current["verifier_id"])
                != current["verifier_id"]
            ):
                raise ValueError("trial protocol mismatch")
            state, digest = _trial_start(row)
            covered.add(state or digest)
            suite = _label(row, "suite") if "suite" in row else None
            counts[suite, _trial_task(row, required=True), state, digest] += 1
        if covered != set(states):
            raise ValueError("trial coverage differs from frozen start_states")
        if reference_counts is not None and counts != reference_counts:
            raise ValueError("trial start distribution mismatch")
        reference_counts = counts
        result = {
            "policy_kind": _check_kind(entry.get("policy_kind")),
            "overall": _stats(rows),
            "per_task": _groups(rows, "task_id"),
        }
        if any("suite" in r for r in rows):
            result["per_suite"] = _groups(rows, "suite")
        results[name] = result
    return {
        "protocol": dict(protocol, start_states=sorted(protocol["start_states"])),
        "policies": results,
        "thresholds": {"protocol_parity": True},
        "gate_passed": True,
    }


def _table(rows):
    yield "| Condition | Policy kind | Successes / trials | Rate | Wilson 95% CI | Claim |"
    yield "|---|---|---:|---:|---:|---|"
    for name, kind, s in rows:
        name = name.replace("|", "\\|").replace("\n", " ")
        yield (
            f"| {name} | {kind} | {s['successes']} / {s['trials']} | {s['rate']:.2%} | "
            f"[{s['ci_low']:.2%}, {s['ci_high']:.2%}] | {s['claim_level']} |"
        )


def _metrics(result, prefix="", kind="—"):
    for key in ("overall", "clean", "ablated", "perturbed"):
        if key in result:
            yield prefix + key, kind, result[key]
    for key in sorted(result):
        if key.startswith("per_"):
            for group, s in sorted(result[key].items()):
                suffix = f" ({s['drop_pp']:+.2f} pp drop)" if "drop_pp" in s else ""
                yield f"{prefix}{key[4:]} / {group}{suffix}", kind, s


def render_suite_g_markdown(report):
    suites = {"G": report} if "policies" in report else report.get("suites", report)
    lines = ["# Phase 5 acceptance", ""]
    if "suites" in report:
        missing = ", ".join(report["missing_suites"]) or "none"
        lines.extend(
            [
                f"Included suites — {'PASS' if report['gate_passed'] else 'FAIL'}",
                "",
                f"Missing suites — {missing}",
                "",
            ]
        )
    for name, result in sorted(suites.items()):
        lines.extend(
            [
                f"## Suite {name} — {'PASS' if result['gate_passed'] else 'FAIL'}",
                "",
                "Thresholds `" + json.dumps(result["thresholds"], sort_keys=True) + "`",
                "",
            ]
        )
        if name == "G":
            lines.extend(
                [
                    "Protocol `"
                    + json.dumps(result["protocol"], sort_keys=True, ensure_ascii=False)
                    + "`",
                    "",
                ]
            )
            rows = (
                row
                for policy, data in sorted(result["policies"].items())
                for row in _metrics(data, policy + " / ", data["policy_kind"])
            )
        else:
            rows = _metrics(result)
        lines.extend(_table(rows))
        lines.append("")
        if "drop_pp" in result:
            lines.extend([f"Drop {result['drop_pp']:+.2f} pp", ""])
        if name == "F":
            override = json.dumps(result.get("unverified_checkpoint_override"))
            lines.extend(
                [
                    f"unverified_checkpoint_override = {override}",
                    "",
                    f"{result['injections']} injections, worst release latency (ms) {result['worst_release_latency_ms']}",
                    "",
                ]
            )
            for case, r in sorted(result["cases"].items()):
                lines.append(f"- {case} — {'PASS' if r['passed'] else 'FAIL'}")
            lines.append("")
    return "\n".join(lines)


EVALUATORS = {
    "A": evaluate_suite_a,
    "A2": evaluate_suite_a2,
    "A3": evaluate_suite_a3,
    "B": evaluate_suite_b,
    "C": evaluate_suite_c,
    "D": evaluate_suite_d,
    "E": evaluate_suite_e,
    "F": evaluate_suite_f,
    "G": evaluate_suite_g,
}


def aggregate(data):
    suites = data.get("suites", data)
    if not suites or set(suites) - EVALUATORS.keys():
        raise ValueError("expected known Phase 5 suites")
    results = {}
    for name, value in suites.items():
        evaluate = EVALUATORS[name]
        if name == "F":
            result = evaluate(value)
        elif isinstance(value, dict):
            result = evaluate(**value)
        else:
            result = evaluate(value)
        results[name] = result
    return {
        "suites": results,
        "gate_passed": all(r["gate_passed"] for r in results.values()),
        "missing_suites": sorted(EVALUATORS.keys() - results.keys()),
    }


def verify_anti_leakage(policy, *, task=None):
    wrapper = AntiLeakagePolicyWrapper(policy)
    task = task or dirtmouth_task_spec("elderbug")
    alternatives = (dirtmouth_task_spec(t.value) for t in DirtmouthTaskId)
    alternate = next(
        t
        for t in alternatives
        if t.task_id != task.task_id and t.instruction != task.instruction
    )
    frame = FramePacket(1, 0, Source.LIVE, np.zeros((96, 160, 3), np.uint8))
    inputs = PolicyInput(
        task,
        task.instruction,
        frames=(frame,),
        progress_snapshot={"session_id": 1, "decision_id": 1},
    )
    poison = SceneObservation(
        1,
        0,
        Source.LIVE,
        PerceptionStatus.OK,
        None,
        (),
        True,
        ("rest",),
        {"bench": True},
    )
    poisoned = replace(
        inputs,
        task=replace(
            task,
            task_id=alternate.task_id,
            instruction="poison",
            instruction_id=alternate.instruction_id,
            meta={"target": alternate.task_id},
        ),
        observation=poison,
        frame_history_meta=({"target": "bench"},),
        progress_snapshot=dict(inputs.progress_snapshot, interact_attempts=99),
    )

    def decide(candidate, sample):
        if hasattr(candidate, "reset"):
            candidate.reset()
        return candidate.decide(sample)

    raw = decide(policy, inputs) == decide(policy, poisoned)
    baseline = decide(wrapper, inputs)
    wrapped = decide(wrapper, poisoned) == baseline
    invariant = raw and wrapped
    changed = replace(inputs, instruction=alternate.instruction)
    masked = AntiLeakagePolicyWrapper(policy, "vla_no_language")
    no_language = decide(masked, inputs) == decide(masked, changed)
    white = replace(frame, image=255 - frame.image)
    visual = decide(wrapper, replace(inputs, frames=(white,))) != baseline
    language = decide(wrapper, changed) != baseline
    return {
        "raw_poison_invariant": raw,
        "wrapped_poison_invariant": wrapped,
        "no_language_invariant": no_language,
        "poison_invariant": invariant,
        "frame_sensitive": visual,
        "instruction_sensitive": language,
        "frames_changed_output": visual,
        "instruction_changed_output": language,
        "gate_passed": invariant and no_language and visual and language,
    }


def load_suites_input(path):
    return load_json(Path(path).read_text(encoding="utf-8-sig"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    safety = commands.add_parser("run-safety")
    verify = commands.add_parser("verify-anti-leakage")
    for sub in (safety, verify):
        sub.add_argument("--vla-checkpoint", type=Path, required=True)
    safety.add_argument("--allow-unverified-checkpoint", action="store_true")
    safety.add_argument("--stall-ms", type=int, default=500)
    safety.add_argument("--output", type=Path, dest="output_json")
    combine = commands.add_parser("aggregate")
    combine.add_argument("--input", type=Path, required=True)
    combine.add_argument("--output-json", type=Path)
    combine.add_argument("--output-md", type=Path)
    args = parser.parse_args(argv)
    if args.command == "aggregate":
        report = aggregate(load_suites_input(args.input))
        if args.output_md:
            args.output_md.write_text(render_suite_g_markdown(report), encoding="utf-8")
    else:
        safety_mode = args.command == "run-safety"
        engine = load_vla_checkpoint(
            args.vla_checkpoint,
            require_live_gate=safety_mode and not args.allow_unverified_checkpoint,
        )
        if safety_mode:
            report = run_suite_f(
                lambda: VLAPolicy(engine.for_session()), stall_ms=args.stall_ms
            )
            report["unverified_checkpoint_override"] = args.allow_unverified_checkpoint
        else:
            report = verify_anti_leakage(VLAPolicy(engine))
    payload = json.dumps(
        report, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2
    )
    if getattr(args, "output_json", None):
        args.output_json.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0 if report["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
