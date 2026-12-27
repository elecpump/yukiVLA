"""Closed-loop VLA deployment with an independent Dirtmouth verifier."""

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .dataset_v2 import resolve_instruction
from .eval_suites import AntiLeakagePolicyWrapper
from .hk_dirtmouth import (
    DirtmouthPerceptor,
    DirtmouthTaskId,
    DirtmouthTaskVerifier,
    _wait_focus,
    dirtmouth_task_spec,
)
from .live_backend import PreflightError
from .live_telemetry import (
    VramSampler,
    compute_live_telemetry,
    live_budget,
    vram_summary,
)
from .runtime_v2 import LiveRunnerV2
from .vla_model import load_vla_checkpoint
from .vla_policy import VLAPolicy
from .win32_backend import Win32Backend
from .win32_window import get_window_identity, resolve_hwnd, sample_os_keys

WORKER_TIMEOUT_S = 5.0


class _MeasuredPolicy(VLAPolicy):
    def __init__(self, engine, override, sampler):
        super().__init__(engine)
        self.override = override
        # for_session shallow copies the policy, sharing only the reporting sinks.
        self.stages = []
        self.sampler = sampler

    def require_live_gate(self):
        if not self.override:
            super().require_live_gate()

    def decide(self, inputs):
        result = super().decide(inputs)
        self.stages.append(self.last_telemetry)
        self.sampler.sample()
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Live Dirtmouth VLA (Ctrl+Alt+F10 emergency stop)"
    )
    parser.add_argument("--checkpoint", "--vla-checkpoint", type=Path, required=True)
    parser.add_argument("--allow-unverified-checkpoint", action="store_true")
    parser.add_argument("--task", choices=list(DirtmouthTaskId), default="elderbug")
    text = parser.add_mutually_exclusive_group()
    text.add_argument("--instruction-family-id")
    text.add_argument("--instruction")
    loop = parser.add_mutually_exclusive_group()
    loop.add_argument("--episodes", type=int)
    loop.add_argument("--soak-minutes", type=float)
    parser.add_argument("--window-title", default="Hollow Knight")
    parser.add_argument("--hwnd", type=int)
    parser.add_argument("--focus-wait", type=float, default=30)
    parser.add_argument("--scancode", action="store_true")
    args = parser.parse_args(argv)
    if (
        args.episodes is not None
        and args.episodes < 1
        or args.soak_minutes is not None
        and not 0 < args.soak_minutes < math.inf
    ):
        parser.error("positive episode count or finite positive soak duration required")
    task = live_budget(dirtmouth_task_spec(args.task))
    family = args.instruction_family_id
    if args.instruction is None:
        if family is None:
            family = task.task_id
        instruction = resolve_instruction(task.task_id, family)
    else:
        instruction = args.instruction
    task = replace(task, instruction=instruction)
    override = args.allow_unverified_checkpoint
    engine = load_vla_checkpoint(args.checkpoint, require_live_gate=not override)
    if engine.config.backend == "smolvlm2":
        dummy = np.zeros((720, 1280, 3), np.uint8)
        engine.predict_step([dummy], task.instruction)
        if engine.config.history_k > 1:
            engine.predict_step([dummy, dummy], task.instruction)
        engine.reset_cache()
    k = engine.config.history_k
    hwnd = resolve_hwnd(
        hwnd=args.hwnd, window_title=None if args.hwnd else args.window_title
    )
    runs = []
    report = {
        "unverified_checkpoint_override": override,
        "checkpoint_config": engine.config.to_dict(),
        "window_identity": get_window_identity(hwnd),
        "task_id": task.task_id,
        "instruction": instruction,
        "instruction_family_id": family,
        "runs": runs,
        "os_release_verified": False,
    }
    completed_samples = []
    start = time.monotonic()
    with Win32Backend(hwnd, use_scancode=args.scancode) as backend:
        while True:
            if not _wait_focus(backend, args.focus_wait):
                report["error"] = "window_not_focused"
                break
            pre = sample_os_keys(task.allowed_keys, samples=1, interval_s=0)
            if not pre["verified"] or pre["down_keys"]:
                report.update(error="control_keys_not_verified_up", pre_os_keys=pre)
                break
            sampler = VramSampler()
            policy = _MeasuredPolicy(engine, override, sampler)
            sampler.sample()
            try:
                with LiveRunnerV2(
                    backend,
                    task,
                    AntiLeakagePolicyWrapper(policy, "real_vla"),
                    perception=None,
                    verifier=DirtmouthTaskVerifier(
                        DirtmouthPerceptor(),
                        independent=True,
                        defer_before_interact=True,
                        min_verify_interval_ms=120,
                    ),
                    history_k=k,
                    ring_capacity=max(8, k),
                    policy_id="vla",
                    model_revision=str(args.checkpoint),
                ) as runner:
                    summary = runner.run()
            except PreflightError as exc:
                report.update(error=str(exc), pre_os_keys=pre)
                break
            finally:
                post = sample_os_keys(task.allowed_keys, samples=3, interval_s=0.02)
                report.update(
                    post_os_keys=post,
                    os_release_verified=post["verified"] and not post["down_keys"],
                )
            try:
                runner.wait_workers(timeout=WORKER_TIMEOUT_S)
            except TimeoutError as exc:
                # A late worker can still append to this episode's private sinks.
                # Never publish partial measurements as final or reuse the engine.
                report.update(error="worker_timeout", detail=str(exc))
            complete = "error" not in report
            if complete:
                sampler.sample()
                completed_samples.extend(sampler.samples)
            clean = post["verified"] and not post["down_keys"]
            metrics = compute_live_telemetry(
                runner.records,
                runner.key_events,
                summary,
                task,
                capture_stats=runner.capture_stats,
                policy_telemetries=tuple(policy.stages) if complete else (),
                vram_samples_mib=tuple(sampler.samples) if complete else (),
            )
            run = {
                "summary": summary.to_dict(),
                "pre_os_keys": pre,
                "post_os_keys": post,
                "os_release_verified": clean,
                "telemetry": metrics,
                "instruction_family_id": family,
            }
            runs.append(run)
            report.update(run)
            if not complete:
                break
            memory = vram_summary(completed_samples)
            if not clean or summary.residual_keys or summary.uncertain_keys:
                report["error"] = "unsafe_release"
                break
            if args.soak_minutes is not None and memory is None:
                report["error"] = "vram_unavailable"
                break
            if memory and memory["leak_suspected"]:
                report["error"] = "vram_drift"
                break
            if summary.outcome_status == "CANCELLED" or summary.reason in (
                "EXECUTOR_ERROR",
                "WINDOW_FOCUS_LOST",
            ):
                break
            if args.soak_minutes is None:
                if len(runs) >= (args.episodes or 1):
                    break
            elif time.monotonic() - start >= 60 * args.soak_minutes:
                break
    report.update(
        episodes=len(runs),
        elapsed_s=time.monotonic() - start,
        vram=vram_summary(completed_samples)
        if report.get("error") != "worker_timeout"
        else None,
    )
    if args.soak_minutes is not None and report["vram"] is None:
        report.setdefault("error", "vram_unavailable")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return int(
        "error" in report
        or any(r["summary"]["outcome_status"] != "SUCCESS" for r in runs)
    )


if __name__ == "__main__":
    raise SystemExit(main())
