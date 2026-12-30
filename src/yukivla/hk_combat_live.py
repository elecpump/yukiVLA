"""Closed-loop combat deployment with capture-side safety stops."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .combat_bindings import CombatBindings
from .combat_hud import CombatHudMonitor, ThreadSafeSafetyLatch
from .combat_model import load_combat_checkpoint
from .combat_policy import CombatPolicy
from .combat_tasks import crossroads_task_spec
from .hk_dirtmouth import _wait_focus
from .live_backend import PreflightError
from .live_telemetry import VramSampler, compute_live_telemetry
from .runtime_v2 import LiveRunnerV2
from .vla_action import format_vla_instruction
from .win32_backend import Win32Backend
from .win32_window import get_window_identity, resolve_hwnd, sample_os_keys


class _MeasuredPolicy(CombatPolicy):
    def __init__(self, engine, bindings, override, sampler, stages):
        super().__init__(engine, bindings)
        self.override = override
        self.sampler = sampler
        self.stages = stages

    def require_live_gate(self):
        if not self.override:
            super().require_live_gate()

    def for_session(self):
        return type(self)(
            self.engine.for_session(),
            self.bindings,
            self.override,
            self.sampler,
            self.stages,
        )

    def decide(self, inputs):
        output = super().decide(inputs)
        self.stages.append(self.last_telemetry)
        if self.sampler:
            self.sampler.sample()
        return output


def _warmup(engine, instruction):
    if engine.config.backend == "smolvlm2":
        frames = [np.zeros((720, 1280, 3), np.uint8)] * engine.config.history_k
        text = format_vla_instruction(instruction)
        engine.predict_step(frames, text, reset_cache=True)
        engine.predict_step(frames, text)
        engine.reset_cache()


def _arguments(argv):
    parser = argparse.ArgumentParser(
        description="Live combat (Ctrl+Alt+F10 emergency stop)"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--allow-unverified-checkpoint", action="store_true")
    defaults = crossroads_task_spec()
    parser.add_argument("--task", default=defaults.task_id)
    parser.add_argument("--instruction", default=defaults.instruction)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-duration-s", type=float, default=30)
    parser.add_argument(
        "--min-safe-hp", type=int, default=2, help="0 disables low HP stop"
    )
    parser.add_argument("--max-masks", type=int, default=5)
    parser.add_argument(
        "--stop-on-transition", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--window-title", default="Hollow Knight")
    parser.add_argument("--hwnd", type=int)
    parser.add_argument("--focus-wait", type=float, default=30)
    parser.add_argument("--jump-threshold", type=float)
    parser.add_argument("--attack-threshold", type=float)
    parser.add_argument("--scancode", action="store_true")
    parser.add_argument("--wasd", action="store_true")
    keys = ("left", "right", "up", "down", "jump", "attack", "dash", "focus")
    for key in keys:
        parser.add_argument("--" + key)
    args = parser.parse_args(argv)
    if (
        args.episodes < 1
        or not 0.001 <= args.max_duration_s < math.inf
        or not 0 <= args.focus_wait < math.inf
        or args.max_masks < 1
        or not 0 <= args.min_safe_hp <= args.max_masks
        or (
            args.jump_threshold is not None
            and not 0 <= args.jump_threshold <= 1
        )
        or (
            args.attack_threshold is not None
            and not 0 <= args.attack_threshold <= 1
        )
    ):
        parser.error("invalid episode count, duration, focus wait, threshold or HP limits")
    if (
        args.jump_threshold is not None or args.attack_threshold is not None
    ) and not args.allow_unverified_checkpoint:
        parser.error(
            "threshold overrides require --allow-unverified-checkpoint"
        )
    mapping = (
        {"left": "A", "right": "D", "up": "W", "down": "S", "focus": "Q"}
        if args.wasd
        else {}
    )
    mapping.update(
        {key: getattr(args, key) for key in keys if getattr(args, key) is not None}
    )
    return args, CombatBindings(**mapping)


def main(argv=None):
    args, bindings = _arguments(argv)
    override = args.allow_unverified_checkpoint
    engine = load_combat_checkpoint(args.checkpoint, require_live_gate=not override)
    threshold_overrides = {
        k: v
        for k, v in (
            ("jump_threshold", args.jump_threshold),
            ("attack_threshold", args.attack_threshold),
        )
        if v is not None
    }
    if threshold_overrides:
        engine.set_thresholds(**threshold_overrides)
    cfg = engine.config
    task = crossroads_task_spec(
        args.task,
        instruction=args.instruction,
        bindings=bindings,
        enable_dash=cfg.enable_dash,
        enable_focus=cfg.enable_focus,
        total_timeout_ms=int(args.max_duration_s * 1000),
    )
    _warmup(engine, task.instruction)
    hwnd = resolve_hwnd(
        hwnd=args.hwnd, window_title=None if args.hwnd else args.window_title
    )
    runs = []
    report = {
        "unverified_checkpoint_override": override,
        "checkpoint_config": cfg.to_dict(),
        "task_id": task.task_id,
        "instruction": task.instruction,
        "bindings": bindings.to_dict(),
        "window_identity": get_window_identity(hwnd),
        "runs": runs,
        "os_release_verified": False,
    }
    with Win32Backend(hwnd, use_scancode=args.scancode) as backend:
        for _ in range(args.episodes):
            if not _wait_focus(backend, args.focus_wait):
                report["error"] = "window_not_focused"
                break
            pre = sample_os_keys(task.allowed_keys, samples=1, interval_s=0)
            if not pre["verified"] or pre["down_keys"]:
                report.update(
                    error="control_keys_not_verified_up",
                    pre_os_keys=pre,
                    os_release_verified=False,
                )
                break
            latch = ThreadSafeSafetyLatch()
            hud = CombatHudMonitor(
                latch,
                max_masks=args.max_masks,
                min_safe_hp=args.min_safe_hp,
                stop_on_transition=args.stop_on_transition,
            )
            sampler = VramSampler() if cfg.backend == "smolvlm2" else None
            policy = _MeasuredPolicy(engine, bindings, override, sampler, [])
            if sampler:
                sampler.sample()
            try:
                with LiveRunnerV2(
                    backend,
                    task,
                    policy,
                    executor_factory=policy.executor_factory,
                    safety_latch=latch,
                    capture_observer=hud.observe,
                    perception=None,
                    verifier=None,
                    history_k=cfg.history_k,
                    ring_capacity=max(8, cfg.history_k),
                    capture_interval_ms=10,
                    policy_id="combat",
                    model_revision=str(args.checkpoint),
                ) as runner:
                    summary = runner.run()
            except PreflightError as exc:
                report.update(error=str(exc), pre_os_keys=pre)
                break
            finally:
                post = sample_os_keys(task.allowed_keys, samples=3, interval_s=0.02)
                clean = post["verified"] and not post["down_keys"]
                report.update(post_os_keys=post, os_release_verified=clean)
            try:
                runner.wait_workers(timeout=5)
            except TimeoutError:
                report.update(error="worker_timeout", summary=summary.to_dict())
                break
            if sampler:
                sampler.sample()
            metrics = compute_live_telemetry(
                runner.records,
                runner.key_events,
                summary,
                task,
                capture_stats=runner.capture_stats,
                policy_telemetries=policy.stages,
                vram_samples_mib=sampler.samples if sampler else (),
            )
            gate = {
                name: getattr(runner.executor, name)
                for name in (
                    "emitted_attacks",
                    "suppressed_attacks",
                    "fallback_holds_only_commits",
                    "rejected_attacks",
                )
            }
            run = {
                "summary": summary.to_dict(),
                "pre_os_keys": pre,
                "post_os_keys": post,
                "os_release_verified": clean,
                "telemetry": metrics,
                "combat_gate": gate,
                "hud": hud.summary(),
            }
            runs.append(run)
            report.update(run)
            if not clean or summary.residual_keys or summary.uncertain_keys:
                report["error"] = "unsafe_release"
                break
            # Only a completed time budget permits another requested episode.
            if summary.reason != "TOTAL_TIMEOUT" or latch.snapshot().stop_requested:
                break
    report["episodes"] = len(runs)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return int(
        "error" in report
        or any(
            run["summary"]["reason"]
            not in ("TOTAL_TIMEOUT", "STOPPED_LOW_HP", "ROOM_TRANSITION")
            for run in runs
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
