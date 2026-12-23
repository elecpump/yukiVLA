"""Real Windows Win32 smoke test and external window probe CLI."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from threading import Event
import time

import cv2
import numpy as np

from .contracts import Color, OutcomeStatus, Reason, TaskConfig
from .live import LiveRunner
from .live_scene import LAYOUTS, Live2DEnv
from .metrics import Metrics
from .vision import perceive
from .win32_backend import KEYEVENTF_KEYUP, Win32Backend, virtual_key
from .win32_window import Live2DWindow, find_windows, is_os_key_down, resolve_hwnd


def _wait_until(predicate, timeout: float = 5.0, interval: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        Event().wait(interval)
    return bool(predicate())


def _stuck_os_keys(keys: tuple[str, ...]) -> list[str]:
    return [key for key in keys if is_os_key_down(virtual_key(key))]


def _send_emergency_hotkey(backend: Win32Backend) -> list[str]:
    """Inject Ctrl+Alt+F10 through SendInput and report any release errors."""
    mods = (virtual_key("CTRL"), virtual_key("ALT"))
    f10 = virtual_key("F10")
    pressed: list[int] = []
    release_errors: list[str] = []
    try:
        for vk in mods:
            backend.api.send_input(vk, 0)
            pressed.append(vk)
        backend.api.send_input(f10, 0)
        pressed.append(f10)
        Event().wait(0.03)
    finally:
        for vk in reversed(pressed):
            try:
                backend.api.send_input(vk, KEYEVENTF_KEYUP)
            except Exception as exc:
                release_errors.append(f"vk=0x{vk:02x}: {exc}")
    return release_errors


def probe_window(hwnd: int, *, save_png: Path | None = None) -> dict:
    """Run Win32 preflight and a single capture check on an existing window."""
    with Win32Backend(hwnd) as backend:
        report = backend.preflight()
        result: dict = {
            "hwnd": hwnd,
            "preflight": asdict(report),
            "preflight_ok": report.ok,
            "failures": list(report.failures),
            "capture_shape": None,
            "mean_bgr": None,
            "all_black": None,
            "saved_png": None,
        }
        try:
            frame = backend.capture_frame(1, 0)
            img = frame.image
            result["capture_shape"] = list(img.shape)
            result["mean_bgr"] = [round(float(v), 2) for v in img.mean(axis=(0, 1))]
            result["all_black"] = bool(np.all(img == 0))
            if save_png is not None:
                save_png.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(save_png), img):
                    raise OSError(f"failed to save {save_png}")
                result["saved_png"] = str(save_png)
        except Exception as exc:
            result["capture_error"] = str(exc)
        return result


def run_self_test(*, scale: int = 2, speed: float = 0.8,
                  manual_estop: bool = False, focus_wait_s: float = 15.0) -> dict:
    """Run an end-to-end Win32 smoke test against a real local 2D window."""
    os_check_keys = ("A", "D", "E", "CTRL", "ALT", "F10")
    checks: list[dict] = []
    metrics = Metrics()
    all_passed = True

    def record(name: str, passed: bool, **details) -> None:
        nonlocal all_passed
        if not passed:
            all_passed = False
        checks.append({"name": name, "passed": passed, **details})
        status = "PASS" if passed else "FAIL"
        print(f"[smoke] {name}: {status}", file=sys.stderr, flush=True)

    def ensure_focus(wait_s: float) -> bool:
        if win.focus(timeout=0.3):
            return True
        if wait_s > 0:
            print(
                f'[smoke] Click the "{win.title}" window to focus it '
                f"(waiting up to {wait_s:.0f}s)...",
                file=sys.stderr, flush=True,
            )
            return _wait_until(win.is_focused, timeout=wait_s, interval=0.05)
        return False

    with Live2DWindow(Live2DEnv("red_left", speed=speed), scale=scale) as win:
        ensure_focus(focus_wait_s)

        # 1. Preflight + live PrintWindow/BitBlt perception check
        with Win32Backend(win.hwnd) as backend:
            report = backend.preflight()
            frame = backend.capture_frame(1, 0)
            obs = perceive(frame)
            door_colors = sorted(door.color.value for door in obs.doors)
            record(
                "preflight_and_capture",
                report.ok and obs.perception_status == "ok" and door_colors == ["blue", "red"],
                preflight=asdict(report),
                failures=list(report.failures),
                capture_shape=list(frame.image.shape),
                detected_doors=door_colors,
            )
            if not report.ok:
                return {"passed": False, "checks": checks, "groups": []}

        # 2. T02: all 4 layout x target_color combinations via real SendInput + capture
        for layout in LAYOUTS:
            for color in Color:
                goal = TaskConfig(target_color=color)
                env = Live2DEnv(layout, speed=speed, goal=goal)
                win.set_env(env)
                ensure_focus(focus_wait_s)
                Event().wait(0.05)
                with Win32Backend(win.hwnd) as backend:
                    with LiveRunner(backend, goal) as runner:
                        try:
                            summary = runner.run(task_id=f"win32-{layout}-{color}")
                        except Exception as exc:
                            record(f"T02_{layout}_{color}", False, error=str(exc))
                            continue
                        Event().wait(0.03)
                        stuck = _stuck_os_keys(os_check_keys)
                        ok = (
                            summary.outcome_status == OutcomeStatus.SUCCESS
                            and summary.reason == Reason.DOOR_OPENED
                            and summary.residual_keys == []
                            and runner.held_keys == set()
                            and env.opened_doors == {color}
                            and len(win.key_log) >= 4
                            and stuck == []
                        )
                        metrics.add(layout, color, summary, runner.frame_key_events)
                        record(
                            f"T02_{layout}_{color}",
                            ok,
                            summary=asdict(summary),
                            received_key_events=len(win.key_log),
                            stuck_os_keys=stuck,
                        )

        # 3. T08: cancel while moving
        goal = TaskConfig(target_color=Color.BLUE)
        env = Live2DEnv("red_left", speed=0.12, goal=goal)
        win.set_env(env)
        ensure_focus(focus_wait_s)
        Event().wait(0.05)
        with Win32Backend(win.hwnd) as backend:
            with LiveRunner(backend, goal) as runner:
                try:
                    runner.start_task(task_id="win32-T08-cancel")
                    moved = _wait_until(lambda: bool(runner.held_keys), timeout=3.0)
                    runner.cancel()
                    summary = runner.wait(3.0)
                except Exception as exc:
                    record("T08_cancel_while_moving", False, error=str(exc))
                else:
                    Event().wait(0.03)
                    stuck = _stuck_os_keys(os_check_keys)
                    record(
                        "T08_cancel_while_moving",
                        moved
                        and summary.outcome_status == OutcomeStatus.CANCELLED
                        and summary.reason == Reason.USER_CANCELLED
                        and summary.residual_keys == []
                        and runner.held_keys == set()
                        and stuck == [],
                        moved=moved,
                        summary=asdict(summary),
                        stuck_os_keys=stuck,
                    )

        # 4. T08: real focus loss while moving
        env = Live2DEnv("red_left", speed=0.12, goal=goal)
        win.set_env(env)
        ensure_focus(focus_wait_s)
        Event().wait(0.05)
        with Win32Backend(win.hwnd) as backend:
            with LiveRunner(backend, goal) as runner:
                try:
                    runner.start_task(task_id="win32-T08-focus-lost")
                    moved = _wait_until(lambda: bool(runner.held_keys), timeout=3.0)
                    with Live2DWindow(
                        Live2DEnv("blue_left"),
                        title="yukiVLA Focus Stealer",
                        scale=1,
                        position=(win.position[0] + win.client_width + 40, win.position[1]),
                    ) as distractor:
                        distractor.focus(timeout=1.0)
                        summary = runner.wait(3.0)
                        # Hand foreground back before destroying distractor so our
                        # process retains foreground ownership for the next check.
                        win.focus(timeout=1.0)
                except Exception as exc:
                    record("T08_focus_lost_while_moving", False, error=str(exc))
                else:
                    Event().wait(0.05)
                    stuck = _stuck_os_keys(os_check_keys)
                    record(
                        "T08_focus_lost_while_moving",
                        moved
                        and summary.outcome_status == OutcomeStatus.FAILED
                        and summary.reason == Reason.WINDOW_FOCUS_LOST
                        and summary.residual_keys == []
                        and runner.held_keys == set()
                        and stuck == [],
                        moved=moved,
                        summary=asdict(summary),
                        stuck_os_keys=stuck,
                    )

        # 5. T08: real Ctrl+Alt+F10 emergency stop while moving
        env = Live2DEnv("red_left", speed=0.12, goal=goal)
        win.set_env(env)
        ensure_focus(focus_wait_s)
        Event().wait(0.05)
        with Win32Backend(win.hwnd) as backend:
            with LiveRunner(backend, goal) as runner:
                release_errors: list[str] = []
                try:
                    runner.start_task(task_id="win32-T08-emergency-stop")
                    moved = _wait_until(lambda: bool(runner.held_keys), timeout=3.0)
                    if manual_estop:
                        print("Press Ctrl+Alt+F10 now to trigger emergency stop...",
                              file=sys.stderr, flush=True)
                        summary = runner.wait(15.0)
                    else:
                        release_errors = _send_emergency_hotkey(backend)
                        summary = runner.wait(3.0)
                except Exception as exc:
                    record("T08_emergency_stop_while_moving", False, error=str(exc))
                else:
                    Event().wait(0.08)
                    stuck = _stuck_os_keys(os_check_keys)
                    record(
                        "T08_emergency_stop_while_moving",
                        moved
                        and summary.outcome_status == OutcomeStatus.CANCELLED
                        and summary.reason == Reason.EMERGENCY_STOP
                        and summary.residual_keys == []
                        and runner.held_keys == set()
                        and release_errors == []
                        and stuck == [],
                        moved=moved,
                        manual=manual_estop,
                        release_errors=release_errors,
                        summary=asdict(summary),
                        stuck_os_keys=stuck,
                    )

    return {
        "passed": all_passed,
        "checks": checks,
        "groups": [asdict(item) for item in metrics.groups()],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Real Win32 smoke test and window probe")
    parser.add_argument("--list-windows", nargs="?", const="", default=None,
                        help="List visible top-level windows (optional title filter)")
    parser.add_argument("--hwnd", type=int, help="Target window handle for --probe")
    parser.add_argument("--window-title", help="Target window title substring for --probe")
    parser.add_argument("--probe", action="store_true",
                        help="Run Win32 preflight and single-frame capture check on target window")
    parser.add_argument("--save-png", type=Path, help="Optional PNG path when using --probe")
    parser.add_argument("--scale", type=int, default=2,
                        help="Window scale factor for self-test (default: 2)")
    parser.add_argument("--speed", type=float, default=0.8,
                        help="Movement speed for T02 self-test runs")
    parser.add_argument("--manual-estop", action="store_true",
                        help="Wait for physical Ctrl+Alt+F10 instead of SendInput injection")
    parser.add_argument("--focus-wait", type=float, default=15.0,
                        help="Seconds to wait for the test window to be focused (default: 15)")
    args = parser.parse_args(argv)

    if args.list_windows is not None:
        windows = [{"hwnd": h, "title": t} for h, t in find_windows(args.list_windows)]
        print(json.dumps({"windows": windows}, ensure_ascii=False, indent=2))
        return 0

    if args.probe or args.hwnd is not None or args.window_title is not None:
        hwnd = resolve_hwnd(hwnd=args.hwnd, window_title=args.window_title)
        report = probe_window(hwnd, save_png=args.save_png)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        ok = (
            report["preflight_ok"]
            and "capture_error" not in report
            and report.get("all_black") is False
        )
        return 0 if ok else 1

    report = run_self_test(
        scale=args.scale, speed=args.speed,
        manual_estop=args.manual_estop, focus_wait_s=args.focus_wait,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
