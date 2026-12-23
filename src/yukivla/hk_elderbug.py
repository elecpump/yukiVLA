"""Hollow Knight (Chinese UI) Dirtmouth Elderbug perception and live runner.

Reuses yukiVLA's exact Observation -> BehaviorTree -> LiveRunner pipeline:
- Target (Elderbug) maps to Color.BLUE with camera-invariant relative center_x
  computed from (elderbug_x - knight_x) + 0.5.
- White "聆听" prompt maps to interact_prompt_visible.
- Top ornate dialogue divider maps to opened_doors = (Color.BLUE,).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from threading import Event
import time

import cv2
import numpy as np

from .contracts import (
    Color, DoorDetection, FramePacket, Observation, OutcomeStatus,
    PerceptionStatus, Reason, Source, TaskConfig, validate_bgr_image,
)
from .live import LiveRunner
from .vision import failed_observation
from .win32_backend import Win32Backend
from .win32_window import get_window_identity, resolve_hwnd, sample_os_keys

_REFERENCE_HEIGHT = 720
_DEFAULT_ASSETS_DIR = Path(__file__).parent / "assets" / "hollow_knight"


@dataclass(frozen=True, slots=True)
class _MatchResult:
    score: float
    center_x: float
    center_y: float
    bbox: tuple[float, float, float, float]


def _load_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.size == 0:
        raise FileNotFoundError(f"missing template image: {path}")
    return image


def _resize_template(template: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-3:
        return template
    width = max(4, round(template.shape[1] * scale))
    height = max(4, round(template.shape[0] * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(template, (width, height), interpolation=interp)


def _match_band(gray: np.ndarray, template: np.ndarray,
                y0_ratio: float, y1_ratio: float, *,
                x0_ratio: float = 0.0, x1_ratio: float = 1.0,
                allow_flip: bool = False) -> _MatchResult:
    height, width = gray.shape[:2]
    y0, y1 = int(height * y0_ratio), int(height * y1_ratio)
    x0, x1 = int(width * x0_ratio), int(width * x1_ratio)
    band = gray[y0:y1, x0:x1]
    candidates = (template, cv2.flip(template, 1)) if allow_flip else (template,)
    best = _MatchResult(-1.0, 0.5, 0.5, (0.0, 0.0, 0.0, 0.0))
    for tpl in candidates:
        th, tw = tpl.shape[:2]
        if band.shape[0] < th or band.shape[1] < tw:
            continue
        res = cv2.matchTemplate(band, tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if float(score) > best.score:
            left = x0 + loc[0]
            top = y0 + loc[1]
            right = left + tw
            bottom = top + th
            best = _MatchResult(
                score=float(score),
                center_x=(left + right) / (2.0 * width),
                center_y=(top + bottom) / (2.0 * height),
                bbox=(left / width, top / height, right / width, bottom / height),
            )
    return best


class ElderbugPerceptor:
    """Template-based perception for Hollow Knight Dirtmouth Elderbug."""

    def __init__(self, assets_dir: Path = _DEFAULT_ASSETS_DIR, *,
                 elderbug_threshold: float = 0.60,
                 knight_threshold: float = 0.52,
                 prompt_threshold: float = 0.62,
                 dialogue_threshold: float = 0.65,
                 knight_fallback_elderbug_threshold: float = 0.72,
                 dialogue_max_offset: float = 0.16,
                 black_frame_mean_min: float = 1.0):
        self.assets_dir = Path(assets_dir)
        self.elderbug_threshold = elderbug_threshold
        self.knight_threshold = knight_threshold
        self.prompt_threshold = prompt_threshold
        self.dialogue_threshold = dialogue_threshold
        self.knight_fallback_elderbug_threshold = knight_fallback_elderbug_threshold
        self.dialogue_max_offset = dialogue_max_offset
        self.black_frame_mean_min = black_frame_mean_min
        self._base_templates = {
            "elderbug": _load_gray(self.assets_dir / "elderbug_mask.png"),
            "knight": _load_gray(self.assets_dir / "knight_mask.png"),
            "prompt": _load_gray(self.assets_dir / "prompt_listen_zh.png"),
            "dialogue": _load_gray(self.assets_dir / "dialogue_top_flourish.png"),
        }
        nameplate_path = self.assets_dir / "elderbug_nameplate_zh.png"
        if nameplate_path.exists():
            self._base_templates["nameplate"] = _load_gray(nameplate_path)
        self._scaled_cache: dict[int, dict[str, np.ndarray]] = {}

    def _templates_for_height(self, height: int) -> dict[str, np.ndarray]:
        cached = self._scaled_cache.get(height)
        if cached is None:
            scale = height / _REFERENCE_HEIGHT
            cached = {
                name: _resize_template(tpl, scale)
                for name, tpl in self._base_templates.items()
            }
            self._scaled_cache[height] = cached
        return cached

    def __call__(self, frame: FramePacket) -> Observation:
        try:
            validate_bgr_image(frame.image)
            if frame.image.max() == 0 or float(frame.image.mean()) < self.black_frame_mean_min:
                return failed_observation(
                    frame.frame_id, frame.captured_at_ms, frame.source, "BLACK_FRAME"
                )
            height = frame.image.shape[0]
            gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
            tpls = self._templates_for_height(height)

            elderbug = _match_band(gray, tpls["elderbug"], 0.50, 0.82, allow_flip=True)
            knight = _match_band(gray, tpls["knight"], 0.56, 0.86, allow_flip=True)
            prompt = _match_band(gray, tpls["prompt"], 0.34, 0.64, allow_flip=False)
            dialogue = _match_band(gray, tpls["dialogue"], 0.00, 0.16,
                                   x0_ratio=0.25, x1_ratio=0.75, allow_flip=False)
            nameplate_score: float | None = None
            if "nameplate" in tpls:
                nameplate = _match_band(gray, tpls["nameplate"], 0.80, 0.98,
                                        x0_ratio=0.00, x1_ratio=0.30, allow_flip=False)
                nameplate_score = nameplate.score

            has_elderbug = elderbug.score >= self.elderbug_threshold
            has_knight = knight.score >= self.knight_threshold
            prompt_visible = prompt.score >= self.prompt_threshold
            dialogue_flourish = dialogue.score >= self.dialogue_threshold

            doors: list[DoorDetection] = []
            rel_x: float | None = None
            knight_fallback = False
            if has_elderbug:
                if has_knight:
                    rel_x = max(0.0, min(1.0, 0.5 + (elderbug.center_x - knight.center_x)))
                elif prompt_visible:
                    rel_x = 0.5
                    knight_fallback = True
                elif elderbug.score >= self.knight_fallback_elderbug_threshold:
                    rel_x = elderbug.center_x
                    knight_fallback = True
                if rel_x is not None:
                    doors.append(DoorDetection(
                        Color.BLUE, rel_x,
                        bbox=elderbug.bbox,
                        confidence=max(0.0, min(1.0, elderbug.score)),
                    ))

            # Confirm Elderbug dialogue only when the top dialogue flourish is
            # present AND Elderbug is co-located with the Knight (preventing
            # other NPCs or signs from triggering Elderbug success).
            elderbug_in_dialogue_range = (
                has_elderbug
                and (
                    (rel_x is not None and abs(rel_x - 0.5) <= self.dialogue_max_offset)
                    or abs(elderbug.center_x - 0.5) <= self.dialogue_max_offset
                )
            )
            dialogue_open = dialogue_flourish and elderbug_in_dialogue_range
            opened = (Color.BLUE,) if dialogue_open else ()
            return Observation(
                frame.frame_id,
                frame.captured_at_ms,
                frame.source,
                PerceptionStatus.OK,
                None,
                tuple(doors),
                prompt_visible,
                opened,
                meta={
                    "elderbug_score": round(elderbug.score, 3),
                    "elderbug_x": round(elderbug.center_x, 3),
                    "knight_score": round(knight.score, 3),
                    "knight_x": round(knight.center_x, 3),
                    "knight_fallback": knight_fallback,
                    "rel_x": round(rel_x, 3) if rel_x is not None else None,
                    "prompt_score": round(prompt.score, 3),
                    "dialogue_score": round(dialogue.score, 3),
                    "nameplate_score": round(nameplate_score, 3) if nameplate_score is not None else None,
                },
            )
        except (ValueError, cv2.error) as exc:
            return failed_observation(frame.frame_id, frame.captured_at_ms, frame.source,
                                      f"INVALID_IMAGE: {exc}")


_DEFAULT_PERCEPTOR: ElderbugPerceptor | None = None


def perceive_elderbug(frame: FramePacket) -> Observation:
    global _DEFAULT_PERCEPTOR
    if _DEFAULT_PERCEPTOR is None:
        _DEFAULT_PERCEPTOR = ElderbugPerceptor()
    return _DEFAULT_PERCEPTOR(frame)


def default_hk_elderbug_config() -> TaskConfig:
    """Default arrow-key task configuration for Hollow Knight Elderbug dialogue."""
    return TaskConfig(
        target_color=Color.BLUE,
        move_left_key="LEFT",
        move_right_key="RIGHT",
        interact_key="UP",
        align_min=0.43,
        align_max=0.57,
        obs_stale_timeout_ms=250,
        target_lost_timeout_ms=3000,
        confirm_timeout_ms=1500,
        max_interact_attempts=2,
        total_timeout_ms=20000,
        interact_tap_hold_ms=80,
    )


def _wait_focus(backend: Win32Backend, timeout_s: float) -> bool:
    if backend.is_focused():
        return True
    if timeout_s <= 0:
        return False
    print(
        f"[hk] Click the Hollow Knight window to focus it (waiting up to {timeout_s:.0f}s)...",
        file=sys.stderr, flush=True,
    )
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if backend.is_focused():
            return True
        Event().wait(0.05)
    return backend.is_focused()


def run_dry(hwnd: int, *, samples: int = 5, interval_s: float = 0.2) -> int:
    perceptor = ElderbugPerceptor()
    with Win32Backend(hwnd) as backend:
        for i in range(1, samples + 1):
            t0 = time.perf_counter()
            frame = backend.capture_frame(i, int(i * interval_s * 1000))
            t_cap = (time.perf_counter() - t0) * 1000
            obs = perceptor(frame)
            t_tot = (time.perf_counter() - t0) * 1000
            print(json.dumps({
                "frame_id": i,
                "capture_ms": round(t_cap, 1),
                "total_ms": round(t_tot, 1),
                "target_x": round(obs.target_x(Color.BLUE), 3) if obs.target_x(Color.BLUE) is not None else None,
                "prompt": obs.interact_prompt_visible,
                "dialogue_open": Color.BLUE in obs.opened_doors,
                "meta": obs.meta,
            }, ensure_ascii=False), flush=True)
            if i < samples:
                Event().wait(interval_s)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run yukiVLA Hollow Knight Elderbug dialogue task")
    parser.add_argument("--hwnd", type=int, help="Explicit Hollow Knight window handle")
    parser.add_argument("--window-title", default="Hollow Knight",
                        help="Window title substring (default: 'Hollow Knight')")
    parser.add_argument("--focus-wait", type=float, default=30.0,
                        help="Seconds to wait for Hollow Knight window focus (default: 30)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Capture and perceive frames without sending any keys")
    parser.add_argument("--samples", type=int, default=5,
                        help="Number of frames to inspect in --dry-run mode")
    parser.add_argument("--scancode", action="store_true",
                        help="Use KEYEVENTF_SCANCODE mode instead of default VK+wScan")
    args = parser.parse_args(argv)

    hwnd = resolve_hwnd(hwnd=args.hwnd, window_title=None if args.hwnd else args.window_title)
    if args.dry_run:
        return run_dry(hwnd, samples=args.samples)

    goal = default_hk_elderbug_config()
    control_keys = (goal.move_left_key, goal.move_right_key, goal.interact_key)
    estop_keys = ("CTRL", "ALT", "F10")
    perceptor = ElderbugPerceptor()
    identity = get_window_identity(hwnd)
    with Win32Backend(hwnd, use_scancode=args.scancode) as backend:
        if not _wait_focus(backend, args.focus_wait):
            report = backend.preflight()
            print(json.dumps({
                "error": "window_not_focused",
                "window_identity": identity,
                "preflight": asdict(report),
                "failures": list(report.failures),
            }, ensure_ascii=False, indent=2))
            return 1
        pre_os_keys = sample_os_keys(control_keys, samples=1, interval_s=0.0)
        if pre_os_keys["verified"] and pre_os_keys["down_keys"]:
            print(
                f"[hk] Warning: physical keys already down before start: {pre_os_keys['down_keys']}",
                file=sys.stderr, flush=True,
            )
        print("[hk] Focused! Starting live Elderbug dialogue task (Ctrl+Alt+F10 emergency stop)...",
              file=sys.stderr, flush=True)
        with LiveRunner(backend, goal, perception=perceptor, frame_interval_ms=10) as runner:
            summary = runner.run(task_id="hk-dirtmouth-elderbug")
            Event().wait(0.03)
            post_os_keys = sample_os_keys(control_keys, samples=3, interval_s=0.02)
            estop_os_keys = (
                sample_os_keys(estop_keys, samples=1, interval_s=0.0)
                if summary.reason == Reason.EMERGENCY_STOP else None
            )
            tail_records = [
                {
                    "frame_id": rec.frame_id,
                    "phase": rec.phase,
                    "branch": rec.branch,
                    "action_intent": rec.action_intent,
                    "target_x": round(rec.target_x, 3) if rec.target_x is not None else None,
                    "warnings": list(rec.warnings),
                    "keys": [(ev.key, ev.type, ev.ok) for ev in rec.key_events],
                }
                for rec in runner.records[-12:]
            ]
            clean_os_release = (
                post_os_keys["verified"] and post_os_keys["down_keys"] == []
            )
            print(json.dumps({
                "window_identity": identity,
                "input_mode": "scancode" if args.scancode else "vk_with_scan",
                "summary": asdict(summary),
                "logical_held_keys": sorted(runner.held_keys),
                "pre_os_keys": pre_os_keys,
                "post_os_keys": post_os_keys,
                "estop_os_keys": estop_os_keys,
                "os_release_verified": clean_os_release,
                "total_ticks": len(runner.records),
                "key_events": [asdict(ev) for ev in runner.key_events],
                "tail_records": tail_records,
            }, ensure_ascii=False, indent=2))
            return 0 if (summary.outcome_status == OutcomeStatus.SUCCESS and clean_os_release) else 1


if __name__ == "__main__":
    raise SystemExit(main())
