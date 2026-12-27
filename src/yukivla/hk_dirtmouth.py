"""Dirtmouth visual tasks for the v2 live runner (Chinese UI, 720p reference)."""
from __future__ import annotations

import argparse
import json
import time
from enum import StrEnum
from pathlib import Path

import cv2
import numpy as np

from .contracts import EOFPolicy, FramePacket, OutcomeStatus, PerceptionStatus
from .contracts_v2 import (
    ActionChunk,
    ActionSpec,
    DetectedEntity,
    KeyTapSpec,
    PolicyInput,
    PolicyOutput,
    SceneObservation,
    TaskSpec,
    VerificationInput,
    VerificationResult,
    VerificationStatus,
)
from .hk_elderbug import (
    _DEFAULT_ASSETS_DIR,
    _load_gray,
    _match_band,
    _MatchResult,
    _resize_template,
    _wait_focus,
)
from .runtime_v2 import LiveRunnerV2
from .win32_backend import Win32Backend
from .win32_window import get_window_identity, resolve_hwnd, sample_os_keys


class DirtmouthTaskId(StrEnum):
    ELDERBUG = "elderbug"
    BENCH = "bench"
    MAPSHOP = "mapshop"


_TASKS = {
    "elderbug": ("和德特茅斯的虫长老对话", "elderbug", "listen"),
    "bench": ("坐到德特茅斯的长椅上休息", "bench", "rest"),
    "mapshop": ("检查德特茅斯地图店门口的告示", "mapshop_door", "inspect"),
}
_LANDMARKS = ("mapshop_door", "elderbug", "bench")


def dirtmouth_task_spec(task_name: str) -> TaskSpec:
    name = DirtmouthTaskId(task_name).value
    instruction, target, prompt = _TASKS[name]
    return TaskSpec(
        task_id=name, instruction=instruction, instruction_id=f"dirtmouth.{name}.zh",
        allowed_keys=("LEFT", "RIGHT", "UP"), mutex_key_groups=(("LEFT", "RIGHT"),),
        observation_timeout_ms=750, decision_timeout_ms=500, action_timeout_ms=350,
        inference_timeout_ms=400, confirm_timeout_ms=2500, total_timeout_ms=30000,
        default_tap_hold_ms=90, max_interact_attempts=3, target_lost_timeout_ms=3000,
        eof_policy=EOFPolicy.STOP_ON_EOF, meta={"target": target, "prompt": prompt},
    )


PERCEPTOR_VERSION = "dirtmouth_template_v2"

# 720p dirt01 review final frames (x, y, width, height), BGR to grayscale.
# 7083d810: (566, 470, 53, 92), 5e12805e: (656, 488, 61, 94).
# Lower door: dirt01 door.png in grayscale.
_SUPPLEMENTS = {
    "knight_seated_live": (.64, .83, .87),
    "knight_talking_live": (.64, .83, .87),
    "mapshop_door_lower": (.51, .66, .78),
}

# Asset stem, vertical search band and minimum normalized correlation.
_MATCHES = {
    "knight": ("knight_mask", .60, .84, .50),
    "elderbug": ("elderbug_mask", .56, .80, .62),
    "bench": ("bench_empty", .68, .85, .70),
    "mapshop_door": ("mapshop_door", .51, .71, .75),
    "listen": ("prompt_listen_zh", .39, .65, .87),
    "rest": ("prompt_rest_zh", .39, .60, .72),
    "inspect": ("prompt_inspect_zh", .39, .60, .72),
    "dialogue_flourish": ("dialogue_top_flourish", 0, .15, .75),
    "elderbug_nameplate": ("elderbug_nameplate_zh", .82, .99, .70),
    "knight_seated": ("knight_seated_bench", .60, .84, .80),
    "mapshop_notice": ("mapshop_notice_zh", .10, .31, .70),
}


def _match_bench(gray: np.ndarray, template: np.ndarray, lo: float, hi: float) -> _MatchResult:
    # The Knight occludes the middle. Score both iron ends at the same translation.
    h, w = gray.shape
    y = int(h * lo)
    band = gray[y:int(h * hi)]
    th, tw = template.shape
    if th > len(band) or tw > w:
        return _MatchResult(-1., .5, .5, (0., 0., 0., 0.))
    end = round(.30 * tw)
    best = -1.
    x = dy = 0
    for tpl in (template, cv2.flip(template, 1)):
        left = cv2.matchTemplate(band[:, :w-tw+end], tpl[:, :end], cv2.TM_CCOEFF_NORMED)
        right = cv2.matchTemplate(band[:, tw-end:], tpl[:, -end:], cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc((left + right) / 2)
        if score > best:
            best, (x, dy) = score, loc
    y += dy
    return _MatchResult(best, (x+tw/2)/w, (y+th/2)/h, (x/w, y/h, (x+tw)/w, (y+th)/h))


def _black(frame: FramePacket) -> bool:
    # FramePacket guarantees nonempty uint8 BGR. Sum all channels in one pass.
    return sum(cv2.sumElems(frame.image)) < frame.image.size


class DirtmouthPerceptor:
    def __init__(self, assets_dir: Path = _DEFAULT_ASSETS_DIR):
        self.originals = {k: _load_gray(Path(assets_dir) / f"{stem}.png")
                          for k, (stem, *_) in _MATCHES.items()}
        for key in _SUPPLEMENTS:
            self.originals[key] = _load_gray(Path(assets_dir) / f"{key}.png")
        self.cache = {720: self.originals}

    def __call__(self, frame: FramePacket) -> SceneObservation:
        provenance = frame.frame_id, frame.captured_at_ms, frame.source
        if _black(frame):
            return SceneObservation(*provenance, PerceptionStatus.FAILED, "BLACK_FRAME",
                                    (), False, (), {})
        gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        height = len(gray)
        if height not in self.cache:
            self.cache[height] = {k: _resize_template(t, height / 720)
                                  for k, t in self.originals.items()}
        matches = {}
        for key, (_, lo, hi, _) in _MATCHES.items():
            tpl = self.cache[height][key]
            matches[key] = (_match_bench(gray, tpl, lo, hi) if key == "bench" else
                            _match_band(gray, tpl, lo, hi, allow_flip=True))
        scores = {k: m.score for k, m in matches.items()}
        present = {k for k, score in scores.items() if score >= _MATCHES[k][-1]}
        def supplement(key):
            lo, hi, threshold = _SUPPLEMENTS[key]
            m = _match_band(gray, self.cache[height][key], lo, hi, allow_flip=True)
            scores[key] = m.score
            return m if m.score >= threshold else None

        if "mapshop_door" not in present and (door := supplement("mapshop_door_lower")):
            matches["mapshop_door"] = door
            present.add("mapshop_door")
        if "dialogue_flourish" in present:
            if talking := supplement("knight_talking_live"):
                matches["knight"] = talking
                present.add("knight")
        elif "bench" in present and "knight_seated" not in present:
            seated = supplement("knight_seated_live")
            if seated and abs(matches["bench"].center_x - seated.center_x) < .05:
                matches["knight_seated"] = seated
                present.add("knight_seated")
        if "knight_seated" in present:
            matches["knight"] = matches["knight_seated"]
            present.add("knight")
        entities = tuple(
            DetectedEntity(k, m.center_x, m.center_y, m.bbox, min(m.score, 1.0))
            for k, m in matches.items() if k in present and k in ("knight", *_LANDMARKS)
        )
        prompts = tuple(k for k in ("listen", "rest", "inspect") if k in present)
        signals = {k: k in present for k in ("dialogue_flourish", "elderbug_nameplate",
                                              "knight_seated", "mapshop_notice")}
        boxes = {k: m.bbox for k, m in matches.items() if k in present}
        return SceneObservation(*provenance, PerceptionStatus.OK, None, entities,
                                bool(prompts), prompts, signals, {"scores": scores, "boxes": boxes})


def _goal_visible(task_id: str, obs: SceneObservation) -> bool:
    x = {e.label: e.center_x for e in obs.entities}
    if "knight" not in x:
        return False
    knight = x["knight"]
    signals = obs.signals
    dialogue = signals.get("dialogue_flourish", False)
    notice = signals.get("mapshop_notice", False)
    nameplate = signals.get("elderbug_nameplate", False)
    elder = "elderbug" in x and abs(x["elderbug"] - knight) <= .12
    if task_id == "elderbug":
        return dialogue and nameplate and elder and not notice
    if task_id == "bench":
        bench = "bench" in x and abs(x["bench"] - knight) <= .10
        return signals.get("knight_seated", False) and bench and "rest" not in obs.prompts and not dialogue
    if task_id == "mapshop":
        door = "mapshop_door" in x and abs(x["mapshop_door"] - knight) <= .10
        return dialogue and door and notice and not (elder or nameplate)
    return False


class DirtmouthTaskVerifier:
    def __init__(self, perceptor=None, *, independent=False, defer_before_interact: bool = False,
                 min_verify_interval_ms: int = 0):
        if type(min_verify_interval_ms) is not int or min_verify_interval_ms < 0:
            raise ValueError("min_verify_interval_ms must be a nonnegative int")
        self.perceptor = perceptor or DirtmouthPerceptor()
        self.independent = independent
        self.defer_before_interact = defer_before_interact
        self.min_verify_interval_ms = min_verify_interval_ms
        self._initial_checked = set()
        self._preexisting = set()
        self._last_verify: dict[tuple, tuple[tuple, int]] = {}

    def verify(self, inputs: VerificationInput) -> VerificationResult:
        if self.independent and inputs.frame is None:
            return VerificationResult(VerificationStatus.INVALID_EVIDENCE, "INVALID_FRAME",
                                      None, None, {})
        ctx = inputs.context
        attempts = ctx.get("interact_attempts", 0)
        tap = ctx.get("last_tap_frame_id")
        completed = ctx.get("last_tap_completed_at_ms")
        task = inputs.task
        key = (ctx.get("session_id"), task.task_id)
        if (self.defer_before_interact and self.independent and attempts == 0
                and key in self._initial_checked):
            if _black(inputs.frame):
                return VerificationResult(VerificationStatus.INVALID_EVIDENCE, "BLACK_FRAME",
                                          None, None, {})
            return VerificationResult(VerificationStatus.PENDING, None, None, None, {
                "preexisting_signal": key in self._preexisting, "goal_visible": False,
                "deferred_pre_interact": True, "interact_attempts": 0,
                "last_tap_frame_id": tap, "last_tap_completed_at_ms": completed,
            })
        if self.independent and self.min_verify_interval_ms > 0 and attempts >= 1:
            frame = inputs.frame
            t = frame.captured_at_ms
            in_window = (
                tap is not None and frame.frame_id > tap and completed is not None
                and 0 < t - completed <= task.confirm_timeout_ms
            )
            tap_state = (attempts, tap, completed)
            prev = self._last_verify.get(key)
            defer = not in_window
            if not defer and prev is not None and prev[0] == tap_state:
                elapsed = t - prev[1]
                near_deadline = t + self.min_verify_interval_ms > completed + task.confirm_timeout_ms
                defer = 0 <= elapsed < self.min_verify_interval_ms and not near_deadline
            if defer:
                if _black(frame):
                    return VerificationResult(VerificationStatus.INVALID_EVIDENCE, "BLACK_FRAME",
                                              None, None, {})
                return VerificationResult(VerificationStatus.PENDING, None, None, None, {
                    "preexisting_signal": key in self._preexisting, "goal_visible": False,
                    "deferred_post_interact": True, "interact_attempts": attempts,
                    "last_tap_frame_id": tap, "last_tap_completed_at_ms": completed,
                })
            self._last_verify[key] = (tap_state, t)
        obs = None if self.independent else inputs.observation
        if obs is None:
            obs = self.perceptor(inputs.frame)
        if obs.perception_status != PerceptionStatus.OK:
            return VerificationResult(VerificationStatus.INVALID_EVIDENCE, obs.perception_error,
                                      None, None, {})
        frame = inputs.frame
        if (inputs.observation is not None and frame is not None and (
                (obs.frame_id, obs.captured_at_ms, obs.source) !=
                (frame.frame_id, frame.captured_at_ms, frame.source) or _black(frame))):
            return VerificationResult(VerificationStatus.INVALID_EVIDENCE,
                                          "INVALID_FRAME", None, None, {})
        visible = _goal_visible(task.task_id, obs)
        if self.independent and self.defer_before_interact:
            self._initial_checked.add(key)
        if attempts == 0 and visible:
            self._preexisting.add(key)
        evidence = {"preexisting_signal": key in self._preexisting, "goal_visible": visible,
                    "signals": obs.signals, "interact_attempts": attempts,
                    "last_tap_frame_id": tap, "last_tap_completed_at_ms": completed}
        if (visible and key not in self._preexisting and attempts >= 1
                and tap is not None and obs.frame_id > tap and completed is not None
                and 0 < obs.captured_at_ms - completed <= task.confirm_timeout_ms):
            return VerificationResult(VerificationStatus.VERIFIED_SUCCESS, "VERIFIED_SUCCESS",
                                      obs.frame_id, obs.captured_at_ms, evidence)
        return VerificationResult(VerificationStatus.PENDING, None, None, None, evidence)


class DirtmouthRulePolicy:
    def __init__(self, perceptor=None):
        self.perceptor = perceptor or DirtmouthPerceptor()

    def decide(self, inputs: PolicyInput) -> PolicyOutput:
        obs = inputs.observation or self.perceptor(inputs.frames[-1])
        task, progress = inputs.task, inputs.progress_snapshot
        _, target, prompt = _TASKS[task.task_id]
        decision = progress.get("decision_id", obs.frame_id)
        action_id = f"{target}-{decision}"
        until = obs.captured_at_ms + task.decision_timeout_ms
        completed = progress.get("last_tap_completed_at_ms")
        waiting = (progress.get("tap_in_progress") or
                   (completed is not None and obs.captured_at_ms - completed <= task.confirm_timeout_ms))
        x = {e.label: e.center_x for e in obs.entities}
        holds, taps = (), ()
        if (obs.perception_status == PerceptionStatus.OK and not waiting
                and progress.get("interact_attempts", 0) < task.max_interact_attempts
                and not obs.signals.get("dialogue_flourish") and not obs.signals.get("knight_seated")
                and "knight" in x):
            if target in x:
                dx = x[target] - x["knight"]
                if abs(dx) <= .085 and prompt in obs.prompts:
                    taps = (KeyTapSpec("UP", task.default_tap_hold_ms, action_id + "-tap",
                                       release_held_first=True),)
                elif abs(dx) > .015:
                    holds = ("RIGHT" if dx > 0 else "LEFT",)
            else:
                neighbors = [_LANDMARKS.index(k) for k in x if k in _LANDMARKS]
                index = _LANDMARKS.index(target)
                if neighbors and max(neighbors) < index:
                    holds = ("RIGHT",)
                elif neighbors and min(neighbors) > index:
                    holds = ("LEFT",)
        step = ActionSpec(holds, taps, action_id, until)
        return PolicyOutput(ActionChunk(action_id, decision, obs.frame_id, obs.captured_at_ms,
                                        until, (step,), max_commit_steps=1))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dirtmouth tasks (Ctrl+Alt+F10 emergency stop)")
    parser.add_argument("--task", choices=list(_TASKS), default="elderbug")
    parser.add_argument("--window-title", default="Hollow Knight")
    parser.add_argument("--hwnd", type=int)
    parser.add_argument("--focus-wait", type=float, default=30.)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--scancode", action="store_true")
    parser.add_argument("--perceptor", choices=("template", "yolo"), default="template")
    parser.add_argument("--yolo-model", type=Path)
    parser.add_argument("--vla-checkpoint", type=Path)
    args = parser.parse_args(argv)
    if args.perceptor == "yolo" and not args.yolo_model and (args.dry_run or not args.vla_checkpoint):
        parser.error("--yolo-model required for yolo")
    if args.samples < 1:
        parser.error("--samples must be positive")
    task = dirtmouth_task_spec(args.task)
    policy = None
    if args.vla_checkpoint and not args.dry_run:
        from .eval_suites import AntiLeakagePolicyWrapper
        from .live_telemetry import live_budget
        from .vla_model import load_vla_checkpoint
        from .vla_policy import VLAPolicy

        policy = VLAPolicy(load_vla_checkpoint(args.vla_checkpoint, require_live_gate=True))
        task = live_budget(task)
        policy = AntiLeakagePolicyWrapper(policy, "real_vla")
    hwnd = resolve_hwnd(hwnd=args.hwnd, window_title=None if args.hwnd else args.window_title)
    report = {"window_identity": get_window_identity(hwnd), "task": task.task_id}
    if policy:
        perceive = None
    elif args.perceptor == "yolo":
        from .yolo_vision import YoloOnnxPerceptor
        perceive = YoloOnnxPerceptor(args.yolo_model)
    else:
        perceive = DirtmouthPerceptor()
    with Win32Backend(hwnd, use_scancode=args.scancode) as backend:
        if args.dry_run:
            start = time.monotonic()
            for i in range(1, args.samples + 1):
                if i > 1:
                    time.sleep(.2)
                frame = backend.capture_frame(i, int((time.monotonic() - start) * 1000))
                print(json.dumps(dict(report, observation=perceive(frame).to_dict()),
                                 ensure_ascii=False), flush=True)
            return 0
        if not _wait_focus(backend, args.focus_wait):
            print(json.dumps(dict(report, error="window_not_focused")))
            return 1
        pre = sample_os_keys(task.allowed_keys, samples=1, interval_s=0.)
        report["pre_os_keys"] = pre
        if not pre["verified"] or pre["down_keys"]:
            print(json.dumps(dict(report, error="control_keys_not_verified_up")))
            return 1
        verifier = (DirtmouthTaskVerifier(DirtmouthPerceptor(), independent=True)
                    if policy or args.perceptor == "yolo" else DirtmouthTaskVerifier(perceive))
        history = policy.engine.config.history_k if policy else 2
        with LiveRunnerV2(backend, task, policy or DirtmouthRulePolicy(perceive),
                          verifier=verifier, perception=perceive,
                          history_k=history, ring_capacity=max(8, history),
                          policy_id="vla" if policy else "dirtmouth_rule",
                          model_revision=str(args.vla_checkpoint) if policy else "1c") as runner:
            summary = runner.run()
        post = sample_os_keys(task.allowed_keys, samples=3, interval_s=.02)
        clean = post["verified"] and not post["down_keys"]
        report.update(summary=summary.to_dict(), post_os_keys=post, os_release_verified=clean,
                      tail_records=[r.to_dict() for r in runner.records[-12:]])
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if summary.outcome_status == OutcomeStatus.SUCCESS and clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
