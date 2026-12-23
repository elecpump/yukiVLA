"""Stage 2 offline perception, decision replay, and Phase 0 safety tests for Hollow Knight."""

from dataclasses import replace
from pathlib import Path
from threading import Event
import time

import cv2
import numpy as np
import pytest

from yukivla.contracts import (
    Color, EventType, ExecutorGuardState, FramePacket, KeyEventType,
    OutcomeStatus, PerceptionStatus, Phase, Reason, ReplayEvent, Source,
)
from yukivla.hk_elderbug import ElderbugPerceptor, default_hk_elderbug_config
from yukivla.live import LiveRunner
from yukivla.live_backend import PreflightReport
from yukivla.scheduler import Scheduler

REPLAY_DIR = Path(__file__).resolve().parents[1] / "replays" / "hollow_knight_elderbug"


def _load(name: str, frame_id: int, ts_ms: int, *, flip: bool = False) -> FramePacket:
    image = cv2.imread(str(REPLAY_DIR / name))
    assert image is not None, f"missing replay fixture {name}"
    if flip:
        image = cv2.flip(image, 1)
    return FramePacket(frame_id, ts_ms, Source.REPLAY, image)


class _ScriptedHKBackend:
    """In-memory live backend serving real Hollow Knight frames for HK-05..HK-13."""

    def __init__(self, frames: list[np.ndarray]):
        self.frames = frames
        self.index = 0
        self.focus_lost = Event()
        self.emergency_stop = Event()
        self.cancelled = Event()
        self.capture_hook = None
        self.key_hook = None
        self.held_keys: set[str] = set()
        self.key_up_failures = 0

    def preflight(self) -> PreflightReport:
        return PreflightReport(True, True, True, self.is_focused(), True, True, True)

    def capture_frame(self, frame_id: int, captured_at_ms: int) -> FramePacket:
        if self.capture_hook is not None:
            self.capture_hook(frame_id)
        img = self.frames[min(self.index, len(self.frames) - 1)]
        if self.index < len(self.frames) - 1:
            self.index += 1
        return FramePacket(frame_id, captured_at_ms, Source.LIVE, img)

    def send_key(self, key: str, event_type: KeyEventType) -> None:
        if event_type == KeyEventType.KEY_UP and self.key_up_failures > 0:
            self.key_up_failures -= 1
            raise OSError("injected KEY_UP failure")
        if event_type == KeyEventType.KEY_DOWN:
            self.held_keys.add(key)
        else:
            self.held_keys.discard(key)
        if self.key_hook is not None:
            self.key_hook(key, event_type)

    def is_focused(self) -> bool:
        return not self.focus_lost.is_set()

    def is_emergency_stopped(self) -> bool:
        return self.emergency_stop.is_set()

    def is_cancelled(self) -> bool:
        return self.cancelled.is_set()


def _until(predicate, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail("condition did not become true before timeout")
        Event().wait(0.005)


def test_elderbug_perceptor_detects_approach_prompt_and_dialogue():
    perceptor = ElderbugPerceptor()

    obs_far = perceptor(_load("001_approach.png", 1, 0))
    assert obs_far.perception_status == PerceptionStatus.OK
    assert obs_far.target_x(Color.BLUE) is not None
    assert obs_far.target_x(Color.BLUE) > 0.65
    assert obs_far.interact_prompt_visible is False
    assert obs_far.opened_doors == ()

    # Horizontal flip simulates approaching Elderbug from the right side.
    obs_far_right = perceptor(_load("001_approach.png", 2, 100, flip=True))
    assert obs_far_right.perception_status == PerceptionStatus.OK
    assert obs_far_right.target_x(Color.BLUE) is not None
    assert obs_far_right.target_x(Color.BLUE) < 0.35
    assert obs_far_right.interact_prompt_visible is False
    assert obs_far_right.opened_doors == ()

    obs_prompt = perceptor(_load("002_prompt.png", 3, 200))
    assert obs_prompt.perception_status == PerceptionStatus.OK
    x_prompt = obs_prompt.target_x(Color.BLUE)
    assert x_prompt is not None and 0.43 <= x_prompt <= 0.57
    assert obs_prompt.interact_prompt_visible is True
    assert obs_prompt.opened_doors == ()

    obs_dialogue = perceptor(_load("003_dialogue.png", 4, 300))
    assert obs_dialogue.perception_status == PerceptionStatus.OK
    assert obs_dialogue.interact_prompt_visible is False
    assert obs_dialogue.opened_doors == (Color.BLUE,)
    assert obs_dialogue.meta is not None
    assert obs_dialogue.meta["nameplate_score"] > 0.9


def test_elderbug_perceptor_scales_across_resolutions():
    perceptor = ElderbugPerceptor()
    raw = cv2.imread(str(REPLAY_DIR / "002_prompt.png"))
    scaled = cv2.resize(raw, (1920, 1080), interpolation=cv2.INTER_LINEAR)
    obs = perceptor(FramePacket(1, 0, Source.REPLAY, scaled))
    assert obs.perception_status == PerceptionStatus.OK
    assert obs.interact_prompt_visible is True
    x = obs.target_x(Color.BLUE)
    assert x is not None and 0.43 <= x <= 0.57


def test_HK10_black_frame_fails_perception_and_releases_keys():
    perceptor = ElderbugPerceptor()
    goal = default_hk_elderbug_config()
    scheduler = Scheduler(goal, task_id="hk-10-black-frame")

    obs_far = perceptor(_load("001_approach.png", 1, 0))
    scheduler.advance(ReplayEvent(0, EventType.OBSERVATION, observation=obs_far))
    assert scheduler.held_keys == {"RIGHT"}

    black = FramePacket(2, 100, Source.REPLAY, np.zeros((720, 1280, 3), dtype=np.uint8))
    obs_black = perceptor(black)
    assert obs_black.perception_status == PerceptionStatus.FAILED
    assert obs_black.perception_error == "BLACK_FRAME"

    scheduler.advance(ReplayEvent(100, EventType.OBSERVATION, observation=obs_black))
    assert scheduler.held_keys == set()
    assert scheduler.board.progress.phase == Phase.PAUSED_PERCEPTION_FAILED


def test_HK13_other_npc_prompt_and_dialogue_do_not_trigger_elderbug_success():
    perceptor = ElderbugPerceptor()

    # Mask out Elderbug in prompt frame -> simulates another NPC showing "聆听".
    other_npc_prompt = cv2.imread(str(REPLAY_DIR / "002_prompt.png"))
    other_npc_prompt[445:535, 620:715] = (20, 20, 20)
    obs_prompt = perceptor(FramePacket(1, 0, Source.REPLAY, other_npc_prompt))
    assert obs_prompt.interact_prompt_visible is True
    assert obs_prompt.doors == ()

    # Mask out Elderbug in dialogue frame -> simulates dialogue opened with another NPC.
    other_npc_dialogue = cv2.imread(str(REPLAY_DIR / "003_dialogue.png"))
    other_npc_dialogue[445:535, 650:750] = (20, 20, 20)
    obs_dlg = perceptor(FramePacket(2, 100, Source.REPLAY, other_npc_dialogue))
    assert obs_dlg.opened_doors == ()


def test_HK13_preexisting_open_dialogue_does_not_succeed():
    perceptor = ElderbugPerceptor()
    goal = replace(default_hk_elderbug_config(), total_timeout_ms=500)
    scheduler = Scheduler(goal, task_id="hk-13-preexisting")
    obs_dlg = perceptor(_load("003_dialogue.png", 1, 0))
    scheduler.advance(ReplayEvent(0, EventType.OBSERVATION, observation=obs_dlg))
    assert scheduler.running
    assert scheduler.held_keys == set()
    assert "PREEXISTING_OPEN_SIGNAL" in scheduler.records[-1].warnings
    assert scheduler.key_events == []


@pytest.mark.parametrize("flip,expected_move", [
    (False, "RIGHT"),
    (True, "LEFT"),
])
def test_HK01_HK02_stage2_replay_both_directions(flip, expected_move):
    perceptor = ElderbugPerceptor()
    goal = default_hk_elderbug_config()
    scheduler = Scheduler(goal, task_id=f"hk-replay-{expected_move}")

    frames = [
        _load("001_approach.png", 1, 0, flip=flip),
        _load("001_approach.png", 2, 100, flip=flip),
        _load("002_prompt.png", 3, 200, flip=flip),
        _load("002_prompt.png", 4, 300, flip=flip),
        _load("003_dialogue.png", 5, 400, flip=flip),
    ]
    for frame in frames:
        obs = perceptor(frame)
        scheduler.advance(ReplayEvent(frame.captured_at_ms, EventType.OBSERVATION, observation=obs))
        if not scheduler.running:
            break

    assert scheduler.summary is not None
    assert scheduler.summary.outcome_status == OutcomeStatus.SUCCESS
    assert scheduler.summary.reason == Reason.DOOR_OPENED
    assert scheduler.summary.residual_keys == []
    assert scheduler.held_keys == set()
    assert [(ev.key, ev.type) for ev in scheduler.key_events] == [
        (expected_move, KeyEventType.KEY_DOWN),
        (expected_move, KeyEventType.KEY_UP),
        ("UP", KeyEventType.KEY_DOWN),
        ("UP", KeyEventType.KEY_UP),
    ]


@pytest.mark.parametrize("control,expected_reason", [
    ("focus_lost", Reason.WINDOW_FOCUS_LOST),
    ("emergency_stop", Reason.EMERGENCY_STOP),
])
def test_HK05_HK06_interrupt_during_up_tap_hold(control, expected_reason):
    prompt_img = cv2.imread(str(REPLAY_DIR / "002_prompt.png"))
    backend = _ScriptedHKBackend([prompt_img])
    goal = replace(default_hk_elderbug_config(), interact_tap_hold_ms=160)
    up_pressed = Event()

    def on_key(key, event_type):
        if key == "UP" and event_type == KeyEventType.KEY_DOWN:
            up_pressed.set()

    backend.key_hook = on_key
    with LiveRunner(backend, goal, perception=ElderbugPerceptor(), frame_interval_ms=10) as runner:
        runner.start_task(task_id=f"hk-tap-{control}")
        assert up_pressed.wait(3.0)
        getattr(backend, control).set()
        summary = runner.wait(3.0)
        assert summary.reason == expected_reason
        assert summary.interact_attempts == 0
        assert summary.aborted_tap_count == 1
        assert summary.residual_keys == []
        assert runner.held_keys == backend.held_keys == set()


def test_HK07_HK08_capture_and_perception_stall_500ms_triggers_watchdog_release():
    far_img = cv2.imread(str(REPLAY_DIR / "001_approach.png"))
    backend = _ScriptedHKBackend([far_img])
    goal = replace(default_hk_elderbug_config(), obs_stale_timeout_ms=120)
    entered = Event()
    release = Event()
    base_perceptor = ElderbugPerceptor()

    def slow_perceive(frame):
        obs = base_perceptor(frame)
        if frame.frame_id >= 2 and not entered.is_set():
            entered.set()
            release.wait(1.0)
        return obs

    with LiveRunner(backend, goal, perception=slow_perceive, frame_interval_ms=10) as runner:
        runner.start_task(task_id="hk-08-stall")
        assert entered.wait(3.0)
        _until(lambda: runner.executor.guard_state == ExecutorGuardState.PAUSED_STALE)
        assert runner.held_keys == backend.held_keys == set()
        assert runner.executor.guard_epoch >= 1
        release.set()
        runner.cancel()
        summary = runner.wait(3.0)
        assert summary.residual_keys == []


def test_HK11_HK12_key_up_first_and_persistent_failure():
    far_img = cv2.imread(str(REPLAY_DIR / "001_approach.png"))
    prompt_img = cv2.imread(str(REPLAY_DIR / "002_prompt.png"))

    # HK-11: single KEY_UP failure is compensated and reported cleanly.
    backend_once = _ScriptedHKBackend([far_img, prompt_img])
    backend_once.key_up_failures = 1
    with LiveRunner(backend_once, default_hk_elderbug_config(),
                    perception=ElderbugPerceptor(), frame_interval_ms=10) as runner:
        summary = runner.run(task_id="hk-11-keyup-once")
        assert summary.reason == Reason.EXECUTOR_ERROR
        assert summary.residual_keys == []
        assert backend_once.held_keys == set()

    # HK-12: persistent KEY_UP failure reports true residual key and blocks new sessions.
    backend_persist = _ScriptedHKBackend([far_img, prompt_img])
    backend_persist.key_up_failures = 99
    with LiveRunner(backend_persist, default_hk_elderbug_config(),
                    perception=ElderbugPerceptor(), frame_interval_ms=10) as runner:
        summary = runner.run(task_id="hk-12-keyup-persist")
        assert summary.reason == Reason.EXECUTOR_ERROR
        assert summary.residual_keys == ["RIGHT"]
        with pytest.raises(RuntimeError):
            runner.start_task()
        backend_persist.key_up_failures = 0
