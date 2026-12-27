from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from yukivla.contracts import (
    FramePacket,
    KeyEventType,
    OutcomeStatus,
    PerceptionStatus,
    Source,
)
from yukivla.contracts_v2 import (
    PolicyInput,
    RunSummaryV2,
    TickLogRecordV2,
    VerificationInput,
    VerificationStatus,
)
from yukivla.hk_dirtmouth import (
    DirtmouthPerceptor,
    DirtmouthRulePolicy,
    DirtmouthTaskVerifier,
    dirtmouth_task_spec,
)
from yukivla.live_backend import PreflightReport
from yukivla.runtime_v2 import LiveRunnerV2

ROOT = Path(__file__).resolve().parents[1] / "replays"
CASES = {
    "elderbug": ("002_prompt", "003_dialogue", "listen"),
    "bench": ("bench_prompt", "bench_seated", "rest"),
    "mapshop": ("mapshop_prompt", "mapshop_open", "inspect"),
}
FRAMES = ["001_approach", *(name for pair in CASES.values() for name in pair[:2])]
TAP = {"interact_attempts": 1, "last_tap_frame_id": 1, "last_tap_completed_at_ms": 100}
SUCCESS = VerificationStatus.VERIFIED_SUCCESS


@pytest.fixture(scope="module")
def images():
    return {name: cv2.imread(str(ROOT / ("hollow_knight_elderbug" if name[0].isdigit()
                                        else "hollow_knight_dirtmouth") / f"{name}.png"))
            for name in FRAMES}


@pytest.fixture(scope="module")
def perceive():
    return DirtmouthPerceptor()


def packet(image):
    return FramePacket(2, 200, Source.REPLAY, image)


@pytest.fixture(scope="module")
def scenes(images, perceive):
    return {k: perceive(packet(v)) for k, v in images.items()}


@pytest.mark.parametrize("name", FRAMES)
@pytest.mark.parametrize("mode", ["original", "flip", "1080p"])
def test_perception(images, perceive, scenes, name, mode):
    image = images[name]
    if mode == "flip":
        image = cv2.flip(image, 1)
    elif mode == "1080p":
        image = cv2.resize(image, (1920, 1080))
    obs = perceive(packet(image))
    assert obs.schema_version == 2 and obs.perception_status == PerceptionStatus.OK
    expected = {"mapshop_door"} if name.startswith("mapshop") else {"elderbug", "bench"}
    assert {e.label for e in obs.entities} == expected | {"knight"}
    for e in obs.entities:
        ref = next(r for r in scenes[name].entities if r.label == e.label)
        assert e.center_x == pytest.approx(1-ref.center_x if mode == "flip" else ref.center_x, abs=.01)
        assert all(0 <= v <= 1 for v in (*e.bbox, e.center_y, e.confidence))
    assert obs.prompts == tuple(p for start, _, p in CASES.values() if name == start)
    assert obs.interact_prompt_visible == bool(obs.prompts)
    assert obs.signals == {"dialogue_flourish": name in ("003_dialogue", "mapshop_open"),
                               "elderbug_nameplate": name == "003_dialogue",
                               "knight_seated": name == "bench_seated", "mapshop_notice": name == "mapshop_open"}


@pytest.mark.parametrize("task", CASES)
@pytest.mark.parametrize("name", FRAMES)
def test_discrimination(scenes, perceive, task, name):
    result = DirtmouthTaskVerifier(perceive).verify(
        VerificationInput(dirtmouth_task_spec(task), 200, observation=scenes[name], context=TAP))
    assert (result.status == SUCCESS) == (name == CASES[task][1])


def test_task_specific_evidence_counterexamples(scenes, perceive):
    # Elderbug requires elderbug_nameplate=True (cannot succeed on generic dialogue alone).
    elder_obs = scenes["003_dialogue"]
    no_nameplate = replace(elder_obs, signals=dict(elder_obs.signals) | {"elderbug_nameplate": False})
    res = DirtmouthTaskVerifier(perceive).verify(
        VerificationInput(dirtmouth_task_spec("elderbug"), 200, observation=no_nameplate, context=TAP)
    )
    assert res.status == VerificationStatus.PENDING

    # Mapshop requires BOTH mapshop_door co-location AND mapshop_notice=True.
    shop_obs = scenes["mapshop_open"]
    no_notice = replace(shop_obs, signals=dict(shop_obs.signals) | {"mapshop_notice": False})
    res = DirtmouthTaskVerifier(perceive).verify(
        VerificationInput(dirtmouth_task_spec("mapshop"), 200, observation=no_notice, context=TAP)
    )
    assert res.status == VerificationStatus.PENDING
    no_door = replace(shop_obs, entities=tuple(e for e in shop_obs.entities if e.label != "mapshop_door"))
    res = DirtmouthTaskVerifier(perceive).verify(
        VerificationInput(dirtmouth_task_spec("mapshop"), 200, observation=no_door, context=TAP)
    )
    assert res.status == VerificationStatus.PENDING

    # Bench requires independent bench entity co-location in addition to knight_seated.
    bench_obs = scenes["bench_seated"]
    no_bench = replace(bench_obs, entities=tuple(e for e in bench_obs.entities if e.label != "bench"))
    res = DirtmouthTaskVerifier(perceive).verify(
        VerificationInput(dirtmouth_task_spec("bench"), 200, observation=no_bench, context=TAP)
    )
    assert res.status == VerificationStatus.PENDING

    # All three tasks must reject observations missing the knight entity (no 0.5 center fallback).
    for task_name, (_, goal_frame, _) in CASES.items():
        obs = scenes[goal_frame]
        no_knight = replace(obs, entities=tuple(e for e in obs.entities if e.label != "knight"))
        res = DirtmouthTaskVerifier(perceive).verify(
            VerificationInput(dirtmouth_task_spec(task_name), 200, observation=no_knight, context=TAP)
        )
        assert res.status == VerificationStatus.PENDING


@pytest.mark.parametrize("task", CASES)
def test_raw_and_preexisting(images, perceive, task):
    inputs = VerificationInput(dirtmouth_task_spec(task), 200,
                               frame=packet(images[CASES[task][1]]), context=TAP)
    assert DirtmouthTaskVerifier(perceive).verify(inputs).status == SUCCESS
    verifier = DirtmouthTaskVerifier(perceive)
    before = verifier.verify(replace(inputs, context={}, frame=replace(inputs.frame, frame_id=0,
                                                                      captured_at_ms=0)))
    assert before.status == VerificationStatus.PENDING and before.evidence["preexisting_signal"]
    assert verifier.verify(inputs).status == VerificationStatus.PENDING


@pytest.mark.parametrize("task", CASES)
@pytest.mark.parametrize("override", [
    {"interact_attempts": 0}, {"last_tap_frame_id": 2}, {"last_tap_frame_id": 3},
    {"last_tap_frame_id": None}, {"last_tap_completed_at_ms": None},
    {"last_tap_completed_at_ms": 200}, {"last_tap_completed_at_ms": 201}, "expired",
])
def test_causality(task, scenes, perceive, override):
    spec = dirtmouth_task_spec(task)
    obs = scenes[CASES[task][1]]
    if override == "expired":
        obs = replace(obs, captured_at_ms=101 + spec.confirm_timeout_ms)
        override = {}
    inputs = VerificationInput(spec, obs.captured_at_ms, observation=obs, context=TAP | override)
    assert DirtmouthTaskVerifier(perceive).verify(inputs).status == VerificationStatus.PENDING


@pytest.mark.parametrize("task", CASES)
def test_black(task, perceive):
    frame = packet(np.zeros((720, 1280, 3), np.uint8))
    obs = perceive(frame)
    assert obs.perception_status == PerceptionStatus.FAILED and obs.perception_error == "BLACK_FRAME"
    inputs = VerificationInput(dirtmouth_task_spec(task), 200, frame=frame, context=TAP)
    assert DirtmouthTaskVerifier(perceive).verify(inputs).status == VerificationStatus.INVALID_EVIDENCE


@pytest.mark.parametrize("task", CASES)
def test_policy(task, perceive, images, scenes):
    spec = dirtmouth_task_spec(task)
    policy = DirtmouthRulePolicy(perceive)
    name = CASES[task][0]
    data = PolicyInput(spec, spec.instruction, frames=(packet(images[name]),))
    out = policy.decide(data)
    chunk = out.action_chunk
    assert not out.stop_requested and chunk.max_commit_steps == 1
    assert chunk.valid_until_ms <= 200 + spec.decision_timeout_ms
    step = chunk.steps[0]
    assert not step.hold_keys and step.taps[0].release_held_first and step.taps[0].key == "UP"
    obs = scenes[name]
    for progress in (TAP, {"tap_in_progress": True}):
        action = policy.decide(replace(data, observation=obs, progress_snapshot=progress))
        assert not action.action_chunk.steps[0].taps and not action.action_chunk.steps[0].hold_keys
    wrong = replace(obs, prompts=("wrong",))
    assert not policy.decide(replace(data, observation=wrong)).action_chunk.steps[0].taps


class ReplayBackend:
    def __init__(self, approach, prompt, goal):
        self.approach, self.prompt, self.goal = approach, prompt, goal
        self.events = []

    def preflight(self):
        return PreflightReport(*([True] * 7))

    def is_focused(self):
        return True

    def is_emergency_stopped(self):
        return False

    def is_cancelled(self):
        return False

    def send_key(self, key, kind):
        self.events.append((key, kind))

    def capture_frame(self, i, t):
        image = self.prompt if self.events else self.approach
        if ("UP", KeyEventType.KEY_UP) in self.events:
            image = self.goal
        return FramePacket(i, t, Source.LIVE, image)


@pytest.mark.parametrize("task,flip,direction", [
    ("elderbug", False, "RIGHT"), ("elderbug", True, "LEFT"),
    ("bench", False, "RIGHT"), ("bench", True, "LEFT"),
    ("mapshop", False, "LEFT"),
])
def test_live_loop(task, flip, direction, images, perceive):
    def view(name):
        return cv2.flip(images[name], 1) if flip else images[name]

    start, end, _ = CASES[task]
    backend = ReplayBackend(view("001_approach"), view(start), view(end))
    spec = replace(dirtmouth_task_spec(task), total_timeout_ms=4000)
    with LiveRunnerV2(backend, spec, DirtmouthRulePolicy(perceive), perception=perceive,
                      verifier=DirtmouthTaskVerifier(perceive)) as runner:
        summary = runner.run()
        assert summary.outcome_status == OutcomeStatus.SUCCESS, runner.records[-2:]
        assert summary.verifier_result.status == SUCCESS
        assert summary.interact_attempts == 1 and summary.to_dict()["residual_keys"] == []
        assert backend.events == [(key, kind) for key in (direction, "UP")
                                  for kind in (KeyEventType.KEY_DOWN, KeyEventType.KEY_UP)]
        assert RunSummaryV2.from_json(summary.to_json()) == summary
        for record in runner.records:
            assert TickLogRecordV2.from_json(record.to_json()) == record


@pytest.mark.parametrize("task", CASES)
def test_timing_boundary_and_inconsistent_evidence(task, scenes, images, perceive):
    spec = dirtmouth_task_spec(task)
    verifier = DirtmouthTaskVerifier(perceive)
    name = CASES[task][1]
    obs = scenes[name]
    frame = packet(images[name])
    data = VerificationInput(spec, 200, frame=frame, observation=obs, context=TAP)
    for bad in (replace(frame, frame_id=1), replace(frame, image=np.zeros_like(frame.image))):
        assert verifier.verify(replace(data, frame=bad)).status == VerificationStatus.INVALID_EVIDENCE
    deadline = 100 + spec.confirm_timeout_ms
    at_limit = replace(data, frame=None, clock_ms=deadline,
                       observation=replace(obs, captured_at_ms=deadline))
    assert verifier.verify(at_limit).status == SUCCESS


@pytest.mark.parametrize("task", CASES)
@pytest.mark.parametrize("offset,key", [(-.18, "LEFT"), (.18, "RIGHT")])
def test_prompt_alone_does_not_override_offset(task, offset, key, scenes, perceive):
    spec = dirtmouth_task_spec(task)
    obs = scenes[CASES[task][0]]
    target = spec.meta["target"]
    x = next(e.center_x for e in obs.entities if e.label == "knight")
    entities = tuple(replace(e, center_x=x+offset, bbox=None) if e.label == target else e
                     for e in obs.entities)
    data = PolicyInput(spec, spec.instruction, observation=replace(obs, entities=entities))
    step = DirtmouthRulePolicy(perceive).decide(data).action_chunk.steps[0]
    assert step.hold_keys == (key,) and not step.taps


@pytest.mark.parametrize("dry", [True, False])
def test_cli(monkeypatch, capsys, images, dry):
    import json
    from contextlib import nullcontext

    from yukivla import hk_dirtmouth as hk

    backend = ReplayBackend(images["001_approach"], images["bench_prompt"], images["bench_seated"])
    monkeypatch.setattr(hk, "resolve_hwnd", lambda **kwargs: 1)
    monkeypatch.setattr(hk, "get_window_identity", lambda hwnd: {"hwnd": hwnd})
    monkeypatch.setattr(hk, "Win32Backend", lambda hwnd, use_scancode: nullcontext(backend))
    calls = []

    def sample(keys, **kwargs):
        calls.append(keys)
        return {"verified": True, "down_keys": []}

    monkeypatch.setattr(hk, "sample_os_keys", sample)
    args = ["--task", "bench", "--scancode"]
    if dry:
        args.extend(["--dry-run", "--samples", "1"])
    assert hk.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    if dry:
        assert report["observation"]["schema_version"] == 2 and not backend.events
    else:
        assert calls == [("LEFT", "RIGHT", "UP")] * 2
        assert report["os_release_verified"]
        assert RunSummaryV2.from_dict(report["summary"]).outcome_status == OutcomeStatus.SUCCESS
        assert TickLogRecordV2.from_dict(report["tail_records"][-1]).outcome_status == OutcomeStatus.SUCCESS


@pytest.mark.parametrize("post_sample", [
    {"verified": False, "down_keys": [], "error": "GetAsyncKeyState failed"},
    {"verified": True, "down_keys": ["UP"]},
])
def test_cli_returns_nonzero_when_os_release_unverified(monkeypatch, capsys, images, post_sample):
    import json
    from contextlib import nullcontext

    from yukivla import hk_dirtmouth as hk

    backend = ReplayBackend(images["001_approach"], images["bench_prompt"], images["bench_seated"])
    monkeypatch.setattr(hk, "resolve_hwnd", lambda **kwargs: 1)
    monkeypatch.setattr(hk, "get_window_identity", lambda hwnd: {"hwnd": hwnd})
    monkeypatch.setattr(hk, "Win32Backend", lambda hwnd, use_scancode: nullcontext(backend))
    responses = iter([{"verified": True, "down_keys": []}, post_sample])
    monkeypatch.setattr(hk, "sample_os_keys", lambda keys, **kwargs: next(responses))
    assert hk.main(["--task", "bench"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["os_release_verified"] is False


@pytest.mark.parametrize("mode", ["original", "flip", "1080p"])
def test_live_templates(perceive, mode):
    from yukivla.hk_dirtmouth import PERCEPTOR_VERSION
    assert PERCEPTOR_VERSION == "dirtmouth_template_v2"
    for key, h, w, y in (("knight_seated_live",92,53,470),
                          ("knight_talking_live",94,61,488),
                          ("mapshop_door_lower",64,146,380)):
        tpl = perceive.originals[key]
        assert tpl.shape == (h,w)
        gray = np.full((720,1280),30,np.uint8)
        gray[y:y+h,300:300+w] = tpl
        if key == "knight_talking_live":
            flourish = perceive.originals["dialogue_flourish"]
            fh,fw = flourish.shape
            gray[:fh,:fw] = flourish
        if mode == "flip":
            gray = cv2.flip(gray,1)
        elif mode == "1080p":
            gray = cv2.resize(gray,(1920,1080))
        obs = perceive(packet(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)))
        assert not obs.signals["knight_seated"]
        if key != "knight_seated_live":
            label = "knight" if key == "knight_talking_live" else "mapshop_door"
            entity = next(e for e in obs.entities if e.label == label)
            x = (300+w/2)/1280
            assert entity.center_x == pytest.approx(1-x if mode=="flip" else x, abs=.01)
        for task in CASES:
            result = DirtmouthTaskVerifier(perceive).verify(
                VerificationInput(dirtmouth_task_spec(task),200,observation=obs,context=TAP))
            assert result.status != SUCCESS


@pytest.mark.parametrize("mode", ["original", "flip", "1080p"])
def test_seated_live_requires_nearby_bench(perceive, mode):
    for x in (264, 600):
        gray = np.full((720,1280),30,np.uint8)
        gray[500:561,x:x+125] = perceive.originals["bench"]
        gray[470:562,300:353] = perceive.originals["knight_seated_live"]
        if mode == "flip":
            gray = cv2.flip(gray,1)
        elif mode == "1080p":
            gray = cv2.resize(gray,(1920,1080))
        obs = perceive(packet(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)))
        assert obs.signals["knight_seated"] == (x == 264)
        for task in CASES:
            result = DirtmouthTaskVerifier(perceive).verify(
                VerificationInput(dirtmouth_task_spec(task),200,observation=obs,context=TAP))
            assert (result.status == SUCCESS) == (x == 264 and task == "bench")


def test_deferred_independent_verification(images, perceive):
    calls = []

    def detect(frame):
        calls.append(frame)
        return perceive(frame)

    verifier = DirtmouthTaskVerifier(detect, independent=True, defer_before_interact=True)

    def check(image, session="old", task="elderbug", **ctx):
        return verifier.verify(VerificationInput(
            dirtmouth_task_spec(task), 200, frame=packet(image),
            context={"session_id": session, **ctx}))

    goal = images["003_dialogue"]
    assert check(goal).evidence["preexisting_signal"]
    for image in (goal, images["002_prompt"]):
        result = check(image)
        assert result.status == VerificationStatus.PENDING
        assert result.evidence["deferred_pre_interact"]
        assert result.evidence["preexisting_signal"] and not result.evidence["goal_visible"]
    black = check(np.zeros_like(goal))
    assert black.status == VerificationStatus.INVALID_EVIDENCE and black.reason == "BLACK_FRAME"
    assert len(calls) == 1
    assert check(goal, **TAP).status == VerificationStatus.PENDING
    assert not check(images["002_prompt"], "new").evidence["preexisting_signal"]
    assert check(goal, "new", **TAP).status == SUCCESS
    assert check(goal, "new", "bench", **TAP).status == VerificationStatus.PENDING
    assert len(calls) == 5


def test_post_interact_verify_throttling(images, perceive):
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError):
            DirtmouthTaskVerifier(perceive, independent=True, min_verify_interval_ms=bad)
    calls = []

    def detect(frame):
        calls.append(frame.frame_id)
        return perceive(frame)

    spec = dirtmouth_task_spec("elderbug")
    verifier = DirtmouthTaskVerifier(
        detect, independent=True, defer_before_interact=True, min_verify_interval_ms=120
    )

    def run(image, fid, t, **ctx):
        frame = FramePacket(fid, t, Source.REPLAY, image)
        return verifier.verify(
            VerificationInput(spec, t, frame=frame, context={"session_id": "s1", **ctx})
        )

    prompt, goal = images["002_prompt"], images["003_dialogue"]
    # Initial check runs once; subsequent pre-interact frames defer.
    assert run(prompt, 1, 0).status == VerificationStatus.PENDING
    assert run(prompt, 2, 50).evidence["deferred_pre_interact"]
    assert calls == [1]

    # Tap in progress (completed=None) or frame_id <= tap or expired window defers without OpenCV.
    for fid, t, ctx in (
        (3, 100, {"interact_attempts": 1, "last_tap_frame_id": 2, "last_tap_completed_at_ms": None}),
        (2, 150, {"interact_attempts": 1, "last_tap_frame_id": 2, "last_tap_completed_at_ms": 100}),
        (4, 100 + spec.confirm_timeout_ms + 1, {
            "interact_attempts": 1, "last_tap_frame_id": 2, "last_tap_completed_at_ms": 100
        }),
    ):
        res = run(goal, fid, t, **ctx)
        assert res.status == VerificationStatus.PENDING and res.evidence["deferred_post_interact"]
    assert calls == [1]

    # Black frames are still caught even when post-interact check would otherwise defer.
    black = run(
        np.zeros_like(goal), 5, 110,
        interact_attempts=1, last_tap_frame_id=2, last_tap_completed_at_ms=None,
    )
    assert black.status == VerificationStatus.INVALID_EVIDENCE and black.reason == "BLACK_FRAME"

    # First eligible post-tap frame runs immediately; frames within 120 ms defer; >=120 ms runs.
    tap = {"interact_attempts": 1, "last_tap_frame_id": 2, "last_tap_completed_at_ms": 100}
    assert run(prompt, 6, 150, **tap).status == VerificationStatus.PENDING
    assert calls == [1, 6]
    deferred = run(prompt, 7, 220, **tap)
    assert deferred.status == VerificationStatus.PENDING and deferred.evidence["deferred_post_interact"]
    assert calls == [1, 6]
    assert run(prompt, 8, 270, **tap).status == VerificationStatus.PENDING
    assert calls == [1, 6, 8]

    # Near the confirm_timeout deadline (<120 ms left), throttling is bypassed so the last frame is checked.
    near_end = 100 + spec.confirm_timeout_ms - 40
    assert run(prompt, 9, near_end - 80, **tap).status == VerificationStatus.PENDING
    assert run(goal, 10, near_end, **tap).status == SUCCESS
    assert calls == [1, 6, 8, 9, 10]
