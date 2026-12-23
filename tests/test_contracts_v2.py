from dataclasses import fields, replace

import numpy as np
import pytest

from yukivla.contracts import FramePacket, KeyEvent, Observation, Source, TaskConfig, dump_json
from yukivla.contracts_v2 import (
    ActionChunk, ActionSpec, DeadlineBudget, DecisionToken, DetectedEntity, KeyTapSpec,
    PolicyInput, PolicyOutput, RunSummaryV2, SceneObservation, TaskSpec, TickLogRecordV2,
    VerificationInput, VerificationResult, VerificationStatus, validate_action_against_task,
    validate_chunk_against_task,
)


TASK = TaskSpec(200, 150, 100, 50, "door", "Enter", "enter", ("A", "D", "E", "X"),
                (("A", "D"), ("E", "X")), 1000, 15000, 50, 2, 2000, "stop_on_eof")
TOKEN = DecisionToken(1, 2, 3, 4, 10, 6)
ENTITY = DetectedEntity("door", .2, .5, (0, 0, 1, 1), 1, {"values": [1]})
OBS = SceneObservation(4, 10, "live", "ok", None, (ENTITY,), True, ("use",), {"open": False})
TAP = KeyTapSpec("E", 50, "tap")
ACTION = ActionSpec(("A",), (TAP,), "step", 110)
CHUNK = ActionChunk("chunk", 3, 4, 10, 110, (ACTION,))
INPUT = PolicyInput(TASK, "Enter", ({"frame_id": 4},), OBS, {"attempts": 0})
OUTPUT = PolicyOutput(CHUNK, confidence=.5)
RESULT = VerificationResult(VerificationStatus.VERIFIED_SUCCESS, "entered", 5, 100,
                            {"transition": [False, True]})
TICK = TickLogRecordV2(
    "door", "bt", "r1", "enter", 1, 2, 30, 3, (3, 4), (0, 10), 11, 28, "chunk", 0,
    110, ACTION, ACTION, None, ("A", "E"), (KeyEvent(30, "A", "KEY_DOWN", True),),
    ("A",), (), None, {}, "RUNNING", None, (),
)
SUMMARY = RunSummaryV2("door", "bt", "r1", "enter", 1, 100, 1, 0, "SUCCESS", "entered",
                       (), (), RESULT)
MODELS = (DeadlineBudget(1, 2, 3, 4), TASK, TOKEN, ENTITY, OBS, TAP, ACTION, CHUNK,
          OUTPUT, RESULT, TICK, SUMMARY)


@pytest.mark.parametrize("model", MODELS)
def test_strict_wire_contract(model):
    cls = type(model)
    data = model.to_dict()
    assert data["schema_version"] == 2
    assert cls.from_dict(data) == cls.from_json(model.to_json()) == model
    for name in data:
        with pytest.raises(ValueError):
            cls.from_dict({k: v for k, v in data.items() if k != name})
    for changes in ({"extra": None}, *({"schema_version": v} for v in (1, 3, True, 2., "2", None))):
        with pytest.raises(ValueError):
            cls.from_dict(data | changes)
    with pytest.raises(AttributeError):
        model.schema_version = 1


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e999", '0,"x":1'])
def test_strict_json(value):
    with pytest.raises(ValueError):
        DetectedEntity.from_json(ENTITY.to_json().replace('{"values": [1]}', '{"x":' + value + '}'))


def test_nested_wire_contract():
    data = OUTPUT.to_dict()
    del data["action_chunk"]["steps"][0]["taps"][0]["schema_version"]
    with pytest.raises(ValueError):
        PolicyOutput.from_dict(data)
    data = TICK.to_dict()
    data["emitted_events"][0]["bogus"] = True
    with pytest.raises(ValueError):
        TickLogRecordV2.from_dict(data)
    with pytest.raises(ValueError):
        TaskSpec.from_json(dump_json(TaskConfig()))
    with pytest.raises(ValueError):
        SceneObservation.from_json(dump_json(Observation(1, 0, "live", "ok", None, (), False, ())))


def test_deep_freeze():
    source = {"nested": [{"a": 1}]}
    entity = replace(ENTITY, meta=source)
    source["nested"][0]["a"] = 2
    assert entity.meta["nested"][0]["a"] == 1
    with pytest.raises(TypeError):
        entity.meta["nested"][0]["a"] = 3


@pytest.mark.parametrize("value", [False, 0, -1, 1., "1", None])
def test_positive_budgets(value):
    for f in fields(TASK):
        if f.name.endswith("_ms") or f.name == "max_interact_attempts":
            with pytest.raises(ValueError):
                replace(TASK, **{f.name: value})
    with pytest.raises(ValueError):
        replace(TAP, hold_ms=value)


@pytest.mark.parametrize("changes", [
    {"instruction": ""}, {"instruction_id": ""}, {"task_id": ""}, {"eof_policy": "other"},
    {"allowed_keys": ()}, {"allowed_keys": TASK.allowed_keys + ("",)},
    {"allowed_keys": TASK.allowed_keys + ("A",)}, {"mutex_key_groups": (("A",),)},
    {"mutex_key_groups": (("A", "A"),)}, {"mutex_key_groups": (("A", "Y"),)},
    {"mutex_key_groups": ("AD",)}, {"meta": {1: "no"}}, {"meta": {"x": float("inf")}},
])
def test_invalid_task(changes):
    with pytest.raises(ValueError):
        replace(TASK, **changes)


def test_authorization_and_out_of_order_completion():
    assert TOKEN.is_authorized(1, 2, 6)
    assert not TOKEN.is_authorized(1, 2, 7)
    assert not TOKEN.is_newer_than(TOKEN)
    newer = replace(TOKEN, decision_id=4)
    assert newer.is_newer_than(TOKEN) and not TOKEN.is_newer_than(newer)
    assert replace(newer, policy_generation=7).is_newer_than(TOKEN)
    # Bumping policy_generation permits resetting decision_id to 0.
    assert replace(TOKEN, policy_generation=7, decision_id=0).is_newer_than(TOKEN)
    for changes in ({"session_id": 2}, {"guard_epoch": 3}, {"policy_generation": 5}):
        assert not replace(newer, **changes).is_newer_than(TOKEN)
    for f in fields(TOKEN):
        for value in (-1, False, 1.5):
            with pytest.raises(ValueError):
                replace(TOKEN, **{f.name: value})


@pytest.mark.parametrize("value", [-.01, 1.01, float("nan"), float("inf"), True, "0"])
def test_unit_values(value):
    for name in ("center_x", "center_y", "confidence"):
        with pytest.raises(ValueError):
            replace(ENTITY, **{name: value})
    with pytest.raises(ValueError):
        replace(OUTPUT, confidence=value)


@pytest.mark.parametrize("bbox", [(1, 0, 0, 1), (0, 1, 1, 0), (0, 1), (0, 0, 1, 2)])
def test_bbox(bbox):
    with pytest.raises(ValueError):
        replace(ENTITY, bbox=bbox)


def test_scene_entrance():
    failed = SceneObservation(0, 0, "live", "failed", "error", (), False, (), {})
    for changes in ({"perception_error": None}, {"perception_error": ""}, {"entities": (ENTITY,)},
                    {"prompts": ("use",)}, {"signals": {"x": False}}, {"interact_prompt_visible": True}):
        with pytest.raises(ValueError):
            replace(failed, **changes)
    for changes in ({"perception_error": "error"}, {"interact_prompt_visible": 1},
                    {"entities": ({},)}, {"source": "other"}, {"frame_id": True}):
        with pytest.raises(ValueError):
            replace(OBS, **changes)


@pytest.mark.parametrize("keys,tap", [
    (("Y",), TAP), ((), replace(TAP, key="Y", release_held_first=True)),
    (("A", "D"), TAP), (("X",), TAP), (("A",), replace(TAP, key="D")),
])
def test_task_key_constraints(keys, tap):
    action = replace(ACTION, hold_keys=keys, taps=(tap,))
    with pytest.raises(ValueError):
        validate_action_against_task(action, TASK)
    with pytest.raises(ValueError):
        validate_chunk_against_task(replace(CHUNK, steps=(action,)), TASK)


def test_sequential_taps_and_release():
    taps = (replace(TAP, key="D", release_held_first=True), TAP)
    validate_action_against_task(replace(ACTION, taps=(taps[0],)), TASK)
    validate_chunk_against_task(CHUNK, TASK)
    validate_action_against_task(replace(ACTION, taps=(TAP, KeyTapSpec("X", 10, "x"))), TASK)


@pytest.mark.parametrize("changes", [
    {"steps": ()}, {"max_commit_steps": 0}, {"max_commit_steps": True}, {"max_commit_steps": -1},
    {"steps": (ACTION, ACTION)}, {"steps": (ACTION, replace(ACTION, action_id="other"))},
    {"steps": (replace(ACTION, action_id="s1", valid_until_ms=100),
               replace(ACTION, action_id="s2", taps=(), valid_until_ms=80))},
    {"valid_until_ms": 109}, {"source_captured_at_ms": 110}, {"steps": ("bad",)},
])
def test_chunk_constraints(changes):
    with pytest.raises(ValueError):
        replace(CHUNK, **changes)


def test_policy_boundary():
    with pytest.raises(TypeError):
        PolicyOutput(None, outcome_status="SUCCESS")
    with pytest.raises(ValueError):
        PolicyOutput.from_dict(OUTPUT.to_dict() | {"outcome_status": "SUCCESS"})
    for reason in ("SUCCESS", "success", "VERIFIED_SUCCESS", " verified_success "):
        with pytest.raises(ValueError):
            PolicyOutput(None, True, reason)
    with pytest.raises(ValueError):
        PolicyOutput(None, meta={"verifier_result": "VERIFIED_SUCCESS"})
    with pytest.raises(ValueError):
        replace(INPUT, progress_snapshot={"ground_truth": True})
    assert PolicyOutput(None, True, "done").stop_requested

    # Pure image-only VLA PolicyInput (no structured observation required).
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    f1 = FramePacket(1, 10, Source.LIVE, img)
    f2 = FramePacket(2, 20, Source.LIVE, img)
    vla_in = PolicyInput(TASK, "Enter", ({"frame_id": 1}, {"frame_id": 2}),
                         observation=None, progress_snapshot={"attempts": 0}, frames=(f1, f2))
    assert vla_in.observation is None and len(vla_in.frames) == 2
    with pytest.raises(ValueError):
        PolicyInput(TASK, "Enter", (), observation=None, frames=())
    with pytest.raises(ValueError):
        PolicyInput(TASK, "Enter", (), observation=None, frames=(f2, f1))

    # Independent VerificationInput accepts raw FramePacket, observation, or both.
    v_frame = VerificationInput(TASK, 20, frame=f2, context={"waiting_confirm": True})
    assert v_frame.frame is f2 and v_frame.observation is None
    with pytest.raises(ValueError):
        VerificationInput(TASK, 20)


def test_verification_and_logs():
    for changes in ({"verified_at_ms": None}, {"verified_frame_id": None}, {"evidence": {}},
                    {"status": "SUCCESS"}):
        with pytest.raises(ValueError):
            replace(RESULT, **changes)
    for changes in ({"verifier_result": None}, {"outcome_status": "RUNNING"},
                    {"verifier_result": replace(RESULT, status="PENDING")}, {"duration_ms": -1}):
        with pytest.raises(ValueError):
            replace(SUMMARY, **changes)
    for changes in ({"source_frame_ids": ()}, {"source_capture_times": (0, 31)},
                    {"inference_end_ms": 9}, {"rejection_reason": "stale"},
                    {"proposed_action": None},
                    {"outcome_status": "SUCCESS", "reason": "entered"}, {"held_keys": ("A", "A")}):
        with pytest.raises(ValueError):
            replace(TICK, **changes)



def test_validate_entire_horizon_even_beyond_commit_cap():
    steps = tuple(ActionSpec(("A",), (), str(i), 110) for i in range(4))
    chunk = replace(CHUNK, steps=steps)
    assert chunk.max_commit_steps == 2
    validate_chunk_against_task(chunk, TASK)
    invalid = replace(steps[-1], hold_keys=("D", "A"))
    with pytest.raises(ValueError):
        validate_chunk_against_task(replace(chunk, steps=steps[:-1] + (invalid,)), TASK)


@pytest.mark.parametrize("changes", [
    {"hold_keys": ("A", "A")}, {"hold_keys": "A"}, {"taps": (None,)},
    {"taps": (TAP, KeyTapSpec("E", 20, "tap2"))},
    {"hold_keys": ("E",), "taps": (TAP,)},
    {"action_id": "tap"}, {"action_id": ""}, {"valid_until_ms": False},
])
def test_invalid_action(changes):
    with pytest.raises(ValueError):
        replace(ACTION, **changes)


def test_hold_and_tap_same_key_allowed_when_release_held_first():
    action = replace(ACTION, hold_keys=("E",), taps=(replace(TAP, release_held_first=True),))
    validate_action_against_task(action, TASK)


def test_native_success_and_legacy_provenance():
    success = replace(TICK, clock_ms=100, outcome_status="SUCCESS", reason="entered",
                      verifier_result=RESULT, verifier_evidence=RESULT.evidence)
    assert TickLogRecordV2.from_json(success.to_json()) == success
    with pytest.raises(ValueError):
        TickLogRecordV2.from_dict(success.to_dict() | {
            "legacy_fields": {}, "verifier_result": None, "reason": "DOOR_OPENED",
        })
    with pytest.raises(ValueError):
        replace(SUMMARY, legacy_v1=True)
    with pytest.raises(ValueError):
        replace(TICK, inference_end_ms=31)
    with pytest.raises(ValueError):
        replace(TAP, release_held_first=1)

