from dataclasses import replace
from pathlib import Path

import cv2
import pytest

from yukivla.compat_v1 import (
    action_spec_to_intent, intent_to_action_spec, observation_to_v1, observation_to_v2,
    run_summary_to_v1, run_summary_to_v2, task_config_to_v2, task_spec_to_v1,
    tick_record_to_v1, tick_record_to_v2,
)
from yukivla.contracts import (
    ActionIntent, DoorDetection, FramePacket, Observation, TaskConfig, dump_json,
)
from yukivla.contracts_v2 import RunSummaryV2, TickLogRecordV2
from yukivla.hk_elderbug import ElderbugPerceptor, default_hk_elderbug_config
from yukivla.replay import read_events
from yukivla.scheduler import Scheduler


REPLAYS = Path(__file__).resolve().parents[1] / "replays"


def round_trip(value):
    return type(value).from_json(value.to_json())


@pytest.mark.parametrize("config", [
    TaskConfig(), default_hk_elderbug_config(),
    TaskConfig(target_color="red", eof_policy="advance_to_timeout", align_min=0,
               align_max=1, max_interact_attempts=5, interact_tap_hold_ms=17),
])
def test_config_and_intents(config):
    spec = task_config_to_v2(config, task_id="test", instruction="Interact")
    assert spec.allowed_keys == (config.move_left_key, config.move_right_key, config.interact_key)
    assert spec.mutex_key_groups == (spec.allowed_keys[:2],)
    assert spec.instruction == "Interact"
    assert task_spec_to_v1(round_trip(spec)) == config
    for intent, keys in zip(ActionIntent, [(config.move_left_key,), (config.move_right_key,),
                                          (), ()], strict=True):
        action = intent_to_action_spec(intent, config, action_id="x", valid_until_ms=100)
        assert action.hold_keys == keys
        assert action_spec_to_intent(round_trip(action), config) == intent
        if intent == ActionIntent.INTERACT:
            tap, = action.taps
            assert tap.release_held_first and tap.key == config.interact_key
            assert tap.hold_ms == config.interact_tap_hold_ms
        else:
            assert not action.taps


@pytest.mark.parametrize("changes", [
    {"meta": None}, {"meta": {"legacy_door": {}}}, {"mutex_key_groups": ()},
    {"allowed_keys": ("A", "D", "E", "X")}, {"decision_timeout_ms": 201},
    {"action_timeout_ms": 199}, {"inference_timeout_ms": 20},
])
def test_refuse_lossy_downgrade(changes):
    with pytest.raises(ValueError):
        task_spec_to_v1(replace(task_config_to_v2(TaskConfig()), **changes))


def test_stage_one():
    events = list(read_events(REPLAYS / "t01_success.jsonl"))
    for event in events:
        if event.observation:
            assert observation_to_v1(round_trip(observation_to_v2(event.observation))) == event.observation
    config = TaskConfig()
    runner = Scheduler(config, "test")
    runner.run(events)
    for record in runner.records:
        tick = round_trip(tick_record_to_v2(record, config))
        assert tick_record_to_v1(tick) == record
        assert tick.source_capture_times == (record.clock_ms - record.frame_age_ms,)
        assert tick.verifier_result is None
        if record.action_intent == ActionIntent.INTERACT:
            assert tick.requested_keys == ("E",)
            assert tick.proposed_action.taps[0].release_held_first
        with pytest.raises(ValueError):
            TickLogRecordV2.from_json(dump_json(record))
    summary = round_trip(run_summary_to_v2(runner.summary))
    assert summary.outcome_status == "SUCCESS" and summary.legacy_v1
    assert run_summary_to_v1(summary) == runner.summary
    with pytest.raises(ValueError):
        RunSummaryV2.from_json(dump_json(runner.summary))


def test_elderbug():
    perceptor = ElderbugPerceptor()
    images = sorted((REPLAYS / "hollow_knight_elderbug").glob("*.png"))
    assert len(images) >= 3
    observations = []
    for i, path in enumerate(images):
        obs = perceptor(FramePacket(i, i * 100, "replay", cv2.imread(str(path))))
        assert obs.perception_status == "ok"
        assert observation_to_v1(round_trip(observation_to_v2(obs))) == obs
        observations.append(obs)
    assert any(obs.interact_prompt_visible for obs in observations)
    assert any(obs.opened_doors for obs in observations)


def test_metadata_failure_and_unsupported_scene():
    door = DoorDetection("red", .3, (.2, 0, .4, 1), .8, {"raw": [1, 2]})
    obs = Observation(0, 0, "live", "ok", None, (door,), True, ("red", "blue"), {"n": 1})
    scene = observation_to_v2(obs)
    assert observation_to_v1(round_trip(scene)) == obs
    failed = replace(obs, perception_status="failed", perception_error="camera")
    assert observation_to_v1(round_trip(observation_to_v2(failed))) == failed
    for changes in ({"prompts": ("other",)}, {"signals": {"unknown": True}},
                    {"entities": (replace(scene.entities[0], center_y=.5),)}):
        with pytest.raises(ValueError):
            observation_to_v1(replace(scene, **changes))



def test_import_without_observations():
    config = TaskConfig()
    runner = Scheduler(config, "empty")
    runner.run([])
    assert runner.records
    for record in runner.records:
        tick = round_trip(tick_record_to_v2(record, config, policy_id="old", model_revision="r0"))
        assert tick.source_frame_ids == tick.source_capture_times == ()
        assert tick.policy_id == "old" and tick.model_revision == "r0"
        assert tick_record_to_v1(tick) == record
        with pytest.raises(ValueError):
            replace(tick, decision_id=1)
        with pytest.raises(ValueError):
            replace(tick.legacy_fields, branch=7)
    assert run_summary_to_v1(round_trip(run_summary_to_v2(runner.summary))) == runner.summary

