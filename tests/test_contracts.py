"""Strict input contracts, including values Python's JSON parser normally accepts."""
from dataclasses import replace
import math

import pytest

from yukivla.contracts import (
    DoorDetection, Observation, ReplayEvent, TaskConfig, TaskOutcome, TerminalSignal,
    dump_json, load_json,
)
from yukivla.replay import read_events

from conftest import observation as obs


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_json_and_jsonl_reject_nonfinite_values(tmp_path, value):
    with pytest.raises(ValueError, match="nonfinite"):
        load_json('{"center_x":' + value + '}')
    path = tmp_path / "invalid.jsonl"
    path.write_text('{"at_ms":0,"event_type":"clock_tick","meta":' + value + '}\n')
    with pytest.raises(ValueError, match=r"invalid.jsonl:1: nonfinite"):
        list(read_events(path))


@pytest.mark.parametrize("field", [
    "obs_stale_timeout_ms", "target_lost_timeout_ms", "confirm_timeout_ms",
    "max_interact_attempts", "total_timeout_ms", "interact_tap_hold_ms",
])
@pytest.mark.parametrize("value", [0, -1, 1.0, True, "1"])
def test_positive_integer_config_constraints(field, value):
    with pytest.raises(ValueError):
        replace(TaskConfig(), **{field: value})


@pytest.mark.parametrize("changes", [
    {"target_color": "green"}, {"target_color": None}, {"eof_policy": "invalid"},
    {"move_left_key": ""}, {"move_right_key": 1}, {"interact_key": None},
    {"move_left_key": "D"}, {"interact_key": "A"}, {"move_right_key": "E"},
    {"align_min": -0.1}, {"align_max": 1.1}, {"align_min": 0.7},
    {"align_min": math.nan}, {"align_max": math.inf}, {"align_min": False},
    {"align_max": "0.55"},
])
def test_other_config_constraints(changes):
    with pytest.raises(ValueError):
        replace(TaskConfig(), **changes)


def test_config_json_requires_all_fields_and_allows_closed_interval():
    config = TaskConfig(align_min=0, align_max=1)
    data = load_json(dump_json(config))
    assert TaskConfig.from_dict(data) == config
    assert TaskConfig(align_min=0.5, align_max=0.5).align_min == 0.5
    with pytest.raises(ValueError):
        TaskConfig.from_dict({})
    with pytest.raises(ValueError):
        TaskConfig.from_dict({**data, "unexpected": True})


@pytest.mark.parametrize("coordinate", [math.nan, math.inf, -math.inf, -0.01, 1.01])
def test_observation_invalid_coordinate_precedes_duplicate_color(coordinate):
    doors = [DoorDetection("blue", 0.5, confidence=1),
             DoorDetection("blue", coordinate, confidence=0)]
    result = obs(0, doors=doors, opened=["blue"]).observation
    assert result.perception_status == "failed"
    assert result.perception_error == "INVALID_COORDINATE"
    assert not result.doors and not result.opened_doors
    assert result.interact_prompt_visible is False


@pytest.mark.parametrize("count", [2, 3])
def test_duplicate_color_never_chooses_detection_by_optional_fields(count):
    doors = [DoorDetection("blue", 0.5, bbox=(0, 0, 0.5, 0.5), confidence=1)]
    doors += [DoorDetection("blue", 0.8, confidence=0)] * (count - 1)
    result = obs(0, doors=doors).observation
    assert result.perception_error == "DUPLICATE_DOOR_COLOR"
    assert not result.doors
    assert not result.opened_doors and not result.interact_prompt_visible


def test_failed_observation_preserves_error_and_normalizes_dirty_fields():
    result = obs(0, error="MODEL_ERROR", opened=["blue", "blue"]).observation
    assert result.perception_error == "MODEL_ERROR"
    assert result.doors == result.opened_doors == ()
    assert not result.interact_prompt_visible


@pytest.mark.parametrize("changes", [
    {"frame_id": -1}, {"frame_id": True}, {"captured_at_ms": 1.0},
    {"source": "file"}, {"perception_status": "unknown"}, {"perception_error": "error"},
    {"interact_prompt_visible": 1}, {"opened_doors": ["red", "red"]},
    {"opened_doors": ["green"]}, {"meta": []},
])
def test_invalid_observation_fields(changes):
    with pytest.raises(ValueError):
        replace(obs(0).observation, **changes)


@pytest.mark.parametrize("changes", [
    {"color": "yellow"}, {"center_x": "0.5"}, {"center_x": True},
    {"bbox": [0, 1, 0]}, {"bbox": [0, 0, 1, math.nan]}, {"bbox": [0.9, 0, 0.1, 1]},
    {"confidence": 1.1}, {"confidence": math.nan}, {"meta": "value"},
])
def test_invalid_detection_fields(changes):
    with pytest.raises(ValueError):
        replace(DoorDetection("blue", 0.5), **changes)


def test_valid_detection_and_observation_json_round_trip():
    original = obs(0, doors=[
        DoorDetection("red", 0, bbox=(0, 0, 1, 1), confidence=0, meta={"other": 3}),
        DoorDetection("blue", 1),
    ], opened=["red"]).observation
    data = load_json(dump_json(original))
    assert Observation.from_dict(data) == original
    assert original.target_x("red") == 0
    assert original.target_x("blue") == 1
    with pytest.raises(ValueError):
        replace(original, perception_status="failed", perception_error="")


@pytest.mark.parametrize("data", [
    {"at_ms": -1, "event_type": "clock_tick"},
    {"at_ms": False, "event_type": "clock_tick"},
    {"at_ms": 0, "event_type": "unknown"},
    {"at_ms": 0, "event_type": "clock_tick", "action": None},
    {"at_ms": 0, "event_type": "control", "action": "bad"},
    {"at_ms": 0, "event_type": "control", "action": "cancel", "fault_point": "on_press"},
    {"at_ms": 0, "event_type": "control", "action": "inject_executor_fault"},
    {"at_ms": 0, "event_type": "control", "action": "inject_executor_fault", "fault_point": "bad"},
])
def test_replay_event_schema(data):
    with pytest.raises(ValueError):
        ReplayEvent.from_dict(data)


def test_replay_observation_requires_replay_source():
    with pytest.raises(ValueError):
        ReplayEvent(0, "observation", observation=replace(obs(0).observation, source="live"))


@pytest.mark.parametrize("status,reason", [
    ("RUNNING", "TOTAL_TIMEOUT"), ("SUCCESS", None), ("FAILED", "DOOR_OPENED"),
    ("CANCELLED", "TOTAL_TIMEOUT"), ("FAILED", "USER_CANCELLED"),
])
def test_outcome_reason_constraints(status, reason):
    with pytest.raises(ValueError):
        TaskOutcome(status, reason)


def test_terminal_signal_is_restricted_to_tree_reasons():
    assert TerminalSignal("SUCCESS", "DOOR_OPENED").reason == "DOOR_OPENED"
    assert TerminalSignal("FAILED", "TARGET_LOST_TIMEOUT").reason == "TARGET_LOST_TIMEOUT"
    with pytest.raises(ValueError):
        TerminalSignal("FAILED", "TOTAL_TIMEOUT")


def test_generated_model_validation(replay):
    from yukivla.contracts import KeyEvent, TaskProgress
    from conftest import control

    result = replay([obs(0, 0.8), control(100)], "USER_CANCELLED")
    good = KeyEvent(0, "D", "KEY_DOWN", True)
    assert load_json(dump_json(good)) == {"at_ms": 0, "key": "D", "type": "KEY_DOWN", "ok": True}
    for change in ({"at_ms": -1}, {"key": ""}, {"type": "invalid"}, {"ok": 1}):
        with pytest.raises(ValueError):
            replace(good, **change)
    for change in ({"interact_attempts": -1}, {"last_processed_frame_id": False},
                   {"waiting_confirm": 1}, {"phase": "invalid"}):
        with pytest.raises(ValueError):
            replace(TaskProgress(), **change)
    for change in ({"branch": 7}, {"target_x": math.nan}, {"guard_epoch": -1},
                   {"frame_age_ms": -1}, {"key_events": [None]}, {"warnings": [1]}):
        with pytest.raises(ValueError):
            replace(result.records[0], **change)
    with pytest.raises(ValueError):
        replace(result.summary, residual_keys=[1])
    with pytest.raises(ValueError):
        replace(result.summary, outcome_status="RUNNING", reason=None)


def test_cli_outputs_contract_records_and_summary(capsys):
    from pathlib import Path
    from yukivla.replay import main

    path = Path(__file__).resolve().parents[1] / "replays/t01_success.jsonl"
    assert main([str(path), "--task-id", "cli-demo"]) == 0
    output = capsys.readouterr()
    assert not output.err
    *records, summary = [load_json(line) for line in output.out.splitlines()]
    assert len(records) == 7
    assert records[0]["task_id"] == "cli-demo"
    assert records[-1]["held_keys"] == []
    assert summary == {
        "task_id": "cli-demo", "session_id": 1, "duration_ms": 500,
        "interact_attempts": 1, "aborted_tap_count": 0,
        "outcome_status": "SUCCESS", "reason": "DOOR_OPENED", "residual_keys": [],
    }
