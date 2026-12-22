"""Screenshot contracts, pixel scoring and Stage 1 acceptance through vision."""

from dataclasses import asdict, replace
from functools import partial
import json
from pathlib import Path

import numpy as np
import pytest

from yukivla.contracts import (
    Color, DoorDetection, FramePacket, Observation, ReplayEvent, Stage2Annotation, TaskConfig,
)
from yukivla.replay import read_events
from yukivla.scene_synth import render_scene, write_scene
from yukivla.scheduler import Scheduler
from yukivla.stage2 import (
    FrameSource, evaluate, main, replay_events, run_replay, score_annotations,
)
from yukivla.vision import perceive

from conftest import assert_clean, keys
import test_acceptance as acceptance


SAMPLE = Path(__file__).resolve().parents[1] / "replays/stage2_sample"
ANNOTATIONS = SAMPLE / "annotations.json"


def annotation_data():
    return {
        "frame_id": 1, "captured_at_ms": 0, "image_path": "frames/001.png",
        "doors": [{"color": "blue", "center_x": 0.45}],
        "interact_prompt_visible": False, "opened_doors": ["red"],
    }


def packet(image, frame_id=1, captured_at_ms=0, source="replay"):
    return FramePacket(frame_id, captured_at_ms, source, image)


def save_annotations(path, annotations):
    path.write_text(json.dumps([asdict(item) for item in annotations]), encoding="utf-8")
    return FrameSource(path)


def save_timeline(path, events):
    path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    return path


@pytest.mark.parametrize("image", [
    None, [], np.empty((0, 3, 3), dtype=np.uint8),
    np.zeros((3, 0, 3), dtype=np.uint8), np.zeros((3, 3), dtype=np.uint8),
    np.zeros((3, 3, 4), dtype=np.uint8), np.zeros((3, 3, 3), dtype=np.float32),
    np.zeros((1, 3, 3, 3), dtype=np.uint8),
])
def test_frame_packet_rejects_invalid_image(image):
    with pytest.raises(ValueError):
        packet(image)


@pytest.mark.parametrize("changes", [
    {"frame_id": -1}, {"frame_id": True}, {"frame_id": 1.0},
    {"captured_at_ms": -1}, {"captured_at_ms": False}, {"captured_at_ms": 0.5},
    {"source": "invalid"},
])
def test_frame_packet_rejects_invalid_identity(changes):
    args = {"frame_id": 1, "captured_at_ms": 0, "source": "replay",
            "image": np.zeros((10, 10, 3), dtype=np.uint8)}
    with pytest.raises(ValueError):
        FramePacket(**(args | changes))


def test_frame_packet_keeps_pixels_and_live_identity():
    image = render_scene({"red": .45})
    frame = packet(image, 7, 42, "live")
    assert frame.image is image
    result = perceive(frame)
    assert (result.frame_id, result.captured_at_ms, result.source) == (7, 42, "live")
    assert result.target_x(Color.RED) == .45


def test_stage2_annotation_roundtrip():
    data = annotation_data()
    annotation = Stage2Annotation.from_json(json.dumps(data))
    assert json.loads(json.dumps(asdict(annotation))) == data


@pytest.mark.parametrize("missing", tuple(annotation_data()))
def test_stage2_annotation_missing_field(missing):
    data = annotation_data()
    del data[missing]
    with pytest.raises(ValueError):
        Stage2Annotation.from_dict(data)


@pytest.mark.parametrize("changes", [
    {"extra": 1}, {"frame_id": -1}, {"frame_id": True}, {"frame_id": 1.0},
    {"captured_at_ms": -1}, {"captured_at_ms": "0"},
    {"image_path": ""}, {"image_path": "/tmp/frame.png"},
    {"image_path": "C:/frame.png"}, {"image_path": None}, {"image_path": " "},
    {"doors": None}, {"doors": {}}, {"doors": [{"color": "blue"}]},
    {"doors": [{"color": "blue", "center_x": 0.4, "bbox": None}]},
    {"doors": [{"color": "blue", "center_x": -0.1}]},
    {"doors": [{"color": "blue", "center_x": 1.1}]},
    {"doors": [{"color": "green", "center_x": 0.5}]},
    {"doors": [{"color": "blue", "center_x": True}]},
    {"doors": [{"color": "blue", "center_x": float("nan")}]},
    {"doors": [{"color": "blue", "center_x": 0.4}, {"color": "blue", "center_x": 0.6}]},
    {"interact_prompt_visible": 1}, {"interact_prompt_visible": "false"},
    {"opened_doors": "red"}, {"opened_doors": ["green"]},
    {"opened_doors": ["red", "red"]},
])
def test_stage2_annotation_invalid_value(changes):
    with pytest.raises(ValueError):
        Stage2Annotation.from_dict(annotation_data() | changes)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_stage2_annotation_rejects_nonfinite_json(value):
    text = json.dumps(annotation_data()).replace("0.45", value)
    with pytest.raises(ValueError):
        Stage2Annotation.from_json(text)


def test_stage2_annotation_rejects_duplicate_json_key():
    text = json.dumps(annotation_data()).replace('"frame_id": 1', '"frame_id": 1, "frame_id": 2')
    with pytest.raises(ValueError):
        Stage2Annotation.from_json(text)


def test_stage2_annotation_sequence():
    first = Stage2Annotation.from_dict(annotation_data())
    second = replace(first, frame_id=2, captured_at_ms=100)
    third = replace(second, frame_id=3)
    assert Stage2Annotation.validate_sequence([first, second, third]) == (first, second, third)
    with pytest.raises(ValueError, match="duplicate frame_id"):
        Stage2Annotation.validate_sequence([first, replace(first, captured_at_ms=100)])
    with pytest.raises(ValueError, match="regression"):
        Stage2Annotation.validate_sequence([second, first])


def test_fixed_sample_score():
    source = FrameSource(ANNOTATIONS)
    report = evaluate(source)
    assert report.passed
    assert report.frame_count == 18
    assert report.matched_door_count == 28
    assert report.door_color_match_rate == 1
    assert report.max_abs_error <= .02
    assert report.mean_abs_error <= .02
    assert report.prompt_match_rate == 1
    assert report.opened_doors_match_rate == 1
    assert report.failed_frame_count == 0


def test_scoring_penalizes_missing_extra_duplicate_and_failed():
    truths = [
        Stage2Annotation.from_dict(annotation_data() | {"frame_id": i})
        for i in range(1, 6)
    ]
    truths[-1] = replace(truths[-1], doors=(), opened_doors=())
    predictions = [
        Observation(1, 0, "replay", "ok", None, [], False, ["red"]),
        Observation(2, 0, "replay", "ok", None,
                    [DoorDetection("blue", .46), DoorDetection("red", .2)], False, ["red"]),
        Observation(3, 0, "replay", "ok", None,
                    [DoorDetection("blue", .45), DoorDetection("blue", .46)], False, ["red"]),
        Observation(4, 0, "replay", "ok", None, [DoorDetection("blue", .48)], True, ["blue"]),
        Observation(5, 0, "replay", "failed", "BAD_IMAGE", [], False, []),
    ]
    report = score_annotations(truths, predictions)
    assert not report.passed
    assert report.failed_frame_count == 2
    assert report.matched_door_count == 2
    assert report.door_color_match_rate == 1 / 5
    assert report.prompt_match_rate == 2 / 5
    assert report.opened_doors_match_rate == 2 / 5
    assert report.max_abs_error == pytest.approx(.03)
    assert report.mean_abs_error == pytest.approx(.02)


def test_scoring_rejects_missing_or_misaligned_predictions():
    truth = Stage2Annotation.from_dict(annotation_data())
    prediction = perceive(packet(render_scene({"blue": .45})))
    with pytest.raises(ValueError):
        score_annotations([truth], [])
    with pytest.raises(ValueError, match="identity"):
        score_annotations([truth], [replace(prediction, captured_at_ms=1)])
    with pytest.raises(ValueError):
        score_annotations([], [])


@pytest.mark.parametrize("color", list(Color))
@pytest.mark.parametrize("center", [0, .137, .30, .4475, .45, .50, .55, .5525, .70, .863, 1])
def test_visual_coordinates(color, center):
    result = perceive(packet(render_scene({color: center}, fragmented=[color])))
    assert result.perception_status == "ok"
    assert len(result.doors) == 1
    assert result.doors[0].color == color
    assert abs(result.doors[0].center_x - center) <= .01
    if center in (.30, .4475, .45, .50, .55, .5525, .70):
        assert result.doors[0].center_x == center


def test_visual_state_replaced_on_every_frame():
    first = perceive(packet(render_scene({"red": .2, "blue": .8}, prompt=True,
                                        opened=["red", "blue"])))
    assert len(first.doors) == 2 and first.interact_prompt_visible
    assert set(first.opened_doors) == set(Color)
    second = perceive(packet(render_scene({"blue": .8}, occluded=["blue"]), 2, 100))
    assert second.perception_status == "ok"
    assert second.doors == second.opened_doors == ()
    assert not second.interact_prompt_visible
    third = perceive(packet(np.zeros((220, 400, 3), dtype=np.uint8), 3, 200))
    assert third.perception_status == "ok"
    assert third.doors == third.opened_doors == ()
    assert not third.interact_prompt_visible


def test_valid_tiny_blank_image():
    result = perceive(packet(np.zeros((1, 1, 3), dtype=np.uint8)))
    assert result.perception_status == "ok"
    assert result.doors == result.opened_doors == ()


def test_vision_is_target_independent_and_handles_same_x():
    frame = packet(render_scene({"red": .5, "blue": .5}, prompt=True))
    first = perceive(frame)
    assert first.target_x(Color.RED) == first.target_x(Color.BLUE) == .5
    for color in Color:
        scheduler = Scheduler(TaskConfig(target_color=color))
        scheduler.run([ReplayEvent(0, "observation", observation=perceive(frame))])
        assert scheduler.board.observation == first
        assert perceive(frame) == first


def test_invalid_image_after_capture_fails():
    frame = packet(np.zeros((4, 4, 3), dtype=np.uint8))
    frame.image.resize((0, 4, 3), refcheck=False)
    result = perceive(frame)
    assert result.perception_status == "failed" and result.perception_error
    assert result.doors == result.opened_doors == ()
    assert not result.interact_prompt_visible


@pytest.mark.parametrize("content", [b"", b"not a PNG", None])
def test_corrupt_or_missing_image_returns_failed(tmp_path, content):
    truth = Stage2Annotation.from_dict(annotation_data())
    path = tmp_path / truth.image_path
    path.parent.mkdir()
    if content is not None:
        path.write_bytes(content)
    source = save_annotations(tmp_path / "annotations.json", [truth])
    result = source.observe(1)
    assert result.perception_status == "failed" and result.perception_error
    assert result.doors == result.opened_doors == ()
    assert not result.interact_prompt_visible
    assert not evaluate(source).passed


def test_corrupt_frame_releases_keys_and_replay_recovers(tmp_path):
    first = write_scene(tmp_path, "first.png", 1, 0, {"blue": .8})
    corrupted = replace(first, frame_id=2, captured_at_ms=100, image_path="broken.png")
    (tmp_path / "broken.png").write_bytes(b"broken")
    third = write_scene(tmp_path, "third.png", 3, 200, {"blue": .2})
    source = save_annotations(tmp_path / "annotations.json", [first, corrupted, third])
    timeline = save_timeline(tmp_path / "timeline.jsonl", [
        {"at_ms": 0, "event_type": "frame", "frame_id": 1},
        {"at_ms": 100, "event_type": "frame", "frame_id": 2},
        {"at_ms": 200, "event_type": "frame", "frame_id": 3},
        {"at_ms": 300, "event_type": "control", "action": "cancel"},
    ])
    result = run_replay(source, timeline=timeline)
    assert_clean(result, "USER_CANCELLED")
    assert keys(result) == [(0, "D", "KEY_DOWN", True), (100, "D", "KEY_UP", True),
                            (200, "A", "KEY_DOWN", True), (300, "A", "KEY_UP", True)]
    assert result.records[1].phase == "PAUSED_PERCEPTION_FAILED"
    assert result.records[1].warnings[0].startswith("IMAGE_READ_FAILED")


def test_annotation_truth_cannot_change_perception(tmp_path):
    truth = write_scene(tmp_path, "scene.png", 12, 120, {"blue": .7}, prompt=True)
    source = save_annotations(tmp_path / "annotations.json", [truth])
    prediction = source.observe(12)
    # Lie about every feature and rename the exact same pixels.
    (tmp_path / "scene.png").rename(tmp_path / "red_open.png")
    false_truth = replace(truth, image_path="red_open.png", doors=(),
                          interact_prompt_visible=False, opened_doors=(Color.RED,))
    changed = save_annotations(tmp_path / "annotations.json", [false_truth])
    assert changed.observe(12) == prediction
    assert not evaluate(changed).passed


def test_T01_fixed_sample_replay_and_determinism(replay):
    source = FrameSource(ANNOTATIONS)
    first = run_replay(source, timeline=SAMPLE / "t01.jsonl")
    second = run_replay(source, timeline=SAMPLE / "t01.jsonl")
    expected = replay(read_events(SAMPLE.parent / "t01_success.jsonl"), "DOOR_OPENED")
    assert_clean(first, "DOOR_OPENED")
    assert_clean(second, "DOOR_OPENED")
    assert first.records == second.records == expected.records
    assert first.summary == second.summary == expected.summary
    assert first.key_events == second.key_events == expected.key_events
    assert run_replay(source).summary == first.summary


@pytest.mark.parametrize("target", list(Color))
@pytest.mark.parametrize("red_left", [True, False])
def test_T02_fixed_layouts(target, red_left):
    source = FrameSource(ANNOTATIONS)
    timeline = SAMPLE / ("red_left.jsonl" if red_left else "red_right.jsonl")
    result = run_replay(source, timeline=timeline, goal=TaskConfig(target_color=target))
    repeated = run_replay(source, timeline=timeline, goal=TaskConfig(target_color=target))
    assert_clean(result, "USER_CANCELLED")
    assert_clean(repeated, "USER_CANCELLED")
    assert result.records == repeated.records
    assert result.summary == repeated.summary
    assert result.key_events == repeated.key_events
    key = "A" if (target == Color.RED) == red_left else "D"
    start = 600 if red_left else 700
    assert keys(result) == [(start, key, "KEY_DOWN", True), (start + 100, key, "KEY_UP", True)]


# Reuse the independently accepted Stage 1 timelines and assertions. The
# reference replay supplies expected logs; the visual replay only receives PNGs,
# frame IDs and arrivals, including duplicates of the original capture.
@pytest.fixture
def visual_replay(tmp_path, replay):
    def run(events, reason, *, occlude_missing=False, **kwargs):
        events = list(events)
        expected = replay(events, reason, **kwargs)
        annotations = {}
        timeline = []
        for event in events:
            row = {"at_ms": event.at_ms, "event_type": event.event_type}
            if event.observation is not None:
                obs = event.observation
                row.update(event_type="frame", frame_id=obs.frame_id)
                if obs.frame_id not in annotations:
                    doors = {door.color: door.center_x for door in obs.doors}
                    # In T03 the missing door is physically covered by an occluder.
                    occluded = ()
                    if occlude_missing and not doors:
                        doors, occluded = {Color.BLUE: .2}, (Color.BLUE,)
                    annotations[obs.frame_id] = write_scene(
                        tmp_path, f"frames/{obs.frame_id}.png", obs.frame_id,
                        obs.captured_at_ms, doors, prompt=obs.interact_prompt_visible,
                        opened=obs.opened_doors, occluded=occluded)
            elif event.action is not None:
                row["action"] = event.action
                if event.fault_point is not None:
                    row["fault_point"] = event.fault_point
            timeline.append(row)
        source = save_annotations(tmp_path / "annotations.json",
                                  sorted(annotations.values(), key=lambda item: item.captured_at_ms))
        arrivals = save_timeline(tmp_path / "timeline.jsonl", timeline)
        goal = replace(TaskConfig(), **kwargs)
        first = run_replay(source, timeline=arrivals, goal=goal)
        second = run_replay(source, timeline=arrivals, goal=goal)
        assert_clean(first, reason)
        assert_clean(second, reason)
        assert first.key_events == second.key_events == expected.key_events
        assert first.records == second.records == expected.records
        assert first.summary == second.summary == expected.summary
        return first
    return run


@pytest.mark.parametrize("case", [
    acceptance.test_T04_target_lost_elapsed,
    acceptance.test_T05_two_attempts_and_timeout,
    acceptance.test_T06_retry_rechecks_position_and_prompt,
    acceptance.test_T07_duplicates_do_not_refresh_frame_age,
    acceptance.test_T09_other_color_is_not_confirmation,
    acceptance.test_T10_no_prompt_until_total_timeout,
    acceptance.test_T11a_historical_open_signal_and_out_of_order_frame,
    acceptance.test_T12a_disappeared_door_late_confirmation,
    acceptance.test_T12b_confirmation_at_exact_deadline,
    acceptance.test_T12c_late_arrival_with_earlier_capture,
    acceptance.test_T12d_stale_does_not_freeze_confirm_deadline,
    acceptance.test_T12e_frame_captured_at_release_is_not_confirmation,
    acceptance.test_T14_inclusive_alignment_and_release_before_press,
    acceptance.test_T15a_retry_requires_new_frame_and_prompt,
    acceptance.test_T15b_deadline_candidate_consumed_before_retry,
    acceptance.test_T16_duplicate_trigger_frame_only_one_tap,
], ids=lambda case: case.__name__.removeprefix("test_"))
def test_visual_acceptance(case, visual_replay):
    case(visual_replay)


def test_T03_visual_occlusion(visual_replay):
    acceptance.test_T03_occlusion_and_reappearance(partial(visual_replay, occlude_missing=True))


@pytest.mark.parametrize("target", list(Color))
@pytest.mark.parametrize("red_left", [True, False])
def test_T02_visual_original_timeline(visual_replay, target, red_left):
    acceptance.test_T02_all_color_and_side_combinations(visual_replay, target, red_left)


@pytest.mark.parametrize("action,reason,status", [
    ("cancel", "USER_CANCELLED", "CANCELLED"),
    ("focus_lost", "WINDOW_FOCUS_LOST", "FAILED"),
    ("emergency_stop", "EMERGENCY_STOP", "CANCELLED"),
])
def test_visual_control_exits(visual_replay, action, reason, status):
    acceptance.test_T08_control_exits(visual_replay, action, reason, status)


@pytest.mark.parametrize("x", [None, .3, .5, .8])
def test_T11b_visual_open_priority(visual_replay, x):
    acceptance.test_T11b_preexisting_open_signal_priority(visual_replay, x)


def test_timeline_rejects_observation_bypass(tmp_path):
    timeline = save_timeline(tmp_path / "timeline.jsonl", [
        {"at_ms": 0, "event_type": "observation", "observation": {}},
    ])
    with pytest.raises(ValueError, match="expected frame"):
        list(replay_events(FrameSource(ANNOTATIONS), timeline))


def test_cli_eval_and_replay(capsys):
    assert main(["eval", str(ANNOTATIONS)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["passed"]
    assert main(["replay", str(ANNOTATIONS), "--timeline", str(SAMPLE / "t01.jsonl"),
                 "--config", str(SAMPLE / "task_blue.json")]) == 0
    *records, summary = map(json.loads, capsys.readouterr().out.splitlines())
    assert summary["reason"] == "DOOR_OPENED"
    assert summary["residual_keys"] == records[-1]["held_keys"] == []
