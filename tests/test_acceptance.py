"""Stage 1 acceptance cases from docs/mvp.md."""
from pathlib import Path

import pytest

from yukivla.contracts import Color, DoorDetection
from yukivla.replay import read_events

from conftest import at, control, down_times, keys, observation as obs, tick


def candidates(start, end):
    return [obs(t) for t in range(start, end + 1, 100)]


def test_T01_success_and_determinism(replay):
    path = Path(__file__).resolve().parents[1] / "replays/t01_success.jsonl"
    first = replay(read_events(path), "DOOR_OPENED")
    second = replay(read_events(path), "DOOR_OPENED")
    assert keys(first) == [(0, "D", "KEY_DOWN", True), (200, "D", "KEY_UP", True),
                           (300, "E", "KEY_DOWN", True), (350, "E", "KEY_UP", True)]
    assert first.summary.duration_ms == 500
    assert first.summary.interact_attempts == 1
    assert [r.branch for r in first.records] == [6, 6, 5, 4, None, 2, 1]
    assert first.key_events == second.key_events
    assert first.records == second.records
    assert first.summary == second.summary


@pytest.mark.parametrize("target", list(Color))
@pytest.mark.parametrize("red_left", [True, False])
def test_T02_all_color_and_side_combinations(replay, target, red_left):
    doors = [DoorDetection("red", 0.2 if red_left else 0.8),
             DoorDetection("blue", 0.8 if red_left else 0.2)]
    result = replay([obs(0, doors=doors), control(100)], "USER_CANCELLED", target_color=target)
    key = "A" if (target == "red") == red_left else "D"
    assert keys(result) == [(0, key, "KEY_DOWN", True), (100, key, "KEY_UP", True)]


def test_T03_occlusion_and_reappearance(replay):
    result = replay([obs(0, 0.2), *[obs(t, None) for t in range(100, 1100, 100)],
                     obs(1100, 0.8), control(1200)], "USER_CANCELLED")
    assert keys(result) == [(0, "A", "KEY_DOWN", True), (100, "A", "KEY_UP", True),
                            (1100, "D", "KEY_DOWN", True), (1200, "D", "KEY_UP", True)]
    assert at(result, 100).phase == "TARGET_LOST_WAIT"
    assert result.board.progress.target_lost_elapsed_ms == 0


def test_T04_target_lost_elapsed(replay):
    result = replay([obs(t, None) for t in range(0, 2100, 100)], "TARGET_LOST_TIMEOUT")
    assert result.summary.duration_ms == 2000
    assert result.board.progress.target_lost_elapsed_ms == 2000
    assert result.records[-1].branch == 3
    assert not result.key_events


def test_T05_two_attempts_and_timeout(replay):
    result = replay(candidates(0, 2300), "CONFIRM_TIMEOUT")
    assert down_times(result) == [0, 1100]
    assert keys(result) == [(0, "E", "KEY_DOWN", True), (50, "E", "KEY_UP", True),
                            (1100, "E", "KEY_DOWN", True), (1150, "E", "KEY_UP", True)]
    assert result.summary.duration_ms == 2150
    assert at(result, 1050).phase == "RETRY_PENDING"
    assert result.summary.interact_attempts == 2


def test_T06_retry_rechecks_position_and_prompt(replay):
    events = [*candidates(0, 1000), obs(1100, 0.8), obs(1200, prompt=False),
              obs(1300), obs(1400, None, opened=["blue"])]
    result = replay(events, "DOOR_OPENED")
    assert keys(result) == [(0, "E", "KEY_DOWN", True), (50, "E", "KEY_UP", True),
                            (1100, "D", "KEY_DOWN", True), (1200, "D", "KEY_UP", True),
                            (1300, "E", "KEY_DOWN", True), (1350, "E", "KEY_UP", True)]
    assert result.summary.interact_attempts == 2


def test_T07_duplicates_do_not_refresh_frame_age(replay):
    result = replay([obs(0, 0.8), obs(100, 0.2, frame=1), obs(199, frame=1), tick(200)],
                    "TOTAL_TIMEOUT", eof_policy="advance_to_timeout")
    assert keys(result) == [(0, "D", "KEY_DOWN", True), (200, "D", "KEY_UP", True)]
    assert at(result, 199).frame_age_ms == 199
    assert at(result, 199).branch is None
    assert at(result, 200).guard_state == "PAUSED_STALE"
    assert at(result, 200).guard_epoch == 1
    assert result.summary.duration_ms == 15000


@pytest.mark.parametrize("action,reason,status", [
    ("cancel", "USER_CANCELLED", "CANCELLED"),
    ("focus_lost", "WINDOW_FOCUS_LOST", "FAILED"),
    ("emergency_stop", "EMERGENCY_STOP", "CANCELLED"),
])
def test_T08_control_exits(replay, action, reason, status):
    result = replay([obs(0, 0.8), control(100, action)], reason)
    assert result.summary.outcome_status == status
    assert keys(result) == [(0, "D", "KEY_DOWN", True), (100, "D", "KEY_UP", True)]


@pytest.mark.parametrize("fault,events,expected", [
    ("on_press", [obs(100, 0.8)], [(100, "D", "KEY_DOWN", False)]),
    ("on_release", [obs(0, 0.8), obs(100, prompt=False)],
     [(0, "D", "KEY_DOWN", True), (100, "D", "KEY_UP", False), (100, "D", "KEY_UP", True)]),
    ("on_tap_press", [obs(100)], [(100, "E", "KEY_DOWN", False)]),
    ("on_tap_release", [obs(100)],
     [(100, "E", "KEY_DOWN", True), (150, "E", "KEY_UP", False), (150, "E", "KEY_UP", True)]),
])
def test_T08_all_fault_points(replay, fault, events, expected):
    events = sorted([control(50, "inject_executor_fault", fault), *events], key=lambda e: e.at_ms)
    result = replay(events, "EXECUTOR_ERROR")
    assert keys(result) == expected
    assert result.summary.interact_attempts == 0
    assert not result.board.progress.waiting_confirm
    assert result.executor.fault_point is None


def test_T09_other_color_is_not_confirmation(replay):
    result = replay([obs(0), obs(100, None, opened=["red"]), control(200)], "USER_CANCELLED")
    assert at(result, 100).branch == 2
    assert at(result, 100).phase == "WAITING_CONFIRM"
    assert down_times(result) == [0]


def test_T10_no_prompt_until_total_timeout(replay):
    result = replay([obs(t, prompt=False) for t in range(0, 15100, 100)], "TOTAL_TIMEOUT")
    assert not result.key_events
    assert result.summary.duration_ms == 15000


def test_T11a_historical_open_signal_and_out_of_order_frame(replay):
    result = replay([obs(0, opened=["blue"]), obs(100), obs(200, frame=1, captured=0,
                    opened=["blue"]), *candidates(300, 2400)], "CONFIRM_TIMEOUT")
    assert "PREEXISTING_OPEN_SIGNAL" in at(result, 0).warnings
    assert "OUT_OF_ORDER_FRAME" in at(result, 200).warnings
    assert down_times(result) == [100, 1200]
    assert result.summary.interact_attempts == 2


@pytest.mark.parametrize("x", [None, 0.3, 0.5, 0.8])
def test_T11b_preexisting_open_signal_priority(replay, x):
    result = replay([obs(t, x, opened=["blue"]) for t in range(0, 15100, 100)], "TOTAL_TIMEOUT")
    assert not result.key_events
    assert result.summary.interact_attempts == 0
    assert all("PREEXISTING_OPEN_SIGNAL" in r.warnings and r.phase == "WAITING_PROMPT"
               for r in result.records[:-1])


def test_T12a_disappeared_door_late_confirmation(replay):
    result = replay([obs(0), *[obs(t, None) for t in range(100, 901, 100)],
                     obs(950, None, opened=["blue"])], "DOOR_OPENED")
    assert result.summary.duration_ms == 950
    assert result.board.progress.target_lost_elapsed_ms == 0
    assert at(result, 900).branch == 2


def test_T12b_confirmation_at_exact_deadline(replay):
    result = replay([*candidates(0, 1000), obs(1050, None, opened=["blue"])], "DOOR_OPENED")
    assert result.summary.duration_ms == 1050
    assert at(result, 1050).branch == 1


def test_T12c_late_arrival_with_earlier_capture(replay):
    result = replay([*candidates(0, 900), obs(950), obs(1051, None, captured=1049, opened=["blue"]),
                     control(1100)], "USER_CANCELLED")
    assert at(result, 1050).phase == "RETRY_PENDING"
    assert "PREEXISTING_OPEN_SIGNAL" in at(result, 1051).warnings
    assert down_times(result) == [0]


def test_T12d_stale_does_not_freeze_confirm_deadline(replay):
    result = replay([obs(0), tick(1050), control(1100)], "USER_CANCELLED")
    assert at(result, 200).phase == "PAUSED_STALE"
    assert at(result, 1050).phase == "RETRY_PENDING"
    assert at(result, 1050).guard_state == "PAUSED_STALE"
    assert not result.board.progress.waiting_confirm


def test_T12e_frame_captured_at_release_is_not_confirmation(replay):
    result = replay([obs(0), obs(51, None, captured=50, opened=["blue"]), control(100)],
                    "USER_CANCELLED")
    assert at(result, 51).branch == 2
    assert at(result, 51).phase == "WAITING_CONFIRM"


def test_T13a_perception_and_capture_time_errors(replay):
    duplicates = [DoorDetection("blue", 0.4), DoorDetection("blue", 0.6)]
    result = replay([obs(0, 0.8), obs(100, error="DETECTOR_FAILURE"),
                     obs(200, doors=duplicates), obs(300, 1.01),
                     obs(350, captured=299), obs(360, captured=361),
                     *[obs(t, error="DETECTOR_FAILURE") for t in range(400, 15100, 100)]],
                    "TOTAL_TIMEOUT")
    assert keys(result) == [(0, "D", "KEY_DOWN", True), (100, "D", "KEY_UP", True)]
    for t, warning in [(100, "DETECTOR_FAILURE"), (200, "DUPLICATE_DOOR_COLOR"),
                       (300, "INVALID_COORDINATE"), (350, "CAPTURED_AT_REGRESSION"),
                       (360, "TIMELINE_INVALID")]:
        record = at(result, t)
        assert warning in record.warnings
        assert record.phase == "PAUSED_PERCEPTION_FAILED"
        assert record.frame_id == min(t, 300) + 1
        assert record.opened_doors == []
        assert record.interact_prompt_visible is False
    assert result.board.progress.target_lost_elapsed_ms == 0


def test_T13b_missing_target_gap_excluded(replay):
    result = replay([*[obs(t, None) for t in range(0, 501, 100)],
                     *[obs(t, None) for t in range(3500, 5001, 100)]], "TARGET_LOST_TIMEOUT")
    assert at(result, 700).phase == "PAUSED_STALE"
    assert at(result, 3500).phase == "TARGET_LOST_WAIT"
    assert result.summary.duration_ms == 5000
    assert result.board.progress.target_lost_elapsed_ms == 2000


@pytest.mark.parametrize("error", [True, False])
def test_T13c_missing_target_resets_when_visible(replay, error):
    gap = [obs(600, error="FAIL"), obs(700, error="FAIL")] if error else [tick(700)]
    result = replay([*[obs(t, None) for t in range(0, 501, 100)], *gap,
                     obs(800, 0.8), obs(900), obs(1000, None, opened=["blue"])], "DOOR_OPENED")
    assert at(result, 700).phase == ("PAUSED_PERCEPTION_FAILED" if error else "PAUSED_STALE")
    assert result.board.progress.target_lost_elapsed_ms == 0
    assert result.board.progress.target_lost_anchor_ms is None
    assert down_times(result) == [900]


def test_T14_inclusive_alignment_and_release_before_press(replay):
    result = replay([*[obs(i * 100, x, prompt=False) for i, x in
                       enumerate([0.30, 0.45, 0.70, 0.55, 0.30, 0.70])], control(600)],
                    "USER_CANCELLED")
    assert keys(result) == [(0, "A", "KEY_DOWN", True), (100, "A", "KEY_UP", True),
                            (200, "D", "KEY_DOWN", True), (300, "D", "KEY_UP", True),
                            (400, "A", "KEY_DOWN", True), (500, "A", "KEY_UP", True),
                            (500, "D", "KEY_DOWN", True), (600, "D", "KEY_UP", True)]
    assert all(len(record.held_keys) <= 1 for record in result.records)


def test_T15a_retry_requires_new_frame_and_prompt(replay):
    result = replay([*candidates(0, 1000), obs(1050, prompt=False), obs(1150),
                     obs(1300, None, opened=["blue"])], "DOOR_OPENED")
    assert at(result, 1050).phase == "RETRY_PENDING"
    assert at(result, 1050).branch is None
    assert down_times(result) == [0, 1150]


def test_T15b_deadline_candidate_consumed_before_retry(replay):
    result = replay([*candidates(0, 1000), obs(1050, frame=2000),
                     obs(1150, frame=2000), obs(1200, frame=2001),
                     obs(1350, None, frame=2002, opened=["blue"])], "DOOR_OPENED")
    assert at(result, 1050).phase == "RETRY_PENDING"
    assert at(result, 1150).branch is None
    assert at(result, 1150).frame_age_ms == 100
    assert down_times(result) == [0, 1200]


def test_T16_duplicate_trigger_frame_only_one_tap(replay):
    result = replay([obs(0), obs(100, frame=1), obs(150, None, opened=["blue"])], "DOOR_OPENED")
    assert down_times(result) == [0]
    assert at(result, 100).branch is None
    assert result.summary.interact_attempts == 1


def test_same_time_fresh_frame_replaces_expiring_frame(replay):
    result = replay([obs(0, 0.8), tick(200), obs(200, 0.8), control(300)], "USER_CANCELLED")
    assert keys(result) == [(0, "D", "KEY_DOWN", True), (300, "D", "KEY_UP", True)]
    assert at(result, 200).guard_epoch == 0
    assert len([r for r in result.records if r.clock_ms == 200]) == 1


def test_total_timeout_precedes_exact_confirmation_and_control(replay):
    result = replay([obs(0), obs(1050, None, opened=["blue"]), control(1050)],
                    "TOTAL_TIMEOUT", total_timeout_ms=1050)
    assert result.records[-1].frame_id == 1
    assert result.summary.duration_ms == 1050


def test_at_ms_regression_terminates_at_monotonic_clock(replay):
    result = replay([obs(100, 0.8), tick(99)], "TIMELINE_INVALID")
    assert result.summary.duration_ms == 100
    assert keys(result) == [(100, "D", "KEY_DOWN", True), (100, "D", "KEY_UP", True)]


@pytest.mark.parametrize("policy,reason,end", [
    ("stop_on_eof", "REPLAY_EOF", 0),
    ("advance_to_timeout", "TOTAL_TIMEOUT", 15000),
])
def test_eof_policy(replay, policy, reason, end):
    result = replay([obs(0, 0.8)], reason, eof_policy=policy)
    assert result.summary.duration_ms == end
    assert keys(result)[-1] == (min(end, 200), "D", "KEY_UP", True)
