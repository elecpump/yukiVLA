"""Virtual-time tests of tap protection, cache watermarks and session isolation."""

import py_trees
import pytest

from yukivla.behavior_tree import DecisionTree
from yukivla.blackboard import Blackboard
from yukivla.contracts import ActionIntent, TaskConfig, TaskProgress
from yukivla.executor import Executor
from yukivla.scheduler import Scheduler

from conftest import assert_clean, at, control, down_times, keys, observation as obs, tick


@pytest.mark.parametrize("action,reason", [
    ("emergency_stop", "EMERGENCY_STOP"), ("focus_lost", "WINDOW_FOCUS_LOST"),
    ("cancel", "USER_CANCELLED"),
])
def test_T18a_control_interrupts_tap_during_hold(replay, action, reason):
    result = replay([obs(0), control(25, action)], reason)
    assert keys(result) == [(0, "E", "KEY_DOWN", True), (25, "E", "KEY_UP", True)]
    assert result.summary.aborted_tap_count == 1
    assert result.summary.interact_attempts == 0
    assert not result.board.progress.waiting_confirm
    assert result.board.progress.last_interact_completed_at_ms is None
    assert result.records[-1].guard_epoch == 1


@pytest.mark.parametrize("opened,prompt", [(["blue"], True), ([], False)])
def test_T18b_stale_interrupts_tap_and_recovery_prevents_reentry(replay, opened, prompt):
    result = replay([obs(170, captured=0), obs(201, opened=opened, prompt=prompt),
                     control(300)], "USER_CANCELLED")
    assert keys(result) == [(170, "E", "KEY_DOWN", True), (200, "E", "KEY_UP", True)]
    assert at(result, 200).guard_state == "PAUSED_STALE"
    assert at(result, 200).guard_epoch == 1
    assert "INTERRUPTED_BY_STALE_PAUSE" in at(result, 200).warnings
    assert at(result, 200).aborted_tap_count == 1
    assert at(result, 201).guard_state == "ARMED"
    assert at(result, 201).phase == "WAITING_PROMPT"
    assert result.summary.interact_attempts == 0
    assert result.summary.aborted_tap_count == 1
    assert not result.board.progress.waiting_confirm


def test_T18c_old_session_callback_and_tick_do_not_touch_new_session():
    scheduler = Scheduler()
    scheduler.advance(obs(0))
    old = scheduler.pending_tap
    assert old is not None
    scheduler.advance(control(20))
    assert_clean(scheduler, "USER_CANCELLED")
    assert scheduler.summary.aborted_tap_count == 1
    old_board = scheduler.board
    scheduler.start_task(TaskConfig(), "next")
    assert scheduler.board is not old_board
    assert scheduler.board.progress == TaskProgress()
    assert scheduler.executor.session_id == old.authorization.session_id + 1
    scheduler.advance(obs(0, 0.8))
    before = scheduler.board.progress
    assert scheduler.held_keys == {"D"}
    assert not scheduler.complete_tap(old)
    assert "STALE_CALLBACK_DROPPED" in scheduler.records[-1].warnings
    assert not scheduler.submit_intent(old.authorization, ActionIntent.WAIT, old.frame_id)
    assert "STALE_TICK_DROPPED" in scheduler.records[-1].warnings
    assert scheduler.held_keys == {"D"}
    assert scheduler.board.progress == before
    scheduler.advance(control(100))
    assert_clean(scheduler, "USER_CANCELLED")
    assert keys(scheduler) == [(0, "D", "KEY_DOWN", True), (100, "D", "KEY_UP", True)]


def test_T18c_old_epoch_callback_and_tick_after_recovery():
    scheduler = Scheduler()
    scheduler.advance(obs(170, captured=0))
    old = scheduler.pending_tap
    assert old is not None
    scheduler.advance(tick(200))
    scheduler.advance(obs(201, 0.8))
    before = scheduler.board.progress
    assert scheduler.executor.guard_epoch == old.authorization.guard_epoch + 1
    assert scheduler.held_keys == {"D"}
    assert not scheduler.complete_tap(old)
    assert "STALE_CALLBACK_DROPPED" in scheduler.records[-1].warnings
    assert not scheduler.submit_intent(old.authorization, ActionIntent.MOVE_LEFT, old.frame_id)
    assert "STALE_TICK_DROPPED" in scheduler.records[-1].warnings
    assert scheduler.held_keys == {"D"}
    assert scheduler.board.progress == before
    scheduler.advance(control(300))
    assert_clean(scheduler, "USER_CANCELLED")


def test_cache_keeps_latest_valid_frame_and_defers_consumption():
    scheduler = Scheduler()
    scheduler.advance(obs(0, frame=10))
    scheduler.advance(obs(10, frame=12, opened=["blue"]))
    assert scheduler.board.progress.last_processed_frame_id == 10
    assert scheduler.cached_observation.frame_id == 12
    scheduler.advance(obs(20, frame=11))
    assert "OUT_OF_ORDER_FRAME" in scheduler.records[-1].warnings
    scheduler.advance(obs(30, frame=13, captured=9))
    assert "CAPTURED_AT_REGRESSION" in scheduler.records[-1].warnings
    scheduler.advance(obs(40, frame=14, captured=41))
    assert "TIMELINE_INVALID" in scheduler.records[-1].warnings
    scheduler.advance(obs(50, frame=12, captured=50))
    assert scheduler.cached_observation is None
    assert scheduler.board.progress.last_processed_frame_id == 12
    assert scheduler.board.progress.last_valid_captured_at_ms == 10
    assert scheduler.board.progress.last_interact_frame_id == 10
    assert scheduler.board.progress.last_interact_submitted_at_ms == 0
    assert scheduler.board.progress.last_interact_completed_at_ms == 50
    assert scheduler.records[-1].branch == 2
    scheduler.run([obs(100, frame=15, opened=["blue"])])
    assert_clean(scheduler, "DOOR_OPENED")
    assert down_times(scheduler) == [0]


def test_cache_is_consumed_on_interrupt_and_repeated_cache_cannot_rearm():
    scheduler = Scheduler()
    scheduler.advance(obs(150, captured=0, frame=1))
    scheduler.advance(obs(160, captured=10, frame=2))
    # At 200 the cached frame is fresh, so choose a longer hold to exercise
    # expiry against its own deadline in a separate session.
    assert scheduler.board.progress.last_processed_frame_id == 1
    scheduler.advance(control(180))
    assert scheduler.board.progress.last_processed_frame_id == 2
    assert scheduler.board.progress.last_valid_captured_at_ms == 10
    assert scheduler.cached_observation is None
    assert_clean(scheduler, "USER_CANCELLED")

    scheduler.start_task(TaskConfig(interact_tap_hold_ms=100))
    scheduler.advance(obs(150, captured=0, frame=1))
    scheduler.advance(obs(160, captured=10, frame=2))
    scheduler.advance(tick(210))
    assert scheduler.board.progress.last_processed_frame_id == 2
    assert scheduler.cached_observation is None
    assert scheduler.executor.guard_state == "PAUSED_STALE"
    scheduler.advance(obs(220, frame=2))
    assert scheduler.executor.guard_state == "PAUSED_STALE"
    scheduler.advance(obs(230, frame=3, prompt=False))
    assert scheduler.executor.guard_state == "ARMED"
    scheduler.advance(control(240))
    assert_clean(scheduler, "USER_CANCELLED")
    assert keys(scheduler) == [(150, "E", "KEY_DOWN", True), (210, "E", "KEY_UP", True)]


def test_new_frame_same_time_as_stale_and_release_allows_completion(replay):
    result = replay([obs(150, captured=0), obs(200, opened=["blue"]),
                     obs(201, opened=["blue"])], "DOOR_OPENED")
    assert keys(result) == [(150, "E", "KEY_DOWN", True), (200, "E", "KEY_UP", True)]
    assert at(result, 200).interact_attempts == 1
    assert at(result, 200).branch == 2  # same-millisecond cached signal
    assert result.summary.aborted_tap_count == 0


def test_stale_exactly_at_release_interrupts_before_commit(replay):
    result = replay([obs(150, captured=0)], "REPLAY_EOF")
    assert keys(result) == [(150, "E", "KEY_DOWN", True), (200, "E", "KEY_UP", True)]
    assert result.summary.interact_attempts == 0
    assert result.summary.aborted_tap_count == 1


@pytest.mark.parametrize("action,reason", [
    ("cancel", "USER_CANCELLED"), ("emergency_stop", "EMERGENCY_STOP"),
])
def test_control_at_release_precedes_completion(replay, action, reason):
    result = replay([obs(0), obs(50, opened=["blue"]), control(50, action)], reason)
    assert result.summary.interact_attempts == 0
    assert result.summary.aborted_tap_count == 1
    assert result.board.progress.last_processed_frame_id == 1
    assert keys(result) == [(0, "E", "KEY_DOWN", True), (50, "E", "KEY_UP", True)]


def test_total_timeout_during_hold_precedes_all_other_events(replay):
    result = replay([obs(0), control(50)], "TOTAL_TIMEOUT", total_timeout_ms=50)
    assert result.summary.interact_attempts == 0
    assert result.summary.aborted_tap_count == 1
    assert keys(result) == [(0, "E", "KEY_DOWN", True), (50, "E", "KEY_UP", True)]


def test_eof_finishes_last_tap_before_cleanup(replay):
    result = replay([obs(0)], "REPLAY_EOF")
    assert result.summary.duration_ms == 50
    assert result.summary.interact_attempts == 1
    assert keys(result) == [(0, "E", "KEY_DOWN", True), (50, "E", "KEY_UP", True)]


def test_confirm_and_frame_age_deadlines_same_tick(replay):
    result = replay([obs(0), obs(850), tick(1050), control(1100)], "USER_CANCELLED")
    cutoff = at(result, 1050)
    assert cutoff.phase == "RETRY_PENDING"
    assert cutoff.guard_state == "PAUSED_STALE"
    assert cutoff.guard_epoch == 2
    assert result.records[-1].guard_epoch == 3
    assert not result.board.progress.waiting_confirm


def test_repeated_pause_does_not_change_epoch(replay):
    result = replay([obs(0, 0.8), tick(200), tick(250), tick(300), control(350)],
                    "USER_CANCELLED")
    assert [at(result, t).guard_epoch for t in (200, 250, 300)] == [1, 1, 1]
    assert result.records[-1].guard_epoch == 2


def test_fault_during_protection_is_compensated(replay):
    result = replay([obs(0, 0.8), control(100, "inject_executor_fault", "on_release"),
                     tick(200)], "EXECUTOR_ERROR")
    assert keys(result) == [(0, "D", "KEY_DOWN", True), (200, "D", "KEY_UP", False),
                            (200, "D", "KEY_UP", True)]


def test_failed_compensation_reports_residual_and_prevents_new_session():
    def backend(key, kind):
        if kind == "KEY_UP":
            raise RuntimeError("release unavailable")

    scheduler = Scheduler(executor=Executor(backend))
    scheduler.run([obs(0), control(10, "inject_executor_fault", "on_tap_release")])
    assert scheduler.summary.reason == "EXECUTOR_ERROR"
    assert keys(scheduler) == [(0, "E", "KEY_DOWN", True), (50, "E", "KEY_UP", False),
                               (50, "E", "KEY_UP", False)]
    assert scheduler.held_keys == {"E"}
    assert scheduler.summary.residual_keys == ["E"]
    assert scheduler.summary.interact_attempts == 0
    assert scheduler.executor.guard_state == "DISARMED_TERMINAL"
    with pytest.raises(RuntimeError):
        scheduler.start_task(TaskConfig())


def test_target_lost_anchor_and_elapsed_pause_and_resume():
    scheduler = Scheduler()
    for t in range(0, 501, 100):
        scheduler.advance(obs(t, None))
    assert scheduler.board.progress.target_lost_elapsed_ms == 500
    scheduler.advance(obs(600, error="failure"))
    assert scheduler.board.progress.target_lost_anchor_ms is None
    assert scheduler.board.progress.target_lost_elapsed_ms == 500
    scheduler.advance(obs(700, None))
    assert scheduler.board.progress.target_lost_anchor_ms == 700
    assert scheduler.board.progress.target_lost_elapsed_ms == 500
    scheduler.advance(obs(800, None))
    assert scheduler.board.progress.target_lost_elapsed_ms == 600
    scheduler.advance(tick(1000))
    assert scheduler.board.progress.target_lost_anchor_ms is None
    assert scheduler.board.progress.target_lost_elapsed_ms == 600
    scheduler.advance(obs(1500, None))
    assert scheduler.board.progress.target_lost_anchor_ms == 1500
    assert scheduler.board.progress.target_lost_elapsed_ms == 600
    scheduler.advance(obs(1600, 0.8))
    assert scheduler.board.progress.target_lost_elapsed_ms == 0
    scheduler.advance(control(1700))
    assert_clean(scheduler, "USER_CANCELLED")


def test_branch_three_reports_failure_but_returns_running_and_progress_read_only():
    progress = TaskProgress(target_lost_elapsed_ms=2000)
    board = Blackboard(TaskConfig(), observation=obs(0, None).observation, progress=progress)
    tree = DecisionTree(board)
    assert isinstance(tree.root, py_trees.composites.Selector)
    assert tree.root.memory is False
    assert tree.tick(0) == 3
    assert tree.root.status == py_trees.common.Status.RUNNING
    assert tree.root.children[2].status == py_trees.common.Status.RUNNING
    assert all(child.status == py_trees.common.Status.INVALID for child in tree.root.children[3:])
    assert board.terminal_signal.reason == "TARGET_LOST_TIMEOUT"
    assert board.progress is progress
    tree.stop()


def test_fault_on_terminal_cleanup_still_compensates(replay):
    result = replay([obs(0, 0.8), control(25, "inject_executor_fault", "on_release"),
                     control(25)], "EXECUTOR_ERROR")
    assert keys(result) == [(0, "D", "KEY_DOWN", True), (25, "D", "KEY_UP", False),
                            (25, "D", "KEY_UP", True)]


def test_first_control_termination_wins_in_line_order(replay):
    result = replay([obs(0, 0.8), obs(100), tick(100), control(100, "focus_lost"),
                     control(100, "cancel")], "WINDOW_FOCUS_LOST")
    assert result.records[-1].frame_id == 1
    assert keys(result) == [(0, "D", "KEY_DOWN", True), (100, "D", "KEY_UP", True)]


def test_capture_time_rejections_leave_progress_watermarks_unchanged():
    scheduler = Scheduler()
    scheduler.advance(obs(100, None, frame=3))
    before = scheduler.board.progress
    scheduler.advance(obs(120, None, captured=99, frame=4))
    assert scheduler.board.progress == before
    scheduler.advance(obs(130, None, captured=131, frame=5))
    assert scheduler.board.progress == before
    scheduler.advance(obs(140, None, frame=2))
    assert scheduler.board.progress == before
    scheduler.advance(obs(150, None, frame=3))
    assert scheduler.board.progress == before
    scheduler.advance(obs(170, None, frame=4))
    assert scheduler.board.progress.last_processed_frame_id == 4
    assert scheduler.board.progress.last_valid_captured_at_ms == 170
    assert scheduler.board.progress.target_lost_elapsed_ms == 70
    scheduler.advance(control(200))
    assert_clean(scheduler, "USER_CANCELLED")
