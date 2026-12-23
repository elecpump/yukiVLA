from dataclasses import replace

import pytest

from yukivla.contracts import EOFPolicy, ExecutorGuardState, KeyEventType
from yukivla.contracts_v2 import ActionSpec, DecisionToken, KeyTapSpec, TaskSpec
from yukivla.executor import ExecutorError
from yukivla.executor_v2 import ActionRejected, MultiKeyExecutor

TASK = TaskSpec(500, 500, 500, 500, "walk", "move", "move1",
                ("LEFT", "RIGHT", "Z", "UP"), (("LEFT", "RIGHT"),),
                200, 3000, 20, 3, 500, EOFPolicy.STOP_ON_EOF)
TOKEN = DecisionToken(1, 0, 1, 1, 0, 0)
DOWN, UP = KeyEventType.KEY_DOWN, KeyEventType.KEY_UP
RIGHT = ActionSpec(("RIGHT",), (), "walk", 100)
JUMP = KeyTapSpec("Z", 20, "jump")


@pytest.fixture
def executor():
    ex = MultiKeyExecutor()
    ex.start_session()
    return ex


def events(ex):
    return [(e.key, e.type, e.ok) for e in ex.key_events]


def test_mutex_release_before_press(executor):
    executor.apply_action(TOKEN, RIGHT, TASK, 0)
    executor.apply_action(TOKEN, ActionSpec(("LEFT",), (), "left", 100), TASK, 1)
    assert events(executor) == [("RIGHT", DOWN, True), ("RIGHT", UP, True), ("LEFT", DOWN, True)]
    with pytest.raises(ActionRejected, match="mutually exclusive"):
        executor.apply_action(TOKEN, replace(RIGHT, hold_keys=("LEFT", "RIGHT")), TASK, 2)
    assert executor.held_keys == {"LEFT"}


def test_hold_update_preserves_jump(executor):
    tap, = executor.apply_action(TOKEN, replace(RIGHT, taps=(JUMP,)), TASK, 0)
    executor.apply_action(TOKEN, replace(RIGHT, action_id="move"), TASK, 5)
    assert executor.held_owners == {"RIGHT": "move", "Z": "jump"}
    assert not executor.complete_tap(tap, 19)
    assert executor.complete_due_taps(20) == [tap]
    assert executor.held_keys == {"RIGHT"}
    assert events(executor) == [("RIGHT", DOWN, True), ("Z", DOWN, True), ("Z", UP, True)]


def test_release_first(executor):
    executor.apply_action(TOKEN, RIGHT, TASK, 0)
    executor.apply_action(TOKEN, replace(RIGHT, taps=(KeyTapSpec("UP", 10, "use", True),)), TASK, 1)
    assert events(executor)[1:] == [("RIGHT", UP, True), ("UP", DOWN, True)]
    executor.complete_due_taps(11)
    assert not executor.held_keys


def test_sequential_mutex_taps(executor):
    action = ActionSpec((), (KeyTapSpec("LEFT", 10, "a"), KeyTapSpec("RIGHT", 10, "b")), "seq", 20)
    executor.apply_action(TOKEN, action, TASK, 0)
    assert executor.held_keys == {"LEFT"}
    executor.complete_due_taps(10)
    assert events(executor)[1:] == [("LEFT", UP, True), ("RIGHT", DOWN, True)]
    executor.complete_due_taps(20)
    assert not executor.residual_keys


def test_insufficient_time_is_atomic(executor):
    executor.apply_action(TOKEN, RIGHT, TASK, 0)
    with pytest.raises(ActionRejected, match="INSUFFICIENT_TIME_FOR_TAP"):
        executor.apply_action(TOKEN, ActionSpec((), (JUMP,), "late", 25), TASK, 6)
    assert executor.held_keys == {"RIGHT"}
    assert events(executor) == [("RIGHT", DOWN, True)]


@pytest.mark.parametrize("takeover", [ActionSpec(("Z",), (), "hold", 100),
                                     ActionSpec((), (replace(JUMP, action_id="again"),), "new", 100)])
def test_stale_callback(executor, takeover):
    old, = executor.apply_action(TOKEN, replace(RIGHT, taps=(JUMP,)), TASK, 0)
    executor.apply_action(TOKEN, takeover, TASK, 5)
    before = events(executor)
    assert not executor.complete_tap(old, 20)
    assert executor.held_keys == {"Z"} and events(executor) == before


@pytest.mark.parametrize("fault,persistent", [(DOWN, False), (UP, False), (UP, True)])
def test_compensation(executor, fault, persistent):
    failed = False

    def backend(key, kind):
        nonlocal failed
        if key == "Z" and kind == fault and (persistent or not failed):
            failed = True
            raise OSError("fault")

    executor.key_backend = backend
    with pytest.raises(ExecutorError):
        executor.apply_action(TOKEN, replace(RIGHT, taps=(JUMP,)), TASK, 0)
        executor.complete_due_taps(20)
    assert ("Z", fault, False) in events(executor)
    assert ("RIGHT", UP, True) in events(executor)
    assert executor.guard_state == ExecutorGuardState.DISARMED_TERMINAL
    assert executor.residual_keys == (["Z"] if persistent else [])
    assert executor.uncertain_keys == set(executor.residual_keys)
    if persistent:
        with pytest.raises(RuntimeError):
            executor.start_session()
    else:
        assert ("Z", UP, True) in events(executor)
        assert executor.start_session()[0] == 2


def test_guard_lifecycle(executor):
    executor.apply_action(TOKEN, replace(RIGHT, taps=(JUMP,)), TASK, 0)
    assert executor.pause_stale(3) == 1
    assert not executor.residual_keys and not executor.active_taps
    assert executor.guard_epoch == 1 and executor.resume_armed()
    with pytest.raises(ActionRejected, match="UNAUTHORIZED_TOKEN"):
        executor.apply_action(TOKEN, RIGHT, TASK, 4)
    executor.apply_action(replace(TOKEN, guard_epoch=1), RIGHT, TASK, 4)
    assert executor.disarm_terminal(5) == (0, True)
    assert not executor.resume_armed() and not executor.residual_keys
    assert executor.guard_epoch == 2
