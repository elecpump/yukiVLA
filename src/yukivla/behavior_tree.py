"""The six priority branches. Nodes only write the two tree output slots."""

import py_trees

from .blackboard import Blackboard
from .contracts import ActionIntent, OutcomeStatus, PerceptionStatus, Reason, TerminalSignal

Status = py_trees.common.Status


def valid_confirmation(board: Blackboard, clock_ms: int) -> bool:
    obs, progress, goal = board.observation, board.progress, board.goal
    t = progress.last_interact_completed_at_ms
    return (
        progress.waiting_confirm
        and obs is not None
        and obs.perception_status == PerceptionStatus.OK
        and 0 <= clock_ms - obs.captured_at_ms < goal.obs_stale_timeout_ms
        and progress.last_interact_frame_id is not None
        and obs.frame_id > progress.last_interact_frame_id
        and t is not None
        and 0 < obs.captured_at_ms - t <= goal.confirm_timeout_ms
        and obs.captured_at_ms <= clock_ms <= t + goal.confirm_timeout_ms
        and goal.target_color in obs.opened_doors
    )


class Branch(py_trees.behaviour.Behaviour):
    def __init__(self, board: Blackboard, number: int, name: str):
        super().__init__(name=name)
        self.board = board
        self.number = number
        self.clock_ms = 0

    def update(self) -> Status:
        board = self.board
        goal, obs, progress = board.goal, board.observation, board.progress
        assert obs is not None
        x = obs.target_x(goal.target_color)
        aligned = x is not None and goal.align_min <= x <= goal.align_max
        conditions = (
            valid_confirmation(board, self.clock_ms),
            progress.waiting_confirm,
            x is None,
            aligned and obs.interact_prompt_visible,
            aligned and not obs.interact_prompt_visible,
            x is not None and not aligned,
        )
        if not conditions[self.number - 1]:
            return Status.FAILURE

        board.action_intent = ActionIntent.WAIT
        if self.number == 1:
            board.terminal_signal = TerminalSignal(OutcomeStatus.SUCCESS, Reason.DOOR_OPENED)
            return Status.SUCCESS
        if self.number == 2 or goal.target_color in obs.opened_doors:
            return Status.RUNNING
        if self.number == 3:
            if progress.target_lost_elapsed_ms >= goal.target_lost_timeout_ms:
                board.terminal_signal = TerminalSignal(
                    OutcomeStatus.FAILED, Reason.TARGET_LOST_TIMEOUT
                )
        elif self.number == 4:
            board.action_intent = ActionIntent.INTERACT
        elif self.number == 6:
            board.action_intent = (
                ActionIntent.MOVE_LEFT if x < goal.align_min else ActionIntent.MOVE_RIGHT
            )
        return Status.RUNNING

    def terminate(self, new_status: Status) -> None:
        self.clock_ms = 0


class DecisionTree:
    def __init__(self, board: Blackboard):
        names = ("Confirm", "Waiting for confirmation", "Target lost",
                 "Interact", "Waiting for prompt", "Move")
        self.root = py_trees.composites.Selector(
            name="Door decision", memory=False,
            children=[Branch(board, number, name) for number, name in enumerate(names, 1)],
        )
        self.tree = py_trees.trees.BehaviourTree(self.root)

    def tick(self, clock_ms: int) -> int:
        for child in self.root.children:
            child.clock_ms = clock_ms
        self.tree.tick()
        assert isinstance(self.root.current_child, Branch)
        return self.root.current_child.number

    def stop(self) -> None:
        self.root.stop(Status.INVALID)
        # Even an already-invalid branch had its clock set for the last tick.
        for child in self.root.children:
            child.terminate(Status.INVALID)
