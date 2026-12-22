"""Per-session shared state with immutable goal, observation and progress."""

from dataclasses import dataclass, field

from .contracts import (
    ActionIntent, Observation, TaskConfig, TaskOutcome, TaskProgress, TerminalSignal,
)


@dataclass(slots=True)
class Blackboard:
    goal: TaskConfig
    observation: Observation | None = None
    progress: TaskProgress = field(default_factory=TaskProgress)
    action_intent: ActionIntent | None = None
    terminal_signal: TerminalSignal | None = None
    outcome: TaskOutcome = field(default_factory=TaskOutcome)

    def reset_outputs(self) -> None:
        self.action_intent = None
        self.terminal_signal = None
