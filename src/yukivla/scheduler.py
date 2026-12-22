"""Event-driven decision scheduler and virtual-time protection."""

from dataclasses import replace
from itertools import groupby
from collections.abc import Iterable

from .behavior_tree import DecisionTree, valid_confirmation
from .blackboard import Blackboard
from .contracts import (
    ActionIntent, ControlAction, EOFPolicy, EventType, ExecutorGuardState,
    Observation, OutcomeStatus, PerceptionStatus, Phase, Reason, ReplayEvent,
    RunSummary, TaskConfig, TaskOutcome, TickLogRecord,
)
from .executor import Authorization, Executor, ExecutorError, PendingTap


CONTROL_OUTCOMES = {
    ControlAction.CANCEL: TaskOutcome(OutcomeStatus.CANCELLED, Reason.USER_CANCELLED),
    ControlAction.FOCUS_LOST: TaskOutcome(OutcomeStatus.FAILED, Reason.WINDOW_FOCUS_LOST),
    ControlAction.EMERGENCY_STOP: TaskOutcome(OutcomeStatus.CANCELLED, Reason.EMERGENCY_STOP),
}


class Scheduler:
    """One scheduler can run successive sessions on the same guarded executor."""

    def __init__(self, goal: TaskConfig | None = None, task_id: str = "demo",
                 executor: Executor | None = None):
        self.executor = executor if executor is not None else Executor()
        self.start_task(goal or TaskConfig(), task_id)

    def start_task(self, goal: TaskConfig, task_id: str = "demo") -> None:
        if not isinstance(task_id, str):
            raise ValueError("task_id must be a string")
        with self.executor.lock:
            self.executor.start_session()
            self.board = Blackboard(goal)
            self.tree = DecisionTree(self.board)
            self.task_id = task_id
            self.clock_ms = 0
            self.pending_tap: PendingTap | None = None
            self.cached_observation: Observation | None = None
            self.records: list[TickLogRecord] = []
            self.summary: RunSummary | None = None
            self._begin_round()

    @property
    def running(self) -> bool:
        return self.board.outcome.status == OutcomeStatus.RUNNING

    @property
    def key_events(self):
        return self.executor.key_events

    @property
    def held_keys(self) -> set[str]:
        with self.executor.lock:
            return set(self.executor.held_keys)

    def _update_progress(self, **updates) -> None:
        self.board.progress = replace(self.board.progress, **updates)

    def _begin_round(self) -> None:
        self._warnings: list[str] = []
        self._branch: int | None = None
        self._event_start = len(self.executor.key_events)

    def _record(self) -> None:
        obs = self.board.observation
        progress = self.board.progress
        self.records.append(TickLogRecord(
            task_id=self.task_id, session_id=self.executor.session_id,
            guard_epoch=self.executor.guard_epoch, clock_ms=self.clock_ms,
            frame_id=obs.frame_id if obs else None,
            frame_age_ms=self.clock_ms - obs.captured_at_ms if obs else None,
            target_x=obs.target_x(self.board.goal.target_color) if obs else None,
            interact_prompt_visible=obs.interact_prompt_visible if obs else None,
            opened_doors=list(obs.opened_doors) if obs else None,
            branch=self._branch, phase=progress.phase,
            guard_state=self.executor.guard_state,
            action_intent=self.board.action_intent if self._branch is not None else None,
            key_events=self.executor.key_events[self._event_start:],
            held_keys=sorted(self.executor.held_keys),
            interact_attempts=progress.interact_attempts,
            aborted_tap_count=progress.aborted_tap_count,
            outcome_status=self.board.outcome.status, reason=self.board.outcome.reason,
            warnings=list(self._warnings),
        ))

    def _consume(self, obs: Observation | None) -> None:
        if obs is not None:
            self._update_progress(last_processed_frame_id=obs.frame_id,
                                  last_valid_captured_at_ms=obs.captured_at_ms)

    def _take_cache(self) -> Observation | None:
        obs = self.cached_observation
        self.cached_observation = None
        return obs

    def _abort_tap(self) -> None:
        if self.pending_tap is not None:
            self.pending_tap = None
            self._update_progress(aborted_tap_count=self.board.progress.aborted_tap_count + 1)
            self._consume(self._take_cache())

    def _finish(self, outcome: TaskOutcome) -> None:
        with self.executor.lock:
            if not self.running:
                return
            self._abort_tap()
            ok = self.executor.disarm(
                self.clock_ms, self.board.goal,
                compensating=outcome.reason == Reason.EXECUTOR_ERROR,
            )
            if not ok:
                outcome = TaskOutcome(OutcomeStatus.FAILED, Reason.EXECUTOR_ERROR)
            self.tree.stop()
            self._update_progress(phase=Phase.TERMINATED)
            self.board.outcome = outcome
            progress = self.board.progress
            self.summary = RunSummary(
                self.task_id, self.executor.session_id,
                self.clock_ms - progress.started_at_ms, progress.interact_attempts,
                progress.aborted_tap_count, outcome.status, outcome.reason,
                sorted(self.executor.held_keys),
            )

    def _fail(self, reason: Reason) -> None:
        self._finish(TaskOutcome(OutcomeStatus.FAILED, reason))

    def _stale(self) -> bool:
        obs = self.board.observation
        return (obs is None or
                self.clock_ms - obs.captured_at_ms >= self.board.goal.obs_stale_timeout_ms)

    def _pause_stale(self, *, preserve_phase: bool = False) -> None:
        with self.executor.lock:
            if self.pending_tap is not None:
                self._warnings.append("INTERRUPTED_BY_STALE_PAUSE")
            ok = self.executor.pause(self.clock_ms, self.board.goal)
            self._abort_tap()
            self._update_progress(target_lost_anchor_ms=None)
            if not preserve_phase:
                self._update_progress(phase=Phase.PAUSED_STALE)
            self._warnings.append("PAUSED_STALE")
            if not ok:
                self._fail(Reason.EXECUTOR_ERROR)

    def _load_observation(self, obs: Observation) -> Observation | None:
        progress = self.board.progress
        cached = self.cached_observation
        frame_id = cached.frame_id if cached else progress.last_processed_frame_id
        captured = cached.captured_at_ms if cached else progress.last_valid_captured_at_ms
        if frame_id is not None:
            if obs.frame_id == frame_id:
                return None
            if obs.frame_id < frame_id:
                self._warnings.append("OUT_OF_ORDER_FRAME")
                return None
        if obs.captured_at_ms > self.clock_ms:
            self._warnings.append("TIMELINE_INVALID")
            return None
        if captured is not None and obs.captured_at_ms < captured:
            self._warnings.append("CAPTURED_AT_REGRESSION")
            return None
        self.board.observation = obs
        if obs.perception_status == PerceptionStatus.FAILED:
            self._warnings.append(obs.perception_error)
        return obs

    def _confirmation_expired(self, new: Observation | None) -> bool:
        progress, goal = self.board.progress, self.board.goal
        if not progress.waiting_confirm:
            return False
        elapsed = self.clock_ms - progress.last_interact_completed_at_ms
        if elapsed < goal.confirm_timeout_ms:
            return False
        if (elapsed == goal.confirm_timeout_ms and new is not None
                and valid_confirmation(self.board, self.clock_ms)):
            return False
        self._consume(new)
        if self._stale():
            self._pause_stale(preserve_phase=True)
        if not self.running:
            return True
        if progress.interact_attempts >= goal.max_interact_attempts:
            self._fail(Reason.CONFIRM_TIMEOUT)
        else:
            self._update_progress(waiting_confirm=False, phase=Phase.RETRY_PENDING)
        return True

    def _track_target(self, obs: Observation) -> None:
        progress = self.board.progress
        if progress.waiting_confirm:
            return
        if obs.target_x(self.board.goal.target_color) is not None:
            self._update_progress(target_lost_anchor_ms=None, target_lost_elapsed_ms=0)
            return
        elapsed = progress.target_lost_elapsed_ms
        if progress.target_lost_anchor_ms is not None:
            elapsed += obs.captured_at_ms - progress.target_lost_anchor_ms
        self._update_progress(target_lost_anchor_ms=obs.captured_at_ms,
                              target_lost_elapsed_ms=elapsed)

    def _submit(self, authorization: Authorization, intent: ActionIntent, frame_id: int) -> bool:
        with self.executor.lock:
            if not self.executor.authorized(authorization):
                self._warnings.append("STALE_TICK_DROPPED")
                return False
            if self.pending_tap is not None:
                raise RuntimeError("cannot submit while a tap is pending")
            try:
                self.pending_tap = self.executor.submit(
                    authorization, self.clock_ms, intent, self.board.goal, frame_id
                )
            except ExecutorError:
                self._fail(Reason.EXECUTOR_ERROR)
                return False
            return True

    def submit_intent(self, authorization: Authorization, intent: ActionIntent,
                      frame_id: int) -> bool:
        """Submit a delayed tick, including its original guard authorization."""
        self._begin_round()
        ok = self._submit(authorization, intent, frame_id)
        self._record()
        return ok

    def _complete_tap(self, tap: PendingTap) -> bool:
        with self.executor.lock:
            if not self.executor.authorized(tap.authorization) or self.pending_tap != tap:
                self._warnings.append("STALE_CALLBACK_DROPPED")
                return False
            try:
                self.executor.complete(tap, self.clock_ms, self.board.goal)
            except ExecutorError:
                self.pending_tap = None
                self._consume(self._take_cache())
                self._fail(Reason.EXECUTOR_ERROR)
                return False
            self.pending_tap = None
            self._update_progress(
                interact_attempts=self.board.progress.interact_attempts + 1,
                last_interact_frame_id=tap.frame_id,
                last_interact_submitted_at_ms=tap.submitted_at_ms,
                last_interact_completed_at_ms=self.clock_ms,
                waiting_confirm=True, phase=Phase.WAITING_CONFIRM,
            )
            return True

    def complete_tap(self, tap: PendingTap) -> bool:
        """Handle a delayed completion callback using the original tap token."""
        self._begin_round()
        ok = self._complete_tap(tap)
        if ok:
            self._decide(self._take_cache())
        self._record()
        return ok

    def _decide(self, new: Observation | None) -> None:
        # Confirmation expiry consumes the current frame before any retry.
        if self._confirmation_expired(new):
            return
        if self._stale():
            self._consume(new)
            self._pause_stale()
            return
        if new is None:
            self._warnings.append("DUPLICATE_OR_NO_NEW_FRAME")
            return
        self._consume(new)
        if new.perception_status == PerceptionStatus.FAILED:
            if new.perception_error not in self._warnings:
                self._warnings.append(new.perception_error)
            # A stale guard already has no held keys and cannot be rearmed by failure.
            if self.executor.guard_state == ExecutorGuardState.ARMED:
                self._submit(self.executor.authorization(), ActionIntent.WAIT, new.frame_id)
            if self.running:
                self._update_progress(target_lost_anchor_ms=None,
                                      phase=Phase.PAUSED_PERCEPTION_FAILED)
            return

        with self.executor.lock:
            self.executor.resume()
            authorization = self.executor.authorization()
        self._track_target(new)
        self.board.reset_outputs()
        self._branch = self.tree.tick(self.clock_ms)

        with self.executor.lock:
            if not self.executor.authorized(authorization):
                self._warnings.append("STALE_TICK_DROPPED")
                return
            if self.board.terminal_signal is not None:
                signal = self.board.terminal_signal
                self._finish(TaskOutcome(signal.status, signal.reason))
                return
            intent = self.board.action_intent
            assert intent is not None
            if not self._submit(authorization, intent, new.frame_id):
                return
            if not self.board.progress.waiting_confirm and self.board.goal.target_color in new.opened_doors:
                self._warnings.append("PREEXISTING_OPEN_SIGNAL")
                self._update_progress(phase=Phase.WAITING_PROMPT)
            elif intent != ActionIntent.INTERACT:
                phase = {
                    2: Phase.WAITING_CONFIRM, 3: Phase.TARGET_LOST_WAIT,
                    5: Phase.WAITING_PROMPT, 6: Phase.MOVING,
                }[self._branch]
                self._update_progress(phase=phase)

    def _step(self, at_ms: int, events: list[ReplayEvent]) -> None:
        self.clock_ms = at_ms
        self._begin_round()
        self._process(events)
        self._record()

    def _process(self, events: list[ReplayEvent]) -> None:
        if self.clock_ms >= self.board.progress.started_at_ms + self.board.goal.total_timeout_ms:
            self._fail(Reason.TOTAL_TIMEOUT)
            return
        for event in events:
            if event.event_type == EventType.CONTROL:
                if event.action == ControlAction.INJECT_EXECUTOR_FAULT:
                    self.executor.inject_fault(event.fault_point)
                else:
                    self._finish(CONTROL_OUTCOMES[event.action])
                    return
        new = None
        for event in events:
            if event.event_type == EventType.OBSERVATION:
                new = self._load_observation(event.observation)

        if self.pending_tap is not None:
            if new is not None:
                self.cached_observation = new
            if self._stale():
                self._pause_stale()
                return
            if self.clock_ms < self.pending_tap.due_at_ms:
                if new is None:
                    self._warnings.append("DUPLICATE_OR_NO_NEW_FRAME")
                return
            if not self._complete_tap(self.pending_tap):
                return
            new = self._take_cache()
        self._decide(new)

    def _next_deadline(self) -> int:
        goal, progress, obs = self.board.goal, self.board.progress, self.board.observation
        deadlines = [progress.started_at_ms + goal.total_timeout_ms]
        if progress.waiting_confirm:
            deadlines.append(progress.last_interact_completed_at_ms + goal.confirm_timeout_ms)
        if obs is not None:
            deadlines.append(obs.captured_at_ms + goal.obs_stale_timeout_ms)
        if self.pending_tap is not None:
            deadlines.append(self.pending_tap.due_at_ms)
        return min(deadline for deadline in deadlines if deadline > self.clock_ms)

    def _terminal_round(self, reason: Reason) -> None:
        self._begin_round()
        self._fail(reason)
        self._record()

    def advance(self, *events: ReplayEvent) -> None:
        """Process one arrival, including all controls and observations at its time."""
        if not self.running:
            return
        if not events or any(event.at_ms != events[0].at_ms for event in events):
            raise ValueError("advance requires a nonempty batch with one arrival time")
        at_ms = events[0].at_ms
        if at_ms < self.clock_ms:
            self._terminal_round(Reason.TIMELINE_INVALID)
            return
        while self.running and self._next_deadline() < at_ms:
            self._step(self._next_deadline(), [])
        if self.running:
            if sum(event.event_type == EventType.OBSERVATION for event in events) > 1:
                self.clock_ms = at_ms
                self._terminal_round(Reason.TIMELINE_INVALID)
            else:
                self._step(at_ms, list(events))

    def run(self, events: Iterable[ReplayEvent]) -> RunSummary:
        """Replay grouped arrivals and synthesize every intervening deadline."""
        try:
            for _, group in groupby(events, key=lambda event: event.at_ms):
                if not self.running:
                    break
                self.advance(*group)
                if not self.running:
                    break

            # The last arrival can start a tap. Finish or interrupt it before EOF.
            while self.running and self.pending_tap is not None:
                self._step(self._next_deadline(), [])
            if self.running and self.board.goal.eof_policy == EOFPolicy.STOP_ON_EOF:
                self._terminal_round(Reason.REPLAY_EOF)
            while self.running:
                self._step(self._next_deadline(), [])
        finally:
            if self.running:
                # Malformed external input or unexpected exceptions must still clean up.
                self._terminal_round(Reason.TIMELINE_INVALID)
        assert self.summary is not None
        return self.summary
