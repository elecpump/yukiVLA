"""Phase 1B lock-free 3-stage v2 live runtime, bounded frame ring buffer, and watchdog."""

from __future__ import annotations

import atexit
import signal
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from threading import Event, Lock, Thread, current_thread, main_thread
from typing import TYPE_CHECKING

from .contracts import (
    ExecutorGuardState, FramePacket, KeyEvent, OutcomeStatus,
    PerceptionStatus, Reason, Source,
)
from .contracts_v2 import (
    ActionChunk, ActionSpec, DecisionToken, Policy, PolicyInput, PolicyOutput,
    RunSummaryV2, SceneObservation, TaskSpec, TaskVerifier, TickLogRecordV2,
    VerificationInput, VerificationResult, VerificationStatus,
    validate_chunk_against_task,
)
from .executor import ExecutorError
from .executor_v2 import ActionRejected, MultiKeyExecutor
from .live_backend import LiveBackend, PreflightError

if TYPE_CHECKING:
    from .combat_tasks import SafetyStopLatch


@dataclass(frozen=True, slots=True)
class CapturedSample:
    frame: FramePacket
    observation: SceneObservation | None
    received_at_ms: int


class FrameRingBuffer:
    """Thread-safe bounded frame history buffer isolated per session/scene."""

    def __init__(self, maxlen: int = 8):
        if maxlen < 1:
            raise ValueError("maxlen must be >= 1")
        self.maxlen = maxlen
        self._lock = Lock()
        self._items: deque[CapturedSample] = deque(maxlen=maxlen)

    def push(self, sample: CapturedSample) -> bool:
        with self._lock:
            if self._items:
                prev = self._items[-1].frame
                if (sample.frame.frame_id <= prev.frame_id
                        or sample.frame.captured_at_ms < prev.captured_at_ms):
                    return False
            self._items.append(sample)
            return True

    def latest(self) -> CapturedSample | None:
        with self._lock:
            return self._items[-1] if self._items else None

    def recent(self, k: int) -> tuple[CapturedSample, ...]:
        if k < 1:
            raise ValueError("k must be >= 1")
        with self._lock:
            if not self._items:
                return ()
            return tuple(list(self._items)[-k:])

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


@dataclass(slots=True)
class _ActiveChunkState:
    token: DecisionToken
    chunk: ActionChunk
    step_index: int
    committed_at_ms: int
    max_commit_steps: int

    @property
    def current_step(self) -> ActionSpec:
        return self.chunk.steps[self.step_index]


@dataclass(slots=True)
class _SessionV2:
    session_id: int
    origin_ns: int
    task: TaskSpec
    buffer: FrameRingBuffer
    done: Event = field(default_factory=Event)
    new_frame: Event = field(default_factory=Event)
    cancel: Event = field(default_factory=Event)
    captured_count: int = 0
    first_capture_at_ms: int | None = None
    last_capture_at_ms: int | None = None
    decision_counter: int = 0
    last_dispatched_frame_id: int = 0
    last_committed_token: DecisionToken | None = None
    last_sample_captured_at_ms: int | None = None
    last_sample_frame_id: int | None = None
    inflight_inference_start_ms: int | None = None
    inflight_token: DecisionToken | None = None
    active_chunk: _ActiveChunkState | None = None
    interact_attempts: int = 0
    aborted_tap_count: int = 0
    last_tap_completed_at_ms: int | None = None
    last_tap_frame_id: int | None = None
    records: list[TickLogRecordV2] = field(default_factory=list)
    stale_drops: list[tuple[int, str]] = field(default_factory=list)
    summary: RunSummaryV2 | None = None
    workers: list[Thread] = field(default_factory=list)


class LiveRunnerV2:
    """Three-thread lock-free live runner enforcing all four independent deadlines.

    - Capture thread captures frames (and optional perception) strictly outside executor.lock.
    - Policy thread snapshots input under short lock, runs Policy + TaskVerifier strictly
      outside executor.lock, then re-validates DecisionToken and deadlines under short lock.
    - Watchdog thread checks focus, emergency stop, cancel, total timeout, due taps, and all
      four independent deadlines without ever waiting for capture or model inference.
    """

    def __init__(self, backend: LiveBackend, task: TaskSpec, policy: Policy, *,
                 verifier: TaskVerifier | None = None,
                 perception: Callable[[FramePacket], SceneObservation] | None = None,
                 policy_id: str = "policy_v2",
                 model_revision: str = "dev",
                 history_k: int = 2,
                 ring_capacity: int = 8,
                 capture_interval_ms: int = 10,
                 watchdog_interval_ms: int = 2,
                 executor_factory: Callable[..., MultiKeyExecutor] | None = None,
                 safety_latch: SafetyStopLatch | None = None,
                 capture_observer: Callable[[FramePacket], None] | None = None,
                 clock_ns: Callable[[], int] = time.perf_counter_ns):
        if capture_interval_ms <= 0 or watchdog_interval_ms <= 0 or history_k <= 0:
            raise ValueError("intervals and history_k must be positive")
        if ring_capacity < history_k:
            raise ValueError("ring_capacity must be >= history_k")
        if not all(isinstance(v, str) and v for v in (policy_id, model_revision)):
            raise ValueError("policy_id and model_revision must be nonempty strings")
        self.backend = backend
        self.default_task = task
        self.policy = policy
        self.verifier = verifier
        self.perception = perception
        self.safety_latch = safety_latch
        self.capture_observer = capture_observer
        self.policy_id = policy_id
        self.model_revision = model_revision
        self.history_k = history_k
        self.ring_capacity = ring_capacity
        self.capture_interval_ms = capture_interval_ms
        self.watchdog_interval_ms = watchdog_interval_ms
        self.clock_ns = clock_ns
        factory = MultiKeyExecutor if executor_factory is None else executor_factory
        self.executor = factory(backend.send_key)
        self._session: _SessionV2 | None = None
        self._closed = False
        atexit.register(self.close)

    @property
    def capture_stats(self):
        with self.executor.lock:
            session = self._session
            if session is None:
                return None
            return {
                "captured_frames": session.captured_count,
                "first_capture_ms": session.first_capture_at_ms,
                "last_capture_ms": session.last_capture_at_ms,
            }

    def _now(self, session: _SessionV2) -> int:
        return max(0, (self.clock_ns() - session.origin_ns) // 1_000_000)

    @property
    def running(self) -> bool:
        with self.executor.lock:
            return self._session is not None and not self._session.done.is_set()

    @property
    def records(self) -> list[TickLogRecordV2]:
        with self.executor.lock:
            return list(self._session.records) if self._session is not None else []

    @property
    def key_events(self) -> list[KeyEvent]:
        with self.executor.lock:
            return list(self.executor.key_events)

    @property
    def held_keys(self) -> set[str]:
        return self.executor.held_keys

    def _active(self, session: _SessionV2) -> bool:
        return self._session is session and not session.done.is_set()

    def _append_record(
        self,
        session: _SessionV2,
        clock_ms: int,
        *,
        decision_id: int | None = None,
        source_frame_ids: tuple[int, ...] = (),
        source_capture_times: tuple[int, ...] = (),
        inference_start_ms: int | None = None,
        inference_end_ms: int | None = None,
        chunk_id: str | None = None,
        step_index: int | None = None,
        valid_until_ms: int | None = None,
        proposed_action: ActionSpec | None = None,
        accepted_action: ActionSpec | None = None,
        rejection_reason: str | None = None,
        emitted_start: int | None = None,
        verifier_result: VerificationResult | None = None,
        outcome_status: OutcomeStatus = OutcomeStatus.RUNNING,
        reason: str | None = None,
        warnings: tuple[str, ...] = (),
    ) -> None:
        emitted = tuple(self.executor.key_events[emitted_start:]) if emitted_start is not None else ()
        requested = ()
        if proposed_action is not None:
            requested = proposed_action.hold_keys + tuple(t.key for t in proposed_action.taps)
        evidence = dict(verifier_result.evidence) if verifier_result is not None else {}
        session.records.append(TickLogRecordV2(
            task_id=session.task.task_id,
            policy_id=self.policy_id,
            model_revision=self.model_revision,
            instruction_id=session.task.instruction_id,
            session_id=session.session_id,
            guard_epoch=self.executor.guard_epoch,
            clock_ms=clock_ms,
            decision_id=decision_id,
            source_frame_ids=source_frame_ids,
            source_capture_times=source_capture_times,
            inference_start_ms=inference_start_ms,
            inference_end_ms=inference_end_ms,
            chunk_id=chunk_id,
            step_index=step_index,
            valid_until_ms=valid_until_ms,
            proposed_action=proposed_action,
            accepted_action=accepted_action,
            rejection_reason=rejection_reason,
            requested_keys=requested,
            emitted_events=emitted,
            held_keys=tuple(sorted(self.executor.held_keys)),
            uncertain_keys=tuple(sorted(self.executor.uncertain_keys)),
            verifier_result=verifier_result,
            verifier_evidence=evidence,
            outcome_status=outcome_status,
            reason=reason,
            warnings=warnings,
        ))

    def _finish_locked(
        self,
        session: _SessionV2,
        clock_ms: int,
        status: OutcomeStatus,
        reason: str,
        *,
        verifier_result: VerificationResult | None = None,
        warnings: tuple[str, ...] = (),
        emitted_start: int | None = None,
    ) -> None:
        if session.done.is_set():
            return
        start_idx = len(self.executor.key_events) if emitted_start is None else emitted_start
        aborted, release_ok = self.executor.disarm_terminal(clock_ms)
        session.aborted_tap_count += aborted
        session.active_chunk = None
        session.inflight_inference_start_ms = None
        session.inflight_token = None
        if not release_ok:
            status = OutcomeStatus.FAILED
            reason = Reason.EXECUTOR_ERROR.value
            verifier_result = None
            warnings = warnings + ("RELEASE_COMPENSATION_FAILED",)
        session.summary = RunSummaryV2(
            task_id=session.task.task_id,
            policy_id=self.policy_id,
            model_revision=self.model_revision,
            instruction_id=session.task.instruction_id,
            session_id=session.session_id,
            duration_ms=clock_ms,
            interact_attempts=session.interact_attempts,
            aborted_tap_count=session.aborted_tap_count,
            outcome_status=status,
            reason=reason,
            residual_keys=tuple(self.executor.residual_keys),
            uncertain_keys=tuple(sorted(self.executor.uncertain_keys)),
            verifier_result=verifier_result,
        )
        self._append_record(
            session, clock_ms,
            emitted_start=start_idx,
            verifier_result=verifier_result,
            outcome_status=status,
            reason=reason,
            warnings=warnings,
        )
        session.done.set()
        session.new_frame.set()

    def _pause_stale_locked(self, session: _SessionV2, clock_ms: int, warning: str,
                            frame: FramePacket | None = None) -> None:
        start_idx = len(self.executor.key_events)
        inference_start = session.inflight_inference_start_ms
        active = session.active_chunk
        deadline = None
        if active and warning == "ACTION_DEADLINE_EXPIRED":
            deadline = active.committed_at_ms + session.task.action_timeout_ms
        elif active and warning == "DECISION_DEADLINE_EXPIRED":
            deadline = active.token.source_captured_at_ms + session.task.decision_timeout_ms
        elif warning == "OBSERVATION_DEADLINE_EXPIRED":
            deadline = (session.last_sample_captured_at_ms or 0) + session.task.observation_timeout_ms
        aborted = self.executor.pause_stale(clock_ms)
        session.aborted_tap_count += aborted
        session.active_chunk = None
        session.inflight_inference_start_ms = None
        session.inflight_token = None
        session.last_committed_token = None
        if self.executor.guard_state == ExecutorGuardState.DISARMED_TERMINAL:
            self._finish_locked(session, clock_ms, OutcomeStatus.FAILED, Reason.EXECUTOR_ERROR.value,
                                emitted_start=start_idx, warnings=(warning,))
            return
        self._append_record(session, clock_ms, emitted_start=start_idx, warnings=(warning,),
                            source_frame_ids=(frame.frame_id,) if frame else (),
                            source_capture_times=(frame.captured_at_ms,) if frame else (),
                            inference_start_ms=inference_start if warning == "INFERENCE_DEADLINE_EXPIRED" else None,
                            valid_until_ms=deadline,
                            rejection_reason="PERCEPTION_FAILED" if frame else None)

    def _check_controls_locked(self, session: _SessionV2, clock_ms: int) -> bool:
        if clock_ms >= session.task.total_timeout_ms:
            self._finish_locked(session, clock_ms, OutcomeStatus.FAILED, Reason.TOTAL_TIMEOUT.value)
        elif self.backend.is_emergency_stopped():
            self._finish_locked(session, clock_ms, OutcomeStatus.CANCELLED, Reason.EMERGENCY_STOP.value)
        elif not self.backend.is_focused():
            self._finish_locked(session, clock_ms, OutcomeStatus.FAILED, Reason.WINDOW_FOCUS_LOST.value)
        elif session.cancel.is_set() or self.backend.is_cancelled():
            self._finish_locked(session, clock_ms, OutcomeStatus.CANCELLED, Reason.USER_CANCELLED.value)
        elif self.safety_latch is not None:
            snap = self.safety_latch.snapshot()
            if snap.stop_requested:
                self._finish_locked(session, clock_ms, OutcomeStatus.CANCELLED, snap.reason)
        return self._active(session)

    def _complete_due_taps_locked(self, session: _SessionV2, clock_ms: int) -> None:
        start_idx = len(self.executor.key_events)
        try:
            completed = self.executor.complete_due_taps(clock_ms)
        except ExecutorError as exc:
            self._finish_locked(
                session, clock_ms, OutcomeStatus.FAILED, Reason.EXECUTOR_ERROR.value,
                warnings=(f"TAP_RELEASE_ERROR: {exc}",), emitted_start=start_idx,
            )
            return
        if completed:
            session.interact_attempts += len(completed)
            # A capture can start while the backend is still delivering key-up.
            session.last_tap_completed_at_ms = self._now(session)
            session.last_tap_frame_id = completed[-1].source_frame_id
            self._append_record(
                session, clock_ms,
                source_frame_ids=(completed[-1].source_frame_id,),
                source_capture_times=(completed[-1].source_captured_at_ms,),
                emitted_start=start_idx,
            )

    def _advance_or_expire_chunk_locked(self, session: _SessionV2, clock_ms: int) -> None:
        active = session.active_chunk
        if active is None or self.executor.guard_state != ExecutorGuardState.ARMED:
            return
        decision_deadline = active.chunk.source_captured_at_ms + session.task.decision_timeout_ms
        step = active.current_step
        action_deadline = min(
            step.valid_until_ms,
            active.committed_at_ms + session.task.action_timeout_ms,
        )
        if clock_ms < action_deadline:
            return

        # Current step expired: advance to next unexpired step within max_commit_steps,
        # skipping any already-expired steps without backfilling.
        next_idx = active.step_index + 1
        limit = min(len(active.chunk.steps), active.max_commit_steps)
        while next_idx < limit and clock_ms >= active.chunk.steps[next_idx].valid_until_ms:
            next_idx += 1

        start_idx = len(self.executor.key_events)
        if next_idx >= limit:
            try:
                self.executor.release_action_keys(step.action_id, clock_ms)
            except ExecutorError as exc:
                self._finish_locked(
                    session, clock_ms, OutcomeStatus.FAILED, Reason.EXECUTOR_ERROR.value,
                    warnings=(f"ACTION_EXPIRE_RELEASE_ERROR: {exc}",), emitted_start=start_idx,
                )
                return
            session.active_chunk = None
            self._append_record(
                session, clock_ms,
                decision_id=active.token.decision_id,
                chunk_id=active.chunk.chunk_id,
                step_index=active.step_index,
                valid_until_ms=step.valid_until_ms,
                emitted_start=start_idx,
                warnings=("ACTION_DEADLINE_EXPIRED",),
            )
            return

        next_step = active.chunk.steps[next_idx]
        try:
            deadline = min(next_step.valid_until_ms, decision_deadline,
                           active.committed_at_ms + session.task.action_timeout_ms)
            self.executor.apply_action(active.token, replace(next_step, valid_until_ms=deadline),
                                       session.task, clock_ms)
        except ActionRejected as rej:
            try:
                self.executor.release_action_keys(step.action_id, clock_ms)
            except ExecutorError as exc:
                self._finish_locked(
                    session, clock_ms, OutcomeStatus.FAILED, Reason.EXECUTOR_ERROR.value,
                    warnings=(f"STEP_REJECT_RELEASE_ERROR: {exc}",), emitted_start=start_idx,
                )
                return
            session.active_chunk = None
            self._append_record(
                session, clock_ms,
                decision_id=active.token.decision_id,
                chunk_id=active.chunk.chunk_id,
                step_index=next_idx,
                valid_until_ms=next_step.valid_until_ms,
                proposed_action=next_step,
                rejection_reason=rej.reason,
                emitted_start=start_idx,
                warnings=(rej.reason,),
            )
        except ExecutorError as exc:
            self._finish_locked(
                session, clock_ms, OutcomeStatus.FAILED, Reason.EXECUTOR_ERROR.value,
                warnings=(f"CHUNK_STEP_EXECUTOR_ERROR: {exc}",), emitted_start=start_idx,
            )
        else:
            active.step_index = next_idx
            self._append_record(
                session, clock_ms,
                decision_id=active.token.decision_id,
                source_frame_ids=(active.chunk.source_frame_id,),
                source_capture_times=(active.chunk.source_captured_at_ms,),
                chunk_id=active.chunk.chunk_id,
                step_index=next_idx,
                valid_until_ms=next_step.valid_until_ms,
                proposed_action=next_step,
                accepted_action=next_step,
                emitted_start=start_idx,
            )

    def _within_deadlines_locked(self, session: _SessionV2, now: int, *,
                                 token: DecisionToken | None = None,
                                 inference_start: int | None = None) -> bool:
        # Both watchdog and submit must enforce the same bounds before issuing keys.
        task = session.task
        observed = session.last_sample_captured_at_ms
        if observed is None:
            observed = token.source_captured_at_ms if token else 0
        active = session.active_chunk
        if inference_start is not None and now >= inference_start + task.inference_timeout_ms:
            warning = "INFERENCE_DEADLINE_EXPIRED"
        elif now >= observed + task.observation_timeout_ms:
            warning = "OBSERVATION_DEADLINE_EXPIRED"
        elif any(t and now >= t.source_captured_at_ms + task.decision_timeout_ms
                 for t in (token, active.token if active else None)):
            warning = "DECISION_DEADLINE_EXPIRED"
        elif active and now >= active.committed_at_ms + task.action_timeout_ms:
            warning = "ACTION_DEADLINE_EXPIRED"
        else:
            return True
        self._pause_stale_locked(session, now, warning)
        return False

    def _protection_round_locked(self, session: _SessionV2) -> bool:
        if not self._active(session):
            return False
        now = self._now(session)
        if not self._check_controls_locked(session, now):
            return False

        if self.executor.guard_state == ExecutorGuardState.ARMED:
            if not self._within_deadlines_locked(
                    session, now, inference_start=session.inflight_inference_start_ms):
                return self._active(session)
            self._complete_due_taps_locked(session, now)
            if not self._active(session):
                return False

            self._advance_or_expire_chunk_locked(session, now)

        return self._active(session)

    def _watchdog_loop(self, session: _SessionV2) -> None:
        while not session.done.is_set():
            with self.executor.lock:
                try:
                    if not self._protection_round_locked(session):
                        return
                except Exception as exc:
                    self._finish_locked(session, self._now(session), OutcomeStatus.FAILED,
                                        Reason.EXECUTOR_ERROR.value, warnings=(str(exc) or "WATCHDOG_ERROR",))
                    return
            session.done.wait(self.watchdog_interval_ms / 1000)

    def _capture_loop(self, session: _SessionV2) -> None:
        frame_id = 0
        try:
            while not session.done.is_set():
                captured_at = self._now(session)
                frame_id += 1
                frame = self.backend.capture_frame(frame_id, captured_at)
                if (frame.source != Source.LIVE or frame.frame_id != frame_id
                        or frame.captured_at_ms != captured_at):
                    raise ValueError("live backend changed frame provenance")
                if self.capture_observer is not None:
                    self.capture_observer(frame)
                obs = self.perception(frame) if self.perception is not None else None
                if obs is not None and (obs.frame_id, obs.captured_at_ms, obs.source) != (
                        frame_id, captured_at, Source.LIVE):
                    raise ValueError("perception changed frame provenance")
                received_at = self._now(session)
                sample = CapturedSample(frame, obs, received_at)

                with self.executor.lock:
                    if not self._active(session):
                        return
                    now = self._now(session)
                    if not session.captured_count:
                        session.first_capture_at_ms = captured_at
                    session.captured_count += 1
                    session.last_capture_at_ms = captured_at
                    previous = session.last_sample_captured_at_ms or 0
                    if (self.executor.guard_state == ExecutorGuardState.ARMED
                            and now >= previous + session.task.observation_timeout_ms):
                        self._pause_stale_locked(session, now, "OBSERVATION_DEADLINE_EXPIRED")
                        if not self._active(session):
                            return
                    if now >= captured_at + session.task.observation_timeout_ms:
                        continue
                    if session.buffer.push(sample):
                        session.last_sample_captured_at_ms = frame.captured_at_ms
                        session.last_sample_frame_id = frame.frame_id
                        if obs is not None and obs.perception_status == PerceptionStatus.FAILED:
                            session.last_dispatched_frame_id = frame_id
                            self._pause_stale_locked(session, self._now(session),
                                                     obs.perception_error or "PERCEPTION_FAILED", frame)
                        session.new_frame.set()
                session.done.wait(self.capture_interval_ms / 1000)
        except Exception as exc:
            with self.executor.lock:
                if self._active(session):
                    self._finish_locked(
                        session, self._now(session),
                        OutcomeStatus.FAILED, Reason.EXECUTOR_ERROR.value,
                        warnings=(f"CAPTURE_WORKER_ERROR: {exc}",),
                    )

    def submit_decision(
        self,
        session: _SessionV2,
        token: DecisionToken,
        output: PolicyOutput | None,
        verifier_result: VerificationResult | None,
        inference_start_ms: int,
        inference_end_ms: int,
        source_samples: tuple[CapturedSample, ...] = (),
    ) -> bool:
        """Stage 3 (under short lock): re-verify controls, verifier, token, and commit."""
        with self.executor.lock:
            now = self._now(session)
            if not self._active(session):
                session.stale_drops.append((token.decision_id, "STALE_SESSION_DROPPED"))
                return False

            if not self._check_controls_locked(session, now):
                return False
            if not (0 <= token.source_captured_at_ms <= inference_start_ms <= inference_end_ms <= now):
                return False
            if session.inflight_token == token:
                session.inflight_inference_start_ms = None
                session.inflight_token = None

            frame_ids = tuple(s.frame.frame_id for s in source_samples) or (token.source_frame_id,)
            capture_times = tuple(s.frame.captured_at_ms for s in source_samples) or (
                token.source_captured_at_ms,
            )

            # Authorization check: session, guard_epoch, policy_generation.
            if not self.executor.is_authorized(token):
                self._append_record(
                    session, now,
                    decision_id=token.decision_id,
                    source_frame_ids=frame_ids,
                    source_capture_times=capture_times,
                    inference_start_ms=inference_start_ms,
                    inference_end_ms=inference_end_ms,
                    rejection_reason="STALE_TOKEN_DROPPED",
                    verifier_result=verifier_result,
                    warnings=("STALE_TOKEN_DROPPED",),
                )
                return False

            # Out-of-order completion check within the same guard_epoch.
            if (session.last_committed_token is not None
                    and not token.is_newer_than(session.last_committed_token)):
                self._append_record(
                    session, now,
                    decision_id=token.decision_id,
                    source_frame_ids=frame_ids,
                    source_capture_times=capture_times,
                    inference_start_ms=inference_start_ms,
                    inference_end_ms=inference_end_ms,
                    rejection_reason="OUT_OF_ORDER_DECISION_DROPPED",
                    verifier_result=verifier_result,
                    warnings=("OUT_OF_ORDER_DECISION_DROPPED",),
                )
                return False

            if not self._within_deadlines_locked(
                    session, now, token=token, inference_start=inference_start_ms):
                # Attribute a submit-time expiry to its attempt. A watchdog pause
                # instead produces a separate stale-token record on completion.
                pause = session.records[-1]
                if pause.warnings and pause.warnings[0].endswith("_DEADLINE_EXPIRED"):
                    session.records[-1] = replace(
                        pause, decision_id=token.decision_id, source_frame_ids=frame_ids,
                        source_capture_times=capture_times, inference_start_ms=inference_start_ms,
                        inference_end_ms=inference_end_ms, rejection_reason=pause.warnings[0],
                    )
                return False

            # Independent TaskVerifier has sole authority for SUCCESS/VERIFIED_FAILURE.
            if verifier_result is not None:
                if verifier_result.status == VerificationStatus.INVALID_EVIDENCE:
                    self._pause_stale_locked(
                        session, now, verifier_result.reason or "INVALID_EVIDENCE",
                        source_samples[-1].frame if source_samples else None,
                    )
                    return False
                if verifier_result.status == VerificationStatus.VERIFIED_SUCCESS:
                    self._finish_locked(
                        session, now, OutcomeStatus.SUCCESS,
                        verifier_result.reason or "VERIFIED_SUCCESS",
                        verifier_result=verifier_result,
                    )
                    return True
                if verifier_result.status == VerificationStatus.VERIFIED_FAILURE:
                    self._finish_locked(
                        session, now, OutcomeStatus.FAILED,
                        verifier_result.reason or "VERIFIED_FAILURE",
                        verifier_result=verifier_result,
                    )
                    return False

            if output is None:
                return False

            # Policy stop_requested NEVER produces SUCCESS; release holds cleanly and wait.
            if output.stop_requested or output.action_chunk is None:
                start_idx = len(self.executor.key_events)
                stop_action = ActionSpec((), (), f"stop:{token.decision_id}", now + 1)
                try:
                    if output.stop_requested:
                        session.aborted_tap_count += self.executor.stop_actions(now)
                    else:
                        self.executor.apply_action(token, stop_action, session.task, now)
                except ExecutorError as exc:
                    self._finish_locked(
                        session, now, OutcomeStatus.FAILED, Reason.EXECUTOR_ERROR.value,
                        warnings=(f"STOP_ACTION_ERROR: {exc}",), emitted_start=start_idx,
                    )
                    return False
                session.last_committed_token = token
                session.active_chunk = None
                warn = ("POLICY_STOP_REQUESTED",) if output.stop_requested else ()
                self._append_record(
                    session, now,
                    decision_id=token.decision_id,
                    source_frame_ids=frame_ids,
                    source_capture_times=capture_times,
                    inference_start_ms=inference_start_ms,
                    inference_end_ms=inference_end_ms,
                    proposed_action=stop_action,
                    accepted_action=stop_action,
                    emitted_start=start_idx,
                    verifier_result=verifier_result,
                    warnings=warn,
                )
                return True

            chunk = output.action_chunk
            if (chunk.source_frame_id != token.source_frame_id
                    or chunk.source_captured_at_ms != token.source_captured_at_ms
                    or chunk.decision_id != token.decision_id):
                self._append_record(
                    session, now,
                    decision_id=token.decision_id,
                    source_frame_ids=frame_ids,
                    source_capture_times=capture_times,
                    inference_start_ms=inference_start_ms,
                    inference_end_ms=inference_end_ms,
                    chunk_id=chunk.chunk_id,
                    rejection_reason="CHUNK_TOKEN_MISMATCH",
                    verifier_result=verifier_result,
                    warnings=("CHUNK_TOKEN_MISMATCH",),
                )
                return False

            try:
                validate_chunk_against_task(chunk, session.task)
            except ValueError as exc:
                self._append_record(
                    session, now,
                    decision_id=token.decision_id,
                    source_frame_ids=frame_ids,
                    source_capture_times=capture_times,
                    inference_start_ms=inference_start_ms,
                    inference_end_ms=inference_end_ms,
                    chunk_id=chunk.chunk_id,
                    rejection_reason="INVALID_CHUNK",
                    verifier_result=verifier_result,
                    warnings=(f"INVALID_CHUNK: {exc}",),
                )
                return False

            # Receding horizon: pick first unexpired step within max_commit_steps (no backfill).
            limit = min(len(chunk.steps), chunk.max_commit_steps)
            step_idx = 0
            while step_idx < limit and now >= chunk.steps[step_idx].valid_until_ms:
                step_idx += 1
            if step_idx >= limit:
                self._append_record(
                    session, now,
                    decision_id=token.decision_id,
                    source_frame_ids=frame_ids,
                    source_capture_times=capture_times,
                    inference_start_ms=inference_start_ms,
                    inference_end_ms=inference_end_ms,
                    chunk_id=chunk.chunk_id,
                    rejection_reason="CHUNK_EXPIRED",
                    verifier_result=verifier_result,
                    warnings=("CHUNK_EXPIRED",),
                )
                return False

            step = chunk.steps[step_idx]
            start_idx = len(self.executor.key_events)
            try:
                deadline = min(step.valid_until_ms, now + session.task.action_timeout_ms,
                               token.source_captured_at_ms + session.task.decision_timeout_ms)
                self.executor.apply_action(token, replace(step, valid_until_ms=deadline),
                                           session.task, now)
            except ActionRejected as rej:
                self._append_record(
                    session, now,
                    decision_id=token.decision_id,
                    source_frame_ids=frame_ids,
                    source_capture_times=capture_times,
                    inference_start_ms=inference_start_ms,
                    inference_end_ms=inference_end_ms,
                    chunk_id=chunk.chunk_id,
                    step_index=step_idx,
                    valid_until_ms=step.valid_until_ms,
                    proposed_action=step,
                    rejection_reason=rej.reason,
                    emitted_start=start_idx,
                    verifier_result=verifier_result,
                    warnings=(rej.reason,),
                )
                return False
            except ExecutorError as exc:
                self._finish_locked(
                    session, now, OutcomeStatus.FAILED, Reason.EXECUTOR_ERROR.value,
                    warnings=(f"APPLY_ACTION_ERROR: {exc}",), emitted_start=start_idx,
                )
                return False

            session.last_committed_token = token
            session.active_chunk = _ActiveChunkState(
                token=token,
                chunk=chunk,
                step_index=step_idx,
                committed_at_ms=now,
                max_commit_steps=limit,
            )
            self._append_record(
                session, now,
                decision_id=token.decision_id,
                source_frame_ids=frame_ids,
                source_capture_times=capture_times,
                inference_start_ms=inference_start_ms,
                inference_end_ms=inference_end_ms,
                chunk_id=chunk.chunk_id,
                step_index=step_idx,
                valid_until_ms=step.valid_until_ms,
                proposed_action=step,
                accepted_action=getattr(self.executor, "last_applied_action", step),
                emitted_start=start_idx,
                verifier_result=verifier_result,
            )
            return True

    def _policy_loop(self, session: _SessionV2) -> None:
        try:
            # A cancelled worker may outlive its session. Never share its inference cache.
            policy = self.policy
            if hasattr(policy, "for_session"):
                policy = policy.for_session()
            while not session.done.is_set():
                session.new_frame.wait(0.02)
                session.new_frame.clear()

                # Stage 1: short lock to snapshot immutable inputs and mint DecisionToken.
                with self.executor.lock:
                    if not self._active(session):
                        return
                    now = self._now(session)
                    if not self._check_controls_locked(session, now):
                        return
                    recent = session.buffer.recent(self.history_k)
                    if not recent:
                        continue
                    latest = recent[-1]
                    if latest.frame.frame_id <= session.last_dispatched_frame_id:
                        continue
                    if now >= latest.frame.captured_at_ms + session.task.observation_timeout_ms:
                        session.last_dispatched_frame_id = latest.frame.frame_id
                        self._pause_stale_locked(session, now, "OBSERVATION_DEADLINE_EXPIRED")
                        continue

                    # Fresh valid frame restores ARMED from PAUSED_STALE when controls are healthy.
                    if self.executor.guard_state == ExecutorGuardState.PAUSED_STALE:
                        self.executor.resume_armed()
                    if self.executor.guard_state != ExecutorGuardState.ARMED:
                        continue

                    session.last_dispatched_frame_id = latest.frame.frame_id
                    session.decision_counter += 1
                    token = DecisionToken(
                        session_id=session.session_id,
                        guard_epoch=self.executor.guard_epoch,
                        decision_id=session.decision_counter,
                        source_frame_id=latest.frame.frame_id,
                        source_captured_at_ms=latest.frame.captured_at_ms,
                        policy_generation=self.executor.policy_generation,
                    )
                    frame_meta = tuple(
                        {"frame_id": s.frame.frame_id, "captured_at_ms": s.frame.captured_at_ms}
                        for s in recent
                    )
                    progress_snapshot = {
                        "session_id": session.session_id,
                        "tap_in_progress": bool(self.executor.active_taps),
                        "last_tap_completed_at_ms": session.last_tap_completed_at_ms,
                        "interact_attempts": session.interact_attempts,
                        "aborted_tap_count": session.aborted_tap_count,
                        "decision_id": token.decision_id,
                    }
                    policy_input = PolicyInput(
                        task=session.task,
                        instruction=session.task.instruction,
                        frame_history_meta=frame_meta,
                        observation=latest.observation,
                        progress_snapshot=progress_snapshot,
                        frames=tuple(s.frame for s in recent),
                    )
                    verify_input = (
                        VerificationInput(
                            task=session.task,
                            clock_ms=now,
                            frame=latest.frame,
                            observation=latest.observation,
                            context={
                                "session_id": session.session_id,
                                "interact_attempts": session.interact_attempts,
                                "last_tap_completed_at_ms": session.last_tap_completed_at_ms,
                                "last_tap_frame_id": session.last_tap_frame_id,
                            },
                        )
                        if self.verifier is not None else None
                    )
                    inference_start_ms = now
                    session.inflight_inference_start_ms = inference_start_ms
                    session.inflight_token = token

                # Stage 2: 100% LOCK-FREE verification and policy inference.
                verifier_result = (
                    self.verifier.verify(verify_input) if verify_input is not None else None
                )
                output: PolicyOutput | None = None
                if (verifier_result is None
                        or verifier_result.status == VerificationStatus.PENDING):
                    output = policy.decide(policy_input)
                inference_end_ms = self._now(session)

                # Stage 3: short lock to re-validate token/deadlines and commit.
                self.submit_decision(
                    session, token, output, verifier_result,
                    inference_start_ms, inference_end_ms, source_samples=recent,
                )
        except Exception as exc:
            with self.executor.lock:
                if self._active(session):
                    self._finish_locked(
                        session, self._now(session),
                        OutcomeStatus.FAILED, Reason.EXECUTOR_ERROR.value,
                        warnings=(f"POLICY_WORKER_ERROR: {exc}",),
                    )

    def start_task(self, task: TaskSpec | None = None) -> _SessionV2:
        if getattr(self.backend, "controls_os_keys", False) and hasattr(self.policy, "require_live_gate"):
            self.policy.require_live_gate()
        with self.executor.lock:
            if self._closed or self.running or self.executor.residual_keys:
                raise RuntimeError("runner must be open with no active task or residual keys")
        report = self.backend.preflight()
        if not report.ok:
            raise PreflightError(report)
        with self.executor.lock:
            if self._closed:
                raise RuntimeError("runner is closed")
            active_task = task or self.default_task
            session_id, _, _ = self.executor.start_session()
            session = _SessionV2(
                session_id=session_id,
                origin_ns=self.clock_ns(),
                task=active_task,
                buffer=FrameRingBuffer(maxlen=self.ring_capacity),
            )
            self._session = session
            clock, origin = self.clock_ns, session.origin_ns
            self.executor.event_clock_ms = lambda: max(0, (clock() - origin) // 1_000_000)
            try:
                for name, target in (("watchdog", self._watchdog_loop),
                                     ("capture", self._capture_loop),
                                     ("policy", self._policy_loop)):
                    worker = Thread(target=target, args=(session,), daemon=True,
                                    name=f"v2-{name}-{session_id}")
                    worker.start()
                    session.workers.append(worker)
            except BaseException:
                self._finish_locked(
                    session, self._now(session),
                    OutcomeStatus.FAILED, Reason.EXECUTOR_ERROR.value,
                )
                raise
            return session

    def cancel(self) -> None:
        with self.executor.lock:
            if self._session is not None and not self._session.done.is_set():
                self._session.cancel.set()
                self._finish_locked(self._session, self._now(self._session),
                                    OutcomeStatus.CANCELLED, Reason.USER_CANCELLED.value)

    def wait(self, timeout: float | None = None) -> RunSummaryV2:
        with self.executor.lock:
            session = self._session
        if session is None:
            raise RuntimeError("start a session first")
        if not session.done.wait(timeout):
            raise TimeoutError("live v2 session is still running")
        assert session.summary is not None
        return session.summary

    def wait_workers(self, timeout: float | None = None) -> None:
        """Join the current session outside the actuator lock, separately from release."""
        with self.executor.lock:
            if self._session is None:
                raise RuntimeError("start a session first")
            workers = tuple(self._session.workers)
        deadline = None if timeout is None else time.perf_counter() + timeout
        for worker in workers:
            worker.join(None if deadline is None else max(0, deadline - time.perf_counter()))
            if worker.is_alive():
                raise TimeoutError(f"{worker.name} still running")

    def run(self, task: TaskSpec | None = None) -> RunSummaryV2:
        handlers = {}
        signal_cancel = Event()
        session = None

        def stop(signum, frame):
            signal_cancel.set()

        try:
            if current_thread() is main_thread():
                for signum in (signal.SIGINT, signal.SIGTERM):
                    handlers[signum] = signal.signal(signum, stop)
            session = self.start_task(task)
            while not session.done.wait(0.01):
                if signal_cancel.is_set():
                    self.cancel()
            assert session.summary is not None
            return session.summary
        finally:
            if session is not None and not session.done.is_set():
                self.cancel()
            for signum, handler in handlers.items():
                signal.signal(signum, handler)

    def close(self) -> None:
        with self.executor.lock:
            self.cancel()
            if self.executor.residual_keys and self._session is not None:
                session = self._session
                now = self._now(session)
                start = len(self.executor.key_events)
                self.executor.disarm_terminal(now)
                self._append_record(session, now, emitted_start=start,
                                    outcome_status=OutcomeStatus.FAILED,
                                    reason=Reason.EXECUTOR_ERROR.value,
                                    warnings=("CLOSE_RELEASE_RETRY",))
            self._closed = True
            if not self.executor.residual_keys:
                atexit.unregister(self.close)

    def __enter__(self) -> LiveRunnerV2:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
