"""Versioned policy, verification and audit contracts."""

from dataclasses import dataclass, field, fields
from enum import StrEnum
import json
import math
from types import UnionType
from typing import Protocol, Self, get_args, get_origin

from .contracts import (
    ActionIntent, Color, EOFPolicy, ExecutorGuardState, FramePacket, KeyEvent,
    OutcomeStatus, PerceptionStatus, Phase, Source, TaskOutcome,
    _integer, _object, _string, _unit, load_json,
)


class _FrozenDict(dict):
    def _readonly(self, *args, **kwargs):
        raise TypeError("read-only JSON object")

    __setitem__ = __delitem__ = update = clear = pop = popitem = setdefault = __ior__ = _readonly


def _freeze(value):
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise ValueError("JSON object keys must be strings")
        return _FrozenDict((key, _freeze(item)) for key, item in value.items())
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    if value is None or isinstance(value, str) or type(value) in (bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise ValueError("expected finite JSON data")


def _check(kind, value, name, *, wire=False):
    """Validate the closed set of field types used below, including nested arrays."""
    if get_origin(kind) is UnionType:  # T | None
        if value is None:
            return None
        kind = get_args(kind)[0]
    if get_origin(kind) is tuple:
        if not isinstance(value, list if wire else (tuple, list)):
            raise ValueError(f"{name} must be an array")
        item_type = get_args(kind)[0]
        return tuple(_check(item_type, item, name, wire=wire) for item in value)
    if kind is dict:
        return _freeze(_object(value))
    if kind is int:
        _integer(value, name)
    elif kind is float:
        _unit(value, name)
    elif kind is str:
        _string(value, name)
    elif issubclass(kind, StrEnum):
        return kind(value)
    elif wire and kind is KeyEvent:
        if set(_object(value)) != {f.name for f in fields(KeyEvent)}:
            raise ValueError("invalid KeyEvent fields")
        return KeyEvent(**value)
    elif wire and issubclass(kind, _Contract):
        return kind.from_dict(value)
    elif type(value) is not kind:
        raise ValueError(f"invalid {name}")
    return value


@dataclass(frozen=True, slots=True, kw_only=True)
class _Contract:
    schema_version: int = 2

    def __post_init__(self) -> None:
        if self.schema_version != 2:
            raise ValueError("schema_version must be 2")
        for f in fields(self):
            object.__setattr__(self, f.name, _check(f.type, getattr(self, f.name), f.name))

    def to_dict(self) -> dict:
        return load_json(self.to_json())

    def to_json(self) -> str:
        return json.dumps(self, default=lambda obj: {f.name: getattr(obj, f.name)
                                                    for f in fields(obj)},
                          allow_nan=False, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        if set(_object(data)) != {f.name for f in fields(cls)}:
            raise ValueError(f"{cls.__name__} requires exactly the documented fields")
        return cls(**{f.name: _check(f.type, data[f.name], f.name, wire=True)
                      for f in fields(cls)})

    @classmethod
    def from_json(cls, text: str) -> Self:
        return cls.from_dict(load_json(text))


def _unique(keys: tuple[str, ...], name: str = "keys") -> None:
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate {name}")


@dataclass(frozen=True, slots=True)
class DeadlineBudget(_Contract):
    observation_timeout_ms: int
    decision_timeout_ms: int
    action_timeout_ms: int
    inference_timeout_ms: int

    def __post_init__(self) -> None:
        _Contract.__post_init__(self)
        for f in fields(DeadlineBudget):
            _integer(getattr(self, f.name), f.name, 1)


@dataclass(frozen=True, slots=True)
class TaskSpec(DeadlineBudget):
    task_id: str
    instruction: str
    instruction_id: str
    allowed_keys: tuple[str, ...]
    mutex_key_groups: tuple[tuple[str, ...], ...]
    confirm_timeout_ms: int
    total_timeout_ms: int
    default_tap_hold_ms: int
    max_interact_attempts: int
    target_lost_timeout_ms: int
    eof_policy: EOFPolicy
    meta: dict | None = None

    def __post_init__(self) -> None:
        DeadlineBudget.__post_init__(self)
        for name in ("confirm_timeout_ms", "total_timeout_ms", "default_tap_hold_ms",
                     "max_interact_attempts", "target_lost_timeout_ms"):
            _integer(getattr(self, name), name, 1)
        if not self.allowed_keys:
            raise ValueError("allowed_keys cannot be empty")
        _unique(self.allowed_keys)
        for group in self.mutex_key_groups:
            _unique(group)
            if len(group) < 2 or not set(group).issubset(self.allowed_keys):
                raise ValueError("mutex group requires at least two allowed keys")


@dataclass(frozen=True, slots=True)
class DecisionToken(_Contract):
    session_id: int
    guard_epoch: int
    decision_id: int
    source_frame_id: int
    source_captured_at_ms: int
    policy_generation: int

    def is_authorized(self, session_id: int, guard_epoch: int, policy_generation: int) -> bool:
        _integer(session_id, "session_id")
        _integer(guard_epoch, "guard_epoch")
        _integer(policy_generation, "policy_generation")
        return (self.session_id, self.guard_epoch, self.policy_generation) == (
            session_id, guard_epoch, policy_generation)

    def is_newer_than(self, previous: Self) -> bool:
        return (self.session_id == previous.session_id
                and self.guard_epoch == previous.guard_epoch
                and (self.policy_generation, self.decision_id)
                > (previous.policy_generation, previous.decision_id))


@dataclass(frozen=True, slots=True)
class DetectedEntity(_Contract):
    label: str
    center_x: float
    center_y: float | None = None
    bbox: tuple[float, float, float, float] | None = None
    confidence: float | None = None
    meta: dict | None = None

    def __post_init__(self) -> None:
        _Contract.__post_init__(self)
        if self.bbox is not None:
            if len(self.bbox) != 4:
                raise ValueError("bbox must contain four coordinates")
            left, top, right, bottom = self.bbox
            if left > right or top > bottom:
                raise ValueError("bbox bounds are reversed")


@dataclass(frozen=True, slots=True)
class SceneObservation(_Contract):
    frame_id: int
    captured_at_ms: int
    source: Source
    perception_status: PerceptionStatus
    perception_error: str | None
    entities: tuple[DetectedEntity, ...]
    interact_prompt_visible: bool
    prompts: tuple[str, ...]
    signals: dict
    meta: dict | None = None

    def __post_init__(self) -> None:
        _Contract.__post_init__(self)
        if self.perception_status == PerceptionStatus.OK:
            if self.perception_error is not None:
                raise ValueError("ok observation requires null perception_error")
        elif (self.perception_error is None or self.entities or self.prompts
              or self.signals or self.interact_prompt_visible):
            raise ValueError("failed observation requires error and no detections")


@dataclass(frozen=True, slots=True)
class KeyTapSpec(_Contract):
    key: str
    hold_ms: int
    action_id: str
    release_held_first: bool = False

    def __post_init__(self) -> None:
        _Contract.__post_init__(self)
        _integer(self.hold_ms, "hold_ms", 1)


@dataclass(frozen=True, slots=True)
class ActionSpec(_Contract):
    hold_keys: tuple[str, ...]
    taps: tuple[KeyTapSpec, ...]
    action_id: str
    valid_until_ms: int
    meta: dict | None = None

    def __post_init__(self) -> None:
        _Contract.__post_init__(self)
        _unique(self.hold_keys)
        _unique((self.action_id, *(tap.action_id for tap in self.taps)), "action_id")
        _unique(tuple(tap.key for tap in self.taps), "tap keys")
        held = set(self.hold_keys)
        if any(not tap.release_held_first and tap.key in held for tap in self.taps):
            raise ValueError("key cannot be both held and tapped without release_held_first")


@dataclass(frozen=True, slots=True)
class ActionChunk(_Contract):
    chunk_id: str
    decision_id: int
    source_frame_id: int
    source_captured_at_ms: int
    valid_until_ms: int
    steps: tuple[ActionSpec, ...]
    max_commit_steps: int = 2
    meta: dict | None = None

    def __post_init__(self) -> None:
        _Contract.__post_init__(self)
        if not self.steps or not self.max_commit_steps:
            raise ValueError("chunk requires steps and a positive commit cap")
        ids = []
        previous_deadline = self.source_captured_at_ms
        for step in self.steps:
            if not self.source_captured_at_ms < step.valid_until_ms <= self.valid_until_ms:
                raise ValueError("step deadline outside chunk lifetime")
            if step.valid_until_ms < previous_deadline:
                raise ValueError("step deadlines must be non-decreasing")
            previous_deadline = step.valid_until_ms
            ids.append(step.action_id)
            ids.extend(tap.action_id for tap in step.taps)
        _unique(tuple(ids), "action_id")


def validate_action_against_task(action: ActionSpec, task: TaskSpec) -> None:
    def check(keys):
        if not keys.issubset(task.allowed_keys):
            raise ValueError("disallowed key")
        if any(len(keys.intersection(group)) > 1 for group in task.mutex_key_groups):
            raise ValueError("mutually exclusive keys")

    held = set(action.hold_keys)
    check(held)
    for tap in action.taps:
        check({tap.key} if tap.release_held_first else held | {tap.key})


def validate_chunk_against_task(chunk: ActionChunk, task: TaskSpec) -> None:
    for step in chunk.steps:
        validate_action_against_task(step, task)


@dataclass(frozen=True, slots=True)
class PolicyInput:
    """Runtime input passed to a Policy (supports image-only VLA, structured obs, or hybrid)."""

    task: TaskSpec
    instruction: str
    frame_history_meta: tuple[dict, ...] = ()
    observation: SceneObservation | None = None
    progress_snapshot: dict = field(default_factory=dict)
    frames: tuple[FramePacket, ...] = ()
    schema_version: int = 2

    def __post_init__(self) -> None:
        if self.schema_version != 2:
            raise ValueError("schema_version must be 2")
        if type(self.task) is not TaskSpec:
            raise ValueError("invalid task")
        _string(self.instruction, "instruction")
        if self.observation is not None and type(self.observation) is not SceneObservation:
            raise ValueError("invalid observation")
        if not isinstance(self.frames, (tuple, list)) or not all(
                type(frame) is FramePacket for frame in self.frames):
            raise ValueError("frames must be a sequence of FramePacket")
        frames = tuple(self.frames)
        for prev, curr in zip(frames, frames[1:]):
            if curr.frame_id < prev.frame_id or curr.captured_at_ms < prev.captured_at_ms:
                raise ValueError("frame history must be non-decreasing")
        if not frames and self.observation is None:
            raise ValueError("policy input requires at least frames or observation")
        object.__setattr__(self, "frames", frames)
        object.__setattr__(
            self, "frame_history_meta",
            _check(tuple[dict, ...], self.frame_history_meta, "frame_history_meta"),
        )
        object.__setattr__(
            self, "progress_snapshot",
            _check(dict, self.progress_snapshot, "progress_snapshot"),
        )
        reserved = {"outcome_status", "verifier_result", "verifier_evidence", "ground_truth"}
        if any(reserved.intersection(item) for item in (*self.frame_history_meta,
                                                       self.progress_snapshot)):
            raise ValueError("policy input cannot include verifier answers")


@dataclass(frozen=True, slots=True)
class PolicyOutput(_Contract):
    action_chunk: ActionChunk | None
    stop_requested: bool = False
    stop_reason: str | None = None
    confidence: float | None = None
    meta: dict | None = None

    def __post_init__(self) -> None:
        _Contract.__post_init__(self)
        if self.stop_reason is not None and not self.stop_requested:
            raise ValueError("stop_reason requires stop_requested")
        if (self.stop_reason is not None
                and self.stop_reason.strip().upper() in ("SUCCESS", "VERIFIED_SUCCESS")) or (
                self.meta and {"outcome_status", "verifier_result"}.intersection(self.meta)):
            raise ValueError("policy cannot declare an outcome")


class VerificationStatus(StrEnum):
    PENDING = "PENDING"
    VERIFIED_SUCCESS = "VERIFIED_SUCCESS"
    VERIFIED_FAILURE = "VERIFIED_FAILURE"
    INVALID_EVIDENCE = "INVALID_EVIDENCE"


@dataclass(frozen=True, slots=True)
class VerificationInput:
    """Runtime input passed to an independent TaskVerifier."""

    task: TaskSpec
    clock_ms: int
    frame: FramePacket | None = None
    observation: SceneObservation | None = None
    context: dict = field(default_factory=dict)
    schema_version: int = 2

    def __post_init__(self) -> None:
        if self.schema_version != 2:
            raise ValueError("schema_version must be 2")
        if type(self.task) is not TaskSpec:
            raise ValueError("invalid task")
        _integer(self.clock_ms, "clock_ms")
        if self.frame is not None and type(self.frame) is not FramePacket:
            raise ValueError("invalid frame")
        if self.observation is not None and type(self.observation) is not SceneObservation:
            raise ValueError("invalid observation")
        if self.frame is None and self.observation is None:
            raise ValueError("verification input requires frame or observation")
        object.__setattr__(self, "context", _check(dict, self.context, "context"))


@dataclass(frozen=True, slots=True)
class VerificationResult(_Contract):
    status: VerificationStatus
    reason: str | None
    verified_frame_id: int | None
    verified_at_ms: int | None
    evidence: dict

    def __post_init__(self) -> None:
        _Contract.__post_init__(self)
        if self.status == VerificationStatus.VERIFIED_SUCCESS and (
                self.verified_frame_id is None or self.verified_at_ms is None or not self.evidence):
            raise ValueError("verified success requires frame, time and evidence")


class Policy(Protocol):
    def decide(self, inputs: PolicyInput) -> PolicyOutput: ...


class TaskVerifier(Protocol):
    def verify(self, inputs: VerificationInput) -> VerificationResult: ...


def _validate_outcome(status, reason, result, legacy_v1):
    if legacy_v1:
        TaskOutcome(status, reason)
        if result is not None:
            raise ValueError("v1 logs have no independent verifier")
        return
    if (status == OutcomeStatus.RUNNING) != (reason is None):
        raise ValueError("only running outcomes have null reason")
    if status == OutcomeStatus.SUCCESS and (
            result is None or result.status != VerificationStatus.VERIFIED_SUCCESS):
        raise ValueError("success requires independent verification")


@dataclass(frozen=True, slots=True)
class LegacyTickFields(_Contract):
    """Fields needed to reconstruct a v1 tick that lack a native v2 equivalent."""

    frame_id: int | None
    frame_age_ms: int | None
    target_x: float | None
    interact_prompt_visible: bool | None
    opened_doors: tuple[Color, ...] | None
    branch: int | None
    phase: Phase
    guard_state: ExecutorGuardState
    action_intent: ActionIntent | None
    interact_attempts: int
    aborted_tap_count: int

    def __post_init__(self) -> None:
        _Contract.__post_init__(self)
        if self.branch is not None and not 1 <= self.branch <= 6:
            raise ValueError("branch must be in [1, 6]")
        if self.opened_doors is not None:
            _unique(self.opened_doors, "opened_doors")


@dataclass(frozen=True, slots=True)
class TickLogRecordV2(_Contract):
    task_id: str
    policy_id: str
    model_revision: str
    instruction_id: str
    session_id: int
    guard_epoch: int
    clock_ms: int
    decision_id: int | None
    source_frame_ids: tuple[int, ...]
    source_capture_times: tuple[int, ...]
    inference_start_ms: int | None
    inference_end_ms: int | None
    chunk_id: str | None
    step_index: int | None
    valid_until_ms: int | None
    proposed_action: ActionSpec | None
    accepted_action: ActionSpec | None
    rejection_reason: str | None
    requested_keys: tuple[str, ...]
    emitted_events: tuple[KeyEvent, ...]
    held_keys: tuple[str, ...]
    uncertain_keys: tuple[str, ...]
    verifier_result: VerificationResult | None
    verifier_evidence: dict
    outcome_status: OutcomeStatus
    reason: str | None
    warnings: tuple[str, ...]
    legacy_fields: LegacyTickFields | None = None

    def __post_init__(self) -> None:
        _Contract.__post_init__(self)
        _validate_outcome(self.outcome_status, self.reason, self.verifier_result,
                          self.legacy_fields is not None)
        if self.legacy_fields is not None and (
                self.verifier_evidence or self.uncertain_keys or any(value is not None for value in (
                    self.decision_id, self.chunk_id, self.step_index, self.inference_start_ms,
                    self.inference_end_ms, self.accepted_action, self.rejection_reason))):
            raise ValueError("imported v1 tick contains native v2 decisions or evidence")
        if len(self.source_frame_ids) != len(self.source_capture_times):
            raise ValueError("source frames require matching capture times")
        if any(t > self.clock_ms for t in self.source_capture_times):
            raise ValueError("future source capture")
        if self.inference_end_ms is not None and (
                self.inference_start_ms is None or self.inference_end_ms < self.inference_start_ms):
            raise ValueError("invalid inference interval")
        if any(t is not None and t > self.clock_ms
               for t in (self.inference_start_ms, self.inference_end_ms)):
            raise ValueError("future inference timestamp")
        if self.accepted_action is not None and self.proposed_action is None:
            raise ValueError("accepted action requires proposed_action")
        if self.accepted_action is not None and self.rejection_reason is not None:
            raise ValueError("accepted action cannot be rejected")
        for keys in (self.held_keys, self.uncertain_keys):
            _unique(keys)


@dataclass(frozen=True, slots=True)
class RunSummaryV2(_Contract):
    task_id: str
    policy_id: str
    model_revision: str
    instruction_id: str
    session_id: int
    duration_ms: int
    interact_attempts: int
    aborted_tap_count: int
    outcome_status: OutcomeStatus
    reason: str
    residual_keys: tuple[str, ...]
    uncertain_keys: tuple[str, ...]
    verifier_result: VerificationResult | None
    legacy_v1: bool = False

    def __post_init__(self) -> None:
        _Contract.__post_init__(self)
        if self.outcome_status == OutcomeStatus.RUNNING:
            raise ValueError("summary requires terminal outcome")
        _unique(self.residual_keys)
        _unique(self.uncertain_keys)
        if self.legacy_v1 and (self.uncertain_keys or self.instruction_id != self.task_id):
            raise ValueError("incompatible v1 summary provenance")
        _validate_outcome(self.outcome_status, self.reason, self.verifier_result, self.legacy_v1)
