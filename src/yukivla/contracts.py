"""Data contracts and strict JSON input validation."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from enum import StrEnum
import json
import math
from pathlib import PurePath, PureWindowsPath
from typing import Any, Self

import numpy as np


class Color(StrEnum):
    RED = "red"
    BLUE = "blue"


class Source(StrEnum):
    REPLAY = "replay"
    LIVE = "live"


class PerceptionStatus(StrEnum):
    OK = "ok"
    FAILED = "failed"


class EOFPolicy(StrEnum):
    STOP_ON_EOF = "stop_on_eof"
    ADVANCE_TO_TIMEOUT = "advance_to_timeout"


class Phase(StrEnum):
    INIT = "INIT"
    MOVING = "MOVING"
    WAITING_PROMPT = "WAITING_PROMPT"
    WAITING_CONFIRM = "WAITING_CONFIRM"
    RETRY_PENDING = "RETRY_PENDING"
    TARGET_LOST_WAIT = "TARGET_LOST_WAIT"
    PAUSED_STALE = "PAUSED_STALE"
    PAUSED_PERCEPTION_FAILED = "PAUSED_PERCEPTION_FAILED"
    TERMINATED = "TERMINATED"


class ActionIntent(StrEnum):
    MOVE_LEFT = "MOVE_LEFT"
    MOVE_RIGHT = "MOVE_RIGHT"
    WAIT = "WAIT"
    INTERACT = "INTERACT"


class OutcomeStatus(StrEnum):
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"


class Reason(StrEnum):
    DOOR_OPENED = "DOOR_OPENED"
    USER_CANCELLED = "USER_CANCELLED"
    EMERGENCY_STOP = "EMERGENCY_STOP"
    TARGET_LOST_TIMEOUT = "TARGET_LOST_TIMEOUT"
    CONFIRM_TIMEOUT = "CONFIRM_TIMEOUT"
    TOTAL_TIMEOUT = "TOTAL_TIMEOUT"
    WINDOW_FOCUS_LOST = "WINDOW_FOCUS_LOST"
    EXECUTOR_ERROR = "EXECUTOR_ERROR"
    REPLAY_EOF = "REPLAY_EOF"
    TIMELINE_INVALID = "TIMELINE_INVALID"


class EventType(StrEnum):
    OBSERVATION = "observation"
    CLOCK_TICK = "clock_tick"
    CONTROL = "control"


class ControlAction(StrEnum):
    CANCEL = "cancel"
    FOCUS_LOST = "focus_lost"
    EMERGENCY_STOP = "emergency_stop"
    INJECT_EXECUTOR_FAULT = "inject_executor_fault"


class FaultPoint(StrEnum):
    ON_PRESS = "on_press"
    ON_RELEASE = "on_release"
    ON_TAP_PRESS = "on_tap_press"
    ON_TAP_RELEASE = "on_tap_release"


class ExecutorGuardState(StrEnum):
    ARMED = "ARMED"
    PAUSED_STALE = "PAUSED_STALE"
    DISARMED_TERMINAL = "DISARMED_TERMINAL"


class KeyEventType(StrEnum):
    KEY_DOWN = "KEY_DOWN"
    KEY_UP = "KEY_UP"


def _integer(value: Any, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _number(value: Any, name: str) -> None:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a number")


def _unit(value: Any, name: str) -> None:
    _number(value, name)
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")


def _string(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")


def _meta(value: Any) -> None:
    if value is not None and not isinstance(value, dict):
        raise ValueError("meta must be an object")


def _array(value: Any, name: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    return value


def _object(value: Any) -> dict:
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonfinite JSON number: {value}")


def _parse_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        _reject_constant(value)
    return number


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def load_json(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_constant, parse_float=_parse_float,
                      object_pairs_hook=_unique_object)


def dump_json(value: Any) -> str:
    return json.dumps(asdict(value), allow_nan=False, ensure_ascii=False)


def validate_bgr_image(image: np.ndarray) -> None:
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or image.size == 0):
        raise ValueError("image must be a nonempty BGR uint8 pixel matrix")


@dataclass(frozen=True, slots=True, eq=False)
class FramePacket:
    frame_id: int
    captured_at_ms: int
    source: Source
    image: np.ndarray

    def __post_init__(self) -> None:
        _integer(self.frame_id, "frame_id")
        _integer(self.captured_at_ms, "captured_at_ms")
        object.__setattr__(self, "source", Source(self.source))
        validate_bgr_image(self.image)


@dataclass(frozen=True, slots=True)
class AnnotatedDoor:
    color: Color
    center_x: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "color", Color(self.color))
        _unit(self.center_x, "center_x")

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        if set(_object(data)) != {"color", "center_x"}:
            raise ValueError("annotated door requires exactly color and center_x")
        return cls(**data)


@dataclass(frozen=True, slots=True)
class Stage2Annotation:
    frame_id: int
    captured_at_ms: int
    image_path: str
    doors: tuple[AnnotatedDoor, ...]
    interact_prompt_visible: bool
    opened_doors: tuple[Color, ...]

    def __post_init__(self) -> None:
        _integer(self.frame_id, "frame_id")
        _integer(self.captured_at_ms, "captured_at_ms")
        _string(self.image_path, "image_path")
        if (not self.image_path.strip() or "\x00" in self.image_path
                or PurePath(self.image_path).is_absolute()
                or PureWindowsPath(self.image_path).anchor):
            raise ValueError("image_path must be a nonempty relative path")
        if not isinstance(self.doors, (list, tuple)) or not all(
                isinstance(door, AnnotatedDoor) for door in self.doors):
            raise ValueError("doors must be an array of AnnotatedDoor objects")
        if len({door.color for door in self.doors}) != len(self.doors):
            raise ValueError("doors must not contain duplicate colors")
        if type(self.interact_prompt_visible) is not bool:
            raise ValueError("interact_prompt_visible must be boolean")
        if not isinstance(self.opened_doors, (list, tuple)):
            raise ValueError("opened_doors must be an array")
        colors = tuple(Color(color) for color in self.opened_doors)
        if len(set(colors)) != len(colors):
            raise ValueError("opened_doors must not contain duplicates")
        object.__setattr__(self, "doors", tuple(self.doors))
        object.__setattr__(self, "opened_doors", colors)

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        if set(_object(data)) != {field.name for field in fields(cls)}:
            raise ValueError("Stage2Annotation requires exactly the documented fields")
        data = data.copy()
        data["doors"] = tuple(AnnotatedDoor.from_dict(door)
                              for door in _array(data["doors"], "doors"))
        data["opened_doors"] = _array(data["opened_doors"], "opened_doors")
        return cls(**data)

    @classmethod
    def from_json(cls, text: str) -> Self:
        return cls.from_dict(load_json(text))

    @staticmethod
    def validate_sequence(annotations: Iterable["Stage2Annotation"]) -> tuple["Stage2Annotation", ...]:
        result = tuple(annotations)
        seen = set()
        previous = -1
        for annotation in result:
            if annotation.frame_id in seen:
                raise ValueError("duplicate frame_id")
            if annotation.captured_at_ms < previous:
                raise ValueError("captured_at_ms regression")
            seen.add(annotation.frame_id)
            previous = annotation.captured_at_ms
        return result


@dataclass(frozen=True, slots=True)
class TaskConfig:
    target_color: Color = Color.BLUE
    move_left_key: str = "A"
    move_right_key: str = "D"
    interact_key: str = "E"
    align_min: float = 0.45
    align_max: float = 0.55
    obs_stale_timeout_ms: int = 200
    target_lost_timeout_ms: int = 2000
    confirm_timeout_ms: int = 1000
    max_interact_attempts: int = 2
    total_timeout_ms: int = 15000
    interact_tap_hold_ms: int = 50
    eof_policy: EOFPolicy = EOFPolicy.STOP_ON_EOF

    def __post_init__(self) -> None:
        object.__setattr__(self, "target_color", Color(self.target_color))
        object.__setattr__(self, "eof_policy", EOFPolicy(self.eof_policy))
        for name in ("obs_stale_timeout_ms", "target_lost_timeout_ms",
                     "confirm_timeout_ms", "max_interact_attempts",
                     "total_timeout_ms", "interact_tap_hold_ms"):
            _integer(getattr(self, name), name, 1)
        keys = (self.move_left_key, self.move_right_key, self.interact_key)
        for key in keys:
            _string(key, "key")
        if len(set(keys)) != 3:
            raise ValueError("the three keys must be distinct")
        _unit(self.align_min, "align_min")
        _unit(self.align_max, "align_max")
        if self.align_min > self.align_max:
            raise ValueError("align_min must not exceed align_max")

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        if set(_object(data)) != {field.name for field in fields(cls)}:
            raise ValueError("TaskConfig requires exactly the documented fields")
        return cls(**data)


@dataclass(frozen=True, slots=True)
class DoorDetection:
    color: Color
    center_x: float
    bbox: tuple[float, float, float, float] | None = None
    confidence: float | None = None
    meta: dict | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "color", Color(self.color))
        # The observation entrance, not the individual detection, downgrades
        # an invalid coordinate so the entire frame can be consumed.
        _number(self.center_x, "center_x")
        if self.bbox is not None:
            if not isinstance(self.bbox, (list, tuple)) or len(self.bbox) != 4:
                raise ValueError("bbox must contain four coordinates")
            for coordinate in self.bbox:
                _unit(coordinate, "bbox coordinate")
            left, top, right, bottom = self.bbox
            if left > right or top > bottom:
                raise ValueError("bbox bounds are reversed")
            object.__setattr__(self, "bbox", tuple(self.bbox))
        if self.confidence is not None:
            _unit(self.confidence, "confidence")
        _meta(self.meta)


@dataclass(frozen=True, slots=True)
class Observation:
    frame_id: int
    captured_at_ms: int
    source: Source
    perception_status: PerceptionStatus
    perception_error: str | None
    doors: tuple[DoorDetection, ...]
    interact_prompt_visible: bool
    opened_doors: tuple[Color, ...]
    meta: dict | None = None

    def __post_init__(self) -> None:
        _integer(self.frame_id, "frame_id")
        _integer(self.captured_at_ms, "captured_at_ms")
        object.__setattr__(self, "source", Source(self.source))
        status = PerceptionStatus(self.perception_status)
        object.__setattr__(self, "perception_status", status)
        if type(self.interact_prompt_visible) is not bool:
            raise ValueError("interact_prompt_visible must be boolean")
        if not isinstance(self.doors, (list, tuple)):
            raise ValueError("doors must be an array")
        if not all(isinstance(door, DoorDetection) for door in self.doors):
            raise ValueError("doors must contain DoorDetection objects")
        if not isinstance(self.opened_doors, (list, tuple)):
            raise ValueError("opened_doors must be an array")
        colors = tuple(Color(color) for color in self.opened_doors)
        object.__setattr__(self, "doors", tuple(self.doors))
        object.__setattr__(self, "opened_doors", colors)
        _meta(self.meta)
        if status == PerceptionStatus.OK:
            if self.perception_error is not None:
                raise ValueError("ok observation requires null perception_error")
            if any(not 0 <= door.center_x <= 1 for door in self.doors):
                self._fail("INVALID_COORDINATE")
            elif len({door.color for door in self.doors}) != len(self.doors):
                self._fail("DUPLICATE_DOOR_COLOR")
            elif len(set(colors)) != len(colors):
                raise ValueError("opened_doors must not contain duplicates")
        else:
            _string(self.perception_error, "perception_error")
            self._fail(self.perception_error)

    def _fail(self, error: str) -> None:
        object.__setattr__(self, "perception_status", PerceptionStatus.FAILED)
        object.__setattr__(self, "perception_error", error)
        object.__setattr__(self, "doors", ())
        object.__setattr__(self, "opened_doors", ())
        object.__setattr__(self, "interact_prompt_visible", False)

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        data = _object(data).copy()
        data["doors"] = tuple(DoorDetection(**_object(door))
                              for door in _array(data["doors"], "doors"))
        data["opened_doors"] = tuple(_array(data["opened_doors"], "opened_doors"))
        return cls(**data)

    def target_x(self, color: Color) -> float | None:
        return next((door.center_x for door in self.doors if door.color == color), None)


@dataclass(frozen=True, slots=True)
class TaskProgress:
    started_at_ms: int = 0
    last_processed_frame_id: int | None = None
    last_valid_captured_at_ms: int | None = None
    interact_attempts: int = 0
    aborted_tap_count: int = 0
    last_interact_frame_id: int | None = None
    last_interact_submitted_at_ms: int | None = None
    last_interact_completed_at_ms: int | None = None
    waiting_confirm: bool = False
    target_lost_elapsed_ms: int = 0
    target_lost_anchor_ms: int | None = None
    phase: Phase = Phase.INIT

    def __post_init__(self) -> None:
        for name in ("started_at_ms", "interact_attempts", "aborted_tap_count",
                     "target_lost_elapsed_ms"):
            _integer(getattr(self, name), name)
        for name in ("last_processed_frame_id", "last_valid_captured_at_ms",
                     "last_interact_frame_id", "last_interact_submitted_at_ms",
                     "last_interact_completed_at_ms", "target_lost_anchor_ms"):
            value = getattr(self, name)
            if value is not None:
                _integer(value, name)
        if type(self.waiting_confirm) is not bool:
            raise ValueError("waiting_confirm must be boolean")
        object.__setattr__(self, "phase", Phase(self.phase))


@dataclass(frozen=True, slots=True)
class TaskOutcome:
    status: OutcomeStatus = OutcomeStatus.RUNNING
    reason: Reason | None = None

    def __post_init__(self) -> None:
        status = OutcomeStatus(self.status)
        reason = Reason(self.reason) if self.reason is not None else None
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "reason", reason)
        allowed = {
            OutcomeStatus.RUNNING: {None},
            OutcomeStatus.SUCCESS: {Reason.DOOR_OPENED},
            OutcomeStatus.CANCELLED: {Reason.USER_CANCELLED, Reason.EMERGENCY_STOP},
            OutcomeStatus.FAILED: {
                Reason.TARGET_LOST_TIMEOUT, Reason.CONFIRM_TIMEOUT,
                Reason.TOTAL_TIMEOUT, Reason.WINDOW_FOCUS_LOST,
                Reason.EXECUTOR_ERROR, Reason.REPLAY_EOF, Reason.TIMELINE_INVALID,
            },
        }
        if reason not in allowed[status]:
            raise ValueError("incompatible outcome status and reason")


@dataclass(frozen=True, slots=True)
class TerminalSignal(TaskOutcome):
    def __post_init__(self) -> None:
        TaskOutcome.__post_init__(self)
        if self.reason not in (Reason.DOOR_OPENED, Reason.TARGET_LOST_TIMEOUT):
            raise ValueError("invalid tree terminal signal")


@dataclass(frozen=True, slots=True)
class ReplayEvent:
    at_ms: int
    event_type: EventType
    observation: Observation | None = None
    action: ControlAction | None = None
    fault_point: FaultPoint | None = None

    def __post_init__(self) -> None:
        _integer(self.at_ms, "at_ms")
        kind = EventType(self.event_type)
        object.__setattr__(self, "event_type", kind)
        if kind == EventType.OBSERVATION:
            if (not isinstance(self.observation, Observation)
                    or self.observation.source != Source.REPLAY
                    or self.action is not None or self.fault_point is not None):
                raise ValueError("observation event requires a replay observation")
        elif kind == EventType.CLOCK_TICK:
            if any(value is not None for value in
                   (self.observation, self.action, self.fault_point)):
                raise ValueError("clock_tick has no additional fields")
        else:
            if self.observation is not None:
                raise ValueError("control cannot contain observation")
            action = ControlAction(self.action)
            object.__setattr__(self, "action", action)
            if action == ControlAction.INJECT_EXECUTOR_FAULT:
                object.__setattr__(self, "fault_point", FaultPoint(self.fault_point))
            elif self.fault_point is not None:
                raise ValueError("fault_point requires inject_executor_fault")

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        data = _object(data).copy()
        kind = EventType(data["event_type"])
        expected = {"at_ms", "event_type"}
        if kind == EventType.OBSERVATION:
            expected.add("observation")
        elif kind == EventType.CONTROL:
            expected.add("action")
            if data.get("action") == ControlAction.INJECT_EXECUTOR_FAULT:
                expected.add("fault_point")
        if set(data) != expected:
            raise ValueError("invalid ReplayEvent fields")
        if kind == EventType.OBSERVATION:
            data["observation"] = Observation.from_dict(data["observation"])
        return cls(**data)


@dataclass(frozen=True, slots=True)
class KeyEvent:
    at_ms: int
    key: str
    type: KeyEventType
    ok: bool

    def __post_init__(self) -> None:
        _integer(self.at_ms, "at_ms")
        _string(self.key, "key")
        object.__setattr__(self, "type", KeyEventType(self.type))
        if type(self.ok) is not bool:
            raise ValueError("ok must be boolean")


@dataclass(frozen=True, slots=True)
class TickLogRecord:
    task_id: str
    session_id: int
    guard_epoch: int
    clock_ms: int
    frame_id: int | None
    frame_age_ms: int | None
    target_x: float | None
    interact_prompt_visible: bool | None
    opened_doors: list[Color] | None
    branch: int | None
    phase: Phase
    guard_state: ExecutorGuardState
    action_intent: ActionIntent | None
    key_events: list[KeyEvent]
    held_keys: list[str]
    interact_attempts: int
    aborted_tap_count: int
    outcome_status: OutcomeStatus
    reason: Reason | None
    warnings: list[str]

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str):
            raise ValueError("task_id must be a string")
        for name in ("session_id", "guard_epoch", "clock_ms", "interact_attempts",
                     "aborted_tap_count"):
            _integer(getattr(self, name), name)
        for name in ("frame_id", "frame_age_ms"):
            value = getattr(self, name)
            if value is not None:
                _integer(value, name)
        if self.target_x is not None:
            _unit(self.target_x, "target_x")
        if self.interact_prompt_visible is not None and type(self.interact_prompt_visible) is not bool:
            raise ValueError("interact_prompt_visible must be boolean or null")
        if self.opened_doors is not None:
            colors = [Color(color) for color in _array(self.opened_doors, "opened_doors")]
            if len(set(colors)) != len(colors):
                raise ValueError("opened_doors must not contain duplicates")
            object.__setattr__(self, "opened_doors", colors)
        if self.branch is not None:
            _integer(self.branch, "branch", 1)
            if self.branch > 6:
                raise ValueError("branch must be in [1, 6]")
        object.__setattr__(self, "phase", Phase(self.phase))
        object.__setattr__(self, "guard_state", ExecutorGuardState(self.guard_state))
        if self.action_intent is not None:
            object.__setattr__(self, "action_intent", ActionIntent(self.action_intent))
        if not all(isinstance(event, KeyEvent) for event in _array(self.key_events, "key_events")):
            raise ValueError("key_events must contain KeyEvent objects")
        for name in ("held_keys", "warnings"):
            for value in _array(getattr(self, name), name):
                _string(value, name)
        outcome = TaskOutcome(self.outcome_status, self.reason)
        object.__setattr__(self, "outcome_status", outcome.status)
        object.__setattr__(self, "reason", outcome.reason)


@dataclass(frozen=True, slots=True)
class RunSummary:
    task_id: str
    session_id: int
    duration_ms: int
    interact_attempts: int
    aborted_tap_count: int
    outcome_status: OutcomeStatus
    reason: Reason | None
    residual_keys: list[str]

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str):
            raise ValueError("task_id must be a string")
        for name in ("session_id", "duration_ms", "interact_attempts", "aborted_tap_count"):
            _integer(getattr(self, name), name)
        outcome = TaskOutcome(self.outcome_status, self.reason)
        if outcome.status == OutcomeStatus.RUNNING:
            raise ValueError("summary requires a terminal outcome")
        object.__setattr__(self, "outcome_status", outcome.status)
        object.__setattr__(self, "reason", outcome.reason)
        for key in _array(self.residual_keys, "residual_keys"):
            _string(key, "residual key")
