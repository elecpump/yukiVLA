"""Explicit conversion of door tasks and historical logs. No runtime dispatch."""

from dataclasses import fields

from .contracts import (
    ActionIntent, Color, DoorDetection, Observation,
    RunSummary, TaskConfig, TickLogRecord,
)
from .contracts_v2 import (
    ActionSpec, DetectedEntity, KeyTapSpec, LegacyTickFields, RunSummaryV2, SceneObservation,
    TaskSpec, TickLogRecordV2,
)


def task_config_to_v2(config: TaskConfig, *, task_id: str = "legacy_door",
                      instruction: str | None = None) -> TaskSpec:
    timeout = config.obs_stale_timeout_ms
    left, right = config.move_left_key, config.move_right_key
    return TaskSpec(
        task_id=task_id, instruction_id=task_id,
        instruction=(f"Open the {config.target_color} door." if instruction is None
                     else instruction),
        allowed_keys=(left, right, config.interact_key), mutex_key_groups=((left, right),),
        observation_timeout_ms=timeout, decision_timeout_ms=timeout,
        action_timeout_ms=timeout, inference_timeout_ms=timeout,
        confirm_timeout_ms=config.confirm_timeout_ms, total_timeout_ms=config.total_timeout_ms,
        default_tap_hold_ms=config.interact_tap_hold_ms,
        max_interact_attempts=config.max_interact_attempts,
        target_lost_timeout_ms=config.target_lost_timeout_ms, eof_policy=config.eof_policy,
        meta={"legacy_door": {"target_color": config.target_color.value,
                              "align_min": config.align_min, "align_max": config.align_max}},
    )


def task_spec_to_v1(spec: TaskSpec) -> TaskConfig:
    door = (spec.meta or {}).get("legacy_door")
    if (not isinstance(door, dict) or set(door) != {"target_color", "align_min", "align_max"}
            or len(spec.allowed_keys) != 3):
        raise ValueError("expected a legacy door task")
    left, right, interact = spec.allowed_keys
    config = TaskConfig(
        **door, move_left_key=left, move_right_key=right, interact_key=interact,
        obs_stale_timeout_ms=spec.observation_timeout_ms,
        target_lost_timeout_ms=spec.target_lost_timeout_ms,
        confirm_timeout_ms=spec.confirm_timeout_ms, total_timeout_ms=spec.total_timeout_ms,
        max_interact_attempts=spec.max_interact_attempts,
        interact_tap_hold_ms=spec.default_tap_hold_ms, eof_policy=spec.eof_policy,
    )
    if task_config_to_v2(config, task_id=spec.task_id, instruction=spec.instruction) != spec:
        raise ValueError("task contains constraints that v1 cannot represent")
    return config


def observation_to_v2(obs: Observation) -> SceneObservation:
    entities = tuple(DetectedEntity(f"door:{door.color}", door.center_x, bbox=door.bbox,
                                    confidence=door.confidence, meta=door.meta)
                     for door in obs.doors)
    return SceneObservation(
        obs.frame_id, obs.captured_at_ms, obs.source, obs.perception_status,
        obs.perception_error, entities, obs.interact_prompt_visible,
        ("interact",) if obs.interact_prompt_visible else (),
        {"opened_doors": [color.value for color in obs.opened_doors]} if obs.opened_doors else {},
        obs.meta,
    )


def observation_to_v1(obs: SceneObservation) -> Observation:
    data = obs.to_dict()
    doors = tuple(DoorDetection(Color(entity["label"].removeprefix("door:")),
                                entity["center_x"], entity["bbox"],
                                entity["confidence"], entity["meta"])
                  for entity in data["entities"])
    result = Observation(obs.frame_id, obs.captured_at_ms, obs.source, obs.perception_status,
                         obs.perception_error, doors, obs.interact_prompt_visible,
                         data["signals"].get("opened_doors", []), data["meta"])
    if observation_to_v2(result) != obs:
        raise ValueError("scene contains information that v1 cannot represent")
    return result


def intent_to_action_spec(intent: ActionIntent, config: TaskConfig, *,
                          action_id: str, valid_until_ms: int) -> ActionSpec:
    held = ()
    taps = ()
    match ActionIntent(intent):
        case ActionIntent.MOVE_LEFT:
            held = (config.move_left_key,)
        case ActionIntent.MOVE_RIGHT:
            held = (config.move_right_key,)
        case ActionIntent.INTERACT:
            taps = (KeyTapSpec(config.interact_key, config.interact_tap_hold_ms,
                               f"{action_id}:tap", release_held_first=True),)
        case ActionIntent.WAIT:
            pass
    return ActionSpec(held, taps, action_id, valid_until_ms)


def action_spec_to_intent(action: ActionSpec, config: TaskConfig) -> ActionIntent:
    for intent in ActionIntent:
        if action == intent_to_action_spec(intent, config, action_id=action.action_id,
                                           valid_until_ms=action.valid_until_ms):
            return intent
    raise ValueError("action cannot be represented by one v1 intent")


_TICK_ONLY = tuple(f.name for f in fields(LegacyTickFields) if f.name != "schema_version")


def tick_record_to_v2(record: TickLogRecord, config: TaskConfig, *,
                      policy_id: str = "legacy_v1_bt", model_revision: str = "v1") -> TickLogRecordV2:
    captured = None
    if record.frame_id is not None and record.frame_age_ms is not None:
        captured = record.clock_ms - record.frame_age_ms
    action = None
    requested = ()
    if record.action_intent is not None:
        action = intent_to_action_spec(
            record.action_intent, config,
            action_id=f"v1:{record.session_id}:{record.clock_ms}:{record.frame_id}",
            valid_until_ms=(captured if captured is not None else record.clock_ms)
            + config.obs_stale_timeout_ms,
        )
        requested = action.hold_keys + tuple(tap.key for tap in action.taps)
    return TickLogRecordV2(
        task_id=record.task_id, policy_id=policy_id, model_revision=model_revision,
        instruction_id=record.task_id, session_id=record.session_id,
        guard_epoch=record.guard_epoch, clock_ms=record.clock_ms, decision_id=None,
        source_frame_ids=() if captured is None else (record.frame_id,),
        source_capture_times=() if captured is None else (captured,),
        inference_start_ms=None, inference_end_ms=None, chunk_id=None, step_index=None,
        valid_until_ms=action.valid_until_ms if action else None,
        proposed_action=action, accepted_action=None, rejection_reason=None,
        requested_keys=requested, emitted_events=tuple(record.key_events),
        held_keys=tuple(record.held_keys), uncertain_keys=(),
        verifier_result=None, verifier_evidence={}, outcome_status=record.outcome_status,
        reason=record.reason, warnings=tuple(record.warnings),
        legacy_fields=LegacyTickFields(**{name: getattr(record, name) for name in _TICK_ONLY}),
    )


def tick_record_to_v1(record: TickLogRecordV2) -> TickLogRecord:
    if record.legacy_fields is None:
        raise ValueError("expected imported v1 tick")
    legacy = record.legacy_fields.to_dict()
    del legacy["schema_version"]
    return TickLogRecord(
        **legacy, task_id=record.task_id, session_id=record.session_id,
        guard_epoch=record.guard_epoch, clock_ms=record.clock_ms,
        key_events=list(record.emitted_events), held_keys=list(record.held_keys),
        outcome_status=record.outcome_status, reason=record.reason, warnings=list(record.warnings),
    )


def run_summary_to_v2(summary: RunSummary, *, policy_id: str = "legacy_v1_bt",
                      model_revision: str = "v1") -> RunSummaryV2:
    return RunSummaryV2(
        summary.task_id, policy_id, model_revision, summary.task_id, summary.session_id,
        summary.duration_ms, summary.interact_attempts, summary.aborted_tap_count,
        summary.outcome_status, summary.reason, tuple(summary.residual_keys), (), None,
        legacy_v1=True,
    )


def run_summary_to_v1(summary: RunSummaryV2) -> RunSummary:
    if not summary.legacy_v1:
        raise ValueError("expected imported v1 summary")
    return RunSummary(summary.task_id, summary.session_id, summary.duration_ms,
                      summary.interact_attempts, summary.aborted_tap_count,
                      summary.outcome_status, summary.reason, list(summary.residual_keys))

