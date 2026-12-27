"""Image and instruction policy. Runtime identifiers never enter the model."""

from copy import copy

from .contracts import Source
from .contracts_v2 import PolicyInput, PolicyOutput
from .vla_action import CausalUpCooldown, format_vla_instruction


class VLAPolicy:
    def __init__(self, engine):
        self.engine = engine
        self.reset()

    def require_live_gate(self):
        if not self.engine.config.offline_gate_passed:
            raise ValueError("live VLA requires offline_gate_passed=True")

    def for_session(self):
        """Keep worker-local tracking and caches while sharing inference weights."""
        policy = copy(self)
        policy.engine = self.engine.for_session()
        policy.reset()
        return policy

    def reset(self):
        self.engine.reset_cache()
        self._cooldown = CausalUpCooldown()
        self._previous = None
        self._last_encoded_frame = None
        self._history = ()
        self._telemetry = {}

    @property
    def last_telemetry(self):
        return self._telemetry.copy()

    def decide(self, inputs: PolicyInput) -> PolicyOutput:
        if not inputs.frames:
            raise ValueError("frames required")
        cfg = self.engine.config
        frames = inputs.frames[-cfg.history_k :]
        latest = frames[-1]
        t = latest.captured_at_ms
        session = inputs.progress_snapshot.get("session_id")
        instruction = format_vla_instruction(inputs.instruction)
        last = self._last_encoded_frame
        if (
            cfg.history_k > 1
            and latest.source == Source.LIVE
            and last is not None
            and last.source == Source.LIVE
            and self._previous[1:] == (session, instruction)
            and latest.frame_id > last.frame_id
            and 0 < t - last.captured_at_ms <= inputs.task.observation_timeout_ms
            and (len(frames) < cfg.history_k or frames[-2].frame_id > last.frame_id)
        ):
            frames = (*self._history, latest)
        ids = tuple((f.frame_id, f.captured_at_ms) for f in frames)
        ids = (ids[0],) * (cfg.history_k - len(ids)) + ids
        reset = self._previous is None
        if not reset:
            prev, old_session, old_text = self._previous
            delta = t - prev[-1][1]
            reset = (
                latest.frame_id <= prev[-1][0]
                or session != old_session
                or not 0 <= delta <= inputs.task.observation_timeout_ms
                or instruction != old_text
                or ids[:-1] != prev[1:]
            )
        d, u, telemetry = self.engine.predict_step(
            [f.image for f in frames], instruction, reset_cache=reset
        )
        self._previous = ids, session, instruction
        self._last_encoded_frame = latest
        self._history = tuple(frames[1 - cfg.history_k :]) if cfg.history_k > 1 else ()
        self._telemetry = telemetry
        if reset:
            self._cooldown.reset()
        chunk, info = self._cooldown.decode(
            d,
            u,
            cooldown_ms=cfg.up_cooldown_ms,
            task=inputs.task,
            decision_id=inputs.progress_snapshot.get("decision_id", latest.frame_id),
            source_frame_id=latest.frame_id,
            source_captured_at_ms=t,
            max_commit_steps=cfg.max_commit_steps,
            up_threshold=cfg.up_threshold,
        )
        return PolicyOutput(chunk, confidence=info["confidence"])
