"""Session-local vision history. Timing and actuator state stay outside the network."""

from .combat_action import decode_combat_logits_to_chunk
from .combat_bindings import DEFAULT_BINDINGS
from .combat_execution import AttackGate
from .contracts import Source
from .contracts_v2 import PolicyInput, PolicyOutput
from .vla_action import format_vla_instruction


class CombatPolicy:
    def __init__(self, engine, bindings=DEFAULT_BINDINGS):
        self.engine = engine
        self.bindings = bindings
        cfg = engine.config
        bindings.allowed_keys(
            enable_dash=cfg.enable_dash, enable_focus=cfg.enable_focus
        )
        self.reset()

    @property
    def executor_factory(self):
        """Use LiveRunnerV2(..., executor_factory=policy.executor_factory)."""
        return AttackGate.factory(self.engine.config, self.bindings)

    def require_live_gate(self):
        if not self.engine.config.offline_gate_passed:
            raise ValueError("live combat requires offline_gate_passed=True")

    def for_session(self):
        return type(self)(self.engine.for_session(), self.bindings)

    def reset(self):
        self.engine.reset_cache()
        self._history = ()
        self._context = None
        self._telemetry = {}

    @property
    def last_telemetry(self):
        return self._telemetry.copy()

    def decide(self, inputs: PolicyInput) -> PolicyOutput:
        if not inputs.frames:
            raise ValueError("frames required")
        cfg = self.engine.config
        k = cfg.history_k
        frames = inputs.frames[-k:]
        latest = frames[-1]
        text = format_vla_instruction(inputs.instruction)
        context = (inputs.progress_snapshot.get("session_id"), text, latest.source)
        reset = context != self._context
        if not reset:
            last = self._history[-1]
            reset = (
                latest.frame_id <= last.frame_id
                or not 0
                <= latest.captured_at_ms - last.captured_at_ms
                <= inputs.task.observation_timeout_ms
            )
            if (
                not reset
                and k > 1
                and latest.source == Source.LIVE
                and (len(frames) < k or frames[-2].frame_id > last.frame_id)
            ):
                frames = (*self._history[1:], latest)
        frames = (frames[0],) * (k - len(frames)) + tuple(frames)
        if not reset:
            reset = any(
                (a.frame_id, a.captured_at_ms) != (b.frame_id, b.captured_at_ms)
                for a, b in zip(self._history[1:], frames[:-1])
            )
        move, aim, *binary, self._telemetry = self.engine.predict_step(
            [f.image for f in frames], text, reset_cache=reset
        )
        self._history = frames
        self._context = context
        chunk, info = decode_combat_logits_to_chunk(
            move,
            aim,
            **{
                name + "_logits": x
                for name, x in zip(cfg.binary_heads, binary, strict=True)
            },
            config=cfg,
            bindings=self.bindings,
            task=inputs.task,
            decision_id=inputs.progress_snapshot.get("decision_id", latest.frame_id),
            source_frame_id=latest.frame_id,
            source_captured_at_ms=latest.captured_at_ms,
        )
        return PolicyOutput(chunk, confidence=info["confidence"])
