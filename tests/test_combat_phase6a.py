"""Deterministic combat action, guarded execution, and CPU model regressions."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from yukivla.combat_action import decode_combat_logits_to_chunk
from yukivla.combat_bindings import CombatBindings
from yukivla.combat_config import CombatVLAConfig
from yukivla.combat_execution import AttackGate
from yukivla.combat_model import (
    CombatLinearStubEngine,
    load_combat_checkpoint,
    read_combat_checkpoint_config,
)
from yukivla.combat_policy import CombatPolicy
from yukivla.combat_tasks import crossroads_task_spec
from yukivla.contracts import FramePacket, KeyEventType, Source
from yukivla.contracts_v2 import (
    DecisionToken,
    PolicyInput,
    PolicyOutput,
    validate_action_against_task,
)
from yukivla.executor_v2 import ActionRejected, MultiKeyExecutor
from yukivla.runtime_v2 import FrameRingBuffer, LiveRunnerV2, _SessionV2
from yukivla.vla_model import (
    LinearStubVLAEngine,
    VLAConfig,
    load_vla_checkpoint,
    save_vla_checkpoint,
)

TASK = crossroads_task_spec()
CFG = CombatVLAConfig(backend="linear_stub", horizon_h=1)
DOWN, UP = KeyEventType.KEY_DOWN, KeyEventType.KEY_UP
IMAGE = np.zeros((8, 8, 3), np.uint8)


def decode(i=1, jump=True, attack=True, **kwargs):
    return decode_combat_logits_to_chunk(
        [[0, 0, 5]],
        [[0, 0, 5]],
        [0 if jump else -5],
        [0 if attack else -5],
        task=TASK,
        decision_id=i,
        source_frame_id=i,
        source_captured_at_ms=0,
        **kwargs,
    )[0]


def token(i):
    return DecisionToken(1, 0, i, i, 0, 0)


class Backend:
    focused = True
    emergency = cancelled = False
    fail = None

    def __init__(self):
        self.keys = set()

    def send_key(self, key, kind):
        if kind == DOWN:
            self.keys.add(key)
        else:
            self.keys.discard(key)
        if self.fail == (key, kind):
            self.fail = None
            raise RuntimeError("send failed after dispatch")

    def is_focused(self):
        return self.focused

    def is_emergency_stopped(self):
        return self.emergency

    def is_cancelled(self):
        return self.cancelled


@pytest.fixture
def live():
    backend = Backend()
    clock = SimpleNamespace(ms=0)
    policy = CombatPolicy(CombatLinearStubEngine(CFG))
    runner = LiveRunnerV2(
        backend,
        TASK,
        policy,
        clock_ns=lambda: clock.ms * 1000000,
        executor_factory=policy.executor_factory,
    )
    sid, *_ = runner.executor.start_session()
    session = _SessionV2(sid, 0, TASK, FrameRingBuffer())
    runner._session = session

    def submit(i, *, deadline=None, **flags):
        chunk = decode(i, **flags)
        if deadline is not None:
            chunk = replace(
                chunk, steps=(replace(chunk.steps[0], valid_until_ms=deadline),)
            )
        return runner.submit_decision(
            session, token(i), PolicyOutput(chunk), None, 0, clock.ms
        )

    def advance(ms):
        clock.ms = ms
        with runner.executor.lock:
            runner._protection_round_locked(session)

    yield runner, submit, advance
    runner.close()


def test_hold_and_release_during_attack(live):
    r, send, tick = live
    assert send(1)
    assert r.held_keys == {"RIGHT", "DOWN", "Z", "X"}
    assert not r.records[-1].accepted_action.taps[0].release_held_first
    tick(10)
    assert send(2)
    assert len(r.key_events) == 4
    tick(20)
    assert send(3, jump=False)
    assert r.held_keys == {"RIGHT", "DOWN", "X"}
    tick(44)
    assert r.executor.attack_active
    tick(45)
    assert r.held_keys == {"RIGHT", "DOWN"}
    assert [(e.key, e.type, e.at_ms) for e in r.key_events[4:]] == [
        ("Z", UP, 20),
        ("X", UP, 45),
    ]
    assert r.executor.suppressed_attacks == 2


@pytest.mark.parametrize("cooldown,boundary", [(260, 267), (0, 95)])
def test_actual_completed_sends(cooldown, boundary):
    g = AttackGate(config=replace(CFG, attack_cooldown_ms=cooldown))
    g.start_session()

    def apply(i, now):
        return g.apply_action(
            token(i), replace(decode(i).steps[0], valid_until_ms=500), TASK, now
        )

    g.event_clock_ms = lambda: 7
    assert apply(1, 0)
    g.event_clock_ms = lambda: 60
    g.complete_due_taps(50)
    assert (g.last_down_ms, g.last_up_ms) == (7, 60)
    assert not apply(2, boundary - 1)
    g.event_clock_ms = lambda: boundary
    assert apply(3, boundary)
    assert g.emitted_attacks == 2


def test_fallback_still_releases_jump(live):
    r, send, tick = live
    assert send(1, attack=False)
    tick(10)
    assert send(2, jump=False, deadline=54)
    assert r.held_keys == {"RIGHT", "DOWN"}
    assert r.records[-1].proposed_action.taps and not r.records[-1].accepted_action.taps
    assert r.executor.fallback_holds_only_commits == 1
    assert r.executor.last_down_ms is None
    assert send(3, deadline=55)
    assert r.executor.emitted_attacks == 1
    generic = MultiKeyExecutor()
    generic.start_session()
    with pytest.raises(ActionRejected, match="INSUFFICIENT"):
        generic.apply_action(
            token(1), replace(decode().steps[0], valid_until_ms=44), TASK, 0
        )


def test_rejections_and_epoch():
    g = AttackGate()
    g.start_session()
    a = decode().steps[0]
    with pytest.raises(ActionRejected, match="EXPIRED"):
        g.apply_action(token(1), a, TASK, 250)
    g.pause_stale(251)
    assert g.resume_armed()
    with pytest.raises(ActionRejected, match="UNAUTHORIZED"):
        g.apply_action(token(2), replace(a, valid_until_ms=270), TASK, 252)
    assert not g.key_events and g.last_down_ms is None and g.rejected_attacks == 2
    assert g.apply_action(
        replace(token(3), guard_epoch=1), replace(a, valid_until_ms=400), TASK, 253
    )
    g.bump_policy_generation(254)
    assert not g.held_keys
    with pytest.raises(ActionRejected):
        g.apply_action(replace(token(4), guard_epoch=1), a, TASK, 255)


def test_old_and_expired_decisions(live):
    r, send, tick = live
    tick(2)
    assert not send(1, deadline=1)
    assert not r.key_events
    assert send(3, attack=False, jump=False)
    assert not send(2)
    assert r.held_keys == {"RIGHT", "DOWN"}
    tick(250)
    assert not send(4)
    assert not r.held_keys and r.executor.emitted_attacks == 0


@pytest.mark.parametrize(
    "control", ["focused", "cancelled", "emergency", "cancel", "down_error", "up_error"]
)
def test_terminal_cleanup(live, control):
    r, send, tick = live
    if control == "down_error":
        r.backend.fail = ("X", DOWN)
        assert not send(1)
        assert r.executor.last_down_ms is None
    else:
        assert send(1)
        if control == "cancel":
            r.cancel()
        elif control == "up_error":
            r.backend.fail = ("X", UP)
        else:
            setattr(r.backend, control, control != "focused")
        tick(45)
    assert not r.running
    assert (
        not r.executor.residual_keys
        and not r.executor.active_taps
        and not r.backend.keys
    )


@pytest.mark.parametrize("keys", TASK.mutex_key_groups)
def test_mutex(keys):
    with pytest.raises(ValueError, match="exclusive"):
        validate_action_against_task(replace(decode().steps[0], hold_keys=keys), TASK)


@pytest.mark.parametrize("key", ["left", "f8", "F9", "F10", "esc", "invalid"])
def test_invalid_physical_keys(key):
    with pytest.raises(ValueError):
        CombatBindings(attack=key)


def test_same_weights_remap_and_sessions():
    b = CombatBindings(left="a", right="d", up="w", down="s", jump="j", attack="k")
    assert CombatBindings.from_dict(b.to_dict()) == b
    with pytest.raises(ValueError):
        b.allowed_keys(enable_focus=True)
    e = CombatLinearStubEngine(CFG)
    e.weights[:] = 0
    e.weights[-1] = [0, 0, 5, 0, 0, 5, 1, 1]
    for bindings in (CombatBindings(), b):
        task = crossroads_task_spec(bindings=bindings)
        p = CombatPolicy(e, bindings)
        s = p.for_session()
        packet = FramePacket(1, 0, Source.LIVE, IMAGE)
        inputs = PolicyInput(task, task.instruction, frames=(packet,))
        step = s.decide(inputs).action_chunk.steps[0]
        assert (
            s.decide(
                replace(inputs, progress_snapshot={"health": 0})
            ).action_chunk.steps[0]
            == step
        )
        assert not p.last_telemetry and not s.last_telemetry["cache_hit"]
        g = s.executor_factory(None)
        g.start_session()
        g.apply_action(token(1), step, task, 0)
        assert {bindings.resolve_physical_to_logical(k) for k in g.held_keys} == {
            "RIGHT",
            "DOWN",
            "JUMP",
            "ATTACK",
        }
        assert bindings.resolve_logical_to_physical("attack") == step.taps[0].key


@pytest.mark.parametrize(
    "dash,focus", [(False, False), (True, False), (False, True), (True, True)]
)
def test_optional_heads(dash, focus):
    cfg = replace(CFG, enable_dash=dash, enable_focus=focus)
    assert cfg.logits_per_step == 8 + dash + focus
    e = CombatLinearStubEngine(cfg)
    e.weights[:] = 0
    p = CombatPolicy(e)
    task = crossroads_task_spec(enable_dash=dash, enable_focus=focus)
    keys = (
        p.decide(
            PolicyInput(
                task, task.instruction, frames=(FramePacket(1, 0, Source.LIVE, IMAGE),)
            )
        )
        .action_chunk.steps[0]
        .hold_keys
    )
    assert ("C" in keys) == dash and ("A" in keys) == focus
    result = e.train_step(
        [[IMAGE]], ["test"], {k: [[1]] for k in ("move", "aim", *cfg.binary_heads)}
    )
    assert ("dash_loss" in result) == dash and ("focus_loss" in result) == focus


def test_mask_and_boost():
    e = CombatLinearStubEngine(replace(CFG, offline_gate_passed=True))
    e.weights[:] = 0
    result = e.train_step(
        [[IMAGE]],
        ["fight"],
        {"move": [[2]], "aim": [[1]], "jump": [[-1]], "attack": [[1]]},
        masks={"jump": [[0]]},
        class_weights={"move": [1, 1, 2]},
        aim_at_attack_weight=3,
    )
    assert result["move_loss"] == pytest.approx(2 * np.log(3))
    assert result["aim_loss"] == pytest.approx(3 * np.log(3))
    assert result["jump_loss"] == 0 and not e.weights[:, 6].any()
    assert not e.config.offline_gate_passed


def test_checkpoint_families(tmp_path):
    a, b = tmp_path / "combat", tmp_path / "dirt"
    e = CombatLinearStubEngine(CFG)
    e.save(a)
    assert read_combat_checkpoint_config(a) == CFG
    np.testing.assert_array_equal(e.weights, CombatLinearStubEngine.load(a).weights)
    with pytest.raises(ValueError):
        load_combat_checkpoint(a, require_live_gate=True)
    v = LinearStubVLAEngine(VLAConfig(backend="linear_stub"))
    save_vla_checkpoint(v, b)
    np.testing.assert_array_equal(v.weights, load_vla_checkpoint(b).weights)
    with pytest.raises(ValueError):
        load_combat_checkpoint(b)
    with pytest.raises(FileNotFoundError):
        load_vla_checkpoint(a)
    with pytest.raises(ValueError):
        VLAConfig.from_json(CFG.to_json())
    with pytest.raises(ValueError):
        CombatVLAConfig.from_json(v.config.to_json())


@pytest.mark.parametrize(
    "patch",
    [
        {"max_commit_steps": 2},
        {"enable_focus": 1},
        {"schema_version": True},
        {"jump_threshold": float("nan")},
        {"history_k": 0},
        {"attack_cooldown_ms": -1},
        {"extra": 1},
        {"schema_family": "v2"},
    ],
)
def test_schema(patch):
    assert CombatVLAConfig.from_json(CFG.to_json()) == CFG
    with pytest.raises(ValueError):
        CombatVLAConfig.from_dict(CFG.to_dict() | patch)


@pytest.mark.parametrize("bad", [[np.nan], [np.inf], [[0]], [1, 2]])
def test_invalid_logits(bad):
    with pytest.raises(ValueError):
        decode_combat_logits_to_chunk(
            [[1, 2, 3]],
            [[1, 2, 3]],
            [0],
            bad,
            task=TASK,
            decision_id=1,
            source_frame_id=1,
            source_captured_at_ms=0,
        )


def test_live_policy_cache_context_and_input_isolation():
    class Probe(CombatLinearStubEngine):
        def predict_step(self, frames, instruction, *, reset_cache=False):
            assert instruction == "fight"
            self.seen = [int(f[0, 0, 0]) for f in frames]
            *heads, timing = super().predict_step(frames, instruction)
            timing["cache_hit"] = not reset_cache
            return *heads, timing

    p = CombatPolicy(Probe(CFG))

    def decide(i, session):
        frames = tuple(FramePacket(j, j, Source.LIVE, IMAGE + j) for j in (i - 1, i))
        p.decide(
            PolicyInput(
                TASK,
                "fight",
                frames=frames,
                progress_snapshot={"session_id": session, "hp": i},
            )
        )
        return p.last_telemetry["cache_hit"]

    assert not decide(2, 1)
    assert decide(5, 1) and p.engine.seen == [2, 5]
    assert not decide(6, 2)
    assert not decide(6, 2)
    assert not p.for_session().last_telemetry


def test_new_session_resets_attack_clock_and_discards_old_callback():
    g = AttackGate()
    g.start_session()
    step = decode().steps[0]
    (old,) = g.apply_action(token(1), step, TASK, 100)
    g.disarm_terminal(110)
    g.start_session()
    assert g.last_down_ms is None and g.last_up_ms is None
    (new,) = g.apply_action(replace(token(1), session_id=2), step, TASK, 0)
    assert not g.complete_tap(old, 145)
    assert g.complete_tap(new, 45)


def test_invalid_attack_cannot_be_hidden_by_fallback():
    g = AttackGate()
    g.start_session()
    step = decode().steps[0]
    with pytest.raises(ActionRejected, match="disallowed"):
        g.apply_action(
            token(1), step, replace(TASK, allowed_keys=TASK.allowed_keys[:-1]), 240
        )
    assert not g.key_events and not g.fallback_holds_only_commits
