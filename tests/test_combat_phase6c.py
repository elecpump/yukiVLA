"""CPU-only HUD, watchdog and live deployment checks."""

import json
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from yukivla import hk_combat_live as live
from yukivla.combat_config import CombatVLAConfig
from yukivla.combat_hud import CombatHudMonitor, HudState, ThreadSafeSafetyLatch
from yukivla.combat_model import CombatLinearStubEngine
from yukivla.combat_tasks import crossroads_task_spec
from yukivla.contracts import FramePacket, KeyEventType, Source
from yukivla.contracts_v2 import ActionChunk, ActionSpec, KeyTapSpec, PolicyOutput
from yukivla.live_backend import PreflightReport
from yukivla.runtime_v2 import LiveRunnerV2


def scene(hp, scale=1, offset=0):
    frame = np.zeros((720, 1280, 3), np.uint8)
    if hp is not None:
        cv2.circle(frame, (100 + offset, 85), 35, (240,) * 3, 4)
        for i in range(5):
            x = 172 + 33 * i + offset
            frame[53:77, x - 8 : x + 8] = 26
            if i < hp:
                frame[53:67, x - 8 : x + 8] = 250
    return cv2.resize(frame, None, fx=scale, fy=scale) if scale != 1 else frame


@pytest.mark.parametrize("scale", [1, 1.5])
def test_masks(scale):
    hud = CombatHudMonitor()
    for hp in range(5, -1, -1):
        image = scene(hp, scale)
        for _ in range(3):
            snap = hud.update(image)
            if hp >= 2:
                assert snap.state == HudState.DAMAGE_PENDING
                assert not hud.stop_latch.snapshot().stop_requested
        snap = hud.update(image)
        assert snap.hp_masks == hp
        assert snap.hud_visible and not snap.is_black_transition
        if hp <= 2:
            assert hud.stop_latch.snapshot().reason == "STOPPED_LOW_HP"
    assert snap.state == HudState.DEATH_SUSPECTED
    assert hud.summary()["initial_hp"] == 5
    assert hud.summary()["min_hp"] == 0


def test_flashes_dark_room_and_blackout():
    hud = CombatHudMonitor()
    dark, black = scene(4), scene(None)
    for _ in range(30):
        hud.update(dark)
    for flash in (scene(1), black, np.full_like(black, 255)):
        assert hud.update(flash).hp_masks == 4
        assert hud.update(dark).state == HudState.PLAYING
    for _ in range(3):
        assert not hud.update(black).is_black_transition
    assert not hud.stop_latch.snapshot().stop_requested
    assert hud.update(black).state == HudState.TRANSITION
    assert hud.stop_latch.snapshot().reason == "ROOM_TRANSITION"


def test_calibration_and_options():
    latch = ThreadSafeSafetyLatch()
    hud = CombatHudMonitor(
        latch, min_safe_hp=0, hysteresis_frames=1, stop_on_transition=False
    )
    image = scene(1, offset=18)
    hud.calibrate((190, 65), image)
    assert hud.update(image).hp_masks == 1
    for _ in range(16):
        hud.update(scene(None))
    assert not latch.snapshot().stop_requested
    hud.update(scene(0, offset=18))
    assert latch.snapshot().reason == "DEATH_SUSPECTED"
    latch.reset()
    assert not latch.snapshot().stop_requested


def test_unknown_and_noncontiguous():
    hud = CombatHudMonitor()
    image = scene(4)
    image[53:77, 164:180] = 26
    for _ in range(11):
        assert hud.update(image).hp_masks is None
    assert not hud.stop_latch.snapshot().stop_requested
    hud.update(image)
    assert hud.stop_latch.snapshot().reason == "HUD_UNCERTAIN"


def test_further_damage_does_not_delay_stop():
    hud = CombatHudMonitor()
    for hp in (2, 2, 1, 1):
        snap = hud.update(scene(hp))
    assert snap.state == HudState.LOW_HP
    assert hud.stop_latch.snapshot().reason == "STOPPED_LOW_HP"


def test_warmup_history():
    calls = []
    engine = SimpleNamespace(
        config=SimpleNamespace(backend="smolvlm2", history_k=4),
        predict_step=lambda frames, text, reset_cache=False: calls.append(
            (len(frames), reset_cache)
        ),
        reset_cache=lambda: calls.append("reset"),
    )
    live._warmup(engine, "Fight")
    assert calls == [(4, True), (4, False), "reset"]


def test_latency():
    hud = CombatHudMonitor()
    frame = scene(4)
    for _ in range(500):
        hud.update(frame)
    assert hud.summary()["hud_ms_p95"] < 5


class Backend:
    controls_os_keys = True

    def __init__(self):
        self.keys = set()
        self.events = []
        self.image = scene(5)

    def capture_frame(self, i, t):
        return FramePacket(i, t, Source.LIVE, self.image)

    def preflight(self):
        return PreflightReport(*([True] * 7))

    def send_key(self, key, kind):
        self.events.append((key, kind))
        if kind == KeyEventType.KEY_DOWN:
            self.keys.add(key)
        else:
            self.keys.discard(key)

    def is_focused(self):
        return True

    def is_cancelled(self):
        return False

    def is_emergency_stopped(self):
        return False


@pytest.mark.parametrize(
    "reason", ["STOPPED_LOW_HP", "ROOM_TRANSITION", "EXECUTOR_ERROR"]
)
def test_capture_stops_inflight(reason):
    backend = Backend()
    hud = CombatHudMonitor()
    stalled, resume, finished = Event(), Event(), Event()
    unsafe = scene(2 if reason == "STOPPED_LOW_HP" else None)

    def observe(packet):
        if stalled.is_set():
            if reason == "EXECUTOR_ERROR":
                raise ValueError("observer failure")
            hud.update(unsafe)
        else:
            hud.observe(packet)

    def decide(inputs):
        frame = inputs.frames[-1]
        i = inputs.progress_snapshot["decision_id"]
        if backend.keys:
            stalled.set()
            resume.wait(2)
            finished.set()
        expiry = frame.captured_at_ms + 900
        action = ActionSpec(
            ("RIGHT",), (KeyTapSpec("X", 500, "strike"),), "move", expiry
        )
        return PolicyOutput(
            ActionChunk(
                f"chunk{i}", i, frame.frame_id, frame.captured_at_ms, expiry, (action,)
            )
        )

    task = crossroads_task_spec(
        action_timeout_ms=1000,
        inference_timeout_ms=1000,
        decision_timeout_ms=1000,
        total_timeout_ms=3000,
    )
    with LiveRunnerV2(
        backend,
        task,
        SimpleNamespace(decide=decide),
        capture_interval_ms=5,
        safety_latch=hud.stop_latch,
        capture_observer=observe,
    ) as runner:
        session = runner.start_task()
        try:
            assert stalled.wait(1)
            summary = runner.wait(timeout=0.25)
            assert summary.reason == reason
            assert not finished.is_set()
            assert (
                not backend.keys
                and not summary.residual_keys
                and not summary.uncertain_keys
            )
            assert summary.aborted_tap_count == 1
        finally:
            resume.set()
            runner.wait_workers(timeout=2)
        assert session.stale_drops and len(backend.events) == 4


@pytest.mark.parametrize("clean", [True, False])
def test_cli(tmp_path, monkeypatch, capsys, clean):
    engine = CombatLinearStubEngine(CombatVLAConfig(backend="linear_stub"))
    engine.weights.fill(0)
    engine.weights[-1, 7] = 10
    engine.save(tmp_path)
    args = ["--checkpoint", str(tmp_path), "--wasd", "--max-duration-s", "0.45"]
    with pytest.raises(ValueError, match="offline_gate"):
        live.main(args)
    backend = Backend()
    monkeypatch.setattr(live, "Win32Backend", lambda *a, **kw: nullcontext(backend))
    monkeypatch.setattr(live, "resolve_hwnd", lambda **kw: 42)
    monkeypatch.setattr(live, "get_window_identity", lambda h: {"hwnd": h})

    def sample(keys, samples, interval_s):
        assert "A" in keys and "LEFT" not in keys
        return {"verified": samples == 1 or clean, "down_keys": sorted(backend.keys)}

    monkeypatch.setattr(live, "sample_os_keys", sample)
    code = live.main(args + ["--allow-unverified-checkpoint"])
    report = json.loads(capsys.readouterr().out)
    assert report["summary"]["reason"] == "TOTAL_TIMEOUT"
    assert report["summary"]["outcome_status"] == "FAILED"
    assert report["bindings"]["up"] == "W"
    assert report["combat_gate"]["emitted_attacks"] >= 1
    assert report["combat_gate"]["suppressed_attacks"] >= 1
    assert report["hud"]["final_hp"] == 5
    assert report["os_release_verified"] is clean
    assert not backend.keys and code == int(not clean)


def test_cli_threshold_overrides(tmp_path, monkeypatch, capsys):
    engine = CombatLinearStubEngine(CombatVLAConfig(backend="linear_stub"))
    engine.weights.fill(0)
    engine.save(tmp_path)
    with pytest.raises(SystemExit):
        live.main(["--checkpoint", str(tmp_path), "--jump-threshold", "0.45"])
    with pytest.raises(SystemExit):
        live.main(
            [
                "--checkpoint",
                str(tmp_path),
                "--allow-unverified-checkpoint",
                "--jump-threshold",
                "1.5",
            ]
        )
    backend = Backend()
    monkeypatch.setattr(live, "Win32Backend", lambda *a, **kw: nullcontext(backend))
    monkeypatch.setattr(live, "resolve_hwnd", lambda **kw: 42)
    monkeypatch.setattr(live, "get_window_identity", lambda h: {"hwnd": h})
    monkeypatch.setattr(
        live,
        "sample_os_keys",
        lambda keys, samples, interval_s: {"verified": True, "down_keys": []},
    )
    code = live.main(
        [
            "--checkpoint",
            str(tmp_path),
            "--allow-unverified-checkpoint",
            "--max-duration-s",
            "0.25",
            "--jump-threshold",
            "0.42",
            "--attack-threshold",
            "0.38",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert code == 0
    assert report["checkpoint_config"]["jump_threshold"] == pytest.approx(0.42)
    assert report["checkpoint_config"]["attack_threshold"] == pytest.approx(0.38)
