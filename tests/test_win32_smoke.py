"""Unit tests for Win32 window helpers and scaled-frame perception."""

import cv2
import numpy as np
import pytest

from yukivla.contracts import Color, FramePacket, Source
from yukivla.scene_synth import render_scene
from yukivla.vision import perceive
from yukivla.win32_backend import _NAMED_KEYS, Win32Backend, virtual_key
from yukivla.win32_smoke import main as smoke_main
from yukivla.win32_window import _bgr_to_bgra, resolve_hwnd, sample_os_keys, vk_to_key


def test_vk_to_key_round_trips_all_supported_keys():
    for key in [*"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", *_NAMED_KEYS]:
        assert vk_to_key(virtual_key(key)) == key
    assert vk_to_key(0xFF) is None


def test_bgr_to_bgra_preserves_channels_and_sets_opaque_alpha():
    bgr = render_scene({Color.RED: 0.25, Color.BLUE: 0.75}, prompt=True, opened=(Color.RED,))
    bgra = _bgr_to_bgra(bgr)
    assert bgra.shape == (bgr.shape[0], bgr.shape[1], 4)
    assert (bgra[:, :, :3] == bgr).all()
    assert (bgra[:, :, 3] == 255).all()


@pytest.mark.parametrize("scale", [1, 2])
def test_perceive_handles_scaled_live2d_frames(scale):
    bgr = render_scene({Color.RED: 0.2, Color.BLUE: 0.5}, prompt=True, opened=(Color.RED,))
    if scale > 1:
        bgr = cv2.resize(bgr, (bgr.shape[1] * scale, bgr.shape[0] * scale),
                         interpolation=cv2.INTER_NEAREST)
    obs = perceive(FramePacket(1, 0, Source.LIVE, bgr))
    assert obs.perception_status == "ok"
    assert {door.color for door in obs.doors} == {Color.RED, Color.BLUE}
    assert obs.interact_prompt_visible is True
    assert obs.opened_doors == (Color.RED,)


def test_resolve_hwnd_validates_direct_and_title_matches(monkeypatch):
    assert resolve_hwnd(hwnd=1234) == 1234
    with pytest.raises(ValueError, match="invalid hwnd"):
        resolve_hwnd(hwnd=0)
    with pytest.raises(ValueError, match="either hwnd or window_title"):
        resolve_hwnd()

    monkeypatch.setattr(
        "yukivla.win32_window.find_windows",
        lambda needle: [(101, "My Game"), (202, "My Game Helper")] if needle == "game"
        else ([(101, "My Game")] if needle == "exact" else []),
    )
    assert resolve_hwnd(window_title="exact") == 101
    with pytest.raises(ValueError, match="no visible window"):
        resolve_hwnd(window_title="missing")
    with pytest.raises(ValueError, match="multiple windows"):
        resolve_hwnd(window_title="game")


def test_sample_os_keys_marks_unverified_when_query_fails(monkeypatch):
    monkeypatch.setattr(
        "yukivla.win32_window.is_os_key_down",
        lambda vk: (_ for _ in ()).throw(OSError("no desktop")),
    )
    res = sample_os_keys(["LEFT", "RIGHT", "UP"], samples=2, interval_s=0.0)
    assert res["verified"] is False
    assert "no desktop" in res["error"]


def test_win32_backend_rejects_mid_run_client_size_change():
    class ResizeAPI:
        def __init__(self):
            self.img = np.zeros((220, 400, 3), dtype=np.uint8)
        def is_windowed(self, hwnd): return True
        def client_rect(self, hwnd): return (0, 0, 400, 220)
        def dpi_valid(self, hwnd): return True
        def foreground_window(self): return 42
        def capture_client(self, hwnd): return self.img
        def input_allowed(self, hwnd): return True
        def register_emergency_hotkey(self): return True
        def emergency_stopped(self): return False
        def send_input(self, vk, flags): return 1
        def close(self): pass

    api = ResizeAPI()
    backend = Win32Backend(42, api)
    assert backend.preflight().ok
    assert backend.capture_frame(1, 0).image.shape == (220, 400, 3)
    api.img = np.zeros((300, 500, 3), dtype=np.uint8)
    with pytest.raises(OSError, match="client rect changed"):
        backend.capture_frame(2, 50)


def test_probe_cli_fails_when_capture_errors(monkeypatch):
    monkeypatch.setattr(
        "yukivla.win32_smoke.probe_window",
        lambda hwnd, save_png=None: {
            "hwnd": hwnd,
            "preflight_ok": True,
            "all_black": None,
            "capture_error": "PrintWindow failed",
        },
    )
    assert smoke_main(["--hwnd", "42", "--probe"]) == 1

