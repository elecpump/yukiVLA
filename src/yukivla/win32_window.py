"""Lightweight native Win32 2D test window and window-discovery helpers.

Renders Live2DEnv into a real titled Windows window via GDI so Win32Backend can
be smoke-tested end-to-end with real PrintWindow/BitBlt capture, SendInput
delivery, focus changes, and global emergency-stop hotkeys without extra GUI
dependencies.
"""

from __future__ import annotations

from collections.abc import Iterable
import ctypes as C
from ctypes import wintypes as W
import sys
from threading import Event, Lock, Thread
import time

import numpy as np

from .contracts import KeyEventType
from .live_scene import Live2DEnv
from .scene_synth import HEIGHT, WIDTH
from .win32_backend import _BitmapInfo, _BitmapInfoHeader, _NAMED_KEYS, virtual_key

_REVERSE_NAMED_KEYS = {vk: name for name, vk in _NAMED_KEYS.items()}

_WM_DESTROY = 0x0002
_WM_KILLFOCUS = 0x0008
_WM_PAINT = 0x000F
_WM_CLOSE = 0x0010
_WM_KEYDOWN = 0x0100
_WM_KEYUP = 0x0101
_WM_SYSKEYDOWN = 0x0104
_WM_SYSKEYUP = 0x0105
_WM_TIMER = 0x0113

_WS_OVERLAPPED = 0x00000000
_WS_CAPTION = 0x00C00000
_WS_SYSMENU = 0x00080000
_WS_MINIMIZEBOX = 0x00020000
_WS_VISIBLE = 0x10000000
_WS_EX_TOPMOST = 0x00000008
_WINDOW_STYLE = _WS_OVERLAPPED | _WS_CAPTION | _WS_SYSMENU | _WS_MINIMIZEBOX | _WS_VISIBLE

_SW_SHOWNORMAL = 1
_SWP_NOMOVE = 0x0002
_SWP_NOZORDER = 0x0004
_SWP_NOACTIVATE = 0x0010
_SRCCOPY = 0x00CC0020

_LRESULT = C.c_ssize_t
_WNDPROC = C.WINFUNCTYPE(_LRESULT, W.HWND, W.UINT, W.WPARAM, W.LPARAM)
_ENUM_WINDOWS_PROC = C.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)


def vk_to_key(vk: int) -> str | None:
    """Convert a Win32 virtual-key code back to a yukiVLA key name."""
    if 0x41 <= vk <= 0x5A or 0x30 <= vk <= 0x39:
        return chr(vk)
    return _REVERSE_NAMED_KEYS.get(vk)


def _require_windows() -> None:
    if sys.platform != "win32":
        raise OSError("native Win32 window helpers require Windows")


def find_windows(title_substring: str = "") -> list[tuple[int, str]]:
    """List visible top-level windows whose titles contain title_substring."""
    _require_windows()
    user = C.WinDLL("user32", use_last_error=True)
    user.EnumWindows.argtypes = (_ENUM_WINDOWS_PROC, W.LPARAM)
    user.EnumWindows.restype = W.BOOL
    user.IsWindowVisible.argtypes = (W.HWND,)
    user.IsWindowVisible.restype = W.BOOL
    user.GetWindowTextLengthW.argtypes = (W.HWND,)
    user.GetWindowTextLengthW.restype = C.c_int
    user.GetWindowTextW.argtypes = (W.HWND, W.LPWSTR, C.c_int)
    user.GetWindowTextW.restype = C.c_int

    needle = title_substring.casefold()
    matches: list[tuple[int, str]] = []

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not user.IsWindowVisible(hwnd):
            return True
        length = user.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = C.create_unicode_buffer(length + 1)
        user.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
        if not needle or needle in title.casefold():
            matches.append((int(hwnd), title))
        return True

    cb = _ENUM_WINDOWS_PROC(_callback)
    user.EnumWindows(cb, 0)
    return matches


def resolve_hwnd(*, hwnd: int | None = None, window_title: str | None = None) -> int:
    """Resolve a target HWND from an explicit handle or unique title substring."""
    if hwnd is not None:
        if hwnd <= 0:
            raise ValueError(f"invalid hwnd: {hwnd}")
        return hwnd
    if not window_title:
        raise ValueError("either hwnd or window_title must be provided")
    matches = find_windows(window_title)
    if not matches:
        raise ValueError(f"no visible window matched title substring {window_title!r}")
    if len(matches) > 1:
        listing = ", ".join(f"{h} ({t!r})" for h, t in matches[:8])
        raise ValueError(f"multiple windows matched {window_title!r}: {listing}")
    return matches[0][0]


def is_os_key_down(vk: int) -> bool:
    """Return True if Windows currently reports the given virtual key as down."""
    _require_windows()
    user = C.WinDLL("user32", use_last_error=True)
    user.GetAsyncKeyState.argtypes = (C.c_int,)
    user.GetAsyncKeyState.restype = C.c_short
    return bool(user.GetAsyncKeyState(vk) & 0x8000)


def sample_os_keys(keys: Iterable[str], *, samples: int = 3,
                   interval_s: float = 0.02) -> dict:
    """Sample Windows OS key state across bounded repetitions.

    If OS key queries are unavailable on the current platform/session, marks
    verified=False instead of fabricating a clean result.
    """
    key_list = list(dict.fromkeys(keys))
    if samples < 1:
        raise ValueError("samples must be >= 1")
    try:
        vks = [(key, virtual_key(key)) for key in key_list]
        origin = time.monotonic()
        records: list[dict] = []
        for idx in range(samples):
            at_ms = round((time.monotonic() - origin) * 1000)
            down = [key for key, vk in vks if is_os_key_down(vk)]
            records.append({"at_ms": at_ms, "down": down})
            if idx + 1 < samples and interval_s > 0:
                Event().wait(interval_s)
        return {
            "verified": True,
            "keys": key_list,
            "down_keys": records[-1]["down"],
            "ever_down_keys": sorted({k for rec in records for k in rec["down"]}),
            "samples": records,
        }
    except Exception as exc:
        return {
            "verified": False,
            "keys": key_list,
            "down_keys": [],
            "ever_down_keys": [],
            "samples": [],
            "error": str(exc),
        }


def get_window_identity(hwnd: int) -> dict:
    """Return read-only Win32 window identity metadata (hwnd, pid, title, client_rect)."""
    _require_windows()
    user = C.WinDLL("user32", use_last_error=True)
    user.SetThreadDpiAwarenessContext.argtypes = (W.HANDLE,)
    user.SetThreadDpiAwarenessContext.restype = W.HANDLE
    user.GetWindowThreadProcessId.argtypes = (W.HWND, C.POINTER(W.DWORD))
    user.GetWindowThreadProcessId.restype = W.DWORD
    user.GetWindowTextLengthW.argtypes = (W.HWND,)
    user.GetWindowTextLengthW.restype = C.c_int
    user.GetWindowTextW.argtypes = (W.HWND, W.LPWSTR, C.c_int)
    user.GetWindowTextW.restype = C.c_int
    user.GetClientRect.argtypes = (W.HWND, C.POINTER(W.RECT))
    user.GetClientRect.restype = W.BOOL

    pid = W.DWORD()
    user.GetWindowThreadProcessId(hwnd, C.byref(pid))
    length = user.GetWindowTextLengthW(hwnd)
    title = ""
    if length > 0:
        buf = C.create_unicode_buffer(length + 1)
        user.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
    prev = user.SetThreadDpiAwarenessContext(C.c_void_p(-4))
    rect = W.RECT()
    try:
        rect_ok = bool(user.GetClientRect(hwnd, C.byref(rect)))
    finally:
        if prev:
            user.SetThreadDpiAwarenessContext(prev)
    client_rect = [rect.left, rect.top, rect.right, rect.bottom] if rect_ok else None
    return {
        "hwnd": int(hwnd),
        "pid": int(pid.value),
        "title": title,
        "client_rect": client_rect,
    }


class _WndClassExW(C.Structure):
    _fields_ = [
        ("cbSize", W.UINT),
        ("style", W.UINT),
        ("lpfnWndProc", _WNDPROC),
        ("cbClsExtra", C.c_int),
        ("cbWndExtra", C.c_int),
        ("hInstance", W.HINSTANCE),
        ("hIcon", W.HICON),
        ("hCursor", W.HICON),
        ("hbrBackground", W.HBRUSH),
        ("lpszMenuName", W.LPCWSTR),
        ("lpszClassName", W.LPCWSTR),
        ("hIconSm", W.HICON),
    ]


class _PaintStruct(C.Structure):
    _fields_ = [
        ("hdc", W.HDC),
        ("fErase", W.BOOL),
        ("rcPaint", W.RECT),
        ("fRestore", W.BOOL),
        ("fIncUpdate", W.BOOL),
        ("rgbReserved", W.BYTE * 32),
    ]


class _Msg(C.Structure):
    _fields_ = [
        ("hwnd", W.HWND),
        ("message", W.UINT),
        ("wParam", W.WPARAM),
        ("lParam", W.LPARAM),
        ("time", W.DWORD),
        ("pt", W.POINT),
        ("lPrivate", W.DWORD),
    ]


def _bgr_to_bgra(bgr: np.ndarray) -> np.ndarray:
    height, width = bgr.shape[:2]
    bgra = np.empty((height, width, 4), dtype=np.uint8)
    bgra[:, :, :3] = bgr
    bgra[:, :, 3] = 255
    return bgra


class Live2DWindow:
    """Real Win32 GDI window hosting a Live2DEnv on a background UI thread."""

    _class_counter = 0
    _class_lock = Lock()

    def __init__(self, env: Live2DEnv | None = None, *,
                 title: str = "yukiVLA Live2D Smoke Test",
                 scale: int = 1,
                 position: tuple[int, int] = (120, 120),
                 refresh_ms: int = 16,
                 topmost: bool = True):
        if scale < 1:
            raise ValueError("scale must be >= 1")
        self._env_lock = Lock()
        self._env = env or Live2DEnv()
        self.title = title
        self.scale = scale
        self.position = position
        self.refresh_ms = refresh_ms
        self.topmost = topmost
        self.client_width = WIDTH * scale
        self.client_height = HEIGHT * scale
        self.hwnd: int = 0
        self._ready = Event()
        self._painted = Event()
        self._closed = Event()
        self._startup_error: BaseException | None = None
        self._thread: Thread | None = None
        self._wndproc_ref: _WNDPROC | None = None
        self._key_log: list[tuple[str, KeyEventType]] = []
        self._user = None
        self._gdi = None
        self._kernel = None

    @property
    def env(self) -> Live2DEnv:
        with self._env_lock:
            return self._env

    @property
    def key_log(self) -> list[tuple[str, KeyEventType]]:
        with self._env_lock:
            return list(self._key_log)

    def set_env(self, env: Live2DEnv) -> None:
        with self._env_lock:
            self._env = env
            self._key_log.clear()
        if self.hwnd and self._user is not None:
            self._user.InvalidateRect(self.hwnd, None, False)

    def _bind_win32(self) -> None:
        _require_windows()
        u = C.WinDLL("user32", use_last_error=True)
        g = C.WinDLL("gdi32", use_last_error=True)
        k = C.WinDLL("kernel32", use_last_error=True)

        u.SetThreadDpiAwarenessContext.argtypes = (W.HANDLE,)
        u.SetThreadDpiAwarenessContext.restype = W.HANDLE
        u.RegisterClassExW.argtypes = (C.POINTER(_WndClassExW),)
        u.RegisterClassExW.restype = W.ATOM
        u.UnregisterClassW.argtypes = (W.LPCWSTR, W.HINSTANCE)
        u.UnregisterClassW.restype = W.BOOL
        u.AdjustWindowRectEx.argtypes = (C.POINTER(W.RECT), W.DWORD, W.BOOL, W.DWORD)
        u.AdjustWindowRectEx.restype = W.BOOL
        u.CreateWindowExW.argtypes = (
            W.DWORD, W.LPCWSTR, W.LPCWSTR, W.DWORD,
            C.c_int, C.c_int, C.c_int, C.c_int,
            W.HWND, W.HMENU, W.HINSTANCE, W.LPVOID,
        )
        u.CreateWindowExW.restype = W.HWND
        u.GetClientRect.argtypes = (W.HWND, C.POINTER(W.RECT))
        u.GetClientRect.restype = W.BOOL
        u.GetWindowRect.argtypes = (W.HWND, C.POINTER(W.RECT))
        u.GetWindowRect.restype = W.BOOL
        u.SetWindowPos.argtypes = (W.HWND, W.HWND, C.c_int, C.c_int, C.c_int, C.c_int, W.UINT)
        u.SetWindowPos.restype = W.BOOL
        u.ShowWindow.argtypes = (W.HWND, C.c_int)
        u.ShowWindow.restype = W.BOOL
        u.UpdateWindow.argtypes = (W.HWND,)
        u.UpdateWindow.restype = W.BOOL
        u.SetForegroundWindow.argtypes = (W.HWND,)
        u.SetForegroundWindow.restype = W.BOOL
        u.BringWindowToTop.argtypes = (W.HWND,)
        u.BringWindowToTop.restype = W.BOOL
        u.GetForegroundWindow.argtypes = ()
        u.GetForegroundWindow.restype = W.HWND
        u.SetTimer.argtypes = (W.HWND, C.c_size_t, W.UINT, C.c_void_p)
        u.SetTimer.restype = C.c_size_t
        u.KillTimer.argtypes = (W.HWND, C.c_size_t)
        u.KillTimer.restype = W.BOOL
        u.InvalidateRect.argtypes = (W.HWND, C.POINTER(W.RECT), W.BOOL)
        u.InvalidateRect.restype = W.BOOL
        u.BeginPaint.argtypes = (W.HWND, C.POINTER(_PaintStruct))
        u.BeginPaint.restype = W.HDC
        u.EndPaint.argtypes = (W.HWND, C.POINTER(_PaintStruct))
        u.EndPaint.restype = W.BOOL
        u.GetMessageW.argtypes = (C.POINTER(_Msg), W.HWND, W.UINT, W.UINT)
        u.GetMessageW.restype = C.c_int
        u.TranslateMessage.argtypes = (C.POINTER(_Msg),)
        u.TranslateMessage.restype = W.BOOL
        u.DispatchMessageW.argtypes = (C.POINTER(_Msg),)
        u.DispatchMessageW.restype = _LRESULT
        u.DefWindowProcW.argtypes = (W.HWND, W.UINT, W.WPARAM, W.LPARAM)
        u.DefWindowProcW.restype = _LRESULT
        u.PostMessageW.argtypes = (W.HWND, W.UINT, W.WPARAM, W.LPARAM)
        u.PostMessageW.restype = W.BOOL
        u.PostQuitMessage.argtypes = (C.c_int,)
        u.PostQuitMessage.restype = None
        u.DestroyWindow.argtypes = (W.HWND,)
        u.DestroyWindow.restype = W.BOOL

        g.StretchDIBits.argtypes = (
            W.HDC, C.c_int, C.c_int, C.c_int, C.c_int,
            C.c_int, C.c_int, C.c_int, C.c_int,
            C.c_void_p, C.POINTER(_BitmapInfo), W.UINT, W.DWORD,
        )
        g.StretchDIBits.restype = C.c_int

        k.GetModuleHandleW.argtypes = (W.LPCWSTR,)
        k.GetModuleHandleW.restype = W.HMODULE

        self._user = u
        self._gdi = g
        self._kernel = k

    def _paint(self, hwnd: int) -> None:
        ps = _PaintStruct()
        hdc = self._user.BeginPaint(hwnd, C.byref(ps))
        if not hdc:
            return
        try:
            with self._env_lock:
                env = self._env
            bgr = env.render()
            bgra = np.ascontiguousarray(_bgr_to_bgra(bgr))
            src_h, src_w = bgra.shape[:2]
            rect = W.RECT()
            self._user.GetClientRect(hwnd, C.byref(rect))
            dst_w = max(1, rect.right - rect.left)
            dst_h = max(1, rect.bottom - rect.top)
            info = _BitmapInfo()
            info.header = _BitmapInfoHeader(
                C.sizeof(_BitmapInfoHeader), src_w, -src_h, 1, 32, 0, 0, 0, 0, 0, 0
            )
            self._gdi.StretchDIBits(
                hdc, 0, 0, dst_w, dst_h, 0, 0, src_w, src_h,
                bgra.ctypes.data, C.byref(info), 0, _SRCCOPY,
            )
            self._painted.set()
        finally:
            self._user.EndPaint(hwnd, C.byref(ps))

    def _wndproc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        if msg == _WM_PAINT:
            self._paint(hwnd)
            return 0
        if msg == _WM_TIMER:
            self._user.InvalidateRect(hwnd, None, False)
            return 0
        if msg == _WM_KEYDOWN:
            if not (lparam & (1 << 30)):
                key = vk_to_key(int(wparam))
                if key is not None:
                    with self._env_lock:
                        self._key_log.append((key, KeyEventType.KEY_DOWN))
                        self._env.send_key(key, KeyEventType.KEY_DOWN)
                    self._user.InvalidateRect(hwnd, None, False)
            return 0
        if msg == _WM_KEYUP:
            key = vk_to_key(int(wparam))
            if key is not None:
                with self._env_lock:
                    self._key_log.append((key, KeyEventType.KEY_UP))
                    self._env.send_key(key, KeyEventType.KEY_UP)
                self._user.InvalidateRect(hwnd, None, False)
            return 0
        if msg in (_WM_SYSKEYDOWN, _WM_SYSKEYUP) and int(wparam) == _NAMED_KEYS["F10"]:
            return 0
        if msg == _WM_KILLFOCUS:
            # Release window-local held keys on focus loss just like real games.
            with self._env_lock:
                for held in sorted(self._env.held_keys):
                    self._env.send_key(held, KeyEventType.KEY_UP)
            return 0
        if msg == _WM_CLOSE:
            self._user.KillTimer(hwnd, 1)
            self._user.DestroyWindow(hwnd)
            return 0
        if msg == _WM_DESTROY:
            self._user.PostQuitMessage(0)
            return 0
        return self._user.DefWindowProcW(hwnd, msg, wparam, lparam)

    def _ui_loop(self) -> None:
        class_name = None
        hinstance = None
        try:
            self._bind_win32()
            self._user.SetThreadDpiAwarenessContext(C.c_void_p(-4))
            hinstance = self._kernel.GetModuleHandleW(None)
            with Live2DWindow._class_lock:
                Live2DWindow._class_counter += 1
                class_name = f"yukiVLA_Live2D_{Live2DWindow._class_counter}"
            self._wndproc_ref = _WNDPROC(self._wndproc)
            wc = _WndClassExW()
            wc.cbSize = C.sizeof(_WndClassExW)
            wc.lpfnWndProc = self._wndproc_ref
            wc.hInstance = hinstance
            wc.lpszClassName = class_name
            if not self._user.RegisterClassExW(C.byref(wc)):
                raise C.WinError(C.get_last_error())

            ex_style = _WS_EX_TOPMOST if self.topmost else 0
            rect = W.RECT(0, 0, self.client_width, self.client_height)
            self._user.AdjustWindowRectEx(C.byref(rect), _WINDOW_STYLE, False, ex_style)
            win_w = rect.right - rect.left
            win_h = rect.bottom - rect.top
            hwnd = self._user.CreateWindowExW(
                ex_style, class_name, self.title, _WINDOW_STYLE,
                self.position[0], self.position[1], win_w, win_h,
                None, None, hinstance, None,
            )
            if not hwnd:
                raise C.WinError(C.get_last_error())
            self.hwnd = int(hwnd)

            # Ensure exact physical client dimensions even on scaled displays.
            client = W.RECT()
            window = W.RECT()
            self._user.GetClientRect(hwnd, C.byref(client))
            self._user.GetWindowRect(hwnd, C.byref(window))
            dw = self.client_width - (client.right - client.left)
            dh = self.client_height - (client.bottom - client.top)
            if dw or dh:
                self._user.SetWindowPos(
                    hwnd, None, 0, 0,
                    (window.right - window.left) + dw,
                    (window.bottom - window.top) + dh,
                    _SWP_NOMOVE | _SWP_NOZORDER | _SWP_NOACTIVATE,
                )

            self._user.ShowWindow(hwnd, _SW_SHOWNORMAL)
            self._user.UpdateWindow(hwnd)
            self._user.BringWindowToTop(hwnd)
            self._user.SetForegroundWindow(hwnd)
            self._user.SetTimer(hwnd, 1, self.refresh_ms, None)
            self._ready.set()

            msg = _Msg()
            while self._user.GetMessageW(C.byref(msg), None, 0, 0) > 0:
                self._user.TranslateMessage(C.byref(msg))
                self._user.DispatchMessageW(C.byref(msg))
        except BaseException as exc:
            self._startup_error = exc
            self._ready.set()
        finally:
            if class_name and hinstance and self._user is not None:
                self._user.UnregisterClassW(class_name, hinstance)
            self._closed.set()

    def start(self, timeout: float = 5.0) -> int:
        if self._thread is not None:
            raise RuntimeError("window already started")
        self._thread = Thread(target=self._ui_loop, daemon=True, name="win32-live2d-window")
        self._thread.start()
        if not self._ready.wait(timeout):
            raise TimeoutError("timed out waiting for Win32 window creation")
        if self._startup_error is not None:
            raise self._startup_error
        self._painted.wait(1.0)
        return self.hwnd

    def is_focused(self) -> bool:
        return bool(self.hwnd and self._user is not None
                    and self._user.GetForegroundWindow() == self.hwnd)

    def focus(self, timeout: float = 1.0) -> bool:
        if not self.hwnd or self._user is None:
            return False
        if self.is_focused():
            return True
        self._user.ShowWindow(self.hwnd, _SW_SHOWNORMAL)
        self._user.BringWindowToTop(self.hwnd)
        self._user.SetForegroundWindow(self.hwnd)
        deadline = timeout
        step = 0.02
        waited = 0.0
        while waited <= deadline:
            if self.is_focused():
                return True
            Event().wait(step)
            waited += step
        return self.is_focused()

    def close(self) -> None:
        if self.hwnd and self._user is not None and not self._closed.is_set():
            self._user.PostMessageW(self.hwnd, _WM_CLOSE, 0, 0)
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self.hwnd = 0

    def __enter__(self) -> Live2DWindow:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
