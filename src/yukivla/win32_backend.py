"""Win32 live backend with an injectable API and lazy ctypes loading.

The native provider targets Windows 10 (per-monitor DPI awareness v2) and
registers Ctrl+Alt+F10 as a latched global emergency stop.
"""

from contextlib import contextmanager
import ctypes as C
from ctypes import wintypes as W
import sys
from threading import Event, Thread
from typing import Protocol

import numpy as np

from .contracts import FramePacket, KeyEventType, Source, validate_bgr_image
from .live_backend import PreflightReport


class Win32API(Protocol):
    def is_windowed(self, hwnd: int) -> bool: ...
    def client_rect(self, hwnd: int) -> tuple[int, int, int, int]: ...
    def dpi_valid(self, hwnd: int) -> bool: ...
    def foreground_window(self) -> int: ...
    def capture_client(self, hwnd: int) -> np.ndarray: ...
    def input_allowed(self, hwnd: int) -> bool: ...
    def register_emergency_hotkey(self) -> bool: ...
    def emergency_stopped(self) -> bool: ...
    def send_input(self, vk: int, flags: int) -> int: ...
    def close(self) -> None: ...


KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
_NAMED_KEYS = {
    "BACKSPACE": 0x08, "TAB": 0x09, "ENTER": 0x0D, "SHIFT": 0x10,
    "CTRL": 0x11, "ALT": 0x12, "ESC": 0x1B, "SPACE": 0x20,
    "PAGEUP": 0x21, "PAGEDOWN": 0x22, "END": 0x23, "HOME": 0x24,
    "LEFT": 0x25, "UP": 0x26, "RIGHT": 0x27, "DOWN": 0x28,
    "INSERT": 0x2D, "DELETE": 0x2E,
    **{f"F{i}": 0x6F + i for i in range(1, 25)},
}
_EXTENDED = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E}


def virtual_key(key: str) -> int:
    key = key.upper()
    if len(key) == 1 and ("A" <= key <= "Z" or "0" <= key <= "9"):
        return ord(key)
    if key in _NAMED_KEYS:
        return _NAMED_KEYS[key]
    raise ValueError(f"unsupported Windows key: {key}")


class Win32Backend:
    controls_os_keys = True

    def __init__(self, hwnd: int, api: Win32API | None = None, *, use_scancode: bool = False):
        if not hwnd:
            raise ValueError("a target window handle is required")
        self.hwnd = hwnd
        self.api = api if api is not None else CtypesWin32API(use_scancode=use_scancode)
        self.cancelled = Event()
        self._expected_client_size: tuple[int, int] | None = None

    @staticmethod
    def _check(operation) -> bool:
        try:
            return bool(operation())
        except Exception:
            return False

    def preflight(self) -> PreflightReport:
        rect = None
        try:
            rect = self.api.client_rect(self.hwnd)
            left, top, right, bottom = rect
            rect_ok = left == top == 0 and right > left and bottom > top
        except Exception:
            rect_ok = False

        def capture_ok():
            image = self.api.capture_client(self.hwnd)
            validate_bgr_image(image)
            return rect_ok and image.shape[:2] == (rect[3] - rect[1], rect[2] - rect[0])

        report = PreflightReport(
            self._check(lambda: self.api.is_windowed(self.hwnd)), rect_ok,
            self._check(lambda: self.api.dpi_valid(self.hwnd)),
            self._check(self.is_focused), self._check(capture_ok),
            self._check(lambda: self.api.input_allowed(self.hwnd)),
            self._check(self.api.register_emergency_hotkey),
        )
        if report.ok and rect is not None:
            self._expected_client_size = (rect[3] - rect[1], rect[2] - rect[0])
        return report

    def capture_frame(self, frame_id: int, captured_at_ms: int) -> FramePacket:
        image = self.api.capture_client(self.hwnd)
        validate_bgr_image(image)
        if (self._expected_client_size is not None
                and image.shape[:2] != self._expected_client_size):
            raise OSError(
                f"client rect changed from {self._expected_client_size} to {image.shape[:2]}"
            )
        return FramePacket(frame_id, captured_at_ms, Source.LIVE, image)

    def send_key(self, key: str, event_type: KeyEventType) -> None:
        vk = virtual_key(key)
        flags = KEYEVENTF_EXTENDEDKEY if vk in _EXTENDED else 0
        if KeyEventType(event_type) == KeyEventType.KEY_UP:
            flags |= KEYEVENTF_KEYUP
        elif not self.is_focused():
            raise OSError("target window lost focus before key press")
        if self.api.send_input(vk, flags) != 1:
            raise OSError("SendInput did not insert the requested key event")

    def is_focused(self) -> bool:
        return self.api.foreground_window() == self.hwnd

    def is_emergency_stopped(self) -> bool:
        return self.api.emergency_stopped()

    def is_cancelled(self) -> bool:
        return self.cancelled.is_set()

    def close(self) -> None:
        self.api.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _MouseInput(C.Structure):
    _fields_ = [("dx", W.LONG), ("dy", W.LONG), ("mouseData", W.DWORD),
                ("dwFlags", W.DWORD), ("time", W.DWORD), ("dwExtraInfo", C.c_size_t)]


class _KeyboardInput(C.Structure):
    _fields_ = [("wVk", W.WORD), ("wScan", W.WORD), ("dwFlags", W.DWORD),
                ("time", W.DWORD), ("dwExtraInfo", C.c_size_t)]


class _HardwareInput(C.Structure):
    _fields_ = [("uMsg", W.DWORD), ("wParamL", W.WORD), ("wParamH", W.WORD)]


class _InputUnion(C.Union):
    _fields_ = [("mouse", _MouseInput), ("keyboard", _KeyboardInput),
                ("hardware", _HardwareInput)]


class _Input(C.Structure):
    _fields_ = [("type", W.DWORD), ("value", _InputUnion)]


class _BitmapInfoHeader(C.Structure):
    _fields_ = [("size", W.DWORD), ("width", W.LONG), ("height", W.LONG),
                ("planes", W.WORD), ("bit_count", W.WORD), ("compression", W.DWORD),
                ("size_image", W.DWORD), ("x_pixels_per_meter", W.LONG),
                ("y_pixels_per_meter", W.LONG), ("colors_used", W.DWORD),
                ("colors_important", W.DWORD)]


class _BitmapInfo(C.Structure):
    _fields_ = [("header", _BitmapInfoHeader), ("colors", W.DWORD * 1)]


class _Message(C.Structure):
    _fields_ = [("hwnd", W.HWND), ("message", W.UINT), ("wParam", W.WPARAM),
                ("lParam", W.LPARAM), ("time", W.DWORD), ("pt", W.POINT),
                ("lPrivate", W.DWORD)]


class _SidAndAttributes(C.Structure):
    _fields_ = [("sid", C.c_void_p), ("attributes", W.DWORD)]


class CtypesWin32API:
    def __init__(self, *, use_scancode: bool = False):
        if sys.platform != "win32":
            raise OSError("native Win32 API requires Windows")
        self.use_scancode = use_scancode
        self.user = C.WinDLL("user32", use_last_error=True)
        self.gdi = C.WinDLL("gdi32", use_last_error=True)
        self.kernel = C.WinDLL("kernel32", use_last_error=True)
        self.advapi = C.WinDLL("advapi32", use_last_error=True)
        self._bind_functions()
        self._hotkey_ready = Event()
        self._hotkey_stop = Event()
        self._emergency = Event()
        self._hotkey_registered = False
        self._hotkey_thread: Thread | None = None

    def _bind_functions(self) -> None:
        def bind(lib, name, result, *args):
            func = getattr(lib, name)
            func.restype = result
            func.argtypes = args

        handle, boolean, integer = W.HANDLE, W.BOOL, C.c_int
        ptr = C.c_void_p
        u = self.user
        bind(u, "IsWindow", boolean, handle)
        bind(u, "IsWindowVisible", boolean, handle)
        bind(u, "IsIconic", boolean, handle)
        bind(u, "GetWindowLongW", W.LONG, handle, integer)
        bind(u, "GetClientRect", boolean, handle, C.POINTER(W.RECT))
        bind(u, "GetForegroundWindow", handle)
        bind(u, "GetDpiForWindow", W.UINT, handle)
        bind(u, "SetThreadDpiAwarenessContext", handle, handle)
        bind(u, "GetDC", handle, handle)
        bind(u, "ReleaseDC", integer, handle, handle)
        bind(u, "PrintWindow", boolean, handle, handle, W.UINT)
        bind(u, "MapVirtualKeyW", W.UINT, W.UINT, W.UINT)
        bind(u, "SendInput", W.UINT, W.UINT, C.POINTER(_Input), integer)
        bind(u, "RegisterHotKey", boolean, handle, integer, W.UINT, W.UINT)
        bind(u, "UnregisterHotKey", boolean, handle, integer)
        bind(u, "PeekMessageW", boolean, C.POINTER(_Message), handle, W.UINT, W.UINT, W.UINT)
        bind(u, "GetWindowThreadProcessId", W.DWORD, handle, C.POINTER(W.DWORD))
        bind(u, "OpenInputDesktop", handle, W.DWORD, boolean, W.DWORD)
        bind(u, "CloseDesktop", boolean, handle)
        g = self.gdi
        bind(g, "CreateCompatibleDC", handle, handle)
        bind(g, "CreateDIBSection", handle, handle, C.POINTER(_BitmapInfo),
             W.UINT, C.POINTER(ptr), handle, W.DWORD)
        bind(g, "SelectObject", handle, handle, handle)
        bind(g, "BitBlt", boolean, handle, integer, integer, integer, integer,
             handle, integer, integer, W.DWORD)
        bind(g, "GdiFlush", boolean)
        bind(g, "DeleteObject", boolean, handle)
        bind(g, "DeleteDC", boolean, handle)
        k = self.kernel
        bind(k, "GetCurrentProcess", handle)
        bind(k, "OpenProcess", handle, W.DWORD, boolean, W.DWORD)
        bind(k, "CloseHandle", boolean, handle)
        a = self.advapi
        bind(a, "OpenProcessToken", boolean, handle, W.DWORD, C.POINTER(handle))
        bind(a, "GetTokenInformation", boolean, handle, integer, ptr, W.DWORD,
             C.POINTER(W.DWORD))
        bind(a, "GetSidSubAuthorityCount", C.POINTER(W.BYTE), ptr)
        bind(a, "GetSidSubAuthority", C.POINTER(W.DWORD), ptr, W.DWORD)

    @staticmethod
    def _require(result):
        if not result:
            raise C.WinError(C.get_last_error())
        return result

    @contextmanager
    def _physical_dpi(self):
        previous = self._require(self.user.SetThreadDpiAwarenessContext(C.c_void_p(-4)))
        try:
            yield
        finally:
            self.user.SetThreadDpiAwarenessContext(previous)

    def is_windowed(self, hwnd):
        # Require a visible, non-minimized top-level window with a title frame.
        style = self.user.GetWindowLongW(hwnd, -16)
        return bool(self.user.IsWindow(hwnd) and self.user.IsWindowVisible(hwnd)
                    and not self.user.IsIconic(hwnd) and style & 0x00C00000 == 0x00C00000
                    and not style & 0x40000000)

    def client_rect(self, hwnd):
        with self._physical_dpi():
            rect = W.RECT()
            self._require(self.user.GetClientRect(hwnd, C.byref(rect)))
            return rect.left, rect.top, rect.right, rect.bottom

    def dpi_valid(self, hwnd):
        with self._physical_dpi():
            return self.user.GetDpiForWindow(hwnd) > 0

    def foreground_window(self):
        return self.user.GetForegroundWindow()

    def capture_client(self, hwnd):
        with self._physical_dpi():
            left, top, right, bottom = self.client_rect(hwnd)
            width, height = right - left, bottom - top
            if width <= 0 or height <= 0:
                raise OSError("empty client rect")
            source = self._require(self.user.GetDC(hwnd))
            memory = bitmap = previous = None
            try:
                memory = self._require(self.gdi.CreateCompatibleDC(source))
                info = _BitmapInfo()
                info.header = _BitmapInfoHeader(C.sizeof(_BitmapInfoHeader), width,
                                               -height, 1, 32, 0, 0, 0, 0, 0, 0)
                pixels = C.c_void_p()
                bitmap = self._require(self.gdi.CreateDIBSection(
                    memory, C.byref(info), 0, C.byref(pixels), None, 0))
                previous = self._require(self.gdi.SelectObject(memory, bitmap))
                if previous == C.c_void_p(-1).value:
                    previous = None
                    raise OSError("SelectObject failed")
                # PW_CLIENTONLY (0x1) | PW_RENDERFULLCONTENT (0x2) captures
                # DWM-composed DirectX/Unity windows where GDI BitBlt is black.
                if not self.user.PrintWindow(hwnd, memory, 0x00000001 | 0x00000002):
                    self._require(self.gdi.BitBlt(memory, 0, 0, width, height,
                                                   source, 0, 0, 0x00CC0020))
                self._require(self.gdi.GdiFlush())
                raw = (C.c_ubyte * (width * height * 4)).from_address(pixels.value)
                return np.ctypeslib.as_array(raw).reshape(height, width, 4)[:, :, :3].copy()
            finally:
                if previous:
                    self.gdi.SelectObject(memory, previous)
                if bitmap:
                    self.gdi.DeleteObject(bitmap)
                if memory:
                    self.gdi.DeleteDC(memory)
                self.user.ReleaseDC(hwnd, source)

    def _integrity(self, process):
        token = W.HANDLE()
        self._require(self.advapi.OpenProcessToken(process, 0x0008, C.byref(token)))
        try:
            needed = W.DWORD()
            # TokenIntegrityLevel = 25. First call determines the buffer size.
            self.advapi.GetTokenInformation(token, 25, None, 0, C.byref(needed))
            self._require(needed.value)
            buffer = C.create_string_buffer(needed.value)
            self._require(self.advapi.GetTokenInformation(
                token, 25, buffer, needed, C.byref(needed)))
            sid = C.cast(buffer, C.POINTER(_SidAndAttributes)).contents.sid
            count = self.advapi.GetSidSubAuthorityCount(sid).contents.value
            return self.advapi.GetSidSubAuthority(sid, count - 1).contents.value
        finally:
            self.kernel.CloseHandle(token)

    def input_allowed(self, hwnd):
        # Verify desktop access and UIPI eligibility without injecting test keys.
        desktop = self._require(self.user.OpenInputDesktop(0, False, 0x0100 | 0x0001))
        self.user.CloseDesktop(desktop)
        pid = W.DWORD()
        self._require(self.user.GetWindowThreadProcessId(hwnd, C.byref(pid)))
        process = self._require(self.kernel.OpenProcess(0x1000, False, pid.value))
        try:
            return self._integrity(self.kernel.GetCurrentProcess()) >= self._integrity(process)
        finally:
            self.kernel.CloseHandle(process)

    def send_input(self, vk, flags):
        scan = self.user.MapVirtualKeyW(vk, 0)
        entry = _Input(type=1)
        if self.use_scancode:
            if not scan:
                raise OSError(f"no hardware scan code for virtual key 0x{vk:02x}")
            entry.value.keyboard = _KeyboardInput(0, scan, flags | KEYEVENTF_SCANCODE, 0, 0)
        else:
            entry.value.keyboard = _KeyboardInput(vk, scan, flags, 0, 0)
        return self._require(self.user.SendInput(1, C.byref(entry), C.sizeof(entry)))

    def _hotkey_loop(self):
        message = _Message()
        try:
            # Ensure this thread owns a message queue before registering.
            self.user.PeekMessageW(C.byref(message), None, 0, 0, 0)
            self._hotkey_registered = bool(self.user.RegisterHotKey(
                None, 1, 0x0001 | 0x0002 | 0x4000, _NAMED_KEYS["F10"]))
            self._hotkey_ready.set()
            if not self._hotkey_registered:
                return
            while not self._hotkey_stop.is_set():
                while self.user.PeekMessageW(C.byref(message), None, 0x0312, 0x0312, 1):
                    if message.wParam == 1:
                        self._emergency.set()
                self._hotkey_stop.wait(0.005)
        finally:
            if self._hotkey_registered:
                self.user.UnregisterHotKey(None, 1)
            self._hotkey_registered = False
            self._hotkey_ready.set()

    def register_emergency_hotkey(self):
        if self._hotkey_thread is None:
            self._hotkey_thread = Thread(target=self._hotkey_loop, daemon=True,
                                         name="win32-emergency-hotkey")
            self._hotkey_thread.start()
        return self._hotkey_ready.wait(2) and self._hotkey_registered

    def emergency_stopped(self):
        # A lost hotkey listener is itself a stop condition.
        return self._emergency.is_set() or not self._hotkey_registered

    def close(self):
        self._hotkey_stop.set()
        if self._hotkey_thread is not None:
            self._hotkey_thread.join(timeout=2)
