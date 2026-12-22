"""Controllable real-time 2D game, rendered by the Stage 2 pixel renderer."""

from collections.abc import Callable
import math
from threading import Event, Lock
import time

from .contracts import Color, FaultPoint, FramePacket, KeyEventType, Source, TaskConfig
from .live_backend import PreflightReport
from .scene_synth import WIDTH, render_scene

LAYOUTS = ("red_left", "blue_left")


class Live2DEnv:
    def __init__(self, layout: str = "red_left", *, speed: float = 0.8,
                 goal: TaskConfig | None = None, position: float = 0.0,
                 clock_ns: Callable[[], int] = time.monotonic_ns,
                 open_on_interact: bool = True):
        if layout not in LAYOUTS or not math.isfinite(speed) or speed <= 0:
            raise ValueError("invalid layout or movement speed")
        self.layout = layout
        self.goal = goal or TaskConfig()
        self.speed = speed
        self.clock_ns = clock_ns
        self.open_on_interact = open_on_interact
        self.lock = Lock()
        self._position = position
        self._updated_ns = clock_ns()
        left = Color.RED if layout == "red_left" else Color.BLUE
        self._doors = {left: -0.32, (Color.BLUE if left == Color.RED else Color.RED): 0.32}
        self._opened: set[Color] = set()
        self._held: set[str] = set()
        self._prompt_enabled = True

    def _advance(self) -> None:
        now = self.clock_ns()
        direction = (int(self.goal.move_right_key in self._held)
                     - int(self.goal.move_left_key in self._held))
        self._position += direction * self.speed * (now - self._updated_ns) / 1e9
        self._position = min(0.7, max(-0.7, self._position))
        self._updated_ns = now

    def _aligned(self) -> list[Color]:
        aligned = []
        for color, x in self._doors.items():
            center = 0.5 + x - self._position
            if color in self._opened or not 0 <= center <= 1:
                continue
            pixel_center = min(WIDTH - 3, max(3, round(center * WIDTH))) / WIDTH
            if self.goal.align_min <= pixel_center <= self.goal.align_max:
                aligned.append(color)
        return aligned

    @property
    def held_keys(self) -> set[str]:
        with self.lock:
            return set(self._held)

    @property
    def opened_doors(self) -> set[Color]:
        with self.lock:
            return set(self._opened)

    def set_position(self, position: float) -> None:
        with self.lock:
            self._advance()
            self._position = position

    def set_prompt_enabled(self, enabled: bool) -> None:
        with self.lock:
            self._prompt_enabled = enabled

    def reset(self, *, position: float = 0.0) -> None:
        with self.lock:
            if self._held:
                raise RuntimeError("cannot reset while keys are held")
            self._position = position
            self._updated_ns = self.clock_ns()
            self._opened.clear()
            self._prompt_enabled = True

    def send_key(self, key: str, event_type: KeyEventType) -> None:
        with self.lock:
            self._advance()
            if event_type == KeyEventType.KEY_DOWN:
                if (key == self.goal.interact_key and key not in self._held
                        and self._prompt_enabled and self.open_on_interact):
                    self._opened.update(self._aligned())
                self._held.add(key)
            else:
                self._held.discard(key)

    def render(self):
        with self.lock:
            self._advance()
            doors = {color: 0.5 + x - self._position for color, x in self._doors.items()
                     if color not in self._opened and 0 <= 0.5 + x - self._position <= 1}
            prompt = self._prompt_enabled and bool(self._aligned())
            opened = set(self._opened)
        return render_scene(doors, prompt=prompt, opened=opened)


class SimLiveBackend:
    """Events and hooks let tests block capture independently of key/control I/O.

    capture_hook runs before rendering; frame_hook may adjust the captured packet
    or block its delivery. key_hook runs after a successful simulated operation.
    """

    def __init__(self, env: Live2DEnv | None = None):
        self.env = env or Live2DEnv()
        self.focus_lost = Event()
        self.emergency_stop = Event()
        self.cancelled = Event()
        self.capture_hook: Callable[[int], None] | None = None
        self.frame_hook: Callable[[FramePacket], FramePacket] | None = None
        self.key_hook: Callable[[str, KeyEventType], None] | None = None
        self._fault_lock = Lock()
        self._fault: FaultPoint | None = None

    def inject_fault(self, point: FaultPoint) -> None:
        with self._fault_lock:
            self._fault = FaultPoint(point)

    def preflight(self) -> PreflightReport:
        return PreflightReport(True, True, True, self.is_focused(), True, True, True)

    def capture_frame(self, frame_id: int, captured_at_ms: int) -> FramePacket:
        if self.capture_hook:
            self.capture_hook(frame_id)
        frame = FramePacket(frame_id, captured_at_ms, Source.LIVE, self.env.render())
        return self.frame_hook(frame) if self.frame_hook else frame

    def send_key(self, key: str, event_type: KeyEventType) -> None:
        tap = key == self.env.goal.interact_key
        if event_type == KeyEventType.KEY_DOWN:
            point = FaultPoint.ON_TAP_PRESS if tap else FaultPoint.ON_PRESS
        else:
            point = FaultPoint.ON_TAP_RELEASE if tap else FaultPoint.ON_RELEASE
        with self._fault_lock:
            if self._fault == point:
                self._fault = None
                raise OSError(point.value)
        self.env.send_key(key, event_type)
        if self.key_hook:
            self.key_hook(key, event_type)

    def is_focused(self) -> bool:
        return not self.focus_lost.is_set()

    def is_emergency_stopped(self) -> bool:
        return self.emergency_stop.is_set()

    def is_cancelled(self) -> bool:
        return self.cancelled.is_set()
