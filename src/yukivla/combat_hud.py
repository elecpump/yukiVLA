"""Capture-only Hollow Knight safety evidence. Never added to policy inputs."""

from dataclasses import dataclass
from enum import StrEnum
from threading import Lock
from time import perf_counter

import cv2
import numpy as np

from .combat_tasks import CombatSafetyStatus, SafetyStopLatch
from .contracts import FramePacket


class ThreadSafeSafetyLatch:
    """First stop wins until explicitly reset between sessions."""

    def __init__(self):
        self._lock = Lock()
        self.reset()

    def request_stop(self, reason: str) -> None:
        if not reason:
            raise ValueError("stop requires a reason")
        with self._lock:
            if not self._status.stop_requested:
                self._status = CombatSafetyStatus(True, reason)

    def snapshot(self) -> CombatSafetyStatus:
        with self._lock:
            return self._status

    def reset(self) -> None:
        with self._lock:
            self._status = CombatSafetyStatus()


class HudState(StrEnum):
    PLAYING = "PLAYING"
    DAMAGE_PENDING = "DAMAGE_PENDING"
    HUD_UNCERTAIN = "HUD_UNCERTAIN"
    LOW_HP = "LOW_HP"
    TRANSITION = "TRANSITION"
    DEATH_SUSPECTED = "DEATH_SUSPECTED"


@dataclass(frozen=True, slots=True)
class HudSnapshot:
    state: HudState
    hp_masks: int | None
    hud_visible: bool
    is_black_transition: bool
    elapsed_ms: float
    slots: tuple[str, ...]


def _slot(patch):
    bright = cv2.countNonZero(cv2.threshold(patch, 180, 255, cv2.THRESH_BINARY)[1])
    mean = cv2.mean(patch)[0]
    if bright >= patch.size * 0.30 and mean >= 95:
        return "full"
    # Near-zero background alone is not evidence of an empty mask.
    if bright <= patch.size * 0.05 and 9 <= mean <= 75:
        return "empty"
    return "unknown"


def _black(image):
    scene = cv2.cvtColor(image[::16, ::16], cv2.COLOR_BGR2GRAY)
    return np.count_nonzero(scene > 14) <= scene.size * 0.05 and scene.std() < 6


class CombatHudMonitor:
    """One writer per episode. roi_offset is measured in 1280x720 pixels."""

    def __init__(
        self,
        stop_latch: SafetyStopLatch | None = None,
        *,
        max_masks=5,
        min_safe_hp=2,
        hysteresis_frames=4,
        transition_black_frames=4,
        hud_uncertain_frames=12,
        stop_on_transition=True,
        roi_offset=(0, 0),
    ):
        if (
            not 0 <= min_safe_hp <= max_masks
            or min(max_masks, hysteresis_frames, transition_black_frames) < 1
            or hud_uncertain_frames < 0
        ):
            raise ValueError("invalid mask or frame limits")
        self.stop_latch = (
            stop_latch if stop_latch is not None else ThreadSafeSafetyLatch()
        )
        self.max_masks = max_masks
        self.min_safe_hp = min_safe_hp
        self.hysteresis_frames = hysteresis_frames
        self.transition_black_frames = transition_black_frames
        self.hud_uncertain_frames = hud_uncertain_frames
        self.stop_on_transition = stop_on_transition
        self.roi_offset = roi_offset
        self._candidate = self._hp = None
        self._streak = self._low_frames = self._black_frames = self._uncertain = 0
        self.initial_hp = self.min_hp = None
        self.state = HudState.HUD_UNCERTAIN
        self.timings = []

    def calibrate(self, first_mask_center, frame):
        """Set the offset from a manually confirmed first mask on a gameplay frame."""
        h, w = frame.shape[:2]
        x, y = first_mask_center
        self.roi_offset = (x * 1280 / w - 172, y * 720 / h - 65)

    def _read(self, image):
        h, w = image.shape[:2]
        dx, dy = self.roi_offset
        sx, sy = w / 1280, h / 720

        def roi(left, top, right, bottom):
            x, y = round((left + dx) * sx), round((top + dy) * sy)
            r, b = round((right + dx) * sx), round((bottom + dy) * sy)
            if not (0 <= x < r <= w and 0 <= y < b <= h):
                raise ValueError("HUD ROI outside client")
            return cv2.cvtColor(image[y:b, x:r], cv2.COLOR_BGR2GRAY)

        orb = roi(60, 45, 145, 130)
        slots = tuple(
            _slot(roi(164 + i * 33.03, 53, 180 + i * 33.03, 77))
            for i in range(self.max_masks)
        )
        count = slots.count("full")
        visible = count > 0 or np.count_nonzero(orb > 150) >= orb.size * 0.01
        # Reject holes and spell flashes that wash out the whole HUD.
        valid = (
            visible
            and not (
                cv2.mean(orb)[0] >= 235 and cv2.mean(roi(146, 53, 160, 77))[0] >= 235
            )
            and slots == ("full",) * count + ("empty",) * (self.max_masks - count)
        )
        return slots, bool(visible), count if valid else None

    def observe(self, packet: FramePacket) -> None:
        self.update(packet.image)

    def update(self, frame: np.ndarray) -> HudSnapshot:
        start = perf_counter()
        slots, visible, count = self._read(frame)
        black = not visible and _black(frame)
        self._black_frames = self._black_frames + 1 if black else 0
        transition = self._black_frames >= self.transition_black_frames
        self._streak = self._streak + 1 if count == self._candidate else 1
        self._candidate = count
        # Further damage must not restart the low-HP stop timer.
        low = count is not None and self.min_safe_hp > 0 and count <= self.min_safe_hp
        self._low_frames = self._low_frames + 1 if low else 0
        confirmed = count is not None and self._streak >= self.hysteresis_frames
        if confirmed:
            self._hp = count
            if self.initial_hp is None:
                self.initial_hp = count
            self.min_hp = count if self.min_hp is None else min(self.min_hp, count)
        reason = None
        if transition:
            self.state = HudState.TRANSITION
            if self.stop_on_transition:
                reason = "ROOM_TRANSITION"
        elif count is None:
            self.state = HudState.HUD_UNCERTAIN
        elif confirmed and count == 0:
            self.state = HudState.DEATH_SUSPECTED
            reason = self.state.value
        elif self._low_frames >= self.hysteresis_frames:
            self.state = HudState.LOW_HP
            reason = "STOPPED_LOW_HP"
        elif not confirmed and count != self._hp:
            self.state = HudState.DAMAGE_PENDING
        else:
            self.state = HudState.PLAYING

        unstable = self.state in (HudState.HUD_UNCERTAIN, HudState.DAMAGE_PENDING)
        self._uncertain = self._uncertain + 1 if unstable else 0
        if (
            self.hud_uncertain_frames
            and self._uncertain >= self.hud_uncertain_frames
            and not black
            and not confirmed
        ):
            self.state = HudState.HUD_UNCERTAIN
            reason = self.state.value
        if reason:
            self.stop_latch.request_stop(reason)
        elapsed = (perf_counter() - start) * 1000
        self.timings.append(elapsed)
        return HudSnapshot(self.state, self._hp, visible, transition, elapsed, slots)

    def summary(self):
        return {
            "initial_hp": self.initial_hp,
            "final_hp": self._hp,
            "min_hp": self.min_hp,
            "hud_ms_p95": float(np.percentile(self.timings, 95))
            if self.timings
            else None,
            "stop_reason": self.stop_latch.snapshot().reason,
            "state": self.state.value,
        }


def make_capture_observer(latch: SafetyStopLatch, **options):
    return CombatHudMonitor(latch, **options).observe
