"""Pixel-based perception for the controlled 2D scene."""

import cv2
import numpy as np

from .contracts import (
    Color, DoorDetection, FramePacket, Observation, Source, validate_bgr_image,
)


def failed_observation(frame_id: int, captured_at_ms: int, source: Source,
                       error: str) -> Observation:
    return Observation(frame_id, captured_at_ms, source, "failed", error, (), False, ())


def _color_mask(hsv: np.ndarray, color: Color) -> np.ndarray:
    if color == Color.RED:
        low = cv2.inRange(hsv, (0, 110, 65), (10, 255, 255))
        high = cv2.inRange(hsv, (170, 110, 65), (179, 255, 255))
        return cv2.bitwise_or(low, high)
    return cv2.inRange(hsv, (95, 110, 65), (135, 255, 255))


def _components(mask: np.ndarray):
    if not mask.size:
        return ()
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return stats[1:]


def _door(mask: np.ndarray, color: Color, top: int,
          height: int, width: int) -> DoorDetection | None:
    if not mask.size:
        return None
    # Close narrow breaks in the painted panel, then combine substantial
    # same-color fragments. The scene contains at most one door of each color.
    kernel_size = max(3, round(height * 0.025) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    fragments = [
        (int(x), int(y), int(w), int(h))
        for x, y, w, h, area in _components(closed)
        if h >= height * 0.035 and w >= max(2, width * 0.005)
        and area >= height * width * 0.00015
    ]
    if not fragments:
        return None
    left = min(x for x, y, w, h in fragments)
    right = max(x + w for x, y, w, h in fragments)
    upper = min(y for x, y, w, h in fragments) + top
    lower = max(y + h for x, y, w, h in fragments) + top
    if lower - upper < height * 0.15:
        return None
    # Pixel extents (half-open bounds) give the panel center in client coordinates.
    return DoorDetection(color, (left + right) / (2 * width),
                         bbox=(left / width, upper / height, right / width, lower / height))


def _has_open_marker(mask: np.ndarray, height: int) -> bool:
    # The upper status strip uses circular colored badges.
    return any(h >= height * 0.045 and 0.7 <= w / h <= 1.3
               and area / (w * h) >= 0.45
               for _, _, w, h, area in _components(mask))


def _has_prompt(hsv: np.ndarray, height: int, width: int) -> bool:
    if not hsv.size:
        return False
    yellow = cv2.inRange(hsv, (18, 110, 100), (38, 255, 255))
    return any(w >= width * 0.12 and h >= height * 0.04 and w / h >= 2
               and area / (w * h) >= 0.5
               for _, _, w, h, area in _components(yellow))


def perceive(frame: FramePacket) -> Observation:
    """Extract a fresh observation from the BGR pixels of one frame."""
    try:
        validate_bgr_image(frame.image)
        height, width = frame.image.shape[:2]
        hsv = cv2.cvtColor(frame.image, cv2.COLOR_BGR2HSV)
        body_top, body_bottom = round(height * 0.18), round(height * 0.8)
        doors = []
        opened = []
        for color in Color:
            mask = _color_mask(hsv, color)
            door = _door(mask[body_top:body_bottom], color, body_top, height, width)
            if door is not None:
                doors.append(door)
            if _has_open_marker(mask[:body_top], height):
                opened.append(color)
        prompt = _has_prompt(hsv[body_bottom:], height, width)
        return Observation(frame.frame_id, frame.captured_at_ms, frame.source,
                           "ok", None, doors, prompt, opened)
    except (ValueError, cv2.error) as exc:
        return failed_observation(frame.frame_id, frame.captured_at_ms, frame.source,
                                  f"INVALID_IMAGE: {exc}")
