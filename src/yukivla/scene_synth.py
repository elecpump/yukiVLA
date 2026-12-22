"""Deterministic, visible 2D fixtures for screenshot replay.

The scene has a door area, an upper strip with colored open-door badges,
and a lower interaction prompt. All annotations describe visible features.
"""

from collections.abc import Mapping, Iterable
from pathlib import Path

import cv2
import numpy as np

from .contracts import AnnotatedDoor, Color, Stage2Annotation

WIDTH = 400
HEIGHT = 220
BACKGROUND = (34, 34, 34)
DOOR_COLORS = {Color.RED: (55, 65, 220), Color.BLUE: (220, 95, 45)}


def render_scene(doors: Mapping[Color, float] | None = None, *,
                 prompt: bool = False, opened: Iterable[Color] = (),
                 occluded: Iterable[Color] = (), fragmented: Iterable[Color] = (),
                 ) -> np.ndarray:
    """Render panels at normalized horizontal centers, with optional occlusion."""
    doors = {Color(color): x for color, x in (doors or {}).items()}
    occluded = set(map(Color, occluded))
    fragmented = set(map(Color, fragmented))
    opened = set(map(Color, opened))
    image = np.full((HEIGHT, WIDTH, 3), BACKGROUND, dtype=np.uint8)
    cv2.rectangle(image, (0, 0), (WIDTH - 1, 39), (22, 22, 22), -1)
    cv2.line(image, (0, 175), (WIDTH - 1, 175), (89, 89, 89), 2)

    panels = sorted((AnnotatedDoor(color, x) for color, x in doors.items()),
                    key=lambda door: door.color)
    # Stagger vertically if their horizontal projections overlap.
    overlap = len(panels) == 2 and abs(panels[0].center_x - panels[1].center_x) < 0.12
    for index, panel in enumerate(panels):
        center = min(WIDTH - 3, max(3, round(panel.center_x * WIDTH)))
        radius = min(24, center, WIDTH - center)
        left, right = center - radius, center + radius - 1
        top, bottom = (48 + 62 * index, 105 + 62 * index) if overlap else (56, 167)
        cv2.rectangle(image, (left, top), (right, bottom), DOOR_COLORS[panel.color], -1)
        if radius >= 8:
            # Neutral panel detail leaves the overall painted bounds intact.
            cv2.rectangle(image, (left + 4, top + 5), (right - 4, bottom - 5),
                          (95, 95, 95), 1)
            cv2.circle(image, (right - 8, (top + bottom) // 2), 3, (230, 230, 230), -1)
        if panel.color in fragmented:
            middle = (top + bottom) // 2
            cv2.rectangle(image, (left, middle - 5), (right, middle + 5), BACKGROUND, -1)
        if panel.color in occluded:
            cv2.rectangle(image, (left, top), (right, bottom), (105, 105, 105), -1)

    for index, color in enumerate(Color):
        if color in opened:
            cx = 20 + index * 42
            cv2.circle(image, (cx, 20), 12, DOOR_COLORS[color], -1)
            cv2.line(image, (cx - 6, 20), (cx - 2, 24), (245, 245, 245), 2)
            cv2.line(image, (cx - 2, 24), (cx + 7, 15), (245, 245, 245), 2)
    if prompt:
        cv2.rectangle(image, (132, 186), (267, 212), (25, 220, 245), -1)
        cv2.putText(image, "E  INTERACT", (144, 204), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (30, 30, 30), 1, cv2.LINE_8)
    return image


def write_scene(directory: Path, image_path: str, frame_id: int, captured_at_ms: int,
                doors: Mapping[Color, float] | None = None, *,
                prompt: bool = False, opened: Iterable[Color] = (),
                occluded: Iterable[Color] = (), fragmented: Iterable[Color] = (),
                ) -> Stage2Annotation:
    """Save a PNG and return its independently specified visible ground truth."""
    doors = {Color(color): x for color, x in (doors or {}).items()}
    occluded = set(map(Color, occluded))
    opened = tuple(map(Color, opened))
    annotation = Stage2Annotation(
        frame_id, captured_at_ms, image_path,
        tuple(AnnotatedDoor(color, x) for color, x in doors.items() if color not in occluded),
        prompt, opened,
    )
    image = render_scene(doors, prompt=prompt, opened=opened,
                         occluded=occluded, fragmented=fragmented)
    path = directory / image_path
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"could not write {path}")
    return annotation
