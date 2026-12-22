"""Screenshot frame source, annotation scoring, and virtual-time replay CLI."""

import argparse
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .contracts import (
    FramePacket, Observation, PerceptionStatus, ReplayEvent, Source,
    Stage2Annotation, TaskConfig, dump_json, load_json,
)
from .scheduler import Scheduler
from .vision import failed_observation, perceive


def load_annotations(path: Path) -> tuple[Stage2Annotation, ...]:
    data = load_json(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("annotations.json must contain an array")
    return Stage2Annotation.validate_sequence(Stage2Annotation.from_dict(item) for item in data)


class FrameSource:
    """Resolve screenshots relative to their annotation file."""

    def __init__(self, annotation_path: Path):
        self.annotation_path = Path(annotation_path)
        self.annotations = load_annotations(self.annotation_path)
        self._by_id = {annotation.frame_id: annotation for annotation in self.annotations}

    def read_frame(self, frame_id: int) -> FramePacket:
        if type(frame_id) is not int or frame_id not in self._by_id:
            raise ValueError(f"unknown frame_id: {frame_id}")
        annotation = self._by_id[frame_id]
        path = self.annotation_path.parent / annotation.image_path
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        return FramePacket(frame_id, annotation.captured_at_ms, Source.REPLAY, image)

    def observe(self, frame_id: int) -> Observation:
        # A failed decode still represents an arrival with a known frame identity.
        if type(frame_id) is not int or frame_id not in self._by_id:
            raise ValueError(f"unknown frame_id: {frame_id}")
        annotation = self._by_id[frame_id]
        try:
            frame = self.read_frame(frame_id)
        except (OSError, ValueError, cv2.error) as exc:
            return failed_observation(frame_id, annotation.captured_at_ms, Source.REPLAY,
                                      f"IMAGE_READ_FAILED: {exc}")
        return perceive(frame)


@dataclass(frozen=True, slots=True)
class Score:
    frame_count: int
    matched_door_count: int
    door_color_match_rate: float
    max_abs_error: float
    mean_abs_error: float
    prompt_match_rate: float
    opened_doors_match_rate: float
    failed_frame_count: int

    @property
    def passed(self) -> bool:
        return (self.door_color_match_rate == 1
                and self.max_abs_error <= 0.02 and self.mean_abs_error <= 0.02
                and self.prompt_match_rate == 1 and self.opened_doors_match_rate == 1)


def score_annotations(annotations: Iterable[Stage2Annotation],
                      observations: Iterable[Observation]) -> Score:
    """Compare one prediction per annotated frame, counting failed frames as errors."""
    annotations = Stage2Annotation.validate_sequence(annotations)
    if not annotations:
        raise ValueError("cannot score an empty annotation set")
    color_matches = prompt_matches = opened_matches = failed = 0
    errors = []
    for truth, predicted in zip(annotations, observations, strict=True):
        if (truth.frame_id, truth.captured_at_ms) != (predicted.frame_id, predicted.captured_at_ms):
            raise ValueError("prediction and annotation frame identity differ")
        if predicted.perception_status == PerceptionStatus.FAILED:
            failed += 1
            continue
        expected = {door.color: door.center_x for door in truth.doors}
        actual = {door.color: door.center_x for door in predicted.doors}
        if len(actual) == len(predicted.doors) and actual.keys() == expected.keys():
            color_matches += 1
        errors.extend(abs(actual[color] - expected[color]) for color in expected if color in actual)
        prompt_matches += predicted.interact_prompt_visible == truth.interact_prompt_visible
        opened_matches += (len(set(predicted.opened_doors)) == len(predicted.opened_doors)
                           and set(predicted.opened_doors) == set(truth.opened_doors))
    count = len(annotations)
    return Score(count, len(errors), color_matches / count, max(errors, default=0.0),
                 math.fsum(errors) / len(errors) if errors else 0.0,
                 prompt_matches / count, opened_matches / count, failed)


def evaluate(source: FrameSource) -> Score:
    return score_annotations(source.annotations,
                             (source.observe(item.frame_id) for item in source.annotations))


def replay_events(source: FrameSource, timeline: Path | None = None) -> Iterator[ReplayEvent]:
    """Default to capture time, or read a separate JSONL arrival timeline.

    Frame rows contain at_ms, event_type="frame", frame_id. Repeat a frame ID
    to repeat its original capture. Control and clock_tick use Stage 1 fields.
    """
    if timeline is None:
        for item in source.annotations:
            yield ReplayEvent(item.captured_at_ms, "observation",
                              observation=source.observe(item.frame_id))
        return
    with timeline.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                data = load_json(line)
                if not isinstance(data, dict):
                    raise ValueError("expected an event object")
                if data.get("event_type") == "frame":
                    if set(data) != {"at_ms", "event_type", "frame_id"}:
                        raise ValueError("invalid frame event fields")
                    yield ReplayEvent(data["at_ms"], "observation",
                                      observation=source.observe(data["frame_id"]))
                elif data.get("event_type") in ("control", "clock_tick"):
                    yield ReplayEvent.from_dict(data)
                else:
                    raise ValueError("expected frame, control or clock_tick event")
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{timeline}:{number}: {exc}") from exc


def run_replay(source: FrameSource, *, timeline: Path | None = None,
               goal: TaskConfig | None = None, task_id: str = "demo") -> Scheduler:
    events = list(replay_events(source, timeline))
    scheduler = Scheduler(goal, task_id)
    scheduler.run(events)
    return scheduler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate or replay yukiVLA screenshots")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("eval", help="Score visual predictions against annotations")
    evaluation.add_argument("annotations", type=Path)
    replay = commands.add_parser("replay", help="Run the Stage 1 scheduler on visual predictions")
    replay.add_argument("annotations", type=Path)
    replay.add_argument("--timeline", type=Path, help="Optional JSONL frame/control arrival times")
    replay.add_argument("--config", type=Path, help="Complete TaskConfig JSON file")
    replay.add_argument("--task-id", default="demo")
    args = parser.parse_args(argv)
    try:
        source = FrameSource(args.annotations)
        if args.command == "eval":
            report = evaluate(source)
            print(json.dumps({**asdict(report), "passed": report.passed}, allow_nan=False))
            return 0 if report.passed else 1
        goal = (TaskConfig.from_dict(load_json(args.config.read_text(encoding="utf-8")))
                if args.config else TaskConfig())
        scheduler = run_replay(source, timeline=args.timeline, goal=goal, task_id=args.task_id)
        for record in scheduler.records:
            print(dump_json(record))
        print(dump_json(scheduler.summary))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
