"""Frame-attributed input latency and grouped live-run metrics."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import ceil

from .contracts import Color, KeyEvent, OutcomeStatus, RunSummary


@dataclass(frozen=True, slots=True)
class FrameKeyEvent:
    event: KeyEvent
    frame_id: int | None
    captured_at_ms: int | None


def latency_samples(events: Iterable[FrameKeyEvent]) -> list[int]:
    return [item.event.at_ms - item.captured_at_ms for item in events
            if item.event.ok and item.frame_id is not None and item.captured_at_ms is not None]


def p95(samples: Iterable[int]) -> int | None:
    ordered = sorted(samples)
    return ordered[ceil(0.95 * len(ordered)) - 1] if ordered else None


@dataclass(frozen=True, slots=True)
class GroupMetrics:
    layout: str
    target_color: Color
    run_count: int
    success_count: int
    interact_attempts: int
    duration_ms: tuple[int, ...]
    latency_sample_count: int
    p95_latency_ms: int | None


class Metrics:
    def __init__(self):
        self._runs: dict[tuple[str, Color], list[tuple[RunSummary, list[int]]]] = {}

    def add(self, layout: str, target_color: Color, summary: RunSummary,
            events: Iterable[FrameKeyEvent]) -> None:
        self._runs.setdefault((layout, Color(target_color)), []).append(
            (summary, latency_samples(events)))

    def groups(self) -> list[GroupMetrics]:
        result = []
        for (layout, color), runs in sorted(self._runs.items()):
            samples = [value for _, values in runs for value in values]
            result.append(GroupMetrics(
                layout, color, len(runs),
                sum(summary.outcome_status == OutcomeStatus.SUCCESS for summary, _ in runs),
                sum(summary.interact_attempts for summary, _ in runs),
                tuple(summary.duration_ms for summary, _ in runs), len(samples), p95(samples),
            ))
        return result
