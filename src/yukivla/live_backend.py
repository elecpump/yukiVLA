"""Platform-independent, pull-based live frame and input interface."""

from dataclasses import dataclass, fields
from typing import Protocol

from .contracts import FramePacket, KeyEventType


@dataclass(frozen=True, slots=True)
class PreflightReport:
    windowed: bool
    client_rect: bool
    dpi: bool
    focused: bool
    capture_allowed: bool
    input_allowed: bool
    emergency_stop_available: bool

    @property
    def failures(self) -> tuple[str, ...]:
        return tuple(field.name for field in fields(self) if not getattr(self, field.name))

    @property
    def ok(self) -> bool:
        return not self.failures


class PreflightError(RuntimeError):
    def __init__(self, report: PreflightReport):
        self.report = report
        super().__init__("preflight failed: " + ", ".join(report.failures))


class LiveBackend(Protocol):
    """Capture the current client image; control queries and input must be bounded.

    Capture may block independently of the control queries and key operations.
    The runner supplies timestamps on its own monotonic task timeline.
    """

    def preflight(self) -> PreflightReport: ...
    def capture_frame(self, frame_id: int, captured_at_ms: int) -> FramePacket: ...
    def send_key(self, key: str, event_type: KeyEventType) -> None: ...
    def is_focused(self) -> bool: ...
    def is_emergency_stopped(self) -> bool: ...
    def is_cancelled(self) -> bool: ...
