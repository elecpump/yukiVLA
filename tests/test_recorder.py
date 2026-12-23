import json
from pathlib import Path
from threading import Event, Thread, current_thread

import cv2
import numpy as np
import pytest

from yukivla.contracts import FramePacket, OutcomeStatus, Source
from yukivla.hk_dirtmouth import dirtmouth_task_spec
from yukivla.live_backend import PreflightReport
from yukivla.recorder import (
    Recorder,
    _rows,
    _write,
    align_episode,
    validate_dataset,
    validate_episode,
)


def make(tmp_path, backend=None, mode="human", **kwargs):
    return Recorder(
        tmp_path,
        dirtmouth_task_spec("elderbug"),
        backend,
        mode=mode,
        window_identity={"title": "replay"},
        **kwargs,
    )


def packet(i):
    return FramePacket(i, 50 * i, Source.LIVE, np.ones((16, 16, 3), np.uint8))


def finish(rec, duration=200):
    (rec.path / "frames").mkdir(parents=True)
    rec.meta.update(duration_ms=duration, outcome="duration")
    rec.queue.put_nowait(None)
    rec._writer()


def test_pulses(tmp_path, monkeypatch):
    # All fifty phases, both pulse widths, sampled on the independent 2 ms grid.
    truth = [
        (100 * i + i % 50, 100 * i + i % 50 + width)
        for i, width in enumerate([30] * 50 + [50] * 50)
    ]
    now = 0
    rec = make(
        tmp_path,
        maxsize=202,
        sampler=lambda: {"UP"} if any(a <= now < b for a, b in truth) else set(),
    )

    class Clock:
        def is_set(self):
            return now > 10000

        def wait(self, delay):
            nonlocal now
            now += round(delay * 1000)

    rec.now = lambda: now
    rec.stop = Clock()
    monkeypatch.setattr("yukivla.recorder.time.sleep", rec.stop.wait)
    rec._poll()
    for i in range(201):
        rec.submit(packet(i), 50 * i, 50 * i + 5)
    finish(rec, 10049)
    rows = align_episode(rec.path)
    edges = [e for row in rows for e in row["events_in_window"]]
    assert len(edges) == 200
    assert [e["event_type"] for e in edges] == ["KEY_DOWN", "KEY_UP"] * 100
    assert (
        max(
            abs(e["at_ms"] - t)
            for e, t in zip(edges, [t for pair in truth for t in pair])
        )
        == 1
    )
    assert all(
        0 <= e["at_ms"] - r["capture_start_ms"] < 50
        for r in rows
        for e in r["events_in_window"]
    )
    assert validate_episode(rec.path)["valid"]


def test_stalled_writer(tmp_path, monkeypatch):
    rec = make(tmp_path, maxsize=1)
    (rec.path / "frames").mkdir(parents=True)
    started, release = Event(), Event()
    write = cv2.imwrite

    def stall(*args):
        started.set()
        assert release.wait(3)
        return write(*args)

    monkeypatch.setattr(cv2, "imwrite", stall)
    rec.meta.update(duration_ms=200, outcome="duration")
    thread = Thread(target=rec._writer)
    thread.start()
    rec.submit(packet(0), 0, 1)
    assert started.wait(2)
    for i in range(1, 5):
        rec.submit(packet(i), 50 * i, 50 * i + 1)
    release.set()
    rec.queue.put(None, timeout=2)
    thread.join(3)
    assert rec.meta["dropped_frames"] == 3 and rec.meta["captured_frames"] == 2
    assert validate_dataset(tmp_path)["valid"]


@pytest.mark.parametrize("lose_focus", [False, True])
def test_teacher(tmp_path, lose_focus):
    root = Path(__file__).resolve().parents[1] / "replays/hollow_knight_elderbug"
    frames = [
        cv2.imread(str(root / f"{name}.png")) for name in ("002_prompt", "003_dialogue")
    ]

    class Replay:
        def __init__(self):
            self.events = []
            self.focus_checks = set()
            self.captures = set()

        def is_focused(self):
            self.focus_checks.add(current_thread())
            return not (lose_focus and self.events)

        def is_emergency_stopped(self):
            return False

        def is_cancelled(self):
            return False

        def preflight(self):
            return PreflightReport(*([True] * 7))

        def send_key(self, key, kind):
            self.events.append((key, kind))

        def capture_frame(self, i, t):
            self.captures.add(current_thread())
            return FramePacket(i, t, Source.LIVE, frames[int(len(self.events) >= 2)])

    rec = make(tmp_path, Replay(), "teacher")
    path = rec.run()
    assert rec.backend.captures.isdisjoint(rec.backend.focus_checks)
    if lose_focus:
        assert rec.meta["outcome"]["outcome_status"] == OutcomeStatus.FAILED
        assert rec.meta["outcome"]["reason"] == "WINDOW_FOCUS_LOST"
        assert rec.backend.events == [("UP", "KEY_DOWN"), ("UP", "KEY_UP")]
        assert validate_episode(path)["valid"]
        return
    assert rec.meta["outcome"]["outcome_status"] == OutcomeStatus.SUCCESS
    assert (
        [(e["key"], e["event_type"]) for e in rec.events]
        == rec.backend.events
        == [("UP", "KEY_DOWN"), ("UP", "KEY_UP")]
    )
    assert all(e["source"] == "teacher" for e in rec.events)
    assert validate_episode(path)["valid"]


@pytest.mark.parametrize(
    "issue", ["missing", "corrupt", "timestamp", "dangling", "metadata", "event_order"]
)
def test_invalid(tmp_path, issue):
    rec = make(tmp_path)
    rec.sample(1, {"LEFT"})
    rec.sample(10, set())
    for i in range(2):
        rec.submit(packet(i), 50 * i, 50 * i + 5)
    finish(rec)
    path = rec.path
    assert validate_episode(path)["valid"]
    image = path / "frames/000000.png"
    if issue == "missing":
        image.unlink()
    elif issue == "corrupt":
        image.write_bytes(b"broken")
    elif issue == "timestamp":
        rows = _rows(path / "frames.jsonl")
        rows[1]["capture_start_ms"] = -1
        _write(path / "frames.jsonl", rows)
    elif issue == "metadata":
        del rec.meta["save_snapshot_id"]
        (path / "meta.json").write_text(json.dumps(rec.meta))
    else:
        _write(
            path / "input_events.jsonl",
            rec.events[:1] if issue == "dangling" else rec.events[::-1],
        )
    assert not validate_episode(path)["valid"]


@pytest.mark.parametrize("mode", ["human", "takeover"])
@pytest.mark.parametrize("reason", ["duration", "focus_lost", "interrupted"])
def test_eof_release(tmp_path, monkeypatch, mode, reason):
    sampled = Event()
    captured = Event()

    def sample():
        sampled.set()
        return {"LEFT", "UP"}

    class Backend:
        def is_focused(self):
            return reason != "focus_lost" or not captured.is_set()

        def capture_frame(self, i, t):
            assert sampled.wait(1)
            captured.set()
            return packet(i)

    rec = make(tmp_path, Backend(), mode, sampler=sample)
    if reason == "interrupted":

        def interrupt(timeout):
            assert captured.wait(1)
            raise KeyboardInterrupt

        monkeypatch.setattr(rec.stop, "wait", interrupt)
    path = rec.run(0.15 if reason == "duration" else 2)
    meta = json.loads((path / "meta.json").read_text(encoding="utf8"))
    assert meta["outcome"] == reason
    assert meta["eof_released_keys"] == ["LEFT", "UP"]
    events = _rows(path / "input_events.jsonl")
    assert events[-2:] == [
        {
            "at_ms": meta["duration_ms"],
            "key": key,
            "event_type": "KEY_UP",
            "source": mode,
        }
        for key in ("LEFT", "UP")
    ]
    assert validate_episode(path)["valid"]
    _write(path / "input_events.jsonl", events[:-1])
    align_episode(path)
    assert "dangling keys" in str(validate_episode(path)["errors"])


def test_dagger_and_teacher_integrity(tmp_path):
    rec = make(tmp_path, mode="takeover")
    rec.sample(1, {"LEFT"})
    rec.sample(4, set())
    rec.meta["collection_source"] = "dagger"
    rec.submit(packet(0), 0, 1)
    finish(rec)
    assert validate_episode(rec.path)["valid"]
    teacher = make(tmp_path, mode="teacher")
    teacher.submit(packet(0), 0, 1)
    teacher.sample(1, {"UP"})
    finish(teacher)
    assert "dangling keys" in str(validate_episode(teacher.path)["errors"])


def test_teacher_post_os_failure(tmp_path, monkeypatch, capsys):
    from contextlib import nullcontext

    from yukivla import recorder

    post = {"verified": True, "down_keys": ["UP"]}
    states = iter([{"verified": True, "down_keys": []}, post])
    monkeypatch.setattr(recorder, "sample_os_keys", lambda *a, **k: next(states))
    monkeypatch.setattr(recorder, "resolve_hwnd", lambda **k: 1)
    monkeypatch.setattr(recorder, "get_window_identity", lambda hwnd: {"hwnd": hwnd})
    monkeypatch.setattr(recorder, "_wait_focus", lambda *a: True)
    monkeypatch.setattr(recorder, "Win32Backend", lambda *a, **k: nullcontext())

    def run(self, duration):
        self.submit(packet(0), 0, 1)
        finish(self)
        return self.path

    monkeypatch.setattr(Recorder, "run", run)
    assert recorder.main(["--mode", "teacher", "--root", str(tmp_path)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] and report["os_release_verified"] is False
    assert report["post_os_keys"] == post
    assert report["outcome"] == "duration"
