"""Human-only combat recorder. Publish an attempt only after a clean writer drain."""

import argparse
import json
import time
from collections import Counter
from enum import StrEnum
from pathlib import Path
from queue import Full, Queue
from tempfile import TemporaryDirectory
from threading import Event, Thread
from uuid import uuid4

import cv2
import numpy as np

from .combat_bindings import DEFAULT_BINDINGS, CombatBindings
from .combat_tasks import crossroads_task_spec
from .win32_backend import Win32Backend, virtual_key
from .win32_window import resolve_hwnd


class State(StrEnum):
    IDLE = "IDLE"
    ARMED = "ARMED"
    RECORDING = "RECORDING"
    FINALIZING = "FINALIZING"
    SAVED = "SAVED"
    DISCARDED = "DISCARDED"
    EMERGENCY_STOP = "EMERGENCY_STOP"
    INVALID = "INVALID"


def _gaps(times):
    return dict(
        zip(
            ("p50", "p95", "p99", "max"),
            np.percentile(
                np.diff(times) if len(times) > 1 else [0], [50, 95, 99, 100]
            ).tolist(),
        )
    )


def _os_poller(codes):
    # Bind once per session, outside the 2 ms sampling loop.
    import ctypes

    state = ctypes.WinDLL("user32", use_last_error=True).GetAsyncKeyState
    state.argtypes = (ctypes.c_int,)
    state.restype = ctypes.c_short
    return lambda: {key for key, vk in codes.items() if state(vk) & 0x8000}


class CombatRecorder:
    def __init__(
        self,
        output,
        backend,
        *,
        session,
        spawn_bucket,
        room="crossroads",
        task="crossroads_mob",
        instruction=None,
        bindings=DEFAULT_BINDINGS,
        enable_dash=False,
        enable_focus=False,
        fps=30,
        poll_interval_ms=2,
        max_poll_gap_ms=25,
        image_format="png",
        queue_size=32,
        clock=time.perf_counter,
        poller=None,
    ):
        bindings.allowed_keys(enable_dash=True, enable_focus=True)
        if not set(DEFAULT_BINDINGS.reserved) <= set(bindings.reserved):
            raise ValueError("reserved keys")
        if image_format not in ("jpg", "png") or not all(
            np.isfinite(x) and x > 0
            for x in (fps, poll_interval_ms, max_poll_gap_ms, queue_size)
        ):
            raise ValueError("capture settings")
        if not all(
            isinstance(v, str) and v.strip()
            for v in (session, spawn_bucket, room, task)
        ):
            raise ValueError("empty episode identity")
        self.output = Path(output)
        self.backend = backend
        self.clock = clock
        self.keys = set(
            bindings.allowed_keys(enable_dash=enable_dash, enable_focus=enable_focus)
        )
        codes = {k: virtual_key(k) for k in self.keys | {"F8", "F9"}}
        self.poller = poller or _os_poller(codes)
        self.period = 1 / fps
        self.interval = poll_interval_ms / 1000
        self.limit = max_poll_gap_ms
        self.format = image_format
        self.capacity = queue_size
        self.base = {
            "schema_family": "yukivla.combat.v1",
            "schema_version": 1,
            "bindings": bindings.to_dict(),
            "enable_dash": enable_dash,
            "enable_focus": enable_focus,
            "room_id": room,
            "task_id": task,
            "instruction": instruction or crossroads_task_spec().instruction,
            "recording_session_id": session,
            "spawn_bucket": spawn_bucket,
            "collection_source": "human",
            "fps": fps,
            "poll_interval_ms": poll_interval_ms,
            "max_poll_gap_ms": max_poll_gap_ms,
        }
        self.state = State.IDLE
        self.previous = set()

    def arm(self):
        report = self.backend.preflight()
        if not report.emergency_stop_available or not report.ok:
            raise RuntimeError("combat preflight failed")
        self.state = State.ARMED
        self.started = Event()
        self.stop = Event()
        self.events = []
        self.times = []
        self.held = set()
        self.result = State.INVALID
        self.meta = dict(
            self.base,
            episode_id=uuid4().hex,
            long_poll_gaps=[],
            initial_held_keys=[],
            dropped_frame_ids=[],
            queue_peak=0,
        )

    def _finish(self, status):
        self.result = status
        self.state = State.FINALIZING
        self.stop.set()
        self.started.set()

    def _edges(self, t, keys, synthetic=False):
        changed = keys ^ self.held
        for key in sorted(changed):
            self.events.append(
                {
                    "at_ms": t,
                    "key": key,
                    "event_type": "KEY_DOWN" if key in keys else "KEY_UP",
                    "source": "human",
                    "poll_index": len(self.times),
                    "same_poll_ambiguous": len(changed) > 1,
                    "synthetic_eof": synthetic,
                }
            )
        self.held = keys

    def poll_once(self):
        if self.backend.is_emergency_stopped():
            return self._finish(State.EMERGENCY_STOP)
        if not self.backend.is_focused():
            if self.state == State.ARMED:
                self.previous = set()
                return
            return self._finish(State.INVALID)
        keys = set(self.poller())
        rising = keys - self.previous
        self.previous = keys
        now = self.clock()
        if self.state == State.ARMED:
            if "F8" not in rising:
                return
            self.origin = now
            self.state = State.RECORDING
            self.held = keys & self.keys
            self.meta["initial_held_keys"] = sorted(self.held)
            self.times.append(0)
            self.started.set()
            return
        t = round((now - self.origin) * 1000)
        if t - self.times[-1] > self.limit:
            self.meta["long_poll_gaps"].append([self.times[-1], t])
        self.times.append(t)
        self._edges(t, keys & self.keys)
        if "F9" in rising:
            self._finish(State.DISCARDED)
        elif "F8" in rising:
            self._finish(State.SAVED)

    def _poll(self):
        try:
            while not self.stop.is_set():
                deadline = self.clock() + self.interval
                self.poll_once()
                self.stop.wait(max(0, deadline - self.clock()))
        except Exception as exc:  # noqa: BLE001 - stop capture on any poll worker failure
            self.meta["error"] = str(exc)
            self._finish(State.INVALID)

    def _writer(self, folder, queue, errors):
        params = [cv2.IMWRITE_PNG_COMPRESSION, 1] if self.format == "png" else []
        while (item := queue.get()) is not None:
            if errors:
                continue
            name, image = item
            try:
                if not cv2.imwrite(str(folder / name), image, params):
                    raise OSError("image write failed")
            except Exception as exc:  # noqa: BLE001 - drain writer and reject attempt
                errors.append(exc)
                self.stop.set()
                self.started.set()

    def _capture(self, queue, frames):
        self.started.wait()
        i = 0
        while not self.stop.is_set():
            if self.stop.wait(max(0, self.origin + i * self.period - self.clock())):
                break
            t = round((self.clock() - self.origin) * 1000)
            image = self.backend.capture_frame(i, t).image
            name = f"{i:07}.{self.format}"
            if self.stop.is_set():
                break
            try:
                queue.put_nowait((name, image))
                frames.append({"frame_id": i, "at_ms": t, "path": name})
                self.meta["queue_peak"] = max(self.meta["queue_peak"], queue.qsize(), 1)
                h, w = image.shape[:2]
                self.meta["client_rect"] = [0, 0, w, h]
            except Full:
                self.meta["dropped_frame_ids"].append(i)
            i += 1
            while self.origin + (i + 1) * self.period <= self.clock():
                self.meta["dropped_frame_ids"].append(i)
                i += 1

    def run(self):
        self.arm()
        self.output.mkdir(parents=True, exist_ok=True)
        frames, errors = [], []
        queue = Queue(self.capacity)
        with TemporaryDirectory(dir=self.output) as tmp:
            folder = Path(tmp) / "pending"
            folder.mkdir()
            writer = Thread(target=self._writer, args=(folder, queue, errors))
            poll = Thread(target=self._poll)
            writer.start()
            poll.start()
            try:
                self._capture(queue, frames)
            except Exception as exc:  # noqa: BLE001 - drain writer and reject attempt
                errors.append(exc)
            finally:
                self.stop.set()
                poll.join()
                self.state = State.FINALIZING
                queue.put(None)
                writer.join()
            duration = self.times[-1] if self.times else 0
            self.meta.update(
                duration_ms=duration,
                frames=len(frames),
                dropped_frames=len(self.meta["dropped_frame_ids"]),
                final_held_keys=sorted(self.held),
                poll_gap_ms=_gaps(self.times),
                capture_gap_ms=_gaps([f["at_ms"] for f in frames]),
                input_edge_counts=dict(
                    Counter(
                        e["key"] for e in self.events if e["event_type"] == "KEY_DOWN"
                    )
                ),
            )
            if self.backend.is_emergency_stopped():
                self.result = State.EMERGENCY_STOP
            elif errors or self.result == State.SAVED and (not frames or not duration):
                self.result = State.INVALID
            if errors:
                self.meta["error"] = str(errors[0])
            if self.result == State.SAVED:
                self.times.append(duration)
                self._edges(duration, set(), True)
                self.meta.update(outcome="SUCCESS")
                for name, rows in (("frames", frames), ("input_events", self.events)):
                    (folder / f"{name}.jsonl").write_text(
                        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf8"
                    )
                (folder / "meta.json").write_text(
                    json.dumps(self.meta, indent=2), encoding="utf8"
                )
                folder.rename(self.output / self.meta["episode_id"])
            self.state = self.result
            return self.state


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--session", default=uuid4().hex)
    p.add_argument("--spawn-bucket", required=True)
    p.add_argument("--room", default="crossroads")
    p.add_argument("--task", default="crossroads_mob")
    p.add_argument("--instruction")
    p.add_argument("--fps", type=float, default=30)
    p.add_argument("--poll-interval-ms", type=float, default=2)
    p.add_argument("--max-poll-gap-ms", type=float, default=25)
    p.add_argument("--image-format", choices=("png", "jpg"), default="png")
    p.add_argument("--max-episodes", type=int)
    p.add_argument("--hwnd", type=int)
    p.add_argument("--window-title", default="Hollow Knight")
    for flag in ("wasd", "enable-dash", "enable-focus"):
        p.add_argument("--" + flag, action="store_true")
    names = sorted(set(DEFAULT_BINDINGS.to_dict()) - {"reserved"})
    for key in names:
        p.add_argument("--" + key)
    opts = vars(p.parse_args(argv))
    defaults = (
        {"left": "A", "right": "D", "up": "W", "down": "S", "focus": "Q"}
        if opts.pop("wasd")
        else {}
    )
    bindings = CombatBindings(
        **(defaults | {k: v for k in names if (v := opts.pop(k))})
    )
    bindings.allowed_keys(enable_dash=True, enable_focus=True)
    maximum = opts.pop("max_episodes")
    hwnd = opts.pop("hwnd")
    title = opts.pop("window_title")
    with Win32Backend(
        resolve_hwnd(hwnd=hwnd, window_title=None if hwnd else title)
    ) as backend:
        r = CombatRecorder(backend=backend, bindings=bindings, **opts)
        print("Focus game. F8 start / save SUCCESS, F9 discard, Ctrl+Alt+F10 stop")
        while not backend.is_focused():
            time.sleep(0.05)
        n = 0
        while maximum is None or n < maximum:
            status = r.run()
            m = r.meta
            counts = m["input_edge_counts"]
            if status == State.SAVED:
                n += 1
            print(
                f"[{n}/{maximum or '∞'}] {status} {m['duration_ms']}ms frames={m['frames']} dropped={m['dropped_frames']} jumps={counts.get(bindings.jump, 0)} attacks={counts.get(bindings.attack, 0)} poll_p95={m['poll_gap_ms']['p95']:.1f}ms",
                m.get("error", ""),
            )
            if status == State.EMERGENCY_STOP or (
                status == State.INVALID and m.get("error")
            ):
                break
        return int(r.state == State.INVALID and bool(r.meta.get("error")))


if __name__ == "__main__":
    raise SystemExit(main())
