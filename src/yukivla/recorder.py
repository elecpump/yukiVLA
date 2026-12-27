"""Record Dirtmouth demonstrations. All times are episode-relative monotonic ms."""

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from queue import Full, Queue
from threading import Condition, Event, Thread
from uuid import uuid4

import cv2

from .contracts import FramePacket, Source
from .hk_dirtmouth import (
    DirtmouthPerceptor,
    DirtmouthRulePolicy,
    DirtmouthTaskId,
    DirtmouthTaskVerifier,
    _wait_focus,
    dirtmouth_task_spec,
)
from .runtime_v2 import LiveRunnerV2
from .win32_backend import Win32Backend
from .win32_window import (
    get_window_identity,
    is_os_key_down,
    resolve_hwnd,
    sample_os_keys,
)

FIELDS = [
    "episode_id",
    "task_id",
    "instruction",
    "instruction_id",
    "recording_session_id",
    "parent_trajectory_id",
    "save_snapshot_id",
    "spawn_bucket",
    "instruction_family_id",
    "room_id",
    "teacher_version",
    "collection_source",
]


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def _write(path, rows):
    with path.open("w", encoding="utf8") as file:
        for row in rows:
            print(json.dumps(row), file=file)


def _trajectory(meta, frames, events):
    """held_keys is the state just before the left edge. Keep pre-roll state after drops."""
    held = set()
    cursor = 0
    for i, frame in enumerate(frames):
        start = frame["capture_start_ms"]
        end = (
            frames[i + 1]["capture_start_ms"]
            if i + 1 < len(frames)
            else meta.get("duration_ms", frame["capture_end_ms"]) + 1
        )
        before = sorted(held)
        window = []
        while cursor < len(events) and events[cursor]["at_ms"] < end:
            e = events[cursor]
            cursor += 1
            (held.add if e["event_type"] == "KEY_DOWN" else held.discard)(e["key"])
            if e["at_ms"] < start:
                before = sorted(held)
            else:
                window.append(e)
        yield dict(
            frame,
            held_keys=before,
            events_in_window=window,
            pressed_keys=[e["key"] for e in window if e["event_type"] == "KEY_DOWN"],
            released_keys=[e["key"] for e in window if e["event_type"] == "KEY_UP"],
            timing={
                "pairing_window_ms": end - start,
                "event_offsets_ms": [e["at_ms"] - start for e in window],
                "event_timestamp_error_ms": None,
                "game_response_ms": None,
                "poll_interval_ms": meta.get("poll_interval_ms"),
            },
        )


def _load(path):
    return (
        json.loads((path / "meta.json").read_text(encoding="utf8")),
        _rows(path / "frames.jsonl"),
        _rows(path / "input_events.jsonl"),
    )


def align_episode(path):
    path = Path(path)
    rows = list(_trajectory(*_load(path)))
    _write(path / "trajectory.jsonl", rows)
    return rows


def validate_episode(path):
    path = Path(path)
    errors = []
    result = {"path": str(path), "valid": False, "errors": errors}
    try:
        meta, frames, events = _load(path)
        for key in FIELDS:
            if not isinstance(meta.get(key), str) or not meta[key].strip():
                errors.append("missing " + key)
        if meta["schema_version"] != 2 or meta["collection_source"] not in (
            "teacher",
            "human",
            "takeover",
            "dagger",
        ):
            errors.append("schema or source")
        if not meta["window_identity"] or not meta["outcome"] or meta["fps"] <= 0:
            errors.append("incomplete metadata")
        if (
            not frames
            or len(frames) != meta["captured_frames"]
            or meta["dropped_frames"] < 0
        ):
            errors.append("frame count")
        previous_id = previous_time = -1
        size = 0
        for f in frames:
            fid, start, end = f["frame_id"], f["capture_start_ms"], f["capture_end_ms"]
            if not (
                fid > previous_id
                and previous_time < start <= end <= meta["duration_ms"]
            ):
                errors.append(f"frame order/timing {fid}")
            previous_id, previous_time = fid, start
            name = f["image_path"]
            image = path / name
            if name != f"frames/{fid:06d}.png" or not image.is_file():
                errors.append("missing or invalid " + name)
                continue
            size += image.stat().st_size
            bgr = cv2.imread(str(image))
            if (
                bgr is None
                or bgr.shape[:2] != (f["height"], f["width"])
                or len(f["mean_bgr"]) != 3
            ):
                errors.append("corrupt " + name)
        if size != meta["bytes_written"] or meta["avg_frame_kb"] < 0:
            errors.append("image bytes")
        down = set()
        last = 0
        for e in events:
            key, at, kind = e["key"], e["at_ms"], e["event_type"]
            if not last <= at <= meta["duration_ms"]:
                errors.append("event timing")
            last = at
            if e["source"] not in ("human", "teacher", "takeover", "policy") or not key:
                errors.append("event source/key")
            if kind == "KEY_DOWN" and key not in down:
                down.add(key)
            elif kind == "KEY_UP" and key in down:
                down.remove(key)
            else:
                errors.append("invalid edge " + key)
        if down:
            errors.append(f"dangling keys {sorted(down)}")
        trajectory = list(_trajectory(meta, frames, events))
        if _rows(path / "trajectory.jsonl") != trajectory:
            errors.append("stale trajectory")
        active = [set(r["held_keys"] + r["pressed_keys"]) for r in trajectory]
        n = max(1, len(active))
        move = sum(bool(keys & {"LEFT", "RIGHT"}) for keys in active) / n
        result.update(
            valid=not errors,
            frames=len(frames),
            events=len(events),
            move_ratio=move,
            stop_ratio=1 - move,
            interact_ratio=sum("UP" in keys for keys in active) / n,
            key_ratios={
                k: sum(k in keys for keys in active) / n
                for k in sorted({e["key"] for e in events})
            },
            mb_per_min=sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
            * 60000
            / max(1, meta["duration_ms"])
            / 1e6,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError, cv2.error) as exc:
        errors.append(str(exc))
        result["valid"] = False
    return result


def validate_dataset(path):
    path = Path(path)
    if (path / "meta.json").exists() or (path / "frames.jsonl").exists():
        return validate_episode(path)
    reports = [validate_episode(p) for p in sorted(path.glob("*")) if p.is_dir()]
    return {
        "valid": bool(reports) and all(r["valid"] for r in reports),
        "episodes": reports,
    }


def assert_no_holdout_leakage(meta, frozen_holdout, *, blocked_spawn_buckets=()):
    from .dataset_v2 import check_correction, frozen_ids

    locked = frozen_ids(frozen_holdout) if frozen_holdout is not None else set()
    check_correction(meta, locked, blocked_spawn_buckets or ())


class Recorder:
    def __init__(
        self,
        root,
        task,
        backend,
        *,
        mode,
        window_identity,
        fps=20,
        maxsize=32,
        poll_interval_ms=2,
        sampler=None,
        recording_session_id=None,
        parent_trajectory_id=None,
        save_snapshot_id="unknown",
        spawn_bucket="unknown",
        instruction_family_id: str | None = None,
        frozen_holdout=None,
        blocked_spawn_buckets=(),
        policy=None,
        takeover_event=None,
        vla_checkpoint=None,
    ):
        if not 0 < fps <= 1000 or maxsize < 1 or not 0 < poll_interval_ms < math.inf:
            raise ValueError("invalid recording cadence or capacity")
        from .dataset_v2 import resolve_instruction

        if mode not in ("teacher", "human", "takeover", "dagger"):
            raise ValueError("unknown recording mode")
        if instruction_family_id is not None:
            task = replace(
                task,
                instruction=resolve_instruction(task.task_id, instruction_family_id),
            )
        self.takeover_event = takeover_event or Event()
        self.policy = policy
        eid = uuid4().hex
        self.path = Path(root) / eid
        self.task, self.backend, self.sampler = task, backend, sampler
        self.meta = {
            "schema_version": 2,
            "episode_id": eid,
            "task_id": task.task_id,
            "instruction": task.instruction,
            "instruction_id": task.instruction_id,
            "recording_session_id": recording_session_id or eid,
            "parent_trajectory_id": parent_trajectory_id or eid,
            "save_snapshot_id": save_snapshot_id,
            "spawn_bucket": spawn_bucket,
            "instruction_family_id": instruction_family_id or task.task_id,
            "takeover_at_ms": None,
            "room_id": "dirtmouth",
            "teacher_version": "dirtmouth_rule.1c" if mode == "teacher" else "none",
            "collection_source": mode,
            "window_identity": window_identity,
            "fps": fps,
            "poll_interval_ms": poll_interval_ms if mode != "teacher" else None,
            "captured_frames": 0,
            "dropped_frames": 0,
            "bytes_written": 0,
            "max_poll_gap_ms": 0,
        }
        if (
            mode in ("takeover", "dagger")
            or frozen_holdout is not None
            or blocked_spawn_buckets
        ):
            assert_no_holdout_leakage(
                self.meta, frozen_holdout, blocked_spawn_buckets=blocked_spawn_buckets
            )
            if vla_checkpoint is not None:
                from .vla_model import load_vla_checkpoint
                from .vla_policy import VLAPolicy

                if policy is not None:
                    raise ValueError("choose one autonomous policy")
                self.policy = VLAPolicy(
                    load_vla_checkpoint(vla_checkpoint, require_live_gate=True)
                )
                self.meta["teacher_version"] = str(vla_checkpoint)
            elif policy == "rule":
                self.policy = DirtmouthRulePolicy()
                self.meta["teacher_version"] = "dirtmouth_rule.1c"
            elif policy is None:
                self.meta["takeover_at_ms"] = 0
            else:
                self.meta["teacher_version"] = type(policy).__name__
        elif policy is not None or vla_checkpoint is not None:
            raise ValueError("autonomous rollout options require takeover or dagger")
        self.queue = Queue(maxsize)
        self.events = []
        self.held = set()
        self.stop = Event()
        self.condition = Condition()
        self.latest = None
        self.errors = []
        self.origin = time.perf_counter_ns()

    def now(self):
        return (time.perf_counter_ns() - self.origin) // 1_000_000

    def sample(self, at, keys):
        current = set(keys)
        for key in sorted(self.held ^ current):
            self.events.append(
                {
                    "at_ms": at,
                    "key": key,
                    "event_type": "KEY_DOWN" if key in current else "KEY_UP",
                    "source": "takeover"
                    if self.meta["collection_source"] == "dagger"
                    else self.meta["collection_source"],
                }
            )
        self.held = current

    def _pace(self, deadline, interval):
        # Event.wait(2 ms) can take a full 15.6 ms Windows timer tick.
        deadline += interval
        now = self.now()
        while now < deadline and not self.stop.is_set():
            time.sleep(min(0.05, (deadline - now) / 1000))
            now = self.now()
        return max(deadline, now - interval + 1)

    def _poll(self, runner=None, poll_ready=None):
        last = 0
        deadline = self.now()
        try:
            while not self.stop.is_set():
                at = self.now()
                autonomous = runner is not None and self.meta["takeover_at_ms"] is None
                # Snapshot ownership around the OS poll without holding the executor
                # lock during user-provided callbacks.
                event_idx = len(runner.key_events) if autonomous else 0
                owned = runner.held_keys if autonomous else set()
                keys = set(self.sampler()) if self.sampler else set()
                if runner is not None:
                    if (
                        self.backend.is_emergency_stopped()
                        or self.backend.is_cancelled()
                        or not self.backend.is_focused()
                    ):
                        self.stop.set()
                        return
                    if autonomous:
                        with runner.executor.lock:
                            if not runner.running:
                                self.stop.set()
                                return
                            if getattr(self.backend, "controls_os_keys", False):
                                keys -= (
                                    owned
                                    | runner.held_keys
                                    | {
                                        e.key
                                        for e in runner.executor.key_events[event_idx:]
                                    }
                                )
                            if keys or self.takeover_event.is_set():
                                runner.cancel()
                                if runner.executor.residual_keys:
                                    raise RuntimeError("unsafe takeover: residual keys")
                                at = self.now()
                                self.meta["takeover_at_ms"] = at
                if runner is None or self.meta["takeover_at_ms"] is not None:
                    self.sample(at, keys)
                if poll_ready is not None and not poll_ready.is_set():
                    poll_ready.set()
                self.meta["max_poll_gap_ms"] = max(
                    self.meta["max_poll_gap_ms"], at - last
                )
                last = at
                deadline = self._pace(deadline, self.meta["poll_interval_ms"])
        finally:
            if poll_ready is not None:
                poll_ready.set()

    def submit(self, frame, start, end):
        try:
            self.queue.put_nowait((frame, start, end))
        except Full:
            self.meta["dropped_frames"] += 1

    def _capture(self):
        fid = 0
        deadline = self.now()
        while not self.stop.is_set():
            if (
                self.meta["collection_source"] != "teacher"
                and not self.backend.is_focused()
            ):
                self.stop.set()
                break
            start = self.now()
            fid += 1
            frame = self.backend.capture_frame(fid, start)
            self.submit(frame, start, self.now())
            with self.condition:
                self.latest = frame
                self.condition.notify_all()
            deadline = self._pace(deadline, 1000 / self.meta["fps"])

    def _writer(self):
        m = self.meta
        with (self.path / "frames.jsonl").open("w", encoding="utf8") as file:
            while (item := self.queue.get()) is not None:
                frame, start, end = item
                name = f"frames/{frame.frame_id:06d}.png"
                image = frame.image
                if not cv2.imwrite(
                    str(self.path / name), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]
                ):
                    raise OSError(name)
                m["bytes_written"] += (self.path / name).stat().st_size
                m["captured_frames"] += 1
                print(
                    json.dumps(
                        {
                            "frame_id": frame.frame_id,
                            "capture_start_ms": start,
                            "capture_end_ms": end,
                            "image_path": name,
                            "width": image.shape[1],
                            "height": image.shape[0],
                            "mean_bgr": cv2.mean(image)[:3],
                        }
                    ),
                    file=file,
                )
        m["avg_frame_kb"] = m["bytes_written"] / max(1, m["captured_frames"]) / 1024
        _write(self.path / "input_events.jsonl", self.events)
        (self.path / "meta.json").write_text(
            json.dumps(m, ensure_ascii=False, indent=2), encoding="utf8"
        )
        align_episode(self.path)

    def _worker(self, fn):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - re-raised after all workers stop
            self.errors.append(exc)
            self.stop.set()

    def run(self, duration_s=30):
        (self.path / "frames").mkdir(parents=True)
        writer = Thread(target=self._worker, args=(self._writer,))
        capture = Thread(target=self._worker, args=(self._capture,))
        poll = Thread(target=self._worker, args=(self._poll,))
        runner = None
        writer.start()
        self.origin = time.perf_counter_ns()
        outcome = "error"
        try:
            # Preserve even a one-poll press before any policy worker can start.
            if self.policy is not None:
                initial = set(self.sampler()) if self.sampler else set()
                if initial or self.takeover_event.is_set():
                    self.meta["takeover_at_ms"] = 0
                    self.sample(0, initial)
            if self.meta["collection_source"] == "teacher":
                perceive = DirtmouthPerceptor()
                with LiveRunnerV2(
                    _TeacherBackend(self, capture),
                    self.task,
                    DirtmouthRulePolicy(perceive),
                    verifier=DirtmouthTaskVerifier(perceive),
                    perception=perceive,
                    policy_id="dirtmouth_rule",
                    model_revision="1c",
                    clock_ns=time.perf_counter_ns,
                ) as runner:
                    outcome = runner.run().to_dict()
            elif self.policy is not None and self.meta["takeover_at_ms"] is None:
                from .live_telemetry import live_budget
                from .vla_policy import VLAPolicy

                vla = isinstance(self.policy, VLAPolicy)
                k = self.policy.engine.config.history_k if vla else 2
                poll_ready = Event()
                guarded = _TakeoverGuardedPolicy(
                    self.policy, self.takeover_event, poll_ready, self.stop
                )
                with LiveRunnerV2(
                    _TeacherBackend(self, capture),
                    live_budget(self.task) if vla else self.task,
                    guarded,
                    verifier=DirtmouthTaskVerifier(
                        DirtmouthPerceptor(), independent=True
                    ),
                    perception=None,
                    history_k=k,
                    ring_capacity=max(8, k),
                    policy_id="vla" if vla else "teacher",
                    model_revision=self.meta["teacher_version"],
                ) as runner:
                    runner.start_task()
                    poll = Thread(
                        target=self._worker,
                        args=(lambda: self._poll(runner, poll_ready),),
                    )
                    poll.start()
                    self.stop.wait(max(0, duration_s - self.now() / 1000))
                    runner.cancel()
                    summary = runner.wait()
                    if summary.residual_keys or summary.uncertain_keys:
                        raise RuntimeError("unsafe autonomous release")
                    outcome = (
                        summary.to_dict()
                        if self.meta["takeover_at_ms"] is None
                        else ("stopped" if self.stop.is_set() else "duration")
                    )
            else:
                poll.start()
                capture.start()
                outcome = "focus_lost" if self.stop.wait(duration_s) else "duration"
        except KeyboardInterrupt:
            outcome = "interrupted"
        finally:
            self.stop.set()
            with self.condition:
                self.condition.notify_all()
            if runner is not None:
                try:
                    runner.wait_workers(timeout=5.0)
                except (TimeoutError, RuntimeError) as exc:
                    self.errors.append(exc)
            for thread in (poll, capture):
                if thread.ident is not None:
                    thread.join()
            self.meta.update(
                duration_ms=self.now(), outcome="error" if self.errors else outcome
            )
            # Close only the recorded timeline. Never inject or infer teacher releases.
            if self.meta["collection_source"] in ("human", "takeover", "dagger"):
                self.meta["eof_released_keys"] = sorted(self.held)
                self.sample(self.meta["duration_ms"], set())
            while writer.is_alive():
                try:
                    self.queue.put(None, timeout=0.1)
                    break
                except Full:
                    continue
            writer.join()
        if self.errors:
            raise self.errors[0]
        return self.path


class _TakeoverGuardedPolicy:
    """Gate autonomous decisions until the takeover watcher completes its initial poll."""

    def __init__(self, inner, takeover_event, poll_ready, stop):
        self.inner = inner
        self.takeover_event = takeover_event
        self.poll_ready = poll_ready
        self.stop = stop

    def require_live_gate(self):
        if hasattr(self.inner, "require_live_gate"):
            self.inner.require_live_gate()

    def for_session(self):
        inner = (
            self.inner.for_session()
            if hasattr(self.inner, "for_session")
            else self.inner
        )
        return _TakeoverGuardedPolicy(
            inner, self.takeover_event, self.poll_ready, self.stop
        )

    def decide(self, inputs):
        from .contracts_v2 import PolicyOutput

        while not self.poll_ready.is_set() and not self.stop.is_set():
            if self.takeover_event.is_set():
                return PolicyOutput(None, stop_requested=True)
            self.poll_ready.wait(0.005)
        if self.takeover_event.is_set() or self.stop.is_set():
            return PolicyOutput(None, stop_requested=True)
        return self.inner.decide(inputs)


class _TeacherBackend:
    """Keep GDI capture independent of template inference and executor sends."""

    def __init__(self, recorder, capture):
        self.rec = recorder
        self.capture = capture

    def __getattr__(self, name):
        return getattr(self.rec.backend, name)

    def preflight(self):
        report = self.rec.backend.preflight()
        if report.ok:
            self.capture.start()
        return report

    def capture_frame(self, frame_id, captured_at_ms):
        r = self.rec
        requested = r.now()
        with r.condition:
            while not r.stop.is_set():
                if r.latest is not None and r.latest.captured_at_ms >= requested:
                    return FramePacket(
                        frame_id, captured_at_ms, Source.LIVE, r.latest.image
                    )
                r.condition.wait(0.05)
        raise RuntimeError("recording stopped")

    def send_key(self, key, event_type):
        self.rec.backend.send_key(key, event_type)
        self.rec.events.append(
            {
                "at_ms": self.rec.now(),
                "key": key,
                "event_type": event_type,
                "source": "teacher"
                if self.rec.meta["collection_source"] == "teacher"
                else "policy",
            }
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Record Dirtmouth (F9 takeover, Ctrl+Alt+F10 autonomous emergency stop)"
    )
    parser.add_argument("--validate", type=Path)
    parser.add_argument(
        "--mode", choices=("teacher", "human", "dagger", "takeover"), default="human"
    )
    parser.add_argument("--task", choices=list(DirtmouthTaskId), default="elderbug")
    parser.add_argument("--root", type=Path, default=Path("episodes"))
    parser.add_argument("--duration-s", type=float, default=30)
    parser.add_argument("--fps", type=float, default=20)
    parser.add_argument("--maxsize", type=int, default=32)
    parser.add_argument("--poll-interval-ms", type=float, default=2)
    parser.add_argument("--window-title", default="Hollow Knight")
    parser.add_argument("--hwnd", type=int)
    parser.add_argument("--focus-wait", type=float, default=30)
    parser.add_argument("--scancode", action="store_true")
    parser.add_argument("--recording-session-id")
    parser.add_argument("--parent-trajectory-id")
    parser.add_argument("--save-snapshot-id", default="unknown")
    parser.add_argument("--spawn-bucket", default="unknown")
    parser.add_argument("--instruction-family-id")
    parser.add_argument("--frozen-holdout", type=Path)
    parser.add_argument("--blocked-spawn-buckets", nargs="+", default=[])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--vla-checkpoint", type=Path)
    group.add_argument("--policy", choices=["rule"])
    args = parser.parse_args(argv)
    if args.validate:
        report = validate_dataset(args.validate)
    else:
        task = dirtmouth_task_spec(args.task)
        hwnd = resolve_hwnd(
            hwnd=args.hwnd, window_title=None if args.hwnd else args.window_title
        )

        takeover = Event()

        def sample():
            if (args.policy or args.vla_checkpoint) and is_os_key_down(0x78):  # F9
                takeover.set()
            state = sample_os_keys(task.allowed_keys, samples=1, interval_s=0.0)
            if not state["verified"]:
                raise RuntimeError("key state unavailable")
            return state["down_keys"]

        with Win32Backend(hwnd, use_scancode=args.scancode) as backend:
            recorder = Recorder(
                args.root,
                task,
                backend,
                mode=args.mode,
                window_identity=get_window_identity(hwnd),
                fps=args.fps,
                maxsize=args.maxsize,
                poll_interval_ms=args.poll_interval_ms,
                sampler=sample,
                takeover_event=takeover,
                recording_session_id=args.recording_session_id,
                parent_trajectory_id=args.parent_trajectory_id,
                save_snapshot_id=args.save_snapshot_id,
                spawn_bucket=args.spawn_bucket,
                instruction_family_id=args.instruction_family_id,
                frozen_holdout=args.frozen_holdout,
                blocked_spawn_buckets=args.blocked_spawn_buckets,
                policy=args.policy,
                vla_checkpoint=args.vla_checkpoint,
            )
            if not _wait_focus(backend, args.focus_wait) or (
                recorder.policy is None and sample()
            ):
                parser.error("focus game and release control keys")
            path = recorder.run(args.duration_s)
            if args.mode == "teacher":
                post = sample_os_keys(task.allowed_keys, samples=3, interval_s=0.02)
        report = validate_episode(path)
        if args.mode == "teacher":
            report["post_os_keys"] = post
            report["os_release_verified"] = post["verified"] and not post["down_keys"]
        report["outcome"] = recorder.meta["outcome"]
        report["dropped_frames"] = recorder.meta["dropped_frames"]
    print(json.dumps(report, indent=2))
    return int(not report["valid"] or not report.get("os_release_verified", True))


if __name__ == "__main__":
    raise SystemExit(main())
