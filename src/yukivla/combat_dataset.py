"""Combat v1 episodes and immutable holdout membership."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from .combat_config import CombatVLAConfig
from .combat_timeline import CombatTimeline

SCHEMA = {"schema_family": "yukivla.combat.v1", "schema_version": 1}
FIELDS = ("episode_id", "recording_session_id", "spawn_bucket")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def _hash(data):
    return sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _schema(meta):
    if not isinstance(meta, dict) or any(
        meta.get(k) != v or type(meta[k]) != type(v) for k, v in SCHEMA.items()
    ):
        raise ValueError("combat schema")


def _load(path, audit=False):
    path = Path(path).resolve()
    digest = sha256()

    def read(name):
        p = path / name
        if p.resolve().parent != path or p.is_symlink():
            raise ValueError("unsafe episode file")
        data = p.read_bytes()
        digest.update(sha256(data).digest())
        return data

    meta = json.loads(read("meta.json"))
    _schema(meta)
    for key in (*FIELDS, "room_id", "task_id", "instruction"):
        if not isinstance(meta.get(key), str) or not meta[key].strip():
            raise ValueError(key)
    if meta["outcome"] != "SUCCESS" or any(
        type(meta[k]) is not bool for k in ("enable_dash", "enable_focus")
    ):
        raise ValueError("ineligible episode")
    if (
        not isinstance(meta["bindings"], dict)
        or not {"left", "right", "up", "down", "attack", "jump"}
        <= meta["bindings"].keys()
    ):
        raise ValueError("bindings")
    frames = [json.loads(line) for line in read("frames.jsonl").splitlines()]
    events = [json.loads(line) for line in read("input_events.jsonl").splitlines()]
    if not frames or type(meta["duration_ms"]) != int or meta["duration_ms"] <= 0:
        raise ValueError("empty episode")
    if meta.get("collection_source") in ("dagger", "takeover") and not meta.get(
        "parent_trajectory_id"
    ):
        raise ValueError("missing takeover parent")
    if meta.get("frames", len(frames)) != len(frames) or meta.get(
        "dropped_frames", 0
    ) != len(meta.get("dropped_frame_ids", [])):
        raise ValueError("frame counts")
    last = prev = -1
    seen = set()
    for f in frames:
        t, i, name = f["at_ms"], f["frame_id"], f["path"]
        if (
            type(t) != int
            or type(i) != int
            or not last < t <= meta["duration_ms"]
            or i <= prev
            or name in seen
        ):
            raise ValueError("frame order")
        last, prev = t, i
        seen.add(name)
        if Path(name).name != name or Path(name).suffix not in (".jpg", ".png"):
            raise ValueError("frame path")
        if audit:
            image = cv2.imdecode(np.frombuffer(read(name), np.uint8), cv2.IMREAD_COLOR)
            if image is None or (
                "client_rect" in meta
                and meta["client_rect"] != [0, 0, image.shape[1], image.shape[0]]
            ):
                raise ValueError("corrupt frame")
    takeover = meta.get("takeover_ms", 0)
    if type(takeover) != int or not 0 <= takeover < meta["duration_ms"]:
        raise ValueError("takeover timestamp")
    for e in events:
        if (
            type(e["at_ms"]) != int
            or (
                e["source"] != "human"
                and not (
                    e["source"] == "policy"
                    and e["at_ms"] < takeover
                    and meta.get("collection_source") in ("dagger", "takeover")
                )
            )
            or type(e["poll_index"]) != int
            or min(e["at_ms"], e["poll_index"]) < 0
            or any(type(e[k]) != bool for k in ("same_poll_ambiguous", "synthetic_eof"))
        ):
            raise ValueError("event schema")
    timeline = CombatTimeline(meta, events)
    if timeline.unbalanced or sorted(meta.get("final_held_keys", [])) != sorted(
        e["key"] for e in events if e["synthetic_eof"]
    ):
        raise ValueError("unbalanced events")
    return meta, frames, timeline, digest.hexdigest()


def _entry(path):
    m, frames, tl, digest = _load(path, True)
    flags = [
        k
        for k in (
            "long_poll_gaps",
            "dropped_frames",
            "initial_held_keys",
            "final_held_keys",
        )
        if m.get(k)
    ]
    parent = m.get("parent_trajectory_id") or m["episode_id"]
    if not isinstance(parent, str) or not parent.strip():
        raise ValueError("parent")
    return dict(
        {k: m[k] for k in FIELDS},
        path=str(Path(path).resolve()),
        parent_trajectory_id=parent,
        sha256=digest,
        quality_flags=flags,
        frames=len(frames),
        attacks=len(tl.attacks),
        jumps=len(tl.jumps),
        short_hop_count=tl.short_hop_count,
    )


def validate_combat_episode(path):
    try:
        return dict(valid=True, **_entry(path))
    except (ValueError, KeyError, TypeError, OSError, cv2.error) as exc:
        return {"valid": False, "error": str(exc), "quality_flags": ["invalid"]}


def _ids(e):
    return {
        ("trajectory", e["episode_id"]),
        ("trajectory", e.get("parent_trajectory_id") or e["episode_id"]),
        ("session", e["recording_session_id"]),
        ("spawn", e["spawn_bucket"]),
    }


def _check(splits, blocked):
    if set(splits) != {"train", "val", "holdout"}:
        raise ValueError("splits")
    used = set()
    names = set()
    paths = set()
    frozen = {Path(e["path"]).resolve() for e in splits["holdout"]}
    for split, rows in splits.items():
        if not rows:
            raise ValueError("empty " + split)
        current = set()
        for e in rows:
            path = Path(e["path"]).resolve()
            if split != "holdout" and any(path.is_relative_to(p) for p in frozen):
                raise ValueError("protected holdout path")
            if e["episode_id"] in names or path in paths or used & _ids(e):
                raise ValueError("split leakage")
            if split != "holdout" and e["spawn_bucket"] in blocked:
                raise ValueError("blocked spawn bucket")
            names.add(e["episode_id"])
            paths.add(path)
            current.update(_ids(e))
        used.update(current)


def _partition(entries, held, pins):
    # Merge transitively connected sessions, trajectories and spawn buckets.
    groups = []
    for e in entries:
        ids, rows = _ids(e), [e]
        for group in groups.copy():
            if ids & group[0]:
                groups.remove(group)
                ids.update(group[0])
                rows.extend(group[1])
        groups.append((ids, rows))
    splits = {"train": [], "val": [], "holdout": list(held)}
    free = []
    for ids, rows in groups:
        choices = {
            name
            for name, sessions in pins.items()
            if any(("session", s) in ids for s in sessions)
        }
        if len(choices) > 1 or held and "holdout" in choices:
            raise ValueError("conflicting split pins")
        if choices:
            splits[choices.pop()].extend(rows)
        else:
            free.append(rows)
    for split in ("holdout", "val", "train"):
        if not splits[split] and free:
            splits[split].extend(free.pop())
    for rows in free:
        splits["train"].extend(rows)
    return splits


def build_combat_manifest(
    episodes_dir,
    output,
    frozen_holdout=None,
    *,
    extra_episode_dirs=(),
    train_sessions=None,
    val_sessions=None,
    holdout_sessions=None,
    blocked_spawn_buckets=(),
    reuse_frozen_holdout=False,
):
    output = Path(output).resolve()
    previous = _read(output) if output.exists() else {}
    side = Path(
        frozen_holdout
        or previous.get("holdout_manifest", output.with_name("combat_holdout.json"))
    ).resolve()
    if side == output:
        raise ValueError("protected holdout")
    held = []
    blocked = set(blocked_spawn_buckets) | set(
        previous.get("blocked_spawn_buckets", [])
    )
    if previous or frozen_holdout or side.exists() or reuse_frozen_holdout:
        seal = _read(side)
        _schema(seal)
        held = seal["episodes"]
        if (
            not held
            or _hash(held) != seal["sha256"]
            or previous
            and previous["holdout_sha256"] != seal["sha256"]
        ):
            raise ValueError("holdout seal")
        blocked.update(seal.get("blocked_spawn_buckets", []))
    protected = {Path(e["path"]).resolve() for e in held}
    locked = set().union(*map(_ids, held))

    def protected_path(p):
        return any(p.is_relative_to(h) for h in protected)

    if protected_path(output) or protected_path(side):
        raise ValueError("protected destination")
    entries = []
    for root in (episodes_dir, *extra_episode_dirs):
        root = Path(root).resolve()
        if protected_path(root):
            continue
        for path in sorted(root.iterdir()):
            if (
                protected_path(path.resolve())
                or not path.is_dir()
                or not (path / "meta.json").exists()
            ):
                continue
            if (path / "meta.json").is_symlink():
                raise ValueError("unsafe metadata")
            m = _read(path / "meta.json")
            if locked & _ids(m) or m["spawn_bucket"] in blocked:
                raise ValueError("frozen holdout or blocked spawn bucket")
            entries.append(_entry(path))
    pins = {
        "train": train_sessions or (),
        "val": val_sessions or (),
        "holdout": holdout_sessions or (),
    }
    known = {e["recording_session_id"] for e in (*entries, *held)}
    if any(set(sessions) - known for sessions in pins.values()):
        raise ValueError("unknown split session")
    if any(("session", s) in locked for name in ("train", "val") for s in pins[name]):
        raise ValueError("frozen session pin")
    splits = _partition(entries, held, pins)
    _check(splits, blocked)
    digest = _hash(splits["holdout"])
    manifest = dict(
        **SCHEMA,
        splits=splits,
        holdout_manifest=str(side),
        holdout_sha256=digest,
        blocked_spawn_buckets=sorted(blocked),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if not held:
        side.parent.mkdir(parents=True, exist_ok=True)
        with side.open("x", encoding="utf8") as file:
            json.dump(
                dict(
                    **SCHEMA,
                    episodes=splits["holdout"],
                    sha256=digest,
                    blocked_spawn_buckets=sorted(blocked),
                ),
                file,
            )
    output.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return manifest


def audit_entries(rows):
    for e in rows:
        if e != _entry(e["path"]):
            raise ValueError("combat episode changed")


def verify_combat_manifest(manifest, verify_files=True):
    m = manifest if isinstance(manifest, dict) else _read(manifest)
    _schema(m)
    seal = _read(m["holdout_manifest"])
    _schema(seal)
    splits = m["splits"]
    if (
        seal["episodes"] != splits["holdout"]
        or seal["sha256"] != _hash(seal["episodes"])
        or seal["sha256"] != m["holdout_sha256"]
    ):
        raise ValueError("holdout seal")
    _check(splits, set(m["blocked_spawn_buckets"]) | set(seal["blocked_spawn_buckets"]))
    if verify_files:
        for split in ("train", "val"):
            audit_entries(splits[split])
    return m


def combat_dataset_stats(manifest):
    m = verify_combat_manifest(manifest, False)
    return {
        split: dict(
            episodes=len(rows),
            **{
                k: sum(e[k] for e in rows)
                for k in ("frames", "attacks", "jumps", "short_hop_count")
            },
        )
        for split, rows in m["splits"].items()
    }


@dataclass(frozen=True)
class CombatSample:
    frame_paths: tuple
    history_candidates: tuple
    instruction: str
    targets: dict
    masks: dict
    sample_weight: float
    at_ms: int
    episode_id: str


def episode_samples(
    entry, config, latency_offset_ms=0, history_dt_range=None, *, trim_leading_stop=False
):
    path = Path(entry["path"])
    meta, frames, tl, _ = _load(path)
    if any(getattr(config, k) and not meta[k] for k in ("enable_dash", "enable_focus")):
        raise ValueError("missing ability")
    samples = []
    history = []
    k = config.history_k
    low = 0
    seen_active = not trim_leading_stop
    for frame in frames:
        t = frame["at_ms"]
        history.append((t, path / frame["path"]))
        paths = tuple(p for _, p in history[-k:])
        paths = (paths[0],) * (k - len(paths)) + paths
        candidates = ()
        if history_dt_range:
            lo, hi = history_dt_range
            if not 0 < lo <= hi:
                raise ValueError("history_dt_range")
            while low < len(history) - 1 and history[low + 1][0] < t - hi * (k - 1):
                low += 1
            candidates = tuple(history[low:])
        targets, masks = tl.sample(t, config, latency_offset_ms)
        if not seen_active:
            if any(targets[name][0] for name in targets):
                seen_active = True
            else:
                continue
        start = t + latency_offset_ms
        boost = targets["attack"][0] or tl.jump_edge_in(
            start, start + config.step_duration_ms
        )
        samples.append(
            CombatSample(
                paths,
                candidates,
                meta["instruction"],
                targets,
                masks,
                3.0 if boost and masks["attack"][0] else 1.0,
                t,
                entry["episode_id"],
            )
        )
    return samples, tl


def build_combat_samples(
    manifest,
    split="train",
    *,
    config: CombatVLAConfig,
    latency_offset_ms=0,
    history_dt_range=None,
    trim_leading_stop=False,
):
    if split not in ("train", "val"):
        raise ValueError("sealed split")
    if split != "train" and trim_leading_stop:
        raise ValueError("trim_leading_stop is train-only")
    rows = verify_combat_manifest(manifest, False)["splits"][split]
    audit_entries(rows)
    return [
        s
        for row in rows
        for s in episode_samples(
            row,
            config,
            latency_offset_ms,
            history_dt_range,
            trim_leading_stop=trim_leading_stop,
        )[0]
        if any(map(any, s.masks.values()))
    ]
