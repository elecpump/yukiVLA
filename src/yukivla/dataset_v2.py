"""Pilot splits. Paths are absolute. Keep the frozen sidecar under version control."""

import argparse
import json
import random
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, pairwise
from pathlib import Path

import cv2
import numpy as np

from . import recorder
from .hk_dirtmouth import dirtmouth_task_spec


# Canonical recorder family IDs are task names. Each new phrase gets its own ID.
def _families(task, train, holdout):
    return {
        "train": {task: dirtmouth_task_spec(task).instruction, task + ".train": train},
        "holdout": {f"{task}.holdout.{i}": phrase for i, phrase in enumerate(holdout)},
    }


INSTRUCTION_FAMILIES = {
    "elderbug": _families(
        "elderbug",
        "去找虫长老说话",
        (
            "听听虫长老怎么说",
            "和镇上的虫长老聊几句",
            "向虫长老打个招呼",
            "过去跟虫长老交谈",
        ),
    ),
    "bench": _families(
        "bench",
        "去长椅上坐坐",
        (
            "到镇上的长椅歇脚",
            "找张长椅坐下来",
            "在德特茅斯的长椅上歇一会儿",
            "让小骑士坐上长椅",
        ),
    ),
    "mapshop": _families(
        "mapshop",
        "读一下地图店的告示",
        (
            "看看地图店门前写了什么",
            "去查看地图铺的通知",
            "读读地图商店门口的留言",
            "检查一下地图店外的布告",
        ),
    ),
}
RESERVED = {
    k for families in INSTRUCTION_FAMILIES.values() for k in families["holdout"]
}
IDS = ("episode_id", "recording_session_id", "parent_trajectory_id")
SLICES = ("in_distribution", "unseen_spawn", "unseen_instruction_family", "unseen_both")
SPLITS = ("train", "val", "holdout")


def resolve_instruction(task_id, family_id):
    for registry in INSTRUCTION_FAMILIES.get(task_id, {}).values():
        if family_id in registry:
            return registry[family_id]
    raise ValueError(f"unknown instruction family {family_id} for {task_id}")


def frozen_ids(path):
    return {e[k] for e in _frozen(path)["episodes"] for k in IDS if e.get(k)}


def check_correction(entry, locked, blocked_spawn_buckets=()):
    for key in IDS:
        if entry.get(key) in locked:
            raise ValueError(f"frozen holdout {key} collision")
    if entry.get("instruction_family_id") in RESERVED:
        raise ValueError("reserved holdout instruction family")
    if entry.get("spawn_bucket") in blocked_spawn_buckets:
        raise ValueError("blocked holdout spawn bucket")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def trajectory(entry):
    return recorder._rows(Path(entry["path"]) / "trajectory.jsonl")


def labels(rows):
    """Direction at window end and every UP edge, including sub-frame pulses."""
    for row in rows:
        keys = set(row["held_keys"])
        up = []
        for event in row["events_in_window"]:
            key = event["key"]
            if event["event_type"] == "KEY_DOWN":
                keys.add(key)
                if key == "UP":
                    up.append(event["at_ms"])
            else:
                keys.discard(key)
        moves = keys & {"LEFT", "RIGHT"}
        if len(moves) > 1:
            raise ValueError("ambiguous recorded direction")
        yield next(iter(moves), "STOP"), up


def transitions(directions):
    for i, (a, b) in enumerate(pairwise(directions), 1):
        if a != b and a != "STOP":
            yield i, "stop" if b == "STOP" else "reversal"


def compute_transition_weights(rows, radius=1, boost=4.0):
    if radius < 0 or boost <= 1:
        raise ValueError("invalid transition weighting")
    directions, ups = zip(*labels(rows))
    events = list(transitions(directions))
    critical = {i for i, _ in events} | {i for i, edges in enumerate(ups) if edges}
    n = len(rows)
    weights = [1.0] * n
    for i in critical:
        for j in range(max(0, i - radius), min(n, i + radius + 1)):
            weights[j] = boost
    counts = Counter(directions)
    counts.update(
        UP=sum(map(bool, ups)),
        reversal=sum(k == "reversal" for _, k in events),
        move=n - counts["STOP"],
    )
    return weights, counts


def learning_curve_subsets(train, sizes=(50, 100, 200, 300), seed=42):
    """Round-robin across tasks. Omit targets larger than the training pool."""
    groups = defaultdict(list)
    for e in sorted(train, key=lambda e: e["episode_id"]):
        groups[e["task_id"]].append(e["episode_id"])
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    order = []
    while len(order) < len(train):
        order.extend(groups[t].pop() for t in sorted(groups) if groups[t])
    return {n: order[:n] for n in sizes if 0 < n <= len(order)}


def _entry(path):
    report = recorder.validate_episode(path)
    if not report["valid"]:
        raise ValueError(report)
    meta = read_json(path / "meta.json")
    family, phrase = meta["instruction_family_id"], meta["instruction"]
    if meta["task_id"] not in INSTRUCTION_FAMILIES:
        raise ValueError("unknown task")
    for task, families in INSTRUCTION_FAMILIES.items():
        for registry in families.values():
            if (family in registry or phrase in registry.values()) and (
                task != meta["task_id"] or registry.get(family) != phrase
            ):
                raise ValueError("instruction family mismatch")
    digest = sha256()
    for name in ("meta.json", "frames.jsonl", "input_events.jsonl", "trajectory.jsonl"):
        digest.update(sha256((path / name).read_bytes()).digest())
    for frame in recorder._rows(path / "frames.jsonl"):
        digest.update(sha256((path / frame["image_path"]).read_bytes()).digest())
    entry = dict(
        {k: meta[k] for k in recorder.FIELDS}, path=str(path), sha256=digest.hexdigest()
    )
    if "takeover_at_ms" in meta:
        entry["takeover_at_ms"] = meta["takeover_at_ms"]
    return entry


def _match_schema(current, saved):
    # Old v2 entries already bind meta.json via sha256. Preserve their frozen shape.
    if "takeover_at_ms" not in saved:
        current.pop("takeover_at_ms", None)
    return current


def audit_entries(entries):
    for e in entries:
        actual = _match_schema(_entry(Path(e["path"])), e)
        if actual != {k: v for k, v in e.items() if k != "slice"}:
            raise ValueError("episode changed")


def _groups(entries):
    # Union by session OR parent, including transitive links.
    parents = list(range(len(entries)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    owners = {}
    for i, e in enumerate(entries):
        for key in IDS:
            other = owners.setdefault((key, e[key]), i)
            if key == "episode_id" and other != i:
                raise ValueError("duplicate episode_id")
            parents[root(i)] = root(other)
    groups = defaultdict(list)
    for i, e in enumerate(entries):
        groups[root(i)].append(e)
    return list(groups.values())


def _split(entries, frozen, pins=None):
    groups = _groups(entries)
    random.Random(42).shuffle(groups)
    holdout, pool = [], []
    locked = {e["episode_id"]: e for e in frozen or []}
    for group in groups:
        reserved = any(e["instruction_family_id"] in RESERVED for e in group)
        if frozen is not None:
            if any(e["episode_id"] in locked for e in group):
                for entry in group:
                    _match_schema(entry, locked.get(entry["episode_id"], {}))
                if any(locked.get(e["episode_id"]) != e for e in group):
                    raise ValueError("frozen holdout leakage or changed episode")
                holdout.extend(group)
                continue
            if reserved:
                raise ValueError("new reserved family after freeze")
        elif reserved:
            holdout.extend(group)
            continue
        pool.append(group)
    if frozen is not None:
        if len(holdout) != len(frozen):
            raise ValueError("missing frozen holdout")
    elif pins is None:
        for group in pool.copy():
            if len(pool) <= 2 or len(holdout) >= max(1, round(0.2 * len(entries))):
                break
            if all(e["collection_source"] not in ("dagger", "takeover") for e in group):
                holdout.extend(group)
                pool.remove(group)
    if not holdout or len(pool) < 2:
        raise ValueError("need independent train, val and eligible holdout groups")
    if pins is not None:
        train, val = pins
        sessions = {e["recording_session_id"] for group in pool for e in group}
        if sessions != train | val:
            raise ValueError(
                f"unpinned or missing sessions: {sessions ^ (train | val)}"
            )
        result = {"train": [], "val": [], "holdout": holdout}
        for group in pool:
            targets = {
                "train" if e["recording_session_id"] in train else "val" for e in group
            }
            if len(targets) != 1:
                raise ValueError("parent_trajectory_id links pinned splits")
            result[targets.pop()].extend(group)
        return result
    n = max(1, round(0.2 * len(pool)))
    return {
        "train": [e for group in pool[n:] for e in group],
        "val": [e for group in pool[:n] for e in group],
        "holdout": holdout,
    }


def _slice_fn(train):
    spawns = {e["spawn_bucket"] for e in train}
    families = {e["instruction_family_id"] for e in train}
    return lambda e: SLICES[
        (e["spawn_bucket"] not in spawns)
        + 2 * (e["instruction_family_id"] not in families)
    ]


def _check(splits):
    if set(splits) != set(SPLITS) or not all(splits.values()):
        raise ValueError("invalid splits")
    seen = {}
    classify = _slice_fn(splits["train"])
    for split, entries in splits.items():
        for e in entries:
            for key in IDS:
                pair = key, e[key]
                if pair in seen and (key == "episode_id" or seen[pair] != split):
                    raise ValueError("leakage: " + key)
                seen[pair] = split
            if split == "holdout" and e["collection_source"] in ("dagger", "takeover"):
                raise ValueError("dagger in holdout")
            if split != "holdout" and e["instruction_family_id"] in RESERVED:
                raise ValueError("reserved family")
            if split != "train" and e.get("slice") != classify(e):
                raise ValueError("invalid slice")


def detect_near_duplicates(splits, max_hamming=4, samples=3):
    """Report the closest sampled frame pair for each flagged episode pair."""

    def hashes(e):
        rows = trajectory(e)
        result = []
        for i in np.linspace(0, len(rows) - 1, min(samples, len(rows)), dtype=int):
            row = rows[i]
            gray = cv2.imread(
                str(Path(e["path"]) / row["image_path"]), cv2.IMREAD_GRAYSCALE
            )
            small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
            bits = np.packbits(small[:, 1:] > small[:, :-1])
            result.append((row["frame_id"], int.from_bytes(bits.tobytes())))
        return result

    groups = {
        s: [(e["episode_id"], hashes(e)) for e in entries]
        for s, entries in splits.items()
    }
    pairs = []
    for a, b in combinations(sorted(groups), 2):
        for x, hx in groups[a]:
            for y, hy in groups[b]:
                d, i, j = min(((u ^ v).bit_count(), i, j) for i, u in hx for j, v in hy)
                if d <= max_hamming:
                    pairs.append(
                        {
                            "splits": [a, b],
                            "episodes": [x, y],
                            "frames": [i, j],
                            "distance": d,
                        }
                    )
    return pairs


def _seal(entries):
    # Slice labels are relative to the current train set, not frozen identity.
    rows = sorted(
        ({k: v for k, v in e.items() if k != "slice"} for e in entries),
        key=lambda e: e["episode_id"],
    )
    data = {"schema_version": 2, "episodes": rows}
    return dict(
        data, sha256=sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    )


def _frozen(path):
    data = read_json(path)
    if data != _seal(data["episodes"]):
        raise ValueError("frozen holdout SHA-256 mismatch")
    return data


def _write(path, data, mode="w"):
    with path.open(mode, encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _protected_path(path, protected):
    if not protected:
        return False
    resolved = path.resolve()
    return resolved in protected or any(
        parent in protected for parent in resolved.parents
    )


def _audit_scope(splits, scope):
    if scope == "all":
        return splits
    if scope != "train_val_only":
        raise ValueError("unknown near_duplicates_scope")
    protected = {Path(e["path"]).resolve() for e in splits["holdout"]}
    locked = {e[k] for e in splits["holdout"] for k in IDS}
    subset = {k: splits[k] for k in ("train", "val")}
    for entries in subset.values():
        for e in entries:
            check_correction(e, locked)
            if _protected_path(Path(e["path"]), protected):
                raise ValueError("frozen path collision")
    return subset


def build_dataset_manifest(
    episodes_dir,
    output,
    frozen_holdout=None,
    *,
    extra_episode_dirs=(),
    train_sessions=None,
    val_sessions=None,
    blocked_spawn_buckets=(),
    reuse_frozen_holdout=False,
):
    pins = None
    if train_sessions is not None or val_sessions is not None:
        train, val = set(train_sessions or ()), set(val_sessions or ())
        if not train or not val or train & val:
            raise ValueError("both session sets must be non-empty and disjoint")
        pins = train, val
    output = Path(output).resolve()
    previous = read_json(output) if output.is_file() else None
    if reuse_frozen_holdout and not (previous or frozen_holdout):
        raise ValueError("reuse requires a frozen holdout")
    side = (
        Path(frozen_holdout).resolve()
        if frozen_holdout
        else Path(previous["holdout_manifest"])
        if previous
        else output.with_name("holdout_manifest.json")
    )
    if output == side:
        raise ValueError("output would overwrite holdout")
    frozen = _frozen(side) if previous or frozen_holdout or side.exists() else None
    if previous and previous["holdout_sha256"] != frozen["sha256"]:
        raise ValueError("frozen holdout SHA-256 changed since last build")
    held = frozen["episodes"] if frozen else None
    sealed = held if reuse_frozen_holdout else []
    protected = {Path(e["path"]).resolve() for e in sealed}
    names = {e["episode_id"] for e in sealed}
    locked = {e[k] for e in sealed for k in IDS}
    entries = []
    for root in (episodes_dir, *extra_episode_dirs):
        root = Path(root).resolve()
        if _protected_path(root, protected):
            continue
        for p in sorted(root.iterdir()):
            if p.name in names or _protected_path(p, protected) or not p.is_dir():
                continue
            if p == output.parent and not (p / "meta.json").exists():
                continue
            if reuse_frozen_holdout:
                check_correction(read_json(p / "meta.json"), locked)
            entries.append(_entry(p))
    splits = _split(entries + sealed, held, pins)
    if reuse_frozen_holdout:
        splits["holdout"] = [dict(e) for e in sealed]
    blocked = set(blocked_spawn_buckets)
    for e in splits["train"] + splits["val"]:
        if e["spawn_bucket"] in blocked:
            raise ValueError("blocked holdout spawn bucket")
    scope = "train_val_only" if reuse_frozen_holdout else "all"
    classify = _slice_fn(splits["train"])
    for e in splits["val"] + splits["holdout"]:
        e["slice"] = classify(e)
    _check(splits)
    seal = _seal(splits["holdout"])
    manifest = {
        "schema_version": 2,
        "splits": splits,
        "holdout_manifest": str(side),
        "holdout_sha256": seal["sha256"],
        "near_duplicates": detect_near_duplicates(_audit_scope(splits, scope)),
        "subsets": {
            str(k): v for k, v in learning_curve_subsets(splits["train"]).items()
        },
    }
    if reuse_frozen_holdout:
        manifest["near_duplicates_scope"] = scope
    output.parent.mkdir(parents=True, exist_ok=True)
    if not frozen:
        _write(side, seal, "x")
    _write(output, manifest)
    return manifest


def verify_manifest(manifest, verify_files: bool = True):
    """Always check split integrity and the frozen seal. Optionally audit episode files."""
    m = manifest if isinstance(manifest, dict) else read_json(manifest)
    if m["schema_version"] != 2:
        raise ValueError("schema_version")
    splits = m["splits"]
    _check(splits)
    seal = _frozen(m["holdout_manifest"])
    if seal != _seal(splits["holdout"]) or m["holdout_sha256"] != seal["sha256"]:
        raise ValueError("holdout SHA-256 mismatch")
    if m["subsets"] != {
        str(k): v for k, v in learning_curve_subsets(splits["train"]).items()
    }:
        raise ValueError("invalid subsets")
    splits = _audit_scope(splits, m.get("near_duplicates_scope", "all"))
    if not verify_files:
        return m
    for entries in splits.values():
        audit_entries(entries)
    if m["near_duplicates"] != detect_near_duplicates(splits):
        raise ValueError("stale near-duplicate report")
    return m


def stats(manifest):
    result = {}
    scope = manifest.get("near_duplicates_scope", "all")
    for split, entries in _audit_scope(manifest["splits"], scope).items():
        counts, weights = Counter(), Counter()
        for e in entries:
            w, c = compute_transition_weights(trajectory(e))
            weights.update(w)
            counts.update(c)
        n = weights.total()
        result[split] = {
            "episodes": len(entries),
            "frames": n,
            "weights": weights,
            "slices": Counter(e["slice"] for e in entries if "slice" in e),
            "ratios": {
                k: counts[k] / n
                for k in ("LEFT", "RIGHT", "move", "STOP", "UP", "reversal")
            },
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    build = sub.add_parser("build")
    build.add_argument("episodes_dir")
    build.add_argument("--output", required=True)
    build.add_argument("--frozen-holdout")
    build.add_argument("--extra-episodes-dir", action="append", default=[])
    build.add_argument("--reuse-frozen-holdout", action="store_true")
    for flag in ("--train-sessions", "--val-sessions", "--blocked-spawn-buckets"):
        build.add_argument(
            flag,
            action="extend",
            type=lambda s: [x.strip() for x in s.split(",") if x.strip()],
        )
    for name in ("verify", "stats"):
        sub.add_parser(name).add_argument("manifest")
    args = parser.parse_args(argv)
    if args.cmd == "build":
        report = build_dataset_manifest(
            args.episodes_dir,
            args.output,
            args.frozen_holdout,
            extra_episode_dirs=args.extra_episodes_dir,
            train_sessions=args.train_sessions,
            val_sessions=args.val_sessions,
            blocked_spawn_buckets=args.blocked_spawn_buckets or (),
            reuse_frozen_holdout=args.reuse_frozen_holdout,
        )
    else:
        m = verify_manifest(args.manifest)
        report = (
            stats(m)
            if args.cmd == "stats"
            else {"valid": True, "near_duplicates": m["near_duplicates"]}
        )
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
