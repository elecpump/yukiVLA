"""Export template pseudo-labels and score normalized xyxy detections."""

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2

from .contracts import FramePacket, PerceptionStatus, Source
from .hk_dirtmouth import DirtmouthPerceptor
from .recorder import _load, validate_episode
from .yolo_vision import CLASSES


def export_dataset(root, output="yolo_dataset", *, val_fraction=0.2, seed=42):
    """Split complete sessions. Refuse stale output and ambiguous episode identities."""
    output = Path(output)
    groups = defaultdict(list)
    seen = set()
    for path in sorted(Path(root).iterdir()):
        if not path.is_dir():
            continue
        report = validate_episode(path)
        if not report["valid"]:
            raise ValueError(report)
        meta, frames, _ = _load(path)
        eid = meta["episode_id"]
        if eid in seen:
            raise ValueError(f"duplicate episode {eid}")
        seen.add(eid)
        groups[meta["recording_session_id"]].append(
            (path, frames, eid, meta["parent_trajectory_id"])
        )
    sessions = sorted(groups)
    if len(sessions) < 2 or not 0 < val_fraction < 1:
        raise ValueError("need at least two sessions and 0 < val_fraction < 1")
    random.Random(seed).shuffle(sessions)
    cutoff = min(len(groups) - 1, max(1, round(val_fraction * len(groups))))
    splits = {s: "val" if i < cutoff else "train" for i, s in enumerate(sessions)}
    trajectories = {}
    for session, episodes in groups.items():
        for _, _, eid, parent in episodes:
            for identity in (eid, parent):
                if (
                    trajectories.setdefault(identity, splits[session])
                    != splits[session]
                ):
                    raise ValueError(
                        f"parent_trajectory_id leakage across splits: {identity}"
                    )
    perceive = DirtmouthPerceptor()
    output.mkdir(parents=True, exist_ok=False)
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            (output / kind / split).mkdir(parents=True)
    manifest = {}
    for i, session in enumerate(sessions):
        split = splits[session]
        for j, (path, frames, eid, parent) in enumerate(groups[session]):
            prefix = f"s{i}_e{j}"
            manifest[eid] = {
                "session": session,
                "split": split,
                "prefix": prefix,
                "parent_trajectory_id": parent,
                "skipped_frames": 0,
            }
            for f in frames:
                image = path / f["image_path"]
                obs = perceive(
                    FramePacket(
                        f["frame_id"],
                        f["capture_start_ms"],
                        Source.REPLAY,
                        cv2.imread(str(image)),
                    )
                )
                if obs.perception_status != PerceptionStatus.OK:
                    manifest[eid]["skipped_frames"] += 1
                    continue
                stem = f"{prefix}_{image.stem}"
                lines = []
                for k, (a, b, c, d) in obs.meta["boxes"].items():
                    lines.append(
                        f"{CLASSES.index(k)} {(a + c) / 2:.8f} {(b + d) / 2:.8f} {c - a:.8f} {d - b:.8f}\n"
                    )
                (output / "labels" / split / f"{stem}.txt").write_text("".join(lines))
                shutil.copyfile(
                    image,
                    output / "images" / split / f"{stem}.png",
                )
    (output / "data.yaml").write_text(
        f"path: {json.dumps(output.resolve().as_posix())}\n"
        f"train: images/train\nval: images/val\nnames: {json.dumps(CLASSES)}\n"
    )
    (output / "split.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _iou(a, b):
    def area(x):
        return max(0, x[2] - x[0]) * max(0, x[3] - x[1])

    overlap = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    return overlap / max(1e-12, area(a) + area(b) - overlap)


def evaluate_detections(predictions, ground_truth):
    """Maps image id -> iterable of DetectedEntity. Integral AP, excluding absent GT classes from mean."""
    truth = defaultdict(list)
    ranked = defaultdict(list)
    for image, boxes in ground_truth.items():
        for box in boxes:
            truth[box.label, image].append(box.bbox)
    for image, boxes in predictions.items():
        for box in boxes:
            ranked[box.label].append((image, box))
    metrics = {}
    for label in CLASSES:
        count = sum(len(v) for (k, _), v in truth.items() if k == label)
        tp = 0
        points = []
        for rank, (image, box) in enumerate(
            sorted(ranked[label], key=lambda p: -p[1].confidence), 1
        ):
            candidates = truth[label, image]
            overlap, index = max(
                ((_iou(box.bbox, b), i) for i, b in enumerate(candidates)),
                default=(0, None),
            )
            if overlap >= 0.5:
                candidates.pop(index)
                tp += 1
                points.append(tp / rank)
        envelope = total = 0
        for precision in reversed(points):
            envelope = max(envelope, precision)
            total += envelope
        metrics[label] = {
            "support": count,
            "precision": tp / max(1, len(ranked[label])),
            "recall": tp / max(1, count),
            "ap50": total / count if count else None,
        }
    aps = [m["ap50"] for m in metrics.values() if m["support"]]
    return {"per_class": metrics, "map50": sum(aps) / len(aps) if aps else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path)
    parser.add_argument("--output", type=Path, default=Path("yolo_dataset"))
    args = parser.parse_args()
    print(json.dumps(export_dataset(args.episodes, args.output), indent=2))
