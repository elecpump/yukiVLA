import json

import cv2
import numpy as np
import pytest

from yukivla import dataset_v2 as ds
from yukivla.contracts import FramePacket, Source
from yukivla.hk_dirtmouth import dirtmouth_task_spec
from yukivla.recorder import Recorder


def episode(root, i, task="elderbug", reverse=False, **extra):
    rec = Recorder(
        root,
        dirtmouth_task_spec(task),
        None,
        mode="human",
        window_identity={"title": "replay"},
    )
    rec.path = root / str(i)
    (rec.path / "frames").mkdir(parents=True)
    rec.meta.update(
        episode_id=str(i),
        recording_session_id=f"s{i}",
        parent_trajectory_id=f"p{i}",
        outcome="duration",
        duration_ms=350,
        spawn_bucket="town",
        save_snapshot_id="a",
    )

    image = np.tile(np.arange(64, dtype=np.uint8)[None, :, None], (36, 1, 3))
    if reverse:
        image = image[:, ::-1].copy()
    for j, keys in enumerate([{"LEFT"}] * 4 + [{"RIGHT"}, set(), {"UP"}]):
        rec.sample(j * 50, keys)
        rec.submit(FramePacket(j, 50 * j, Source.LIVE, image), 50 * j, 50 * j + 1)
    rec.sample(340, set())
    rec.meta.update(extra)
    rec.queue.put(None)
    rec._writer()
    return {"path": str(rec.path)}


def pilot(tmp_path):
    root = tmp_path / "episodes"
    for i in range(10):
        episode(root, i, ("elderbug", "bench", "mapshop")[i % 3])
    for i, (task, registry) in enumerate(ds.INSTRUCTION_FAMILIES.items(), 10):
        family, phrase = next(iter(registry["holdout"].items()))
        episode(
            root,
            i,
            task,
            instruction_family_id=family,
            instruction=phrase,
            spawn_bucket="edge",
        )
    path = tmp_path / "manifest.json"
    ds.build_dataset_manifest(root, path)
    return root, path


def test_families():
    train = set()
    hold = {}
    for f in ds.INSTRUCTION_FAMILIES.values():
        train.update(f["train"])
        hold.update(f["holdout"])
    assert len(set(hold.values())) >= 10
    assert train.isdisjoint(hold)


def test_groups(tmp_path):
    for i in range(7):
        episode(
            tmp_path,
            i,
            recording_session_id="same" if i < 2 else str(i),
            parent_trajectory_id="parent" if i in (1, 2) else str(i),
        )
    m = ds.build_dataset_manifest(tmp_path, tmp_path / "manifest.json")
    ds.verify_manifest(m)
    for key in ds.IDS:
        seen = set()
        for entries in m["splits"].values():
            ids = {e[key] for e in entries}
            assert seen.isdisjoint(ids)
            seen.update(ids)
        val = m["splits"]["val"][0]
        original = val[key]
        val[key] = m["splits"]["train"][0][key]
        with pytest.raises(ValueError, match="leakage"):
            ds.verify_manifest(m)
        val[key] = original


@pytest.mark.parametrize("key", ds.IDS)
def test_rebuild(tmp_path, key):
    root, path = pilot(tmp_path)
    m = ds.verify_manifest(path)
    hold = m["splits"]["holdout"]
    assert all(e["slice"] == "unseen_both" for e in hold)
    episode(root, 20, collection_source="dagger")
    side = tmp_path / "holdout_manifest.json"
    assert (
        ds.build_dataset_manifest(root, path, side)["holdout_sha256"]
        == m["holdout_sha256"]
    )
    episode(root, 21, collection_source="dagger", **{key: hold[0][key]})
    with pytest.raises(ValueError, match="duplicate|frozen"):
        ds.build_dataset_manifest(root, path, side)


def test_integrity(tmp_path):
    root, path = pilot(tmp_path)
    m = ds.read_json(path)
    m["near_duplicates"] = []
    with pytest.raises(ValueError, match="near-duplicate"):
        ds.verify_manifest(m)
    m["splits"]["holdout"][0]["collection_source"] = "dagger"
    with pytest.raises(ValueError, match="dagger"):
        ds.verify_manifest(m)
    side = tmp_path / "holdout_manifest.json"
    data = ds.read_json(side)
    data["sha256"] = "bad"
    side.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="SHA"):
        ds.verify_manifest(path)
    with pytest.raises(ValueError, match="SHA"):
        ds.build_dataset_manifest(root, path)


def test_fast_verify_keeps_manifest_checks(tmp_path, monkeypatch):
    _, path = pilot(tmp_path)

    def unexpected_read(*args):
        pytest.fail("fast verification read an image")

    monkeypatch.setattr(cv2, "imread", unexpected_read)
    m = ds.verify_manifest(path, verify_files=False)
    for override in ({"schema_version": 1}, {"subsets": {"1": ["bogus"]}}):
        with pytest.raises(ValueError):
            ds.verify_manifest(m | override, verify_files=False)
    splits = m["splits"]
    splits["val"][0]["recording_session_id"] = splits["train"][0][
        "recording_session_id"
    ]
    with pytest.raises(ValueError, match="leakage"):
        ds.verify_manifest(m, verify_files=False)
    side = tmp_path / "holdout_manifest.json"
    data = ds.read_json(side)
    data["episodes"][0]["spawn_bucket"] = "changed"
    side.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="SHA"):
        ds.verify_manifest(path, verify_files=False)


def test_duplicates_and_weights(tmp_path):
    a, b, c = [
        dict(episode(tmp_path, i, reverse=i == 2), episode_id=str(i)) for i in range(3)
    ]
    pairs = ds.detect_near_duplicates({"train": [a], "val": [b, c]})
    assert len(pairs) == 1 and pairs[0]["distance"] == 0
    # Perturb a single dHash bit on all sampled frames.
    image = np.tile(np.arange(9, dtype=np.uint8), (8, 1))
    image[0, 1] = 0
    for row in ds.trajectory(b):
        assert cv2.imwrite(str(tmp_path / "1" / row["image_path"]), image)
    assert ds.detect_near_duplicates({"train": [a], "val": [b]})[0]["distance"] == 1
    assert not ds.detect_near_duplicates({"train": [a], "val": [b]}, max_hamming=0)
    weights, counts = ds.compute_transition_weights(ds.trajectory(a))
    assert counts["reversal"] == counts["UP"] == 1
    assert min(weights[4:]) > weights[0]


def test_reserved_dagger_rejected(tmp_path):
    for i in range(4):
        episode(tmp_path, i)
    family, phrase = next(iter(ds.INSTRUCTION_FAMILIES["elderbug"]["holdout"].items()))
    episode(
        tmp_path,
        4,
        collection_source="dagger",
        instruction_family_id=family,
        instruction=phrase,
    )
    with pytest.raises(ValueError, match="dagger"):
        ds.build_dataset_manifest(tmp_path, tmp_path / "manifest.json")


def test_subsets():
    entries = [{"task_id": str(i % 3), "episode_id": str(i)} for i in range(300)]
    curves = ds.learning_curve_subsets(entries)
    assert curves == ds.learning_curve_subsets(entries[::-1])
    assert list(curves) == [50, 100, 200, 300]
    for n, ids in curves.items():
        assert len(set(ids)) == n and ids == curves[300][:n]
        assert len({int(i) % 3 for i in ids[:3]}) == 3


def test_dataset_cli(tmp_path, capsys):
    root, path = pilot(tmp_path)
    for args in [
        ["build", str(root), "--output", str(path)],
        ["verify", str(path)],
        ["stats", str(path)],
    ]:
        assert ds.main(args) == 0
        result = json.loads(capsys.readouterr().out)
    assert result["train"]["ratios"]["UP"] == 1 / 7
