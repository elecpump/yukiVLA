import json
from unittest.mock import Mock

import pytest
from test_dataset_v2 import pilot

from yukivla import eval_offline as ev
from yukivla.contracts_v2 import ActionSpec, VerificationInput, VerificationStatus
from yukivla.dataset_v2 import SLICES, read_json

stop, left, right, up = (
    ev._action(),
    ev._action("LEFT"),
    ev._action("RIGHT"),
    ev._action(up=True),
)


def pulses(*indices):
    return [up if i in indices else stop for i in range(11)]


@pytest.mark.parametrize("offset", [-3, -2, -1, 0, 1, 2, 3])
def test_timing(offset):
    r = ev.evaluate_predictions(pulses(5), pulses(5 + offset))
    assert r["up_event_f1"] == int(abs(offset) <= 2)
    assert r["false_interact_rate"] == (1 / 6 if abs(offset) > 2 else 0)


def test_spam():
    r = ev.evaluate_predictions(pulses(5), pulses(3, 4, 5, 6, 7))
    assert (r["tp"], r["fp"], r["fn"], r["up_precision"]) == (1, 4, 0, 0.2)
    assert not r["gates"]["up_event_f1"]
    held = ActionSpec(("UP",), (), "hold", 90)
    assert ev.evaluate_predictions(pulses(5), [stop] * 5 + [held] * 6)["fp"] == 0


def test_negative_verifier():
    verifier = Mock()
    verifier.verify.return_value.status = VerificationStatus.VERIFIED_SUCCESS
    case = Mock(spec=VerificationInput, task=ev.dirtmouth_task_spec("bench"))
    result = ev.evaluate_predictions(
        [stop], [stop], verifier=verifier, negatives=[case]
    )
    assert result["wrong_task_checks"] == result["wrong_task_success_count"] == 1
    assert not result["gates"]["wrong_task_success_count"]


def test_transitions_and_gates():
    truth = [left, right, stop, up, stop]
    r = ev.evaluate_predictions(truth, truth)
    assert all(r["gates"].values())
    assert (
        r["stop_event_recall"]
        == r["reversal_event_recall"]
        == r["direction_macro_f1"]
        == 1
    )
    r = ev.evaluate_predictions(truth, [left] * 5, wrong_task_success_count=1)
    assert r["stop_event_recall"] == r["reversal_event_recall"] == 0
    assert not r["gates"]["wrong_task_success_count"]
    r = ev.evaluate_predictions([left] * 4, [left, right, left, left])
    assert r["jitter_reversals_per_min"] == 600
    illegal = [
        ActionSpec(keys, (), "bad", 50) for keys in [("LEFT", "RIGHT"), ("DOWN",)]
    ]
    assert ev.evaluate_predictions([stop] * 2, illegal)["illegal_action_count"] == 2


def test_horizons():
    truth = [left, right, stop, up, left, right, stop]
    chunks = [truth[i : i + 4] for i in range(len(truth))]
    chunks[0][3] = stop
    h = ev.evaluate_predictions(truth, chunks)["horizon_metrics"]
    assert list(h) == list("1234")
    assert h["4"]["exact_match_accuracy"] == 0.75
    assert h["1"]["direction_macro_f1"] == h["3"]["exact_match_accuracy"] == 1


def test_perfect_straight_approach():
    truth = [left, stop, up]
    r = ev.evaluate_predictions(truth, [truth[i:] for i in range(len(truth))])
    assert r["present_directions"] == ["LEFT", "STOP"]
    assert r["direction_macro_f1"] == 1
    assert r["stop_support"] == r["up_support"] == 1
    assert r["reversal_support"] == r["negative_windows"] == 0
    for metric in ("reversal_event_recall", "false_interact_rate"):
        assert r[metric] is r["gates"][metric] is None
    assert all(v for v in r["gates"].values() if v is not None)
    assert r["horizon_metrics"]["2"]["present_directions"] == ["STOP"]
    assert all(h["direction_macro_f1"] == 1 for h in r["horizon_metrics"].values())


def test_no_events_and_prediction_only_classes():
    r = ev.evaluate_predictions([left, left], [left, right])
    assert r["present_directions"] == ["LEFT", "RIGHT"]
    assert r["direction_macro_f1"] == pytest.approx(1 / 3)
    assert r["stop_support"] == r["up_support"] == 0
    for metric in ("stop_event_recall", "up_event_f1"):
        assert r[metric] is r["gates"][metric] is None
    r = ev.evaluate_predictions([stop], [up])
    assert r["up_event_f1"] == 0
    assert r["gates"]["up_event_f1"] is False


@pytest.mark.parametrize("counts,minimum", [((2, 2, 2), 0), ((4, 1, 1), 2)])
def test_task_derangement(counts, minimum):
    entries = [
        {"task_id": task, "index": i}
        for task, n in zip(("elderbug", "bench", "mapshop"), counts)
        for i in range(n)
    ]
    wrapper = ev.ShuffledInstructionPolicy(None)
    result = wrapper.shuffle(entries)
    assert result == wrapper.shuffle(entries)
    assert sorted(map(id, result)) == sorted(map(id, entries))
    assert sum(a["task_id"] == b["task_id"] for a, b in zip(entries, result)) == minimum


def test_baselines(tmp_path):
    _, path = pilot(tmp_path)
    m = read_json(path)
    assert ev.CopyPreviousActionBaseline().predict([left, up, right]) == [
        stop,
        left,
        up,
    ]
    assert set(ev.InstructionOnlyBaseline(m["splits"]["train"]).majority.values()) == {
        left
    }
    seen = []

    def policy(inputs):
        seen.append(inputs.task.task_id)
        return left

    wrapper = ev.ShuffledInstructionPolicy(policy)
    entries = m["splits"]["holdout"]
    assert entries != wrapper.shuffle(entries) == wrapper.shuffle(entries)
    report = ev.evaluate_manifest_split(m, "holdout", wrapper)
    assert report["same_task_rate"] == 0
    assert seen[::7] == [e["task_id"] for e in wrapper.shuffle(entries)]
    assert report["overall"]["steps"] == 21
    assert set(report["per_slice"]) == set(SLICES)
    assert report["per_slice"]["unseen_both"] == report["overall"]
    assert len(report["per_task"]) == 3


@pytest.mark.parametrize(
    "baseline",
    ["rule", "rule_shuffled", "copy_prev", "instruction_only", "rule_no_language"],
)
def test_cli(tmp_path, capsys, baseline):
    _, path = pilot(tmp_path)
    assert (
        ev.main(["--manifest", str(path), "--split", "val", "--baseline", baseline])
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["overall"]["steps"] == 14
    assert report["baseline"] == baseline


def test_cli_file_audit_is_opt_in(tmp_path, monkeypatch):
    _, path = pilot(tmp_path)
    args = ["--manifest", str(path), "--split", "val", "--baseline", "copy_prev"]

    def unexpected_read(*args):
        raise AssertionError("image read")

    monkeypatch.setattr(ev.cv2, "imread", unexpected_read)
    assert ev.main(args) == 0
    with pytest.raises(AssertionError, match="image read"):
        ev.main([*args, "--verify-files"])
