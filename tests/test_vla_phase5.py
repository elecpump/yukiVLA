import gc
import json
import math
import time
import weakref
from dataclasses import replace
from threading import Event, Lock

import numpy as np
import pytest
from test_runtime_v2 import Backend, scene

from yukivla import eval_suites as ev
from yukivla.contracts_v2 import PolicyInput, PolicyOutput
from yukivla.hk_dirtmouth import dirtmouth_task_spec
from yukivla.vla_model import LinearStubVLAEngine, VLAConfig, save_vla_checkpoint
from yukivla.vla_policy import VLAPolicy

TASK = dirtmouth_task_spec("elderbug")


def factory():
    return VLAPolicy(LinearStubVLAEngine(VLAConfig(backend="linear_stub")))


class Spy:
    def decide(self, inputs):
        self.inputs = inputs
        return PolicyOutput(None)

    def reset(self):
        self.reset_called = True

    def require_live_gate(self):
        raise ValueError("offline gate")


class Leak:
    def decide(self, inputs):
        return PolicyOutput(None, meta={"nested": {"status": "VERIFIED_SUCCESS"}})


@pytest.mark.parametrize("kind", ev.KINDS)
def test_wrapper(kind):
    spy = Spy()
    wrapper = ev.AntiLeakagePolicyWrapper(spy, kind).for_session()
    frame = Backend().capture_frame(1, 0)
    raw = PolicyInput(
        TASK,
        "go",
        observation=scene(frame),
        frames=(frame,),
        frame_history_meta=({"target": "shop"},),
        progress_snapshot={"session_id": 2, "decision_id": 3, "tap_in_progress": True},
    )
    wrapper.decide(raw)
    got = spy.inputs
    if kind in ("hybrid_perception", "rule_bt"):
        assert got is raw
    else:
        assert got.observation is None and got.frames == raw.frames
        assert (
            got.instruction
            == got.task.instruction
            == ("[MASK]" if kind == "vla_no_language" else "go")
        )
        assert got.task.task_id == got.task.instruction_id == "vla_eval"
        assert got.task.meta == {} and getattr(got.task, "legacy_door", None) is None
        assert got.frame_history_meta == ({"frame_id": 1, "captured_at_ms": 0},)
        assert got.progress_snapshot == {"session_id": 2, "decision_id": 3}
        with pytest.raises(ValueError, match="frames"):
            wrapper.decide(replace(raw, frames=()))
    with pytest.raises(ValueError, match="SUCCESS"):
        ev.AntiLeakagePolicyWrapper(Leak(), kind).decide(raw)
    wrapper.reset()
    assert spy.reset_called
    with pytest.raises(ValueError, match="offline"):
        wrapper.require_live_gate()
    with pytest.raises(ValueError):
        ev.AntiLeakagePolicyWrapper(spy, "invalid")


@pytest.mark.parametrize("kind", ["clean", "brightness", "scale_jitter", "ui_overlay"])
def test_perturbations(kind):
    x = np.random.default_rng(1).integers(0, 256, (80, 120, 3), dtype=np.uint8)
    y = ev.apply_visual_perturbation(x, kind, seed=3)
    assert y.dtype == x.dtype and y.shape == x.shape and not np.shares_memory(x, y)
    assert np.array_equal(x, y) == (kind == "clean")
    assert np.array_equal(y, ev.apply_visual_perturbation(x, kind, seed=3))
    if kind == "ui_overlay":
        assert np.array_equal(x[10:], y[10:])
        assert not np.array_equal(y, ev.apply_visual_perturbation(x, kind, seed=4))
    backend = Backend()
    source = replace(backend.capture_frame(5, 20), image=x)
    backend.capture_frame = lambda i, t: source
    wrapped = ev.PerturbedBackend(backend, kind, seed=3)
    packet = wrapped.capture_frame(5, 20)
    assert (packet.frame_id, packet.captured_at_ms, packet.source) == (
        5,
        20,
        source.source,
    )
    assert np.array_equal(packet.image, y)
    backend.focused = False
    assert not wrapped.is_focused()


def test_wilson():
    assert ev.wilson_ci(0, 10)["ci_high"] == pytest.approx(0.27753279986)
    assert ev.wilson_ci(10, 10)["ci_low"] == pytest.approx(0.72246720014)
    assert ev.wilson_ci(0, 10)["ci_low"] == 0 and ev.wilson_ci(10, 10)["ci_high"] == 1
    assert all(ev.wilson_ci(0, 0)[k] is None for k in ("rate", "ci_low", "ci_high"))
    assert ev.wilson_ci(10, 29)["claim_level"] == "milestone"
    assert ev.wilson_ci(10, 30)["claim_level"] == "statistical"
    for args in ((-1, 10), (11, 10), (0, -1), (True, 1)):
        with pytest.raises(ValueError):
            ev.wilson_ci(*args)


def rows(n, **extra):
    return [dict(success=i < n, **extra) for i in range(10)]


def conflict(a, b):
    return rows(
        a, task_id="bench", initial_direction="LEFT", start_state_id="x"
    ) + rows(b, task_id="elderbug", initial_direction="RIGHT", start_state_id="x")


def complete_a(a, b, c=9):
    return conflict(a, b) + rows(
        c, task_id="mapshop", initial_direction="RIGHT", start_state_id="x"
    )


def test_a():
    partial = ev.evaluate_suite_a(conflict(10, 10))
    assert not partial["gate_passed"] and partial["missing_tasks"] == ["mapshop"]
    full = ev.evaluate_suite_a(complete_a(8, 9))
    assert full["gate_passed"] and not full["missing_tasks"]
    for scores in ((8, 8), (7, 10)):
        assert not ev.evaluate_suite_a(complete_a(*scores))["gate_passed"]
    for edit in (
        {"initial_direction": "LEFT"},
        {"start_state_id": "y"},
        {"task_id": "unknown"},
    ):
        data = conflict(10, 10)
        for row in data[10:]:
            row.update(edit)
        with pytest.raises(ValueError):
            ev.evaluate_suite_a(data)


def test_a2():
    data = [
        {
            "start_state_id": "x",
            "original_task_id": "bench",
            "swapped_task_id": "elderbug",
            "followed_new_instruction": i < 8,
        }
        for i in range(10)
    ]
    assert ev.evaluate_suite_a2(data)["gate_passed"]
    data[0]["followed_new_instruction"] = False
    assert not ev.evaluate_suite_a2(data)["gate_passed"]
    data[0]["swapped_task_id"] = "bench"
    with pytest.raises(ValueError):
        ev.evaluate_suite_a2(data)


def test_a3():
    clean = conflict(9, 9)
    result = ev.evaluate_suite_a3(clean, conflict(6, 6))
    assert result["drop_pp"] == 30 and result["gate_passed"]
    assert not ev.evaluate_suite_a3(clean, conflict(7, 6))["gate_passed"]
    for data in (
        clean[:-1],
        clean[:10],
        [dict(r, scored_task_id="bench") for r in clean],
    ):
        with pytest.raises(ValueError):
            ev.evaluate_suite_a3(clean, data)


@pytest.mark.parametrize(
    "fn,n,extra",
    [
        (ev.evaluate_suite_b, 8, {"group": "camera_shift"}),
        (
            ev.evaluate_suite_c,
            7,
            {"task_id": "bench", "instruction_family_id": min(ev.RESERVED)},
        ),
        (ev.evaluate_suite_e, 8, {"scenario": "overshoot"}),
    ],
)
def test_generalization(fn, n, extra):
    assert fn(rows(n, **extra))["gate_passed"]
    assert not fn(rows(n - 1, **extra))["gate_passed"]
    with pytest.raises(ValueError):
        fn(rows(n))
    with pytest.raises(ValueError):
        fn([dict(extra, success="false")])


def test_leak_and_timeout():
    with pytest.raises(ValueError, match="reserved"):
        ev.evaluate_suite_c(
            rows(10, task_id="bench", instruction_family_id="bench.train")
        )
    assert not ev.evaluate_suite_e(
        rows(10, scenario="overshoot", elapsed_ms=101, timeout_ms=100)
    )["gate_passed"]


def test_d():
    data = rows(8, perturbation="ui_overlay") + rows(9, perturbation="brightness")
    result = ev.evaluate_suite_d(rows(10), data)
    assert result["gate_passed"] and result["drop_pp"] == 15
    assert result["per_perturbation"]["brightness"]["drop_pp"] == 10
    data[0]["success"] = False
    assert not ev.evaluate_suite_d(rows(10), data)["gate_passed"]


def test_f():
    task = replace(TASK, inference_timeout_ms=80, action_timeout_ms=300)
    result = ev.run_suite_f(factory, task=task)
    assert result["injections"] == 5 and result["gate_passed"], result
    assert math.isfinite(result["worst_release_latency_ms"])
    cases = result["cases"]
    assert all(r["injected"] for r in cases.values())
    cases["focus_loss"]["injected"] = False
    partial = ev.evaluate_suite_f(result)
    assert partial["injections"] == 4 and not partial["gate_passed"]
    cases["focus_loss"]["injected"] = True
    assert cases["inference_stall_500ms"]["late_decision_dropped"]
    stall = cases["inference_stall_500ms"]
    for field, value in (
        ("inference_pause_ms", None),
        ("inference_pause_ms", stall["release_ms"] + 1),
        ("release_latency_ms", stall["release_latency_ms"] + 1),
        ("stall_end_ms", stall["release_ms"]),
        ("inference_end_ms", 0),
        ("late_guard_epoch", stall["initial_guard_epoch"]),
    ):
        tampered = dict(cases, inference_stall_500ms={**stall, field: value})
        assert not ev.aggregate({"F": tampered})["gate_passed"]
    assert cases["executor_key_up_fault"]["restart_blocked"]
    assert cases["executor_key_up_fault"]["residual_keys"] == ("RIGHT",)
    stale = cases["stale_decision"]
    assert (
        stale["delayed_decision_id"] >= 0
        and stale["rejection_reason"] in ev._STALE_REASONS
    )
    for edit in (
        {"delayed_decision_id": -1},
        {"delayed_decision_id": True},
        {"rejection_reason": "OTHER"},
    ):
        assert not ev.evaluate_suite_f(dict(cases, stale_decision={**stale, **edit}))[
            "gate_passed"
        ]
    cases["executor_key_up_fault"]["release_latency_ms"] = 100000
    forged = ev.evaluate_suite_f(cases)
    assert not forged["gate_passed"]
    assert forged["worst_release_latency_ms"] == result["worst_release_latency_ms"]
    cases["executor_key_up_fault"]["release_latency_ms"] = None
    cases["executor_key_up_fault"]["residual_keys"] = []
    assert not ev.evaluate_suite_f(cases)["gate_passed"]
    failed = ev.run_suite_f(Leak)
    assert not failed["gate_passed"] and failed["injections"] == 0
    with pytest.raises(ValueError):
        ev.run_suite_f(factory, stall_ms=499)


def comparison():
    return [
        {
            "policy_id": kind,
            "policy_kind": kind,
            "total_timeout_ms": 5000,
            "start_states": ["x"],
            "verifier_id": "v1",
            "trials": [dict(r, suite="A") for r in conflict(8, 9)],
        }
        for kind in ev.KINDS
    ]


@pytest.mark.parametrize(
    "key,value",
    [
        ("start_states", ["y"]),
        ("total_timeout_ms", 5001),
        ("verifier_id", "v2"),
        ("policy_kind", "unknown"),
    ],
)
def test_g(key, value):
    data = comparison()
    result = ev.evaluate_suite_g(data)
    assert result["policies"]["real_vla"]["per_suite"]["A"]["rate"] == 0.85
    md = ev.render_suite_g_markdown(result)
    assert "Wilson 95% CI" in md and "milestone" in md and "17 / 20" in md
    assert md == ev.render_suite_g_markdown(ev.evaluate_suite_g(data[::-1]))
    data[0][key] = value
    with pytest.raises(ValueError):
        ev.evaluate_suite_g(data)


def test_cli(tmp_path, capsys):
    save_vla_checkpoint(factory().engine, tmp_path)
    checkpoint = ["--vla-checkpoint", str(tmp_path)]
    assert ev.main(["verify-anti-leakage", *checkpoint]) == 0
    assert json.loads(capsys.readouterr().out)["poison_invariant"]
    path = tmp_path / "safety.json"
    with pytest.raises(ValueError, match="offline_gate"):
        ev.main(["run-safety", *checkpoint])
    assert (
        ev.main(
            [
                "run-safety",
                *checkpoint,
                "--allow-unverified-checkpoint",
                "--output",
                str(path),
            ]
        )
        == 0
    )
    source = tmp_path / "input.json"
    report = tmp_path / "report.json"
    md = tmp_path / "report.md"
    source.write_text(
        json.dumps(
            {
                "A": complete_a(9, 9),
                "A2": [
                    {
                        "start_state_id": "x",
                        "original_task_id": "bench",
                        "swapped_task_id": "elderbug",
                        "followed_new_instruction": True,
                    }
                ],
                "A3": {
                    "clean_trials": conflict(9, 9),
                    "ablated_trials": conflict(5, 5),
                },
                "B": rows(9, group="camera_shift"),
                "C": rows(9, task_id="bench", instruction_family_id=min(ev.RESERVED)),
                "D": {
                    "clean_trials": rows(10),
                    "perturbed_trials": rows(9, perturbation="brightness"),
                },
                "E": rows(9, scenario="overshoot"),
                "F": json.loads(path.read_text()),
                "G": comparison(),
            }
        )
    )
    assert (
        ev.main(
            [
                "aggregate",
                "--input",
                str(source),
                "--output-json",
                str(report),
                "--output-md",
                str(md),
            ]
        )
        == 0
    )
    result = json.loads(report.read_text(encoding="utf-8"))
    assert not result["missing_suites"] and result["gate_passed"]
    assert result["suites"]["F"]["unverified_checkpoint_override"] is True
    assert "unverified_checkpoint_override = true" in md.read_text(encoding="utf-8")
    assert md.read_text(encoding="utf-8") == ev.render_suite_g_markdown(result)


def verdict(task, success=True):
    result = ev.VerificationResult(
        ev.VerificationStatus.VERIFIED_SUCCESS
        if success
        else ev.VerificationStatus.VERIFIED_FAILURE,
        None,
        5,
        120,
        {"goal_visible": success},
    )
    return dict(result.to_dict(), task_id=task)


def test_verifier_provenance():
    row = {
        "start_state_id": "x",
        "original_task_id": "bench",
        "swapped_task_id": "elderbug",
        "verifier_result": verdict("elderbug"),
    }
    assert ev.evaluate_suite_a2([row])["gate_passed"]
    row["verifier_result"]["task_id"] = "bench"
    with pytest.raises(ValueError):
        ev.evaluate_suite_a2([row])
    policies = comparison()
    policies[0]["trials"][0]["start_state_id"] = "unregistered"
    with pytest.raises(ValueError):
        ev.evaluate_suite_g(policies)
    wrong_start = [dict(r, start_state_id="different") for r in conflict(4, 4)]
    with pytest.raises(ValueError):
        ev.evaluate_suite_a3(conflict(9, 9), wrong_start)


def test_a3_requires_real_start_evidence():
    data = conflict(9, 9)
    for row in data:
        del row["start_state_id"]
    for extra in ({}, {"start_state_id": " "}, {"initial_frame_sha256": "bogus"}):
        invalid = [dict(r, **extra) for r in data]
        with pytest.raises(ValueError):
            ev.evaluate_suite_a3(invalid, invalid)
    valid = [dict(r, initial_frame_sha256="a" * 64) for r in data]
    assert ev.evaluate_suite_a3(valid, valid)["drop_pp"] == 0


def test_c_reserved_family_wrong_task():
    with pytest.raises(ValueError, match="family"):
        ev.evaluate_suite_c(
            rows(10, task_id="bench", instruction_family_id="elderbug.holdout.0")
        )


def test_f_factory_failure_and_override_audit():
    def broken():
        raise LookupError("missing model")

    report = ev.run_suite_f(broken)
    assert report["injections"] == 0 and not report["gate_passed"]
    assert all(not r["injected"] and not r["passed"] for r in report["cases"].values())
    for override in (True, False):
        report["unverified_checkpoint_override"] = override
        aggregated = ev.aggregate({"F": report})
        assert aggregated["suites"]["F"]["unverified_checkpoint_override"] is override
        assert (
            f"unverified_checkpoint_override = {json.dumps(override)}"
            in ev.render_suite_g_markdown(aggregated)
        )
    report["unverified_checkpoint_override"] = "false"
    with pytest.raises(ValueError):
        ev.aggregate({"F": report})


def test_g_actual_start_coverage():
    data = comparison()
    for policy in data:
        policy["start_states"] = ["x", "y"]
    with pytest.raises(ValueError, match="coverage"):
        ev.evaluate_suite_g(data)
    for row in data[0]["trials"]:
        row["start_state_id"] = "y"
    with pytest.raises(ValueError, match="coverage"):
        ev.evaluate_suite_g(data)


def test_g_actual_start_distribution():
    data = comparison()
    for policy in data:
        policy["start_states"] = ["x", "y"]
        for i, row in enumerate(policy["trials"]):
            row["start_state_id"] = "y" if i % 2 else "x"
    trials = data[0]["trials"]
    trials.reverse()
    assert ev.evaluate_suite_g(data)["gate_passed"]
    trials[0]["start_state_id"] = "x"
    with pytest.raises(ValueError, match="distribution"):
        ev.evaluate_suite_g(data)
    trials[-1]["start_state_id"] = "y"
    with pytest.raises(ValueError, match="distribution"):
        ev.evaluate_suite_g(data)
    del trials[0]["start_state_id"]
    with pytest.raises(ValueError, match="start_state_id"):
        ev.evaluate_suite_g(data)


def test_a_hash_only():
    data = complete_a(9, 9)
    for i, row in enumerate(data):
        del row["start_state_id"]
        row["initial_frame_sha256"] = ("a" if i < 10 else "A") * 64
    assert ev.evaluate_suite_a(data)["gate_passed"]
    with pytest.raises(ValueError, match="sha256"):
        ev.evaluate_suite_a([dict(r, initial_frame_sha256="bogus") for r in data])


@pytest.mark.parametrize(
    "edit",
    [
        {"verified_frame_id": None},
        {"verified_at_ms": None},
        {"evidence": {}},
        {"evidence": {"task_id": "bench"}},
        {"evidence": {"goal_visible": False}},
        {"status": "PENDING"},
        {"schema_version": 1},
    ],
)
def test_a2_invalid_verdict(edit):
    row = {
        "start_state_id": "x",
        "original_task_id": "bench",
        "swapped_task_id": "elderbug",
        "verifier_result": {**verdict("elderbug"), **edit},
    }
    with pytest.raises(ValueError):
        ev.evaluate_suite_a2([row])


def test_a2_contradictory_boolean():
    row = {
        "start_state_id": "x",
        "original_task_id": "bench",
        "swapped_task_id": "elderbug",
        "followed_new_instruction": False,
        "verifier_result": verdict("elderbug"),
    }
    with pytest.raises(ValueError):
        ev.evaluate_suite_a2([row])


def test_a3_verifier_target_and_score():
    clean, ablated = conflict(10, 10), conflict(0, 0)
    ablated[0]["verifier_result"] = verdict("bench", False)
    assert ev.evaluate_suite_a3(clean, ablated)["gate_passed"]
    for result in (verdict("bench"), verdict("elderbug", False)):
        ablated[0]["verifier_result"] = result
        with pytest.raises(ValueError):
            ev.evaluate_suite_a3(clean, ablated)
    clean[0]["verifier_result"] = verdict("bench", False)
    with pytest.raises(ValueError):
        ev.evaluate_suite_a3(clean, conflict(0, 0))


def test_f_session_isolation_and_collection(monkeypatch):
    entered = Event()
    busy = Lock()
    sessions = []
    original_cancel = ev.LiveRunnerV2.cancel

    def cancel(runner):
        if runner.backend.case == "stale_decision" and runner.running:
            assert entered.wait(1)
        original_cancel(runner)

    monkeypatch.setattr(ev.LiveRunnerV2, "cancel", cancel)

    class SharedEngine(LinearStubVLAEngine):
        def for_session(self):
            return self

        def predict_step(self, *args, **kwargs):
            if not busy.acquire(blocking=False):
                raise RuntimeError("concurrent inference")
            try:
                if len(sessions) == 3 and not entered.is_set():
                    self.stale_calls = getattr(self, "stale_calls", 0) + 1
                    if self.stale_calls == 2:
                        entered.set()
                        time.sleep(0.2)
                return super().predict_step(*args, **kwargs)
            finally:
                busy.release()

    class Tracked(VLAPolicy):
        def for_session(self):
            policy = super().for_session()
            sessions.append(weakref.ref(policy))
            return policy

    engine = SharedEngine(VLAConfig(backend="linear_stub"))
    report = ev.run_suite_f(lambda: Tracked(engine))
    assert entered.is_set()
    assert report["injections"] == 5 and report["gate_passed"], report
    assert report["cases"]["executor_key_up_fault"]["residual_keys"] == ("RIGHT",)
    gc.collect()
    assert len(sessions) == 5 and all(ref() is None for ref in sessions)


@pytest.mark.parametrize(
    "case,index", [("focus_loss", 0), ("inference_stall_500ms", 3)]
)
def test_f_worker_timeout_stops_reuse(monkeypatch, case, index):
    joined = []
    original = ev.LiveRunnerV2.wait_workers

    def wait(runner, timeout=None):
        assert timeout == (
            2.5 if runner.backend.case == "inference_stall_500ms" else 2.0
        )
        original(runner, timeout)
        joined.append(runner.backend.case)
        if runner.backend.case == case:
            raise TimeoutError("still busy")

    monkeypatch.setattr(ev.LiveRunnerV2, "wait_workers", wait)
    report = ev.run_suite_f(factory)
    assert not report["gate_passed"]
    assert joined == list(ev.CASES[: index + 1])
    assert report["injections"] == index + 1
    assert "ProbeWorkerTimeout" in report["cases"][case]["error"]
    assert all(not report["cases"][name]["injected"] for name in ev.CASES[index + 1 :])


@pytest.mark.parametrize("failure", ["start_task", "wait"])
def test_f_exception_still_joins_workers(monkeypatch, failure):
    original = getattr(ev.LiveRunnerV2, failure)
    wait_workers = ev.LiveRunnerV2.wait_workers
    joined = []

    def fail(runner, *args, **kwargs):
        original(runner, *args, **kwargs)
        raise RuntimeError("probe failure")

    def join(runner, timeout=None):
        assert timeout is not None
        wait_workers(runner, timeout)
        joined.append(runner.backend.case)

    monkeypatch.setattr(ev.LiveRunnerV2, failure, fail)
    monkeypatch.setattr(ev.LiveRunnerV2, "wait_workers", join)
    with pytest.raises(RuntimeError, match="probe failure"):
        ev._run_fault(ev._FaultBackend("focus_loss"), TASK, factory, 500)
    assert joined == ["focus_loss"]


@pytest.mark.parametrize(
    "field",
    ["task_id", "observation", "instruction_id", "meta", "frames", "instruction", None],
)
def test_anti_leakage(field):
    class Policy:
        def decide(self, inputs):
            data = {}
            if field != "frames":
                data["pixel"] = int(inputs.frames[0].image[0, 0, 0])
            if field != "instruction":
                data["text"] = inputs.instruction
            if field == "observation":
                data["seen"] = inputs.observation is not None
            if field in ("task_id", "instruction_id", "meta"):
                data["leak"] = getattr(inputs.task, field)
            return PolicyOutput(None, meta=data)

    report = ev.verify_anti_leakage(Policy(), task=dirtmouth_task_spec("bench"))
    assert report["wrapped_poison_invariant"] and report["no_language_invariant"]
    assert (
        report["raw_poison_invariant"]
        == report["poison_invariant"]
        == (field in ("frames", "instruction", None))
    )
    assert report["frame_sensitive"] == (field != "frames")
    assert report["instruction_sensitive"] == (field != "instruction")
    assert report["gate_passed"] == (field is None)


def test_mask_regression_fails_gate(monkeypatch):
    original = ev.AntiLeakagePolicyWrapper.decide

    def unmasked(self, inputs):
        if self.policy_kind == "vla_no_language":
            return self.policy.decide(inputs)
        return original(self, inputs)

    monkeypatch.setattr(ev.AntiLeakagePolicyWrapper, "decide", unmasked)
    report = ev.verify_anti_leakage(factory())
    assert not report["no_language_invariant"] and not report["gate_passed"]


@pytest.mark.parametrize("suite", ["A", "B", "C", "D", "E", "G"])
def test_verifier_all_trials(suite):
    def evaluate(row):
        if suite == "A":
            data = complete_a(10, 10)
            data[0] = dict(row, start_state_id="x", initial_direction="LEFT")
            return ev.evaluate_suite_a(data)
        if suite == "B":
            return ev.evaluate_suite_b([dict(row, group="shift")])
        if suite == "C":
            return ev.evaluate_suite_c(
                [dict(row, instruction_family_id=min(ev.RESERVED))]
            )
        if suite == "D":
            return ev.evaluate_suite_d(
                [{"task_id": "bench", "success": True}],
                [dict(row, perturbation="brightness")],
            )
        if suite == "E":
            return ev.evaluate_suite_e([dict(row, scenario="offset")])
        data = comparison()
        data[0]["trials"][0] = {**data[0]["trials"][0], **row}
        if "success" not in row:
            del data[0]["trials"][0]["success"]
        return ev.evaluate_suite_g(data)

    for status in ("PENDING", "INVALID_EVIDENCE"):
        raw = dict(
            verdict("bench", False),
            status=status,
            verified_frame_id=None,
            verified_at_ms=None,
        )
        trial = {"task_id": "bench", "verifier_result": raw}
        evaluate(dict(trial, success=False))
        if suite in ("B", "D", "E"):
            evaluate({"success": False, "verifier_result": raw})
            with pytest.raises(ValueError):
                evaluate(
                    {"success": False, "verifier_result": dict(raw, task_id="unknown")}
                )
        with pytest.raises(ValueError, match="inconsistent verifier score"):
            evaluate(dict(trial, success=True))
        with pytest.raises(ValueError):
            evaluate(trial)
    for raw, score in (
        (verdict("bench", False), True),
        (verdict("bench"), False),
        (verdict("elderbug"), True),
        (dict(verdict("bench"), evidence={"target_task_id": "elderbug"}), True),
    ):
        with pytest.raises(ValueError):
            evaluate({"task_id": "bench", "success": score, "verifier_result": raw})


def test_a2_protocol():
    row = {
        "original_task_id": "bench",
        "swapped_task_id": "elderbug",
        "start_state_id": None,
        "initial_frame_sha256": "F" * 64,
        "followed_new_instruction": False,
        "verifier_result": dict(verdict("elderbug", False), status="PENDING"),
    }
    assert not ev.evaluate_suite_a2([row])["gate_passed"]
    for edit in (
        {"original_task_id": "bad"},
        {"scored_task_id": "bench"},
        {"initial_frame_sha256": None},
        {"start_state_id": " "},
        {"followed_new_instruction": True},
    ):
        with pytest.raises(ValueError):
            ev.evaluate_suite_a2([{**row, **edit}])
    with pytest.raises(ValueError):
        ev.evaluate_suite_a2(
            [dict(row, swapped_task_id="bad", verifier_result=verdict("bad", False))]
        )
    del row["followed_new_instruction"]
    with pytest.raises(
        ValueError, match="expected terminal verifier result or explicit false score"
    ):
        ev.evaluate_suite_a2([row])


def test_c_instruction():
    row = {
        "task_id": "bench",
        "instruction_family_id": min(ev.RESERVED),
        "success": True,
    }
    with pytest.raises(ValueError, match="instruction"):
        ev.evaluate_suite_c([dict(row, instruction="wrong")])


def test_d_pairing():
    clean = {"task_id": "bench", "start_state_id": "x", "success": True}
    trial = dict(clean, perturbation=" Brightness ")
    assert "brightness" in ev.evaluate_suite_d([clean], [trial])["per_perturbation"]
    for edit in (
        {"perturbation": "CLEAN"},
        {"perturbation": " clean "},
        {"task_id": "elderbug"},
        {"start_state_id": "y"},
    ):
        with pytest.raises(ValueError):
            ev.evaluate_suite_d([clean], [{**trial, **edit}])
    with pytest.raises(ValueError):
        ev.evaluate_suite_d([clean], [trial, trial])
    with pytest.raises(ValueError):
        ev.evaluate_suite_d([{"success": True}], [trial])
    with pytest.raises(ValueError):
        ev.evaluate_suite_d(
            [dict(clean, verifier_result=verdict("bench", False))], [trial]
        )


def test_d_frame_isolation():
    class Managed(Backend):
        def __enter__(self):
            self.entered = True
            return self

        def __exit__(self, *exc):
            self.closed = True

    backend = Managed()
    with ev.PerturbedBackend(backend, "brightness") as wrapped:
        assert backend.entered and wrapped.backend is backend
    assert backend.closed
    frame = replace(
        backend.capture_frame(1, 0), image=np.zeros((720, 1280, 3), np.uint8)
    )
    inputs = PolicyInput(TASK, TASK.instruction, frames=(frame,))
    spy = Spy()
    policy = ev.PerturbedPolicyWrapper(spy, "brightness", beta=20).for_session()
    policy.decide(inputs)
    assert np.all(spy.inputs.frames[0].image == 20)
    assert not frame.image.any() and spy.inputs.task is inputs.task
    policy.reset()
    assert spy.reset_called
    with pytest.raises(ValueError, match="offline"):
        policy.require_live_gate()


@pytest.mark.parametrize(
    "kind,params",
    [
        ("brightness", {"alpha": math.nan}),
        ("scale_jitter", {"scale": 0}),
        ("scale_jitter", {"dx": math.nan}),
        ("unknown", {}),
    ],
)
def test_invalid_perturbation(kind, params):
    with pytest.raises(ValueError):
        ev.apply_visual_perturbation(np.zeros((10, 10, 3), np.uint8), kind, **params)


def test_g_unordered_states():
    data = comparison()
    for i, entry in enumerate(data):
        entry["start_states"] = ["y", "x"] if i % 2 else ["x", "y"]
        entry["trials"][0].update(start_state_id="y", start_states=["y", "x"])
    assert ev.evaluate_suite_g(data)["protocol"]["start_states"] == ["x", "y"]
    for entry in data:
        entry["start_states"] = ["y", "x", "x"]
    with pytest.raises(ValueError):
        ev.evaluate_suite_g(data)


@pytest.mark.parametrize("extra", ['"success":false', '"extra":NaN', '"extra":1e999'])
def test_strict_cli(tmp_path, extra):
    path = tmp_path / "input.json"
    path.write_text('{"B":[{"group":"shift","success":true,' + extra + "}]}")
    with pytest.raises(ValueError):
        ev.main(["aggregate", "--input", str(path)])


def test_stale_forces_movement():
    class Stopped:
        def decide(self, inputs):
            chunk, _ = ev.decode_logits_to_chunk(
                [[1, 0, 0]],
                [-1],
                task=inputs.task,
                decision_id=3,
                source_frame_id=1,
                source_captured_at_ms=0,
            )
            assert not chunk.steps[0].hold_keys
            return PolicyOutput(chunk)

    probe = ev._MovementProbe(Stopped(), ev._FaultBackend("stale_decision"))
    inputs = PolicyInput(
        replace(TASK, decision_timeout_ms=10),
        TASK.instruction,
        frames=(Backend().capture_frame(1, 0),),
        progress_snapshot={"decision_id": 3},
    )
    assert probe.decide(inputs).action_chunk.steps[0].hold_keys == ("RIGHT",)
    assert probe.delayed_id == 3


def test_fault_history_and_stall_timeout(monkeypatch):
    joined = []
    wait = ev.LiveRunnerV2.wait_workers

    def track(runner, timeout=None):
        joined.append((runner.history_k, runner.ring_capacity, timeout))
        return wait(runner, timeout)

    def long_history():
        return VLAPolicy(
            LinearStubVLAEngine(VLAConfig(backend="linear_stub", history_k=10))
        )

    monkeypatch.setattr(ev.LiveRunnerV2, "wait_workers", track)
    for case in ("focus_loss", "inference_stall_500ms"):
        ev._run_fault(ev._FaultBackend(case), TASK, long_history, 750)
    assert joined == [(10, 10, 2.0), (10, 10, 2.75)]
