import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from test_dataset_v2 import episode, pilot
from test_hk_dirtmouth import ReplayBackend, images  # noqa: F401

from yukivla import dataset_v2 as ds
from yukivla import eval_offline as ev
from yukivla import vla_train
from yukivla.contracts import FramePacket, OutcomeStatus, PerceptionStatus, Source
from yukivla.contracts_v2 import (
    DecisionToken,
    PolicyInput,
    SceneObservation,
    validate_chunk_against_task,
)
from yukivla.executor_v2 import MultiKeyExecutor
from yukivla.hk_dirtmouth import (
    DirtmouthPerceptor,
    DirtmouthTaskVerifier,
    dirtmouth_task_spec,
)
from yukivla.recorder import Recorder
from yukivla.runtime_v2 import LiveRunnerV2
from yukivla.vla_action import (
    build_vla_samples,
    decode_logits_to_chunk,
    format_vla_instruction,
)
from yukivla.vla_model import (
    LinearStubVLAEngine,
    SmolVLM2VLAEngine,
    VLAConfig,
    load_vla_checkpoint,
    read_vla_checkpoint_config,
    save_vla_checkpoint,
)
from yukivla.vla_policy import VLAPolicy

TASK = dirtmouth_task_spec("elderbug")


def packet(i, t=None):
    return FramePacket(
        i,
        i * 50 if t is None else t,
        Source.REPLAY,
        np.full((36, 64, 3), i * 20, np.uint8),
    )


@pytest.mark.skipif(
    not importlib.util.find_spec("torch") or not Path(".venv-gpu/smol").is_dir(),
    reason="requires GPU environment and local SmolVLM2",
)
def test_blackwell(tmp_path):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    engine = SmolVLM2VLAEngine(VLAConfig())
    frames = [packet(i) for i in range(3)]
    batch = [[x.image for x in frames[:2]], [x.image for x in frames[1:]]]
    norm = engine.action_head[0].weight
    adapter = next(p for n, p in engine.model.named_parameters() if "lora_B" in n)
    assert norm.dtype == adapter.dtype == torch.float32
    before = norm.detach().clone(), adapter.detach().clone()
    losses = []
    for _ in range(3):
        loss = engine.train_step(
            batch,
            ["Walk left", TASK.instruction],
            np.array([[1, 0, 2, 0]] * 2),
            np.array([[0.0, 0.0, 0.0, 1.0]] * 2),
            np.ones((2, 4)),
            np.ones(2),
        )
        losses.append(loss)
        assert np.isfinite(loss)
        grads = [p.grad for n, p in engine.model.named_parameters() if "lora_B" in n]
        assert grads and all(g.dtype == torch.float32 for g in grads)
        assert torch.stack([g.abs().max() for g in grads]).max() > 0
    assert losses[-1] < losses[0]
    assert not torch.equal(before[0], norm) and not torch.equal(before[1], adapter)
    save_vla_checkpoint(engine, tmp_path)
    expected = engine.predict_step(batch[0], TASK.instruction)[0]
    del engine
    # Simulate a successful external gate before loading for continued training.
    (tmp_path / "vla_config.json").write_text(
        replace(
            read_vla_checkpoint_config(tmp_path), offline_gate_passed=True
        ).to_json(),
        encoding="utf8",
    )
    loaded = load_vla_checkpoint(tmp_path)
    policy = VLAPolicy(loaded).for_session()
    policy.require_live_gate()
    np.testing.assert_allclose(
        expected, policy.engine.predict_step(batch[0], TASK.instruction)[0]
    )
    for i in range(2):
        result = policy.decide(
            PolicyInput(TASK, TASK.instruction, frames=frames[i : i + 2])
        )
        validate_chunk_against_task(result.action_chunk, TASK)
        assert policy.last_telemetry["cache_hit"] == bool(i)
    policy.engine.predict_step(batch[0], TASK.instruction, reset_cache=True)
    cached = policy.engine.predict_step(batch[1], TASK.instruction)
    cold = policy.engine.predict_step(batch[1], TASK.instruction, reset_cache=True)
    assert cached[2]["cache_hit"] and not cold[2]["cache_hit"]
    for a, b in zip(cached[:2], cold[:2]):
        np.testing.assert_array_equal(a, b)
    for window in [[packet(3).image], [packet(5).image, packet(6).image]]:
        actual = policy.engine.predict_step(window, TASK.instruction)
        cold = policy.engine.predict_step(window, TASK.instruction, reset_cache=True)
        assert not actual[2]["cache_hit"]
        for a, b in zip(actual[:2], cold[:2]):
            np.testing.assert_array_equal(a, b)
    loaded.train_step(
        batch,
        ["left", "right"],
        np.zeros((2, 4), int),
        np.zeros((2, 4)),
        np.ones((2, 4)),
        np.ones(2),
    )
    single = loaded.for_session()
    single._state = replace(loaded._state, config=replace(loaded.config, history_k=1))
    single.reset_cache()
    for image in batch[0]:
        assert not single.predict_step([image], TASK.instruction)[2]["cache_hit"]
    assert not policy.engine.config.offline_gate_passed
    save_vla_checkpoint(loaded, tmp_path / "continued")
    assert not load_vla_checkpoint(tmp_path / "continued").config.offline_gate_passed


STUB = VLAConfig(backend="linear_stub")


def test_weighted_masked_loss():
    engine = LinearStubVLAEngine(STUB)
    engine.weights.fill(0)
    loss = engine.train_step(
        [[packet(1).image]],
        ["left"],
        np.array([[1, 0, 2, 2]]),
        np.array([[1.0, 0.0, 0.0, 0.0]]),
        np.array([[1.0, 0.0, 0.0, 0.0]]),
        np.array([3.0]),
        up_pos_weight=4.0,
        up_loss_weight=2.0,
    )
    assert loss == pytest.approx(3 * (np.log(3) + 8 * np.log(2)))
    assert not engine.weights[:, 4:].any()
    assert engine.weights[-1, 1] > 0 and engine.weights[-1, 3] > 0


def decode(d, u, **kwargs):
    return decode_logits_to_chunk(
        d,
        u,
        task=TASK,
        decision_id=9,
        source_frame_id=4,
        source_captured_at_ms=100,
        **kwargs,
    )


def test_codec():
    rng = np.random.default_rng(0)
    for scale in (1, 1e9, 1e300):
        for _ in range(15):
            d = rng.normal(size=(4, 3)) * scale
            chunk, info = decode(d, [0, -1, 1, 2], max_commit_steps=2)
            assert chunk.max_commit_steps == 2
            assert chunk.steps[0].taps[0].release_held_first and not chunk.steps[1].taps
            assert not chunk.steps[0].hold_keys
            times = [step.valid_until_ms for step in chunk.steps]
            assert times == sorted(times) and 100 < times[0] <= times[-1] <= 600
            assert all(len(step.hold_keys) <= 1 for step in chunk.steps)
            np.testing.assert_allclose(np.sum(info["direction_probs"], axis=1), 1)
    assert not decode([[0, 1, 1]], [0], up_threshold=0.6)[0].steps[0].taps
    for d, u, cap in [
        ([], [], 1),
        ([[1, 2]], [0], 1),
        ([[1, 2, 3]], [[0]], 1),
        ([[1, 2, 3]], [np.nan], 1),
        ([[1, np.inf, 3]], [0], 1),
        ([[1, 2, 3]], [0], 2),
    ]:
        with pytest.raises(ValueError):
            decode(d, u, max_commit_steps=cap)
    with pytest.raises(ValueError):
        format_vla_instruction("  ")


@pytest.mark.parametrize("delay", [65, 110])
@pytest.mark.parametrize("taps", [(True, False), (False, True), (True, True)])
def test_delayed_two_step_taps(delay, taps):
    chunk, _ = decode(
        [[0, 0, 1]] * 2, [1 if tap else -1 for tap in taps], max_commit_steps=2
    )
    executor = MultiKeyExecutor()
    sid, epoch, generation = executor.start_session()
    token = DecisionToken(sid, epoch, 9, 4, 100, generation)
    first, second = chunk.steps
    assert second.valid_until_ms <= 100 + TASK.action_timeout_ms
    # Simulate the watchdog advancing slightly after step zero expires.
    for step, tap, start in zip(
        (first, second), taps, (100 + delay, first.valid_until_ms + 10), strict=True
    ):
        active = executor.apply_action(token, step, TASK, start)
        assert len(active) == int(tap)
        if tap:
            due = start + TASK.default_tap_hold_ms
            assert due <= step.valid_until_ms
            assert len(executor.complete_due_taps(due)) == 1
    assert [e.type for e in executor.key_events if e.key == "UP"] == [
        "KEY_DOWN",
        "KEY_UP",
    ] * sum(taps)


def test_empty_dagger_training(tmp_path, monkeypatch):
    root, path = pilot(tmp_path)
    for entry in ds.read_json(path)["splits"]["train"]:
        meta = Path(entry["path"]) / "meta.json"
        data = ds.read_json(meta)
        data.update(collection_source="dagger", takeover_at_ms=None)
        meta.write_text(json.dumps(data), encoding="utf8")
    manifest = ds.build_dataset_manifest(root, path)
    output = tmp_path / "training"
    monkeypatch.setattr(
        vla_train, "LinearStubVLAEngine", lambda *_: pytest.fail("engine initialized")
    )
    with pytest.raises(ValueError, match="no supervised training samples"):
        vla_train.train_bc(manifest, output, STUB)
    assert not output.exists()


def test_samples(tmp_path):
    root, path = pilot(tmp_path)
    samples = build_vla_samples(path, verify_files=True)
    assert (
        samples[0].frame_paths[0]
        == samples[0].frame_paths[1]
        == samples[1].frame_paths[0]
    )
    assert samples[6].step_mask == (1, 0, 0, 0)
    assert samples[3].direction_targets == (1, 2, 0, 0)
    assert samples[3].up_targets == (0, 0, 0, 1)
    assert samples[3].sample_weight == 4 > samples[0].sample_weight
    with pytest.raises(ValueError):
        build_vla_samples(path, "holdout")
    assert build_vla_samples(path, "holdout", allow_holdout=True)
    for i in range(13, 83):
        episode(root, i)
    m = ds.build_dataset_manifest(root, tmp_path / "larger" / "manifest.json")
    subset = build_vla_samples(m, subset_size=50)
    assert {s.episode_id for s in subset} == set(m["subsets"]["50"])


class Spy(LinearStubVLAEngine):
    def predict_step(self, frames, instruction, *, reset_cache):
        self.reset_flag = reset_cache
        d = 1 if instruction == "left" else 2
        if frames[-1].mean() > 30:
            d = 0
        return np.eye(3)[[d] * 4], np.full(4, -1), {}


def test_leakage_and_reset():
    spy = Spy(STUB)
    policy = VLAPolicy(spy)
    obs = SceneObservation(
        99,
        999,
        Source.REPLAY,
        PerceptionStatus.OK,
        None,
        (),
        True,
        (),
        {"answer": True},
    )
    inputs = PolicyInput(TASK, " left ", frames=(packet(1),))
    out = policy.decide(inputs)
    assert not out.stop_requested and out.stop_reason is None
    poisoned = replace(
        inputs,
        observation=obs,
        task=replace(
            TASK, task_id="bench", instruction_id="poison", meta={"answer": 42}
        ),
    )
    assert policy.decide(poisoned) == out and spy.reset_flag
    assert policy.decide(replace(inputs, instruction="right")).action_chunk.steps[
        0
    ].hold_keys == ("RIGHT",)
    assert (
        policy.decide(replace(inputs, frames=(packet(2),)))
        .action_chunk.steps[0]
        .hold_keys
        == ()
    )
    previous = packet(2)
    for i, t, s, reset in [
        (3, 150, None, False),
        (1, 160, None, True),
        (2, 170, 1, True),
        (3, 180, 1, False),
        (4, 1300, 1, True),
    ]:
        current = packet(i, t)
        frames = (previous, current) if i > previous.frame_id else (current,)
        policy.decide(
            replace(inputs, frames=frames, progress_snapshot={"session_id": s})
        )
        previous = current
        assert spy.reset_flag == reset
    with pytest.raises(ValueError):
        policy.decide(replace(poisoned, frames=()))


def test_config_and_corruption(tmp_path):
    assert VLAConfig.from_json(STUB.to_json()) == STUB
    for changes in [
        {"schema_version": 1},
        {"extra": True},
        {"history_k": True},
        {"up_threshold": float("nan")},
    ]:
        with pytest.raises(ValueError):
            VLAConfig.from_dict({**STUB.to_dict(), **changes})
    save_vla_checkpoint(LinearStubVLAEngine(STUB), tmp_path)
    np.savez(tmp_path / "stub_weights.npz", weights=np.zeros(4))
    with pytest.raises(ValueError):
        load_vla_checkpoint(tmp_path)


@pytest.mark.parametrize("easy", [False, True])
def test_pipeline(tmp_path, monkeypatch, capsys, easy):
    if easy:
        submit = Recorder.submit

        def colored(self, frame, start, end):
            # Distinct visual cues for approach, reversal, stop and prompt.
            image = frame.image.copy()
            image[:, :, 0 if start < 200 else 1 if start == 200 else 2] = 240
            if start == 300:
                image[:18] = 255
            submit(self, replace(frame, image=image), start, end)

        monkeypatch.setattr(Recorder, "submit", colored)
    _, manifest = pilot(tmp_path)
    out = tmp_path / "training"
    best = out / "best"
    m = ds.read_json(manifest)
    frozen = {Path(e["path"]) for e in m["splits"]["holdout"]}
    original = Path.open

    def guarded(path, *args, **kwargs):
        assert not frozen.intersection(path.parents)
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", guarded)
        metrics = vla_train.train_bc(
            manifest, out, STUB, epochs=20 if easy else 2, lr=0.05 if easy else 0.2
        )
    assert metrics == ds.read_json(out / "train_metrics.json")
    assert not read_vla_checkpoint_config(best).offline_gate_passed
    report = vla_train.evaluate_holdout_gate(manifest, best)
    assert report["overall"]["wrong_task_checks"] > 0
    assert report["offline_gate_passed"] is easy, report["overall"]
    assert read_vla_checkpoint_config(best).offline_gate_passed is easy
    assert report == ds.read_json(best / "holdout_gate.json")
    if easy:
        assert report["overall"]["reversal_support"] > 0
        for name in ("up_event_f1", "stop_event_recall", "present_directions"):
            altered = json.loads(json.dumps(report))
            overall = altered["overall"]
            if name == "present_directions":
                overall[name] = ["LEFT", "STOP"]
            else:
                overall[name] = overall["gates"][name] = None
            other = out / name
            model = load_vla_checkpoint(best)
            model.config = replace(model.config, offline_gate_passed=False)
            save_vla_checkpoint(model, other)
            with monkeypatch.context() as patch:
                patch.setattr(
                    ev,
                    "evaluate_manifest_split",
                    lambda *a, result=altered, **kw: result,
                )
                assert not vla_train.evaluate_holdout_gate(manifest, other)[
                    "offline_gate_passed"
                ]
    with pytest.raises(ValueError):
        vla_train.evaluate_holdout_gate(manifest, best)
    policy = VLAPolicy(load_vla_checkpoint(best))
    resets = []
    monkeypatch.setattr(policy, "reset", lambda: resets.append(1))
    ev.evaluate_manifest_split(manifest, "val", policy)
    assert len(resets) == len(m["splits"]["val"])
    for name in ("vla", "vla_no_language", "vla_shuffled"):
        assert (
            ev.main(
                [
                    "--manifest",
                    str(manifest),
                    "--split",
                    "val",
                    "--baseline",
                    name,
                    "--vla-checkpoint",
                    str(best),
                ]
            )
            == 0
        )
        assert json.loads(capsys.readouterr().out)["baseline"] == name


def test_live(images):  # noqa: F811
    backend = ReplayBackend(
        images["001_approach"], images["002_prompt"], images["003_dialogue"]
    )
    perception = DirtmouthPerceptor()

    class Scripted(LinearStubVLAEngine):
        tapped = False

        def predict_step(self, frames, instruction, *, reset_cache):
            assert not runner.executor.lock._is_owned()
            approach = np.array_equal(frames[-1], backend.approach)
            tap = not approach and not self.tapped
            self.tapped |= tap
            return (
                np.eye(3)[[2 if approach else 0] * 4],
                np.full(4, 1 if tap else -1),
                {},
            )

    with LiveRunnerV2(
        backend,
        replace(TASK, total_timeout_ms=4000),
        VLAPolicy(Scripted(STUB)),
        perception=perception,
        verifier=DirtmouthTaskVerifier(perception),
    ) as runner:
        summary = runner.run()
        assert summary.outcome_status == OutcomeStatus.SUCCESS, (
            summary,
            backend.events,
            runner.records[-1:],
        )
        assert summary.interact_attempts == 1 and not summary.residual_keys


@pytest.mark.parametrize("status", ["passed", "failed", "unevaluated"])
def test_deployment_admission(tmp_path, monkeypatch, status):
    from yukivla import hk_dirtmouth as hk

    save_vla_checkpoint(
        LinearStubVLAEngine(replace(STUB, offline_gate_passed=status == "passed")),
        tmp_path,
    )
    if status != "unevaluated":
        (tmp_path / "holdout_gate.json").write_text(
            json.dumps({"offline_gate_passed": status == "passed"})
        )

    class ReachedWindow(Exception):
        pass

    def resolve(**kwargs):
        raise ReachedWindow

    monkeypatch.setattr(hk, "resolve_hwnd", resolve)
    with pytest.raises(ReachedWindow if status == "passed" else ValueError):
        hk.main(["--vla-checkpoint", str(tmp_path)])
    backend = ReplayBackend(*([packet(1).image] * 3))
    backend.controls_os_keys = True
    policy = VLAPolicy(load_vla_checkpoint(tmp_path))
    with LiveRunnerV2(backend, TASK, policy) as runner:
        if status == "passed":
            runner.start_task()
            runner.cancel()
        else:
            with pytest.raises(ValueError, match="offline_gate_passed"):
                runner.start_task()
            assert not backend.events


def test_continued_training_revokes_gate(tmp_path):
    save_vla_checkpoint(
        LinearStubVLAEngine(replace(STUB, offline_gate_passed=True)), tmp_path
    )
    model = load_vla_checkpoint(tmp_path)
    VLAPolicy(model).require_live_gate()
    model.train_step(
        [[packet(1).image]],
        ["left"],
        np.ones((1, 4), int),
        np.zeros((1, 4)),
        np.ones((1, 4)),
        np.ones(1),
    )
    save_vla_checkpoint(model, tmp_path / "continued")
    resumed = load_vla_checkpoint(tmp_path / "continued")
    assert not resumed.config.offline_gate_passed
    assert read_vla_checkpoint_config(tmp_path).offline_gate_passed
    with pytest.raises(ValueError, match="offline_gate_passed"):
        VLAPolicy(resumed).require_live_gate()


def test_cancel_restart_isolates_inflight_inference():
    blocked, release, started, finished = Event(), Event(), Event(), Event()
    workers = {}

    class TrackingPolicy(VLAPolicy):
        def decide(self, inputs):
            sid = inputs.progress_snapshot["session_id"]
            workers[sid] = self
            self.engine.sid = sid
            out = super().decide(inputs)
            if sid == 1:
                finished.set()
            else:
                started.set()
            return out

    class Blocking(LinearStubVLAEngine):
        def reset_cache(self):
            self.features = []
            self.tokens = None

        def predict_step(self, frames, instruction, *, reset_cache):
            assert not runner.executor.lock._is_owned()
            self.tokens = instruction
            if self.sid == 1:
                blocked.set()
                assert release.wait(3)
            self.features.append(instruction)
            return np.eye(3)[[0] * 4], np.full(4, -1), {"session": self.sid}

    backend = ReplayBackend(*([packet(1).image] * 3))
    with LiveRunnerV2(backend, TASK, TrackingPolicy(Blocking(STUB))) as runner:
        try:
            first = runner.start_task(replace(TASK, instruction="old"))
            assert blocked.wait(1)
            runner.cancel()
            second = runner.start_task(replace(TASK, instruction="new"))
            assert started.wait(1)
            assert first.session_id != second.session_id
            release.set()
            assert finished.wait(1)
            current = workers[second.session_id]
            assert current is not workers[first.session_id]
            assert current.engine.tokens == "new"
            assert set(current.engine.features) == {"new"}
            assert current.last_telemetry == {"session": second.session_id}
            assert runner.running
        finally:
            release.set()
            runner.cancel()
        assert not runner.executor.residual_keys


def test_complete_window_cache_matches_cold():
    class Cached(LinearStubVLAEngine):
        def predict_step(self, frames, instruction, *, reset_cache):
            if reset_cache:
                self.window = [frames[0]] * (
                    self.config.history_k - len(frames)
                ) + frames
            else:
                self.window = self.window[1:] + frames[-1:]
            self.logits = super().predict_step(self.window, instruction)[:2]
            return *self.logits, {"cache_hit": not reset_cache}

    engine = Cached(STUB)
    policy = VLAPolicy(engine)
    for ids, hit in [
        ([1], False),
        ([1, 2], True),
        ([3], False),
        ([3, 4], True),
        ([6, 7], False),
        ([7, 8], True),
    ]:
        frames = tuple(packet(i) for i in ids)
        policy.decide(PolicyInput(TASK, "left", frames=frames))
        assert policy.last_telemetry["cache_hit"] is hit
        cold = LinearStubVLAEngine.predict_step(
            engine, [f.image for f in frames], "left", reset_cache=True
        )
        for a, b in zip(engine.logits, cold[:2]):
            np.testing.assert_array_equal(a, b)
