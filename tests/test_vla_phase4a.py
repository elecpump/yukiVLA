import importlib.util
import json
import random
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
from yukivla.eval_suites import verify_anti_leakage
from yukivla.executor_v2 import MultiKeyExecutor
from yukivla.hk_dirtmouth import (
    DirtmouthPerceptor,
    DirtmouthTaskVerifier,
    dirtmouth_task_spec,
)
from yukivla.recorder import Recorder
from yukivla.runtime_v2 import LiveRunnerV2
from yukivla.vla_action import (
    CausalUpCooldown,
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
@pytest.mark.parametrize("freeze", [True, False])
def test_blackwell(tmp_path, freeze):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    engine = SmolVLM2VLAEngine(VLAConfig(freeze_vision=freeze))
    frames = [packet(i) for i in range(3)]
    batch = [[x.image for x in frames[:2]], [x.image for x in frames[1:]]]
    from PIL import Image

    rgb = np.random.default_rng(12).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    reference = engine.processor(
        text=["<image><image>left"],
        images=[[Image.fromarray(rgb).resize((448, 252))] * 2],
        padding=True,
        return_tensors="pt",
    )
    pixels = engine._prepare_pixels([[rgb[:, :, ::-1]]], 2)
    assert torch.equal(pixels.pixel_values.cpu(), reference.pixel_values)
    assert torch.equal(
        pixels.pixel_attention_mask.cpu(), reference.pixel_attention_mask
    )
    tokens = engine._session_tokens("left", 2)
    assert torch.equal(tokens[0].cpu(), reference.input_ids)
    engine.reset_cache()
    assert engine._session_tokens("left", 2) is tokens
    norm = engine.action_head[0].weight
    adapter = next(p for n, p in engine.model.named_parameters() if "lora_B" in n)
    assert norm.dtype == adapter.dtype == torch.float32
    before = norm.detach().clone(), adapter.detach().clone()
    losses = []
    vision = next(engine.base.vision_model.parameters())
    initial = vision.detach().clone()
    for step in range(3):
        rate = 5e-6 if step else None
        loss = engine.train_step(
            batch,
            ["Walk left", TASK.instruction],
            np.array([[1, 0, 2, 0]] * 2),
            np.array([[0.0, 0.0, 0.0, 1.0]] * 2),
            np.ones((2, 4)),
            np.ones(2),
            vision_lr=rate,
            up_mask=None if freeze else np.zeros((2, 4)),
            direction_class_weights=None if freeze else [1, 2, 3],
        )
        if not freeze:
            groups = engine.optimizer.param_groups
            assert len(groups) == 2 and groups[1]["lr"] == pytest.approx(rate or 1e-5)
            assert groups[0]["lr"] == 1e-4
            assert vision.dtype == vision.grad.dtype == torch.float32
        losses.append(loss)
        assert np.isfinite(loss)
        grads = [p.grad for n, p in engine.model.named_parameters() if "lora_B" in n]
        assert grads and all(g.dtype == torch.float32 for g in grads)
        assert torch.stack([g.abs().max() for g in grads]).max() > 0
    assert losses[-1] < losses[0]
    assert not torch.equal(before[0], norm) and not torch.equal(before[1], adapter)
    save_vla_checkpoint(engine, tmp_path)
    assert (tmp_path / "vision.pt").exists() == (not freeze)
    assert torch.equal(initial, vision) == freeze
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
    assert torch.equal(vision, next(loaded.base.vision_model.parameters()))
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
    if not freeze:
        torch.save({"invalid": torch.tensor(float("nan"))}, tmp_path / "vision.pt")
        with pytest.raises(ValueError, match="invalid checkpoint weights"):
            load_vla_checkpoint(tmp_path)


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
    legacy = STUB.to_dict()
    del legacy["up_cooldown_ms"]
    assert VLAConfig.from_dict(legacy) == STUB
    with pytest.raises(ValueError):
        VLAConfig.from_dict(dict(legacy, typo=1))
    for changes in [
        {"up_cooldown_ms": -1},
        {"up_cooldown_ms": True},
        {"up_cooldown_ms": 1.0},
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


def test_train_windows(tmp_path, monkeypatch):
    _, manifest = pilot(tmp_path)
    entries = ds.read_json(manifest)["splits"]["train"]
    original = ds.trajectory

    def trajectory(entry):
        rows = original(entry)
        for i, row in enumerate(rows):
            row["held_keys"] = ["RIGHT"] if entry == entries[0] and i == 0 else []
            row["events_in_window"] = (
                [{"key": "UP", "event_type": "KEY_DOWN", "at_ms": 150}]
                if i == 3
                else []
            )
        return rows

    monkeypatch.setattr(ds, "trajectory", trajectory)
    baseline = build_vla_samples(manifest)
    assert len(baseline) == 7 * len(entries)
    narrow = build_vla_samples(
        manifest, zero_move_pre_up_frames=1, max_post_up_frames=1
    )
    assert narrow[:5] == baseline[:5]
    assert [s.frame_index for s in narrow[5:]] == [2, 3, 4] * (len(entries) - 1)
    assert narrow[5].frame_paths == baseline[9].frame_paths
    with pytest.raises(ValueError, match="conflicts"):
        build_vla_samples(manifest, zero_move_pre_up_frames=0, exclude_zero_move=True)
    assert all(s.up_mask == s.step_mask for s in baseline)
    samples = build_vla_samples(
        manifest,
        horizon_h=8,
        exclude_zero_move=True,
        max_post_up_frames=1,
        up_dilate_pre=1,
        up_ignore_pre=1,
        up_ignore_post=2,
    )
    assert [s.frame_index for s in samples] == list(range(5))
    assert samples[0].up_targets == (0, 0, 1, 1, 0, 0, 0, 0)
    assert samples[0].up_mask == (1, 0, 1, 1, 0, 0, 1, 0)
    assert samples[-1].up_mask == (0, 0, 1, 0, 0, 0, 0, 0)
    assert samples[-1].step_mask[:4] == (1, 1, 1, 0)
    assert len(build_vla_samples(manifest, max_post_up_frames=0)) == 4 * len(entries)
    for key in (
        "max_post_up_frames",
        "up_dilate_pre",
        "up_ignore_pre",
        "up_ignore_post",
    ):
        with pytest.raises(ValueError):
            build_vla_samples(manifest, **{key: -1})
    for split in ("val", "holdout"):
        for kwargs in (
            {"exclude_zero_move": True},
            {"trim_leading_stop": True},
            {"history_dt_range": (25, 150)},
            {"zero_move_pre_up_frames": 0},
            {"max_post_up_frames": 0},
            {"up_dilate_pre": 1},
        ):
            with pytest.raises(ValueError, match="train-only"):
                build_vla_samples(manifest, split, allow_holdout=True, **kwargs)


def test_trim_leading_stop(tmp_path, monkeypatch):
    _, manifest = pilot(tmp_path)
    entries = ds.read_json(manifest)["splits"]["train"]
    original = ds.trajectory

    def trajectory(entry):
        rows = original(entry)
        for i, row in enumerate(rows):
            row["held_keys"] = ["LEFT"] if entry == entries[0] and i in (2, 3) else []
            row["events_in_window"] = (
                [{"key": "UP", "event_type": "KEY_DOWN", "at_ms": 250}]
                if i == 5
                else []
            )
        return rows

    monkeypatch.setattr(ds, "trajectory", trajectory)
    baseline = build_vla_samples(manifest, zero_move_pre_up_frames=1)
    trimmed = build_vla_samples(
        manifest, zero_move_pre_up_frames=1, trim_leading_stop=True
    )
    first_id = entries[0]["episode_id"]
    moved = [s for s in trimmed if s.episode_id == first_id]
    assert [s.frame_index for s in moved] == [2, 3, 4, 5, 6]
    # History still references the preceding stationary frame, starting on first movement.
    base_first = [s for s in baseline if s.episode_id == first_id]
    assert moved[0] == base_first[2]
    assert moved[0].direction_targets[0] == 1
    assert moved[0].frame_paths == (base_first[1].frame_paths[-1], base_first[2].frame_paths[-1])
    # Stationary episodes are untouched by trim_leading_stop.
    assert [s for s in trimmed if s.episode_id != first_id] == [
        s for s in baseline if s.episode_id != first_id
    ]

    called = {}

    def spy_train(manifest_arg, output_arg, config_arg, **kwargs):
        called.update(kwargs)
        return {}

    monkeypatch.setattr(vla_train, "train_bc", spy_train)
    assert (
        vla_train.main(["--manifest", "m", "--output", "o", "--trim-leading-stop"]) == 0
    )
    assert called["trim_leading_stop"] is True


def test_separate_losses():
    args = (
        [[packet(0).image]],
        ["left"],
        np.array([[0, 1, 2, 0]]),
        np.zeros((1, 4)),
        np.array([[1.0, 1.0, 1.0, 0.0]]),
        np.ones(1),
    )

    def run(**kwargs):
        engine = LinearStubVLAEngine(STUB)
        engine.weights.fill(0)
        loss = engine.train_step(*args, lr=1.0, **kwargs)
        return loss, engine.weights[-1].reshape(4, 4)

    loss, grad = run()
    equal, other = run(up_mask=args[4])
    assert equal == loss
    np.testing.assert_array_equal(grad, other)
    weighted, update = run(up_mask=[[0, 1, 0, 1]], direction_class_weights=[1, 2, 3])
    assert weighted == pytest.approx(2 * np.log(3) + np.log(2))
    np.testing.assert_allclose(update[:3, :3], grad[:3, :3] * np.arange(1, 4)[:, None])
    np.testing.assert_allclose(update[:, 3], [0, -0.5, 0, 0])
    zero, update = run(up_mask=np.zeros((1, 4)))
    assert zero == pytest.approx(np.log(3))
    assert not update[:, 3].any()
    for bad in ([1, 2], [1, 0, 1], [1, np.inf, 2], [1, 2, np.nan]):
        with pytest.raises(ValueError):
            run(direction_class_weights=bad)


@pytest.mark.parametrize("mode,power", [("inv", -1.0), ("sqrt_inv", -0.5)])
def test_training_schedule(tmp_path, monkeypatch, mode, power):
    _, path = pilot(tmp_path)
    rates = []
    original = LinearStubVLAEngine.train_step

    def track(self, *args, **kwargs):
        rates.append(kwargs["lr"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(LinearStubVLAEngine, "train_step", track)
    metrics = vla_train.train_bc(
        path,
        tmp_path / "run",
        replace(STUB, horizon_h=1),
        epochs=6,
        batch_size=1000,
        lr=0.01,
        dir_class_balance=mode,
        lr_schedule="cosine",
        warmup_ratio=0.3,
        min_lr_ratio=0.2,
    )
    expected = np.array([2, 4, 1]) ** power
    np.testing.assert_allclose(
        metrics["direction_class_weights"], expected / expected.mean()
    )
    np.testing.assert_allclose(
        rates,
        0.01
        * np.array([0.5, 1, 0.6 + 0.4 / np.sqrt(2), 0.6, 0.6 - 0.4 / np.sqrt(2), 0.2]),
    )
    assert vla_train._lr_multiplier(0, 1, "cosine", 0, 0.1) == 1


def test_calibration(tmp_path, monkeypatch):
    _, path = pilot(tmp_path)
    splits = ds.read_json(path)["splits"]
    frozen = {Path(e["path"]) for e in splits["holdout"]}
    original = Path.open

    def guarded(self, *args, **kwargs):
        assert not frozen.intersection(self.parents)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    calls = []

    def predict(self, frames, instruction, *, reset_cache):
        calls.append(reset_cache)
        # Last frame has probability 0.231, all others below the grid.
        return np.zeros((4, 3)), np.full(4, -1.2 if len(calls) % 7 == 0 else -6.0), {}

    monkeypatch.setattr(LinearStubVLAEngine, "predict_step", predict)
    out = tmp_path / "training"
    metrics = vla_train.train_bc(path, out, STUB, epochs=1, calibrate_up_threshold=True)
    assert calls == ([True] + [False] * 6) * len(splits["val"])
    assert metrics["epochs"][0]["val"]["up_event_f1"] == 1
    assert (
        metrics["up_threshold"]
        == read_vla_checkpoint_config(out / "best").up_threshold
        == 0.2
    )
    assert metrics == ds.read_json(out / "train_metrics.json")


def test_vision_groups_and_cli(monkeypatch):
    from types import SimpleNamespace

    vision, adapter, head = [SimpleNamespace(requires_grad=True) for _ in range(3)]
    engine = object.__new__(SmolVLM2VLAEngine)
    engine.base = SimpleNamespace(
        vision_model=SimpleNamespace(parameters=lambda: [vision])
    )
    engine.model = SimpleNamespace(parameters=lambda: [vision, adapter])
    engine.action_head = SimpleNamespace(parameters=lambda: [head])

    def train(manifest, output, config, **kwargs):
        assert not config.freeze_vision and kwargs["vision_lr"] == 1e-5
        engine._state = SimpleNamespace(config=config)
        groups = engine._optimizer_groups()
        assert groups[1]["params"][0] is vision
        assert list(map(id, groups[0]["params"])) == [id(adapter), id(head)]
        engine.set_up_threshold(0.15)
        assert engine.config.up_threshold == 0.15
        return {}

    monkeypatch.setattr(vla_train, "train_bc", train)
    assert (
        vla_train.main(
            [
                "--manifest",
                "m",
                "--output",
                "o",
                "--unfreeze-vision",
                "--vision-lr",
                "1e-5",
            ]
        )
        == 0
    )


def test_recovery_prefix(tmp_path):
    _, path = pilot(tmp_path)
    full = build_vla_samples(path, up_ignore_pre=2)
    key = full[0].episode_id
    filtered = build_vla_samples(path, recovery_boundaries={key: 200}, up_ignore_pre=2)
    assert filtered == [
        s for s in full if s.episode_id != key or s.capture_start_ms >= 200
    ]
    assert filtered[0].frame_paths == (full[3].frame_paths[-1], full[4].frame_paths[-1])
    with pytest.raises(ValueError, match="train-only"):
        build_vla_samples(path, "val", recovery_boundaries={})
    for v in (-1, True, 1.0, "200"):
        with pytest.raises(ValueError):
            build_vla_samples(path, recovery_boundaries={key: v})


def test_recovery_summaries(tmp_path, monkeypatch):
    csv = tmp_path / "a.csv"
    csv.write_text("episode_id,recovery_start_ms\na,100\nb,\n", encoding="utf-8-sig")
    direct = tmp_path / "b.json"
    direct.write_text('{"a":100,"b":0}')
    accepted = tmp_path / "c.json"
    accepted.write_text('{"accepted":[{"episode_id":"c","recovery_start_ms":150}]}')
    expected = {"a": 100, "b": 0, "c": 150}
    assert vla_train.load_recovery_boundaries([csv, direct, accepted]) == expected

    def train(manifest, output, config, **kwargs):
        assert config.up_cooldown_ms == 180
        assert kwargs["recovery_boundaries"] == expected

    monkeypatch.setattr(vla_train, "train_bc", train)
    vla_train.main(
        [
            "--manifest",
            "m",
            "--output",
            "o",
            "--up-cooldown-ms",
            "180",
            "--recovery-summary",
            str(csv),
            str(direct),
            "--recovery-summary",
            str(accepted),
        ]
    )
    for invalid in (101, -1, True, 100.0, "100", None):
        direct.write_text(json.dumps({"a": invalid}))
        with pytest.raises(ValueError):
            vla_train.load_recovery_boundaries([csv, direct])


def test_causal_up_cooldown():
    tracker = CausalUpCooldown()
    for t, expected in [(50, True), (149, False), (150, True), (40, True)]:
        chunk, _ = tracker.decode(
            np.zeros((4, 3)),
            np.ones(4),
            task=TASK,
            decision_id=1,
            source_frame_id=1,
            source_captured_at_ms=t,
            cooldown_ms=100,
            up_threshold=0,
        )
        assert bool(chunk.steps[0].taps) == expected
    tracker.reset()
    assert tracker.last_up_ms is None

    cfg = replace(STUB, up_cooldown_ms=100, up_threshold=0.0)
    policy = VLAPolicy(Spy(cfg))

    def tap(i, session=1, text="left", worker=policy):
        inputs = PolicyInput(
            TASK,
            text,
            frames=(packet(i - 1), packet(i)),
            progress_snapshot={"session_id": session, "interact_attempts": 999},
        )
        return bool(worker.decide(inputs).action_chunk.steps[0].taps)

    assert tap(1)
    child = policy.for_session()
    assert tap(2, worker=child)
    assert not tap(2)
    assert tap(3)
    assert not tap(4)
    policy.reset()
    assert tap(4)
    assert tap(5, session=2)
    assert tap(6, session=2, text="right")
    assert tap(5, session=2, text="right")
    assert verify_anti_leakage(VLAPolicy(LinearStubVLAEngine(cfg)))["gate_passed"]


@pytest.mark.parametrize("calibrate", [False, True])
def test_session_validation(tmp_path, monkeypatch, calibrate):
    _, path = pilot(tmp_path)
    entries = ds.read_json(path)["splits"]["val"]
    calls = []
    streams = []
    original = ev.episode_counts

    def predict(self, frames, instruction, *, reset_cache):
        calls.append(reset_cache)
        direction = 1 if instruction == entries[0]["instruction"] else 2
        return np.eye(3)[[direction] * 4], np.full(4, 10.0), {}

    def record(entry, annotated, truth, times, preds):
        counts = original(entry, annotated, truth, times, preds)
        streams.append(
            (
                entry["recording_session_id"],
                [i for i, p in enumerate(preds) if p[0].taps],
                ev._report(counts),
            )
        )
        return counts

    monkeypatch.setattr(LinearStubVLAEngine, "predict_step", predict)
    monkeypatch.setattr(ev, "episode_counts", record)
    out = tmp_path / "training"
    cfg = replace(STUB, up_cooldown_ms=150)
    vla_train.train_bc(path, out, cfg, epochs=1, calibrate_up_threshold=calibrate)
    epoch = ds.read_json(out / "train_metrics.json")["epochs"][0]
    assert len(calls) == 7 * len(entries)
    assert len(streams) == len(entries) * (18 if calibrate else 1)
    assert all(indices == [0, 3, 6] for _, indices, _ in streams)
    expected = {key: report for key, _, report in streams}
    assert len(expected) == 2 and epoch["val_by_session"] == expected
    streams.clear()
    report = ev.evaluate_manifest_split(
        path, "val", VLAPolicy(load_vla_checkpoint(out / "best")), history=2
    )
    assert report["overall"] == epoch["val"]
    assert report["per_session"] == expected
    assert all(indices == [0, 3, 6] for _, indices, _ in streams)


def test_history_and_shared_shift(tmp_path):
    _, manifest = pilot(tmp_path)
    for dt in [(0, 5), (40, 39), (1.2, 3)]:
        with pytest.raises(ValueError):
            build_vla_samples(manifest, history_dt_range=dt)
    for frac in [-0.01, 0.21]:
        with pytest.raises(ValueError, match="aug_shift"):
            vla_train.train_bc(manifest, tmp_path, aug_shift_x_frac=frac)
    samples = build_vla_samples(manifest, history_k=3, history_dt_range=(80, 120))
    sample = samples[6]
    # Seed 42 draws 105.6 ms. The nearest timestamps are 100, 200 and 300.
    expected = tuple(samples[i].frame_paths[-1] for i in (2, 4, 6))
    for _ in range(2):
        assert vla_train._history_paths(sample, random.Random(42)) == expected
    pair = build_vla_samples(manifest, history_dt_range=(110, 110))[6]
    assert vla_train._history_paths(pair, random.Random(1)) == expected[1:]
    plain = vla_train._batch([pair], rng=random.Random(1))[0][0]
    shifted = vla_train._batch([pair], rng=random.Random(1), aug_shift_x_frac=0.1)[0][0]
    for before, after in zip(plain, shifted, strict=True):
        np.testing.assert_array_equal(
            after, before[:, np.maximum(0, np.arange(64) - 4)]
        )
    for split in ("val", "holdout"):
        sample = build_vla_samples(manifest, split, allow_holdout=True)[1]
        assert not sample.history_candidates
        img = vla_train._batch([sample])[0][0][-1]
        np.testing.assert_array_equal(
            img, vla_train.cv2.imread(str(sample.frame_paths[-1]))
        )
