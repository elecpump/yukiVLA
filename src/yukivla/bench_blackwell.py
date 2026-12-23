"""Offline Blackwell performance gate. See docs/phase1_5_blackwell_report.md."""

import argparse
from collections import deque
import gc
from importlib.metadata import version
import json
import math
from pathlib import Path
import statistics
import tempfile
from time import perf_counter

STAGES = ("h2d_ms", "vision_ms", "llm_ms", "action_head_ms", "d2h_ms")
MIB = 1024**2


def percentiles(values):
    data = sorted(values)
    if not data or not all(map(math.isfinite, data)):
        raise ValueError("Expected finite samples")

    def interpolate(p):
        x = (len(data) - 1) * p / 100
        i = int(x)
        return data[i] + (data[math.ceil(x)] - data[i]) * (x - i)

    return {f"p{p}": interpolate(p) for p in (50, 95, 99)} | {"max": data[-1]}


def verdict(full_p95, cached_p95=None, *, capture_ms=33, budget_ms=130):
    for value, name in ((full_p95, "end_to_end_vla"), (cached_p95, "cached_vit_vla")):
        if value is not None and 0 <= value and value + capture_ms <= budget_ms:
            return name
    return "dual_rate_hierarchical"


def report_json(data):
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def require_torch():
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("Install torch in .venv-gpu (see Blackwell report)") from exc
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise SystemExit("Requires CUDA sm_120")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("BF16 unavailable")
    return torch


def probe(torch):
    import numpy as np
    import onnxruntime as ort
    from onnx import helper, TensorProto

    free, total = torch.cuda.mem_get_info()
    for shape in [(4096, 4096), (1, 8, 512, 64)]:
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y = x @ x if x.ndim == 2 else torch.nn.functional.scaled_dot_product_attention(x, x, x)
        y.float().sum().backward()
        torch.cuda.synchronize()
        if not (y.isfinite().all() and x.grad.isfinite().all()):
            raise RuntimeError("Nonfinite CUDA result")

    a, b, c = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [256, 256]) for n in "abc"]
    graph = helper.make_graph([helper.make_node("MatMul", ["a", "b"], ["c"])],
                              "gate", [a, b], [c])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    with tempfile.TemporaryDirectory() as tmp:
        opts = ort.SessionOptions()
        opts.enable_profiling = True
        opts.profile_file_prefix = str(Path(tmp) / "ort")
        cuda = "CUDAExecutionProvider"
        session = ort.InferenceSession(model.SerializeToString(), opts,
                                       providers=[cuda, "CPUExecutionProvider"])
        session.disable_fallback()
        eye = np.eye(256, dtype=np.float32)
        np.testing.assert_array_equal(session.run(None, {"a": eye, "b": eye})[0], eye)
        events = json.loads(Path(session.end_profiling()).read_text(encoding="utf8"))
        providers = {e["args"]["provider"] for e in events
                     if e.get("args", {}).get("op_name") == "MatMul" and "provider" in e["args"]}
        if cuda not in session.get_providers() or providers != {cuda}:
            raise RuntimeError(f"ORT MatMul provider mismatch {providers}")
    return dict(name=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                bf16=True, torch=torch.__version__, cuda=torch.version.cuda,
                arch=torch.cuda.get_arch_list(), total_mib=total/MIB, free_mib=free/MIB,
                gemm_sdpa_backward=True, matmul=list(providers),
                packages={p: version(p) for p in ("onnxruntime-gpu", "transformers", "peft",
                                                   "torchvision", "accelerate", "onnx")})


def memory(torch):
    return dict(max_memory_allocated_mib=torch.cuda.max_memory_allocated()/MIB,
                max_memory_reserved_mib=torch.cuda.max_memory_reserved()/MIB)


def inputs(processor, frames, args, k, index, video=False, batch=1):
    images = [frames[i % len(frames)].resize((args.width, args.height))
              for i in range(index-k+1, index+1)]
    kind = "video" if video else "image"
    prefix = f"<|vision_start|><|{kind}_pad|><|vision_end|>" * (1 if video else k)
    media = {"videos": [images], "do_sample_frames": False} if video else {"images": images*batch}
    if hasattr(processor, "image_seq_len"):
        prefix = "<video>" if video else "<image>" * k
        if video:
            import numpy as np
            media["videos"] = [[np.stack(images)]]
    return processor(text=[prefix + "Walk to Elderbug."]*batch, return_tensors="pt", **media)


def inference(torch, args, model, head, processor, frames, k, mode):
    video = mode == "video"
    cached = mode == "cached"
    smol = model.config.model_type == "smolvlm"
    grid_key = "video_grid_thw" if video else "image_grid_thw"
    pixels = "pixel_values_videos" if video and not smol else "pixel_values"
    token = model.config.video_token_id if video and not smol else model.config.image_token_id
    history = deque(maxlen=k)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
    rows = []
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for i in range(args.warmup + args.iters):
        start = perf_counter()
        # Fixed resolution and prompt keep placeholder positions identical.
        if cached and history:
            current = inputs(processor, frames, args, 1, i)
        else:
            current = data = inputs(processor, frames, args, k, i, video)
        patches = current[pixels]
        cpu = (perf_counter()-start)*1000
        events[0].record()
        if smol:
            mask = current.pixel_attention_mask.cuda()
        else:
            grid = data[grid_key].cuda()
        ids = data.input_ids.cuda()
        x = patches.to("cuda", torch.bfloat16)
        events[1].record()
        if smol:
            features = model.get_image_features(x, mask).flatten(0, 1)
        else:
            features = model.visual(x, grid_thw=grid[-1:] if cached and history else grid)
        if cached:
            history.extend(features.chunk(1 if history else k))
            features = torch.cat(tuple(history))
        events[2].record()
        embeds = model.get_input_embeddings()(ids)
        embeds = embeds.masked_scatter((ids == token).unsqueeze(-1), features)
        if smol:
            hidden = model.text_model(inputs_embeds=embeds, use_cache=False).last_hidden_state
        else:
            pos, _ = model.get_rope_index(ids, **{grid_key: grid},
                                          second_per_grid_ts=data.get("second_per_grid_ts"))
            hidden = model.language_model(inputs_embeds=embeds, position_ids=pos,
                                          use_cache=False).last_hidden_state
        events[3].record()
        logits = head(hidden[:, -1])
        events[4].record()
        output = logits.cpu()
        events[5].record()
        torch.cuda.synchronize()
        total = (perf_counter()-start)*1000
        if i >= args.warmup:
            rows.append(dict(preprocess_ms=cpu, total_ms=total,
                             **{s: events[j].elapsed_time(events[j+1]) for j,s in enumerate(STAGES)}))
    count = int((data.input_ids == token).sum())
    if count != features.shape[0] or not output.isfinite().all():
        raise RuntimeError("Invalid features or logits")
    geometry = {"pixel_shape": list(data.pixel_values.shape)} if smol else {grid_key: grid.tolist()}
    return dict(k=k, mode=mode, visual_tokens=count, **geometry,
                hz=1000/statistics.mean(r["total_ms"] for r in rows),
                stale_fraction=sum(r["total_ms"]+33 > 250 for r in rows)/len(rows),
                **memory(torch), **{s: percentiles(r[s] for r in rows) for s in rows[0]})


def benchmark(torch, args, save):
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText

    torch.manual_seed(42)
    torch.set_num_threads(4)
    frames = [Image.open(p).convert("RGB") for p in sorted(Path("replays/hollow_knight_elderbug").glob("*.png"))]
    if not frames:
        raise SystemExit("Replay PNGs missing")
    processor = AutoProcessor.from_pretrained(args.model, use_fast=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").model
    if model.config.model_type == "smolvlm":
        processor.image_processor.do_image_splitting = False
        if args.bench_lora:
            raise SystemExit("LoRA probe requires Qwen2.5-VL")
    size = model.config.text_config.hidden_size
    nn = torch.nn
    head = nn.Sequential(nn.LayerNorm(size), nn.Linear(size, 256), nn.GELU(),
                         nn.Linear(256, 4*9)).to("cuda", torch.bfloat16)
    if args.bench_lora:
        train(torch, args, model, head, processor, frames, save)
        return
    with torch.inference_mode():
        for mode in ("full", "cached", "video"):
            for k in (1, 2, 4):
                if mode == "cached" and k == 1:
                    continue
                save(inference(torch, args, model, head, processor, frames, k, mode))


def train_case(torch, args, model, head, batch, checkpoint, frozen, data):
    model.visual.requires_grad_(not frozen)
    if checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-5, fused=True)
    labels = torch.randint(2, (batch, 36), device="cuda").float()
    times = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(2 + args.steps):
        torch.cuda.synchronize()
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        hidden = model(**data, use_cache=False).last_hidden_state
        loss = torch.nn.functional.binary_cross_entropy_with_logits(head(hidden[:, -1]).float(), labels)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        elapsed = (perf_counter() - start)*1000
        if not loss.isfinite():
            raise RuntimeError("Nonfinite training loss")
        if i >= 2:
            times.append(elapsed)
    if not any(p.grad is not None for n,p in model.named_parameters() if "lora_B" in n):
        raise RuntimeError("Missing LoRA gradients")
    ms = statistics.mean(times)
    return dict(fits=True, ms_per_step=ms, **memory(torch), loss=loss.item(),
                hours_per_epoch=[ms*n/batch/3600000 for n in (30000, 60000)])


def train(torch, args, model, head, processor, frames, save):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(r=16, lora_alpha=32, target_modules=(
        r"language_model\.layers\.\d+\.(self_attn|mlp)\.(q|k|v|o|gate|up|down)_proj"))
    model = get_peft_model(model, config, autocast_adapter_dtype=False).train()
    # Restore identical starting parameters, including the full ViT, between trials.
    params = [p for p in model.parameters() if p.requires_grad]
    params += list(model.visual.parameters()) + list(head.parameters())
    initial = [p.detach().cpu() for p in params]
    for frozen in (True, False):
        for checkpoint in (False, True):
            for batch in (1, 2, 4):
                model.zero_grad(set_to_none=True)
                head.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                with torch.no_grad():
                    for p, value in zip(params, initial):
                        p.copy_(value)
                data = inputs(processor, frames, args, 2, 1, batch=batch).to("cuda")
                data["pixel_values"] = data.pixel_values.bfloat16()
                try:
                    result = train_case(torch, args, model, head, batch, checkpoint, frozen, data)
                except torch.cuda.OutOfMemoryError:
                    result = dict(fits=False, **memory(torch))
                save(dict(batch=batch, checkpoint=checkpoint, frozen=frozen, **result))



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("probe-gpu", "bench-vlm", "bench-lora"):
        modes.add_argument("--"+mode, action="store_true")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--output", type=Path, required=True)
    for option, default in dict(width=448, height=252, warmup=100, iters=1000, steps=10).items():
        parser.add_argument("--"+option, type=int, default=default)
    args = parser.parse_args(argv)
    if min(args.width, args.height, args.warmup, args.iters, args.steps) < 1:
        parser.error("dimensions and counts must be positive")
    torch = require_torch()
    results = []
    report = dict(options=vars(args) | {"output": str(args.output)}, results=results)

    def save(result):
        print(result, flush=True)
        results.append(result)
        if result.get("mode") == "cached":
            full = next(r for r in results if r["mode"] == "full" and r["k"] == result["k"])
            result["gate"] = verdict(full["total_ms"]["p95"], result["total_ms"]["p95"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report_json(report), encoding="utf8")

    if args.probe_gpu:
        save(probe(torch))
    else:
        benchmark(torch, args, save)


if __name__ == "__main__":
    main()


