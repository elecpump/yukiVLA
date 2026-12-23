"""Run from repo root with .venv-gpu/Scripts/python docs/blackwell/yolo_ort_bench.py."""

import json
from pathlib import Path
import sys
import time
import torch
from torch import nn
import onnxruntime as ort
import numpy as np

sys.path.extend(["src", ".venv/Lib/site-packages"])
import cv2
from yukivla.contracts import FramePacket, Source
from yukivla.yolo_vision import YoloOnnxPerceptor


class Proxy(nn.Module):
    """Stride 8/16/32 heads. Synthetic decoded priors force nonempty CPU NMS."""

    def __init__(self):
        super().__init__()
        self.stages = nn.ModuleList()
        self.heads = nn.ModuleList()
        cin = 3
        self.flops = 0
        for i, repeats in enumerate([0, 1, 3, 4, 3]):
            c = 16 << i
            side = 320 >> i
            layers = []
            for j in range(repeats + 1):
                layers.extend([nn.Conv2d(cin, c, 3, 1 if j else 2, 1), nn.SiLU()])
                self.flops += 2 * side**2 * cin * c * 9
                cin = c
            self.stages.append(nn.Sequential(*layers))
            if i >= 2:
                self.heads.append(nn.Conv2d(c, 15, 1))
                self.flops += 2 * side**2 * c * 15
        prior = torch.zeros(1, 15, 8400)
        for j in range(44):
            prior[0, :4, j] = torch.tensor([100 + 40 * (j % 11) + j // 11, 320, 60, 80])
            prior[0, 4 + j % 11, j] = 0.8
        self.register_buffer("prior", prior)

    def forward(self, x):
        heads = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i >= 2:
                heads.append(self.heads[i - 2](x).flatten(2))
        return torch.cat(heads, 2).sigmoid() * 0.1 + self.prior


torch.manual_seed(42)
model = Proxy().eval()
path = Path(".blackwell/yolo_proxy.onnx")
path.parent.mkdir(exist_ok=True)
torch.onnx.export(
    model, torch.zeros(1, 3, 640, 640), str(path), dynamo=False, opset_version=17
)
perceive = YoloOnnxPerceptor(path)
assert perceive.provider == "CUDAExecutionProvider"
frame = FramePacket(
    1, 0, Source.REPLAY, cv2.imread("replays/hollow_knight_dirtmouth/bench_prompt.png")
)
times = []
for i in range(350):
    start = time.perf_counter_ns()
    obs = perceive(frame)
    if i >= 50:
        times.append((time.perf_counter_ns() - start) / 1e6)
assert len(obs.meta["detections"]) == 11
report = dict(
    gpu=torch.cuda.get_device_name(),
    provider=perceive.provider,
    ort=ort.__version__,
    model="synthetic Conv/SiLU proxy, untrained",
    conv_gflops=model.flops / 1e9,
    input=[1, 3, 640, 640],
    output=[1, 15, 8400],
    frame_shape=list(frame.image.shape),
    nms_candidates=44,
    retained=11,
    warmup=50,
    iterations=len(times),
    scope="BGR frame to SceneObservation including preprocess, ORT, NMS",
    p50_ms=float(np.median(times)),
    p95_ms=float(np.percentile(times, 95)),
    p99_ms=float(np.percentile(times, 99)),
)
print(report)
Path(__file__).with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
