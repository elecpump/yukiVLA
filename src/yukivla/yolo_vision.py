"""Batch-one YOLO11 detection, with normalized client-space xyxy boxes."""

import cv2
import numpy as np

from .contracts import PerceptionStatus
from .contracts_v2 import DetectedEntity, SceneObservation

CLASSES = (
    "knight",
    "elderbug",
    "bench",
    "mapshop_door",
    "listen",
    "rest",
    "inspect",
    "dialogue_flourish",
    "elderbug_nameplate",
    "knight_seated",
    "mapshop_notice",
)


def letterbox(image):
    h, w = image.shape[:2]
    scale = 640 / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (640 - nw) // 2, (640 - nh) // 2
    canvas = np.full((640, 640, 3), 114, np.uint8)
    canvas[y : y + nh, x : x + nw] = cv2.resize(image, (nw, nh))
    tensor = np.ascontiguousarray(
        canvas[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32
    )
    tensor *= 1 / 255
    return tensor[None], (x, y, nw, nh)


def decode(output, transform, confidence=0.25, iou=0.45):
    if output.ndim != 3 or output.shape[:2] != (1, 4 + len(CLASSES)):
        raise ValueError("expected YOLO11 [1,15,N]")
    rows = output[0].T
    rows = rows[rows[:, 4:].max(axis=1) >= confidence]
    labels = rows[:, 4:].argmax(axis=1)
    x, y, w, h = transform
    result = []
    for idx in np.unique(labels):
        group = rows[labels == idx]
        scores = np.clip(group[:, 4 + idx], 0.0, 1.0)
        boxes = group[:, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        for j in cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.0, iou):
            a, b, dw, dh = boxes[j]
            left, top, right, bottom = np.clip(
                [(a - x) / w, (b - y) / h, (a + dw - x) / w, (b + dh - y) / h], 0, 1
            ).tolist()
            if left < right and top < bottom:
                result.append(
                    DetectedEntity(
                        CLASSES[idx],
                        (left + right) / 2,
                        (top + bottom) / 2,
                        (left, top, right, bottom),
                        float(scores[j]),
                    )
                )
    return result


class YoloOnnxPerceptor:
    def __init__(self, model_path=None, *, session=None, confidence=0.25, iou=0.45):
        if session is None:
            import onnxruntime as ort

            session = ort.InferenceSession(
                str(model_path),
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
        self.session = session
        self.provider = (
            session.get_providers()[0]
            if hasattr(session, "get_providers")
            else "injected"
        )
        self.confidence = confidence
        self.iou = iou

    def __call__(self, frame):
        provenance = frame.frame_id, frame.captured_at_ms, frame.source
        meta = {"provider": self.provider}
        if sum(cv2.mean(frame.image)[:3]) < 3:
            return SceneObservation(
                *provenance,
                PerceptionStatus.FAILED,
                "BLACK_FRAME",
                (),
                False,
                (),
                {},
                meta,
            )
        tensor, transform = letterbox(frame.image)
        session = self.session
        out = (
            session(tensor)
            if callable(session)
            else session.run(None, {session.get_inputs()[0].name: tensor})
        )
        if isinstance(out, (list, tuple)):
            out = out[0]
        detections = decode(out, transform, self.confidence, self.iou)
        meta["detections"] = [d.to_dict() for d in detections]
        best = {d.label: d for d in sorted(detections, key=lambda d: d.confidence)}
        if "knight_seated" in best:
            from dataclasses import replace

            best["knight"] = replace(best["knight_seated"], label="knight")
        entities = tuple(best[k] for k in CLASSES[:4] if k in best)
        prompts = tuple(k for k in CLASSES[4:7] if k in best)
        signals = {k: k in best for k in CLASSES[7:]}
        return SceneObservation(
            *provenance,
            PerceptionStatus.OK,
            None,
            entities,
            bool(prompts),
            prompts,
            signals,
            meta,
        )
