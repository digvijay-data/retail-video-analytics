"""Person detector: D-FINE (Apache-2.0) as an ONNX file, on CPU or GPU.

Only the "person" score leaves the network. There is no face model, no
re-identification model and no embedding of a person anywhere in this project.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODELS = Path(__file__).parent / "models"


def session(path: Path, threads: int = 0) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    available = ort.get_available_providers()
    return ort.InferenceSession(str(path), opts, providers=[p for p in wanted if p in available])


class PersonDetector:
    def __init__(self, model: str | Path = "person_n", min_score: float = 0.15, threads: int = 0):
        path = Path(model)
        if not path.suffix:
            path = MODELS / f"{model}.onnx"
        if not path.exists():
            raise FileNotFoundError(f"model not found: {path}")
        self.net = session(path, threads)
        self.h, self.w = self.net.get_inputs()[0].shape[2:]
        self.min_score = min_score

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """BGR frame in, rows of x1, y1, x2, y2, score out (coordinates 0-1)."""
        small = cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA)
        x = small[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        boxes, scores = self.net.run(None, {"images": x})
        keep = scores[0] >= self.min_score
        cx, cy, w, h = boxes[0][keep].T
        out = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, scores[0][keep]], 1)
        out[:, :4] = out[:, :4].clip(0, 1)
        return suppress(out[np.argsort(-out[:, 4])])


def suppress(dets: np.ndarray, limit: float = 0.8) -> np.ndarray:
    """Drop near-identical boxes. The detector rarely repeats itself, but a
    repeat would count one shopper twice."""
    from .geometry import iou_matrix

    iou = iou_matrix(dets[:, :4], dets[:, :4])
    keep: list[int] = []
    for i in range(len(dets)):
        if all(iou[i, j] < limit for j in keep):
            keep.append(i)
    return dets[keep]
