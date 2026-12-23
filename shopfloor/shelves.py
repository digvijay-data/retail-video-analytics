"""Empty-shelf check. A shelf is a four-cornered area in the picture, cut into a grid."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .detector import MODELS, session

PATCH = 128


class ShelfClassifier:
    def __init__(self, threads: int = 0):
        self.net = session(MODELS / "shelf.onnx", threads)

    def __call__(self, patches: np.ndarray) -> np.ndarray:
        """n x 128 x 128 x 3 BGR patches in, probability of "empty" out."""
        x = patches[..., ::-1].transpose(0, 3, 1, 2).astype(np.float32) / 255
        return self.net.run(None, {"patches": x})[0]


def cut_grid(frame: np.ndarray, corners, rows: int, cols: int) -> np.ndarray:
    """Straighten the shelf (corners: top-left, top-right, bottom-right, bottom-left)
    and cut it into rows x cols patches."""
    h, w = frame.shape[:2]
    src = np.float32([[x * w, y * h] for x, y in corners])
    W, H = cols * PATCH, rows * PATCH
    m = cv2.getPerspectiveTransform(src, np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    flat = cv2.warpPerspective(frame, m, (W, H), flags=cv2.INTER_AREA)
    return flat.reshape(rows, PATCH, cols, PATCH, 3).swapaxes(1, 2).reshape(-1, PATCH, PATCH, 3)


def cell_polygons(corners, rows: int, cols: int) -> np.ndarray:
    """rows*cols x 4 x 2, the cells drawn back into the picture (coordinates 0-1)."""
    m = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [cols, 0], [cols, rows], [0, rows]]), np.float32(corners)
    )
    quads = [
        [[c, r], [c + 1, r], [c + 1, r + 1], [c, r + 1]] for r in range(rows) for c in range(cols)
    ]
    return cv2.perspectiveTransform(np.float32(quads).reshape(1, -1, 2), m).reshape(-1, 4, 2)


@dataclass
class ShelfMonitor:
    """Watches one shelf. A cell counts as empty when most of its recent clear
    views say so; views with a shopper in front are thrown away."""

    name: str
    corners: list[tuple[float, float]]
    rows: int
    cols: int
    views: int = 5
    threshold: float = 0.5
    _seen: list[deque] = field(default_factory=list)

    def __post_init__(self):
        self._seen = [deque(maxlen=self.views) for _ in range(self.rows * self.cols)]
        self._cells = cell_polygons(self.corners, self.rows, self.cols)

    def update(self, frame: np.ndarray, people: np.ndarray, classify) -> np.ndarray:
        """Returns one value per cell: probability of empty, or NaN if not yet seen."""
        p = classify(cut_grid(frame, self.corners, self.rows, self.cols))
        lo, hi = self._cells.min(1), self._cells.max(1)
        for i, value in enumerate(p):
            hidden = any(
                b[0] < hi[i, 0] and b[2] > lo[i, 0] and b[1] < hi[i, 1] and b[3] > lo[i, 1]
                for b in people
            )
            if not hidden:
                self._seen[i].append(float(value))
        return self.state()

    def state(self) -> np.ndarray:
        return np.array([np.median(s) if s else np.nan for s in self._seen])

    def empty_share(self) -> float | None:
        s = self.state()
        return None if np.isnan(s).all() else float((s[~np.isnan(s)] > self.threshold).mean())
