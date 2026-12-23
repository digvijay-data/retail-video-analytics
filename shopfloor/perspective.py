"""How tall a standing person looks at each height in the picture.

A box whose feet are hidden behind a chair or another shopper ends too high, so
its lower edge seems to stand further away than the person does. Knowing the
usual height at each spot tells which boxes are cut short. It is learned from
the camera's own detections; nobody has to measure the shop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Perspective:
    slope: float
    offset: float

    def height(self, foot_y: float) -> float:
        return self.slope * foot_y + self.offset

    def is_cut_short(self, box, tolerance: float) -> bool:
        return (box[3] - box[1]) < tolerance * self.height(float(box[3]))

    def foot_from_head(self, top_y: float) -> float:
        return (top_y + self.offset) / (1 - self.slope)

    @classmethod
    def fit(cls, boxes: np.ndarray) -> Perspective | None:
        """From rows of x1, y1, x2, y2, score. None if there is too little to learn from."""
        ok = (boxes[:, 4] > 0.6) & (boxes[:, 3] < 0.985) & (boxes[:, 1] > 0.01)
        ok &= (boxes[:, 0] > 0.02) & (boxes[:, 2] < 0.98)
        foot, height = boxes[ok, 3], boxes[ok, 3] - boxes[ok, 1]
        x, y, w = [], [], []
        for lo in np.arange(0, 1, 0.05):
            m = (foot >= lo) & (foot < lo + 0.05)
            if m.sum() >= 50:
                x.append(foot[m].mean())
                y.append(np.quantile(height[m], 0.8))  # most boxes are partly hidden, the tall ones are whole
                w.append(m.sum() ** 0.5)
        if len(x) < 4:
            return None
        slope, offset = np.polyfit(x, y, 1, w=np.array(w))
        return cls(round(float(slope), 4), round(float(offset), 4)) if 0 < slope < 0.95 else None
