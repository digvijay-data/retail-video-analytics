"""Stored boxes back into frames, so rules can be tested without running the detector again."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load(path: str | Path):
    """Yields (seconds, boxes) for every analysed frame of a clip."""
    data = np.load(path)
    boxes, times = data["boxes"].astype(np.float32), data["times"]
    starts = np.searchsorted(boxes[:, 0], np.arange(len(times) + 1))
    for i, t in enumerate(times):
        rows = boxes[starts[i] : starts[i + 1], 1:].copy()
        rows[:, :4] /= 10000
        rows[:, 4] /= 1000
        yield float(t), rows
