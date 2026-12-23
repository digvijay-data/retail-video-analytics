"""Plain 2D geometry. Points are fractions of the frame (0-1), so a config
survives a change of camera resolution."""

from __future__ import annotations

import numpy as np


def in_polygon(x: float, y: float, polygon) -> bool:
    inside = False
    j = len(polygon) - 1
    for i, (xi, yi) in enumerate(polygon):
        xj, yj = polygon[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def line_position(x: float, y: float, a, b) -> tuple[float, float]:
    """Signed distance from the line a-b and position along it (0 at a, 1 at b).

    With y pointing down, the distance is positive on the right-hand side when
    you look from a to b.
    """
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = (dx * dx + dy * dy) ** 0.5
    dist = (dx * (y - a[1]) - dy * (x - a[0])) / length
    along = ((x - a[0]) * dx + (y - a[1]) * dy) / (length * length)
    return dist, along


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)
