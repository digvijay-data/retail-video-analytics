"""Follows people from frame to frame by position only.

The idea is ByteTrack's: match confident boxes first, then use the weak ones to
keep a track alive while someone is half hidden. Track numbers live in memory,
start again at 1 on every run and say nothing about who a person is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import iou_matrix


@dataclass
class Track:
    id: int
    box: np.ndarray
    score: float
    born: float
    seen: float
    hits: int = 1
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))

    @property
    def foot(self) -> tuple[float, float]:
        return float(self.box[0] + self.box[2]) / 2, float(self.box[3])

    def predict(self, now: float) -> np.ndarray:
        # Trust the speed for half a second; after that people have usually stopped or turned.
        shift = self.velocity * min(now - self.seen, 0.5)
        return self.box + np.concatenate([shift, shift])

    def update(self, box: np.ndarray, score: float, now: float) -> None:
        dt = max(now - self.seen, 1e-3)
        centre = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])  # noqa: E731
        speed = (centre(box) - centre(self.box)) / dt
        self.velocity = 0.6 * self.velocity + 0.4 * speed
        self.box, self.score, self.seen = box, score, now
        self.hits += 1


class Tracker:
    def __init__(self, high: float = 0.45, low: float = 0.2, max_gap: float = 2.0, min_hits: int = 3):
        self.high, self.low, self.max_gap, self.min_hits = high, low, max_gap, min_hits
        self.tracks: list[Track] = []
        self._next = 1

    def update(self, dets: np.ndarray, now: float) -> list[Track]:
        """Feed the boxes of one frame; returns the tracks visible in it."""
        self.tracks = [t for t in self.tracks if now - t.seen <= self.max_gap]
        strong = dets[dets[:, 4] >= self.high]
        weak = dets[(dets[:, 4] < self.high) & (dets[:, 4] >= self.low)]
        left, spare = self._match(self.tracks, strong, now, self._closeness, 0.15)
        left, _ = self._match(left, weak, now, self._overlap, 0.4)
        for d in spare:
            self.tracks.append(Track(self._next, d[:4].copy(), float(d[4]), now, now))
            self._next += 1
        return [t for t in self.tracks if t.seen == now and t.hits >= self.min_hits]

    @staticmethod
    def _overlap(a, b):
        return iou_matrix(a, b)

    @staticmethod
    def _closeness(a, b):
        """Overlap, or near misses for people who moved a body width between two frames."""
        iou = iou_matrix(a, b)
        size = lambda r: r[:, 2:] - r[:, :2]  # noqa: E731
        ca, cb = (a[:, :2] + a[:, 2:]) / 2, (b[:, :2] + b[:, 2:]) / 2
        off = np.abs(ca[:, None] - cb[None]) / np.maximum(size(a)[:, None], 1e-6)
        ratio = size(b)[None, :, 1] / np.maximum(size(a)[:, None, 1], 1e-6)
        near = (off[..., 0] < 1.0) & (off[..., 1] < 0.35) & (ratio > 0.6) & (ratio < 1.6)
        return np.maximum(iou, np.where(near, 0.3 * (1 - off[..., 0]) + 0.05, 0))

    def _match(self, tracks, dets, now, score, floor):
        if not tracks or not len(dets):
            return list(tracks), list(dets)
        s = score(np.array([t.predict(now) for t in tracks]), dets[:, :4])
        rows, cols = linear_sum_assignment(-s)
        ok = [(r, c) for r, c in zip(rows, cols) if s[r, c] >= floor]
        for r, c in ok:
            tracks[r].update(dets[c, :4].copy(), float(dets[c, 4]), now)
        used_t, used_d = {r for r, _ in ok}, {c for _, c in ok}
        return (
            [t for i, t in enumerate(tracks) if i not in used_t],
            [d for i, d in enumerate(dets) if i not in used_d],
        )
