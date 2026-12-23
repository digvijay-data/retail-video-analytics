"""Turns tracks into the numbers a shop asks for: visits, queue length, waits."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .geometry import in_polygon, line_position
from .perspective import Perspective


@dataclass
class Crossing:
    camera: str
    line: str
    direction: str  # "in" or "out"
    at: float


@dataclass
class DoorCounter:
    """Counts people whose feet pass a line drawn on the door sill.

    `inside` is a point on the shop side. A person has to be seen clearly on one
    side and then clearly on the other, so someone standing on the sill, or
    walking past the door, is not counted. If the lower body is hidden, the
    position comes from the head and has to be further from the line to count.
    A crossing that is taken back within `settle` seconds never happened, and
    neither did one by someone whose head stayed where it was: that is a person
    standing near the door while others walk in front of their feet.

    Doorways are often the brightest spot in the picture and people vanish into
    them. So someone last seen on the sill, coming from inside, has left, and
    someone first seen on it was outside.
    """

    name: str
    a: tuple[float, float]
    b: tuple[float, float]
    inside: tuple[float, float]
    margin: float = 0.009
    reach: float = 0.15
    perspective: Perspective | None = None
    whole: float = 0.9
    head_margin: float = 0.1
    settle: float = 2.0
    walked: float = 0.25  # of the person's height
    recall: float = 4.0  # seconds
    aspect: float = 16 / 9
    sill: bool = True
    _side: dict[int, int] = field(default_factory=dict)
    _pending: dict[int, tuple[int, float]] = field(default_factory=dict)
    _seen: dict[int, float] = field(default_factory=dict)
    _on_sill: dict[int, bool] = field(default_factory=dict)
    _heads: dict[int, deque] = field(default_factory=dict)

    def __post_init__(self):
        self._sign = 1 if line_position(*self.inside, self.a, self.b)[0] > 0 else -1

    def update(self, tracks, now: float, camera: str = "") -> list[Crossing]:
        for t in tracks:
            self._seen[t.id] = now
            heads = self._heads.setdefault(t.id, deque())
            heads.append((now, t.foot[0] * self.aspect, float(t.box[1]), float(t.box[3] - t.box[1])))
            while now - heads[0][0] > self.recall + self.settle:
                heads.popleft()
            foot, margin = t.foot, self.margin
            hidden = self.perspective and self.perspective.is_cut_short(t.box, self.whole)
            if hidden:
                foot = foot[0], self.perspective.foot_from_head(float(t.box[1]))
                margin = self.head_margin
            dist, along = line_position(*foot, self.a, self.b)
            on_sill = self.sill and not hidden and abs(dist) < margin and 0 <= along <= 1
            self._on_sill[t.id] = on_sill
            if on_sill:
                self._side.setdefault(t.id, -1)
            if abs(dist) < margin or not -self.reach <= along <= 1 + self.reach:
                continue
            side = 1 if dist * self._sign > 0 else -1
            if self._side.setdefault(t.id, side) == side:
                self._pending.pop(t.id, None)
            else:
                self._pending.setdefault(t.id, (side, now))
        events = []
        for tid, (side, at) in list(self._pending.items()):
            if now - at >= self.settle:
                self._side[tid] = side
                del self._pending[tid]
                if self._has_walked(tid):
                    events.append(Crossing(camera, self.name, "in" if side > 0 else "out", at))
        for tid, last in self._seen.items():
            if self._on_sill[tid] and now - last >= self.settle:
                self._on_sill[tid] = False
                if self._side.get(tid) == 1 and tid not in self._pending and self._has_walked(tid):
                    self._side[tid] = -1
                    events.append(Crossing(camera, self.name, "out", last))
        for tid in [i for i, last in self._seen.items() if now - last > 60]:
            del self._seen[tid], self._heads[tid], self._on_sill[tid]
            self._side.pop(tid, None)
        return events

    def _has_walked(self, tid: int) -> bool:
        _, x, y, height = zip(*self._heads[tid])
        distance = max(max(x) - min(x), max(y) - min(y))
        return distance >= self.walked * sorted(height)[len(height) // 2]


@dataclass
class Visit:
    entered: float
    last: float


@dataclass
class ZoneMonitor:
    """People standing in an area: how many now, and how long each one stays."""

    name: str
    polygon: list[tuple[float, float]]
    smooth_seconds: float = 3.0
    forget_seconds: float = 2.0
    _visits: dict[int, Visit] = field(default_factory=dict)
    _recent: deque = field(default_factory=deque)

    def update(self, tracks, now: float) -> tuple[int, list[float]]:
        """Returns the smoothed head count and the stays (seconds) that just ended."""
        inside = [t for t in tracks if in_polygon(t.foot[0], min(t.foot[1], 0.997), self.polygon)]
        for t in inside:
            v = self._visits.setdefault(t.id, Visit(now, now))
            v.last = now
        ended = []
        for tid, v in list(self._visits.items()):
            if now - v.last > self.forget_seconds:
                ended.append(v.last - v.entered)
                del self._visits[tid]
        self._recent.append((now, len(inside)))
        while now - self._recent[0][0] > self.smooth_seconds:
            self._recent.popleft()
        counts = sorted(c for _, c in self._recent)
        return counts[len(counts) // 2], ended

    def waiting(self, now: float) -> list[float]:
        """How long each person now in the area has been there."""
        return [now - v.entered for v in self._visits.values()]
