"""Compares the counts with the hand counts in eval/ and writes results/video.json."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import load_shop
from .counters import DoorCounter, ZoneMonitor
from .geometry import in_polygon
from .perspective import Perspective
from .replay import load
from .tracker import Tracker

ROOT = Path(__file__).resolve().parents[1]
DETECTIONS = ROOT / "eval/detections"
TOLERANCE = 3.0  # seconds between the hand count and the system


def clip(day: str, hour: str) -> Path | None:
    return next(iter(DETECTIONS.glob(f"{day}.{hour}-*.npz")), None)


def match(events, truth):
    """One to one, nearest in time, same direction."""
    used, found = set(), 0
    for direction in ("in", "out"):
        for t in truth[direction]:
            near = [
                (abs(e.at - t), i) for i, e in enumerate(events)
                if e.direction == direction and i not in used and abs(e.at - t) <= TOLERANCE
            ]
            if near:
                used.add(min(near)[1])
                found += 1
    return found, len(events) - len(used)


def door_test(camera, labels, plain=False):
    door, view = camera.doors[0], camera.person_height
    total = {"real": 0, "found": 0, "false": 0, "counted_in": 0, "counted_out": 0, "real_in": 0, "real_out": 0}
    for key, truth in labels.items():
        extra = {"perspective": Perspective(view.slope, view.offset)}
        if plain:
            extra = {"settle": 0, "walked": 0, "sill": False}
        counter, tracker, events = DoorCounter(door.name, *door.line, door.inside, **extra), Tracker(), []
        for t, boxes in load(clip(*key.split())):
            events += counter.update(tracker.update(boxes, t), t)
        found, wrong = match(events, truth)
        for d in ("in", "out"):
            total[f"real_{d}"] += len(truth[d])
            total[f"counted_{d}"] += sum(e.direction == d for e in events)
        total["real"] += len(truth["in"]) + len(truth["out"])
        total["found"] += found
        total["false"] += wrong
    return total


def queue_test(camera, labels):
    queue = next(z for z in camera.zones if z.kind == "queue")
    staff = [z.polygon for z in camera.zones if z.kind == "staff"]
    wanted: dict[Path, dict[float, list]] = {}
    for key, value in labels.items():
        day, hour, second = key.split()
        path = clip(day, hour.replace(":", "-"))
        if path:
            wanted.setdefault(path, {})[float(second)] = value
    got, real, staff_ok = [], [], []
    for path, marks in wanted.items():
        tracker, zone, left = Tracker(), ZoneMonitor(queue.name, queue.polygon), dict(marks)
        for t, boxes in load(path):
            tracks = tracker.update(boxes, t)
            count, _ = zone.update(tracks, t)
            for s in [s for s in left if t >= s + zone.smooth_seconds / 2]:  # the median looks back, so read it later
                people, serving = left.pop(s)
                if people is not None:
                    got.append(count)
                    real.append(people)
                if serving is not None:
                    seen = any(in_polygon(k.foot[0], min(k.foot[1], 0.997), p) for k in tracks for p in staff)
                    staff_ok.append(seen == bool(serving))
    got, real = np.array(got), np.array(real)
    off = np.abs(got - real)
    return {
        "frames": len(real),
        "exact": round(float((off == 0).mean()), 3),
        "within_one": round(float((off <= 1).mean()), 3),
        "average_real": round(float(real.mean()), 2), "average_counted": round(float(got.mean()), 2),
        "staff_frames": len(staff_ok), "staff_right": round(float(np.mean(staff_ok)), 3),
    }


def run() -> dict:
    camera = load_shop(ROOT / "configs/demo.yaml").cameras[0]
    door = json.loads((ROOT / "eval/door_labels.json").read_text())
    queue = json.loads((ROOT / "eval/queue_labels.json").read_text())
    same = {k: v for k, v in queue["test"].items() if k.startswith("2018-03-07")}
    other = {k: v for k, v in queue["test"].items() if not k.startswith("2018-03-07")}
    return {
        "door_development": door_test(camera, {**door["tune"], **door["first_test"]}),
        "door_test": door_test(camera, door["test"]),
        "door_test_plain_line": door_test(camera, door["test"], plain=True),
        "queue_same_day": queue_test(camera, same),
        "queue_other_day": queue_test(camera, other),
    }


def main() -> None:
    result = run()
    (ROOT / "results/video.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
