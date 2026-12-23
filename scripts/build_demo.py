"""Builds demo/replay.json: where people stood, frame by frame, for five minutes of the demo day.

    python scripts/build_demo.py 2018-03-07.17-20
"""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from shopfloor.config import load_shop
from shopfloor.counters import DoorCounter, ZoneMonitor
from shopfloor.demo import clip_start
from shopfloor.geometry import in_polygon
from shopfloor.perspective import Perspective
from shopfloor.replay import load
from shopfloor.tracker import Tracker

ROOT = Path(__file__).resolve().parents[1]
cam = load_shop(ROOT / "configs/demo.yaml").cameras[0]
path = next((ROOT / "eval/detections").glob(sys.argv[1] + "*.npz"))
queue = next(z for z in cam.zones if z.kind == "queue")
staff = next(z for z in cam.zones if z.kind == "staff")
door = DoorCounter("d", *cam.doors[0].line, cam.doors[0].inside,
                   perspective=Perspective(cam.person_height.slope, cam.person_height.offset))
zone, tracker, frames, n = ZoneMonitor(queue.name, queue.polygon), Tracker(), [], {"in": 0, "out": 0}
begin = clip_start(path, "UTC")
for t, boxes in load(path):
    tracks = tracker.update(boxes, t)
    for c in door.update(tracks, t):
        n[c.direction] += 1
    count, _ = zone.update(tracks, t)
    people = []
    for k in sorted(tracks, key=lambda k: k.box[3]):
        foot = k.foot[0], min(k.foot[1], 0.997)
        where = 1 if in_polygon(*foot, queue.polygon) else 2 if in_polygon(*foot, staff.polygon) else 0
        people.append([*(round(float(v) * 1000) for v in k.box), where])
    clock = datetime.fromtimestamp(begin + t, UTC).strftime("%H:%M:%S")
    frames.append({"time": clock, "queue": count, **n, "people": people})
(ROOT / "demo/replay.json").write_text(json.dumps({"fps": 5, "frames": frames}, separators=(",", ":")))
print(len(frames), n)
