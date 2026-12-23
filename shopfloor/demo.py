"""Builds the demo day from stored boxes, with the same code that handles a live camera."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .config import Shop
from .pipeline import CameraPipeline
from .replay import load
from .store import Store

ROOT = Path(__file__).resolve().parents[1]


def clip_start(path: Path, tz: str) -> float:
    y, mo, d, h, m, s = map(int, re.match(r"(\d+)-(\d+)-(\d+)\.(\d+)-(\d+)-(\d+)", path.name).groups())
    return datetime(y, mo, d, h, m, s, tzinfo=ZoneInfo(tz)).timestamp()


def fill(shop: Shop, store: Store, folder: Path = ROOT / "eval/detections") -> int:
    pipe, frames, last = None, 0, None
    for clip in sorted(folder.glob("*.npz")):
        start = clip_start(clip, shop.timezone)
        if pipe is None or start - last > 5:  # a gap in the recording ends all tracks
            if pipe:
                pipe.finish()
            pipe = CameraPipeline(shop.cameras[0], shop, store)
        for t, boxes in load(clip):
            last = start + t
            pipe.step(boxes, last)
            frames += 1
    if pipe:
        pipe.finish()
    return frames
