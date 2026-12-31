"""Command line: shopfloor demo | serve | run | calibrate | evaluate."""

from __future__ import annotations

import argparse
import logging
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np


def _workers(shop, store, preview, start=None):
    from .detector import PersonDetector
    from .pipeline import CameraPipeline, CameraWorker
    from .shelves import ShelfClassifier

    classify = ShelfClassifier(1) if any(c.shelves for c in shop.cameras) else None
    # One model per camera: ONNX Runtime sessions are cheap and never wait for each other.
    return [
        CameraWorker(CameraPipeline(c, shop, store, classify), PersonDetector(shop.model), start, preview)
        for c in shop.cameras
    ]


def _open(path):
    from .config import load_shop
    from .store import Store

    shop = load_shop(path)
    Path(shop.database).parent.mkdir(parents=True, exist_ok=True)
    return shop, Store(shop.database)


def serve(a):
    import uvicorn

    from .api import create_app

    shop, store = _open(a.config)
    store.close_left_open()
    workers = _workers(shop, store, preview=True)
    for w in workers:
        w.start()

    def tidy():
        while True:
            store.forget_before(time.time() - shop.keep_days * 86400)
            time.sleep(6 * 3600)

    threading.Thread(target=tidy, daemon=True).start()
    try:
        uvicorn.run(create_app(shop, store, workers), host=a.host, port=a.port, log_level="warning")
    finally:
        for w in workers:
            w.stop_flag.set()
        for w in workers:
            w.join(5)


def demo(a):
    import uvicorn

    from .api import create_app
    from .config import load_shop
    from .demo import ROOT, fill
    from .store import Store

    shop = load_shop(ROOT / "configs/demo.yaml")
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "demo.db")
        n = fill(shop, store)
        print(f"Replayed {n:,} analysed frames. Open http://localhost:{a.port}")
        uvicorn.run(create_app(shop, store, demo=ROOT / "demo"), host=a.host, port=a.port, log_level="warning")


def run(a):
    from .report import day_report

    shop, store = _open(a.config)
    tz = ZoneInfo(shop.timezone)
    start = datetime.fromisoformat(a.start).replace(tzinfo=tz).timestamp() if a.start else time.time()
    live = [c.name for c in shop.cameras if "://" in c.source]
    if live:
        raise SystemExit(f"'run' is for video files; use 'serve' for live cameras ({', '.join(live)})")
    workers = _workers(shop, store, preview=False, start=start)
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    if any(w.status == "error" for w in workers):
        raise SystemExit(1)
    r = day_report(store, datetime.fromtimestamp(start, tz).date(), shop.timezone)
    print(f"In {r['in']}, out {r['out']}")
    for name, z in r["zones"].items():
        print(f"{name}: average {z['mean']}, most {z['peak']}, nobody serving for {z['unattended_minutes']} min")
    for s in store.rows("select shelf, empty_share from shelves"):
        print(f"{s['shelf']}: {s['empty_share']:.0%} empty")
    for x in r["alerts"]:
        print("alert:", x["message"])


def calibrate(a):
    import cv2

    from .detector import PersonDetector
    from .perspective import Perspective

    detect, video, boxes = PersonDetector(a.model), cv2.VideoCapture(a.source), []
    if not video.isOpened():
        raise SystemExit(f"cannot open {a.source}")
    fps = video.get(cv2.CAP_PROP_FPS) or 25
    end, i = a.minutes * 60 * fps, 0
    while i < end and video.grab():
        if i % max(1, round(fps)) == 0:
            ok, frame = video.retrieve()
            if ok:
                boxes.append(detect(frame))
        i += 1
    view = Perspective.fit(np.concatenate(boxes)) if boxes else None
    if view is None:
        raise SystemExit("Not enough people seen at different distances. Try a busier or longer stretch.")
    print(f"person_height: {{slope: {view.slope}, offset: {view.offset}}}")


def evaluate(a):
    from .evaluate import main

    main()


def main():
    ap = argparse.ArgumentParser(prog="shopfloor", description=__doc__)
    sub = ap.add_subparsers(required=True)

    def web(p, fn):
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", type=int, default=8000)
        p.set_defaults(fn=fn)

    web(sub.add_parser("demo", help="dashboard with a real recorded day, no camera needed"), demo)
    p = sub.add_parser("serve", help="analyse the cameras and show the dashboard")
    p.add_argument("config")
    web(p, serve)
    p = sub.add_parser("run", help="analyse video files once and print the result")
    p.add_argument("config")
    p.add_argument("--start", help="when the recording began, e.g. 2026-12-23T10:00")
    p.set_defaults(fn=run)
    p = sub.add_parser("calibrate", help="learn how tall people look from this camera")
    p.add_argument("source")
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--model", default="person_n")
    p.set_defaults(fn=calibrate)
    sub.add_parser("evaluate", help="repeat the accuracy test").set_defaults(fn=evaluate)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    a.fn(a)


if __name__ == "__main__":
    main()
