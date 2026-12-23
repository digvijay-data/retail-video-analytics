"""Run the person detector over video clips and store the boxes.

Detection is the slow part. With the boxes on disk the counting rules can be
re-run in seconds, which is what `shopfloor evaluate` does.

    python scripts/cache_detections.py clips/*.mp4 --out eval/detections --jobs 4
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from shopfloor.detector import PersonDetector


def one(job):
    path, out, model, fps = job
    cv2.setNumThreads(1)
    detect = PersonDetector(model, threads=1)
    video = cv2.VideoCapture(str(path))
    step = max(1, round((video.get(cv2.CAP_PROP_FPS) or fps) / fps))
    src = video.get(cv2.CAP_PROP_FPS) or fps
    rows, times, i = [], [], 0
    while video.grab():
        if i % step == 0:
            ok, frame = video.retrieve()
            if not ok:
                break
            d = detect(frame)
            rows.append(np.column_stack([np.full(len(d), len(times)), d]))
            times.append(i / src)
        i += 1
    boxes = np.concatenate(rows)
    q = np.column_stack([boxes[:, 0], (boxes[:, 1:5] * 10000).round(), (boxes[:, 5] * 1000).round()])
    target = Path(out) / f"{Path(path).stem}.npz"
    np.savez_compressed(target, boxes=q.astype(np.uint16), times=np.array(times, np.float32))
    return target.name, len(times)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--out", default="eval/detections")
    ap.add_argument("--model", default="person_n")
    ap.add_argument("--fps", type=float, default=5)
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as pool:
        for done in pool.map(one, [(c, a.out, a.model, a.fps) for c in a.clips]):
            print(*done, flush=True)
