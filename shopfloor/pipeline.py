"""One camera, from frames to stored numbers."""

from __future__ import annotations

import logging
import threading
import time

import cv2
import numpy as np

from .alerts import Alarm
from .config import Camera, Shop
from .counters import DoorCounter, ZoneMonitor
from .geometry import in_polygon
from .perspective import Perspective
from .shelves import ShelfMonitor
from .store import Store
from .tracker import Tracker

log = logging.getLogger(__name__)
SHELF_EVERY = 10.0
BLIND_AFTER = 60.0  # seconds without a picture after which an open alert is no longer known to be true


class CameraPipeline:
    """Feed it boxes (and the frame, if there are shelves to look at) with a timestamp."""

    def __init__(self, camera: Camera, shop: Shop, store: Store, classify=None):
        self.camera, self.shop, self.store, self.classify = camera, shop, store, classify
        height = camera.person_height
        view = Perspective(height.slope, height.offset) if height else None
        self.tracker = Tracker()
        self.doors = [DoorCounter(d.name, *d.line, d.inside, perspective=view) for d in camera.doors]
        self.zones = [(ZoneMonitor(z.name, z.polygon), z.kind) for z in camera.zones if z.kind != "staff"]
        self.staff = [z.polygon for z in camera.zones if z.kind == "staff"]
        self.shelves = [ShelfMonitor(s.name, list(s.corners), s.rows, s.cols) for s in camera.shelves]
        a = shop.alerts
        alarm = lambda place, kind, after: Alarm(store, camera.name, place, kind, after, a.webhook)  # noqa: E731
        self.alarms = {}
        for z, kind in self.zones:
            if kind == "queue":
                self.alarms[z.name, "long"] = alarm(z.name, "queue_long", a.queue_seconds)
                self.alarms[z.name, "alone"] = alarm(z.name, "unattended", a.unattended_seconds)
        for s in self.shelves:
            self.alarms[s.name, "shelf"] = alarm(s.name, "shelf_empty", a.shelf_seconds)
        self._minute: dict[str, list] = {}
        self._minute_no: int | None = None
        self._last: float | None = None
        self._next_shelf = 0.0
        self.live: dict = {}

    def step(self, boxes: np.ndarray, now: float, frame: np.ndarray | None = None) -> None:
        gap = 0.0 if self._last is None else min(max(now - self._last, 0), 2.0)
        self._last = now
        tracks = self.tracker.update(boxes, now)
        for door in self.doors:
            for c in door.update(tracks, now):
                self.store.crossing(c.at, self.camera.name, c.line, c.direction)
        staffed = any(
            in_polygon(t.foot[0], min(t.foot[1], 0.997), p) for t in tracks for p in self.staff
        )
        if self._minute_no != int(now // 60):
            self.flush()
            self._minute_no = int(now // 60)
        live = {}
        for zone, kind in self.zones:
            count, ended = zone.update(tracks, now)
            for s in ended:
                if s >= 2:
                    self.store.stay(now, self.camera.name, zone.name, s)
            alone = bool(kind == "queue" and self.staff and count and not staffed)
            m = self._minute.setdefault(zone.name, [kind, 0.0, 0, 0.0, 0.0])
            m[1] += count * gap
            m[2] = max(m[2], count)
            m[3] += gap
            m[4] += gap * alone
            if kind == "queue":
                a = self.shop.alerts
                self.alarms[zone.name, "long"].update(
                    count >= a.queue_length, now, f"{zone.name}: {count} people are waiting"
                )
                self.alarms[zone.name, "alone"].update(
                    alone, now, f"{zone.name}: customers are waiting and nobody is serving"
                )
            live[zone.name] = {"kind": kind, "count": count, "unattended": alone}
        if frame is not None and self.shelves and now >= self._next_shelf:
            self._next_shelf = now + SHELF_EVERY
            self._look_at_shelves(frame, boxes[boxes[:, 4] > 0.3], now)
        self.live = {"ts": now, "zones": live, "people": len(tracks)}

    def _look_at_shelves(self, frame, people, now):
        for s in self.shelves:
            state = s.update(frame, people, self.classify)
            share = s.empty_share()
            if share is None:
                continue
            cells = [None if np.isnan(v) else round(float(v), 2) for v in state]
            self.store.shelf(now, self.camera.name, s.name, s.rows, s.cols, round(share, 3), cells)
            self.alarms[s.name, "shelf"].update(
                share >= self.shop.alerts.shelf_empty_share, now, f"{s.name}: {share:.0%} of the shelf is empty"
            )

    def flush(self) -> None:
        for zone, (kind, total, peak, seconds, alone) in self._minute.items():
            if seconds > 0:
                self.store.occupancy(
                    self._minute_no, self.camera.name, zone, kind, total / seconds, peak, seconds, alone
                )
        self._minute = {}

    def blind(self, now: float) -> None:
        """No picture. Alerts end when the camera last saw them, and must be earned again afterwards."""
        if self._last is not None and now - self._last >= BLIND_AFTER:
            self.finish()

    def finish(self) -> None:
        self.flush()
        for alarm in self.alarms.values():
            alarm.close(self._last or 0)


def hide_people(frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """A small copy of the frame with every person turned into coarse blocks."""
    h, w = frame.shape[:2]
    out = cv2.resize(frame, (960, round(960 * h / w)), interpolation=cv2.INTER_AREA)
    H, W = out.shape[:2]
    blocks = cv2.resize(out, (W // 24, H // 24), interpolation=cv2.INTER_AREA)
    coarse = cv2.resize(blocks, (W, H), interpolation=cv2.INTER_NEAREST)
    for x1, y1, x2, y2, _ in boxes:
        a, b, c, d = int(x1 * W) - 6, int(y1 * H) - 6, int(x2 * W) + 6, int(y2 * H) + 6
        a, b = max(a, 0), max(b, 0)
        out[b:d, a:c] = coarse[b:d, a:c]
    return out


class CameraWorker(threading.Thread):
    """Reads one camera or video file. A live stream that drops is opened again."""

    def __init__(self, pipeline: CameraPipeline, detector, start: float | None = None, preview: bool = True):
        super().__init__(daemon=True, name=pipeline.camera.name)
        self.pipeline, self.detector, self.start_time, self.preview = pipeline, detector, start, preview
        self.stop_flag = threading.Event()
        self.jpeg: bytes | None = None
        self.status = "starting"
        self.live_source = "://" in pipeline.camera.source
        a = pipeline.shop.alerts
        self.offline = Alarm(
            pipeline.store, self.name, "Camera", "camera_off", a.camera_off_seconds, a.webhook
        )

    def run(self) -> None:
        wait = 1.0
        try:
            while not self.stop_flag.is_set():
                state = "reconnecting"
                try:
                    got_frames = self._read()
                except Exception:
                    if not self.live_source:
                        raise
                    # One bad frame must not end the counting for the rest of the day.
                    log.exception("%s: error while reading the camera", self.name)
                    got_frames, state = 0, "error"
                if not self.live_source:
                    break
                wait = 1.0 if got_frames else min(wait * 2, 60)
                self.status = state
                log.warning("%s: stream lost, next try in %.0f s", self.name, wait)
                self._wait(wait)
        except Exception:
            log.exception("%s: stopped by an error", self.name)
            self.status = "error"
            return
        finally:
            self.pipeline.finish()
            self.offline.close(time.time())
        self.status = "finished"

    def _wait(self, seconds: float) -> None:
        until = time.time() + seconds
        while not self.stop_flag.is_set():
            now = time.time()
            self.offline.update(True, now, f"{self.name}: no picture from this camera, nothing is being counted")
            self.pipeline.blind(now)
            if now >= until:
                break
            self.stop_flag.wait(min(1.0, until - now))

    def _read(self) -> int:
        cam = self.pipeline.camera
        video = cv2.VideoCapture(cam.source)
        if not video.isOpened():
            if self.live_source:
                return 0
            raise FileNotFoundError(f"cannot open {cam.source}")
        fps = video.get(cv2.CAP_PROP_FPS) or 25
        step = max(1, round(fps / cam.fps))
        begin = self.start_time or time.time()
        i = used = 0
        next_due = 0.0
        while not self.stop_flag.is_set() and video.grab():
            i += 1
            if self.live_source:
                now = time.time()
                if now < next_due:  # grab() keeps the stream current, only some frames are analysed
                    continue
                next_due = now + 1 / cam.fps
            else:
                if (i - 1) % step:
                    continue
                now = begin + (i - 1) / fps
            ok, frame = video.retrieve()
            if not ok:
                continue
            boxes = self.detector(frame)
            self.pipeline.step(boxes, now, frame)
            self.status = "running"
            if self.live_source:
                self.offline.close(now)
            used += 1
            if self.preview:
                self.jpeg = cv2.imencode(".jpg", hide_people(frame, boxes), [1, 80])[1].tobytes()
        video.release()
        return used
