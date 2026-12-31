import threading

import httpx
import numpy as np
import pytest
from pydantic import ValidationError

from shopfloor.alerts import Alarm
from shopfloor.config import Shop
from shopfloor.counters import DoorCounter, ZoneMonitor
from shopfloor.geometry import in_polygon, line_position
from shopfloor.perspective import Perspective
from shopfloor.pipeline import CameraPipeline, CameraWorker
from shopfloor.store import Store
from shopfloor.tracker import Track, Tracker

SQUARE = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]


def person(x, foot, h=0.3, score=0.9):
    return [x - 0.05, foot - h, x + 0.05, foot, score]


def track(x, foot, h=0.3, tid=1):
    return Track(tid, np.array(person(x, foot, h)[:4]), 0.9, 0, 0)


def door(**kw):
    return DoorCounter("door", (0.4, 0.5), (0.6, 0.5), (0.5, 0.9), **kw)


def walk(counter, feet, dt=0.2, **kw):
    events = []
    for i, f in enumerate(feet):
        events += counter.update([track(0.5, f, **kw)], i * dt)
    return [e.direction for e in events]


def test_geometry():
    assert in_polygon(0.5, 0.5, SQUARE) and not in_polygon(0.9, 0.5, SQUARE)
    dist, along = line_position(0.5, 0.7, (0.4, 0.5), (0.6, 0.5))
    assert dist == pytest.approx(0.2) and along == pytest.approx(0.5)


def test_door_counts_both_directions():
    assert walk(door(), [0.4] * 5 + [0.6] * 15) == ["in"]
    assert walk(door(), [0.6] * 5 + [0.4] * 15) == ["out"]


def test_door_direction_does_not_depend_on_how_the_line_was_drawn():
    flipped = DoorCounter("door", (0.6, 0.5), (0.4, 0.5), (0.5, 0.9))
    assert walk(flipped, [0.4] * 5 + [0.6] * 15) == ["in"]


def test_door_ignores_a_step_back_and_standing_on_the_sill():
    assert walk(door(), [0.6] * 5 + [0.45] * 5 + [0.6] * 15) == []
    assert walk(door(), [0.495, 0.505] * 20) == []


def test_crossing_counts_when_the_person_then_leaves_the_picture():
    d = door()
    walk(d, [0.6] * 3 + [0.4] * 3)
    assert [e.direction for e in d.update([], 5.0)] == ["out"]


def test_hidden_legs_do_not_look_like_a_door_crossing():
    view = Perspective(0.6, 0.0)
    boxes = [track(0.5, 0.7, 0.42)] * 5 + [track(0.5, 0.47, 0.19)] * 15  # same head, legs now hidden

    def count(d):
        return sum(len(d.update([t], i * 0.2)) for i, t in enumerate(boxes))

    assert count(door(walked=0)) == 1
    assert count(door(walked=0, perspective=view)) == 0
    assert count(door()) == 0  # the head never moved


def test_someone_lost_on_the_sill_has_left():
    d = door()
    walk(d, [0.7, 0.65, 0.6, 0.55, 0.505])
    assert [e.direction for e in d.update([], 5.0)] == ["out"]
    still = door()
    walk(still, [0.52] * 5 + [0.505] * 5)
    assert still.update([], 5.0) == []


def test_someone_first_seen_on_the_sill_came_from_outside():
    assert walk(door(), [0.503, 0.505, 0.55, 0.6] + [0.7] * 12) == ["in"]


def test_perspective_is_learned_from_boxes():
    rng = np.random.default_rng(0)
    foot = rng.uniform(0.3, 0.95, 5000)
    height = 0.6 * foot - 0.02
    height[:3000] *= rng.uniform(0.5, 1, 3000)  # partly hidden people
    boxes = np.stack([np.full(5000, 0.4), foot - height, np.full(5000, 0.5), foot, np.full(5000, 0.9)], 1)
    view = Perspective.fit(boxes)
    assert view.height(0.7) == pytest.approx(0.4, abs=0.03)
    assert Perspective.fit(boxes[:20]) is None


def test_tracker_keeps_one_number_through_a_short_gap():
    t, ids = Tracker(), set()
    for i in range(40):
        dets = np.empty((0, 5)) if 15 <= i < 20 else np.array([person(0.2 + i * 0.01, 0.6)])
        ids |= {k.id for k in t.update(dets, i * 0.2)}
    assert ids == {1}


def test_tracker_separates_two_people_and_forgets():
    t = Tracker()
    for i in range(10):
        seen = t.update(np.array([person(0.2, 0.6), person(0.7, 0.6)]), i * 0.2)
    assert len(seen) == 2
    t.update(np.empty((0, 5)), 30)
    assert t.tracks == []


def test_zone_counts_and_measures_stays():
    z = ZoneMonitor("till", SQUARE)
    for i in range(50):
        count, _ = z.update([track(0.5, 0.6)], i * 0.2)
    assert count == 1 and z.waiting(9.8) == [pytest.approx(9.8)]
    _, ended = z.update([], 15)
    assert ended == [pytest.approx(9.8)]


def test_alarm_needs_time_to_open_and_closes(tmp_path):
    s = Store(tmp_path / "a.db")
    a = Alarm(s, "cam", "till", "queue_long", after=5)
    for t in range(4):
        a.update(True, t, "busy")
    assert s.rows("select * from alerts") == []
    for t in range(4, 20):
        a.update(True, t, "busy")
    for t in range(20, 40):
        a.update(False, t, "")
    (row,) = s.rows("select * from alerts")
    assert row["started"] == 0 and row["ended"] == 19


def test_store_adds_up_a_minute_after_a_restart(tmp_path):
    s = Store(tmp_path / "a.db")
    s.occupancy(1, "c", "z", "queue", 1.0, 1, 20, 0)
    s.occupancy(1, "c", "z", "queue", 4.0, 5, 40, 10)
    (r,) = s.rows("select * from occupancy")
    assert (r["mean"], r["peak"], r["seconds"], r["unattended"]) == (3.0, 5, 60, 10)
    s.forget_before(10_000)
    assert s.rows("select * from occupancy") == []


def test_nothing_about_a_person_is_stored(tmp_path):
    s = Store(tmp_path / "a.db")
    cols = {r["name"] for t in ("crossings", "occupancy", "stays", "shelves", "alerts")
            for r in s.rows(f"pragma table_info({t})")}
    assert not cols & {"track", "track_id", "person", "face", "image", "embedding", "box"}


@pytest.mark.parametrize("change", [
    {"doors": [{"name": "d", "line": [[0, 0], [2, 0]], "inside": [0, 1]}]},
    {"zones": [{"name": "z", "kind": "queue", "polygon": [[0, 0], [1, 1]]}]},
    {"zones": [{"name": "z", "kind": "till", "polygon": SQUARE}]},
    {"spelling": 1},
])
def test_bad_config_is_refused(change):
    cam = {"name": "c", "source": "x.mp4"}
    Shop.model_validate({"name": "s", "cameras": [cam]})
    with pytest.raises(ValidationError):
        Shop.model_validate({"name": "s", "cameras": [cam | change]})


def shop_with_queue(**alerts):
    return Shop.model_validate({"name": "s", "cameras": [{
        "name": "till", "source": "rtsp://nowhere/1",
        "zones": [{"name": "Till", "kind": "queue", "polygon": SQUARE}],
    }], "alerts": {"queue_length": 1, "queue_seconds": 30, "webhook": None} | alerts})


def test_time_without_a_picture_does_not_count_as_a_long_queue():
    shop, store = shop_with_queue(), Store(":memory:")
    p = CameraPipeline(shop.cameras[0], shop, store)
    queue = np.array([person(0.5, 0.7)])
    for i in range(50):  # 10 seconds of queue, then the camera is away for five minutes
        p.step(queue, 1000 + i * 0.2)
    p.blind(1310)
    for i in range(100):
        p.step(queue, 1310 + i * 0.2)
    assert store.rows("select * from alerts") == []
    for i in range(100):
        p.step(queue, 1330 + i * 0.2)
    p.blind(1360)  # a short gap changes nothing
    assert store.rows("select ended from alerts") == [{"ended": None}]
    p.blind(1500)
    assert store.rows("select ended from alerts")[0]["ended"] == pytest.approx(1349.8)


def test_a_dead_camera_raises_an_alert_and_the_counting_survives_an_error(monkeypatch):
    shop, store = shop_with_queue(camera_off_seconds=0.05), Store(":memory:")
    w = CameraWorker(CameraPipeline(shop.cameras[0], shop, store), None)
    seen, tries = [], []

    def read():
        tries.append(w.status)
        if len(tries) == 1:
            raise RuntimeError("bad frame")
        seen.extend(store.rows("select kind, ended from alerts"))
        w.stop_flag.set()
        return 0

    monkeypatch.setattr(w, "_read", read)
    w.run()
    assert tries == ["starting", "error"]
    assert seen == [{"kind": "camera_off", "ended": None}]
    assert store.rows("select ended from alerts")[0]["ended"]


def test_alerts_left_open_by_a_power_cut_are_closed():
    store = Store(":memory:")
    store.occupancy(20, "a", "Till", "queue", 1, 1, 60, 0)
    store.open_alert(1210, "a", "Till", "queue_long", "x")
    store.open_alert(5000, "b", "Shelf", "shelf_empty", "x")
    store.close_left_open()
    assert [r["ended"] for r in store.rows("select ended from alerts order by id")] == [1260, 5000]


@pytest.mark.parametrize(("answers", "posts"), [([503, None, 200], 3), ([404], 1)])
def test_an_alert_is_sent_again_when_the_connection_was_down(monkeypatch, answers, posts):
    calls, done = [], threading.Event()

    def post(url, json, timeout):
        code = answers[len(calls)]
        calls.append(json["text"])
        if len(calls) == posts:
            done.set()
        if code is None:
            raise httpx.ConnectError("down")
        return httpx.Response(code)

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr("shopfloor.alerts.RETRY_AFTER", (0, 0, 0))
    a = Alarm(Store(":memory:"), "cam", "Till", "queue_long", after=0, webhook="http://hook")
    a.update(True, 1, "4 people")
    assert done.wait(5) and calls == ["4 people"] * posts
