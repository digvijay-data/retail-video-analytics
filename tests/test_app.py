import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from shopfloor.api import create_app
from shopfloor.config import Shop, load_shop
from shopfloor.demo import ROOT, fill
from shopfloor.detector import PersonDetector
from shopfloor.evaluate import run
from shopfloor.pipeline import CameraPipeline, CameraWorker, hide_people
from shopfloor.shelves import ShelfClassifier, ShelfMonitor, cell_polygons, cut_grid
from shopfloor.store import Store

SAMPLES = json.loads((ROOT / "demo/samples.json").read_text())


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    shop = load_shop(ROOT / "configs/demo.yaml")
    store = Store(tmp_path_factory.mktemp("db") / "demo.db")
    fill(shop, store)
    return TestClient(create_app(shop, store, demo=ROOT / "demo"))


def test_day_report(client):
    day = next(d for d in client.get("/api/shop").json()["days"] if d == "2018-03-07")
    r = client.get(f"/api/day/{day}").json()
    assert r["in"] == sum(s["in"] for s in r["timeline"]) > 10
    (zone,) = [z for z in r["zones"].values() if z["kind"] == "queue"]
    assert 0.5 < zone["mean"] < 2.5 and zone["watched_minutes"] >= 50
    assert {a["kind"] for a in r["alerts"]} <= {"queue_long", "unattended"}
    csv = client.get(f"/api/day/{day}/export.csv").text.splitlines()
    assert len(csv) == len(r["timeline"]) + 1
    assert client.get("/api/day/soon").status_code == 400


def test_page_never_contains_the_camera_address(client):
    assert "source" not in client.get("/api/shop").json()["cameras"][0]


def check(client, name, **over):
    s = next(s for s in SAMPLES if s["name"] == name)
    data = {"corners": json.dumps(s["corners"]), "rows": s["rows"], "cols": s["cols"]} | over
    return client.post("/api/shelf-check", files={"photo": (ROOT / "demo" / s["file"]).read_bytes()}, data=data)


def test_shelf_check_finds_the_gap(client):
    r = check(client, "Yoghurt fridge").json()
    grid = np.array([c["empty"] for c in r["cells"]]).reshape(4, 7) > 0.5
    assert grid[1:3, 3:].all()  # the bare boards
    assert not grid[3].any()  # the full bottom board


@pytest.mark.parametrize("over", [
    {"corners": "[[0,0],[1,0]]"}, {"corners": "x"}, {"rows": 0}, {"corners": "[[0,0],[1,1],[1,0],[0,1]]"},
])
def test_shelf_check_refuses_bad_input(client, over):
    assert check(client, "Drinks", **over).status_code == 400


def test_shelf_check_refuses_a_file_that_is_no_picture(client):
    r = client.post("/api/shelf-check", files={"photo": b"hello"}, data={"corners": "[]"})
    assert r.status_code == 400


def test_password(tmp_path, monkeypatch):
    monkeypatch.setenv("SHOPFLOOR_PASSWORD", "geheim")
    shop = Shop.model_validate({"name": "s", "cameras": [{"name": "c", "source": "x"}]})
    c = TestClient(create_app(shop, Store(tmp_path / "a.db")))
    assert c.get("/api/shop").status_code == 401
    assert c.get("/api/shop", auth=("x", "wrong")).status_code == 401
    assert c.get("/api/shop", auth=("x", "geheim")).status_code == 200
    assert c.get("/health").status_code == 200


def test_grid_cells_follow_the_corners():
    q = cell_polygons([(0, 0), (1, 0), (1, 1), (0, 1)], 2, 4)
    assert q.shape == (8, 4, 2) and np.allclose(q[-1][2], [1, 1])
    assert cut_grid(np.zeros((100, 200, 3), np.uint8), [(0, 0), (1, 0), (1, 1), (0, 1)], 2, 4).shape[0] == 8


def test_shelf_cell_behind_a_shopper_is_not_judged():
    m = ShelfMonitor("s", [(0, 0), (1, 0), (1, 1), (0, 1)], 1, 2)
    frame = np.zeros((100, 200, 3), np.uint8)
    m.update(frame, np.array([[0.6, 0.1, 0.9, 1.0, 0.9]]), lambda p: np.array([0.9, 0.9]))
    assert m.empty_share() == 1 and np.isnan(m.state()[1])


def test_video_file_end_to_end(tmp_path):
    """A short clip made from the demo still and the yoghurt photo goes in, stored numbers come out."""
    clip = tmp_path / "clip.avi"
    photo = cv2.resize(cv2.imread(str(ROOT / "demo/shelf_yoghurt.jpg")), (640, 640))
    out = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 640))
    for _ in range(30):
        out.write(photo)
    out.release()
    s = SAMPLES[0]
    shop = Shop.model_validate({"name": "s", "cameras": [{
        "name": "c", "source": str(clip),
        "shelves": [{"name": "Fridge", "corners": s["corners"], "rows": 4, "cols": 7}],
    }], "alerts": {"shelf_seconds": 0}})
    store = Store(tmp_path / "a.db")
    w = CameraWorker(CameraPipeline(shop.cameras[0], shop, store, ShelfClassifier(1)), PersonDetector(threads=1), 1e9)
    w.run()
    assert w.status == "finished" and w.jpeg
    (row,) = store.rows("select * from shelves")
    assert 0.3 < row["empty_share"] < 0.7
    assert store.rows("select kind from alerts") == [{"kind": "shelf_empty"}]


def test_missing_video_is_an_error_not_silence(tmp_path):
    shop = Shop.model_validate({"name": "s", "cameras": [{"name": "c", "source": "nope.mp4"}]})
    w = CameraWorker(CameraPipeline(shop.cameras[0], shop, Store(tmp_path / "a.db")), None)
    w.run()
    assert w.status == "error"


def test_people_are_hidden_in_the_preview():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (720, 1280, 3), np.uint8)
    out = hide_people(frame, np.array([[0.25, 0.25, 0.5, 0.75, 0.9]]))
    inside, outside = out[180:350, 260:440], out[180:350, 600:780]
    detail = lambda im: np.abs(np.diff(im.astype(int), axis=1)).mean()
    assert detail(inside) < 0.3 * detail(outside)


def test_published_accuracy_is_reproduced():
    assert run() == json.loads(Path(ROOT / "results/video.json").read_text())
