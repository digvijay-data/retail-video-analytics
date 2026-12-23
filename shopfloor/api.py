"""Dashboard and JSON API."""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import secrets
import threading
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import report
from .config import Shop
from .shelves import ShelfClassifier, cell_polygons, cut_grid
from .store import Store

WEB = Path(__file__).parent / "web"
MAX_UPLOAD = 15_000_000


def create_app(shop: Shop, store: Store, workers=(), demo: Path | None = None) -> FastAPI:
    app = FastAPI(title="Shopfloor", docs_url="/api/docs", openapi_url="/api/openapi.json")
    workers = {w.pipeline.camera.name: w for w in workers}
    password = os.environ.get("SHOPFLOOR_PASSWORD")
    classifier_lock, classifier = threading.Lock(), []

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if password and request.url.path != "/health":
            given = request.headers.get("authorization", "")
            try:
                supplied = base64.b64decode(given.removeprefix("Basic ")).decode().partition(":")[2]
            except ValueError:
                supplied = ""
            if not secrets.compare_digest(supplied.encode(), password.encode()):
                return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="Shopfloor"'})
        return await call_next(request)

    def parse_day(day: str) -> date:
        try:
            return date.fromisoformat(day)
        except ValueError:
            raise HTTPException(400, "day must look like 2026-12-23") from None

    @app.get("/health")
    def health():
        states = {n: w.status for n, w in workers.items()}
        return {"ok": all(s != "error" for s in states.values()), "cameras": states}

    @app.get("/api/shop")
    def shop_info():
        return {
            "name": shop.name, "demo": demo is not None, "days": report.days(store, shop.timezone),
            "timezone": shop.timezone,
            "cameras": [c.model_dump(exclude={"source"}) for c in shop.cameras],
        }

    @app.get("/api/live")
    def live():
        return {n: {"status": w.status, **w.pipeline.live} for n, w in workers.items()}

    @app.get("/api/day/{day}")
    def one_day(day: str):
        return report.day_report(store, parse_day(day), shop.timezone)

    @app.get("/api/day/{day}/export.csv")
    def export(day: str):
        r = report.day_report(store, parse_day(day), shop.timezone)
        out = io.StringIO()
        w = csv.writer(out)
        names = list(r["zones"])
        w.writerow(["time", "in", "out", *(f"{n} {k}" for n in names for k in ("average", "peak"))])
        for s in r["timeline"]:
            q = [s["queues"].get(n, {"mean": "", "peak": ""}) for n in names]
            w.writerow([s["time"], s["in"], s["out"], *(v for x in q for v in (x["mean"], x["peak"]))])
        head = {"Content-Disposition": f'attachment; filename="shopfloor-{r["day"]}.csv"'}
        return Response(out.getvalue(), media_type="text/csv", headers=head)

    @app.get("/api/shelves")
    def shelves():
        rows = store.rows("select * from shelves order by camera, shelf")
        for r in rows:
            r["cells"] = json.loads(r["cells"])
        return rows

    @app.get("/api/camera/{name}/preview.jpg")
    def preview(name: str):
        w = workers.get(name)
        if not w or not w.jpeg:
            raise HTTPException(404, "no picture yet")
        return Response(w.jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/shelf-check")
    def shelf_check(photo: UploadFile = File(), corners: str = Form(), rows: int = Form(4), cols: int = Form(6)):
        data = photo.file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "photo is larger than 15 MB")
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(400, "this file is not a picture")
        try:
            pts = np.array(json.loads(corners), dtype=np.float32)
            assert pts.shape == (4, 2) and (pts >= 0).all() and (pts <= 1).all()
        except (ValueError, TypeError, AssertionError):
            raise HTTPException(400, "corners must be four [x, y] pairs from 0 to 1") from None
        if not cv2.isContourConvex(pts.reshape(-1, 1, 2)):
            raise HTTPException(400, "go round the shelf: top left, top right, bottom right, bottom left")
        if not (1 <= rows <= 20 and 1 <= cols <= 40):
            raise HTTPException(400, "use 1 to 20 rows and 1 to 40 columns")
        with classifier_lock:
            if not classifier:
                classifier.append(ShelfClassifier())
        p = classifier[0](cut_grid(image, pts, rows, cols))
        return {
            "empty_share": round(float((p > 0.5).mean()), 3),
            "cells": [
                {"empty": round(float(v), 3), "polygon": q.round(4).tolist()}
                for v, q in zip(p, cell_polygons(pts, rows, cols))
            ],
        }

    if demo:
        app.mount("/demo", StaticFiles(directory=demo), name="demo")

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    app.mount("/web", StaticFiles(directory=WEB), name="web")
    return app
