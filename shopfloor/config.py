"""Reads the shop file (YAML) and refuses anything that could not work."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Point = tuple[float, float]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _in_frame(points):
    for x, y in points:
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("points are fractions of the picture, from 0 to 1")
    return points


class Door(Strict):
    name: str
    line: tuple[Point, Point]
    inside: Point
    _ok = field_validator("line")(_in_frame)


class Zone(Strict):
    name: str
    kind: Literal["queue", "staff", "area"]
    polygon: list[Point] = Field(min_length=3)
    _ok = field_validator("polygon")(_in_frame)


class Shelf(Strict):
    name: str
    corners: tuple[Point, Point, Point, Point]
    rows: int = Field(ge=1, le=20)
    cols: int = Field(ge=1, le=40)
    _ok = field_validator("corners")(_in_frame)


class PersonHeight(Strict):
    slope: float = Field(gt=0, lt=0.95)
    offset: float


class Camera(Strict):
    name: str
    source: str
    fps: float = Field(default=5, gt=0, le=30)
    person_height: PersonHeight | None = None
    doors: list[Door] = []
    zones: list[Zone] = []
    shelves: list[Shelf] = []


class Alerts(Strict):
    queue_length: int = 4
    queue_seconds: float = 30
    unattended_seconds: float = 45
    shelf_empty_share: float = 0.25
    shelf_seconds: float = 300
    camera_off_seconds: float = 120
    webhook: str | None = None


class Shop(Strict):
    name: str
    timezone: str = "UTC"
    database: str = "shopfloor.db"
    keep_days: int = Field(default=365, ge=1)
    model: str = "person_n"
    cameras: list[Camera] = Field(min_length=1)
    alerts: Alerts = Alerts()

    @model_validator(mode="after")
    def _unique(self):
        names = [c.name for c in self.cameras]
        if len(set(names)) != len(names):
            raise ValueError("camera names must be different")
        for c in self.cameras:
            inner = [x.name for x in (*c.doors, *c.zones, *c.shelves)]
            if len(set(inner)) != len(inner):
                raise ValueError(f"{c.name}: doors, zones and shelves need different names")
        return self


def load_shop(path: str | Path) -> Shop:
    return Shop.model_validate(yaml.safe_load(Path(path).read_text()))
