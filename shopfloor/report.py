"""The questions a shop owner asks, answered from the stored numbers."""

from __future__ import annotations

import statistics
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from .store import Store


def day_bounds(day: date, tz: str) -> tuple[float, float]:
    start = datetime(day.year, day.month, day.day, tzinfo=ZoneInfo(tz))
    return start.timestamp(), (start + timedelta(days=1)).timestamp()


def days(store: Store, tz: str) -> list[str]:
    found = {r["m"] * 60 for r in store.rows("select distinct minute/60*60 as m from occupancy")}
    found |= {r["h"] * 3600 for r in store.rows("select distinct cast(ts/3600 as integer) as h from crossings")}
    zone = ZoneInfo(tz)
    return sorted({datetime.fromtimestamp(t, zone).date().isoformat() for t in found}, reverse=True)


def day_report(store: Store, day: date, tz: str, slot_minutes: int = 15) -> dict:
    lo, hi = day_bounds(day, tz)
    zone, slot = ZoneInfo(tz), slot_minutes * 60
    slots: dict[int, dict] = {}

    def at(ts):
        k = int((ts - lo) // slot)
        label = datetime.fromtimestamp(lo + k * slot, zone).strftime("%H:%M")
        return slots.setdefault(k, {"time": label, "in": 0, "out": 0, "queues": {}})

    for r in store.rows("select ts, direction from crossings where ts>=? and ts<?", lo, hi):
        at(r["ts"])[r["direction"]] += 1

    zones: dict[str, dict] = {}
    for r in store.rows("select * from occupancy where minute>=? and minute<?", int(lo // 60), int(hi // 60)):
        key = f"{r['camera']} / {r['zone']}"
        z = zones.setdefault(key, {"name": r["zone"], "camera": r["camera"], "kind": r["kind"],
                                   "seconds": 0.0, "people_seconds": 0.0, "peak": 0, "unattended": 0.0})
        q = at(r["minute"] * 60)["queues"].setdefault(key, [0.0, 0.0, 0])
        z["seconds"] += r["seconds"]
        z["people_seconds"] += r["mean"] * r["seconds"]
        z["peak"] = max(z["peak"], r["peak"])
        z["unattended"] += r["unattended"]
        q[0] += r["mean"] * r["seconds"]
        q[1] += r["seconds"]
        q[2] = max(q[2], r["peak"])
    for z in zones.values():
        stays = [r["seconds"] for r in store.rows(
            "select seconds from stays where camera=? and zone=? and ts>=? and ts<?", z["camera"], z["name"], lo, hi)]
        z["mean"] = round(z.pop("people_seconds") / z["seconds"], 2) if z["seconds"] else 0
        z["unattended_minutes"] = round(z.pop("unattended") / 60, 1)
        z["watched_minutes"] = round(z.pop("seconds") / 60)
        z["median_stay"] = round(statistics.median(stays)) if stays else None
    timeline = []
    for k in sorted(slots):
        s = slots[k]
        s["queues"] = {n: {"mean": round(a / b, 2) if b else 0, "peak": c} for n, (a, b, c) in s["queues"].items()}
        timeline.append(s)
    return {
        "day": day.isoformat(),
        "slot_minutes": slot_minutes,
        "in": sum(s["in"] for s in timeline),
        "out": sum(s["out"] for s in timeline),
        "zones": zones,
        "timeline": timeline,
        "alerts": store.rows("select * from alerts where started>=? and started<? order by started desc", lo, hi),
    }
