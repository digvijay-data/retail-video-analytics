"""SQLite storage. Only counts, times and alerts are kept: no pictures, no track numbers."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

SCHEMA = """
create table if not exists crossings(ts real, camera text, door text, direction text);
create table if not exists occupancy(minute integer, camera text, zone text, kind text,
    mean real, peak integer, seconds real, unattended real, primary key(minute, camera, zone));
create table if not exists stays(ts real, camera text, zone text, seconds real);
create table if not exists shelves(camera text, shelf text, ts real, rows integer, cols integer,
    empty_share real, cells text, primary key(camera, shelf));
create table if not exists alerts(id integer primary key, started real, ended real, camera text,
    place text, kind text, message text);
create index if not exists crossings_ts on crossings(ts);
create index if not exists stays_ts on stays(ts);
"""


class Store:
    def __init__(self, path: str | Path):
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        self.db.execute("pragma journal_mode=wal")
        self.db.executescript(SCHEMA)

    def write(self, sql: str, *args) -> int:
        with self.lock, self.db:
            return self.db.execute(sql, args).lastrowid

    def rows(self, sql: str, *args) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args)]

    def crossing(self, ts, camera, door, direction):
        self.write("insert into crossings values(?,?,?,?)", ts, camera, door, direction)

    def stay(self, ts, camera, zone, seconds):
        self.write("insert into stays values(?,?,?,?)", ts, camera, zone, round(seconds, 1))

    def occupancy(self, minute, camera, zone, kind, mean, peak, seconds, unattended):
        # A restart inside a minute adds to that minute instead of replacing it.
        self.write(
            """insert into occupancy values(?,?,?,?,?,?,?,?) on conflict do update set
            mean=(mean*seconds+excluded.mean*excluded.seconds)/max(seconds+excluded.seconds,0.001),
            peak=max(peak,excluded.peak), seconds=seconds+excluded.seconds,
            unattended=unattended+excluded.unattended""",
            minute, camera, zone, kind, round(mean, 3), peak, round(seconds, 2), round(unattended, 2),
        )

    def shelf(self, ts, camera, shelf, rows, cols, share, cells):
        self.write(
            "insert or replace into shelves values(?,?,?,?,?,?,?)",
            camera, shelf, ts, rows, cols, share, json.dumps(cells),
        )

    def open_alert(self, ts, camera, place, kind, message) -> int:
        return self.write(
            "insert into alerts(started,camera,place,kind,message) values(?,?,?,?,?)",
            ts, camera, place, kind, message,
        )

    def close_alert(self, alert_id, ts):
        self.write("update alerts set ended=? where id=?", ts, alert_id)

    def close_left_open(self):
        """After a crash or a power cut: an alert ended, at the latest, when its camera last counted."""
        self.write(
            """update alerts set ended=max(started, coalesce(
            (select max(minute)*60+60 from occupancy o where o.camera=alerts.camera), started)) where ended is null"""
        )

    def forget_before(self, ts):
        for table, col in (("crossings", "ts"), ("stays", "ts"), ("alerts", "started")):
            self.write(f"delete from {table} where {col} < ?", ts)
        self.write("delete from occupancy where minute < ?", int(ts // 60))
