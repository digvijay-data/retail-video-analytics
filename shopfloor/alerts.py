"""An alert opens when something has been true for long enough and closes when it stops."""

from __future__ import annotations

import logging
import threading

import httpx

log = logging.getLogger(__name__)


class Alarm:
    def __init__(self, store, camera, place, kind, after: float, webhook=None, clear_after: float = 10):
        self.store, self.camera, self.place, self.kind = store, camera, place, kind
        self.after, self.clear_after, self.webhook = after, clear_after, webhook
        self.since: float | None = None
        self.last_true = 0.0
        self.open_id: int | None = None

    def update(self, active: bool, now: float, message: str) -> None:
        if active:
            self.last_true = now
            if self.since is None:
                self.since = now
            if self.open_id is None and now - self.since >= self.after:
                self.open_id = self.store.open_alert(self.since, self.camera, self.place, self.kind, message)
                self._send(message)
        elif self.since is not None and now - self.last_true >= self.clear_after:
            self.close(self.last_true)

    def close(self, now: float) -> None:
        if self.open_id is not None:
            self.store.close_alert(self.open_id, now)
        self.since = self.open_id = None

    def _send(self, message: str) -> None:
        if not self.webhook:
            return
        body = {"text": message, "camera": self.camera, "place": self.place, "kind": self.kind}

        def post():
            try:
                httpx.post(self.webhook, json=body, timeout=10).raise_for_status()
            except httpx.HTTPError as e:
                log.warning("alert was not delivered: %s", e)

        threading.Thread(target=post, daemon=True).start()
