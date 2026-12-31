"""An alert opens when something has been true for long enough and closes when it stops."""

from __future__ import annotations

import logging
import threading
import time

import httpx

log = logging.getLogger(__name__)
RETRY_AFTER = (5, 30, 120)  # seconds; a shop's internet connection is often away for a moment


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
            for wait in (*RETRY_AFTER, None):
                try:
                    answer = httpx.post(self.webhook, json=body, timeout=10)
                    if answer.is_success:
                        return
                    problem = f"HTTP {answer.status_code}"
                    if answer.status_code < 500 and answer.status_code != 429:
                        break  # the address itself is wrong, asking again will not help
                except httpx.HTTPError as e:
                    problem = type(e).__name__
                if wait is not None:
                    time.sleep(wait)
            log.warning("alert was not delivered (%s): %s", problem, message)

        threading.Thread(target=post, daemon=True).start()
