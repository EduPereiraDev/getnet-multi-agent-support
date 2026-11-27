"""Sliding-window rate limiter (per principal / per IP) with bounded memory.

In-process and per instance (OWASP API4 / LLM10). Production enforces the same limits at the gateway.
"""

import threading
import time

WINDOW_S = 60.0


class SlidingWindowLimiter:
    def __init__(self, window_s: float = WINDOW_S) -> None:
        self.window_s = window_s
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()
        self._last_sweep = time.monotonic()

    def _recent(self, key: str, now: float) -> list[float]:
        hits = [t for t in self._hits.get(key, ()) if now - t < self.window_s]
        if hits:
            self._hits[key] = hits
        else:
            self._hits.pop(key, None)
        return hits

    def _sweep(self, now: float) -> None:
        """Drops idle callers so the table never grows without bound."""
        if now - self._last_sweep < self.window_s:
            return
        self._last_sweep = now
        for key in list(self._hits):
            self._recent(key, now)

    def exceeded(self, key: str, limit: int) -> bool:
        """True when `key` already used its quota in the current window (does not record a hit)."""
        with self._lock:
            now = time.monotonic()
            self._sweep(now)
            return len(self._recent(key, now)) >= limit

    def hit(self, key: str, limit: int) -> bool:
        """Records a hit; returns False (and records nothing) when the quota is already used."""
        with self._lock:
            now = time.monotonic()
            self._sweep(now)
            hits = self._recent(key, now)
            if len(hits) >= limit:
                return False
            self._hits[key] = [*hits, now]
            return True

    def clear(self) -> None:
        with self._lock:
            self._hits.clear()

    def __len__(self) -> int:
        return len(self._hits)
