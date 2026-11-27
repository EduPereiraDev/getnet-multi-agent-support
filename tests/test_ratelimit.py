"""Sliding-window limiter: quota per key and bounded memory (idle callers are evicted)."""

from app.security import ratelimit
from app.security.ratelimit import SlidingWindowLimiter


def test_quota_per_key():
    lim = SlidingWindowLimiter()
    assert [lim.hit("a", 2) for _ in range(3)] == [True, True, False]
    assert lim.hit("b", 2)


def test_idle_keys_are_evicted(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(ratelimit.time, "monotonic", lambda: clock[0])
    lim = SlidingWindowLimiter()
    for i in range(100):
        lim.hit(f"ip-{i}", 5)
    assert len(lim) == 100
    clock[0] += 61
    lim.hit("fresh", 5)  # any call after a window sweeps idle callers
    assert len(lim) == 1
