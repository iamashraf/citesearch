"""A small in-process circuit breaker for the ground embed call. State is per process and resets on restart."""

import math
import threading
import time
from collections.abc import Callable


class Breaker:
    """Closed until `failures` in a row; then open for `open_seconds`; then half open, where one background probe at a time runs. A probe that succeeds closes it, one that fails opens it again. No caller is ever the probe."""

    def __init__(self, failures: int, open_seconds: int, clock: Callable[[], float] = time.monotonic):
        self._limit, self._open_seconds, self._clock = failures, open_seconds, clock
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at: float | None = None
        self._probe_at: float | None = None
        self.opens_total = 0

    def _state(self, now: float) -> str:
        if self._opened_at is None:
            return "closed"
        if self._probe_at is None and now - self._opened_at < self._open_seconds:
            return "open"
        return "half_open"

    @property
    def state(self) -> str:
        with self._lock:
            return self._state(self._clock())

    def admit(self) -> int:
        """0 lets the call through. Otherwise the whole seconds to wait, rounded up and never 0."""
        with self._lock:
            now = self._clock()
            if self._state(now) == "closed":
                return 0
            return max(1, math.ceil(self._open_seconds - (now - self._opened_at)))  # half open: 1

    def start_probe(self) -> bool:
        """True once per half-open period: the caller must run the probe and report success() or failure()."""
        with self._lock:
            now = self._clock()
            if self._state(now) == "half_open" and self._probe_at is None:
                self._probe_at = now
                return True
            return False

    def success(self) -> None:
        with self._lock:
            state = self._state(self._clock())
            if state != "open":  # a call admitted before it opened says nothing new
                self._failures, self._opened_at, self._probe_at = 0, None, None

    def failure(self) -> None:
        with self._lock:
            now = self._clock()
            state = self._state(now)
            if state == "closed":
                self._failures += 1
            if state == "half_open" or (state == "closed" and self._failures >= self._limit):
                self._failures, self._opened_at, self._probe_at = 0, now, None
                self.opens_total += 1
