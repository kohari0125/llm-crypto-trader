from __future__ import annotations

import asyncio
import time


class Clock:
    """Injectable clock used by schedulers and services."""

    def now_ns(self) -> int:
        return time.time_ns()

    def monotonic_ns(self) -> int:
        return time.monotonic_ns()

    async def sleep_s(self, seconds: float) -> None:
        if seconds > 0:
            await asyncio.sleep(seconds)

    async def sleep_until_ns(self, deadline_ns: int) -> None:
        while True:
            remaining = deadline_ns - self.now_ns()
            if remaining <= 0:
                return
            await asyncio.sleep(min(remaining / 1_000_000_000, 0.25))


class FakeClock(Clock):
    """Deterministic clock for unit tests; time advances only when asked."""

    def __init__(self, start_ns: int = 1_700_000_000_000_000_000) -> None:
        self._now_ns = start_ns
        self._mono_ns = 0

    def now_ns(self) -> int:
        return self._now_ns

    def monotonic_ns(self) -> int:
        return self._mono_ns

    def advance_s(self, seconds: float) -> None:
        delta = int(seconds * 1_000_000_000)
        self._now_ns += delta
        self._mono_ns += delta

    async def sleep_s(self, seconds: float) -> None:
        self.advance_s(seconds)
        await asyncio.sleep(0)

    async def sleep_until_ns(self, deadline_ns: int) -> None:
        if deadline_ns > self._now_ns:
            self.advance_s((deadline_ns - self._now_ns) / 1_000_000_000)
        await asyncio.sleep(0)


SYSTEM_CLOCK = Clock()


def interval_ns(seconds: float) -> int:
    return int(seconds * 1_000_000_000)


def aligned_floor_ns(at_ns: int, interval_s: float) -> int:
    step = interval_ns(interval_s)
    return (at_ns // step) * step


def next_boundary_ns(at_ns: int, interval_s: float) -> int:
    step = interval_ns(interval_s)
    return ((at_ns // step) + 1) * step
