from __future__ import annotations

import asyncio
import json
import random
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from .base import MarketAdapter


def _quantize(value: float, tick: float) -> Decimal:
    tick_d = Decimal(str(tick))
    return (Decimal(str(value)) / tick_d).quantize(Decimal("1")) * tick_d


class SyntheticMarketAdapter(MarketAdapter):
    """Deterministic synthetic BTC-like feed for offline experiments and tests."""

    provider_name = "synthetic"

    def __init__(
        self,
        *,
        symbol: str = "BTCUSD",
        start_price: float = 12_000_000.0,
        tick_ms: int = 250,
        volatility_pips: float = 5.0,
        pip_size: float = 1.0,
        tick_size: float = 1.0,
        spread_pips: float = 2.0,
        history_bars: int = 180,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.symbol = symbol
        self.start_price = start_price
        self.tick_ms = tick_ms
        self.volatility_pips = volatility_pips
        self.pip_size = pip_size
        self.tick_size = tick_size
        self.spread = max(Decimal(str(spread_pips * pip_size)), Decimal(str(tick_size)))
        self.history_bars = history_bars
        self.seed = seed
        self._history: list[dict[str, Any]] = []
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._price = Decimal(str(start_price))
        self._rng = random.Random(seed + 1)
        self._started_at_ns = 0

    async def connect(self) -> None:
        if self._task and not self._task.done():
            return
        self._stop.clear()
        self.connection_state = "OPEN"
        self.connection_id += 1
        self._started_at_ns = int(datetime.now(tz=UTC).timestamp() * 1_000_000_000)
        await self._prepare_history()
        self._price = Decimal(self._history[-1]["close"]) if self._history else Decimal(str(self.start_price))
        await self._emit_event("connected", {"provider": self.provider_name})
        self._task = asyncio.create_task(self._run(), name="synthetic-market")

    async def subscribe(self, symbol: str) -> None:
        self.symbol = symbol

    async def _prepare_history(self) -> None:
        if self._history:
            return
        now_ns = int(datetime.now(tz=UTC).timestamp() * 1_000_000_000)
        interval_ns = 60 * 1_000_000_000
        last_open = (now_ns // interval_ns) * interval_ns - interval_ns
        rng = random.Random(self.seed)
        price = self.start_price
        candles: list[dict[str, Any]] = []
        for idx in range(self.history_bars):
            open_price = price
            closes = [open_price]
            for _ in range(12):
                price += rng.gauss(0.0, self.volatility_pips) * self.pip_size
                price += (self.start_price - price) * 0.002
                closes.append(price)
            high = max(closes)
            low = min(closes)
            open_time = last_open - (self.history_bars - 1 - idx) * interval_ns
            candles.append(
                {
                    "symbol": self.symbol,
                    "interval_s": 60,
                    "open_time_ns": open_time,
                    "open": _quantize(open_price, self.tick_size),
                    "high": _quantize(high, self.tick_size),
                    "low": _quantize(low, self.tick_size),
                    "close": _quantize(price, self.tick_size),
                    "tick_count": 12,
                    "complete": True,
                    "source": "synthetic_history",
                    "bid_close": None,
                    "ask_close": None,
                    "volume": round(rng.uniform(1.0, 50.0), 6),
                }
            )
        self._history = candles
        self._price = Decimal(str(candles[-1]["close"]))

    async def get_historical_data(self, symbol: str, interval_s: int, limit: int) -> list[Any]:
        await self._prepare_history()
        from ..models import Candle

        return [
            Candle(**row) for row in self._history[-limit:]
        ]

    async def get_latest_quote(self, symbol: str | None = None) -> Any:
        return self._latest

    async def get_market_status(self, symbol: str | None = None) -> str:
        return "OPEN"

    async def _run(self) -> None:
        interval = max(self.tick_ms, 10) / 1000.0
        while not self._stop.is_set():
            await asyncio.sleep(interval)
            change = self._rng.gauss(0.0, self.volatility_pips) * self.pip_size
            change += float(self.start_price - float(self._price)) * 0.00002
            self._price = _quantize(float(self._price) + change, self.tick_size)
            half = self.spread / Decimal(2)
            mid = _quantize(float(self._price), self.tick_size)
            bid = _quantize(float(mid - half), self.tick_size)
            ask = _quantize(float(mid + half), self.tick_size)
            if ask <= bid:
                ask = bid + Decimal(str(self.tick_size))
            now_ns = int(datetime.now(tz=UTC).timestamp() * 1_000_000_000)
            from ..models import Quote

            quote = Quote(
                symbol=self.symbol,
                bid=bid,
                ask=ask,
                market_ts_ns=now_ns,
                received_ts_ns=now_ns,
                status="OPEN",
                source="synthetic",
                volume=round(self._rng.uniform(0.1, 5.0), 6),
            )
            await self._emit_quote(quote)

    async def disconnect(self) -> None:
        self._stop.set()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        self.connection_state = "STOPPED"
        await self._emit_event("disconnected", {"provider": self.provider_name})
