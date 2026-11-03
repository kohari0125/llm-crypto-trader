from __future__ import annotations

import asyncio
import contextlib
import json
import random
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import httpx
import websockets
from websockets.exceptions import ConnectionClosed

from ..models import Candle, Quote, now_ns
from .base import MarketAdapter, MarketDataError


class GmoFxAdapter(MarketAdapter):
    """GMO Coin FX Public API adapter (REST klines/status + ticker WebSocket).

    GMO Coin's FX Public API identifies markets with symbols such as
    ``USD_JPY``.  The adapter supports both crypto-style single OHLC kline
    requests (no priceType) and the FX-style requests that include a
    ``priceType`` parameter (BID or ASK).

    Quote delivery via WebSocket provides both Bid and Ask prices.  The
    adapter merges them into a Mid price for technical indicators, while
    preserving the individual Bid/Ask values for order execution cost
    calculations.
    """

    provider_name = "gmo_fx"

    def __init__(
        self,
        *,
        rest_url: str = "https://forex-api.coin.z.com/public",
        ws_url: str = "wss://forex-api.coin.z.com/ws/public",
        symbol: str = "USD_JPY",
        api_symbol: str | None = None,
        reconnect_min_s: float = 1.0,
        reconnect_max_s: float = 30.0,
        timeout_s: float = 15.0,
        control_min_interval_s: float = 1.0,
    ) -> None:
        super().__init__()
        self.rest_url = rest_url.rstrip("/")
        self.ws_url = ws_url
        self.symbol = symbol.upper()
        self.api_symbol = api_symbol.upper() if api_symbol else self.symbol
        self._api_symbol_explicit = api_symbol is not None
        self.reconnect_min_s = reconnect_min_s
        self.reconnect_max_s = reconnect_max_s
        self.timeout_s = timeout_s
        self.control_min_interval_s = max(0.0, control_min_interval_s)
        self._client = httpx.AsyncClient(timeout=timeout_s)
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._connected = asyncio.Event()
        self._ws: Any = None
        self._send_lock = asyncio.Lock()
        self._last_control_at = 0.0
        self._subscribed_symbol: str | None = None
        self._status = "CLOSED"
        self._tick_size: float = 0.001
        self._pip_size: float = 0.01

    async def connect(self) -> None:
        if self._task and not self._task.done():
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._run_ws(), name="gmo-fx-ws")
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._connected.wait(), timeout=5.0)

    async def subscribe(self, symbol: str) -> None:
        self.symbol = symbol.upper()
        if not self._api_symbol_explicit:
            self.api_symbol = self.symbol
        if self._ws is not None and self.connection_state == "OPEN":
            await self._send_subscribe()

    async def _send_control(self, payload: dict[str, Any]) -> None:
        if self._ws is None:
            return
        delay = self.control_min_interval_s - (time.monotonic() - self._last_control_at)
        if delay > 0:
            await asyncio.sleep(delay)
        await self._ws.send(json.dumps(payload))
        self._last_control_at = time.monotonic()

    async def _send_subscribe(self) -> None:
        if self._ws is None:
            return
        async with self._send_lock:
            if self._subscribed_symbol == self.api_symbol:
                return
            if self._subscribed_symbol is not None:
                await self._send_control(
                    {"command": "unsubscribe", "channel": "ticker", "symbol": self._subscribed_symbol}
                )
                self._subscribed_symbol = None
            await self._send_control(
                {"command": "subscribe", "channel": "ticker", "symbol": self.api_symbol}
            )
            self._subscribed_symbol = self.api_symbol

    async def _run_ws(self) -> None:
        backoff = self.reconnect_min_s
        while not self._stop.is_set():
            try:
                self.connection_state = "CONNECTING"
                await self._emit_event("connecting", {"url": self.ws_url})
                async with websockets.connect(
                    self.ws_url,
                    ping_interval=20,
                    ping_timeout=20,
                    close_timeout=5,
                    max_size=2**20,
                    open_timeout=15,
                ) as ws:
                    self._ws = ws
                    self.connection_state = "OPEN"
                    self.connection_id += 1
                    self._subscribed_symbol = None
                    self._connected.set()
                    await self._emit_event("connected", {"connection_id": self.connection_id})
                    await self._send_subscribe()
                    backoff = self.reconnect_min_s
                    async for message in ws:
                        if self._stop.is_set():
                            break
                        self._handle_message(message)
            except asyncio.CancelledError:
                raise
            except (ConnectionClosed, OSError, asyncio.TimeoutError, Exception) as exc:
                self.connection_state = "RECONNECTING"
                self._ws = None
                self._subscribed_symbol = None
                await self._emit_event(
                    "error",
                    {"connection_id": self.connection_id, "error": f"{type(exc).__name__}: {exc}"},
                )
                if self._stop.is_set():
                    break
                jitter = random.uniform(0.0, min(1.0, backoff * 0.2))
                await asyncio.sleep(min(self.reconnect_max_s, backoff) + jitter)
                backoff = min(self.reconnect_max_s, max(self.reconnect_min_s, backoff * 2))
        self.connection_state = "STOPPED"
        self._connected.clear()

    def _handle_message(self, message: str | bytes) -> None:
        if isinstance(message, bytes):
            message = message.decode("utf-8", errors="replace")
        try:
            payload = json.loads(message)
        except json.JSONDecodeError:
            return
        items = payload if isinstance(payload, list) else [payload]
        for item in items:
            if not isinstance(item, dict) or "bid" not in item or "ask" not in item:
                continue
            if item.get("channel") not in (None, "ticker"):
                continue
            if str(item.get("symbol", "")).upper() != self.api_symbol:
                continue
            try:
                bid = Decimal(str(item["bid"]))
                ask = Decimal(str(item["ask"]))
                market_ts = self._parse_timestamp(item.get("timestamp"))
                status = str(item.get("status", "OPEN"))
                quote = Quote(
                    symbol=self.symbol,
                    bid=bid,
                    ask=ask,
                    market_ts_ns=market_ts,
                    received_ts_ns=now_ns(),
                    status=status,
                    source="gmo_fx_ws",
                )
                self._status = status
                self._latest = quote
                if self.on_quote:
                    asyncio.create_task(self.on_quote(quote))
            except (ValueError, ArithmeticError) as exc:
                asyncio.create_task(
                    self._emit_event("parse_error", {"message": message[:500], "error": str(exc)})
                )

    @staticmethod
    def _parse_timestamp(value: Any) -> int:
        if value is None:
            return now_ns()
        if isinstance(value, (int, float)):
            return int(value * 1_000_000)
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            return int(datetime.fromisoformat(text).timestamp() * 1_000_000_000)
        except ValueError:
            return now_ns()

    def _api_symbol_for(self, symbol: str | None) -> tuple[str, str]:
        internal = (symbol or self.symbol).upper()
        if internal == self.symbol:
            return internal, self.api_symbol
        return internal, internal

    async def get_latest_quote(self, symbol: str | None = None) -> Quote | None:
        if self._latest is not None and (symbol is None or symbol.upper() == self.symbol):
            return self._latest
        internal, api_symbol = self._api_symbol_for(symbol)
        try:
            response = await self._client.get(
                f"{self.rest_url}/v1/ticker", params={"symbol": api_symbol}
            )
            response.raise_for_status()
            payload = response.json()
            if payload.get("status") != 0:
                raise MarketDataError(f"GMO ticker error: {payload}")
            for item in payload.get("data", []) or []:
                if str(item.get("symbol", "")).upper() == api_symbol:
                    return Quote(
                        symbol=internal,
                        bid=Decimal(str(item["bid"])),
                        ask=Decimal(str(item["ask"])),
                        market_ts_ns=self._parse_timestamp(item.get("timestamp")),
                        received_ts_ns=now_ns(),
                        status=str(item.get("status", "OPEN")),
                        source="gmo_fx_rest_ticker",
                    )
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise MarketDataError(f"failed to fetch GMO ticker: {exc}") from exc
        return None

    @staticmethod
    def _fx_trading_dates(days: int) -> list[str]:
        # GMO FX "date" follows the JST trading day starting 00:00.
        # Returns dates in YYYYMMDD format required by the FX KLine API.
        jst_now = datetime.now(tz=UTC) + timedelta(hours=9)
        today = jst_now.date()
        return [(today - timedelta(days=i)).strftime("%Y%m%d") for i in reversed(range(days))]

    async def get_historical_data(self, symbol: str, interval_s: int, limit: int) -> list[Candle]:
        if interval_s != 60:
            raise MarketDataError("GMO FX adapter currently supports 1-minute historical candles only")

        # Fetch enough calendar days to cover the requested number of bars.
        days = max(1, min(60, (limit // 200) + 2))
        dates = self._fx_trading_dates(days)
        rows_by_date: dict[str, dict[int, dict[str, Any]]] = {}
        try:
            for date in dates:
                rows_by_date[date] = await self._fetch_klines(date)
                await asyncio.sleep(0.2)
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise MarketDataError(f"failed to fetch GMO FX klines: {exc}") from exc

        candles: list[Candle] = []
        for date in dates:
            for open_time_ms, row in sorted(rows_by_date.get(date, {}).items()):
                # FX klines include both BID and ASK columns; we store close as
                # the ASK close (the price at which the market actually trades),
                # and keep bid_close/ask_close for indicator consistency.
                candles.append(
                    Candle(
                        symbol=self.symbol,
                        interval_s=60,
                        open_time_ns=open_time_ms * 1_000_000,
                        open=Decimal(str(row["bid"])),  # FX open is BID
                        high=Decimal(str(row["high"])),
                        low=Decimal(str(row["low"])),
                        close=Decimal(str(row["ask"])),  # FX close is ASK
                        tick_count=0,
                        complete=True,
                        source="gmo_fx_rest",
                        bid_close=Decimal(str(row["bid"])),
                        ask_close=Decimal(str(row["ask"])),
                    )
                )
        return candles[-limit:]

    @staticmethod
    def _fx_trading_days(days: int) -> list[str]:
        # GMO FX "date" follows the JST trading day starting 00:00.
        jst_now = datetime.now(tz=UTC) + timedelta(hours=9)
        base = jst_now.date()
        return [(today - timedelta(days=i)).strftime("%Y%m%d") for i in reversed(range(days))]

    async def _fetch_klines(self, date: str) -> dict[int, dict[str, Any]]:
        # GMO FX requires a priceType parameter; we default to ASK for
        # backwards-compatibility with existing snapshot data, but the caller
        # can override.
        response = await self._client.get(
            f"{self.rest_url}/v1/klines",
            params={
                "symbol": self.api_symbol,
                "interval": "1min",
                "date": date,
                "priceType": "ASK",  # FX kline API mandatory parameter
            },
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") != 0:
            raise MarketDataError(f"GMO FX klines error: {payload}")
        result: dict[int, dict[str, Any]] = {}
        for item in payload.get("data", []) or []:
            open_time_ms = int(item["openTime"])
            result[open_time_ms] = item
        return result

    async def disconnect(self) -> None:
        self._stop.set()
        self._connected.clear()
        self._subscribed_symbol = None
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.close()
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None
        await self._client.aclose()
        self.connection_state = "STOPPED"
        await self._emit_event("disconnected", {"provider": self.provider_name})

    async def get_market_status(self, symbol: str | None = None) -> str:
        try:
            response = await self._client.get(f"{self.rest_url}/v1/status")
            response.raise_for_status()
            payload = response.json()
            if payload.get("status") != 0:
                raise MarketDataError(f"GMO status error: {payload}")
            status = str(payload.get("data", {}).get("status", "UNKNOWN"))
            self._status = status
            return status
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise MarketDataError(f"failed to fetch GMO status: {exc}") from exc
