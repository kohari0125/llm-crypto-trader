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


class GmoCryptoAdapter(MarketAdapter):
    """GMO Coin crypto Public API adapter (REST klines/status + ticker WebSocket).

    GMO Coin's public crypto API identifies markets with symbols such as
    ``BTC`` (BTC/JPY).  The experiment may use a different internal symbol
    (for example ``BTCUSD``), so ``api_symbol`` is the symbol sent to GMO and
    ``symbol`` is the symbol recorded in quotes, candles, and SQLite.
    """

    provider_name = "gmo_crypto"

    def __init__(
        self,
        *,
        rest_url: str = "https://api.coin.z.com/public",
        ws_url: str = "wss://api.coin.z.com/ws/public/v1",
        symbol: str = "BTCUSD",
        api_symbol: str | None = "BTC",
        reconnect_min_s: float = 1.0,
        reconnect_max_s: float = 30.0,
        timeout_s: float = 15.0,
        control_min_interval_s: float = 1.0,
        rest_fallback_interval_s: float = 2.0,
        ws_stale_after_s: float = 10.0,
    ) -> None:
        super().__init__()
        self.rest_url = rest_url.rstrip("/")
        self.ws_url = ws_url
        self.symbol = symbol.upper()
        self.api_symbol = (api_symbol or symbol).upper()
        self._api_symbol_explicit = api_symbol is not None
        self.reconnect_min_s = reconnect_min_s
        self.reconnect_max_s = reconnect_max_s
        self.timeout_s = timeout_s
        # GMO limits subscribe/unsubscribe to once per second per IP.
        self.control_min_interval_s = max(0.0, control_min_interval_s)
        self.rest_fallback_interval_s = max(0.0, rest_fallback_interval_s)
        self.ws_stale_after_s = max(0.0, ws_stale_after_s)
        self._client = httpx.AsyncClient(timeout=timeout_s)
        self._task: asyncio.Task[None] | None = None
        self._poll_task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._connected = asyncio.Event()
        self._ws: Any = None
        self._send_lock = asyncio.Lock()
        self._last_control_at = 0.0
        self._subscribed_symbol: str | None = None
        self._status = "CLOSED"
        self._last_ws_quote_at: float | None = None
        self._fallback_active = False
        self._fallback_error: str | None = None

    async def connect(self) -> None:
        if self._task and not self._task.done():
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._run_ws(), name="gmo-crypto-ws")
        if self.rest_fallback_interval_s > 0:
            self._poll_task = asyncio.create_task(
                self._run_rest_fallback(), name="gmo-crypto-rest-fallback"
            )
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._connected.wait(), timeout=5.0)

    async def subscribe(self, symbol: str) -> None:
        self.symbol = symbol.upper()
        if not self._api_symbol_explicit:
            self.api_symbol = self.symbol
        if self._ws is not None and self.connection_state == "OPEN":
            await self._send_subscribe()

    async def _send_control(self, payload: dict[str, Any]) -> None:
        """Send a subscribe/unsubscribe command respecting GMO's 1/s/IP limit."""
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
                    {
                        "command": "unsubscribe",
                        "channel": "ticker",
                        "symbol": self._subscribed_symbol,
                    }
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
                    source="gmo_ws",
                    volume=self._parse_volume(item.get("volume")),
                )
                self._status = status
                self._latest = quote
                self._last_ws_quote_at = time.monotonic()
                if self._fallback_active:
                    self._fallback_active = False
                    self._fallback_error = None
                    asyncio.create_task(
                        self._emit_event(
                            "rest_fallback_recovered",
                            {"connection_id": self.connection_id},
                        )
                    )
                if self.on_quote:
                    asyncio.create_task(self.on_quote(quote))
            except (ValueError, ArithmeticError) as exc:
                asyncio.create_task(
                    self._emit_event("parse_error", {"message": message[:500], "error": str(exc)})
                )

    @staticmethod
    def _parse_volume(value: Any) -> float | None:
        """Return the source-provided volume, or None when it is absent/invalid.

        Never fabricate a real-market volume: if the exchange did not publish
        one, the caller must see ``None`` rather than a synthetic estimate.
        """
        if value is None or isinstance(value, bool):
            return None
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return None
        if parsed < 0 or parsed != parsed:
            return None
        return parsed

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
        """Return (internal symbol, GMO API symbol) for a request."""
        internal = (symbol or self.symbol).upper()
        if internal == self.symbol:
            return internal, self.api_symbol
        return internal, internal

    def _ws_is_fresh(self) -> bool:
        if self._last_ws_quote_at is None:
            return False
        return (time.monotonic() - self._last_ws_quote_at) < self.ws_stale_after_s

    async def _fetch_rest_quote(self, internal: str, api_symbol: str) -> Quote | None:
        """Always hit the REST ticker endpoint and map the result internally."""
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
                        # The ticker payload has no status field; the service's
                        # status loop supplies exchange status separately.
                        status="OPEN",
                        source="gmo_rest_ticker",
                        volume=self._parse_volume(item.get("volume")),
                    )
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise MarketDataError(f"failed to fetch GMO ticker: {exc}") from exc
        return None

    async def _run_rest_fallback(self) -> None:
        """Poll the REST ticker while the WebSocket is not delivering quotes.

        GMO's public WebSocket can connect successfully without sending ticker
        frames. The REST ticker keeps foreground live runs usable; polling
        stops automatically once fresh WebSocket quotes arrive and resumes if
        those quotes go stale.
        """
        while not self._stop.is_set():
            if not self._ws_is_fresh():
                await self._poll_rest_once()
            try:
                await asyncio.wait_for(
                    self._stop.wait(), timeout=self.rest_fallback_interval_s
                )
            except asyncio.TimeoutError:
                continue

    async def _poll_rest_once(self) -> None:
        if self._ws_is_fresh():
            return
        try:
            quote = await self._fetch_rest_quote(self.symbol, self.api_symbol)
        except MarketDataError as exc:
            message = str(exc)
            if self._fallback_error != message:
                self._fallback_error = message
                await self._emit_event(
                    "rest_fallback_error",
                    {"symbol": self.symbol, "api_symbol": self.api_symbol, "error": message},
                )
            return
        if quote is None or self._ws_is_fresh():
            return
        if not self._fallback_active:
            self._fallback_active = True
            self._fallback_error = None
            await self._emit_event(
                "rest_fallback_started",
                {
                    "symbol": self.symbol,
                    "api_symbol": self.api_symbol,
                    "interval_s": self.rest_fallback_interval_s,
                    "source": quote.source,
                },
            )
        self._latest = quote
        if self.on_quote:
            await self.on_quote(quote)

    async def get_latest_quote(self, symbol: str | None = None) -> Quote | None:
        if self._latest is not None and (symbol is None or symbol.upper() == self.symbol):
            return self._latest
        internal, api_symbol = self._api_symbol_for(symbol)
        return await self._fetch_rest_quote(internal, api_symbol)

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

    @staticmethod
    def _trading_dates(days: int) -> list[str]:
        # GMO's public kline "date" follows the JST trading day starting 06:00.
        jst_now = datetime.now(tz=UTC) + timedelta(hours=9)
        if jst_now.hour < 6:
            trading_date = jst_now.date() - timedelta(days=1)
        else:
            trading_date = jst_now.date()
        return [(trading_date - timedelta(days=i)).strftime("%Y%m%d") for i in reversed(range(days))]

    async def _fetch_klines(self, date: str) -> dict[int, dict[str, Any]]:
        response = await self._client.get(
            f"{self.rest_url}/v1/klines",
            params={
                "symbol": self.api_symbol,
                "interval": "1min",
                "date": date,
            },
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") != 0:
            raise MarketDataError(f"GMO klines error: {payload}")
        result: dict[int, dict[str, Any]] = {}
        for item in payload.get("data", []) or []:
            open_time_ms = int(item["openTime"])
            result[open_time_ms] = item
        return result

    async def get_historical_data(self, symbol: str, interval_s: int, limit: int) -> list[Candle]:
        if interval_s != 60:
            raise MarketDataError("GMO adapter currently supports 1-minute historical candles only")

        # Fetch enough trading days to cover the requested number of bars.
        days = max(1, min(7, (limit // 500) + 2))
        dates = self._trading_dates(days)
        rows_by_date: dict[str, dict[int, dict[str, Any]]] = {}
        try:
            for date in dates:
                rows_by_date[date] = await self._fetch_klines(date)
                await asyncio.sleep(0.2)
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise MarketDataError(f"failed to fetch GMO klines: {exc}") from exc

        candles: list[Candle] = []
        for date in dates:
            for open_time_ms, row in sorted(rows_by_date.get(date, {}).items()):
                candles.append(
                    Candle(
                        symbol=self.symbol,
                        interval_s=60,
                        open_time_ns=open_time_ms * 1_000_000,
                        open=Decimal(str(row["open"])),
                        high=Decimal(str(row["high"])),
                        low=Decimal(str(row["low"])),
                        close=Decimal(str(row["close"])),
                        tick_count=0,
                        complete=True,
                        source="gmo_crypto_rest",
                        volume=self._parse_volume(row.get("volume")),
                    )
                )
        return candles[-limit:]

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
        if self._poll_task:
            self._poll_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._poll_task
            self._poll_task = None
        await self._client.aclose()
        self.connection_state = "STOPPED"
        await self._emit_event("disconnected", {"provider": self.provider_name})
