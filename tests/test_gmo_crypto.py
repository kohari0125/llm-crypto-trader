from __future__ import annotations

import asyncio
import json
from decimal import Decimal

import httpx
import pytest

from fx_experiment.market.gmo_crypto import GmoCryptoAdapter


class FakeWebSocket:
    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send(self, payload: str) -> None:
        self.sent.append(payload)


@pytest.fixture
async def adapter():
    instance = GmoCryptoAdapter(control_min_interval_s=0.0)
    yield instance
    await instance._client.aclose()


def _use_mock_client(adapter: GmoCryptoAdapter, handler) -> None:
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_gmo_defaults_use_crypto_public_endpoints():
    adapter = GmoCryptoAdapter()
    assert adapter.ws_url == "wss://api.coin.z.com/ws/public/v1"
    assert adapter.rest_url == "https://api.coin.z.com/public"
    assert adapter.symbol == "BTCUSD"
    assert adapter.api_symbol == "BTC"
    assert adapter.control_min_interval_s == 1.0


async def test_subscribe_maps_internal_symbol_to_gmo_symbol(adapter):
    ws = FakeWebSocket()
    adapter._ws = ws
    adapter.connection_state = "OPEN"
    adapter._subscribed_symbol = None

    await adapter.subscribe("BTCUSD")
    await adapter.subscribe("BTCUSD")
    assert len(ws.sent) == 1
    payload = json.loads(ws.sent[0])
    assert payload == {"command": "subscribe", "channel": "ticker", "symbol": "BTC"}


async def test_symbol_change_unsubscribes_then_subscribes():
    adapter = GmoCryptoAdapter(symbol="BTC", api_symbol=None, control_min_interval_s=0.0)
    try:
        ws = FakeWebSocket()
        adapter._ws = ws
        adapter.connection_state = "OPEN"
        adapter._subscribed_symbol = "BTC"
        adapter._last_control_at = 0.0

        await adapter.subscribe("ETH")
        commands = [json.loads(payload) for payload in ws.sent]
        assert commands == [
            {"command": "unsubscribe", "channel": "ticker", "symbol": "BTC"},
            {"command": "subscribe", "channel": "ticker", "symbol": "ETH"},
        ]
    finally:
        await adapter._client.aclose()


async def test_ticker_message_emits_internal_quote(adapter):
    received = []

    async def on_quote(quote):
        received.append(quote)

    adapter.on_quote = on_quote
    adapter._handle_message(
        json.dumps(
            {
                "channel": "ticker",
                "symbol": "BTC",
                "bid": "12250000",
                "ask": "12250598",
                "timestamp": "2026-01-02T03:04:05.000Z",
            }
        )
    )
    # _handle_message schedules the callback on the running loop.
    await asyncio.sleep(0)
    assert len(received) == 1
    quote = received[0]
    assert quote.symbol == "BTCUSD"
    assert quote.bid == Decimal("12250000")
    assert quote.ask == Decimal("12250598")
    assert quote.spread_pips(1.0) == pytest.approx(598.0)
    assert quote.status == "OPEN"
    assert adapter.latest_quote is quote


async def test_non_ticker_and_wrong_symbol_are_ignored(adapter):
    adapter._handle_message(json.dumps({"channel": "ticker", "symbol": "ETH", "bid": "1", "ask": "2"}))
    adapter._handle_message("not-json")
    adapter._handle_message(json.dumps({"channel": "orderbook", "symbol": "BTC"}))
    assert adapter.latest_quote is None


async def test_rest_ticker_uses_api_symbol_and_returns_internal_symbol(adapter):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/public/v1/ticker"
        assert request.url.params["symbol"] == "BTC"
        return httpx.Response(
            200,
            json={
                "status": 0,
                "data": [
                    {
                        "ask": "12250598",
                        "bid": "12250000",
                        "high": "12309102",
                        "last": "12252001",
                        "low": "12180188",
                        "symbol": "BTC",
                        "timestamp": "2026-11-01T12:58:25.869Z",
                        "volume": "26.36469",
                    }
                ],
            },
        )

    await adapter._client.aclose()
    _use_mock_client(adapter, handler)
    quote = await adapter.get_latest_quote("BTCUSD")
    assert quote is not None
    assert quote.symbol == "BTCUSD"
    assert quote.bid == Decimal("12250000")
    assert quote.ask == Decimal("12250598")
    assert quote.source == "gmo_rest_ticker"
    assert quote.volume == pytest.approx(26.36469)


async def test_klines_use_single_ohlc_series_without_price_type(adapter):
    dates = adapter._trading_dates(2)
    requested_dates: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/public/v1/klines"
        assert request.url.params["symbol"] == "BTC"
        assert request.url.params["interval"] == "1min"
        assert "priceType" not in request.url.params
        date = request.url.params["date"]
        requested_dates.append(date)
        if date != dates[-1]:
            return httpx.Response(200, json={"status": 0, "data": []})
        return httpx.Response(
            200,
            json={
                "status": 0,
                "data": [
                    {
                        "openTime": "1793480400000",
                        "open": "12200294",
                        "high": "12201000",
                        "low": "12190000",
                        "close": "12190640",
                        "volume": "0.42906",
                    },
                    {
                        "openTime": "1793480460000",
                        "open": "12190640",
                        "high": "12195000",
                        "low": "12180188",
                        "close": "12181535",
                        "volume": "0.082",
                    },
                ],
            },
        )

    await adapter._client.aclose()
    _use_mock_client(adapter, handler)
    candles = await adapter.get_historical_data("BTCUSD", 60, 2)
    assert requested_dates == dates
    assert len(candles) == 2
    assert candles[0].symbol == "BTCUSD"
    assert candles[0].open == Decimal("12200294")
    assert candles[0].close == Decimal("12190640")
    assert candles[0].source == "gmo_crypto_rest"
    assert candles[0].bid_close is None
    assert candles[0].ask_close is None
    assert candles[0].volume == pytest.approx(0.42906)
    assert candles[1].volume == pytest.approx(0.082)


async def test_missing_volume_is_not_fabricated(adapter):
    adapter._handle_message(
        json.dumps(
            {
                "channel": "ticker",
                "symbol": "BTC",
                "bid": "12250000",
                "ask": "12250598",
                "timestamp": "2026-01-02T03:04:05.000Z",
            }
        )
    )
    await asyncio.sleep(0)
    assert adapter.latest_quote is not None
    assert adapter.latest_quote.volume is None


async def test_market_status(adapter):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/public/v1/status"
        return httpx.Response(200, json={"status": 0, "data": {"status": "OPEN"}})

    await adapter._client.aclose()
    _use_mock_client(adapter, handler)
    assert await adapter.get_market_status() == "OPEN"
