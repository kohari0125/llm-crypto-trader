from __future__ import annotations

from decimal import Decimal

import pytest

from fx_experiment.indicators import (
    CandleBuilder,
    atr,
    bollinger,
    build_snapshot,
    compute_indicators,
    ema,
    macd,
    realized_volatility,
    recent_return,
    rsi,
    sma,
)
from fx_experiment.models import Quote


def test_sma_and_ema_require_enough_values():
    assert sma([1, 2, 3], 4) is None
    assert ema([1, 2, 3], 4) is None
    assert sma([1, 2, 3, 4], 2) == pytest.approx(3.5)
    # EMA seed is the SMA of the first `period` values.
    assert ema([1, 2, 3, 4], 4) == pytest.approx(2.5)
    assert ema([1, 2, 3, 4], 2) == pytest.approx(3.5)


def test_rsi_extremes_and_flat_series():
    rising = [float(i) for i in range(20)]
    assert rsi(rising, 14) == pytest.approx(100.0)
    flat = [150.0] * 20
    assert rsi(flat, 14) == pytest.approx(50.0)
    assert rsi([1.0] * 10, 14) is None


def test_bollinger_and_atr(history_factory):
    values = [150.0 + i * 0.01 for i in range(30)]
    bands = bollinger(values, 20, 2.0)
    assert bands is not None
    assert bands["lower"] < bands["middle"] < bands["upper"]
    assert bands["width"] > 0

    candles = history_factory(30)
    value = atr(candles, 14)
    assert value is not None and value > 0
    assert atr(candles[:5], 14) is None


def test_macd_and_realized_volatility(history_factory):
    candles = history_factory(80, step="0.005")
    values = [float(c.close) for c in candles]
    result = macd(values)
    assert result is not None
    line, signal, hist, history = result
    assert len(history) >= 9
    assert hist == pytest.approx(line - signal)
    assert realized_volatility(values, 5) is not None
    assert realized_volatility(values[:5], 5) is None


def test_compute_indicators_contains_expected_fields(history_factory):
    candles = history_factory(80)
    out = compute_indicators(candles, pip_size=0.01)
    assert out["bar_count"] == 80
    assert out["close"] == float(candles[-1].close)
    assert out["sma"]["15"] is not None
    assert out["ema"]["60"] is not None
    assert out["sma20"] is not None
    assert out["sma50"] is not None
    assert out["sma"]["20"] == out["sma20"]
    assert out["sma"]["50"] == out["sma50"]
    assert out["rsi14"] is not None
    assert out["atr14_pips"] is not None
    assert out["bollinger20"]["upper"] > out["bollinger20"]["lower"]
    assert out["macd"]["histogram"] is not None
    assert out["high_60"] >= out["low_60"]
    assert out["price_position_60"] is not None
    assert out["price_vs_sma20"] is not None
    assert out["trend_strength"] is not None


def test_compute_indicators_does_not_substitute_sma20_or_sma50(history_factory):
    candles = history_factory(10)
    out = compute_indicators(candles, pip_size=0.01)
    assert out["sma20"] is None
    assert out["sma50"] is None
    assert out["sma"]["20"] is None
    assert out["sma"]["50"] is None


def test_compute_indicators_volume_metrics(history_factory):
    candles = history_factory(30)
    candles = [
        type(c)(
            symbol=c.symbol,
            interval_s=c.interval_s,
            open_time_ns=c.open_time_ns,
            open=c.open,
            high=c.high,
            low=c.low,
            close=c.close,
            bid_close=c.bid_close,
            ask_close=c.ask_close,
            tick_count=c.tick_count,
            complete=c.complete,
            source=c.source,
            volume=float(i + 1),
        )
        for i, c in enumerate(candles)
    ]
    out = compute_indicators(candles, pip_size=0.01)
    assert out["volume_available"] is True
    assert out["volume_ratio_5"] is not None
    assert out["volume_zscore_15"] is not None

    without = compute_indicators(history_factory(30), pip_size=0.01)
    assert without["volume_available"] is False
    assert without["volume_ratio_5"] is None
    assert without["volume_zscore_15"] is None


def test_build_snapshot_flags_synthetic_and_mixed_sources(history_factory, quote_factory):
    candles = history_factory(30)
    synthetic = [
        type(c)(
            symbol=c.symbol,
            interval_s=c.interval_s,
            open_time_ns=c.open_time_ns,
            open=c.open,
            high=c.high,
            low=c.low,
            close=c.close,
            bid_close=c.bid_close,
            ask_close=c.ask_close,
            tick_count=c.tick_count,
            complete=c.complete,
            source="synthetic_history",
            volume=1.5,
        )
        for c in candles
    ]
    quote = quote_factory(ts_ns=60_000_000_000)
    snapshot = build_snapshot(
        quote=quote,
        candles=synthetic,
        ticks=[],
        origin_ns=60_000_000_000,
        target_ns=120_000_000_000,
        captured_at_ns=60_100_000_000,
        pip_size=0.01,
        lookback_candles=30,
        warmup_bars=5,
        market_status="OPEN",
    )
    assert snapshot["data_notes"]["data_quality"] == "mixed"
    assert snapshot["data_notes"]["volume"] is True
    assert snapshot["data_notes"]["volume_frac"] == 1.0
    assert "synthetic_history" in snapshot["data_notes"]["sources"]


def test_candle_builder_accumulates_volume():
    interval_ns = 60 * 1_000_000_000
    builder = CandleBuilder("USD_JPY", 60)

    def quote(mid: str, ts_ns: int, volume: float | None):
        value = Decimal(mid)
        return Quote(
            symbol="USD_JPY",
            bid=value - Decimal("0.001"),
            ask=value + Decimal("0.001"),
            market_ts_ns=ts_ns,
            received_ts_ns=ts_ns,
            source="test",
            volume=volume,
        )

    builder.on_quote(quote("150.000", interval_ns + 1_000_000_000, 2.0))
    builder.on_quote(quote("150.010", interval_ns + 2_000_000_000, None))
    builder.on_quote(quote("150.020", interval_ns + 3_000_000_000, 3.5))
    assert builder.current is not None
    assert builder.current.volume == pytest.approx(5.5)
    assert builder.current.tick_count == 3


def _quote(mid: str, ts_ns: int) -> Quote:
    value = Decimal(mid)
    return Quote(
        symbol="USD_JPY",
        bid=value - Decimal("0.001"),
        ask=value + Decimal("0.001"),
        market_ts_ns=ts_ns,
        received_ts_ns=ts_ns,
        source="test",
    )


def test_candle_builder_rolls_buckets_and_flushes():
    interval_ns = 60 * 1_000_000_000
    builder = CandleBuilder("USD_JPY", 60)
    assert builder.on_quote(_quote("150.000", interval_ns + 1_000_000_000)) is None
    assert builder.current is not None
    assert builder.current.open == Decimal("150.000")

    assert builder.on_quote(_quote("150.020", interval_ns + 2_000_000_000)) is None
    current = builder.current
    assert current is not None
    assert current.high == Decimal("150.020")
    assert current.low == Decimal("150.000")
    assert current.tick_count == 2

    finished = builder.on_quote(_quote("150.030", interval_ns * 2 + 1_000_000_000))
    assert finished is not None
    assert finished.complete is True
    assert finished.close == Decimal("150.020")
    assert builder.current is not None
    assert builder.current.open == Decimal("150.030")

    flushed = builder.flush(interval_ns * 3 + 1)
    assert flushed is not None and flushed.complete is True
    assert builder.current is None


def test_candle_builder_ignores_invalid_quotes():
    builder = CandleBuilder("USD_JPY", 60)
    invalid = Quote(
        symbol="USD_JPY",
        bid=Decimal("150.000"),
        ask=Decimal("150.003"),
        market_ts_ns=1,
        received_ts_ns=1,
        is_valid=False,
        anomaly_reason="test",
    )
    assert builder.on_quote(invalid) is None
    assert builder.current is None


def test_recent_return_uses_requested_window():
    ticks = [
        {"received_ts_ns": 0, "mid": "150.000"},
        {"received_ts_ns": 10_000_000_000, "mid": "150.010"},
        {"received_ts_ns": 20_000_000_000, "mid": "150.030"},
    ]
    # 10s window ending at 20s compares 20s against 10s.
    assert recent_return(ticks, 20_000_000_000, 10.0) == pytest.approx(20.0 / 150010.0)
    assert recent_return([], 0, 1.0) is None
    assert recent_return(ticks, -1, 1.0) is None


def test_build_snapshot_is_fixed_and_reports_data_quality(history_factory, quote_factory):
    candles = history_factory(80)
    quote = quote_factory(ts_ns=60_000_000_000)
    ticks = [
        {"received_ts_ns": 50_000_000_000, "mid": "150.000"},
        {"received_ts_ns": 60_000_000_000, "mid": "150.010"},
    ]
    snapshot = build_snapshot(
        quote=quote,
        candles=candles,
        ticks=ticks,
        origin_ns=60_000_000_000,
        target_ns=120_000_000_000,
        captured_at_ns=60_100_000_000,
        pip_size=0.01,
        lookback_candles=60,
        warmup_bars=60,
        market_status="OPEN",
    )
    assert snapshot["schema_version"] == 1
    assert snapshot["origin_ns"] == 60_000_000_000
    assert snapshot["target_ns"] == 120_000_000_000
    assert len(snapshot["candles"]) == 60
    assert snapshot["candles"][0]["t"] == candles[20].open_time_ns // 1_000_000_000
    assert snapshot["quote"]["mid"] == pytest.approx(150.0015)
    assert snapshot["data_notes"]["volume"] is False
    assert snapshot["data_notes"]["data_quality"] == "real"
    assert snapshot["data_notes"]["real_frac"] == 1.0
    assert snapshot["data_notes"]["last_closed_candle_open_time_ns"] == candles[-1].open_time_ns
    assert "rsi14" in snapshot["indicators"]


class _MockFieldSpec:
    """Minimal mock matching RoleFieldSpec's interface for testing."""

    def __init__(self, name: str, path: str) -> None:
        self.name = name
        self.path = path


def test_build_role_minimal_snapshot_simple_fields():
    """Test extracting top-level fields from snapshot."""
    from fx_experiment.indicators import build_role_minimal_snapshot

    snapshot = {
        "quote": {"mid": 150.0015, "spread": 0.003},
        "returns": {"5s": 0.01, "60s": 0.02},
        "indicators": {"rsi14": 55.2},
    }
    fields = [_MockFieldSpec("Mid", "quote.mid"), _MockFieldSpec("Spread", "quote.spread")]
    result = build_role_minimal_snapshot(snapshot, fields)
    assert result == {"quote": {"mid": 150.0015, "spread": 0.003}}


def test_build_role_minimal_snapshot_nested_fields():
    """Test extracting nested fields from snapshot."""
    from fx_experiment.indicators import build_role_minimal_snapshot

    snapshot = {
        "indicators": {
            "macd": {"line": 0.5, "signal": 0.3, "histogram": 0.2},
            "realized_volatility": {"5": 0.001},
        },
        "quote": {"mid": 12000000.0, "spread": 2.0},
        "returns": {"5s": 0.001, "60s": 0.002},
    }
    fields = [
        _MockFieldSpec("MACD line", "indicators.macd.line"),
        _MockFieldSpec("MACD signal", "indicators.macd.signal"),
        _MockFieldSpec("Vol 5s", "indicators.realized_volatility.5"),
    ]
    result = build_role_minimal_snapshot(snapshot, fields)
    assert result == {
        "indicators": {
            "macd": {"line": 0.5, "signal": 0.3},
            "realized_volatility": {"5": 0.001},
        },
    }


def test_build_role_minimal_snapshot_missing_fields_become_none():
    """Test that missing fields become None values, preserving structure."""
    from fx_experiment.indicators import build_role_minimal_snapshot

    snapshot = {
        "indicators": {"rsi14": 55.2},
        "quote": {"mid": 150.0},
    }
    fields = [
        _MockFieldSpec("RSI", "indicators.rsi14"),
        _MockFieldSpec("Missing field", "indicators.macd.line"),
        _MockFieldSpec("Also missing", "returns.5s"),
    ]
    result = build_role_minimal_snapshot(snapshot, fields)
    assert result == {
        "indicators": {"rsi14": 55.2, "macd": {"line": None}},
        "returns": {"5s": None},
    }


def test_build_role_minimal_snapshot_empty_fields_returns_full():
    """Test backward compatibility: empty fields returns full snapshot."""
    from fx_experiment.indicators import build_role_minimal_snapshot

    snapshot = {"a": 1, "b": 2}
    result = build_role_minimal_snapshot(snapshot, [])
    assert result == snapshot


def test_build_role_minimal_snapshot_empty_input():
    """Test that empty snapshot with no matching fields works."""
    from fx_experiment.indicators import build_role_minimal_snapshot

    result = build_role_minimal_snapshot({}, [])
    assert result == {}
