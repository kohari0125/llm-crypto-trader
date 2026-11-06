from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from .models import Candle, Quote


# --------------------------------------------------------------------------- #
# Indicator primitives
# --------------------------------------------------------------------------- #

def _clean(value: float | None) -> float | None:
    if value is None:
        return None
    if not math.isfinite(value):
        return None
    return round(value, 10)


def sma(values: Sequence[float], period: int) -> float | None:
    if period <= 0 or len(values) < period:
        return None
    return sum(values[-period:]) / period


def ema(values: Sequence[float], period: int) -> float | None:
    if period <= 0 or len(values) < period:
        return None
    alpha = 2.0 / (period + 1.0)
    current = sum(values[:period]) / period
    for value in values[period:]:
        current = alpha * value + (1.0 - alpha) * current
    return current


def rsi(values: Sequence[float], period: int = 14) -> float | None:
    if len(values) < period + 1:
        return None
    gains: list[float] = []
    losses: list[float] = []
    for prev, cur in zip(values[-period - 1 : -1], values[-period:]):
        change = cur - prev
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def macd(
    values: Sequence[float], fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[float, float, float, list[float]] | None:
    if len(values) < slow + signal:
        return None
    # Compute the EMA of the price series incrementally so MACD history is available.
    def ema_series(series: Sequence[float], period: int) -> list[float]:
        alpha = 2.0 / (period + 1.0)
        seed = sum(series[:period]) / period
        out = [seed]
        for value in series[period:]:
            seed = alpha * value + (1.0 - alpha) * seed
            out.append(seed)
        return out

    fast_series = ema_series(values, fast)
    slow_series = ema_series(values, slow)
    offset = len(fast_series) - len(slow_series)
    macd_values = [fast_series[i + offset] - slow_series[i] for i in range(len(slow_series))]
    if len(macd_values) < signal:
        return None
    signal_series = ema_series(macd_values, signal)
    macd_line = macd_values[-1]
    signal_line = signal_series[-1]
    return macd_line, signal_line, macd_line - signal_line, macd_values


def true_range(prev_close: float, candle: Candle) -> float:
    high = float(candle.high)
    low = float(candle.low)
    return max(high - low, abs(high - prev_close), abs(low - prev_close))


def atr(candles: Sequence[Candle], period: int = 14) -> float | None:
    if len(candles) < period + 1:
        return None
    ranges = [
        true_range(float(candles[i - 1].close), candles[i]) for i in range(len(candles) - period, len(candles))
    ]
    return sum(ranges) / period


def bollinger(values: Sequence[float], period: int = 20, num_std: float = 2.0) -> dict[str, float] | None:
    if len(values) < period:
        return None
    window = values[-period:]
    middle = sum(window) / period
    variance = sum((v - middle) ** 2 for v in window) / period
    std = math.sqrt(variance)
    upper = middle + num_std * std
    lower = middle - num_std * std
    return {
        "middle": middle,
        "upper": upper,
        "lower": lower,
        "width": (upper - lower) / middle if middle else 0.0,
    }


def roc(values: Sequence[float], period: int) -> float | None:
    if len(values) < period + 1:
        return None
    base = values[-period - 1]
    if base == 0:
        return None
    return (values[-1] - base) / base


def realized_volatility(values: Sequence[float], period: int) -> float | None:
    if len(values) < period + 1:
        return None
    returns = [math.log(values[i] / values[i - 1]) for i in range(len(values) - period, len(values)) if values[i - 1] > 0 and values[i] > 0]
    if len(returns) < 2:
        return None
    return statistics.stdev(returns)


def compute_indicators(candles: Sequence[Candle], pip_size: float, lookbacks: Sequence[int] = (5, 15, 30, 60)) -> dict[str, Any]:
    closes = [float(c.close) for c in candles]
    result: dict[str, Any] = {
        "version": "1",
        "bar_count": len(candles),
        "pip_size": pip_size,
        "close": closes[-1] if closes else None,
    }
    if not closes:
        return result

    sma_values = {str(p): _clean(sma(closes, p)) for p in lookbacks}
    ema_values = {str(p): _clean(ema(closes, p)) for p in lookbacks if p <= len(closes)}
    roc_values = {str(p): _clean(roc(closes, p)) for p in lookbacks}
    vol_values = {str(p): _clean(realized_volatility(closes, p)) for p in lookbacks}
    # Genuine 20/50-bar moving averages used by the trend role. These are always
    # emitted (None when data is thin) so roles never silently see a substituted
    # SMA30/SMA60.
    sma20 = sma(closes, 20)
    sma50 = sma(closes, 50)
    sma_values["20"] = _clean(sma20)
    sma_values["50"] = _clean(sma50)

    result.update(
        {
            "sma": sma_values,
            "sma20": _clean(sma20),
            "sma50": _clean(sma50),
            "ema": ema_values,
            "roc": roc_values,
            "realized_volatility": vol_values,
            "rsi14": _clean(rsi(closes, 14)),
            "atr14": _clean(atr(candles, 14)),
            "bollinger20": None,
            "macd": None,
        }
    )
    if result["atr14"] is not None:
        result["atr14_pips"] = round(result["atr14"] / pip_size, 4)
    boll = bollinger(closes, 20, 2.0)
    if boll:
        result["bollinger20"] = {k: _clean(v) for k, v in boll.items()}
    macd_result = macd(closes)
    if macd_result:
        macd_line, signal_line, hist, _ = macd_result
        result["macd"] = {
            "line": _clean(macd_line),
            "signal": _clean(signal_line),
            "histogram": _clean(hist),
            "histogram_pips": round(hist / pip_size, 4) if pip_size else None,
        }
    high_window = closes[-min(len(closes), 60) :]
    high_60 = max(high_window)
    low_60 = min(high_window)
    result["high_60"] = _clean(high_60)
    result["low_60"] = _clean(low_60)
    result["range_60_pips"] = round((high_60 - low_60) / pip_size, 4) if pip_size else None
    if sma20 is not None:
        result["price_vs_sma20"] = _clean((closes[-1] - sma20) / sma20)
    else:
        result["price_vs_sma20"] = None
    if sma20 is not None and sma50 is not None:
        result["trend_strength"] = _clean((sma20 - sma50) / sma50)
    else:
        result["trend_strength"] = None
    if high_60 > low_60:
        result["price_position_60"] = _clean((closes[-1] - low_60) / (high_60 - low_60))
    else:
        result["price_position_60"] = 0.5

    volumes = [float(c.volume) for c in candles if c.volume is not None]
    result["volume_ratio_5"] = None
    result["volume_zscore_15"] = None
    result["volume_available"] = len(volumes) > 0
    if len(volumes) >= 5:
        recent = volumes[-5:]
        baseline = sum(recent[:-1]) / (len(recent) - 1)
        if baseline > 0:
            result["volume_ratio_5"] = _clean(recent[-1] / baseline)
    if len(volumes) >= 5:
        window = volumes[-15:]
        mean = sum(window) / len(window)
        variance = sum((v - mean) ** 2 for v in window) / len(window)
        stdev = math.sqrt(variance)
        if stdev > 0:
            result["volume_zscore_15"] = _clean((window[-1] - mean) / stdev)
    return result


def _split_path(path: str) -> list[str]:
    """Split a role field path into the segments used to walk the snapshot.

    Return-window labels such as ``returns.0.5s`` are stored as a single *flat*
    key in the snapshot (the decimal window becomes part of the key name), so the
    part after ``returns.`` is kept as one key. Every other dotted path splits
    normally. Keeping the flat key is what makes ``0.5s`` values resolvable at
    all -- a naive ``split(".")`` would look for ``returns -> 0 -> 5s`` and find
    nothing.
    """
    parts = path.split(".")
    if parts and parts[0] == "returns" and len(parts) >= 2:
        return [parts[0], ".".join(parts[1:])]
    return parts


def _resolve_dot_path(obj: Any, path: str) -> Any:
    """Follow a role field path in a nested dict, returning None if missing."""
    current = obj
    for key in _split_path(path):
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return None
    return current


def build_role_minimal_snapshot(snapshot: dict[str, Any], fields: list["RoleFieldSpec"]) -> dict[str, Any]:
    """Extract only the fields specified by *fields* from *snapshot*.

    Uses dot-separated paths to reach nested keys (e.g.
    'indicators.realized_volatility.5').  Missing keys become None values
    so that deterministic structure is preserved even when data is thin.

    When *fields* is empty, the full snapshot is returned (backward-compatible).
    """
    result, _ = build_role_snapshot_with_missing(snapshot, fields)
    return result


def build_role_snapshot_with_missing(
    snapshot: dict[str, Any], fields: list["RoleFieldSpec"]
) -> tuple[dict[str, Any], list[str]]:
    """Like :func:`build_role_minimal_snapshot`, but also report missing paths.

    Returns ``(role_snapshot, missing_field_paths)``. A path is missing when its
    resolved value is ``None`` because the underlying data was unavailable.
    Callers use this to surface data gaps to the LLM instead of silently
    handing it ``null``s.
    """
    if not fields:
        return snapshot, []

    result: dict[str, Any] = {}
    missing: list[str] = []
    for spec in fields:
        value = _resolve_dot_path(snapshot, spec.path)
        if value is None:
            missing.append(spec.path)
        keys = _split_path(spec.path)
        current = result
        for key in keys[:-1]:
            current = current.setdefault(key, {})
        current[keys[-1]] = value
    return result, missing


# --------------------------------------------------------------------------- #
# Candle builder
# --------------------------------------------------------------------------- #

def _add_volume(current: float | None, delta: float | None) -> float | None:
    if delta is None:
        return current
    if current is None:
        return delta
    return current + delta


class CandleBuilder:
    def __init__(self, symbol: str, interval_s: int) -> None:
        self.symbol = symbol
        self.interval_s = interval_s
        self.interval_ns = interval_s * 1_000_000_000
        self.current: Candle | None = None

    def on_quote(self, quote: Quote) -> Candle | None:
        if not quote.is_valid:
            return None
        bucket = (quote.market_ts_ns // self.interval_ns) * self.interval_ns
        if self.current is None:
            self.current = Candle(
                symbol=self.symbol,
                interval_s=self.interval_s,
                open_time_ns=bucket,
                open=quote.mid,
                high=quote.mid,
                low=quote.mid,
                close=quote.mid,
                tick_count=1,
                complete=False,
                source="live",
                bid_close=quote.bid,
                ask_close=quote.ask,
                volume=quote.volume,
            )
            return None
        if bucket < self.current.open_time_ns:
            return None
        if bucket > self.current.open_time_ns:
            finished = self.current
            finished.complete = True
            self.current = Candle(
                symbol=self.symbol,
                interval_s=self.interval_s,
                open_time_ns=bucket,
                open=quote.mid,
                high=quote.mid,
                low=quote.mid,
                close=quote.mid,
                tick_count=1,
                complete=False,
                source="live",
                bid_close=quote.bid,
                ask_close=quote.ask,
                volume=quote.volume,
            )
            return finished
        cur = self.current
        cur.high = max(cur.high, quote.mid)
        cur.low = min(cur.low, quote.mid)
        cur.close = quote.mid
        cur.bid_close = quote.bid
        cur.ask_close = quote.ask
        cur.tick_count += 1
        cur.volume = _add_volume(cur.volume, quote.volume)
        return None

    def flush(self, now_ns: int) -> Candle | None:
        if self.current is None:
            return None
        if (now_ns // self.interval_ns) * self.interval_ns > self.current.open_time_ns:
            finished = self.current
            finished.complete = True
            self.current = None
            return finished
        return None

    @property
    def partial(self) -> Candle | None:
        return self.current


# --------------------------------------------------------------------------- #
# Snapshot building
# --------------------------------------------------------------------------- #

def _tick_mid(tick: dict[str, Any]) -> float:
    return float(tick["mid"])


def recent_return(ticks: Sequence[dict[str, Any]], as_of_ns: int, window_s: float) -> float | None:
    if not ticks:
        return None
    eligible = [t for t in ticks if int(t["received_ts_ns"]) <= as_of_ns]
    if not eligible:
        return None
    last = eligible[-1]
    cutoff = as_of_ns - int(window_s * 1_000_000_000)
    earlier = [t for t in eligible if int(t["received_ts_ns"]) <= cutoff]
    base = earlier[-1] if earlier else eligible[0]
    base_mid = _tick_mid(base)
    if base_mid == 0:
        return None
    return (_tick_mid(last) - base_mid) / base_mid


def _attach_horizon_volatility(
    indicators: dict[str, Any],
    candles: Sequence[Candle],
    origin_ns: int,
    target_ns: int,
    pip_size: float,
) -> None:
    """Attach the horizon-matched realized volatility to the indicator dict.

    ``realized_volatility`` is a per-candle standard deviation (each candle spans
    ``interval_s`` seconds). The prediction is made over the forward horizon
    ``H = target_ns - origin_ns``, so the per-candle sigma is scaled by
    ``sqrt(H / interval_s)`` (diffusion of independent per-bar returns) to give the
    standard deviation of the return *over the prediction horizon* -- the
    volatility the Aggressiveness policy normalizes against.

    Unlike the estimator's horizon-matched value (``None`` unless ``H`` equals the
    candle interval), this is defined whenever a per-candle sigma and a candle
    interval are available, so it can serve as the normalization basis at any
    horizon.
    """
    rv = indicators.get("realized_volatility") or {}
    per_candle = None
    for key in ("60", "30", "15", "5"):
        value = rv.get(key)
        if value is not None:
            per_candle = value
            break
    interval_s = candles[-1].interval_s if candles else None
    horizon_s = (target_ns - origin_ns) / 1_000_000_000
    vol = None
    if per_candle is not None and interval_s and horizon_s > 0 and interval_s > 0:
        scaled = float(per_candle) * math.sqrt(horizon_s / float(interval_s))
        if math.isfinite(scaled) and scaled > 0:
            vol = round(scaled, 10)
    indicators["horizon_volatility"] = vol
    if vol is not None and pip_size:
        close = indicators.get("close")
        if close:
            indicators["horizon_vol_pips"] = round(vol * float(close) / float(pip_size), 4)


def build_snapshot(
    *,
    quote: Quote,
    candles: Sequence[Candle],
    ticks: Sequence[dict[str, Any]],
    origin_ns: int,
    target_ns: int,
    captured_at_ns: int,
    pip_size: float,
    lookback_candles: int,
    warmup_bars: int,
    market_status: str,
) -> dict[str, Any]:
    selected = list(candles)[-lookback_candles:]
    indicators = compute_indicators(selected, pip_size)
    _attach_horizon_volatility(indicators, selected, origin_ns, target_ns, pip_size)
    candle_payload = [
        {
            "t": c.open_time_ns // 1_000_000_000,
            "o": float(c.open),
            "h": float(c.high),
            "l": float(c.low),
            "c": float(c.close),
            "n": c.tick_count,
            "v": c.volume,
            "interval_s": c.interval_s,
        }
        for c in selected
    ]
    quote_age_ms = max(0.0, (captured_at_ns - quote.received_ts_ns) / 1_000_000)
    returns: dict[str, float | None] = {
        f"{w:g}s": (lambda v: None if v is None else round(v, 10))(recent_return(ticks, origin_ns, w))
        for w in (0.5, 1.0, 5.0, 15.0, 60.0)
    }
    sources = [quote.source, *(c.source for c in selected)]
    real_sources = [s for s in sources if not str(s).startswith("synthetic")]
    real_frac = len(real_sources) / len(sources) if sources else 0.0
    if real_frac >= 1.0:
        data_quality = "real"
    elif real_frac <= 0.0:
        data_quality = "synthetic"
    else:
        data_quality = "mixed"
    candle_volumes = [c.volume for c in selected if c.volume is not None]
    volume_available = bool(candle_volumes) or quote.volume is not None
    volume_frac = len(candle_volumes) / len(selected) if selected else 0.0
    essential = {
        "quote.mid": quote.mid,
        "quote.bid": quote.bid,
        "quote.ask": quote.ask,
        "returns.5s": returns.get("5s"),
        "returns.60s": returns.get("60s"),
        "indicators.close": indicators.get("close"),
        "indicators.realized_volatility.5": (indicators.get("realized_volatility") or {}).get("5"),
    }
    missing_essential = [name for name, value in essential.items() if value is None]
    if volume_available:
        volume_note = (
            "Volume is present for part of the window; synthetic rows are marked by "
            "their source and real-market rows keep the exchange-provided value."
            if volume_frac < 1.0
            else "Volume is present for the full window."
        )
    else:
        volume_note = (
            "No volume was captured from the market source; it is stored as null "
            "rather than fabricated. tick_count reflects observed quote ticks."
        )
    return {
        "schema_version": 1,
        "symbol": quote.symbol,
        "market_status": market_status,
        "origin_ns": origin_ns,
        "origin": quote.received_ts_ns,
        "target_ns": target_ns,
        "captured_at_ns": captured_at_ns,
        "as_of_ns": origin_ns,
        "quote": {
            "bid": float(quote.bid),
            "ask": float(quote.ask),
            "mid": float(quote.mid),
            "spread": float(quote.spread),
            "spread_pips": round(quote.spread_pips(pip_size), 4),
            "market_ts_ns": quote.market_ts_ns,
            "received_ts_ns": quote.received_ts_ns,
            "age_ms": round(quote_age_ms, 3),
            "status": quote.status,
            "source": quote.source,
            "volume": quote.volume,
        },
        "returns": returns,
        "candles": candle_payload,
        "indicators": indicators,
        "data_notes": {
            "volume": volume_available,
            "volume_frac": round(volume_frac, 4),
            "volume_note": volume_note,
            "data_quality": data_quality,
            "real_frac": round(real_frac, 4),
            "sources": sorted(set(str(s) for s in sources)),
            "missing_essential": missing_essential,
            "warmup_bars": warmup_bars,
            "lookback_candles": lookback_candles,
            "candle_interval_s": selected[-1].interval_s if selected else None,
            "last_closed_candle_open_time_ns": selected[-1].open_time_ns if selected else None,
        },
    }


def snapshot_decimal_basis(snapshot: dict[str, Any]) -> tuple[Decimal, Decimal, Decimal]:
    q = snapshot["quote"]
    return Decimal(str(q["mid"])), Decimal(str(q["bid"])), Decimal(str(q["ask"]))
