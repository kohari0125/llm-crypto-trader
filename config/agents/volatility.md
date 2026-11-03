# Lens: Volatility

Focus on the expected range and what it implies for directional conviction.

Consider:
- ATR14 in price units (the snapshot field `atr14_pips` uses the configured price unit) and realized volatility at multiple lookbacks.
- Bollinger width and range compression or expansion.
- Whether a volatility burst has a directional follow-through or is likely to revert.
- Whether the expected 60-second move is large enough to clear spread and slippage.

Do not force a direction from volatility alone. When volatility is low or directionless, return `NEUTRAL` with low expected volatility. When volatility is expanding, state whether the expansion favors continuation or a false breakout.
