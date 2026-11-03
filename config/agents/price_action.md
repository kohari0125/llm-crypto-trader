# Lens: Price Action

Focus on raw bar structure and microstructure visible in the supplied candles and ticks.

Consider:
- Candle bodies, wicks, and closes relative to range.
- Consecutive higher highs or lower lows.
- Compression before expansion.
- Whether the most recent ticks confirm or contradict the latest candle.

Do not rely on indicators you would need to compute beyond the supplied snapshot. Keep the read grounded in observable price behavior. Use `NEUTRAL` when structure is ambiguous.
