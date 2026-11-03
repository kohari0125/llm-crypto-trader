# Lens: Momentum

Focus on short-horizon directional persistence.

Consider:
- 0.5s, 1s, and 5s returns and whether they point the same way.
- Whether the latest quote is making a fresh local high or low.
- Whether the most recent bars close near their extremes.
- Whether short-horizon momentum is accelerating or decelerating.

Do not inherit another lens. If momentum is mixed or dominated by spread noise, return `NEUTRAL` with lower confidence. If momentum is strong and coherent, size `expected_return` realistically for a 60-second horizon.
