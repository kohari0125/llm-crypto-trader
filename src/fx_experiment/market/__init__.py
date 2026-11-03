from __future__ import annotations

from ..config import ExperimentConfig
from .base import MarketAdapter, MarketDataError
from .gmo_crypto import GmoCryptoAdapter
from .gmo_fx import GmoFxAdapter
from .synthetic import SyntheticMarketAdapter


def make_market_adapter(config: ExperimentConfig) -> MarketAdapter:
    if config.market.provider == "synthetic":
        return SyntheticMarketAdapter(
            symbol=config.market.symbol,
            start_price=config.market.synthetic_start_price,
            tick_ms=config.market.synthetic_tick_ms,
            volatility_pips=config.market.synthetic_volatility_pips,
            pip_size=config.market.pip_size,
            tick_size=config.market.tick_size,
            spread_pips=config.market.synthetic_spread_pips,
            history_bars=config.market.synthetic_history_bars,
            seed=config.market.synthetic_seed,
        )
    if config.market.provider == "gmo_fx":
        return GmoFxAdapter(
            rest_url=config.market.rest_url,
            ws_url=config.market.ws_url,
            symbol=config.market.symbol,
            api_symbol=config.market.api_symbol,
            reconnect_min_s=config.market.reconnect_min_s,
            reconnect_max_s=config.market.reconnect_max_s,
            control_min_interval_s=config.market.ws_control_min_interval_s,
        )
    return GmoCryptoAdapter(
        rest_url=config.market.rest_url,
        ws_url=config.market.ws_url,
        symbol=config.market.symbol,
        api_symbol=config.market.api_symbol,
        reconnect_min_s=config.market.reconnect_min_s,
        reconnect_max_s=config.market.reconnect_max_s,
        control_min_interval_s=config.market.ws_control_min_interval_s,
        rest_fallback_interval_s=config.market.rest_fallback_interval_s,
        ws_stale_after_s=config.market.ws_stale_after_s,
    )


__all__ = [
    "MarketAdapter",
    "MarketDataError",
    "GmoCryptoAdapter",
    "GmoFxAdapter",
    "SyntheticMarketAdapter",
    "make_market_adapter",
]
