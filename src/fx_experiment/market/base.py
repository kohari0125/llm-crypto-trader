from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Any

from ..models import Candle, Quote

QuoteCallback = Callable[[Quote], Awaitable[None]]
EventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]


class MarketDataError(RuntimeError):
    pass


class MarketAdapter(ABC):
    """Common interface for public market data adapters."""

    provider_name: str = "unknown"
    connection_state: str = "STOPPED"
    connection_id: int = 0

    def __init__(self) -> None:
        self.on_quote: QuoteCallback | None = None
        self.on_event: EventCallback | None = None
        self._latest: Quote | None = None

    @abstractmethod
    async def connect(self) -> None: ...

    @abstractmethod
    async def subscribe(self, symbol: str) -> None: ...

    @abstractmethod
    async def get_latest_quote(self, symbol: str | None = None) -> Quote | None: ...

    @abstractmethod
    async def get_historical_data(
        self, symbol: str, interval_s: int, limit: int
    ) -> list[Candle]: ...

    @abstractmethod
    async def get_market_status(self, symbol: str | None = None) -> str: ...

    @abstractmethod
    async def disconnect(self) -> None: ...

    @property
    def latest_quote(self) -> Quote | None:
        return self._latest

    async def _emit_quote(self, quote: Quote) -> None:
        self._latest = quote
        if self.on_quote:
            await self.on_quote(quote)

    async def _emit_event(self, kind: str, details: dict[str, Any] | None = None) -> None:
        if self.on_event:
            await self.on_event(kind, details or {})
