from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml

from fx_experiment.config import ExperimentConfig, load_config
from fx_experiment.models import Candle, Quote
from fx_experiment.storage import Database

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "config"


def _absolute_config_payload(tmp_path: Path) -> dict[str, Any]:
    """Load smoke.yaml and rewrite every path so it works from tmp_path."""
    payload = yaml.safe_load((CONFIG_DIR / "smoke.yaml").read_text(encoding="utf-8"))
    payload["prompts"]["common"] = str(CONFIG_DIR / "agents" / "_common.md")
    payload["prompts"]["role_common"] = str(CONFIG_DIR / "roles" / "_role_common.md")
    payload["aggregator"]["prompt"] = str(CONFIG_DIR / "agents" / "aggregator.md")
    payload["decision"]["questions_file"] = str(
        CONFIG_DIR / "decisions" / "adaptive_systemone.yaml"
    )
    payload["roles"] = [
        {"id": r, "prompt": f"roles/{r}.md".replace("roles/R", "roles/R")} for r in [
            "R1_momentum", "R2_mean_reversion", "R3_trend", "R4_volatility",
            "R5_market_structure", "R6_volume_liquidity", "R7_contrarian", "R8_risk",
        ]
    ]
    for agent in payload["agents"]:
        agent["prompt"] = str(CONFIG_DIR / agent["prompt"])
    if "roles" in payload:
        for role in payload["roles"]:
            role["prompt"] = str(CONFIG_DIR / role["prompt"])
    payload["storage"]["path"] = str(tmp_path / "experiment.sqlite3")
    payload["logging"]["dir"] = str(tmp_path / "logs")
    # Keep the shared test fixture on an FX-like 150.00 price scale so the
    # existing accounting assertions stay readable. Shipped smoke/offline
    # configs themselves use BTCUSD at ~12,000,000.
    payload["market"].update(
        {
            "symbol": "USD_JPY",
            "max_spread_pips": 1.0,
            "pip_size": 0.01,
            "tick_size": 0.001,
            "max_jump_pips": 50.0,
            "synthetic_start_price": 150.0,
            "synthetic_volatility_pips": 0.15,
            "synthetic_spread_pips": 0.3,
        }
    )
    payload["market"]["synthetic_tick_ms"] = 20
    payload["market"]["synthetic_history_bars"] = 40
    payload["trading"].update(
        {
            "units_per_signal": 10_000,
            "contract_size": 1.0,
            "max_spread_pips": 1.0,
        }
    )
    payload["time"]["prediction_interval_s"] = 1.0
    payload["time"]["prediction_horizon_s"] = 1.0
    payload["time"]["candle_interval_s"] = 60
    payload["time"]["decision_interval_ms"] = 50
    payload["time"]["warmup_bars"] = 5
    payload["time"]["lookback_candles"] = 30
    payload["llm"]["fake_latency_ms"] = 1
    payload["llm"]["timeout_s"] = 5
    payload["decision"]["fake_latency_ms"] = 1
    payload["decision"]["min_remaining_s"] = 0.1
    payload["decision"]["trading_enabled"] = True
    payload["decision"]["min_real_fraction"] = 0.0
    payload["trading"]["performance_snapshot_interval_s"] = 0.5
    return payload


@pytest.fixture
def config_data(tmp_path: Path) -> dict[str, Any]:
    return _absolute_config_payload(tmp_path)


@pytest.fixture
def config_file(tmp_path: Path, config_data: dict[str, Any]) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config_data, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture
def config(config_file: Path) -> ExperimentConfig:
    return load_config(config_file)


@pytest.fixture
def db(config: ExperimentConfig) -> Database:
    database = Database(config.db_path())
    database.create_run("run_test", config, "test")
    yield database
    database.close()


@pytest.fixture
def quote_factory():
    def make(
        *,
        bid: str = "150.000",
        ask: str = "150.003",
        ts_ns: int = 1_700_000_000_000_000_000,
        status: str = "OPEN",
        is_valid: bool = True,
        volume: float | None = None,
    ) -> Quote:
        bid_d = Decimal(bid)
        ask_d = Decimal(ask)
        return Quote(
            symbol="USD_JPY",
            bid=bid_d,
            ask=ask_d,
            market_ts_ns=ts_ns,
            received_ts_ns=ts_ns,
            status=status,
            source="test",
            is_valid=is_valid,
            volume=volume,
        )

    return make


@pytest.fixture
def candle_factory():
    def make(
        *,
        index: int,
        interval_s: int = 60,
        open_price: str = "150.000",
        close_price: str | None = None,
        tick_count: int = 10,
        complete: bool = True,
        volume: float | None = None,
    ) -> Candle:
        open_d = Decimal(open_price)
        close_d = Decimal(close_price) if close_price is not None else open_d
        high = max(open_d, close_d) + Decimal("0.010")
        low = min(open_d, close_d) - Decimal("0.010")
        return Candle(
            symbol="USD_JPY",
            interval_s=interval_s,
            open_time_ns=index * interval_s * 1_000_000_000,
            open=open_d,
            high=high,
            low=low,
            close=close_d,
            tick_count=tick_count,
            complete=complete,
            source="test",
            bid_close=close_d - Decimal("0.001"),
            ask_close=close_d + Decimal("0.002"),
            volume=volume,
        )

    return make


@pytest.fixture
def history_factory(candle_factory):
    def make(count: int = 80, *, step: str = "0.010", start: str = "150.000") -> list[Candle]:
        candles: list[Candle] = []
        price = Decimal(start)
        for index in range(count):
            nxt = price + Decimal(step)
            candles.append(candle_factory(index=index, open_price=str(price), close_price=str(nxt)))
            price = nxt
        return candles

    return make
