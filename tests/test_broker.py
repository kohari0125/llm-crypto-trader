from __future__ import annotations

from decimal import Decimal

from fx_experiment.broker import PaperBroker
from fx_experiment.config import ExperimentConfig
from fx_experiment.storage import Database


def _broker(config: ExperimentConfig, db: Database) -> PaperBroker:
    return PaperBroker(config, db, "run_test")


def test_open_and_close_long_with_costs(config, db, quote_factory):
    now = 1_700_000_000_000_000_000
    broker = _broker(config, db)
    quote = quote_factory(bid="150.000", ask="150.003", ts_ns=now)
    result = broker.rebalance(
        "A", 10_000, quote, "pred_1", None, "FOLLOW", ts_ns=now
    )
    assert not result.blocked
    assert result.reason == "OPENED"
    assert len(result.orders) == 1
    order = result.orders[0]
    assert order.side == "BUY"
    assert order.fill_price == Decimal("150.004")
    assert order.spread_cost == Decimal("15.0000")
    assert order.slippage_cost == Decimal("10.0000")
    assert broker.accounts["A"].position_units() == 10_000
    assert broker.accounts["A"].cash == Decimal("1000000.0")

    close_quote = quote_factory(bid="150.010", ask="150.013", ts_ns=now + 1_000_000_000)
    closed = broker.rebalance(
        "A", 0, close_quote, None, None, "CLOSE", ts_ns=now + 1_000_000_000
    )
    assert closed.reason == "CLOSED"
    assert broker.accounts["A"].position_units() == 0
    assert broker.accounts["A"].realized_pnl == Decimal("50.0000")
    trades = db.get_trade_results("run_test")
    assert len(trades) == 1
    trade = trades[0]
    assert Decimal(trade["gross_pnl"]) == Decimal("100.0000")
    assert Decimal(trade["costs"]) == Decimal("50.0000")
    assert Decimal(trade["net_pnl"]) == Decimal("50.0000")
    assert trade["holding_ms"] == 1000


def test_short_trade_direction(config, db, quote_factory):
    now = 1_700_000_000_000_000_000
    broker = _broker(config, db)
    quote = quote_factory(bid="150.000", ask="150.003", ts_ns=now)
    broker.rebalance("B", -10_000, quote, "pred_1", None, "FADE", ts_ns=now)
    assert broker.accounts["B"].position.side.value == "SHORT"
    # Short entry sells at bid - slippage.
    assert broker.accounts["B"].position.entry_price == Decimal("149.999")

    close_quote = quote_factory(bid="149.990", ask="149.993", ts_ns=now + 1)
    broker.rebalance("B", 0, close_quote, None, None, "CLOSE", ts_ns=now + 1)
    # Short exit buys at ask + slippage = 149.994. The recorded gross uses the
    # mid-to-mid move (150.0015 -> 149.9915 = 0.01), so gross = 100 and the
    # 50 of spread + slippage costs are reported separately.
    trade = db.get_trade_results("run_test", "B")[0]
    assert Decimal(trade["net_pnl"]) == Decimal("50.0000")
    assert Decimal(trade["gross_pnl"]) == Decimal("100.0000")
    assert Decimal(trade["costs"]) == Decimal("50.0000")


def test_spread_gate_blocks_entries(config, db, quote_factory):
    now = 1_700_000_000_000_000_000
    broker = _broker(config, db)
    wide = quote_factory(bid="150.000", ask="150.020", ts_ns=now)  # 2.0 pips
    result = broker.rebalance("A", 10_000, wide, "pred", None, "FOLLOW", ts_ns=now)
    assert result.blocked
    assert result.reason == "SPREAD_LIMIT"
    assert broker.accounts["A"].position is None


def test_daily_loss_limit_blocks_entries(config, db, quote_factory):
    now = 1_700_000_000_000_000_000
    broker = _broker(config, db)
    account = broker.accounts["A"]
    account.cash = Decimal("970000")
    account.day_start_equity = Decimal("1000000")
    account.day_key = broker._day_key(now)
    quote = quote_factory(ts_ns=now)
    result = broker.rebalance("A", 10_000, quote, "pred", None, "FOLLOW", ts_ns=now)
    assert result.blocked
    assert result.reason == "DAILY_LOSS_LIMIT"
    assert account.blocked_new_entries is True


def test_same_target_is_a_hold(config, db, quote_factory):
    now = 1_700_000_000_000_000_000
    broker = _broker(config, db)
    quote = quote_factory(ts_ns=now)
    broker.rebalance("A", 10_000, quote, "pred", None, "FOLLOW", ts_ns=now)
    result = broker.rebalance("A", 10_000, quote, "pred", None, "FOLLOW", ts_ns=now + 1)
    assert result.reason == "HOLD"
    assert result.orders == []


def test_flip_closes_and_reopens(config, db, quote_factory):
    now = 1_700_000_000_000_000_000
    broker = _broker(config, db)
    quote = quote_factory(ts_ns=now)
    broker.rebalance("A", 10_000, quote, "pred", None, "FOLLOW", ts_ns=now)
    result = broker.rebalance("A", -10_000, quote, "pred2", None, "FADE", ts_ns=now + 1)
    assert result.reason == "OPENED"
    assert len(result.orders) == 2  # close + open
    assert broker.accounts["A"].position.side.value == "SHORT"
    assert len(db.get_trade_results("run_test", "A")) == 1


def test_force_flat_all_and_hydrate(config, db, quote_factory):
    now = 1_700_000_000_000_000_000
    broker = _broker(config, db)
    quote = quote_factory(ts_ns=now)
    broker.rebalance("A", 10_000, quote, "pred", None, "FOLLOW", ts_ns=now)
    broker.rebalance("B", -10_000, quote, "pred", None, "FADE", ts_ns=now)
    orders = broker.force_flat_all(quote, "STOP", ts_ns=now + 1_000_000_000)
    assert len(orders) == 2
    assert all(a.position is None for a in broker.accounts.values())

    # Rebuild from the same run and verify the open position is restored.
    broker.rebalance("C", 10_000, quote, "pred_c", None, "ADAPTIVE", ts_ns=now)
    restored = PaperBroker(config, db, "run_test")
    restored.hydrate()
    assert restored.accounts["C"].position is not None
    assert restored.accounts["C"].position_units() == 10_000
    assert restored.accounts["A"].position is None


def test_mark_and_performance_snapshot(config, db, quote_factory):
    now = 1_700_000_000_000_000_000
    broker = _broker(config, db)
    quote = quote_factory(ts_ns=now)
    broker.rebalance("A", 10_000, quote, "pred", None, "FOLLOW", ts_ns=now)
    broker.mark(quote, now + 1)
    rows = broker.performance_snapshot(quote, now + 1)
    assert len(rows) == 3
    assert db.table_counts()["performance_snapshots"] == 3
    # Mark-to-market uses the bid for a long, so the entry spread and slippage
    # are already reflected: 1,000,000 + (150.000 - 150.004) * 10,000.
    assert broker.accounts["A"].last_equity == Decimal("999960.0")


def test_contract_size_scales_quantity_and_pnl(config, db, quote_factory):
    cfg = config.model_copy(deep=True)
    cfg.market.pip_size = 1.0
    cfg.market.tick_size = 1.0
    cfg.market.max_spread_pips = 1000.0
    cfg.trading.units_per_signal = 100
    cfg.trading.contract_size = 0.0001  # 100 units = 0.01 BTC
    cfg.trading.slippage_pips = 0.0
    cfg.trading.max_spread_pips = 1000.0
    broker = PaperBroker(cfg, db, "run_test")
    now = 1_700_000_000_000_000_000
    quote = quote_factory(bid="12000000", ask="12000002", ts_ns=now)

    broker.rebalance("A", 100, quote, "pred_btc", None, "FOLLOW", ts_ns=now)
    position = broker.accounts["A"].position
    assert position is not None
    assert position.units == 100
    # The notional is 100 * 0.0001 * 12,000,001, well under 10x equity.
    assert broker.accounts["A"].unrealized(quote) == Decimal("-0.02")

    close_quote = quote_factory(bid="12000010", ask="12000012", ts_ns=now + 1)
    broker.rebalance("A", 0, close_quote, None, None, "CLOSE", ts_ns=now + 1)
    trade = db.get_trade_results("run_test", "A")[0]
    # Mid moved 12,000,001 -> 12,000,011 on 0.01 BTC: gross 0.10.
    # Entry + exit spread costs are 0.01 + 0.01, so net is 0.08.
    assert Decimal(trade["gross_pnl"]) == Decimal("0.10")
    assert Decimal(trade["costs"]) == Decimal("0.02")
    assert Decimal(trade["net_pnl"]) == Decimal("0.08")
