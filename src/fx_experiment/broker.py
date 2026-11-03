from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from .config import ExperimentConfig
from .models import OrderFill, Position, Quote, Side, now_ns
from .storage import Database, new_id

D = Decimal
ZERO = Decimal("0")


def _dec(value: Any) -> Decimal:
    return Decimal(str(value))


@dataclass(slots=True)
class Account:
    strategy: str
    initial_capital: Decimal
    cash: Decimal
    contract_size: Decimal = Decimal("1")
    realized_pnl: Decimal = ZERO
    position: Position | None = None
    day_key: str = ""
    day_start_equity: Decimal = ZERO
    peak_equity: Decimal = ZERO
    last_equity: Decimal = ZERO
    blocked_new_entries: bool = False

    def position_units(self) -> int:
        if not self.position:
            return 0
        return self.position.units if self.position.side is Side.LONG else -self.position.units

    def unrealized(self, quote: Quote) -> Decimal:
        if not self.position:
            return ZERO
        p = self.position
        quantity = Decimal(p.units) * self.contract_size
        if p.side is Side.LONG:
            return (quote.bid - p.entry_price) * quantity
        return (p.entry_price - quote.ask) * quantity

    def equity(self, quote: Quote) -> Decimal:
        return self.cash + self.unrealized(quote)


@dataclass(slots=True)
class BrokerResult:
    orders: list[OrderFill] = field(default_factory=list)
    reason: str = ""
    blocked: bool = False


class PaperBroker:
    def __init__(self, config: ExperimentConfig, db: Database, run_id: str) -> None:
        self.config = config
        self.db = db
        self.run_id = run_id
        self.pip_size = Decimal(str(config.market.pip_size))
        self.tick_size = Decimal(str(config.market.tick_size))
        self.contract_size = Decimal(str(config.trading.contract_size))
        self.slippage = Decimal(str(config.trading.slippage_pips)) * self.pip_size
        self.accounts: dict[str, Account] = {}
        self._initialise_accounts()

    def _initialise_accounts(self) -> None:
        capital = Decimal(str(self.config.trading.initial_capital_jpy))
        for strategy in ("A", "B", "C"):
            account = Account(
                strategy=strategy,
                initial_capital=capital,
                cash=capital,
                contract_size=self.contract_size,
                day_start_equity=capital,
                peak_equity=capital,
                last_equity=capital,
            )
            self.accounts[strategy] = account
            self.db.upsert_account(
                self.run_id,
                strategy,
                capital,
                account.cash,
                capital,
                ZERO,
                ZERO,
                self._day_key(now_ns()),
                capital,
            )

    @staticmethod
    def _day_key(ts_ns: int) -> str:
        return datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=UTC).strftime("%Y-%m-%d")

    def _round_price(self, value: Decimal) -> Decimal:
        return value.quantize(self.tick_size, rounding=ROUND_HALF_UP)

    def _roll_day(self, account: Account, ts_ns: int, quote: Quote) -> None:
        day = self._day_key(ts_ns)
        if account.day_key != day:
            account.day_key = day
            account.day_start_equity = account.equity(quote)
            account.blocked_new_entries = False

    def _persist_account(self, account: Account, quote: Quote, ts_ns: int) -> None:
        self.db.upsert_account(
            self.run_id,
            account.strategy,
            account.initial_capital,
            account.cash,
            account.equity(quote),
            account.realized_pnl,
            account.unrealized(quote),
            account.day_key,
            account.day_start_equity,
        )
        _ = ts_ns

    def mark(self, quote: Quote, ts_ns: int | None = None) -> None:
        ts = ts_ns or now_ns()
        for account in self.accounts.values():
            self._roll_day(account, ts, quote)
            equity = account.equity(quote)
            account.last_equity = equity
            if equity > account.peak_equity:
                account.peak_equity = equity
            self._persist_account(account, quote, ts)

    def performance_snapshot(self, quote: Quote, ts_ns: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for account in self.accounts.values():
            equity = account.equity(quote)
            peak = max(account.peak_equity, equity)
            drawdown = float((peak - equity) / peak) if peak > 0 else 0.0
            self.db.save_performance(
                run_id=self.run_id,
                strategy=account.strategy,
                ts_ns=ts_ns,
                equity=equity,
                cash=account.cash,
                unrealized=account.unrealized(quote),
                realized=account.realized_pnl,
                exposure=1.0 if account.position else 0.0,
                drawdown=drawdown,
                position_units=account.position_units(),
                quote_mid=quote.mid,
            )
            rows.append(
                {
                    "strategy": account.strategy,
                    "equity": str(equity),
                    "cash": str(account.cash),
                    "unrealized": str(account.unrealized(quote)),
                    "realized": str(account.realized_pnl),
                    "position_units": account.position_units(),
                    "drawdown": drawdown,
                }
            )
        return rows

    def can_open(self, account: Account, units: int, quote: Quote) -> tuple[bool, str]:
        if units == 0 or account.position:
            return False, "NO_ENTRY"
        spread_pips = quote.spread_pips(float(self.pip_size))
        if spread_pips > self.config.trading.max_spread_pips:
            return False, "SPREAD_LIMIT"
        equity = account.equity(quote)
        if equity <= 0:
            return False, "NO_EQUITY"
        if account.day_start_equity > 0 and equity < account.day_start_equity * (
            1 - Decimal(str(self.config.trading.daily_loss_limit_pct)) / Decimal(100)
        ):
            account.blocked_new_entries = True
        if account.blocked_new_entries:
            return False, "DAILY_LOSS_LIMIT"
        notional = abs(units) * quote.mid * self.contract_size
        if notional > equity * Decimal(str(self.config.trading.max_leverage)):
            return False, "LEVERAGE_LIMIT"
        return True, "OK"

    def _fill_price(self, side: str, quote: Quote) -> Decimal:
        if side == "BUY":
            return self._round_price(quote.ask + self.slippage)
        return self._round_price(quote.bid - self.slippage)

    def _spread_cost(self, side: str, quote: Quote, units: int) -> Decimal:
        quantity = Decimal(units) * self.contract_size
        if side == "BUY":
            return (quote.ask - quote.mid) * quantity
        return (quote.mid - quote.bid) * quantity

    def _commission(self, fill_price: Decimal, units: int) -> Decimal:
        bps = Decimal(str(self.config.trading.commission_bps))
        return abs(fill_price * Decimal(units) * self.contract_size) * bps / Decimal(10000)

    def _open(
        self,
        account: Account,
        target_units: int,
        quote: Quote,
        ts_ns: int,
        prediction_id: str | None,
        decision_id: int | None,
        reason: str,
    ) -> OrderFill:
        side = "BUY" if target_units > 0 else "SELL"
        units = abs(target_units)
        fill_price = self._fill_price(side, quote)
        spread_cost = self._spread_cost(side, quote, units)
        slippage_cost = self.slippage * units * self.contract_size
        commission = self._commission(fill_price, units)
        order_id = new_id("ord")
        account.cash -= commission
        position = Position(
            id=new_id("pos"),
            strategy=account.strategy,
            side=Side.LONG if target_units > 0 else Side.SHORT,
            units=units,
            entry_price=fill_price,
            opened_at_ns=ts_ns,
            prediction_id=prediction_id,
            open_order_id=order_id,
            entry_commission=commission,
            entry_slippage_cost=slippage_cost,
            entry_spread_cost=spread_cost,
            entry_mid=quote.mid,
        )
        account.position = position
        order = OrderFill(
            order_id=order_id,
            strategy=account.strategy,
            side=side,
            units=units,
            requested_price=quote.ask if side == "BUY" else quote.bid,
            fill_price=fill_price,
            spread_cost=spread_cost,
            slippage_cost=slippage_cost,
            commission=commission,
            ts_ns=ts_ns,
            reason=reason,
            prediction_id=prediction_id,
            decision_id=str(decision_id) if decision_id is not None else None,
        )
        self.db.save_order(
            {
                "id": order.order_id,
                "run_id": self.run_id,
                "strategy": order.strategy,
                "prediction_id": order.prediction_id,
                "decision_id": decision_id,
                "ts_ns": order.ts_ns,
                "side": order.side,
                "units": order.units,
                "requested_price": str(order.requested_price),
                "fill_price": str(order.fill_price),
                "spread_cost": str(order.spread_cost),
                "slippage_cost": str(order.slippage_cost),
                "commission": str(order.commission),
                "status": order.status,
                "reason": order.reason,
            }
        )
        self.db.save_position(position, self.run_id)
        return order

    def _close(
        self,
        account: Account,
        quote: Quote,
        ts_ns: int,
        reason: str,
        decision_id: int | None,
    ) -> tuple[OrderFill | None, Decimal, Decimal]:
        position = account.position
        if position is None:
            return None, ZERO, ZERO
        side = "SELL" if position.side is Side.LONG else "BUY"
        fill_price = self._fill_price(side, quote)
        spread_cost = self._spread_cost(side, quote, position.units)
        slippage_cost = self.slippage * position.units * self.contract_size
        commission = self._commission(fill_price, position.units)
        quantity = Decimal(position.units) * self.contract_size
        if position.side is Side.LONG:
            gross = (fill_price - position.entry_price) * quantity
            gross_mid = ((quote.mid - (position.entry_mid or position.entry_price)) * quantity)
        else:
            gross = (position.entry_price - fill_price) * quantity
            gross_mid = (((position.entry_mid or position.entry_price) - quote.mid) * quantity)
        net = gross - position.entry_commission - commission
        account.cash += gross - commission
        account.realized_pnl += net
        position.exit_price = fill_price
        position.exit_mid = quote.mid
        position.closed_at_ns = ts_ns
        position.close_order_id = new_id("ord")
        position.status = "CLOSED"
        position.close_reason = reason
        position.realized_pnl = net
        order = OrderFill(
            order_id=position.close_order_id,
            strategy=account.strategy,
            side=side,
            units=position.units,
            requested_price=quote.bid if side == "SELL" else quote.ask,
            fill_price=fill_price,
            spread_cost=spread_cost,
            slippage_cost=slippage_cost,
            commission=commission,
            ts_ns=ts_ns,
            reason=reason,
            prediction_id=position.prediction_id,
            decision_id=str(decision_id) if decision_id is not None else None,
        )
        self.db.save_order(
            {
                "id": order.order_id,
                "run_id": self.run_id,
                "strategy": order.strategy,
                "prediction_id": order.prediction_id,
                "decision_id": decision_id,
                "ts_ns": order.ts_ns,
                "side": order.side,
                "units": order.units,
                "requested_price": str(order.requested_price),
                "fill_price": str(order.fill_price),
                "spread_cost": str(order.spread_cost),
                "slippage_cost": str(order.slippage_cost),
                "commission": str(order.commission),
                "status": order.status,
                "reason": order.reason,
            }
        )
        self.db.update_position_closed(position)
        costs = (
            position.entry_commission
            + commission
            + position.entry_slippage_cost
            + slippage_cost
            + position.entry_spread_cost
            + spread_cost
        )
        self.db.save_trade_result(
            position_id=position.id,
            run_id=self.run_id,
            strategy=account.strategy,
            prediction_id=position.prediction_id,
            gross_pnl=gross_mid,
            costs=costs,
            net_pnl=net,
            holding_ms=(ts_ns - position.opened_at_ns) // 1_000_000,
            mae=None,
            mfe=None,
            opened_at_ns=position.opened_at_ns,
            closed_at_ns=ts_ns,
        )
        account.position = None
        return order, gross, net

    def rebalance(
        self,
        strategy: str,
        target_units: int,
        quote: Quote,
        prediction_id: str | None,
        decision_id: int | None,
        reason: str,
        ts_ns: int | None = None,
    ) -> BrokerResult:
        account = self.accounts[strategy]
        ts = ts_ns if ts_ns is not None else now_ns()
        self._roll_day(account, ts, quote)
        current_units = account.position_units()
        max_units = self.config.trading.units_per_signal
        target_units = max(-max_units, min(max_units, int(target_units)))
        result = BrokerResult(reason="HOLD")
        if target_units == current_units:
            self._persist_account(account, quote, ts)
            return result
        if account.position is not None:
            order, _, _ = self._close(account, quote, ts, f"CLOSE_{reason}", decision_id)
            if order:
                result.orders.append(order)
            result.reason = "CLOSED"
        if target_units != 0:
            allowed, why = self.can_open(account, target_units, quote)
            if not allowed:
                result.reason = why
                result.blocked = True
                self._persist_account(account, quote, ts)
                return result
            order = self._open(
                account,
                target_units,
                quote,
                ts,
                prediction_id,
                decision_id,
                f"OPEN_{reason}",
            )
            result.orders.append(order)
            result.reason = "OPENED"
        self.mark(quote, ts)
        return result

    def force_flat_all(self, quote: Quote, reason: str, ts_ns: int | None = None) -> list[OrderFill]:
        ts = ts_ns if ts_ns is not None else now_ns()
        orders: list[OrderFill] = []
        for account in self.accounts.values():
            if account.position:
                order, _, _ = self._close(account, quote, ts, reason, None)
                if order:
                    orders.append(order)
                self._persist_account(account, quote, ts)
        return orders

    def hydrate(self) -> None:
        accounts = {row["strategy"]: row for row in self.db.get_accounts(self.run_id)}
        positions = self.db.get_positions(self.run_id, status="OPEN")
        open_positions: dict[str, Position] = {}
        for row in positions:
            open_positions[row["strategy"]] = Position(
                id=row["id"],
                strategy=row["strategy"],
                side=Side(row["side"]),
                units=int(row["units"]),
                entry_price=Decimal(row["entry_price"]),
                opened_at_ns=int(row["opened_at_ns"]),
                prediction_id=row["prediction_id"],
                open_order_id=row["open_order_id"],
                entry_mid=Decimal(row["entry_mid"]) if row.get("entry_mid") else None,
            )
        for strategy, account in self.accounts.items():
            row = accounts.get(strategy)
            if row:
                account.cash = Decimal(row["cash"])
                account.realized_pnl = Decimal(row["realized_pnl"])
                account.day_key = row.get("day_key") or account.day_key
                account.day_start_equity = Decimal(row.get("day_start_equity") or account.initial_capital)
            if strategy in open_positions:
                account.position = open_positions[strategy]

    def status(self) -> list[dict[str, Any]]:
        return [
            {
                "strategy": a.strategy,
                "cash": str(a.cash),
                "realized_pnl": str(a.realized_pnl),
                "position_units": a.position_units(),
                "position": None
                if not a.position
                else {
                    "side": a.position.side.value,
                    "units": a.position.units,
                    "entry_price": str(a.position.entry_price),
                    "prediction_id": a.position.prediction_id,
                },
            }
            for a in self.accounts.values()
        ]
