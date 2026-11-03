from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Iterable

from .broker import Account, BrokerResult, PaperBroker
from .config import ExperimentConfig
from .indicators import recent_return
from .models import (
    Direction,
    Position,
    PredictionStatus,
    Quote,
    Side,
    SystemOneAnswer,
    TargetPosition,
    now_ns,
)
from .storage import Database
from .systemone import SystemOneClient, SystemOneRequest


@dataclass(slots=True)
class PredictionContext:
    id: str
    direction: Direction
    expected_return: float
    confidence: float
    expected_volatility: float
    agreement: float
    origin_ns: int
    available_at_ns: int
    target_ns: int
    base_mid: Decimal
    status: str = PredictionStatus.ACTIVE.value
    directional_score: float = 0.0
    neutral_ratio: float = 0.0
    directional_participation: float = 0.0
    directional_agreement: float = 0.0
    expected_return_source: str = "disabled"
    estimator_name: str | None = None
    data_quality: str = "unknown"
    real_frac: float | None = None
    missing_fields: list[str] = field(default_factory=list)

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "PredictionContext":
        deterministic: dict[str, Any] = {}
        raw = row.get("deterministic_json")
        if isinstance(raw, dict):
            deterministic = raw
        elif isinstance(raw, str) and raw:
            try:
                deterministic = json.loads(raw)
            except json.JSONDecodeError:
                deterministic = {}
        real_frac = deterministic.get("real_frac")
        return cls(
            id=str(row["id"]),
            direction=Direction(str(row["direction"])),
            expected_return=float(row["expected_return"]),
            confidence=float(row["confidence"]),
            expected_volatility=float(row["expected_volatility"]),
            agreement=float(row.get("agreement") or 0.0),
            origin_ns=int(row["origin_ns"]),
            available_at_ns=int(row["available_at_ns"]),
            target_ns=int(row["target_ns"]),
            base_mid=Decimal(str(row["base_mid"])),
            status=str(row.get("status") or PredictionStatus.ACTIVE.value),
            directional_score=float(row.get("directional_score") or 0.0),
            neutral_ratio=float(row.get("neutral_ratio") or 0.0),
            directional_participation=float(row.get("directional_participation") or 0.0),
            directional_agreement=float(row.get("directional_agreement") or 0.0),
            expected_return_source=str(row.get("expected_return_source") or "disabled"),
            estimator_name=row.get("estimator_name"),
            data_quality=str(deterministic.get("data_quality") or "unknown"),
            real_frac=float(real_frac) if real_frac is not None else None,
            missing_fields=[str(item) for item in (deterministic.get("missing_fields") or [])],
        )

    @property
    def horizon_s(self) -> float:
        return max(1e-9, (self.target_ns - self.origin_ns) / 1_000_000_000)

    @property
    def predicted_sign(self) -> int:
        return self.direction.sign


@dataclass(slots=True)
class DecisionResult:
    strategy: str
    action: str
    target_units: int
    current_units: int
    reason_code: str
    validity: float
    alignment: float
    expected_remaining_return: float
    llm_confidence: float
    execution_confidence: float
    systemone: SystemOneAnswer | None = None
    details: dict[str, Any] = field(default_factory=dict)
    broker: BrokerResult | None = None
    decision_id: int | None = None


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _tanh(value: float) -> float:
    # math.tanh is available; keep this small helper for symmetry with clamp.
    import math

    return math.tanh(value)


class SystemOneWorker:
    """Single-flight, latest-wins System One worker.

    The 0.5-second decision loop must never block on the decision model. New
    states overwrite any pending state; responses that are older than the
    configured age are ignored by the decision engine.
    """

    def __init__(
        self,
        *,
        client: SystemOneClient,
        db: Database,
        run_id: str,
        questions: dict[str, Any],
        questions_sha256: str,
    ) -> None:
        self.client = client
        self.db = db
        self.run_id = run_id
        self.questions = questions
        self.questions_sha256 = questions_sha256
        self._pending: tuple[SystemOneRequest, int] | None = None
        self._wake = asyncio.Event()
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._answers: dict[str, SystemOneAnswer] = {}
        self._last_context: dict[str, str] = {}
        self.latencies_ms: list[float] = []
        self.timeouts = 0
        self.errors = 0
        self.submitted = 0
        self.answered = 0

    async def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop.clear()
            self._task = asyncio.create_task(self._run(), name="systemone-worker")

    async def _run(self) -> None:
        while not self._stop.is_set():
            await self._wake.wait()
            self._wake.clear()
            if self._stop.is_set():
                break
            item = self._pending
            self._pending = None
            if item is None:
                continue
            request, submitted_ns = item
            started_ns = now_ns()
            try:
                answer = await self.client.ask(request)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # pragma: no cover - defensive
                answer = SystemOneAnswer(
                    target_position=TargetPosition.FLAT,
                    validity_score=0.0,
                    execution_quality=0.0,
                    created_at_ns=now_ns(),
                    model=self.client.model,
                    error=f"{type(exc).__name__}: {exc}",
                    prediction_id=request.prediction_id,
                    context_hash=request.context_hash,
                )
            finished_ns = now_ns()
            self.latencies_ms.append(float(answer.latency_ms))
            self.answered += 1
            if answer.error:
                if "timeout" in answer.error.lower():
                    self.timeouts += 1
                else:
                    self.errors += 1
            if request.prediction_id:
                self._answers[request.prediction_id] = answer
            self.db.save_systemone_call(
                run_id=self.run_id,
                prediction_id=request.prediction_id,
                model=self.client.model,
                endpoint=self.client.endpoint,
                questions_sha256=self.questions_sha256,
                state=request.state,
                questions=self.questions,
                raw_response=answer.raw or None,
                target_position=answer.target_position.value,
                validity_score=answer.validity_score,
                execution_quality=answer.execution_quality,
                choice_confidence=answer.choice_confidence,
                latency_ms=answer.latency_ms,
                success=answer.error is None,
                error=answer.error,
                started_at_ns=started_ns,
                finished_at_ns=finished_ns,
            )
            _ = submitted_ns

    def submit(
        self,
        *,
        state: dict[str, Any],
        prediction_id: str,
        context_hash: str,
    ) -> bool:
        if self._stop.is_set():
            return False
        if self._last_context.get(prediction_id) == context_hash:
            return False
        request = SystemOneRequest(
            state=state,
            questions=self.questions,
            prediction_id=prediction_id,
            context_hash=context_hash,
        )
        self._pending = (request, now_ns())
        self._last_context[prediction_id] = context_hash
        self.submitted += 1
        self._wake.set()
        return True

    def latest(self, prediction_id: str) -> SystemOneAnswer | None:
        answer = self._answers.get(prediction_id)
        if answer is None:
            return None
        return answer

    def latest_age_ms(self, at_ns: int | None = None) -> float | None:
        if not self._answers:
            return None
        latest = max(self._answers.values(), key=lambda a: a.created_at_ns)
        return max(0.0, ((at_ns or now_ns()) - latest.created_at_ns) / 1_000_000)

    @property
    def p50_ms(self) -> float | None:
        return _percentile(self.latencies_ms, 50)

    @property
    def p95_ms(self) -> float | None:
        return _percentile(self.latencies_ms, 95)

    @property
    def p99_ms(self) -> float | None:
        return _percentile(self.latencies_ms, 99)

    async def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        await self.client.close()


def _percentile(values: Iterable[float], pct: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct / 100.0
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


class DecisionEngine:
    """A/B/C decision logic plus audit logging.

    Deterministic code computes validity, alignment, remaining expected return,
    cost-aware execution confidence, and all risk gates. Strategy C additionally
    consumes a latest-wins System One answer, but the answer never bypasses the
    deterministic gates.
    """

    def __init__(
        self,
        *,
        config: ExperimentConfig,
        db: Database,
        run_id: str,
        broker: PaperBroker,
        systemone_worker: SystemOneWorker | None = None,
        questions_hash: str = "",
    ) -> None:
        self.config = config
        self.db = db
        self.run_id = run_id
        self.broker = broker
        self.systemone_worker = systemone_worker
        self.questions_hash = questions_hash
        self.pip_size = float(config.market.pip_size)
        # Round-trip slippage expressed in price units (not return units).
        self.round_trip_slippage_price = 2.0 * float(config.trading.slippage_pips) * self.pip_size
        self.commission_bps = float(config.trading.commission_bps)
        self.max_spread_pips = min(
            float(config.market.max_spread_pips), float(config.trading.max_spread_pips)
        )
        self.units = int(config.trading.units_per_signal)
        self.min_execution_confidence = float(config.decision.min_execution_confidence)
        self.trading_enabled = bool(config.decision.trading_enabled)
        self.min_real_fraction = float(config.decision.min_real_fraction)

    # ------------------------------------------------------------------ #
    # Market / feature helpers
    # ------------------------------------------------------------------ #

    def round_trip_cost_return(self, quote: Quote) -> float:
        """Round-trip cost as a fraction of mid.

        ``2*slippage_pips*pip_size/base_mid + commission_bps/1e4 +
        current_spread/base_mid``
        """
        mid = float(quote.mid)
        if mid <= 0:
            return 0.0
        slippage = 2.0 * float(self.config.trading.slippage_pips) * self.pip_size
        spread = float(quote.spread)
        commission = self.commission_bps / 10000.0
        return (spread + slippage) / mid + commission

    def _returns(self, ticks: list[dict[str, Any]], at_ns: int) -> dict[str, float | None]:
        return {
            f"{window:g}s": (
                None if (value := recent_return(ticks, at_ns, window)) is None else round(value, 10)
            )
            for window in (0.5, 1.0, 5.0, 15.0, 60.0)
        }

    def _features(
        self,
        prediction: PredictionContext,
        quote: Quote,
        at_ns: int,
        ticks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        elapsed_s = max(0.0, (at_ns - prediction.origin_ns) / 1_000_000_000)
        remaining_s = max(0.0, (prediction.target_ns - at_ns) / 1_000_000_000)
        remaining_fraction = _clamp(remaining_s / prediction.horizon_s)
        observed_return = float((quote.mid - prediction.base_mid) / prediction.base_mid)
        noise_scale = max(
            1e-7,
            prediction.expected_volatility * max(0.25, (max(elapsed_s, 0.5) / 60.0) ** 0.5),
        )
        alignment = prediction.predicted_sign * _tanh(observed_return / noise_scale)
        validity = _clamp(0.5 + 0.5 * alignment)
        # expected_return/expected_volatility are fixed-horizon forecasts from
        # origin. Do not rescale them by remaining time or re-horizon them.
        expected_remaining = prediction.expected_return
        cost_return = self.round_trip_cost_return(quote)
        edge_return = abs(expected_remaining) - cost_return
        edge_scale = max(1e-7, prediction.expected_volatility)
        execution_confidence = _clamp(0.5 + 0.5 * _tanh(edge_return / edge_scale))
        return {
            "elapsed_s": round(elapsed_s, 3),
            "remaining_s": round(remaining_s, 3),
            "remaining_fraction": round(remaining_fraction, 6),
            "observed_return": round(observed_return, 10),
            "alignment": round(alignment, 6),
            "validity": round(validity, 6),
            "expected_remaining_return": round(expected_remaining, 10),
            "round_trip_cost_return": round(cost_return, 10),
            "expected_edge_return": round(edge_return, 10),
            "execution_confidence": round(execution_confidence, 6),
            "llm_confidence": round(prediction.confidence, 6),
            "quote_age_ms": round(max(0.0, (at_ns - quote.received_ts_ns) / 1_000_000), 3),
            "returns": self._returns(ticks, at_ns),
        }

    # ------------------------------------------------------------------ #
    # Assessment
    # ------------------------------------------------------------------ #

    def assess(
        self,
        *,
        strategy: str,
        prediction: PredictionContext | None,
        quote: Quote,
        ticks: list[dict[str, Any]],
        at_ns: int,
    ) -> DecisionResult:
        account = self.broker.accounts[strategy]
        current_units = account.position_units()
        if prediction is None:
            target = 0 if self.config.trading.close_at_target else current_units
            return DecisionResult(
                strategy=strategy,
                action="CLOSE" if current_units else "HOLD",
                target_units=target,
                current_units=current_units,
                reason_code="NO_ACTIVE_PREDICTION",
                validity=0.0,
                alignment=0.0,
                expected_remaining_return=0.0,
                llm_confidence=0.0,
                execution_confidence=0.0,
                details={"current_units": current_units},
            )

        features = self._features(prediction, quote, at_ns, ticks)
        validity = float(features["validity"])
        alignment = float(features["alignment"])
        expected_remaining = float(features["expected_remaining_return"])
        execution_confidence = float(features["execution_confidence"])
        llm_confidence = float(features["llm_confidence"])
        remaining_s = float(features["remaining_s"])
        quote_age_ms = float(features["quote_age_ms"])
        spread_pips = quote.spread_pips(self.pip_size)
        base_details = {
            "features": features,
            "prediction": {
                "id": prediction.id,
                "direction": prediction.direction.value,
                "expected_return": prediction.expected_return,
                "confidence": prediction.confidence,
                "expected_volatility": prediction.expected_volatility,
                "agreement": prediction.agreement,
                "origin_ns": prediction.origin_ns,
                "available_at_ns": prediction.available_at_ns,
                "target_ns": prediction.target_ns,
                "base_mid": str(prediction.base_mid),
            },
            "market": {
                "bid": str(quote.bid),
                "ask": str(quote.ask),
                "mid": str(quote.mid),
                "spread_pips": round(spread_pips, 4),
                "quote_age_ms": round(quote_age_ms, 3),
            },
        }

        def result(
            target: int,
            reason: str,
            extra: dict[str, Any] | None = None,
            systemone: SystemOneAnswer | None = None,
        ) -> DecisionResult:
            target = max(-self.units, min(self.units, int(target)))
            if target == current_units:
                action = "HOLD"
            elif current_units == 0:
                action = "OPEN_LONG" if target > 0 else "OPEN_SHORT" if target < 0 else "HOLD"
            elif target == 0:
                action = "CLOSE"
            elif target * current_units < 0:
                action = "FLIP"
            else:
                action = "RESIZE"
            details = dict(base_details)
            if extra:
                details.update(extra)
            return DecisionResult(
                strategy=strategy,
                action=action,
                target_units=target,
                current_units=current_units,
                reason_code=reason,
                validity=validity,
                alignment=alignment,
                expected_remaining_return=expected_remaining,
                llm_confidence=llm_confidence,
                execution_confidence=execution_confidence,
                systemone=systemone,
                details=details,
            )

        # --- deterministic risk gates ---------------------------------- #
        if not self.trading_enabled:
            return result(0, "TRADING_DISABLED")
        if prediction.data_quality == "synthetic" or (
            prediction.real_frac is not None and prediction.real_frac < self.min_real_fraction
        ):
            return result(0, "DATA_RELIABILITY_VETO")
        if prediction.missing_fields:
            return result(0, "MISSING_ESSENTIAL_FIELDS")
        if prediction.status != PredictionStatus.ACTIVE.value:
            return result(0, "PREDICTION_NOT_ACTIVE")
        if at_ns < prediction.available_at_ns:
            return result(current_units, "PREDICTION_NOT_AVAILABLE")
        if at_ns >= prediction.target_ns or remaining_s <= 0:
            return result(0, "TARGET_REACHED")
        if quote_age_ms > self.config.market.stale_quote_ms:
            return result(current_units, "STALE_QUOTE")
        if str(quote.status).upper() != "OPEN":
            return result(current_units, "MARKET_CLOSED")
        if spread_pips > self.max_spread_pips:
            return result(current_units, "SPREAD_LIMIT")
        if prediction.direction is Direction.NEUTRAL:
            return result(0, "NEUTRAL_PREDICTION")

        # --- A follow / B fade ----------------------------------------- #
        if strategy in {"A", "B"}:
            sign = prediction.predicted_sign if strategy == "A" else -prediction.predicted_sign
            desired = sign * self.units
            position = account.position
            same_prediction = position is not None and position.prediction_id == prediction.id
            if same_prediction and current_units == desired:
                return result(desired, "HOLD_POSITION")
            if current_units == 0 and execution_confidence <= self.min_execution_confidence:
                return result(0, "LOW_EXECUTION_EDGE")
            if not same_prediction and current_units != 0:
                # A position from an earlier session must be replaced.
                return result(desired, "REPLACE_STALE_POSITION")
            return result(desired, "FOLLOW_PREDICTION" if strategy == "A" else "FADE_PREDICTION")

        # --- C adaptive via System One --------------------------------- #
        if self.systemone_worker is None:
            return self._fallback(
                result,
                current_units,
                "SYSTEMONE_DISABLED",
                "no System One worker configured",
            )
        answer = self.systemone_worker.latest(prediction.id)
        if answer is None:
            return self._fallback(result, current_units, "SYSTEMONE_NO_ANSWER", None)
        if answer.error:
            return self._fallback(
                result,
                current_units,
                "SYSTEMONE_ERROR",
                answer.error,
                systemone=answer,
            )
        answer_age_ms = max(0.0, (at_ns - answer.created_at_ns) / 1_000_000)
        if answer_age_ms > self.config.decision.max_answer_age_ms:
            return self._fallback(
                result,
                current_units,
                "SYSTEMONE_STALE",
                f"answer_age_ms={answer_age_ms:.1f}",
                systemone=answer,
            )
        if remaining_s < self.config.decision.min_remaining_s:
            return result(0, "REMAINING_TIME", systemone=answer)
        target = {
            TargetPosition.LONG: self.units,
            TargetPosition.SHORT: -self.units,
            TargetPosition.FLAT: 0,
        }[answer.target_position]
        if target != 0 and current_units == 0 and execution_confidence <= self.min_execution_confidence:
            return result(0, "LOW_EXECUTION_EDGE", systemone=answer)
        extra = {
            "systemone": {
                "target_position": answer.target_position.value,
                "validity_score": answer.validity_score,
                "execution_quality": answer.execution_quality,
                "choice_confidence": answer.choice_confidence,
                "choice_probabilities": answer.choice_probabilities,
                "validity_probabilities": answer.validity_probabilities,
                "answer_age_ms": round(answer_age_ms, 3),
                "latency_ms": round(answer.latency_ms, 3),
                "model": answer.model,
                "context_hash": answer.context_hash,
            }
        }
        if target == 0:
            return result(0, "SYSTEMONE_FLAT", extra, systemone=answer)
        return result(target, "SYSTEMONE_TARGET", extra, systemone=answer)

    def _fallback(
        self,
        result_factory: Any,
        current_units: int,
        reason: str,
        detail: str | None,
        *,
        systemone: SystemOneAnswer | None = None,
    ) -> DecisionResult:
        target = current_units if self.config.decision.fallback == "hold" else 0
        extra = {"fallback": self.config.decision.fallback, "fallback_detail": detail}
        return result_factory(target, reason, extra, systemone=systemone)

    # ------------------------------------------------------------------ #
    # Execution + audit
    # ------------------------------------------------------------------ #

    def decide_and_execute(
        self,
        *,
        strategy: str,
        prediction: PredictionContext | None,
        quote: Quote,
        ticks: list[dict[str, Any]],
        at_ns: int,
        market_tick_id: int | None = None,
    ) -> DecisionResult:
        started = time.monotonic()
        assessed = self.assess(
            strategy=strategy,
            prediction=prediction,
            quote=quote,
            ticks=ticks,
            at_ns=at_ns,
        )
        account = self.broker.accounts[strategy]
        current_units = account.position_units()
        quote_age_ms = max(0.0, (at_ns - quote.received_ts_ns) / 1_000_000)
        decision_id = self.db.save_decision_log(
            run_id=self.run_id,
            strategy=strategy,
            ts_ns=at_ns,
            prediction_id=prediction.id if prediction else None,
            market_tick_id=market_tick_id,
            quote_age_ms=quote_age_ms,
            action=assessed.action,
            target_units=assessed.target_units,
            current_units=current_units,
            validity=assessed.validity,
            alignment=assessed.alignment,
            expected_remaining_return=assessed.expected_remaining_return,
            llm_confidence=assessed.llm_confidence,
            execution_confidence=assessed.execution_confidence,
            reason_code=assessed.reason_code,
            systemone_choice=assessed.systemone.target_position.value if assessed.systemone else None,
            systemone_validity=assessed.systemone.validity_score if assessed.systemone else None,
            systemone_execution_quality=assessed.systemone.execution_quality
            if assessed.systemone
            else None,
            systemone_confidence=(
                {
                    "choice_probabilities": assessed.systemone.choice_probabilities,
                    "choice_confidence": assessed.systemone.choice_confidence,
                    "validity_probabilities": assessed.systemone.validity_probabilities,
                }
                if assessed.systemone
                else {}
            ),
            decision_latency_ms=(time.monotonic() - started) * 1000,
            details=assessed.details,
        )
        broker_result = self.broker.rebalance(
            strategy,
            assessed.target_units,
            quote,
            prediction.id if prediction else None,
            decision_id,
            assessed.reason_code,
            ts_ns=at_ns,
        )
        actual_units = account.position_units()
        action = assessed.action
        reason = assessed.reason_code
        if broker_result.blocked:
            action = "BLOCKED"
            reason = broker_result.reason
        elif broker_result.orders:
            if current_units == 0 and actual_units > 0:
                action = "OPEN_LONG"
            elif current_units == 0 and actual_units < 0:
                action = "OPEN_SHORT"
            elif actual_units == 0:
                action = "CLOSE"
            elif actual_units * current_units < 0:
                action = "FLIP"
            else:
                action = "RESIZE"
        details = dict(assessed.details)
        details["broker"] = {
            "reason": broker_result.reason,
            "blocked": broker_result.blocked,
            "orders": [
                {
                    "id": o.order_id,
                    "side": o.side,
                    "units": o.units,
                    "fill_price": str(o.fill_price),
                }
                for o in broker_result.orders
            ],
        }
        self.db.update_decision_log(
            decision_id,
            action=action,
            target_units=actual_units,
            reason_code=reason,
            details=details,
        )
        assessed.action = action
        assessed.target_units = actual_units
        assessed.reason_code = reason
        assessed.current_units = current_units
        assessed.decision_id = decision_id
        assessed.broker = broker_result
        return assessed

    def build_systemone_state(
        self,
        *,
        prediction: PredictionContext,
        quote: Quote,
        ticks: list[dict[str, Any]],
        at_ns: int,
        account: Account,
    ) -> dict[str, Any]:
        features = self._features(prediction, quote, at_ns, ticks)
        position = account.position
        unrealized = account.unrealized(quote) if position else Decimal("0")
        equity = account.equity(quote)
        return {
            "prediction": {
                "id": prediction.id,
                "direction": prediction.direction.value,
                "expected_return": prediction.expected_return,
                "expected_remaining_return": features["expected_remaining_return"],
                "confidence": prediction.confidence,
                "expected_volatility": prediction.expected_volatility,
                "agreement": prediction.agreement,
                "origin_ns": prediction.origin_ns,
                "available_at_ns": prediction.available_at_ns,
                "target_ns": prediction.target_ns,
                "base_mid": float(prediction.base_mid),
            },
            "market": {
                "symbol": quote.symbol,
                "bid": float(quote.bid),
                "ask": float(quote.ask),
                "mid": float(quote.mid),
                "spread_pips": round(quote.spread_pips(self.pip_size), 4),
                "quote_age_ms": features["quote_age_ms"],
                "observed_return_since_origin": features["observed_return"],
                "returns": features["returns"],
                "status": quote.status,
            },
            "features": {
                "validity": features["validity"],
                "alignment": features["alignment"],
                "llm_confidence": features["llm_confidence"],
                "execution_confidence": features["execution_confidence"],
                "round_trip_cost_return": features["round_trip_cost_return"],
                "expected_edge_return": features["expected_edge_return"],
                "remaining_fraction": features["remaining_fraction"],
            },
            "position": {
                "strategy": account.strategy,
                "side": position.side.value if position else None,
                "units": account.position_units(),
                "entry_price": float(position.entry_price) if position else None,
                "prediction_id": position.prediction_id if position else None,
                "unrealized_jpy": float(unrealized),
            },
            "costs": {
                "slippage_pips": float(self.config.trading.slippage_pips),
                "commission_bps": float(self.config.trading.commission_bps),
                "max_spread_pips": self.max_spread_pips,
                "round_trip_return": features["round_trip_cost_return"],
            },
            "timing": {
                "elapsed_s": features["elapsed_s"],
                "remaining_s": features["remaining_s"],
                "progress": round(1.0 - float(features["remaining_fraction"]), 6),
            },
            "account": {
                "equity_jpy": float(equity),
                "cash_jpy": float(account.cash),
                "realized_pnl_jpy": float(account.realized_pnl),
                "day_start_equity_jpy": float(account.day_start_equity),
            },
            "risk": {
                "units_per_signal": self.units,
                "max_positions": int(self.config.trading.max_positions),
                "max_leverage": float(self.config.trading.max_leverage),
                "daily_loss_limit_pct": float(self.config.trading.daily_loss_limit_pct),
                "min_remaining_s": float(self.config.decision.min_remaining_s),
            },
        }
