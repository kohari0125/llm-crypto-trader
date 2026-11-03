from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from fx_experiment.broker import PaperBroker
from fx_experiment.config import ExperimentConfig
from fx_experiment.decision import DecisionEngine, PredictionContext
from fx_experiment.models import Direction, SystemOneAnswer, TargetPosition
from fx_experiment.storage import Database


class StubSystemOne:
    def __init__(self, answer: SystemOneAnswer | None) -> None:
        self.answer = answer

    def latest(self, prediction_id: str) -> SystemOneAnswer | None:
        return self.answer


def _engine(
    config: ExperimentConfig,
    db: Database,
    systemone: StubSystemOne | None = None,
) -> DecisionEngine:
    broker = PaperBroker(config, db, "run_test")
    return DecisionEngine(
        config=config,
        db=db,
        run_id="run_test",
        broker=broker,
        systemone_worker=systemone,  # type: ignore[arg-type]
    )


def _prediction(
    *,
    direction: str = "UP",
    expected_return: float = 0.0005,
    confidence: float = 0.6,
    expected_volatility: float = 0.0005,
    at_ns: int = 1_700_000_000_000_000_000,
    base_mid: str = "150.0015",
    status: str = "ACTIVE",
) -> PredictionContext:
    origin = at_ns - 10_000_000_000
    return PredictionContext(
        id="pred_1",
        direction=Direction(direction),
        expected_return=expected_return,
        confidence=confidence,
        expected_volatility=expected_volatility,
        agreement=0.7,
        origin_ns=origin,
        available_at_ns=origin,
        target_ns=origin + 60_000_000_000,
        base_mid=__import__("decimal").Decimal(base_mid),
        status=status,
    )


def _answer(at_ns: int, target: TargetPosition = TargetPosition.LONG, **overrides: Any) -> SystemOneAnswer:
    payload = {
        "target_position": target,
        "validity_score": 0.8,
        "execution_quality": 0.9,
        "choice_probabilities": {
            "LONG": 0.9 if target is TargetPosition.LONG else 0.05,
            "SHORT": 0.9 if target is TargetPosition.SHORT else 0.05,
            "FLAT": 0.9 if target is TargetPosition.FLAT else 0.05,
        },
        "choice_confidence": 0.9,
        "validity_probabilities": {"4": 0.8},
        "created_at_ns": at_ns,
        "latency_ms": 1.0,
        "model": "stub",
        "prediction_id": "pred_1",
    }
    payload.update(overrides)
    return SystemOneAnswer(**payload)


def test_follow_and_fade_targets(config, db, quote_factory):
    at = 1_700_000_000_000_000_000
    engine = _engine(config, db)
    quote = quote_factory(ts_ns=at)
    prediction = _prediction(at_ns=at)

    follow = engine.assess(
        strategy="A", prediction=prediction, quote=quote, ticks=[], at_ns=at
    )
    fade = engine.assess(
        strategy="B", prediction=prediction, quote=quote, ticks=[], at_ns=at
    )
    assert follow.action == "OPEN_LONG"
    assert follow.target_units == 10_000
    assert follow.reason_code == "FOLLOW_PREDICTION"
    assert follow.llm_confidence == pytest.approx(0.6)
    assert fade.action == "OPEN_SHORT"
    assert fade.target_units == -10_000
    assert fade.reason_code == "FADE_PREDICTION"


def test_neutral_prediction_holds_flat(config, db, quote_factory):
    at = 1_700_000_000_000_000_000
    engine = _engine(config, db)
    quote = quote_factory(ts_ns=at)
    result = engine.assess(
        strategy="A",
        prediction=_prediction(direction="NEUTRAL", at_ns=at),
        quote=quote,
        ticks=[],
        at_ns=at,
    )
    assert result.action == "HOLD"
    assert result.target_units == 0
    assert result.reason_code == "NEUTRAL_PREDICTION"


def test_target_reached_and_inactive(config, db, quote_factory):
    at = 1_700_000_000_000_000_000
    engine = _engine(config, db)
    quote = quote_factory(ts_ns=at)
    prediction = _prediction(at_ns=at)
    reached = engine.assess(
        strategy="A", prediction=prediction, quote=quote, ticks=[], at_ns=prediction.target_ns
    )
    assert reached.target_units == 0
    assert reached.reason_code == "TARGET_REACHED"

    expired = engine.assess(
        strategy="A",
        prediction=_prediction(at_ns=at, status="EXPIRED"),
        quote=quote,
        ticks=[],
        at_ns=at,
    )
    assert expired.target_units == 0
    assert expired.reason_code == "PREDICTION_NOT_ACTIVE"


def test_not_yet_available_holds_current(config, db, quote_factory):
    at = 1_700_000_000_000_000_000
    engine = _engine(config, db)
    quote = quote_factory(ts_ns=at)
    prediction = _prediction(at_ns=at)
    prediction.available_at_ns = at + 1
    result = engine.assess(
        strategy="A", prediction=prediction, quote=quote, ticks=[], at_ns=at
    )
    assert result.reason_code == "PREDICTION_NOT_AVAILABLE"


def test_stale_quote_and_market_closed_gates(config, db, quote_factory):
    at = 1_700_000_000_000_000_000
    engine = _engine(config, db)
    stale = quote_factory(ts_ns=at - 4_000_000_000)
    result = engine.assess(
        strategy="A", prediction=_prediction(at_ns=at), quote=stale, ticks=[], at_ns=at
    )
    assert result.reason_code == "STALE_QUOTE"

    closed = quote_factory(ts_ns=at, status="CLOSED")
    result = engine.assess(
        strategy="A", prediction=_prediction(at_ns=at), quote=closed, ticks=[], at_ns=at
    )
    assert result.reason_code == "MARKET_CLOSED"


def test_spread_and_execution_edge_gates(config, db, quote_factory):
    at = 1_700_000_000_000_000_000
    engine = _engine(config, db)
    wide = quote_factory(bid="150.000", ask="150.020", ts_ns=at)
    result = engine.assess(
        strategy="A", prediction=_prediction(at_ns=at), quote=wide, ticks=[], at_ns=at
    )
    assert result.reason_code == "SPREAD_LIMIT"

    tiny = _prediction(expected_return=1e-9, at_ns=at)
    edge = engine.assess(
        strategy="A",
        prediction=tiny,
        quote=quote_factory(ts_ns=at),
        ticks=[],
        at_ns=at,
    )
    assert edge.reason_code == "LOW_EXECUTION_EDGE"
    assert edge.target_units == 0


def test_systemone_target_flat_error_and_stale(config, db, quote_factory):
    at = 1_700_000_000_000_000_000
    quote = quote_factory(ts_ns=at)
    prediction = _prediction(at_ns=at)

    long_engine = _engine(config, db, StubSystemOne(_answer(at)))
    result = long_engine.assess(
        strategy="C", prediction=prediction, quote=quote, ticks=[], at_ns=at
    )
    assert result.reason_code == "SYSTEMONE_TARGET"
    assert result.target_units == 10_000
    assert result.systemone is not None

    flat_engine = _engine(config, db, StubSystemOne(_answer(at, TargetPosition.FLAT)))
    result = flat_engine.assess(
        strategy="C", prediction=prediction, quote=quote, ticks=[], at_ns=at
    )
    assert result.reason_code == "SYSTEMONE_FLAT"
    assert result.target_units == 0

    error_engine = _engine(
        config, db, StubSystemOne(_answer(at, error="timeout after 0.5s"))
    )
    result = error_engine.assess(
        strategy="C", prediction=prediction, quote=quote, ticks=[], at_ns=at
    )
    assert result.reason_code == "SYSTEMONE_ERROR"
    assert result.target_units == 0

    stale_engine = _engine(
        config, db, StubSystemOne(_answer(at - 10_000_000_000))
    )
    result = stale_engine.assess(
        strategy="C", prediction=prediction, quote=quote, ticks=[], at_ns=at
    )
    assert result.reason_code == "SYSTEMONE_STALE"
    assert result.target_units == 0


def test_systemone_disabled_uses_flat_fallback(config, db, quote_factory):
    at = 1_700_000_000_000_000_000
    engine = _engine(config, db)
    result = engine.assess(
        strategy="C",
        prediction=_prediction(at_ns=at),
        quote=quote_factory(ts_ns=at),
        ticks=[],
        at_ns=at,
    )
    assert result.reason_code == "SYSTEMONE_DISABLED"
    assert result.target_units == 0


def test_decide_and_execute_persists_audit_and_trade_lineage(config, db, quote_factory):
    at = 1_700_000_000_000_000_000
    engine = _engine(config, db)
    quote = quote_factory(ts_ns=at)
    result = engine.decide_and_execute(
        strategy="A",
        prediction=_prediction(at_ns=at),
        quote=quote,
        ticks=[],
        at_ns=at,
        market_tick_id=None,
    )
    assert result.action == "OPEN_LONG"
    assert result.target_units == 10_000
    assert result.decision_id is not None
    assert engine.broker.accounts["A"].position_units() == 10_000

    decisions = db.get_decision_logs("run_test", "A")
    assert len(decisions) == 1
    assert decisions[0]["action"] == "OPEN_LONG"
    assert decisions[0]["reason_code"] == "FOLLOW_PREDICTION"
    assert decisions[0]["llm_confidence"] == pytest.approx(0.6)
    assert decisions[0]["validity"] is not None
    assert decisions[0]["execution_confidence"] > 0.5
    assert "features" in decisions[0]["details_json"]

    orders = db.get_orders("run_test", "A")
    assert len(orders) == 1
    assert orders[0]["prediction_id"] == "pred_1"
    positions = db.get_positions("run_test", status="OPEN")
    assert len(positions) == 1
    assert positions[0]["prediction_id"] == "pred_1"


def test_trading_disabled_gate_vetoes_everything(config, db, quote_factory):
    config.decision.trading_enabled = False
    at = 1_700_000_000_000_000_000
    engine = _engine(config, db)
    wide = quote_factory(bid="150.000", ask="150.030", ts_ns=at)
    result = engine.assess(
        strategy="A", prediction=_prediction(at_ns=at), quote=wide, ticks=[], at_ns=at
    )
    assert result.action == "HOLD"
    assert result.reason_code == "TRADING_DISABLED"


def test_synthetic_data_reliability_veto(config, db, quote_factory):
    at = 1_700_000_000_000_000_000
    engine = _engine(config, db)
    prediction = replace(_prediction(at_ns=at), data_quality="synthetic")
    result = engine.assess(
        strategy="A", prediction=prediction, quote=quote_factory(ts_ns=at), ticks=[], at_ns=at
    )
    assert result.action == "HOLD"
    assert result.reason_code == "DATA_RELIABILITY_VETO"


def test_low_real_fraction_reliability_veto(config, db, quote_factory):
    at = 1_700_000_000_000_000_000
    config.decision.min_real_fraction = 0.5
    engine = _engine(config, db)
    prediction = replace(_prediction(at_ns=at), data_quality="mixed", real_frac=0.2)
    result = engine.assess(
        strategy="A", prediction=prediction, quote=quote_factory(ts_ns=at), ticks=[], at_ns=at
    )
    assert result.reason_code == "DATA_RELIABILITY_VETO"

    sufficient = replace(_prediction(at_ns=at), data_quality="mixed", real_frac=0.8)
    result = engine.assess(
        strategy="A", prediction=sufficient, quote=quote_factory(ts_ns=at), ticks=[], at_ns=at
    )
    assert result.reason_code == "FOLLOW_PREDICTION"


def test_missing_essential_fields_veto(config, db, quote_factory):
    at = 1_700_000_000_000_000_000
    engine = _engine(config, db)
    prediction = replace(_prediction(at_ns=at), missing_fields=["returns.5s", "quote.mid"])
    result = engine.assess(
        strategy="A", prediction=prediction, quote=quote_factory(ts_ns=at), ticks=[], at_ns=at
    )
    assert result.reason_code == "MISSING_ESSENTIAL_FIELDS"
    assert result.action == "HOLD"


def test_reliability_gate_precedes_spread_limit(config, db, quote_factory):
    at = 1_700_000_000_000_000_000
    engine = _engine(config, db)
    wide = quote_factory(bid="150.000", ask="150.030", ts_ns=at)
    prediction = replace(_prediction(at_ns=at), data_quality="synthetic")
    result = engine.assess(
        strategy="A", prediction=prediction, quote=wide, ticks=[], at_ns=at
    )
    assert result.reason_code == "DATA_RELIABILITY_VETO"
