from __future__ import annotations

from typing import Any

from fx_experiment.aggregation import aggregate_role_probabilities
from fx_experiment.broker import PaperBroker
from fx_experiment.config import ExperimentConfig
from fx_experiment.decision import DecisionEngine, PredictionContext
from fx_experiment.storage import Database, new_id


def _role(role_id: str, choice: str, probabilities: dict[str, float] | None, status: str = "OK", parse_status: str = "ok") -> dict[str, Any]:
    return {
        "role_id": role_id,
        "choice": choice,
        "probabilities": probabilities,
        "status": status,
        "parse_status": parse_status,
    }


def _engine(config: ExperimentConfig, db: Database) -> DecisionEngine:
    broker = PaperBroker(config, db, "run_test")
    return DecisionEngine(config=config, db=db, run_id="run_test", broker=broker)


def _build_prediction(
    config: ExperimentConfig,
    db: Database,
    *,
    roles: list[dict[str, Any]],
    weights: dict[str, float],
    direction: str,
    expected_return: float,
    confidence: float,
    expected_return_source: str,
    estimator_name: str | None,
    data_quality: str,
    real_frac: float | None,
    missing_fields: list[str],
    at_ns: int,
) -> PredictionContext:
    """Build a prediction exactly the way the role pipeline persists one, then read it back.

    This reproduces the real chain: role outputs -> hybrid aggregation ->
    aggregated_predictions row -> PredictionContext -> decision engine.
    """
    aggregate = aggregate_role_probabilities(roles, weights)
    origin = at_ns - 10_000_000_000
    target = origin + 60_000_000_000
    prediction_id = new_id("pred")
    prediction = {
        "id": prediction_id,
        "run_id": "run_test",
        "session_id": new_id("ses"),
        "origin_ns": origin,
        "available_at_ns": origin,
        "target_ns": target,
        "status": "ACTIVE",
        "direction": direction,
        "expected_return": expected_return,
        "confidence": confidence,
        "expected_volatility": 0.0005,
        "agreement": aggregate.directional_agreement,
        "directional_counts": aggregate.directional_counts,
        "deterministic": {
            "data_quality": data_quality,
            "real_frac": real_frac,
            "missing_fields": missing_fields,
        },
        "llm_raw_output": "{}",
        "prompt_sha256": "abc",
        "created_at_ns": at_ns,
        "base_mid": "150.0015",
        "base_bid": "150.000",
        "base_ask": "150.003",
        "directional_score": aggregate.directional_score,
        "neutral_ratio": aggregate.neutral_ratio,
        "directional_participation": aggregate.directional_participation,
        "directional_agreement": aggregate.directional_agreement,
        "expected_return_source": expected_return_source,
        "estimator_name": estimator_name,
    }
    db.save_aggregated_prediction(prediction)
    row = db.get_aggregated_prediction(prediction_id)
    assert row is not None
    context = PredictionContext.from_row(row)
    assert str(context.base_mid) == "150.0015"
    return context


def test_all_neutral_reproduces_hold(config, db, quote_factory):
    """Category A (historical DOGE): every role NEUTRAL -> no trade.

    Real data (passes the reliability veto) and trading enabled, but the
    aggregate is unanimous-neutral, so the decision engine holds flat.
    """
    at = 1_700_000_000_000_000_000
    config.decision.trading_enabled = True
    config.decision.min_real_fraction = 0.5
    engine = _engine(config, db)

    roles = [
        _role("momentum", "NEUTRAL", {"UP": 0.1, "DOWN": 0.1, "NEUTRAL": 0.8}),
        _role("meanreversion", "NEUTRAL", {"UP": 0.2, "DOWN": 0.2, "NEUTRAL": 0.6}),
        _role("breakout", "NEUTRAL", {"UP": 0.3, "DOWN": 0.3, "NEUTRAL": 0.4}),
    ]
    prediction = _build_prediction(
        config,
        db,
        roles=roles,
        weights={r["role_id"]: 1.0 for r in roles},
        direction="NEUTRAL",
        expected_return=0.0,
        confidence=0.0,
        expected_return_source="estimator",
        estimator_name="ridge",
        data_quality="real",
        real_frac=1.0,
        missing_fields=[],
        at_ns=at,
    )
    assert prediction.directional_agreement == 0.0
    assert prediction.directional_score == 0.0

    result = engine.assess(
        strategy="A", prediction=prediction, quote=quote_factory(ts_ns=at), ticks=[], at_ns=at
    )
    assert result.reason_code == "NEUTRAL_PREDICTION"
    assert result.action == "HOLD"
    assert result.target_units == 0


def test_strong_signal_reproduces_trade(config, db, quote_factory):
    """Category B (strong historical signal): clear edge -> trade opens.

    Roles agree on UP, the estimator returns a strong expected return that
    clears the round-trip cost, and every gate passes, so strategy A follows.
    """
    at = 1_700_000_000_000_000_000
    config.decision.trading_enabled = True
    config.decision.min_real_fraction = 0.5
    engine = _engine(config, db)

    roles = [
        _role("momentum", "UP", {"UP": 0.85, "DOWN": 0.05, "NEUTRAL": 0.10}),
        _role("breakout", "UP", {"UP": 0.75, "DOWN": 0.15, "NEUTRAL": 0.10}),
        _role("sentiment", "UP", {"UP": 0.70, "DOWN": 0.10, "NEUTRAL": 0.20}),
    ]
    prediction = _build_prediction(
        config,
        db,
        roles=roles,
        weights={r["role_id"]: 1.0 for r in roles},
        direction="UP",
        expected_return=0.002,
        confidence=0.8,
        expected_return_source="estimator",
        estimator_name="ridge",
        data_quality="real",
        real_frac=1.0,
        missing_fields=[],
        at_ns=at,
    )
    assert prediction.directional_agreement > 0.8

    result = engine.assess(
        strategy="A", prediction=prediction, quote=quote_factory(ts_ns=at), ticks=[], at_ns=at
    )
    assert result.reason_code == "FOLLOW_PREDICTION"
    assert result.action == "OPEN_LONG"
    assert result.target_units == 10_000


def test_strong_signal_but_unreliable_data_holds(config, db, quote_factory):
    """Category B data guard: even a strong signal on synthetic data cannot trade."""
    at = 1_700_000_000_000_000_000
    config.decision.trading_enabled = True
    config.decision.min_real_fraction = 0.5
    engine = _engine(config, db)

    roles = [
        _role("momentum", "UP", {"UP": 0.9, "DOWN": 0.05, "NEUTRAL": 0.05}),
        _role("breakout", "UP", {"UP": 0.8, "DOWN": 0.1, "NEUTRAL": 0.10}),
    ]
    prediction = _build_prediction(
        config,
        db,
        roles=roles,
        weights={r["role_id"]: 1.0 for r in roles},
        direction="UP",
        expected_return=0.002,
        confidence=0.8,
        expected_return_source="estimator",
        estimator_name="ridge",
        data_quality="synthetic",
        real_frac=0.0,
        missing_fields=[],
        at_ns=at,
    )
    result = engine.assess(
        strategy="A", prediction=prediction, quote=quote_factory(ts_ns=at), ticks=[], at_ns=at
    )
    assert result.reason_code == "DATA_RELIABILITY_VETO"
    assert result.target_units == 0
