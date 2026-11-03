from __future__ import annotations

from decimal import Decimal

import pytest

from fx_experiment.evaluation import Evaluator
from fx_experiment.storage import new_id


def _prediction(run_id: str, session_id: str, *, prediction_id: str, base_ts: int):
    return {
        "id": prediction_id,
        "run_id": run_id,
        "session_id": session_id,
        "origin_ns": base_ts,
        "available_at_ns": base_ts + 100_000_000,
        "target_ns": base_ts + 60_000_000_000,
        "status": "ACTIVE",
        "direction": "UP",
        "expected_return": 0.001,
        "confidence": 0.6,
        "expected_volatility": 0.0005,
        "agreement": 0.7,
        "directional_counts": {"UP": 5, "DOWN": 2, "NEUTRAL": 1},
        "consensus_evidence": ["a"],
        "conflicting_evidence": ["b"],
        "uncertainty": "mixed",
        "reasoning_summary": "because",
        "deterministic": {"direction": "UP"},
        "llm_raw_output": "{}",
        "prompt_sha256": "sha",
        "latency_ms": 1.0,
        "error": None,
        "created_at_ns": base_ts + 200_000_000,
        "base_mid": Decimal("150.0000"),
        "base_bid": Decimal("149.9990"),
        "base_ask": Decimal("150.0010"),
        "snapshot_id": None,
    }


def _tick(db, run_id: str, ts: int, mid: str):
    from fx_experiment.models import Quote

    value = Decimal(mid)
    quote = Quote(
        symbol="USD_JPY",
        bid=value - Decimal("0.001"),
        ask=value + Decimal("0.001"),
        market_ts_ns=ts,
        received_ts_ns=ts,
        source="test",
    )
    db.insert_tick(run_id, quote)


def test_evaluates_aggregated_prediction_at_all_horizons(config, db):
    run_id = "run_test"
    base_ts = 1_700_000_000_000_000_000
    _tick(db, run_id, base_ts, "150.000")
    _tick(db, run_id, base_ts + 10_000_000_000, "150.015")
    _tick(db, run_id, base_ts + 30_000_000_000, "149.985")
    _tick(db, run_id, base_ts + 60_000_000_000, "150.020")

    session_id = new_id("ses")
    prediction_id = new_id("pred")
    db.save_aggregated_prediction(
        _prediction(run_id, session_id, prediction_id=prediction_id, base_ts=base_ts)
    )

    evaluator = Evaluator(db, config)
    assert evaluator.evaluate_run(run_id) == 4
    assert evaluator.evaluate_run(run_id) == 0  # idempotent

    rows = {int(r["horizon_s"]): r for r in db.get_evaluations(run_id)}
    assert set(rows) == {0, 10, 30, 60}
    assert rows[0]["direction_correct"] == 0
    assert rows[10]["direction_correct"] == 1
    assert rows[30]["direction_correct"] == 0
    assert rows[60]["direction_correct"] == 1
    assert rows[10]["realized_return"] == pytest.approx(0.0001)
    assert rows[60]["expected_return_error"] == pytest.approx(0.001 - 0.0001333333333)

    metrics = evaluator.metrics(run_id)
    by_horizon = metrics["predictions"]["eval_by_horizon"]
    assert by_horizon[60]["n"] == 1
    assert by_horizon[60]["direction_accuracy"] == pytest.approx(1.0)
    assert metrics["trading"]["A"]["trades"] == 0
    assert metrics["systemone"]["calls"] == 0


def test_evaluates_agent_predictions(config, db):
    run_id = "run_test"
    base_ts = 1_700_000_000_000_000_000
    _tick(db, run_id, base_ts, "150.000")
    _tick(db, run_id, base_ts + 10_000_000_000, "150.015")
    _tick(db, run_id, base_ts + 30_000_000_000, "149.985")
    _tick(db, run_id, base_ts + 60_000_000_000, "150.020")

    snapshot = {
        "quote": {"mid": 150.0, "bid": 149.999, "ask": 150.001},
        "origin_ns": base_ts,
    }
    input_id = db.create_prediction_input(
        run_id, base_ts, base_ts + 60_000_000_000, base_ts, snapshot, "sha"
    )
    session_id = new_id("ses")
    db.create_session(
        session_id,
        run_id,
        base_ts,
        base_ts + 60_000_000_000,
        input_id,
        base_ts,
        False,
        1,
    )
    db.save_agent_prediction(
        prediction_id="agent_pred_1",
        run_id=run_id,
        session_id=session_id,
        agent_id="momentum",
        prompt_sha256="sha",
        rendered_prompt="prompt",
        output={
            "direction": "UP",
            "expected_return": 0.001,
            "confidence": 0.6,
            "expected_volatility": 0.0005,
            "key_evidence": [],
            "counter_evidence": [],
            "invalidation_conditions": [],
            "reasoning_summary": "",
        },
        raw_output="{}",
        status="OK",
        started_at_ns=base_ts,
        completed_at_ns=base_ts + 1,
        latency_ms=1.0,
        error=None,
        llm_call_id=None,
    )

    evaluator = Evaluator(db, config)
    assert evaluator.evaluate_run(run_id) == 4
    assert len(db.get_evaluations(run_id)) == 4
    metrics = evaluator.metrics(run_id)
    assert metrics["predictions"]["agents"]["momentum"]["60"]["n"] == 1
    assert metrics["predictions"]["agents"]["momentum"]["60"]["direction_accuracy"] == 1.0
