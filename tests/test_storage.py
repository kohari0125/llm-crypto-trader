from __future__ import annotations

from decimal import Decimal

import pytest

from fx_experiment.storage import Database, new_id


def _prediction(run_id: str, session_id: str, prediction_id: str, **overrides):
    payload = {
        "id": prediction_id,
        "run_id": run_id,
        "session_id": session_id,
        "origin_ns": 1_000_000_000,
        "available_at_ns": 1_100_000_000,
        "target_ns": 61_000_000_000,
        "status": "ACTIVE",
        "direction": "UP",
        "expected_return": 0.0005,
        "confidence": 0.6,
        "expected_volatility": 0.0004,
        "agreement": 0.7,
        "directional_counts": {"UP": 5, "DOWN": 2, "NEUTRAL": 1},
        "consensus_evidence": ["a"],
        "conflicting_evidence": ["b"],
        "uncertainty": "mixed",
        "reasoning_summary": "because",
        "deterministic": {"direction": "UP"},
        "llm_raw_output": "{}",
        "prompt_sha256": "abc",
        "latency_ms": 12.5,
        "error": None,
        "created_at_ns": 1_200_000_000,
        "base_mid": Decimal("150.0015"),
        "base_bid": Decimal("150.000"),
        "base_ask": Decimal("150.003"),
        "snapshot_id": None,
    }
    payload.update(overrides)
    return payload


def test_ticks_and_candle_roundtrip(db: Database, quote_factory, candle_factory):
    run_id = "run_test"
    first = quote_factory(ts_ns=1_000_000_000, volume=2.5)
    second = quote_factory(ts_ns=2_000_000_000, bid="150.010", ask="150.013")
    invalid = quote_factory(ts_ns=3_000_000_000, is_valid=False)
    first_id = db.insert_tick(run_id, first)
    db.insert_tick(run_id, second)
    db.insert_tick(run_id, invalid)

    assert db.get_tick_at_or_before(run_id, 1_500_000_000)["id"] == first_id
    assert db.get_tick_at_or_before(run_id, 1_500_000_000)["volume"] == pytest.approx(2.5)
    assert db.get_tick_at_or_after(run_id, 1_500_000_000)["received_ts_ns"] == 2_000_000_000
    assert db.get_tick_at_or_after(run_id, 1_500_000_000)["volume"] is None
    assert len(db.get_ticks_between(run_id, 0, 9_000_000_000)) == 2
    assert len(db.get_ticks_between(run_id, 0, 9_000_000_000, valid_only=False)) == 3
    assert db.latest_tick(run_id)["is_valid"] == 0

    candle = candle_factory(index=0, open_price="150.000", close_price="150.010", volume=7.25)
    db.upsert_candle(run_id, candle)
    candle.close = Decimal("150.020")
    db.upsert_candle(run_id, candle)
    stored = db.get_candles(run_id, "USD_JPY", 60)
    assert len(stored) == 1
    assert stored[0].close == Decimal("150.020")
    assert stored[0].volume == pytest.approx(7.25)

    incomplete = candle_factory(index=1, complete=False)
    db.upsert_candle(run_id, incomplete)
    assert len(db.get_candles(run_id, "USD_JPY", 60)) == 1


def test_prediction_inputs_sessions_and_predictions(db: Database, quote_factory):
    run_id = "run_test"
    quote = quote_factory(ts_ns=1_000_000_000)
    snapshot = {"quote": {"bid": str(quote.bid)}, "origin_ns": 1_000_000_000}
    input_id = db.create_prediction_input(
        run_id, 1_000_000_000, 61_000_000_000, 1_000_000_000, snapshot, "sha"
    )
    stored_input = db.get_prediction_input(input_id)
    assert stored_input["snapshot"]["origin_ns"] == 1_000_000_000
    assert stored_input["snapshot_sha256"] == "sha"

    session_id = new_id("ses")
    db.create_session(
        session_id,
        run_id,
        1_000_000_000,
        61_000_000_000,
        input_id,
        1_000_000_000,
        False,
        1,
    )
    db.update_session(
        session_id,
        status="COMPLETED",
        processing_started_at_ns=1_010_000_000,
        completed_at_ns=1_020_000_000,
        queue_wait_ms=10.0,
        inference_ms=10.0,
    )
    session = db.get_sessions(run_id)[0]
    assert session["status"] == "COMPLETED"
    assert session["queue_wait_ms"] == 10.0

    prediction_id = new_id("pred")
    db.save_aggregated_prediction(_prediction(run_id, session_id, prediction_id))
    stored = db.get_aggregated_prediction(prediction_id)
    assert stored["direction"] == "UP"
    assert stored["base_mid"] == "150.0015"
    assert db.active_aggregated_prediction(run_id, 2_000_000_000)["id"] == prediction_id
    assert db.active_aggregated_prediction(run_id, 62_000_000_000) is None
    assert db.count_predictions(run_id) == {"ACTIVE": 1}
    db.expire_predictions(run_id, 62_000_000_000)
    assert db.count_predictions(run_id) == {"EXPIRED": 1}


def test_matured_prediction_samples_join_and_filter(db: Database):
    run_id = "run_test"
    input_id = db.create_prediction_input(
        run_id, 1_000_000_000, 61_000_000_000, 1_000_000_000, {"quote": {"mid": "150.0"}}, "sha"
    )
    session_id = new_id("ses")
    prediction_id = new_id("pred")
    db.save_aggregated_prediction(
        _prediction(
            run_id,
            session_id,
            prediction_id,
            snapshot_id=input_id,
            deterministic={
                "data_quality": "mixed",
                "real_frac": 0.8,
                "missing_fields": ["returns.5s"],
            },
        )
    )
    db.save_session_mechanical_evaluation(
        run_id=run_id,
        session_id=session_id,
        aggregated_prediction_id=prediction_id,
        direction="UP",
        base_price="150.000",
        realized_price="150.150",
        realized_return=0.001,
        direction_correct=True,
        price_deviation=0.001,
    )

    # Not matured yet: target (61s) is beyond as_of.
    assert db.matured_prediction_samples(run_id, 1_000_000_000) == []

    rows = db.matured_prediction_samples(run_id, 100_000_000_000)
    assert len(rows) == 1
    row = rows[0]
    assert row["id"] == prediction_id
    assert row["realized_return"] == pytest.approx(0.001)
    assert row["data_quality"] == "mixed"
    assert row["real_frac"] == 0.8
    assert row["missing_fields"] == ["returns.5s"]
    assert row["snapshot"]["quote"]["mid"] == "150.0"


def test_matured_prediction_samples_without_realization(db: Database):
    run_id = "run_test"
    input_id = db.create_prediction_input(
        run_id, 1_000_000_000, 61_000_000_000, 1_000_000_000, {"quote": {"mid": "150.0"}}, "sha"
    )
    prediction_id = new_id("pred")
    db.save_aggregated_prediction(
        _prediction(run_id, new_id("ses"), prediction_id, snapshot_id=input_id)
    )
    rows = db.matured_prediction_samples(run_id, 100_000_000_000)
    assert len(rows) == 1
    assert rows[0]["realized_return"] is None
    assert rows[0]["data_quality"] == "unknown"
    assert rows[0]["real_frac"] is None
    assert rows[0]["missing_fields"] == []


def test_llm_systemone_decision_and_account_persistence(db: Database):
    run_id = "run_test"
    call_id = db.save_llm_call(
        run_id=run_id,
        session_id=None,
        purpose="agent",
        agent_id="momentum",
        provider="fake",
        model="fake-chat",
        endpoint="fake://",
        request_json="{}",
        prompt_sha256="sha",
        started_at_ns=1,
        finished_at_ns=2,
        latency_ms=1.0,
        attempt=1,
        http_status=200,
        success=True,
        error=None,
        raw_response="{}",
        parsed={"direction": "UP"},
        usage={"total_tokens": 1},
    )
    assert call_id == 1
    assert len(db.get_llm_calls(run_id)) == 1
    assert db.get_llm_latencies(run_id) == [1.0]

    db.save_systemone_call(
        run_id=run_id,
        prediction_id="pred",
        model="fake-systemone",
        endpoint="fake://",
        questions_sha256="sha",
        state={"a": 1},
        questions={"q": {}},
        raw_response={"answers": {}},
        target_position="LONG",
        validity_score=0.7,
        execution_quality=0.9,
        choice_confidence=1.0,
        latency_ms=2.0,
        success=True,
        error=None,
        started_at_ns=1,
        finished_at_ns=2,
    )
    assert len(db.get_systemone_calls(run_id)) == 1
    assert db.get_systemone_latencies(run_id) == [2.0]

    decision_id = db.save_decision_log(
        run_id=run_id,
        strategy="A",
        ts_ns=1,
        prediction_id="pred",
        market_tick_id=None,
        quote_age_ms=5.0,
        action="OPEN_LONG",
        target_units=10_000,
        current_units=0,
        validity=0.7,
        alignment=0.5,
        expected_remaining_return=0.0004,
        llm_confidence=0.6,
        execution_confidence=0.8,
        reason_code="FOLLOW",
        systemone_choice=None,
        systemone_validity=None,
        systemone_execution_quality=None,
        systemone_confidence={},
        decision_latency_ms=0.2,
        details={"x": 1},
    )
    db.update_decision_log(
        decision_id,
        action="OPEN_LONG",
        target_units=10_000,
        reason_code="FOLLOW_FILLED",
        details={"x": 2},
    )
    row = db.get_decision_logs(run_id)[0]
    assert row["reason_code"] == "FOLLOW_FILLED"
    assert row["llm_confidence"] == 0.6

    db.upsert_account(
        run_id,
        "A",
        Decimal("1000000"),
        Decimal("999000"),
        Decimal("999500"),
        Decimal("-1000"),
        Decimal("500"),
        "2026-01-01",
        Decimal("1000000"),
    )
    account = db.get_accounts(run_id)[0]
    assert account["strategy"] == "A"
    assert account["cash"] == "999000"


def test_prune_and_table_counts(db: Database, quote_factory, candle_factory):
    run_id = "run_test"
    db.insert_tick(run_id, quote_factory(ts_ns=1))
    db.upsert_candle(run_id, candle_factory(index=0))
    db.save_event(run_id, "INFO", "test", "hello", {})
    db.save_quality_event(run_id, "test", {})
    assert db.table_counts()["market_ticks"] == 1
    assert db.table_counts()["market_candles"] == 1
    db.prune(run_id)
    counts = db.table_counts()
    assert counts["market_ticks"] == 0
    assert counts["market_candles"] == 0
    # Events and quality counters are retained for audit.
    assert counts["events"] == 1
    assert counts["data_quality_events"] == 1
