from __future__ import annotations

import asyncio
from decimal import Decimal

import pytest

from fx_experiment.indicators import build_snapshot
from fx_experiment.llm import FakeChatClient
from fx_experiment.models import AgentOutput, now_ns
from fx_experiment.prediction import AgentRun, PredictionPipeline
from fx_experiment.prompts import PromptRegistry


@pytest.fixture
async def pipeline(config, db):
    registry = PromptRegistry.load(config)
    client = FakeChatClient(config.llm, seed=config.run.seed)
    instance = PredictionPipeline(
        config=config,
        db=db,
        run_id="run_test",
        registry=registry,
        chat_client=client,
    )
    yield instance
    await instance.stop()
    await client.close()


def _snapshot(config, quote_factory, history_factory, *, origin: int, target: int):
    candles = history_factory(80)
    quote = quote_factory(ts_ns=origin)
    ticks = [
        {
            "received_ts_ns": origin - 2_000_000_000,
            "mid": str(quote.mid),
        }
    ]
    return build_snapshot(
        quote=quote,
        candles=candles,
        ticks=ticks,
        origin_ns=origin,
        target_ns=target,
        captured_at_ns=origin,
        pip_size=0.01,
        lookback_candles=config.time.lookback_candles,
        warmup_bars=config.time.warmup_bars,
        market_status="OPEN",
    )


def test_aggregation_ignores_neutral_return_and_uses_weighted_return(config):
    pipeline = PredictionPipeline.__new__(PredictionPipeline)

    def run(agent: str, direction: str, expected: float, confidence: float) -> AgentRun:
        return AgentRun(
            agent_id=agent,
            status="OK",
            output=AgentOutput(
                direction=direction,
                expected_return=expected,
                confidence=confidence,
                expected_volatility=0.0005,
                key_evidence=["x"],
                counter_evidence=[],
                invalidation_conditions=[],
                reasoning_summary="",
            ),
            raw_output="{}",
            latency_ms=1.0,
            error=None,
            llm_call_id=None,
            prompt_sha256="sha",
            rendered_prompt=None,
            started_at_ns=0,
            completed_at_ns=1,
        )

    # The neutral agent's nonzero expected_return must be ignored.
    aggregate = pipeline._aggregate_deterministic(
        [
            run("up", "UP", 0.001, 0.5),
            run("neutral", "NEUTRAL", 0.010, 0.5),
        ]
    )
    assert aggregate["direction"] == "UP"
    assert aggregate["expected_return"] == pytest.approx(0.0005)
    assert aggregate["directional_counts"] == {"UP": 1, "DOWN": 0, "NEUTRAL": 1}
    assert aggregate["neutral_weight"] == pytest.approx(0.5)

    neutral_only = pipeline._aggregate_deterministic(
        [run("neutral", "NEUTRAL", 0.010, 0.5)]
    )
    assert neutral_only["direction"] == "NEUTRAL"
    assert neutral_only["expected_return"] == 0.0

    down = pipeline._aggregate_deterministic(
        [
            run("up", "UP", 0.0002, 0.5),
            run("down", "DOWN", -0.0010, 0.5),
        ]
    )
    assert down["direction"] == "DOWN"
    assert down["expected_return"] == pytest.approx(-0.0004)


async def test_pipeline_completes_session_and_persists_audit(
    config, db, quote_factory, history_factory, pipeline
):
    origin = now_ns()
    target = origin + 5_000_000_000
    snapshot = _snapshot(config, quote_factory, history_factory, origin=origin, target=target)
    await pipeline.start()
    session_id = pipeline.enqueue(
        origin_ns=origin, target_ns=target, snapshot=snapshot, captured_at_ns=origin
    )
    assert session_id is not None
    assert await pipeline.wait_idle(timeout_s=10.0)

    sessions = db.get_sessions("run_test")
    assert len(sessions) == 1
    assert sessions[0]["status"] == "COMPLETED"
    assert sessions[0]["inference_ms"] is not None

    predictions = db.get_aggregated_predictions("run_test")
    assert len(predictions) == 1
    prediction = predictions[0]
    assert prediction["status"] == "ACTIVE"
    assert prediction["direction"] in {"UP", "DOWN", "NEUTRAL"}
    assert prediction["base_mid"] == str(quote_factory(ts_ns=origin).mid)

    agent_predictions = db.get_agent_predictions(session_id)
    assert len(agent_predictions) == 8
    assert all(row["status"] == "OK" for row in agent_predictions)
    assert all(row["rendered_prompt"] for row in agent_predictions)

    calls = db.get_llm_calls("run_test")
    assert len(calls) == 9  # 8 agents + aggregator
    assert len([c for c in calls if c["purpose"] == "agent"]) == 8
    assert len([c for c in calls if c["purpose"] == "aggregator"]) == 1
    assert all(c["prompt_sha256"] for c in calls)

    agreements = db.get_agreements("run_test")
    assert len(agreements) == 1
    assert agreements[0]["effective_agents"] > 1.0

    stored_input = db.get_prediction_input(sessions[0]["prediction_input_id"])
    assert stored_input["snapshot"]["origin_ns"] == origin
    assert stored_input["snapshot"]["quote"]["mid"] == snapshot["quote"]["mid"]


async def test_pipeline_stores_but_marks_expired_sessions(
    config, db, quote_factory, history_factory, pipeline
):
    origin = now_ns() - 20_000_000_000
    target = origin + 5_000_000_000
    snapshot = _snapshot(config, quote_factory, history_factory, origin=origin, target=target)
    await pipeline.start()
    session_id = pipeline.enqueue(
        origin_ns=origin, target_ns=target, snapshot=snapshot, captured_at_ns=origin
    )
    assert session_id is not None
    assert await pipeline.wait_idle(timeout_s=10.0)

    session = db.get_sessions("run_test")[0]
    assert session["expired_at_enqueue"] == 1
    assert session["status"] == "EXPIRED"
    prediction = db.get_aggregated_predictions("run_test")[0]
    assert prediction["status"] == "EXPIRED"
    assert prediction["available_at_ns"] >= target


async def test_pipeline_rejects_duplicate_or_older_origin(
    config, db, quote_factory, history_factory, pipeline
):
    origin = now_ns()
    target = origin + 5_000_000_000
    snapshot = _snapshot(config, quote_factory, history_factory, origin=origin, target=target)
    assert pipeline.enqueue(
        origin_ns=origin, target_ns=target, snapshot=snapshot, captured_at_ns=origin
    )
    assert (
        pipeline.enqueue(
            origin_ns=origin,
            target_ns=target,
            snapshot=snapshot,
            captured_at_ns=origin,
        )
        is None
    )
    assert (
        pipeline.enqueue(
            origin_ns=origin - 1,
            target_ns=target,
            snapshot=snapshot,
            captured_at_ns=origin,
        )
        is None
    )


async def test_pipeline_fails_when_too_few_agents_succeed(
    config, db, quote_factory, history_factory
):
    config = config.model_copy(deep=True)
    config.llm.fake_failure_rate = 1.0
    config.prediction.min_successful_agents = 8
    config.llm.max_retries = 0
    registry = PromptRegistry.load(config)
    client = FakeChatClient(config.llm, seed=config.run.seed)
    pipeline = PredictionPipeline(
        config=config,
        db=db,
        run_id="run_test",
        registry=registry,
        chat_client=client,
    )
    origin = now_ns()
    target = origin + 5_000_000_000
    snapshot = _snapshot(config, quote_factory, history_factory, origin=origin, target=target)
    await pipeline.start()
    pipeline.enqueue(
        origin_ns=origin, target_ns=target, snapshot=snapshot, captured_at_ns=origin
    )
    assert await pipeline.wait_idle(timeout_s=10.0)
    session = db.get_sessions("run_test")[0]
    assert session["status"] == "FAILED"
    assert "only 0 of 8 agents succeeded" in session["error"]
    assert db.get_aggregated_predictions("run_test") == []
    assert db.count_sessions("run_test") == {"FAILED": 1}
    await pipeline.stop()
    await client.close()
