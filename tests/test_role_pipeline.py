from __future__ import annotations

import asyncio

import pytest

from fx_experiment.llm import FakeChatClient, LLMResponse
from fx_experiment.models import now_ns
from fx_experiment.prompts import PromptRegistry
from fx_experiment.role_pipeline import RolePipeline


class _GarbageCommitteeClient(FakeChatClient):
    async def complete(self, request):
        if request.purpose != "role_batch":
            return await super().complete(request)
        return LLMResponse(
            raw_text="committee says everything is bullish, no JSON here",
            parsed=None,
            parse_status="failed",
            parse_ok=False,
            error="empty or invalid JSON content",
            latency_ms=1.0,
            model=self.model,
        )


def _single_batch_config(tmp_path, config_data):
    import yaml

    from fx_experiment.config import load_config

    data = dict(config_data)
    data["prediction"] = {**config_data["prediction"], "roles_batch": "single"}
    path = tmp_path / "committee.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return load_config(path)


class _GarbageIntegrationClient(FakeChatClient):
    async def complete(self, request):
        if request.purpose != "integration":
            return await super().complete(request)
        return LLMResponse(
            raw_text="I think this looks bullish but here is no JSON.",
            parsed=None,
            parse_status="failed",
            parse_ok=False,
            error="empty or invalid JSON content",
            latency_ms=1.0,
            model=self.model,
        )


def _make_pipeline(config, db, chat_client):
    from fx_experiment.systemone import make_systemone_client

    registry = PromptRegistry.load(config)
    systemone = make_systemone_client(config.decision, seed=config.run.seed)
    return RolePipeline(
        config=config,
        db=db,
        run_id="run_test",
        registry=registry,
        chat_client=chat_client,
        systemone_client=systemone,
    )


@pytest.fixture
async def role_pipeline(config, db):
    from fx_experiment.systemone import make_systemone_client
    registry = PromptRegistry.load(config)
    client = FakeChatClient(config.llm, seed=config.run.seed)
    systemone = make_systemone_client(config.decision, seed=config.run.seed)
    instance = RolePipeline(config=config, db=db, run_id="run_test", registry=registry, chat_client=client, systemone_client=systemone)
    yield instance
    await instance.stop()
    await client.close()
    await systemone.close()


def _snapshot(config, quote_factory, history_factory, *, origin, target):
    from fx_experiment.indicators import build_snapshot

    candles = history_factory(80)
    quote = quote_factory(ts_ns=origin)
    ticks = [{"received_ts_ns": origin - 2_000_000_000, "mid": str(quote.mid)}]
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


async def test_role_pipeline_completes_session(config, db, quote_factory, history_factory, role_pipeline):
    origin = now_ns()
    target = origin + 5_000_000_000
    snapshot = _snapshot(config, quote_factory, history_factory, origin=origin, target=target)
    await role_pipeline.start()
    session_id = role_pipeline.enqueue(origin_ns=origin, target_ns=target, snapshot=snapshot, captured_at_ns=origin)
    assert session_id is not None
    assert await role_pipeline.wait_idle(timeout_s=10.0)

    outputs = db.get_role_outputs(session_id)
    assert len(outputs) == 8
    assert all(o["status"] == "OK" for o in outputs)
    assert all(o["parse_status"] == "ok" for o in outputs)
    assert all(set(o["probabilities"]) == {"UP", "DOWN", "NEUTRAL"} for o in outputs)

    preds = db.get_aggregated_predictions("run_test")
    assert len(preds) == 1
    assert preds[0]["direction"] in {"UP", "DOWN", "NEUTRAL"}
    assert preds[0]["directional_participation"] in {0.0, 1.0}
    assert preds[0]["aggregator_parse_status"] == "ok"
    assert preds[0]["expected_return_source"] == "disabled"


async def test_all_neutral_roles_stay_hold(config, db, quote_factory, history_factory):
    client = FakeChatClient(config.llm, seed=config.run.seed)
    pipeline = _make_pipeline(config, db, client)
    try:
        origin = now_ns()
        target = origin + 5_000_000_000
        candles = history_factory(80, step="0.0")
        quote = quote_factory(ts_ns=origin)
        ticks = [{"received_ts_ns": origin - 2_000_000_000, "mid": str(quote.mid)}]
        from fx_experiment.indicators import build_snapshot

        snapshot = build_snapshot(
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
        await pipeline.start()
        session_id = pipeline.enqueue(origin_ns=origin, target_ns=target, snapshot=snapshot, captured_at_ns=origin)
        assert session_id is not None
        assert await pipeline.wait_idle(timeout_s=10.0)
    finally:
        await pipeline.stop()
        await client.close()

    pred = db.get_aggregated_predictions("run_test")[0]
    assert pred["direction"] == "NEUTRAL"
    assert pred["neutral_ratio"] == pytest.approx(1.0)
    assert pred["directional_participation"] == 0.0
    assert pred["directional_agreement"] == 0.0
    assert pred["directional_score"] == 0.0


async def test_aggregator_parse_failure_yields_hold(config, db, quote_factory, history_factory):
    client = _GarbageIntegrationClient(config.llm, seed=config.run.seed)
    pipeline = _make_pipeline(config, db, client)
    try:
        origin = now_ns()
        target = origin + 5_000_000_000
        snapshot = _snapshot(config, quote_factory, history_factory, origin=origin, target=target)
        await pipeline.start()
        session_id = pipeline.enqueue(origin_ns=origin, target_ns=target, snapshot=snapshot, captured_at_ns=origin)
        assert session_id is not None
        assert await pipeline.wait_idle(timeout_s=10.0)
    finally:
        await pipeline.stop()
        await client.close()

    pred = db.get_aggregated_predictions("run_test")[0]
    assert pred["direction"] == "NEUTRAL"
    assert pred["aggregator_parse_status"] == "failed"
    roles = db.get_role_outputs(pred["session_id"])
    assert len(roles) == 8
    assert all(role["status"] == "OK" for role in roles)
    calls = db._rows("SELECT * FROM llm_calls WHERE purpose='integration'")
    assert calls and all(call["parse_status"] == "failed" for call in calls)


async def test_committee_mode_produces_role_outputs(config_data, db, tmp_path, quote_factory, history_factory):
    cfg = _single_batch_config(tmp_path, config_data)
    client = FakeChatClient(cfg.llm, seed=cfg.run.seed)
    pipeline = _make_pipeline(cfg, db, client)
    try:
        origin = now_ns()
        target = origin + 5_000_000_000
        snapshot = _snapshot(cfg, quote_factory, history_factory, origin=origin, target=target)
        await pipeline.start()
        session_id = pipeline.enqueue(origin_ns=origin, target_ns=target, snapshot=snapshot, captured_at_ns=origin)
        assert session_id is not None
        assert await pipeline.wait_idle(timeout_s=10.0)
    finally:
        await pipeline.stop()
        await client.close()

    outputs = db.get_role_outputs(session_id)
    assert len(outputs) == 8
    assert all(o["status"] == "OK" for o in outputs)
    role_batch_calls = db._rows("SELECT * FROM llm_calls WHERE purpose='role_batch'")
    assert len(role_batch_calls) == 1
    assert role_batch_calls[0]["success"] == 1
    assert "role" not in {c["purpose"] for c in db._rows("SELECT DISTINCT purpose FROM llm_calls")}


async def test_committee_failure_fails_session_without_parallel_fallback(
    config_data, db, tmp_path, quote_factory, history_factory
):
    cfg = _single_batch_config(tmp_path, config_data)
    client = _GarbageCommitteeClient(cfg.llm, seed=cfg.run.seed)
    pipeline = _make_pipeline(cfg, db, client)
    try:
        origin = now_ns()
        target = origin + 5_000_000_000
        snapshot = _snapshot(cfg, quote_factory, history_factory, origin=origin, target=target)
        await pipeline.start()
        session_id = pipeline.enqueue(origin_ns=origin, target_ns=target, snapshot=snapshot, captured_at_ns=origin)
        assert session_id is not None
        assert await pipeline.wait_idle(timeout_s=10.0)
    finally:
        await pipeline.stop()
        await client.close()

    # The single batched call is recorded and failed; no per-role fallback ran.
    role_batch_calls = db._rows("SELECT * FROM llm_calls WHERE purpose='role_batch'")
    assert len(role_batch_calls) == 1
    assert role_batch_calls[0]["success"] == 0
    assert not db._rows("SELECT id FROM llm_calls WHERE purpose='role'")
    assert not db._rows("SELECT id FROM llm_calls WHERE purpose='integration'")

    # All-fail sessions short-circuit before aggregation; the failed role
    # outputs are persisted for audit alongside the FAILED session row.
    outputs = db.get_role_outputs(session_id)
    assert len(outputs) == 8
    assert all(o["status"] != "OK" for o in outputs)
    assert db.count_sessions("run_test") == {"FAILED": 1}
    session = db._row("SELECT status, error FROM agent_sessions WHERE id=?", (session_id,))
    assert session["status"] == "FAILED"
    assert "0 of 8" in session["error"]
    assert db.get_aggregated_predictions("run_test") == []


async def test_role_pipeline_initial_weight_version(config, db, role_pipeline):
    w = db.get_latest_role_weight("run_test")
    assert w is not None
    assert w["version"] == 1
    assert len(w["weights"]) == 8


class _SampleDB:
    def __init__(self, rows: list[dict]):
        self._rows = rows

    def matured_prediction_samples(self, run_id: str, as_of_ns: int) -> list[dict]:
        return self._rows


def _matured_row(origin: int, *, realized: float, quality: str, real_frac: float) -> dict:
    return {
        "id": f"p_{origin}",
        "origin_ns": origin,
        "target_ns": origin + 60_000_000_000,
        "snapshot": {"quote": {"mid": "150.0"}, "indicators": {"close": 150.0}},
        "realized_return": realized,
        "data_quality": quality,
        "real_frac": real_frac,
        "missing_fields": [],
    }


async def test_refit_estimator_uses_only_real_matured_samples(config, db):
    from fx_experiment.estimators import RidgeReturnEstimator
    from fx_experiment.llm import FakeChatClient

    config.decision.min_real_fraction = 0.5
    config.decision.estimator_min_samples = 3
    client = FakeChatClient(config.llm, seed=config.run.seed)
    pipeline = _make_pipeline(config, db, client)
    try:
        estimator = RidgeReturnEstimator(alpha=1.0, min_samples=3)
        pipeline.estimator = estimator
        pipeline.db = _SampleDB(
            [
                _matured_row(1, realized=0.001, quality="real", real_frac=1.0),
                _matured_row(2, realized=0.002, quality="real", real_frac=1.0),
                _matured_row(3, realized=0.003, quality="real", real_frac=1.0),
                _matured_row(4, realized=0.004, quality="synthetic", real_frac=0.0),
                _matured_row(5, realized=0.005, quality="mixed", real_frac=0.2),
            ]
        )
        pipeline._refit_estimator(as_of_ns=1_000_000_000)
        assert estimator.is_ready
        assert estimator.metadata()["count"] == 3
    finally:
        await pipeline.stop()
        await client.close()


async def test_refit_estimator_below_minimum_stays_unready(config, db):
    from fx_experiment.estimators import RidgeReturnEstimator
    from fx_experiment.llm import FakeChatClient

    config.decision.min_real_fraction = 0.5
    config.decision.estimator_min_samples = 3
    client = FakeChatClient(config.llm, seed=config.run.seed)
    pipeline = _make_pipeline(config, db, client)
    try:
        estimator = RidgeReturnEstimator(alpha=1.0, min_samples=3)
        pipeline.estimator = estimator
        pipeline.db = _SampleDB(
            [
                _matured_row(1, realized=0.001, quality="real", real_frac=1.0),
                _matured_row(2, realized=0.002, quality="real", real_frac=1.0),
            ]
        )
        pipeline._refit_estimator(as_of_ns=1_000_000_000)
        assert not estimator.is_ready
        assert estimator.predict({}) is None
    finally:
        await pipeline.stop()
        await client.close()

async def test_deterministic_signal_propagates(config, db, quote_factory, history_factory, role_pipeline):
    """WS6: the signal is computed once per session and reaches every role prompt,
    the integration prompt, and the persisted deterministic audit dict."""
    from fx_experiment.aggressiveness import DEFAULT_PROFILES

    origin = now_ns()
    target = origin + 5_000_000_000
    snapshot = _snapshot(config, quote_factory, history_factory, origin=origin, target=target)
    await role_pipeline.start()
    session_id = role_pipeline.enqueue(origin_ns=origin, target_ns=target, snapshot=snapshot, captured_at_ns=origin)
    assert session_id is not None
    assert await role_pipeline.wait_idle(timeout_s=10.0)

    expected = DEFAULT_PROFILES[config.aggressiveness.level].signal_report(snapshot)

    # Persisted on the prediction for audit/replay.
    preds = db.get_aggregated_predictions("run_test")
    assert len(preds) == 1
    import json

    assert json.loads(preds[0]["deterministic_json"])["signal"] == expected

    # Injected verbatim into every role prompt and the integration prompt.
    rows = db._rows(
        "SELECT purpose, request_json FROM llm_calls WHERE session_id=? AND purpose IN ('role', 'integration')",
        (session_id,),
    )
    assert len(rows) == 9, rows
    for row in rows:
        assert "Deterministic Signal" in row["request_json"]
    # All eight role prompts carry the identical block (one computation per session).
    role_blocks = [r["request_json"].split("## Deterministic Signal")[1] for r in rows if r["purpose"] == "role"]
    assert all(b == role_blocks[0] for b in role_blocks)
