from __future__ import annotations

import pytest

from fx_experiment.config import ExperimentConfig
from fx_experiment.replay import ReplayEngine
from fx_experiment.service import ExperimentService
from fx_experiment.storage import Database


@pytest.mark.slow
async def test_end_to_end_offline_run_and_replay(config: ExperimentConfig):
    run_id = "run_e2e"
    service = ExperimentService(config, run_id=run_id, duration_s=6.0)
    await service.run()

    db = Database(config.db_path())
    try:
        run = db.get_run(run_id)
        assert run is not None
        assert run["status"] == "COMPLETED"
        assert run["stop_reason"] == "duration_elapsed"
        assert run["market_provider"] == "synthetic"
        assert run["config_hash"] == config.config_hash()

        sessions = db.count_sessions(run_id)
        predictions = db.count_predictions(run_id)
        assert sessions.get("COMPLETED", 0) >= 3
        # Predictions whose target has passed are retained as EXPIRED; only the
        # most recent one may still be ACTIVE when the short run stops.
        assert sum(predictions.values()) >= 3
        assert predictions.get("FAILED", 0) == 0
        assert set(predictions) <= {"ACTIVE", "EXPIRED"}

        llm_calls = db.get_llm_calls(run_id)
        completed = sessions.get("COMPLETED", 0)
        assert len(llm_calls) >= completed * 9
        assert len([c for c in llm_calls if c["purpose"] == "aggregator"]) >= completed
        assert all(c["model"] == config.llm.model for c in llm_calls)

        systemone_calls = db.get_systemone_calls(run_id)
        assert len(systemone_calls) > 0
        assert db.get_systemone_latencies(run_id)

        accounts = db.get_accounts(run_id)
        assert [a["strategy"] for a in accounts] == ["A", "B", "C"]
        decisions = db.get_decision_logs(run_id, limit=1_000_000)
        assert decisions
        assert {row["strategy"] for row in decisions} == {"A", "B", "C"}
        assert any(row["decision_latency_ms"] is not None for row in decisions)

        prompts = db.get_prompt_versions(run_id)
        assert {row["role"] for row in prompts} >= {"_common", "aggregator", "decision_questions"}
        assert all(row["sha256"] for row in prompts)

        events = db.get_events(run_id, limit=100)
        assert any(e["message"] == "experiment stopped" for e in events)

        quality = db.count_data_quality(run_id)
        assert isinstance(quality, dict)

        source_predictions = db.get_aggregated_predictions(run_id, limit=100)
        assert source_predictions
        assert all(row["prompt_sha256"] for row in source_predictions)

        replay_id = ReplayEngine(config, db, run_id).run(
            latency_mode="zero", max_ticks=500
        )
        assert db.get_run(replay_id)["status"] == "COMPLETED"
        replays = db.get_replays(run_id)
        assert len(replays) == 1
        assert replays[0]["id"] == replay_id
        assert replays[0]["latency_mode"] == "zero"
        assert db.get_aggregated_predictions(replay_id) == []
        assert db.get_decision_logs(replay_id, limit=1) != []
    finally:
        db.close()
