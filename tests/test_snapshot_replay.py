from __future__ import annotations

import asyncio
import json

import pytest
import yaml
from conftest import _absolute_config_payload

from fx_experiment.config import load_config
from fx_experiment.replay_compare import compare_replay
from fx_experiment.service import ExperimentService
from fx_experiment.snapshot_replay import SnapshotReplayRunner
from fx_experiment.storage import Database

SOURCE_RUN_ID = "run_snapshot_refreshed_src"


@pytest.fixture(scope="module")
def source_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("snapshot-replay")
    payload = _absolute_config_payload(tmp)
    payload["prediction"]["pipeline_mode"] = "refreshed"
    path = tmp / "replay-refreshed.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    cfg = load_config(path)
    asyncio.run(ExperimentService(cfg, run_id=SOURCE_RUN_ID, duration_s=4.0).run())
    return cfg


@pytest.fixture
def db(source_run):
    database = Database(source_run.db_path())
    yield database
    database.close()


def _points_match_inputs(db, replay_id: str) -> bool:
    points = db.get_snapshot_replay_points(replay_id)
    inputs = {int(r["origin_ns"]): r for r in db.get_prediction_inputs(SOURCE_RUN_ID)}
    for point in points:
        src = inputs.get(int(point["origin_ns"]))
        if src is None or int(src["target_ns"]) != int(point["target_ns"]):
            return False
    return True


@pytest.mark.slow
async def test_snapshot_replay_links_and_preserves_timestamps(source_run, db):
    runner_db = Database(source_run.db_path())
    try:
        replay_id = await SnapshotReplayRunner(source_run, runner_db, SOURCE_RUN_ID).run()
    finally:
        runner_db.close()

    replay_run = db.get_run(replay_id)
    assert replay_run is not None
    assert replay_run["status"] == "COMPLETED"
    assert replay_run["stop_reason"] == "snapshot_replay_complete"

    replays = db.get_replays(SOURCE_RUN_ID)
    row = next(r for r in replays if r["id"] == replay_id)
    assert row["mode"] == "snapshot"
    assert row["status"] == "COMPLETED"
    assert row["latency_mode"] == "source"
    result = json.loads(row["result_json"])
    assert result["enqueued"] >= 1
    assert result["linked_points"] == result["enqueued"]

    points = db.get_snapshot_replay_points(replay_id)
    assert points
    assert _points_match_inputs(db, replay_id)
    for point in points:
        assert int(point["target_ns"]) > int(point["origin_ns"])

    replay_predictions = db.get_aggregated_predictions(replay_id)
    assert len(replay_predictions) == len(points)
    by_origin = {int(p["origin_ns"]): p for p in replay_predictions}
    inputs = {int(r["origin_ns"]): r for r in db.get_prediction_inputs(SOURCE_RUN_ID)}
    for origin, pred in by_origin.items():
        assert int(pred["target_ns"]) == int(inputs[origin]["target_ns"])

    # Replays never touch the broker or the decision engine.
    assert db.get_trade_results(replay_id) == []
    assert db.get_decision_logs(replay_id, limit=10) == []

    # Prompts are persisted for the replay run like any other run.
    prompts = db.get_prompt_versions(replay_id)
    assert {row["role"] for row in prompts} >= {"_common", "aggregator"}


@pytest.mark.slow
async def test_snapshot_replay_overrides_preserve_prompt_loading(source_run, db):
    runner_db = Database(source_run.db_path())
    try:
        replay_id = await SnapshotReplayRunner(source_run, runner_db, SOURCE_RUN_ID).run(
            max_sessions=2,
            roles_batch="single",
            integration_payload="slim",
        )
    finally:
        runner_db.close()

    replay_run = db.get_run(replay_id)
    assert replay_run is not None
    assert replay_run["status"] == "COMPLETED"
    preds = db.get_aggregated_predictions(replay_id)
    assert len(preds) == 2


@pytest.mark.slow
async def test_snapshot_replay_max_sessions_limits_points(source_run, db):
    runner_db = Database(source_run.db_path())
    try:
        replay_id = await SnapshotReplayRunner(source_run, runner_db, SOURCE_RUN_ID).run(max_sessions=2)
    finally:
        runner_db.close()

    points = db.get_snapshot_replay_points(replay_id)
    assert len(points) == 2
    assert [p["origin_ns"] for p in points] == sorted(p["origin_ns"] for p in points)


@pytest.mark.slow
async def test_compare_replay_reports_costs_and_tokens(source_run, db):
    runner_db = Database(source_run.db_path())
    try:
        replay_id = await SnapshotReplayRunner(source_run, runner_db, SOURCE_RUN_ID).run()
    finally:
        runner_db.close()

    report = compare_replay(
        db,
        source_run_id=SOURCE_RUN_ID,
        replay_run_id=replay_id,
        source_cfg=source_run,
        replay_cfg=source_run,
    )

    assert report["points"] == len(report["matched"]) >= 1
    for key in ("evaluation", "net_returns", "source", "replay"):
        assert key in report
    for label in ("source", "replay"):
        block = report[label]
        assert block["llm_calls"] > 0
        assert block["tokens_total"] >= 0
        assert set(block["acceptance"]) == {"eligible", "accepted", "rejected"}
        assert set(report["net_returns"][label]) == {"0", "10", "30", "60"}
        assert set(report["evaluation"][label]) <= {"0", "10", "30", "60"}


@pytest.mark.slow
async def test_compare_replay_rejects_unknown_run(source_run, db):
    with pytest.raises(ValueError, match="replay run not found"):
        compare_replay(db, source_run_id=SOURCE_RUN_ID, replay_run_id="run_does_not_exist")
