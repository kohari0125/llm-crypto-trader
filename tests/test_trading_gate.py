from __future__ import annotations

import asyncio

import pytest
import yaml
from conftest import _absolute_config_payload

from fx_experiment.config import load_config
from fx_experiment.service import ExperimentService
from fx_experiment.storage import Database


def _run_service(tmp_path, name: str, *, trading_enabled: bool, measurement_mode: bool):
    payload = _absolute_config_payload(tmp_path)
    payload["decision"]["trading_enabled"] = trading_enabled
    payload["decision"]["systemone_measurement_mode"] = measurement_mode
    payload["prediction"]["pipeline_mode"] = "refreshed"
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return load_config(path)


@pytest.mark.slow
async def test_trading_disabled_skips_systemone_calls(tmp_path):
    cfg = _run_service(tmp_path, "gate-off", trading_enabled=False, measurement_mode=False)
    run_id = "run_gate_off"
    await ExperimentService(cfg, run_id=run_id, duration_s=3.0).run()
    db = Database(cfg.db_path())
    try:
        assert db.get_run(run_id)["status"] == "COMPLETED"
        assert db.get_systemone_calls(run_id) == []
    finally:
        db.close()


@pytest.mark.slow
async def test_measurement_mode_submits_systemone_without_trading(tmp_path):
    cfg = _run_service(tmp_path, "gate-measure", trading_enabled=False, measurement_mode=True)
    run_id = "run_gate_measure"
    await ExperimentService(cfg, run_id=run_id, duration_s=3.0).run()
    db = Database(cfg.db_path())
    try:
        assert db.get_run(run_id)["status"] == "COMPLETED"
        assert len(db.get_systemone_calls(run_id)) > 0
        # Trading stays disabled: no orders were placed.
        assert db.get_trade_results(run_id) == []
        decision_rows = db.get_decision_logs(run_id, limit=1_000_000)
        assert decision_rows
        assert {row["action"] for row in decision_rows} == {"HOLD"}
    finally:
        db.close()
