from __future__ import annotations

import asyncio
import json

import pytest
import yaml
from conftest import _absolute_config_payload

from fx_experiment import model_sweep
from fx_experiment.config import load_config
from fx_experiment.service import ExperimentService
from fx_experiment.snapshot_replay import SnapshotReplayRunner
from fx_experiment.storage import Database

SOURCE_RUN_ID = "run_models_sweep_src"


@pytest.fixture(scope="module")
def source_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("models-sweep")
    payload = _absolute_config_payload(tmp)
    payload["prediction"]["pipeline_mode"] = "refreshed"
    path = tmp / "sweep-refreshed.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    cfg = load_config(path)
    asyncio.run(ExperimentService(cfg, run_id=SOURCE_RUN_ID, duration_s=4.0).run())
    return cfg


@pytest.fixture
def db(source_run):
    database = Database(source_run.db_path())
    yield database
    database.close()


def _fake_probe_factory(accepted_ids: set[str]):
    class _Client:
        def __init__(self, decision, seed=None):
            self.model = decision.model

        async def ask_role(self, request):
            assert self.model in accepted_ids, f"probe reached non-probeable model {self.model}"

            class _Out:
                role_id = "sweep_probe"
                choice = "NEUTRAL"
                score = 0.5
                probabilities = {}
                signals = []
                parse_status = "ok"

            class _Answer:
                output = _Out()
                raw = {}
                latency_ms = 1.0
                error = None
                parse_status = "ok"

            return _Answer()

        async def ask(self, request):  # not used for role path
            raise AssertionError("ask not used by role path")

        async def close(self):
            return None

    return _Client


@pytest.mark.slow
async def test_sweep_writes_report_with_candidates_and_baseline(
    source_run, db, tmp_path, monkeypatch
):
    monkeypatch.setattr(model_sweep, "models_endpoint", lambda url: ["fake-a", "fake-b", "model-c"])
    monkeypatch.setattr(
        model_sweep,
        "make_systemone_client",
        _fake_probe_factory({"fake-a", "fake-b", "model-c"}),
    )
    out = tmp_path / "models.md"

    exit_code = await model_sweep.sweep_models(
        source_run,
        db,
        source_run_id=SOURCE_RUN_ID,
        config_path=None,
        models=["fake-a", "fake-b", "model-c"],
        max_sessions=3,
        output=out,
        strict=False,
        base_url=None,
    )
    assert exit_code == 0
    report = out.read_text(encoding="utf-8")
    assert "BASELINE" in report
    assert "fake-a" in report
    assert "fake-b" in report
    assert "model-c" in report
    data = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert {row["model"] for row in data} >= {"fake-a", "fake-b", "model-c"}


def test_models_endpoint_parses_data(monkeypatch):
    class _Resp:
        def __init__(self, body):
            self.body = body

        def json(self):
            return self.body

    def fake_get(url, timeout=None):  # noqa: ARG001
        return _Resp({"data": [{"id": "model-x"}, {"id": "model-y"}, {"id": ""}]})

    monkeypatch.setattr(model_sweep.httpx, "get", fake_get)
    assert model_sweep.models_endpoint("http://endpoint.test/v1") == ["model-x", "model-y"]


def test_prompt_select_parses_numeric_and_names(monkeypatch, capsys):
    inputs = iter(["1, model-y"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    chosen = model_sweep.prompt_select(["model-x", "model-y"], "model-x")
    assert chosen == ["model-x", "model-y"]


def test_prompt_select_all_and_abort(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt="": "a")
    assert model_sweep.prompt_select(["m1", "m2"], "m1") == ["m1", "m2"]

    def _abort(prompt=""):
        raise SystemExit("aborted by user")

    monkeypatch.setattr("builtins.input", _abort)
    try:
        model_sweep.prompt_select(["m1"], "m1")
        assert False, "expected SystemExit"
    except SystemExit:
        pass
