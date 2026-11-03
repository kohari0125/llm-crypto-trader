from __future__ import annotations

from typer.testing import CliRunner

from fx_experiment.cli import app

runner = CliRunner()


def test_config_validate_and_show(config_file):
    result = runner.invoke(app, ["config", "validate", "-c", str(config_file)])
    assert result.exit_code == 0, result.output
    assert "OK" in result.output
    assert "fx-llm-smoke" in result.output
    assert "momentum" in result.output

    result = runner.invoke(app, ["config", "show", "-c", str(config_file)])
    assert result.exit_code == 0, result.output
    assert '"provider": "synthetic"' in result.output
    # Only the environment variable name is shown; never the secret itself.
    assert '"api_key":' not in result.output
    assert "api_key_env" in result.output


def test_agents_list_and_show(config_file):
    result = runner.invoke(app, ["agents", "list", "-c", str(config_file)])
    assert result.exit_code == 0, result.output
    for agent in ("momentum", "trend", "mean_reversion", "contrarian"):
        assert agent in result.output
    assert "aggregator" in result.output

    result = runner.invoke(
        app, ["agents", "show", "-c", str(config_file), "-a", "momentum"]
    )
    assert result.exit_code == 0, result.output
    assert "Lens: Momentum" in result.output


def test_decision_questions_and_test(config_file):
    result = runner.invoke(app, ["decision", "questions", "-c", str(config_file)])
    assert result.exit_code == 0, result.output
    assert "target_position" in result.output
    assert "prediction_validity" in result.output
    assert "execution_quality" in result.output

    result = runner.invoke(
        app, ["decision", "test", "-c", str(config_file), "--direction", "UP"]
    )
    assert result.exit_code == 0, result.output
    assert "target_position: LONG" in result.output
    assert "fake_systemone" in result.output


def test_db_info_and_results_summary(config_file, db):
    result = runner.invoke(app, ["db", "info", "-c", str(config_file)])
    assert result.exit_code == 0, result.output
    assert "experiment_runs" in result.output
    assert "market_ticks" in result.output

    result = runner.invoke(app, ["results", "summary", "-c", str(config_file)])
    assert result.exit_code == 0, result.output
    assert "run_test" in result.output
    assert "Trading" in result.output

    result = runner.invoke(
        app, ["results", "summary", "-c", str(config_file), "--json"]
    )
    assert result.exit_code == 0, result.output
    assert '"sessions"' in result.output
    assert '"trading"' in result.output


def test_results_compare_and_export(config_file, db, tmp_path):
    result = runner.invoke(app, ["results", "compare", "-c", str(config_file)])
    assert result.exit_code == 0, result.output
    assert "run_test" in result.output

    output = tmp_path / "predictions.jsonl"
    result = runner.invoke(
        app,
        [
            "results",
            "export",
            "-c",
            str(config_file),
            "--what",
            "predictions",
            "--path",
            str(output),
            "--format",
            "jsonl",
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.exists()
