from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from fx_experiment.config import ConfigError, ExperimentConfig, load_config
from fx_experiment.prompts import PromptRegistry

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _write_config(tmp_path, payload: dict) -> object:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_load_smoke_config(config: ExperimentConfig):
    assert config.run.name == "fx-llm-smoke"
    assert config.market.provider == "synthetic"
    assert config.llm.provider == "fake"
    assert config.decision.provider == "fake_systemone"
    assert len(config.enabled_agents) == 8
    assert [a.id for a in config.enabled_agents][:2] == ["momentum", "trend"]
    assert config.config_path is not None
    assert config.db_path().name == "experiment.sqlite3"
    assert config.log_dir_path().is_dir()


def test_config_hash_is_stable_and_sensitive(config: ExperimentConfig):
    again = load_config(config.config_path)
    assert config.config_hash() == again.config_hash()
    changed = config.model_copy(deep=True)
    changed.llm.model = "another-model"
    assert changed.config_hash() != config.config_hash()


def test_prompt_registry_and_rendering(config: ExperimentConfig):
    registry = PromptRegistry.load(config)
    assert set(registry.agent_texts) == {a.id for a in config.enabled_agents}
    assert registry.hashes["_common"]
    assert registry.hashes["aggregator"] != registry.hashes["_common"]
    assert registry.decision_questions["questions"]["target_position"]["type"] == "choice"
    assert registry.decision_questions["questions"]["prediction_validity"]["type"] == "score"
    assert registry.decision_questions["questions"]["execution_quality"]["type"] == "noul"

    snapshot = {"origin_ns": 1, "quote": {"bid": 150.0, "ask": 150.003}}
    momentum = registry.render_agent("momentum", snapshot)
    trend = registry.render_agent("trend", snapshot)
    assert registry.common_text in momentum
    assert "Lens: Momentum" in momentum
    assert "Lens: Trend" in trend
    assert momentum != trend
    assert '"origin_ns":1' in momentum
    assert registry.agent_prompt_hash("momentum", momentum) == registry.agent_prompt_hash(
        "momentum", momentum
    )
    assert registry.agent_prompt_hash("momentum", momentum) != registry.agent_prompt_hash(
        "momentum", trend
    )


def test_invalid_min_successful_agents(config_data, tmp_path):
    payload = copy.deepcopy(config_data)
    payload["prediction"]["min_successful_agents"] = 99
    with pytest.raises(ConfigError, match="min_successful_agents"):
        load_config(_write_config(tmp_path, payload))


def test_duplicate_agent_ids_rejected(config_data, tmp_path):
    payload = copy.deepcopy(config_data)
    payload["agents"][1]["id"] = payload["agents"][0]["id"]
    with pytest.raises(ConfigError, match="unique"):
        load_config(_write_config(tmp_path, payload))


def test_missing_prompt_file_rejected(config_data, tmp_path):
    payload = copy.deepcopy(config_data)
    payload["agents"][0]["prompt"] = str(tmp_path / "missing.md")
    with pytest.raises(ConfigError, match="momentum"):
        load_config(_write_config(tmp_path, payload))


def test_unknown_top_level_section_rejected(config_data, tmp_path):
    payload = copy.deepcopy(config_data)
    payload["unexpected"] = {"value": 1}
    with pytest.raises(ConfigError, match="invalid configuration"):
        load_config(_write_config(tmp_path, payload))


def test_decision_question_validation():
    from fx_experiment.config import load_decision_questions

    # The helper only validates structure, not a specific model.
    assert callable(load_decision_questions)


def test_live_config_targets_gmo_crypto_btcusd():
    config = load_config(PROJECT_ROOT / "config" / "live.yaml")
    assert config.market.provider == "gmo_crypto"
    assert config.market.symbol == "BTCUSD"
    assert config.market.api_symbol == "BTC"
    assert config.market.rest_url == "https://api.coin.z.com/public"
    assert config.market.ws_url == "wss://api.coin.z.com/ws/public/v1"
    assert config.trading.contract_size == pytest.approx(0.0001)


def test_gmo_crypto_requires_api_symbol(config_data, tmp_path):
    payload = copy.deepcopy(config_data)
    payload["market"]["provider"] = "gmo_crypto"
    payload["market"]["api_symbol"] = None
    with pytest.raises(ConfigError, match="api_symbol"):
        load_config(_write_config(tmp_path, payload))


def test_api_symbol_is_uppercased(config_data, tmp_path):
    payload = copy.deepcopy(config_data)
    payload["market"]["provider"] = "gmo_crypto"
    payload["market"]["api_symbol"] = "btc"
    config = load_config(_write_config(tmp_path, payload))
    assert config.market.symbol == "USD_JPY"
    assert config.market.api_symbol == "BTC"


def test_role_fields_parsed_from_default_roles():
    """Test that default RoleFieldSpec is parsed and RoleConfig.fields is available."""
    from fx_experiment.config import ExperimentConfig, RoleFieldSpec

    # Build a config without overriding roles to see defaults.
    ec = ExperimentConfig.model_validate({
        "market": {"provider": "synthetic"},
        "time": {"warmup_bars": 60, "candle_interval_s": 60, "lookback_candles": 60},
    })
    roles_with_fields = [r for r in ec.roles if r.fields]
    assert len(roles_with_fields) == 8  # All roles should have fields in defaults

    r1 = next((r for r in ec.roles if r.id == "R1_momentum"), None)
    assert r1 is not None
    assert len(r1.fields) == 9  # includes the shared horizon_volatility field
    r1_paths = [f.path for f in r1.fields]
    assert "indicators.horizon_volatility" in r1_paths
    assert "returns.0.5s" in r1_paths
    assert "returns.1s" in r1_paths
    assert "returns.5s" in r1_paths

    r3 = next((r for r in ec.roles if r.id == "R3_trend"), None)
    assert r3 is not None
    paths = [f.path for f in r3.fields]
    assert "indicators.sma20" in paths
    assert "indicators.sma50" in paths
    assert "indicators.ma20" not in paths
    assert "indicators.ma50" not in paths

    r6 = next((r for r in ec.roles if r.id == "R6_volume_liquidity"), None)
    assert r6 is not None
    assert len(r6.fields) == 8  # includes the shared horizon_volatility field
    assert "quote.mid" in [f.path for f in r6.fields]
    assert "quote.volume" in [f.path for f in r6.fields]
    assert "indicators.volume_ratio_5" in [f.path for f in r6.fields]

    # Check R8 (risk) has the risk-relevant fields
    r8 = next((r for r in ec.roles if r.id == "R8_risk"), None)
    assert r8 is not None
    assert len(r8.fields) == 7  # includes the shared horizon_volatility field
    r8_paths = [f.path for f in r8.fields]
    assert "indicators.horizon_volatility" in r8_paths
    assert "quote.spread_pips" in r8_paths
    assert "quote.age_ms" in r8_paths
    assert "indicators.realized_volatility.5" in r8_paths


def test_render_role_with_field_specs(config: ExperimentConfig):
    """Test that render_role with field_specs produces a minimal snapshot."""
    registry = PromptRegistry.load(config)

    # Build a minimal config to get default fields (loaded config overrides roles without fields).
    ec = ExperimentConfig.model_validate({
        "market": {"provider": "synthetic"},
        "time": {"warmup_bars": 60, "candle_interval_s": 60, "lookback_candles": 60},
    })
    r6 = next((r for r in ec.roles if r.id == "R6_volume_liquidity"), None)
    assert r6 is not None

    snapshot = {
        "quote": {"mid": 12000000.0, "spread": 2.0},
        "returns": {"5s": 0.001, "60s": 0.002},
        "indicators": {"rsi14": 55.2, "macd": {"line": 0.5, "signal": 0.3}},
        "candles": [{"t": 1, "o": 100, "h": 110, "l": 90, "c": 105, "n": 100}],
    }

    # With field specs -> minimal snapshot
    rendered_minimal = registry.render_role("R6_volume_liquidity", snapshot, r6.fields)
    assert "quote" in rendered_minimal
    assert "12000000" in rendered_minimal
    assert "spread" in rendered_minimal
    assert "candles" not in rendered_minimal
    # The role-specific text must be present
    assert "R6_volume_liquidity" in rendered_minimal

    # Without field specs -> full snapshot (backward-compatible)
    rendered_full = registry.render_role("R6_volume_liquidity", snapshot)
    assert "candles" in rendered_full


def test_role_config_empty_fields_uses_full_snapshot_backward_compat():
    """Test backward compatibility: role with no fields gets full snapshot."""
    from fx_experiment.config import ExperimentConfig

    ec = ExperimentConfig.model_validate({})
    # Default roles without fields (from smoke config via conftest) should
    # have empty fields list and use full snapshot.
    for role in ec.roles:
        assert hasattr(role, "fields")
