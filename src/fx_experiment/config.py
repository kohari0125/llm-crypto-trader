from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ConfigError(ValueError):
    """Raised when an experiment configuration is invalid."""


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "fx-llm-experiment"
    variant: str = "baseline"
    replicate: int = 1
    duration_s: float | None = None
    seed: int = 42
    notes: str = ""


class TimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prediction_interval_s: float = 10.0
    prediction_horizon_s: float = 60.0
    decision_interval_ms: int = 500
    warmup_bars: int = 60
    candle_interval_s: int = 60
    lookback_candles: int = 60
    scheduler_grace_ms: int = 500

    @field_validator("prediction_interval_s", "prediction_horizon_s", "candle_interval_s")
    @classmethod
    def _positive_seconds(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("must be positive")
        return value

    @field_validator("decision_interval_ms")
    @classmethod
    def _positive_decision_interval(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("must be positive")
        return value


class MarketConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["gmo_fx", "gmo_crypto", "synthetic"] = "synthetic"
    # Internal symbol used in quotes, candles, predictions, and SQLite.
    symbol: str = "BTCUSD"
    # GMO Coin public API symbol. GMO lists BTC/JPY as "BTC"; BTCUSD is the
    # experiment's internal name for that market, not a GMO API symbol.
    api_symbol: str | None = None
    rest_url: str = "https://api.coin.z.com/public"
    ws_url: str = "wss://api.coin.z.com/ws/public/v1"
    ws_control_min_interval_s: float = 1.0
    bootstrap_days: int = 2
    stale_quote_ms: int = 5000
    max_spread_pips: float = 1000.0
    tick_size: float = 1.0
    # "pip" is the legacy name for the displayed price unit. For BTC/JPY it is
    # 1 JPY, matching GMO's tick size.
    pip_size: float = 1.0
    reconnect_min_s: float = 1.0
    reconnect_max_s: float = 30.0
    status_poll_s: float = 30.0
    # If the public WebSocket stops delivering ticker frames, poll the REST
    # ticker so a foreground live run still receives quotes. Set the interval
    # to 0 to disable the fallback.
    rest_fallback_interval_s: float = 2.0
    ws_stale_after_s: float = 10.0
    synthetic_tick_ms: int = 250
    synthetic_seed: int = 42
    synthetic_start_price: float = 12_000_000.0
    synthetic_volatility_pips: float = 5.0
    synthetic_spread_pips: float = 2.0
    synthetic_history_bars: int = 180
    max_jump_pips: float = 100_000.0
    timestamp_future_tolerance_ms: int = 2000

    @field_validator("symbol")
    @classmethod
    def _symbol_upper(cls, value: str) -> str:
        return value.upper()

    @field_validator("api_symbol")
    @classmethod
    def _api_symbol_upper(cls, value: str | None) -> str | None:
        return value.upper() if value else None

    @model_validator(mode="after")
    def _api_symbol_required(self) -> "MarketConfig":
        if self.provider == "gmo_crypto" and not self.api_symbol:
            raise ValueError("market.api_symbol is required when provider is 'gmo_crypto'")
        return self

    @field_validator("stale_quote_ms", "synthetic_tick_ms", "synthetic_history_bars")
    @classmethod
    def _positive_int(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("must be positive")
        return value

    @field_validator("rest_fallback_interval_s")
    @classmethod
    def _non_negative_fallback_interval(cls, value: float) -> float:
        if value < 0:
            raise ValueError("must be non-negative")
        return value

    @field_validator("ws_stale_after_s")
    @classmethod
    def _positive_ws_stale(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("must be positive")
        return value


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["fake", "openai_compat"] = "fake"
    base_url: str = "http://REMOVED:1234/v1"
    model: str = "fake-chat"
    api_key_env: str = "LLM_API_KEY"
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 700
    timeout_s: float = 120.0
    max_retries: int = 2
    structured_output: Literal["json_schema", "json_object", "prompt"] = "json_schema"
    concurrency: int = 5
    fake_latency_ms: int = 40
    fake_failure_rate: float = 0.0
    seed: int | None = None
    # Disable model "thinking" by default so responses are clean JSON and
    # max_tokens is not consumed by reasoning traces. Set to None/{} to
    # leave the server's default behaviour untouched.
    reasoning_effort: str | None = "none"
    chat_template_kwargs: dict[str, Any] = Field(
        default_factory=lambda: {"enable_thinking": False}
    )
    extra_body: dict[str, Any] = Field(default_factory=dict)


class AggregatorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = "agents/aggregator.md"
    temperature: float = 0.2
    max_tokens: int = 900


class PromptConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Shared framing for the legacy analyst pipeline (agents/*).
    common: str = "agents/_common.md"
    # Shared framing for the refreshed role pipeline (roles/*). Kept separate
    # from ``common`` so the asset-specific legacy BTCUSD prompt (its "neutral
    # by default" bias) is *not* injected into the role prompt, where it would
    # cancel out the Aggressiveness thresholds.
    role_common: str = "roles/_role_common.md"


class DecisionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["fake_systemone", "systemone"] = "fake_systemone"
    base_url: str = "http://REMOVED:1234/v1"
    model: str = "fake-systemone"
    api_key_env: str = "SYSTEMONE_API_KEY"
    timeout_ms: int = 500
    systemone_timeout_ms: int = 60000
    systemone_connect_ms: int = 5000
    max_answer_age_ms: int = 1500
    min_interval_ms: int = 500
    questions_file: str = "decisions/adaptive_systemone.yaml"
    fallback: Literal["flat", "hold"] = "flat"
    fake_latency_ms: int = 20
    fake_failure_rate: float = 0.0
    min_remaining_s: float = 1.0
    neutral_hold: bool = True
    min_execution_confidence: float = 0.5
    trading_enabled: bool = False
    estimator: Literal["disabled", "zero", "historical_mean", "ridge"] = "disabled"
    estimator_min_samples: int = 30
    estimator_alpha: float = 1.0
    min_real_fraction: float = 0.5
    # When trading is disabled, the TRADING_DISABLED gate short-circuits before
    # consulting System One; submitting anyway costs one local-model call per
    # decision tick with zero information value. Keep False for live runs;
    # enable only for research/measurement of the gate itself.
    systemone_measurement_mode: bool = False

    @field_validator("timeout_ms", "max_answer_age_ms", "min_interval_ms")
    @classmethod
    def _positive_ms(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("must be positive")
        return value

    @field_validator("min_execution_confidence", "min_real_fraction")
    @classmethod
    def _confidence_range(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("must be within [0, 1]")
        return value

    @field_validator("estimator_min_samples")
    @classmethod
    def _positive_samples(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("must be positive")
        return value

    @field_validator("estimator_alpha")
    @classmethod
    def _positive_alpha(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("must be positive")
        return value


class TradingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    initial_capital_jpy: float = 1_000_000.0
    units_per_signal: int = 100
    # Asset quantity represented by one integer broker unit. The paper broker
    # keeps integer units for storage/audit compatibility and scales PnL,
    # notional, spread, slippage, and commission by this value.
    contract_size: float = 1.0
    size_step: int = 1
    max_positions: int = 1
    max_leverage: float = 10.0
    commission_bps: float = 0.0
    slippage_pips: float = 0.1
    max_spread_pips: float = 1000.0
    daily_loss_limit_pct: float = 2.0
    close_at_target: bool = True
    force_flat_on_market_close: bool = True
    close_positions_on_stop: bool = True
    performance_snapshot_interval_s: float = 5.0

    @field_validator("initial_capital_jpy", "max_leverage", "contract_size")
    @classmethod
    def _positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("must be positive")
        return value

    @field_validator("units_per_signal", "size_step", "max_positions")
    @classmethod
    def _positive_int(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("must be positive")
        return value


class AgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    prompt: str
    enabled: bool = True

    @field_validator("id")
    @classmethod
    def _id_safe(cls, value: str) -> str:
        value = value.strip()
        if not value or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in value):
            raise ValueError("agent id must contain only letters, digits, '_' or '-'")
        return value


class RoleFieldSpec(BaseModel):
    """Specification for a single field that a role needs from the snapshot.

    The path uses dot-notation to reference nested keys in the snapshot dict.
    Example: 'returns.5s', 'indicators.realized_volatility.5', 'quote.mid'.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    """Human-readable label (e.g. '5s return')."""
    path: str
    """Dot-separated path inside the snapshot dict."""


class RoleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    prompt: str
    enabled: bool = True
    initial_weight: float = 1.0
    fields: list[RoleFieldSpec] = Field(default_factory=list)
    """Per-role fields used for minimal snapshot mode (Case B).
    When empty (the default), the full snapshot is used (backward-compatible)."""

    @field_validator("id")
    @classmethod
    def _id_safe(cls, value: str) -> str:
        value = value.strip()
        if not value or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in value):
            raise ValueError("role id must contain only letters, digits, '_' or '-'")
        return value

    @field_validator("initial_weight")
    @classmethod
    def _weight_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("initial_weight must be positive")
        return value


class RoleWeightConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_weight: float = 0.1
    max_weight: float = 5.0
    max_change_per_audit: float = 0.25
    audit_interval_sessions: int = 20
    min_samples_per_role: int = 5
    min_eval_samples: int = 5
    oscillation_guard_window: int = 3
    oscillation_guard_threshold: float = 0.1

    @field_validator("min_weight", "max_weight")
    @classmethod
    def _positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("must be positive")
        return value


class StorageConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = "var/fx_experiment.sqlite3"
    retention_days: int | None = None
    vacuum_on_start: bool = False


class LoggingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    level: str = "INFO"
    dir: str = "var/log"
    json_logs: bool = Field(default=True, alias="json")


class PredictionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_successful_agents: int = 1
    max_backlog_warn: int = 10
    max_backlog_pause: int | None = None
    store_rendered_prompts: bool = True
    neutral_accuracy_threshold: float = 0.0
    pipeline_mode: Literal["legacy", "refreshed"] = "legacy"
    # WS6+: "full" sends every role's structured output to the integration
    # prompt; "slim" sends only role_id/choice/score/weight per role.
    integration_payload: Literal["full", "slim"] = "full"
    # WS6+: "parallel" fans out one LLM call per role; "single" asks for all
    # role outputs in one batched committee call (line-by-line parity).
    roles_batch: Literal["parallel", "single"] = "parallel"


class AggressivenessConfig(BaseModel):
    """Prediction-sensitivity policy for the refreshed (roles) pipeline.

    ``level`` selects one of the three built-in vol/spread-normalized profiles
    (see :mod:`fx_experiment.aggressiveness`).  This affects *how readily the
    prediction layer calls UP/DOWN vs NEUTRAL/HOLD* only; it never alters the
    trading gates (edge, execution confidence, spread, reliability,
    ``trading_enabled``).  ``profiles`` lets an experiment override individual
    coefficients per level without code changes.
    """

    model_config = ConfigDict(extra="forbid")

    level: Literal["conservative", "balanced", "aggressive"] = "balanced"
    profiles: dict[str, dict[str, float]] = Field(default_factory=dict)

    @field_validator("profiles")
    @classmethod
    def _known_levels(cls, value: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        allowed = {"conservative", "balanced", "aggressive"}
        for name in value:
            if name not in allowed:
                raise ValueError(f"unknown aggressiveness profile: {name!r}")
        return value


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run: RunConfig = Field(default_factory=RunConfig)
    time: TimeConfig = Field(default_factory=TimeConfig)
    market: MarketConfig = Field(default_factory=MarketConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    prompts: PromptConfig = Field(default_factory=PromptConfig)
    aggregator: AggregatorConfig = Field(default_factory=AggregatorConfig)
    aggressiveness: AggressivenessConfig = Field(default_factory=AggressivenessConfig)
    decision: DecisionConfig = Field(default_factory=DecisionConfig)
    role_weight: RoleWeightConfig = Field(default_factory=RoleWeightConfig)
    trading: TradingConfig = Field(default_factory=TradingConfig)
    prediction: PredictionConfig = Field(default_factory=PredictionConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    agents: list[AgentConfig] = Field(
        default_factory=lambda: [
            AgentConfig(id="momentum", prompt="agents/momentum.md"),
            AgentConfig(id="trend", prompt="agents/trend.md"),
            AgentConfig(id="mean_reversion", prompt="agents/mean_reversion.md"),
            AgentConfig(id="volatility", prompt="agents/volatility.md"),
            AgentConfig(id="risk", prompt="agents/risk.md"),
        ]
    )
    roles: list[RoleConfig] = Field(
        default_factory=lambda: [
            # R1 Momentum: short-horizon persistence and fresh extremes.
            RoleConfig(
                id="R1_momentum", prompt="roles/R1_momentum.md", initial_weight=1.0,
                fields=[
                    RoleFieldSpec(name="Horizon volatility", path="indicators.horizon_volatility"),
                    RoleFieldSpec(name="0.5s return", path="returns.0.5s"),
                    RoleFieldSpec(name="1s return", path="returns.1s"),
                    RoleFieldSpec(name="5s return", path="returns.5s"),
                    RoleFieldSpec(name="15s return", path="returns.15s"),
                    RoleFieldSpec(name="60s return", path="returns.60s"),
                    RoleFieldSpec(name="Spread pips", path="quote.spread_pips"),
                    RoleFieldSpec(name="High 60", path="indicators.high_60"),
                    RoleFieldSpec(name="Low 60", path="indicators.low_60"),
                ],
            ),
            # R2 Mean reversion: stretch vs Bollinger/RSI and the prior range.
            RoleConfig(
                id="R2_mean_reversion", prompt="roles/R2_mean_reversion.md", initial_weight=1.0,
                fields=[
                    RoleFieldSpec(name="Horizon volatility", path="indicators.horizon_volatility"),
                    RoleFieldSpec(name="5s return", path="returns.5s"),
                    RoleFieldSpec(name="60s return", path="returns.60s"),
                    RoleFieldSpec(name="Spread pips", path="quote.spread_pips"),
                    RoleFieldSpec(name="Bollinger upper", path="indicators.bollinger20.upper"),
                    RoleFieldSpec(name="Bollinger middle", path="indicators.bollinger20.middle"),
                    RoleFieldSpec(name="Bollinger lower", path="indicators.bollinger20.lower"),
                    RoleFieldSpec(name="RSI14", path="indicators.rsi14"),
                    RoleFieldSpec(name="High 60", path="indicators.high_60"),
                    RoleFieldSpec(name="Low 60", path="indicators.low_60"),
                ],
            ),
            # R3 Trend: genuine SMA20/SMA50 plus MACD; no SMA30/60 substitution.
            RoleConfig(
                id="R3_trend", prompt="roles/R3_trend.md", initial_weight=1.0,
                fields=[
                    RoleFieldSpec(name="Horizon volatility", path="indicators.horizon_volatility"),
                    RoleFieldSpec(name="60s return", path="returns.60s"),
                    RoleFieldSpec(name="Spread pips", path="quote.spread_pips"),
                    RoleFieldSpec(name="SMA20", path="indicators.sma20"),
                    RoleFieldSpec(name="SMA50", path="indicators.sma50"),
                    RoleFieldSpec(name="MACD line", path="indicators.macd.line"),
                    RoleFieldSpec(name="MACD signal", path="indicators.macd.signal"),
                ],
            ),
            # R4 Volatility: horizon-matched realized vol, ATR, and cost scale.
            RoleConfig(
                id="R4_volatility", prompt="roles/R4_volatility.md", initial_weight=1.0,
                fields=[
                    RoleFieldSpec(name="Horizon volatility", path="indicators.horizon_volatility"),
                    RoleFieldSpec(name="60s return", path="returns.60s"),
                    RoleFieldSpec(name="Realized vol 5s", path="indicators.realized_volatility.5"),
                    RoleFieldSpec(name="Realized vol 15s", path="indicators.realized_volatility.15"),
                    RoleFieldSpec(name="Realized vol 60s", path="indicators.realized_volatility.60"),
                    RoleFieldSpec(name="ATR14 pips", path="indicators.atr14_pips"),
                    RoleFieldSpec(name="Range 60 pips", path="indicators.range_60_pips"),
                    RoleFieldSpec(name="Spread pips", path="quote.spread_pips"),
                ],
            ),
            # R5 Market structure: prior levels, bands, and compression.
            RoleConfig(
                id="R5_market_structure", prompt="roles/R5_market_structure.md", initial_weight=1.0,
                fields=[
                    RoleFieldSpec(name="Horizon volatility", path="indicators.horizon_volatility"),
                    RoleFieldSpec(name="60s return", path="returns.60s"),
                    RoleFieldSpec(name="Spread pips", path="quote.spread_pips"),
                    RoleFieldSpec(name="High 60", path="indicators.high_60"),
                    RoleFieldSpec(name="Low 60", path="indicators.low_60"),
                    RoleFieldSpec(name="Bollinger upper", path="indicators.bollinger20.upper"),
                    RoleFieldSpec(name="Bollinger lower", path="indicators.bollinger20.lower"),
                    RoleFieldSpec(name="Range 60 pips", path="indicators.range_60_pips"),
                    RoleFieldSpec(name="Mid price", path="quote.mid"),
                ],
            ),
            # R6 Volume/liquidity: spread, real/synthetic volume, data quality.
            RoleConfig(
                id="R6_volume_liquidity", prompt="roles/R6_volume_liquidity.md", initial_weight=1.0,
                fields=[
                    RoleFieldSpec(name="Horizon volatility", path="indicators.horizon_volatility"),
                    RoleFieldSpec(name="60s return", path="returns.60s"),
                    RoleFieldSpec(name="Mid price", path="quote.mid"),
                    RoleFieldSpec(name="Spread pips", path="quote.spread_pips"),
                    RoleFieldSpec(name="Tick volume", path="quote.volume"),
                    RoleFieldSpec(name="Volume ratio 5", path="indicators.volume_ratio_5"),
                    RoleFieldSpec(name="Volume z-score 15", path="indicators.volume_zscore_15"),
                    RoleFieldSpec(name="Data quality", path="data_notes.data_quality"),
                ],
            ),
            # R7 Contrarian: overextension from returns, RSI, and range position.
            RoleConfig(
                id="R7_contrarian", prompt="roles/R7_contrarian.md", initial_weight=1.0,
                fields=[
                    RoleFieldSpec(name="Horizon volatility", path="indicators.horizon_volatility"),
                    RoleFieldSpec(name="5s return", path="returns.5s"),
                    RoleFieldSpec(name="15s return", path="returns.15s"),
                    RoleFieldSpec(name="60s return", path="returns.60s"),
                    RoleFieldSpec(name="Spread pips", path="quote.spread_pips"),
                    RoleFieldSpec(name="RSI14", path="indicators.rsi14"),
                    RoleFieldSpec(name="Price position 60", path="indicators.price_position_60"),
                ],
            ),
            # R8 Risk: spread, staleness, volatility, and provenance.
            RoleConfig(
                id="R8_risk", prompt="roles/R8_risk.md", initial_weight=1.0,
                fields=[
                    RoleFieldSpec(name="Horizon volatility", path="indicators.horizon_volatility"),
                    RoleFieldSpec(name="60s return", path="returns.60s"),
                    RoleFieldSpec(name="Spread pips", path="quote.spread_pips"),
                    RoleFieldSpec(name="Quote age ms", path="quote.age_ms"),
                    RoleFieldSpec(name="Realized vol 5s", path="indicators.realized_volatility.5"),
                    RoleFieldSpec(name="ATR14 pips", path="indicators.atr14_pips"),
                    RoleFieldSpec(name="Data quality", path="data_notes.data_quality"),
                ],
            ),
        ]
    )

    # Runtime-only paths. Excluded from persisted config hashes.
    config_path: Path | None = Field(default=None, exclude=True)
    config_dir: Path | None = Field(default=None, exclude=True)
    project_dir: Path | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def _validate_agents(self) -> "ExperimentConfig":
        enabled = [a for a in self.agents if a.enabled]
        if not enabled and not [r for r in self.roles if r.enabled]:
            raise ValueError("at least one agent or role must be enabled")
        ids = [a.id for a in enabled]
        if len(ids) != len(set(ids)):
            raise ValueError("enabled agent ids must be unique")
        rids = [r.id for r in self.roles if r.enabled]
        if len(rids) != len(set(rids)):
            raise ValueError("enabled role ids must be unique")
        if self.prediction.min_successful_agents < 1:
            raise ValueError("prediction.min_successful_agents must be >= 1")
        enabled = [a for a in self.agents if a.enabled]
        enabled_roles = [r for r in self.roles if r.enabled]
        pool = enabled if enabled else enabled_roles
        if pool and self.prediction.min_successful_agents > len(pool):
            raise ValueError("prediction.min_successful_agents cannot exceed enabled agents")
        return self

    @property
    def enabled_agents(self) -> list[AgentConfig]:
        return [a for a in self.agents if a.enabled]

    @property
    def enabled_roles(self) -> list[RoleConfig]:
        return [r for r in self.roles if r.enabled]

    def _resolve(self, value: str, base: Path | None) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = (base or Path.cwd()) / path
        return path.resolve()

    def agent_prompt_path(self, agent: AgentConfig) -> Path:
        return self._resolve(agent.prompt, self.config_dir)

    def role_prompt_path(self, role: RoleConfig) -> Path:
        return self._resolve(role.prompt, self.config_dir)

    def common_prompt_path(self) -> Path:
        return self._resolve(self.prompts.common, self.config_dir)

    def role_common_prompt_path(self) -> Path:
        return self._resolve(self.prompts.role_common, self.config_dir)

    def aggregator_prompt_path(self) -> Path:
        return self._resolve(self.aggregator.prompt, self.config_dir)

    def questions_path(self) -> Path:
        return self._resolve(self.decision.questions_file, self.config_dir)

    def db_path(self) -> Path:
        return self._resolve(self.storage.path, self.project_dir)

    def log_dir_path(self) -> Path:
        return self._resolve(self.logging.dir, self.project_dir)

    def config_hash(self) -> str:
        payload = self.model_dump(
            mode="json",
            exclude={"config_path", "config_dir", "project_dir"},
        )
        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()

    def redacted_dump(self) -> dict[str, Any]:
        data = self.model_dump(
            mode="json",
            exclude={"config_path", "config_dir", "project_dir"},
        )
        for section in ("llm", "decision"):
            if section in data:
                data[section].pop("api_key", None)
        return data


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path).expanduser().resolve()
    if not config_path.exists():
        raise ConfigError(f"config file not found: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("top-level YAML must be a mapping")

    config_dir = config_path.parent
    project_dir = config_dir.parent
    try:
        config = ExperimentConfig.model_validate(raw)
    except Exception as exc:
        raise ConfigError(f"invalid configuration: {exc}") from exc

    config = config.model_copy(
        update={
            "config_path": config_path,
            "config_dir": config_dir,
            "project_dir": project_dir,
        }
    )

    missing: list[str] = []
    for agent in config.enabled_agents:
        p = config.agent_prompt_path(agent)
        if not p.is_file():
            missing.append(f"agent '{agent.id}' prompt: {p}")
    for role in config.enabled_roles:
        p = config.role_prompt_path(role)
        if not p.is_file():
            missing.append(f"role '{role.id}' prompt: {p}")
    common = config.common_prompt_path()
    if not common.is_file():
        missing.append(f"common prompt: {common}")
    if config.prediction.pipeline_mode == "refreshed":
        role_common = config.role_common_prompt_path()
        if not role_common.is_file():
            missing.append(f"role common prompt: {role_common}")
    agg = config.aggregator_prompt_path()
    if not agg.is_file():
        missing.append(f"aggregator prompt: {agg}")
    questions = config.questions_path()
    if not questions.is_file():
        missing.append(f"decision questions: {questions}")
    if missing:
        raise ConfigError("missing required files:\n  " + "\n  ".join(missing))

    config.db_path().parent.mkdir(parents=True, exist_ok=True)
    config.log_dir_path().mkdir(parents=True, exist_ok=True)
    return config


def load_decision_questions(config: ExperimentConfig) -> dict[str, Any]:
    path = config.questions_path()
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid decision questions YAML: {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("questions"), dict):
        raise ConfigError(f"decision questions file must contain a 'questions' mapping: {path}")
    return data
