from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


# --------------------------------------------------------------------------- #
# Time helpers
# --------------------------------------------------------------------------- #

def now_ns() -> int:
    return int(datetime.now(tz=UTC).timestamp() * 1_000_000_000)


def ns_to_iso(value_ns: int | None) -> str | None:
    if value_ns is None:
        return None
    return datetime.fromtimestamp(value_ns / 1_000_000_000, tz=UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def iso_to_ns(value: str | None) -> int | None:
    if not value:
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return int(datetime.fromisoformat(text).timestamp() * 1_000_000_000)


def parse_market_timestamp(value: str | int | float | None) -> int:
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        # GMO REST klines use milliseconds. WS uses ISO strings.
        if value > 10_000_000_000:
            return int(value * 1_000_000)
        return int(value * 1_000_000_000)
    return iso_to_ns(value) or 0


def ms_to_ns(value: int | float) -> int:
    return int(value * 1_000_000)


# --------------------------------------------------------------------------- #
# Market domain
# --------------------------------------------------------------------------- #

class Direction(str, Enum):
    UP = "UP"
    DOWN = "DOWN"
    NEUTRAL = "NEUTRAL"

    @property
    def sign(self) -> int:
        return 1 if self is Direction.UP else -1 if self is Direction.DOWN else 0


class Side(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class TargetPosition(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"


class SessionStatus(str, Enum):
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    EXPIRED = "EXPIRED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class PredictionStatus(str, Enum):
    ACTIVE = "ACTIVE"
    EXPIRED = "EXPIRED"
    FAILED = "FAILED"


@dataclass(frozen=True, slots=True)
class Quote:
    symbol: str
    bid: Decimal
    ask: Decimal
    market_ts_ns: int
    received_ts_ns: int
    status: str = "OPEN"
    source: str = "unknown"
    tick_id: int | None = None
    is_valid: bool = True
    anomaly_reason: str | None = None
    volume: float | None = None

    @property
    def mid(self) -> Decimal:
        return (self.bid + self.ask) / Decimal(2)

    @property
    def spread(self) -> Decimal:
        return self.ask - self.bid

    def spread_pips(self, pip_size: float) -> float:
        return float(self.spread / Decimal(str(pip_size)))

    def with_tick_id(self, tick_id: int | None) -> "Quote":
        return Quote(
            symbol=self.symbol,
            bid=self.bid,
            ask=self.ask,
            market_ts_ns=self.market_ts_ns,
            received_ts_ns=self.received_ts_ns,
            status=self.status,
            source=self.source,
            tick_id=tick_id,
            is_valid=self.is_valid,
            anomaly_reason=self.anomaly_reason,
            volume=self.volume,
        )


@dataclass(slots=True)
class Candle:
    symbol: str
    interval_s: int
    open_time_ns: int
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    tick_count: int = 1
    complete: bool = True
    source: str = "live"
    bid_close: Decimal | None = None
    ask_close: Decimal | None = None
    volume: float | None = None

    @property
    def close_time_ns(self) -> int:
        return self.open_time_ns + self.interval_s * 1_000_000_000


# --------------------------------------------------------------------------- #
# LLM / prediction domain
# --------------------------------------------------------------------------- #

class AgentOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    direction: Direction
    expected_return: float
    confidence: float
    expected_volatility: float
    key_evidence: list[str] = Field(default_factory=list, max_length=20)
    counter_evidence: list[str] = Field(default_factory=list, max_length=20)
    invalidation_conditions: list[str] = Field(default_factory=list, max_length=20)
    reasoning_summary: str = Field(default="", max_length=2000)

    @field_validator("expected_return")
    @classmethod
    def _return_finite(cls, value: float) -> float:
        if not math.isfinite(value) or abs(value) > 0.2:
            raise ValueError("expected_return must be finite and within [-0.2, 0.2]")
        return value

    @field_validator("confidence")
    @classmethod
    def _confidence_range(cls, value: float) -> float:
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("confidence must be within [0, 1]")
        return value

    @field_validator("expected_volatility")
    @classmethod
    def _volatility_range(cls, value: float) -> float:
        if not math.isfinite(value) or not 0.0 <= value <= 0.2:
            raise ValueError("expected_volatility must be within [0, 0.2]")
        return value

    @field_validator("key_evidence", "counter_evidence", "invalidation_conditions")
    @classmethod
    def _evidence_lengths(cls, values: list[str]) -> list[str]:
        return [str(v)[:500] for v in values]

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class AggregatorOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    direction: Direction
    expected_return: float
    confidence: float
    expected_volatility: float
    agreement: float
    consensus_evidence: list[str] = Field(default_factory=list, max_length=30)
    conflicting_evidence: list[str] = Field(default_factory=list, max_length=30)
    uncertainty: str = Field(default="", max_length=2000)
    reasoning_summary: str = Field(default="", max_length=2000)

    @field_validator("expected_return")
    @classmethod
    def _return_finite(cls, value: float) -> float:
        if not math.isfinite(value) or abs(value) > 0.2:
            raise ValueError("expected_return must be finite and within [-0.2, 0.2]")
        return value

    @field_validator("confidence", "agreement")
    @classmethod
    def _unit_range(cls, value: float) -> float:
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("must be within [0, 1]")
        return value

    @field_validator("expected_volatility")
    @classmethod
    def _volatility_range(cls, value: float) -> float:
        if not math.isfinite(value) or not 0.0 <= value <= 0.2:
            raise ValueError("expected_volatility must be within [0, 0.2]")
        return value

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


AGENT_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "direction",
        "expected_return",
        "confidence",
        "expected_volatility",
        "key_evidence",
        "counter_evidence",
        "invalidation_conditions",
        "reasoning_summary",
    ],
    "properties": {
        "direction": {"type": "string", "enum": ["UP", "DOWN", "NEUTRAL"]},
        "expected_return": {"type": "number", "minimum": -0.2, "maximum": 0.2},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "expected_volatility": {"type": "number", "minimum": 0, "maximum": 0.2},
        "key_evidence": {"type": "array", "items": {"type": "string"}},
        "counter_evidence": {"type": "array", "items": {"type": "string"}},
        "invalidation_conditions": {"type": "array", "items": {"type": "string"}},
        "reasoning_summary": {"type": "string"},
    },
}

# --------------------------------------------------------------------------- #
# Role (System One) domain
# --------------------------------------------------------------------------- #


class RoleSignal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    signal_id: str
    condition: str = Field(default="", max_length=500)
    detected: bool = False
    strength: float = 0.0

    @field_validator("strength")
    @classmethod
    def _strength_range(cls, value: float) -> float:
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("strength must be within [0, 1]")
        return value

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class RoleOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role_id: str
    choice: Direction
    score: float
    signals: list[RoleSignal] = Field(default_factory=list, max_length=50)
    probabilities: dict[str, float] = Field(default_factory=dict)
    """Raw UP/DOWN/NEUTRAL probabilities emitted by System One, if any."""
    parse_status: str = "ok"
    """'ok' when the role produced a parseable answer; 'failed' otherwise."""

    @field_validator("score")
    @classmethod
    def _score_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("score must be finite")
        return value

    @field_validator("probabilities")
    @classmethod
    def _probabilities_sane(cls, values: dict[str, float]) -> dict[str, float]:
        clean: dict[str, float] = {}
        for key, value in values.items():
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(numeric):
                clean[str(key)] = max(0.0, numeric)
        return clean

    def normalized_probabilities(self) -> dict[str, float]:
        """Return a UP/DOWN/NEUTRAL distribution.

        Falls back to a one-hot distribution derived from ``choice`` when the
        model did not emit probabilities, so downstream aggregation always has
        a well-defined distribution.
        """
        keys = ("UP", "DOWN", "NEUTRAL")
        raw = {k: float(self.probabilities.get(k, 0.0) or 0.0) for k in keys}
        total = sum(raw.values())
        if total <= 0:
            return {k: (1.0 if k == self.choice.value else 0.0) for k in keys}
        return {k: v / total for k, v in raw.items()}

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _truncate_to(value, limit: int):
    """Clip overly long model-written strings to ``limit`` characters.

    Wire schemas intentionally carry no length bounds (grammar size), so an
    unbounded model can emit arbitrarily long text; rejecting the whole
    output for a verbose-but-otherwise-valid answer is a waste of the call.
    Raw text is always persisted in llm_calls, so clipping here loses
    nothing.
    """
    if isinstance(value, str) and len(value) > limit:
        return value[:limit]
    return value


class IntegrationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["BUY", "SELL", "HOLD"]
    confidence: float = 0.0
    reasoning_summary: str = Field(default="", max_length=4000)
    # WS6: set by the integration when it (re)evaluates the Python-computed
    # deterministic candidate against its qualitative reading of the roles.
    candidate_accepted: bool | None = None
    rejection_reason: str = Field(default="", max_length=2000)

    @field_validator("reasoning_summary", mode="before")
    @classmethod
    def _truncate_reasoning_summary(cls, value: object) -> object:
        return _truncate_to(value, 4000)

    @field_validator("rejection_reason", mode="before")
    @classmethod
    def _truncate_rejection_reason(cls, value: object) -> object:
        return _truncate_to(value, 2000)

    @field_validator("decision", mode="before")
    @classmethod
    def _normalize_decision(cls, value: str) -> str:
        if value == "NEUTRAL":
            return "HOLD"
        return value

    @field_validator("confidence")
    @classmethod
    def _conf_range(cls, value: float) -> float:
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("confidence must be within [0, 1]")
        return value

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class PostEvaluationVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role_id: str
    signal_id: str
    verdict: Literal["YES", "NO", "UNVERIFIABLE"]
    evidence: str = Field(default="", max_length=2000)

    @field_validator("evidence", mode="before")
    @classmethod
    def _truncate_evidence(cls, value: object) -> object:
        return _truncate_to(value, 2000)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class PostEvaluationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdicts: list[PostEvaluationVerdict] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class WeightProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role_id: str
    new_weight: float

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class AuditOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    proposals: list[WeightProposal] = Field(default_factory=list)
    reasoning_summary: str = Field(default="", max_length=4000)

    @field_validator("reasoning_summary", mode="before")
    @classmethod
    def _truncate_reasoning_summary(cls, value: object) -> object:
        return _truncate_to(value, 4000)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


AUDIT_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["proposals", "reasoning_summary"],
    "properties": {
        "proposals": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["role_id", "new_weight"],
                "properties": {
                    "role_id": {"type": "string"},
                    "new_weight": {"type": "number", "minimum": 0},
                },
            },
        },
        "reasoning_summary": {"type": "string"},
    },
}


POST_EVALUATION_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["verdicts"],
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["role_id", "signal_id", "verdict", "evidence"],
                "properties": {
                    "role_id": {"type": "string"},
                    "signal_id": {"type": "string"},
                    "verdict": {"type": "string", "enum": ["YES", "NO", "UNVERIFIABLE"]},
                    "evidence": {"type": "string"},
                },
            },
        },
    },
}


INTEGRATION_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["decision", "confidence", "reasoning_summary", "candidate_accepted"],
    "properties": {
        "decision": {"type": "string", "enum": ["BUY", "SELL", "HOLD", "NEUTRAL"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "reasoning_summary": {"type": "string"},
        "candidate_accepted": {"type": "boolean"},
        "rejection_reason": {"type": "string"},
    },
}


ROLE_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["role_id", "choice", "score", "signals"],
    "properties": {
        "role_id": {"type": "string"},
        "choice": {"type": "string", "enum": ["UP", "DOWN", "NEUTRAL"]},
        "score": {"type": "number"},
        "signals": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["signal_id", "condition", "detected", "strength"],
                "properties": {
                    "signal_id": {"type": "string"},
                    "condition": {"type": "string"},
                    "detected": {"type": "boolean"},
                    "strength": {"type": "number", "minimum": 0, "maximum": 1},
                },
            },
        },
    },
}

ROLE_BATCH_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["outputs"],
    "properties": {
        "outputs": {"type": "array", "items": ROLE_OUTPUT_SCHEMA},
    },
}



AGGREGATOR_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "direction",
        "expected_return",
        "confidence",
        "expected_volatility",
        "agreement",
        "consensus_evidence",
        "conflicting_evidence",
        "uncertainty",
        "reasoning_summary",
    ],
    "properties": {
        "direction": {"type": "string", "enum": ["UP", "DOWN", "NEUTRAL"]},
        "expected_return": {"type": "number", "minimum": -0.2, "maximum": 0.2},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "expected_volatility": {"type": "number", "minimum": 0, "maximum": 0.2},
        "agreement": {"type": "number", "minimum": 0, "maximum": 1},
        "consensus_evidence": {"type": "array", "items": {"type": "string"}},
        "conflicting_evidence": {"type": "array", "items": {"type": "string"}},
        "uncertainty": {"type": "string"},
        "reasoning_summary": {"type": "string"},
    },
}


@dataclass(slots=True)
class LLMResponse:
    raw_text: str = ""
    parsed: dict[str, Any] | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    http_status: int | None = None
    model: str = ""
    error: str | None = None
    attempts: int = 1
    request_json: str = ""
    response_json: str = ""
    parse_status: str = "ok"
    """One of 'ok', 'failed', 'empty'."""
    parse_ok: bool = True
    request_id: str | None = None


@dataclass(slots=True)
class AggregatedPrediction:
    id: str
    run_id: str
    session_id: str
    origin_ns: int
    available_at_ns: int
    target_ns: int
    status: PredictionStatus
    direction: Direction
    expected_return: float
    confidence: float
    expected_volatility: float
    agreement: float
    base_mid: Decimal
    base_bid: Decimal
    base_ask: Decimal
    snapshot_id: int | None
    directional_counts: dict[str, int] = field(default_factory=dict)
    consensus_evidence: list[str] = field(default_factory=list)
    conflicting_evidence: list[str] = field(default_factory=list)
    uncertainty: str = ""
    reasoning_summary: str = ""

    def is_active(self, at_ns: int) -> bool:
        return self.status is PredictionStatus.ACTIVE and self.available_at_ns <= at_ns < self.target_ns


@dataclass(slots=True)
class SystemOneAnswer:
    target_position: TargetPosition
    validity_score: float
    execution_quality: float
    choice_probabilities: dict[str, float] = field(default_factory=dict)
    choice_confidence: float = 0.0
    validity_probabilities: dict[str, float] = field(default_factory=dict)
    created_at_ns: int = 0
    latency_ms: float = 0.0
    model: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    prediction_id: str | None = None
    context_hash: str = ""


@dataclass(slots=True)
class Position:
    id: str
    strategy: str
    side: Side
    units: int
    entry_price: Decimal
    opened_at_ns: int
    prediction_id: str | None
    open_order_id: str | None = None
    status: str = "OPEN"
    exit_price: Decimal | None = None
    closed_at_ns: int | None = None
    close_order_id: str | None = None
    close_reason: str | None = None
    realized_pnl: Decimal = Decimal("0")
    entry_commission: Decimal = Decimal("0")
    entry_slippage_cost: Decimal = Decimal("0")
    entry_spread_cost: Decimal = Decimal("0")
    entry_mid: Decimal | None = None
    exit_mid: Decimal | None = None


@dataclass(slots=True)
class OrderFill:
    order_id: str
    strategy: str
    side: str
    units: int
    requested_price: Decimal
    fill_price: Decimal
    spread_cost: Decimal
    slippage_cost: Decimal
    commission: Decimal
    ts_ns: int
    reason: str
    prediction_id: str | None = None
    decision_id: str | None = None
    status: str = "FILLED"


@dataclass(slots=True)
class DecisionOutcome:
    strategy: str
    action: str
    target_units: int
    current_units: int
    reason_code: str
    validity: float
    alignment: float
    expected_remaining_return: float
    llm_confidence: float
    execution_confidence: float
    systemone_choice: str | None = None
    systemone_validity: float | None = None
    systemone_execution_quality: float | None = None
    systemone_confidence: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)


class StrategyName(str, Enum):
    A = "A"
    B = "B"
    C = "C"


STRATEGY_LABELS: dict[str, str] = {
    "A": "follow",
    "B": "fade",
    "C": "adaptive",
}
