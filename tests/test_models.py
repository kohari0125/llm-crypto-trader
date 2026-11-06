from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest
from pydantic import ValidationError

from fx_experiment.models import (
    AGENT_OUTPUT_SCHEMA,
    AGGREGATOR_OUTPUT_SCHEMA,
    INTEGRATION_OUTPUT_SCHEMA,
    AgentOutput,
    AggregatorOutput,
    Direction,
    IntegrationOutput,
    Quote,
    TargetPosition,
    iso_to_ns,
    ns_to_iso,
    parse_market_timestamp,
)


def test_quote_properties(quote_factory):
    quote = quote_factory(bid="150.000", ask="150.003")
    assert quote.mid == Decimal("150.0015")
    assert quote.spread == Decimal("0.003")
    assert quote.spread_pips(0.01) == pytest.approx(0.3)
    updated = quote.with_tick_id(42)
    assert updated.tick_id == 42
    assert quote.tick_id is None
    assert updated.mid == quote.mid


def test_direction_and_target_position_values():
    assert Direction.UP.sign == 1
    assert Direction.DOWN.sign == -1
    assert Direction.NEUTRAL.sign == 0
    assert TargetPosition.LONG.value == "LONG"
    assert TargetPosition("FLAT") == TargetPosition.FLAT


def test_timestamp_helpers():
    instant = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    ns = int(instant.timestamp() * 1_000_000_000)
    assert iso_to_ns("2026-01-02T03:04:05Z") == ns
    assert ns_to_iso(ns) == "2026-01-02T03:04:05.000000Z"
    assert parse_market_timestamp("2026-01-02T03:04:05Z") == ns
    # GMO REST klines are milliseconds.
    assert parse_market_timestamp(1_700_000_000_000) == 1_700_000_000_000_000_000
    assert parse_market_timestamp(1_700_000_000) == 1_700_000_000_000_000_000
    assert parse_market_timestamp(None) == 0


def test_agent_output_validation():
    output = AgentOutput(
        direction="UP",
        expected_return=0.0005,
        confidence=0.6,
        expected_volatility=0.0004,
        key_evidence=["a"],
    )
    assert output.direction is Direction.UP
    assert output.to_dict()["direction"] == "UP"

    with pytest.raises(ValidationError):
        AgentOutput(
            direction="SIDEWAYS",
            expected_return=0.0,
            confidence=0.5,
            expected_volatility=0.0,
        )
    with pytest.raises(ValidationError):
        AgentOutput(
            direction="UP",
            expected_return=0.5,
            confidence=0.5,
            expected_volatility=0.0,
        )
    with pytest.raises(ValidationError):
        AgentOutput(
            direction="UP",
            expected_return=0.0,
            confidence=1.5,
            expected_volatility=0.0,
        )
    with pytest.raises(ValidationError):
        AgentOutput(
            direction="UP",
            expected_return=0.0,
            confidence=0.5,
            expected_volatility=0.5,
        )


def test_aggregator_output_validation():
    output = AggregatorOutput(
        direction="DOWN",
        expected_return=-0.0002,
        confidence=0.55,
        expected_volatility=0.0003,
        agreement=0.7,
        consensus_evidence=["a"],
        conflicting_evidence=["b"],
        uncertainty="mixed",
        reasoning_summary="because",
    )
    assert output.direction is Direction.DOWN
    with pytest.raises(ValidationError):
        AggregatorOutput(
            direction="DOWN",
            expected_return=0.0,
            confidence=0.5,
            expected_volatility=0.0,
            agreement=1.2,
        )


def test_integration_output_truncates_long_text_instead_of_rejecting():
    long_summary = "x" * 5000
    long_reason = "y" * 3000
    output = IntegrationOutput(
        decision="HOLD",
        confidence=0.5,
        reasoning_summary=long_summary,
        candidate_accepted=False,
        rejection_reason=long_reason,
    )
    assert output.reasoning_summary == "x" * 4000
    assert output.rejection_reason == "y" * 2000


def test_integration_schema_requires_candidate_accepted():
    assert set(INTEGRATION_OUTPUT_SCHEMA["required"]) == {
        "decision",
        "confidence",
        "reasoning_summary",
        "candidate_accepted",
    }


def test_output_schemas_match_models():
    assert set(AGENT_OUTPUT_SCHEMA["required"]) == {
        "direction",
        "expected_return",
        "confidence",
        "expected_volatility",
        "key_evidence",
        "counter_evidence",
        "invalidation_conditions",
        "reasoning_summary",
    }
    assert set(AGGREGATOR_OUTPUT_SCHEMA["required"]) == {
        "direction",
        "expected_return",
        "confidence",
        "expected_volatility",
        "agreement",
        "consensus_evidence",
        "conflicting_evidence",
        "uncertainty",
        "reasoning_summary",
    }
    assert AGENT_OUTPUT_SCHEMA["additionalProperties"] is False
    assert AGGREGATOR_OUTPUT_SCHEMA["additionalProperties"] is False


def test_quote_is_immutable():
    quote = Quote(
        symbol="USD_JPY",
        bid=Decimal("150.000"),
        ask=Decimal("150.003"),
        market_ts_ns=1,
        received_ts_ns=1,
    )
    with pytest.raises(Exception):
        quote.bid = Decimal("1")  # type: ignore[misc]
