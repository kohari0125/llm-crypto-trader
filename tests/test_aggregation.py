from __future__ import annotations

import pytest

from fx_experiment.aggregation import (
    aggregate_role_probabilities,
    canonical_direction,
    normalize_probabilities,
)


def _role(role_id: str, choice: str, probabilities=None, status="OK", parse_status="ok"):
    return {
        "role_id": role_id,
        "choice": choice,
        "probabilities": probabilities,
        "status": status,
        "parse_status": parse_status,
    }


def test_weighted_aggregation_and_metrics():
    roles = [
        _role("R1", "UP", {"UP": 0.8, "DOWN": 0.1, "NEUTRAL": 0.1}),
        _role("R2", "DOWN", {"UP": 0.1, "DOWN": 0.7, "NEUTRAL": 0.2}),
        _role("R3", "NEUTRAL", {"UP": 0.1, "DOWN": 0.1, "NEUTRAL": 0.8}),
    ]
    result = aggregate_role_probabilities(roles, {"R1": 2.0, "R2": 1.0, "R3": 1.0})
    expected_up = (2.0 * 0.8 + 0.1 + 0.1) / 4.0
    expected_down = (2.0 * 0.1 + 0.7 + 0.1) / 4.0
    assert result.probabilities["UP"] == pytest.approx(expected_up)
    assert result.probabilities["DOWN"] == pytest.approx(expected_down)
    assert result.probabilities["NEUTRAL"] == pytest.approx(1.0 - expected_up - expected_down)
    assert result.directional_score == pytest.approx(expected_up - expected_down)
    assert result.neutral_ratio == pytest.approx(1.0 / 4.0)
    assert result.directional_participation == pytest.approx(3.0 / 4.0)
    directional_mass = expected_up + expected_down
    assert result.directional_agreement == pytest.approx(max(expected_up, expected_down) / directional_mass)
    assert result.directional_counts == {"UP": 1, "DOWN": 1, "NEUTRAL": 1}


def test_all_neutral_has_zero_participation_and_agreement():
    roles = [
        _role("R1", "NEUTRAL", {"UP": 0.1, "DOWN": 0.1, "NEUTRAL": 0.8}),
        _role("R2", "NEUTRAL", {"UP": 0.0, "DOWN": 0.0, "NEUTRAL": 1.0}),
    ]
    result = aggregate_role_probabilities(roles, {"R1": 1.0, "R2": 1.0})
    assert result.neutral_ratio == pytest.approx(1.0)
    assert result.directional_participation == 0.0
    assert result.directional_agreement == 0.0
    assert result.directional_score == 0.0


def test_parse_failed_and_abstained_roles_are_excluded_from_denominator():
    roles = [
        _role("R1", "UP", {"UP": 1.0, "DOWN": 0.0, "NEUTRAL": 0.0}),
        _role("R2", None, None, status="PARSE_FAILED", parse_status="failed"),
        _role("R3", "NEUTRAL", None, status="ERROR"),
    ]
    result = aggregate_role_probabilities(roles, {"R1": 1.0, "R2": 1.0, "R3": 1.0})
    assert result.probabilities == {"UP": 1.0, "DOWN": 0.0, "NEUTRAL": 0.0}
    assert result.neutral_ratio == 0.0
    assert result.directional_participation == 1.0
    assert result.directional_agreement == 1.0
    assert sorted(result.excluded_roles) == ["R2", "R3"]
    assert result.directional_counts["NEUTRAL"] == 0


def test_missing_probabilities_fall_back_to_choice_one_hot():
    probabilities = normalize_probabilities(None, "BUY")
    assert probabilities == {"UP": 1.0, "DOWN": 0.0, "NEUTRAL": 0.0}
    assert canonical_direction("HOLD") == "NEUTRAL"
    assert canonical_direction("garbage") is None
    assert normalize_probabilities({"UP": "x"}, None) is None


def test_no_contributing_roles_returns_zero_aggregate():
    result = aggregate_role_probabilities(
        [_role("R1", None, None, status="TIMEOUT", parse_status="failed")],
        {"R1": 1.0},
    )
    assert result.probabilities == {"UP": 0.0, "DOWN": 0.0, "NEUTRAL": 0.0}
    assert result.directional_score == 0.0
    assert result.directional_agreement == 0.0
    assert result.excluded_roles == ["R1"]
