from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

DIRECTION_UP = "UP"
DIRECTION_DOWN = "DOWN"
DIRECTION_NEUTRAL = "NEUTRAL"

_PROB_KEYS = (DIRECTION_UP, DIRECTION_DOWN, DIRECTION_NEUTRAL)
_ALIASES = {
    "BUY": DIRECTION_UP,
    "LONG": DIRECTION_UP,
    "SELL": DIRECTION_DOWN,
    "SHORT": DIRECTION_DOWN,
    "HOLD": DIRECTION_NEUTRAL,
    "FLAT": DIRECTION_NEUTRAL,
}


def canonical_direction(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    return _ALIASES.get(text, text if text in _PROB_KEYS else None)


def normalize_probabilities(
    probabilities: dict[str, Any] | None, choice: Any
) -> dict[str, float] | None:
    """Return a normalized UP/DOWN/NEUTRAL distribution.

    When probabilities are absent or unusable, fall back to a one-hot
    distribution over the role's declared choice. Returns ``None`` when the
    role produced neither usable probabilities nor a choice (an abstention).
    """
    cleaned: dict[str, float] = {}
    if probabilities:
        for key, value in probabilities.items():
            direction = canonical_direction(key)
            if direction is None:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(number) or number < 0:
                continue
            cleaned[direction] = cleaned.get(direction, 0.0) + number
    total = sum(cleaned.values())
    if total > 0:
        return {direction: cleaned.get(direction, 0.0) / total for direction in _PROB_KEYS}
    direction = canonical_direction(choice)
    if direction is None:
        return None
    return {key: (1.0 if key == direction else 0.0) for key in _PROB_KEYS}


@dataclass(frozen=True, slots=True)
class AggregateResult:
    probabilities: dict[str, float]
    directional_score: float
    neutral_ratio: float
    directional_participation: float
    directional_agreement: float
    directional_counts: dict[str, int] = field(default_factory=dict)
    contributing_roles: list[str] = field(default_factory=list)
    excluded_roles: list[str] = field(default_factory=list)

    @property
    def total_weight(self) -> float:
        return sum(self.probabilities.values())

    def as_payload(self) -> dict[str, Any]:
        return {
            "probabilities": dict(self.probabilities),
            "directional_score": self.directional_score,
            "neutral_ratio": self.neutral_ratio,
            "directional_participation": self.directional_participation,
            "directional_agreement": self.directional_agreement,
            "directional_counts": dict(self.directional_counts),
            "contributing_roles": list(self.contributing_roles),
            "excluded_roles": list(self.excluded_roles),
        }


def aggregate_role_probabilities(
    role_outputs: Iterable[dict[str, Any]],
    weights: dict[str, float] | None = None,
) -> AggregateResult:
    """Weighted hybrid aggregation of role probability distributions.

    Only successful, non-abstaining roles contribute to the denominator.
    Parse-failed, timed-out, errored, or probability-less roles are excluded
    rather than silently counted as NEUTRAL.
    """
    weights = weights or {}
    totals = {direction: 0.0 for direction in _PROB_KEYS}
    total_weight = 0.0
    neutral_weight = 0.0
    directional_weight = 0.0
    counts = {direction: 0 for direction in _PROB_KEYS}
    contributing: list[str] = []
    excluded: list[str] = []

    for role in role_outputs:
        role_id = str(role.get("role_id") or "")
        status = str(role.get("status") or "OK").upper()
        parse_status = role.get("parse_status")
        if status != "OK" or (parse_status is not None and str(parse_status) != "ok"):
            if role_id:
                excluded.append(role_id)
            continue
        choice = canonical_direction(role.get("choice"))
        probabilities = normalize_probabilities(role.get("probabilities"), choice)
        if probabilities is None:
            if role_id:
                excluded.append(role_id)
            continue
        try:
            weight = float(weights.get(role_id, role.get("weight", 1.0)))
        except (TypeError, ValueError):
            weight = 1.0
        if not math.isfinite(weight) or weight <= 0:
            if role_id:
                excluded.append(role_id)
            continue
        for direction in _PROB_KEYS:
            totals[direction] += weight * probabilities[direction]
        total_weight += weight
        if choice == DIRECTION_NEUTRAL:
            neutral_weight += weight
        elif choice in (DIRECTION_UP, DIRECTION_DOWN):
            directional_weight += weight
        if choice is not None:
            counts[choice] += 1
        if role_id:
            contributing.append(role_id)

    if total_weight <= 0:
        return AggregateResult(
            probabilities={direction: 0.0 for direction in _PROB_KEYS},
            directional_score=0.0,
            neutral_ratio=0.0,
            directional_participation=0.0,
            directional_agreement=0.0,
            directional_counts=counts,
            contributing_roles=contributing,
            excluded_roles=excluded,
        )

    probabilities = {direction: totals[direction] / total_weight for direction in _PROB_KEYS}
    directional_mass = probabilities[DIRECTION_UP] + probabilities[DIRECTION_DOWN]
    directional_score = probabilities[DIRECTION_UP] - probabilities[DIRECTION_DOWN]
    if directional_weight > 0 and directional_mass > 1e-9:
        directional_agreement = max(probabilities[DIRECTION_UP], probabilities[DIRECTION_DOWN]) / directional_mass
    else:
        directional_agreement = 0.0
    return AggregateResult(
        probabilities=probabilities,
        directional_score=directional_score,
        neutral_ratio=neutral_weight / total_weight,
        directional_participation=directional_weight / total_weight,
        directional_agreement=directional_agreement,
        directional_counts=counts,
        contributing_roles=contributing,
        excluded_roles=excluded,
    )


__all__ = [
    "AggregateResult",
    "DIRECTION_DOWN",
    "DIRECTION_NEUTRAL",
    "DIRECTION_UP",
    "aggregate_role_probabilities",
    "canonical_direction",
    "normalize_probabilities",
]
