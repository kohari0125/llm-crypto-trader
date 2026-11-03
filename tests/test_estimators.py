from __future__ import annotations

import math

import pytest

from fx_experiment.estimators import (
    DisabledEstimator,
    EstimationValidator,
    HistoricalMeanEstimator,
    RidgeReturnEstimator,
    ZeroReturnEstimator,
    features_from_snapshot,
    horizon_volatility_from_snapshot,
    make_estimator,
)


def _sample(index: int, *, feature: float, target: float, source: str = "real") -> dict:
    origin = 1_000_000_000 + index * 60_000_000_000
    return {
        "origin_ns": origin,
        "target_ns": origin + 60_000_000_000,
        "features": {"signal": feature, "noise": (index % 7) / 7.0},
        "target": target,
        "source": source,
    }


def test_disabled_and_zero_estimators():
    disabled = DisabledEstimator()
    disabled.fit([])
    assert not disabled.is_ready
    assert disabled.predict({}) is None
    assert disabled.metadata()["ready"] is False

    zero = ZeroReturnEstimator()
    zero.fit([])
    assert zero.is_ready
    assert zero.predict({}) == 0.0


def test_historical_mean_estimator_requires_samples():
    estimator = HistoricalMeanEstimator(min_samples=3)
    estimator.fit([_sample(i, feature=0.0, target=0.001) for i in range(2)])
    assert estimator.predict({}) is None
    estimator.fit([_sample(i, feature=0.0, target=0.001) for i in range(3)])
    assert estimator.predict({}) == pytest.approx(0.001)


def test_ridge_learns_linear_relation():
    samples = [
        _sample(index, feature=index / 100.0, target=(index / 100.0) * 0.0005)
        for index in range(200)
    ]
    estimator = RidgeReturnEstimator(alpha=1e-6, min_samples=20)
    estimator.fit(samples)
    assert estimator.is_ready
    prediction = estimator.predict({"signal": 1.0, "noise": 0.0})
    assert prediction is not None
    assert prediction == pytest.approx(0.0005, rel=0.05)


def test_ridge_never_produces_non_finite_predictions():
    estimator = RidgeReturnEstimator(alpha=1.0, min_samples=2)
    estimator.fit([
        _sample(0, feature=float("nan"), target=0.001),
        _sample(1, feature=1.0, target=0.002),
        _sample(2, feature=2.0, target=0.003),
    ])
    prediction = estimator.predict({"signal": 1.0})
    assert prediction is None or math.isfinite(prediction)


def test_make_estimator_rejects_unknown_names():
    assert isinstance(make_estimator("disabled"), DisabledEstimator)
    assert isinstance(make_estimator("zero"), ZeroReturnEstimator)
    with pytest.raises(ValueError):
        make_estimator("magic")


def test_validator_requires_matured_real_samples():
    validator = EstimationValidator(
        horizon_s=60.0,
        round_trip_cost_return=0.0,
        min_matured_real_samples=100,
    )
    report = validator.validate(
        [_sample(i, feature=0.1, target=0.001, source="synthetic") for i in range(200)],
        make_candidate=lambda: RidgeReturnEstimator(min_samples=10),
    )
    assert not report.passed
    assert "insufficient matured real samples" in " ".join(report.reasons)


def test_validator_passes_strong_signal_and_purges_overlapping_labels():
    samples = [
        _sample(index, feature=index / 100.0, target=(index / 100.0) * 0.0005)
        for index in range(200)
    ]
    validator = EstimationValidator(
        horizon_s=60.0,
        round_trip_cost_return=1e-6,
        min_matured_real_samples=100,
        folds=3,
        min_train_samples=30,
    )
    report = validator.validate(
        samples,
        make_candidate=lambda: RidgeReturnEstimator(alpha=1e-6, min_samples=20),
    )
    assert report.samples >= 100
    assert report.metrics["directional_accuracy"] is not None
    assert report.metrics["directional_accuracy"] > 0.9
    assert report.passed, report.reasons


def test_validator_rejects_candidate_without_net_edge():
    samples = [
        _sample(index, feature=index / 100.0, target=(index / 100.0) * 0.0005)
        for index in range(200)
    ]
    validator = EstimationValidator(
        horizon_s=60.0,
        round_trip_cost_return=0.01,
        min_matured_real_samples=100,
        folds=3,
        min_train_samples=30,
    )
    report = validator.validate(
        samples,
        make_candidate=lambda: RidgeReturnEstimator(alpha=1e-6, min_samples=20),
    )
    assert not report.passed
    assert any("net edge" in reason for reason in report.reasons)


def test_horizon_volatility_requires_matching_interval():
    snapshot = {
        "origin_ns": 0,
        "target_ns": 60_000_000_000,
        "data_notes": {"candle_interval_s": 30},
        "candles": [{"c": 100.0 + i} for i in range(10)],
    }
    assert horizon_volatility_from_snapshot(snapshot) is None
    snapshot["data_notes"]["candle_interval_s"] = 60
    volatility = horizon_volatility_from_snapshot(snapshot)
    assert volatility is not None
    assert volatility > 0


def test_features_exclude_role_and_directional_fields():
    snapshot = {
        "quote": {"mid": "150.0", "spread_pips": 0.2},
        "returns": {"5s": 0.001},
        "indicators": {"close": 150.0, "rsi14": 55.0},
        "roles": [{"confidence": 0.9}],
        "direction": "UP",
        "directional_score": 0.8,
    }
    features = features_from_snapshot(snapshot)
    assert "confidence" not in features
    assert "directional_score" not in features
    assert features["return_5s"] == pytest.approx(0.001)
