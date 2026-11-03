from __future__ import annotations

import math
import statistics
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence

_CALIBRATION_BINS = 10


class ExpectedReturnEstimator(ABC):
    """Predicts the fractional return over a fixed forecast horizon.

    Estimators must be market-only: role confidences, role probabilities, and
    the dimensionless directional score are not valid inputs.
    """

    name: str = "abstract"

    @property
    @abstractmethod
    def is_ready(self) -> bool: ...

    @abstractmethod
    def fit(self, samples: Sequence[dict[str, Any]]) -> None: ...

    @abstractmethod
    def predict(self, features: dict[str, float]) -> float | None: ...

    def metadata(self) -> dict[str, Any]:
        return {"name": self.name, "ready": self.is_ready}


class DisabledEstimator(ExpectedReturnEstimator):
    """Production default: no expected-return estimate, no trading edge."""

    name = "disabled"

    @property
    def is_ready(self) -> bool:
        return False

    def fit(self, samples: Sequence[dict[str, Any]]) -> None:
        return None

    def predict(self, features: dict[str, float]) -> float | None:
        return None

    def metadata(self) -> dict[str, Any]:
        return {"name": self.name, "ready": False, "reason": "expected-return estimation disabled"}


class ZeroReturnEstimator(ExpectedReturnEstimator):
    """Baseline that always predicts zero return."""

    name = "zero"

    @property
    def is_ready(self) -> bool:
        return True

    def fit(self, samples: Sequence[dict[str, Any]]) -> None:
        return None

    def predict(self, features: dict[str, float]) -> float | None:
        return 0.0


class HistoricalMeanEstimator(ExpectedReturnEstimator):
    """Baseline that predicts the mean realized return of the training set."""

    name = "historical_mean"

    def __init__(self, *, min_samples: int = 30) -> None:
        self.min_samples = max(1, min_samples)
        self._mean: float | None = None
        self._count = 0

    @property
    def is_ready(self) -> bool:
        return self._mean is not None and self._count >= self.min_samples

    def fit(self, samples: Sequence[dict[str, Any]]) -> None:
        targets = [float(s["target"]) for s in samples if s.get("target") is not None]
        self._count = len(targets)
        self._mean = sum(targets) / len(targets) if targets else None

    def predict(self, features: dict[str, float]) -> float | None:
        return self._mean if self.is_ready else None

    def metadata(self) -> dict[str, Any]:
        return {"name": self.name, "ready": self.is_ready, "count": self._count, "mean": self._mean}


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _feature_names(samples: Sequence[dict[str, Any]]) -> list[str]:
    names: set[str] = set()
    for sample in samples:
        names.update(str(key) for key in (sample.get("features") or {}))
    return sorted(names)


def _standardizer(samples: Sequence[dict[str, Any]], names: list[str]) -> tuple[list[float], list[float]]:
    means: list[float] = []
    stds: list[float] = []
    for name in names:
        values = [_finite((sample.get("features") or {}).get(name, 0.0)) for sample in samples]
        mean = sum(values) / len(values) if values else 0.0
        variance = sum((value - mean) ** 2 for value in values) / len(values) if values else 0.0
        std = math.sqrt(variance)
        means.append(mean)
        stds.append(std if std > 1e-12 else 1.0)
    return means, stds


def _solve(matrix: list[list[float]], vector: list[float]) -> list[float] | None:
    """Solve a small dense linear system with partial pivoting."""
    size = len(vector)
    augmented = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda r: abs(augmented[r][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            return None
        if pivot != column:
            augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        factor = augmented[column][column]
        for index in range(column, size + 1):
            augmented[column][index] /= factor
        for row in range(size):
            if row == column:
                continue
            multiplier = augmented[row][column]
            if multiplier == 0:
                continue
            for index in range(column, size + 1):
                augmented[row][index] -= multiplier * augmented[column][index]
    return [augmented[i][size] for i in range(size)]


class RidgeReturnEstimator(ExpectedReturnEstimator):
    """Closed-form ridge regression with an unpenalized intercept.

    Features are standardized on the training set. The candidate is built for
    evaluation only; production routing stays disabled until explicitly enabled
    after out-of-sample validation.
    """

    name = "ridge"

    def __init__(self, *, alpha: float = 1.0, min_samples: int = 30) -> None:
        self.alpha = max(1e-9, float(alpha))
        self.min_samples = max(2, min_samples)
        self._names: list[str] = []
        self._means: list[float] = []
        self._stds: list[float] = []
        self._coefficients: list[float] = []
        self._count = 0

    @property
    def is_ready(self) -> bool:
        return bool(self._coefficients) and self._count >= self.min_samples

    def fit(self, samples: Sequence[dict[str, Any]]) -> None:
        usable = [s for s in samples if s.get("target") is not None]
        self._count = len(usable)
        self._coefficients = []
        if len(usable) < self.min_samples:
            return
        names = _feature_names(usable)
        if not names:
            return
        means, stds = _standardizer(usable, names)
        design: list[list[float]] = []
        targets: list[float] = []
        for sample in usable:
            row = [1.0]
            features = sample.get("features") or {}
            for name, mean, std in zip(names, means, stds):
                row.append((_finite(features.get(name, 0.0)) - mean) / std)
            design.append(row)
            targets.append(_finite(sample["target"]))
        size = len(design[0])
        xtx = [[0.0] * size for _ in range(size)]
        xty = [0.0] * size
        for row, target in zip(design, targets):
            for i in range(size):
                xty[i] += row[i] * target
                for j in range(size):
                    xtx[i][j] += row[i] * row[j]
        for index in range(1, size):
            xtx[index][index] += self.alpha
        coefficients = _solve(xtx, xty)
        if coefficients is None:
            return
        self._names = names
        self._means = means
        self._stds = stds
        self._coefficients = coefficients

    def predict(self, features: dict[str, float]) -> float | None:
        if not self.is_ready:
            return None
        total = self._coefficients[0]
        for name, mean, std, coefficient in zip(
            self._names, self._means, self._stds, self._coefficients[1:]
        ):
            total += coefficient * ((_finite(features.get(name, 0.0)) - mean) / std)
        return total

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ready": self.is_ready,
            "alpha": self.alpha,
            "count": self._count,
            "features": list(self._names),
        }


def make_estimator(name: str, *, min_samples: int = 30, alpha: float = 1.0) -> ExpectedReturnEstimator:
    normalized = (name or "disabled").strip().lower()
    if normalized in {"disabled", "none", "off"}:
        return DisabledEstimator()
    if normalized == "zero":
        return ZeroReturnEstimator()
    if normalized in {"historical_mean", "mean"}:
        return HistoricalMeanEstimator(min_samples=min_samples)
    if normalized == "ridge":
        return RidgeReturnEstimator(alpha=alpha, min_samples=min_samples)
    raise ValueError(f"unknown expected-return estimator: {name}")


# --------------------------------------------------------------------------- #
# Market-only features and horizon-matched volatility
# --------------------------------------------------------------------------- #

def features_from_snapshot(snapshot: dict[str, Any]) -> dict[str, float]:
    """Build market-only features for the expected-return estimator.

    Deliberately excludes role confidence, role probabilities, and
    ``directional_score``.
    """
    quote = snapshot.get("quote") or {}
    returns = snapshot.get("returns") or {}
    indicators = snapshot.get("indicators") or {}
    macd = indicators.get("macd") or {}
    bollinger = indicators.get("bollinger20") or {}
    volatility = indicators.get("realized_volatility") or {}
    close = float(indicators.get("close") or quote.get("mid") or 0.0)

    def number(value: Any, default: float = 0.0) -> float:
        try:
            result = float(value)
        except (TypeError, ValueError):
            return default
        return result if math.isfinite(result) else default

    features = {
        "return_0_5s": number(returns.get("0.5s")),
        "return_1s": number(returns.get("1s")),
        "return_5s": number(returns.get("5s")),
        "return_15s": number(returns.get("15s")),
        "return_60s": number(returns.get("60s")),
        "spread_pips": number(quote.get("spread_pips")),
        "vol_5": number(volatility.get("5")),
        "vol_15": number(volatility.get("15")),
        "vol_60": number(volatility.get("60")),
        "rsi14": number(indicators.get("rsi14"), 50.0) / 100.0,
        "price_vs_sma20": number(indicators.get("price_vs_sma20")),
        "trend_strength": number(indicators.get("trend_strength")),
        "bollinger_width": number(bollinger.get("width")),
        "macd_histogram": number(macd.get("histogram")) / close if close else 0.0,
        "price_position_60": number(indicators.get("price_position_60"), 0.5),
        "volume_ratio_5": number(indicators.get("volume_ratio_5"), 1.0),
        "volume_zscore_15": number(indicators.get("volume_zscore_15")),
    }
    return features


def horizon_volatility_from_snapshot(snapshot: dict[str, Any]) -> float | None:
    """Volatility of returns over the snapshot's fixed forecast horizon.

    Uses close-to-close log returns only when the candle interval matches the
    snapshot horizon. No scaling from a different horizon is performed.
    """
    notes = snapshot.get("data_notes") or {}
    candles = snapshot.get("candles") or []
    horizon_s = (float(snapshot.get("target_ns", 0)) - float(snapshot.get("origin_ns", 0))) / 1e9
    interval_s = notes.get("candle_interval_s")
    if not candles or not interval_s or horizon_s <= 0:
        return None
    if abs(float(interval_s) - horizon_s) > max(1e-6, 0.01 * horizon_s):
        return None
    closes = [float(c.get("c")) for c in candles if c.get("c") is not None]
    returns = [
        math.log(closes[i] / closes[i - 1])
        for i in range(1, len(closes))
        if closes[i - 1] > 0 and closes[i] > 0
    ]
    if len(returns) < 2:
        return None
    return statistics.stdev(returns[-min(len(returns), 60):])


@dataclass(slots=True)
class ValidationReport:
    candidate: str
    samples: int
    metrics: dict[str, float | None]
    baselines: dict[str, dict[str, float | None]] = field(default_factory=dict)
    passed: bool = False
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate,
            "samples": self.samples,
            "metrics": dict(self.metrics),
            "baselines": {k: dict(v) for k, v in self.baselines.items()},
            "passed": self.passed,
            "reasons": list(self.reasons),
        }


class EstimationValidator:
    """Walk-forward out-of-sample validation with label purging.

    Training rows are only admitted when ``train.target_ns <= validation_start``;
    this purges every training label that would overlap the validation horizon.
    Never enables an estimator automatically.
    """

    def __init__(
        self,
        *,
        horizon_s: float,
        round_trip_cost_return: float,
        min_matured_real_samples: int = 100,
        folds: int = 3,
        min_train_samples: int = 30,
        max_mae: float | None = None,
        min_directional_accuracy: float = 0.5,
        max_calibration_slope_error: float = 0.5,
        max_ece: float = 0.1,
        require_net_edge: bool = True,
    ) -> None:
        self.horizon_s = max(1e-9, horizon_s)
        self.round_trip_cost_return = max(0.0, round_trip_cost_return)
        self.min_matured_real_samples = max(1, min_matured_real_samples)
        self.folds = max(1, folds)
        self.min_train_samples = max(1, min_train_samples)
        self.max_mae = max_mae
        self.min_directional_accuracy = min_directional_accuracy
        self.max_calibration_slope_error = max_calibration_slope_error
        self.max_ece = max_ece
        self.require_net_edge = require_net_edge

    def validate(
        self,
        samples: Sequence[dict[str, Any]],
        *,
        make_candidate,
    ) -> ValidationReport:
        usable = [
            s
            for s in samples
            if s.get("target") is not None
            and s.get("origin_ns") is not None
            and s.get("target_ns") is not None
            and str(s.get("source", "real")) not in {"synthetic", "synthetic_history"}
        ]
        report = ValidationReport(candidate=make_candidate().name if callable(make_candidate) else "candidate", samples=len(usable), metrics={})
        if len(usable) < self.min_matured_real_samples:
            report.reasons.append(
                f"insufficient matured real samples: {len(usable)} < {self.min_matured_real_samples}"
            )
            return report
        usable.sort(key=lambda s: int(s["origin_ns"]))
        candidate_metrics: list[dict[str, float | None]] = []
        baseline_zero: list[dict[str, float | None]] = []
        baseline_mean: list[dict[str, float | None]] = []
        for fold in range(self.folds, 0, -1):
            split = max(1, len(usable) * fold // (self.folds + 1))
            validation = usable[split:]
            if not validation:
                continue
            validation_start = int(validation[0]["origin_ns"])
            train = [s for s in usable if int(s["target_ns"]) <= validation_start]
            if len(train) < self.min_train_samples:
                continue
            estimator = make_candidate()
            estimator.fit(train)
            if not estimator.is_ready:
                continue
            candidate_metrics.append(
                self._metrics(estimator, validation)
            )
            mean_estimator = HistoricalMeanEstimator(min_samples=1)
            mean_estimator.fit(train)
            baseline_mean.append(self._metrics(mean_estimator, validation))
            baseline_zero.append(self._metrics(ZeroReturnEstimator(), validation))
        if not candidate_metrics:
            report.reasons.append("no walk-forward fold had enough purged training data")
            return report
        report.metrics = _average_metrics(candidate_metrics)
        report.baselines = {
            "zero": _average_metrics(baseline_zero),
            "historical_mean": _average_metrics(baseline_mean),
        }
        return self._verdict(report)

    def _metrics(self, estimator: ExpectedReturnEstimator, samples: Sequence[dict[str, Any]]) -> dict[str, float | None]:
        predictions: list[float] = []
        realized: list[float] = []
        for sample in samples:
            prediction = estimator.predict(sample.get("features") or {})
            if prediction is None or not math.isfinite(prediction):
                continue
            predictions.append(float(prediction))
            realized.append(float(sample["target"]))
        if not predictions:
            return {
                "mae": None,
                "rmse": None,
                "directional_accuracy": None,
                "calibration_slope_error": None,
                "ece": None,
                "net_edge": None,
            }
        absolute = [abs(p - r) for p, r in zip(predictions, realized)]
        mae = sum(absolute) / len(absolute)
        rmse = math.sqrt(sum((p - r) ** 2 for p, r in zip(predictions, realized)) / len(predictions))
        directional = [
            (p, r) for p, r in zip(predictions, realized) if abs(r) > 1e-12
        ]
        directional_accuracy = (
            sum(1 for p, r in directional if (p > 0) == (r > 0)) / len(directional)
            if directional
            else None
        )
        slope_error = _calibration_slope_error(predictions, realized)
        ece = _expected_calibration_error(predictions, realized)
        net = [
            (1.0 if p > 0 else -1.0 if p < 0 else 0.0) * r - self.round_trip_cost_return
            for p, r in zip(predictions, realized)
        ]
        return {
            "mae": mae,
            "rmse": rmse,
            "directional_accuracy": directional_accuracy,
            "calibration_slope_error": slope_error,
            "ece": ece,
            "net_edge": sum(net) / len(net),
        }

    def _verdict(self, report: ValidationReport) -> ValidationReport:
        metrics = report.metrics
        zero = report.baselines.get("zero", {})
        mae = metrics.get("mae")
        if self.max_mae is not None and mae is not None and mae > self.max_mae:
            report.reasons.append(f"mae {mae:.6g} exceeds {self.max_mae:.6g}")
        if mae is not None and zero.get("mae") is not None and mae >= zero["mae"]:
            report.reasons.append("candidate does not beat the zero-return MAE baseline")
        accuracy = metrics.get("directional_accuracy")
        if accuracy is not None and accuracy < self.min_directional_accuracy:
            report.reasons.append(
                f"directional accuracy {accuracy:.3f} below {self.min_directional_accuracy:.3f}"
            )
        slope_error = metrics.get("calibration_slope_error")
        if slope_error is not None and slope_error > self.max_calibration_slope_error:
            report.reasons.append(f"calibration slope error {slope_error:.3f} too high")
        ece = metrics.get("ece")
        if ece is not None and ece > self.max_ece:
            report.reasons.append(f"ECE {ece:.3f} above {self.max_ece:.3f}")
        net = metrics.get("net_edge")
        if self.require_net_edge and (net is None or net <= 0):
            report.reasons.append("no positive net edge after transaction costs")
        report.passed = not report.reasons
        return report


def _average_metrics(rows: Sequence[dict[str, float | None]]) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    keys = {key for row in rows for key in row}
    for key in keys:
        values = [row[key] for row in rows if row.get(key) is not None]
        result[key] = sum(values) / len(values) if values else None
    return result


def _calibration_slope_error(predictions: Sequence[float], realized: Sequence[float]) -> float | None:
    if len(predictions) < 2:
        return None
    mean_p = sum(predictions) / len(predictions)
    mean_r = sum(realized) / len(realized)
    covariance = sum((p - mean_p) * (r - mean_r) for p, r in zip(predictions, realized))
    variance = sum((p - mean_p) ** 2 for p in predictions)
    if variance <= 1e-18:
        return None
    slope = covariance / variance
    return abs(slope - 1.0)


def _expected_calibration_error(
    predictions: Sequence[float], realized: Sequence[float], bins: int = _CALIBRATION_BINS
) -> float | None:
    if not predictions:
        return None
    maximum = max(abs(p) for p in predictions)
    if maximum <= 1e-18:
        return None
    buckets: list[list[tuple[float, float]]] = [[] for _ in range(bins)]
    for prediction, actual in zip(predictions, realized):
        index = min(bins - 1, int(abs(prediction) / maximum * bins))
        buckets[index].append((prediction, actual))
    total = len(predictions)
    error = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        mean_prediction = sum(p for p, _ in bucket) / len(bucket)
        mean_actual = sum(r for _, r in bucket) / len(bucket)
        error += (len(bucket) / total) * abs(mean_prediction - mean_actual)
    return error


__all__ = [
    "DisabledEstimator",
    "EstimationValidator",
    "ExpectedReturnEstimator",
    "HistoricalMeanEstimator",
    "RidgeReturnEstimator",
    "ValidationReport",
    "ZeroReturnEstimator",
    "features_from_snapshot",
    "horizon_volatility_from_snapshot",
    "make_estimator",
]
