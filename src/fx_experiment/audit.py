from __future__ import annotations

import json
import math
from typing import Any

from .aggregation import DIRECTION_DOWN, DIRECTION_NEUTRAL, DIRECTION_UP, normalize_probabilities
from .config import ExperimentConfig
from .llm import ChatClient
from .models import now_ns
from .storage import Database, new_id

_CLASSES = (DIRECTION_UP, DIRECTION_DOWN, DIRECTION_NEUTRAL)
_UNIFORM_BRIER = 1.0 - 1.0 / len(_CLASSES)


def realized_class(realized_return: float | None) -> str | None:
    if realized_return is None:
        return None
    if realized_return > 0:
        return DIRECTION_UP
    if realized_return < 0:
        return DIRECTION_DOWN
    return DIRECTION_NEUTRAL


def score_role_samples(samples: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Compute out-of-sample Brier/LogLoss/accuracy for one role.

    Each sample must provide ``probabilities`` and a realized direction class.
    Returns ``None`` when there is no usable sample.
    """
    brier_total = 0.0
    log_loss_total = 0.0
    correct = 0
    count = 0
    for sample in samples:
        probabilities = normalize_probabilities(sample.get("probabilities"), sample.get("choice"))
        outcome = sample.get("realized")
        if probabilities is None or outcome not in _CLASSES:
            continue
        target = {direction: (1.0 if direction == outcome else 0.0) for direction in _CLASSES}
        brier_total += sum((probabilities[d] - target[d]) ** 2 for d in _CLASSES)
        true_probability = min(1.0 - 1e-12, max(1e-12, probabilities[outcome]))
        log_loss_total += -math.log(true_probability)
        predicted = max(_CLASSES, key=lambda d: probabilities[d])
        if predicted == outcome:
            correct += 1
        count += 1
    if count == 0:
        return None
    return {
        "sample_count": count,
        "brier": brier_total / count,
        "log_loss": log_loss_total / count,
        "accuracy": correct / count,
    }


class WeightManager:
    def __init__(self, db: Database, config: ExperimentConfig):
        self.db = db
        self.config = config

    def read_samples(self, run_id: str) -> dict[str, list[dict[str, Any]]]:
        """Return matured, parse-ok role probability samples keyed by role."""
        rows = self.db.matured_role_probability_samples(run_id, now_ns())
        samples: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            if str(row.get("ro_status", "")).upper() != "OK":
                continue
            if row.get("ro_parse_status") not in (None, "ok"):
                continue
            probabilities = row.get("probabilities")
            if not probabilities and not row.get("choice"):
                continue
            samples.setdefault(str(row["role_id"]), []).append(
                {
                    "probabilities": probabilities,
                    "choice": row.get("choice"),
                    "realized": realized_class(row.get("realized_return")),
                }
            )
        return samples

    def evaluate_roles(self, run_id: str) -> dict[str, Any]:
        samples = self.read_samples(run_id)
        gate = max(self.config.role_weight.min_samples_per_role, self.config.role_weight.min_eval_samples)
        scores: dict[str, Any] = {}
        all_ready = True
        for role in self.config.enabled_roles:
            role_samples = samples.get(role.id, [])
            score = score_role_samples(role_samples)
            if score is None or score["sample_count"] < gate:
                all_ready = False
                scores[role.id] = {
                    "rateable": False,
                    "sample_count": score["sample_count"] if score else 0,
                    "required": gate,
                }
            else:
                scores[role.id] = {"rateable": True, **score, "required": gate}
        return {"roles": scores, "all_ready": all_ready, "samples": {k: len(v) for k, v in samples.items()}}

    def apply_deterministic(self, run_id: str, audit_id: str) -> tuple[dict[str, Any], dict[str, float] | None]:
        """Update weights from out-of-sample probability scores only.

        Weights change only when every enabled role has at least the configured
        minimum of matured, real-outcome samples. Until then the existing
        (equal/initial) weights are kept unchanged.
        """
        current = self.db.get_latest_role_weight(run_id)
        if current is None:
            return self.evaluate_roles(run_id), None
        current_weights = dict(current["weights"])
        version = int(current["version"])
        rw = self.config.role_weight
        evaluation = self.evaluate_roles(run_id)
        scores = evaluation["roles"]

        if not evaluation["all_ready"]:
            self._persist_scores(run_id, audit_id, scores, {})
            return evaluation, None

        weights = dict(current_weights)
        applied: dict[str, float] = {}
        changed = False
        for role_id, score in scores.items():
            if role_id not in weights or not score.get("rateable"):
                continue
            old_w = float(weights[role_id])
            skill = 1.0 - float(score["brier"]) / _UNIFORM_BRIER
            skill = max(-1.0, min(1.0, skill))
            proposed = old_w + rw.max_change_per_audit * skill
            proposed = max(rw.min_weight, min(rw.max_weight, proposed))
            max_delta = rw.max_change_per_audit * max(old_w, 1e-9)
            proposed = max(old_w - max_delta, min(old_w + max_delta, proposed))
            if abs(proposed - old_w) < 1e-12:
                applied[role_id] = old_w
                continue
            weights[role_id] = proposed
            applied[role_id] = proposed
            self.db._write(
                "INSERT INTO role_weight_history (run_id,role_id,version_from,version_to,weight_from,weight_to,changed_at_ns,audit_id) VALUES (?,?,?,?,?,?,?,?)",
                (run_id, role_id, version, version + 1, old_w, proposed, now_ns(), audit_id),
            )
            changed = True
        self._persist_scores(run_id, audit_id, scores, applied)
        if not changed:
            return evaluation, None
        new_version = version + 1
        self.db.save_role_weight(
            weight_id=new_id("weight"),
            run_id=run_id,
            version=new_version,
            weights=weights,
            applied_at_ns=now_ns(),
            source_audit_id=audit_id,
        )
        return evaluation, weights

    def _persist_scores(
        self,
        run_id: str,
        audit_id: str,
        scores: dict[str, Any],
        applied: dict[str, float],
    ) -> None:
        current = self.db.get_latest_role_weight(run_id)
        weights = current["weights"] if current else {}
        created = now_ns()
        for role_id, score in scores.items():
            self.db._write(
                """INSERT INTO role_probability_scores
                   (id,run_id,audit_id,role_id,sample_count,brier,log_loss,accuracy,
                    weight_from,weight_to,created_at_ns)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    new_id("rolescore"),
                    run_id,
                    audit_id,
                    role_id,
                    int(score.get("sample_count") or 0),
                    score.get("brier"),
                    score.get("log_loss"),
                    score.get("accuracy"),
                    weights.get(role_id),
                    applied.get(role_id, weights.get(role_id)),
                    created,
                ),
            )


class AuditService:
    def __init__(
        self,
        db: Database,
        config: ExperimentConfig,
        chat_client: ChatClient,
        weight_manager: WeightManager,
    ):
        self.db = db
        self.config = config
        # Kept for API compatibility; weight updates are deterministic now and
        # do not use an LLM judge.
        self.chat_client = chat_client
        self.weight_manager = weight_manager

    def _representative_round_trip_cost_return(self) -> float:
        """Representative round-trip cost in return units for validation.

        Uses configured spread/slippage and the reference price; this is a
        fixed cost assumption for the OOS net-edge check, not a per-trade
        measurement.
        """
        pip_size = float(self.config.market.pip_size)
        mid = float(self.config.market.synthetic_start_price or 0.0)
        slippage_price = 2.0 * float(self.config.trading.slippage_pips) * pip_size
        commission = float(self.config.trading.commission_bps) / 10000.0
        if mid <= 0:
            return commission
        spread_price = float(self.config.market.max_spread_pips) * pip_size
        return (spread_price + slippage_price) / mid + commission

    def _estimation_validation(self, run_id: str) -> dict[str, Any] | None:
        """Run walk-forward validation of the configured expected-return estimator.

        Records OOS metrics and baselines for the candidate estimator but never
        enables trading. Returns ``None`` when the estimator is the production
        default (disabled) or no real sample has matured.
        """
        name = str(self.config.decision.estimator).lower()
        if name in {"disabled", "none", "off"}:
            return None
        from .estimators import (
            EstimationValidator,
            features_from_snapshot,
            make_estimator,
        )

        min_real = float(self.config.decision.min_real_fraction)
        samples = []
        for row in self.db.matured_prediction_samples(run_id, now_ns()):
            realized = row.get("realized_return")
            if realized is None:
                continue
            if row.get("data_quality") == "synthetic":
                continue
            real_frac = row.get("real_frac")
            if real_frac is not None and float(real_frac) < min_real:
                continue
            samples.append(
                {
                    "origin_ns": row.get("origin_ns"),
                    "target_ns": row.get("target_ns"),
                    "features": features_from_snapshot(row.get("snapshot") or {}),
                    "target": float(realized),
                    "source": "real",
                }
            )
        if not samples:
            return None
        candidate_name = self.config.decision.estimator
        validator = EstimationValidator(
            horizon_s=float(self.config.time.prediction_horizon_s),
            round_trip_cost_return=self._representative_round_trip_cost_return(),
            min_matured_real_samples=int(self.config.decision.estimator_min_samples),
        )
        report = validator.validate(
            samples,
            make_candidate=lambda: make_estimator(
                candidate_name,
                min_samples=self.config.decision.estimator_min_samples,
                alpha=self.config.decision.estimator_alpha,
            ),
        )
        return {
            "name": candidate_name,
            "samples": report.samples,
            "report": report.as_dict(),
            "auto_enabled": False,
        }

    async def maybe_audit(self, run_id: str) -> bool:
        sessions = self.db.get_sessions(run_id)
        completed = len([s for s in sessions if s.get("status") in ("COMPLETED", "EXPIRED")])
        interval = self.config.role_weight.audit_interval_sessions
        if completed == 0 or completed % interval != 0:
            return False
        audits = self.db._rows("SELECT * FROM audits WHERE run_id=?", (run_id,))
        if len(audits) >= completed // interval:
            return False
        await self.run_audit(run_id, completed)
        return True

    async def run_audit(self, run_id: str, session_count: int) -> None:
        audit_id = f"audit_{run_id}_{session_count}"
        started = now_ns()
        self.db.save_audit(
            audit_id=audit_id,
            run_id=run_id,
            started_at_ns=started,
            completed_at_ns=None,
            session_count=session_count,
            result=None,
            status="RUNNING",
        )
        evaluation, new_weights = self.weight_manager.apply_deterministic(run_id, audit_id)
        try:
            estimation = self._estimation_validation(run_id)
        except Exception:
            estimation = None
        proposal = {
            "method": "deterministic_probability_scores",
            "evaluation": evaluation,
            "new_weights": new_weights,
            "estimation": estimation,
            "trading_enabled": bool(self.config.decision.trading_enabled),
        }
        self.db._write(
            "INSERT INTO weight_change_proposals (id,run_id,audit_id,proposal_json,applied,created_at_ns) VALUES (?,?,?,?,?,?)",
            (
                new_id("proposal"),
                run_id,
                audit_id,
                json.dumps(proposal, sort_keys=True, default=str),
                1 if new_weights else 0,
                now_ns(),
            ),
        )
        self.db.save_audit(
            audit_id=audit_id,
            run_id=run_id,
            started_at_ns=started,
            completed_at_ns=now_ns(),
            session_count=session_count,
            result=proposal,
            status="COMPLETED",
        )


__all__ = ["AuditService", "WeightManager", "realized_class", "score_role_samples"]
