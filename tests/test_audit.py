from __future__ import annotations

import pytest

from fx_experiment.audit import AuditService, WeightManager, realized_class, score_role_samples
from fx_experiment.models import now_ns
from fx_experiment.storage import Database, new_id


def _seed(db: Database, config, *, sessions: int, realized: float, probabilities):
    run_id = "run_test"
    weights = {r.id: float(r.initial_weight) for r in config.enabled_roles}
    db.save_role_weight(
        weight_id=new_id("rw"),
        run_id=run_id,
        version=1,
        weights=weights,
        applied_at_ns=now_ns(),
    )
    target = now_ns() - 1_000_000_000
    for index in range(sessions):
        session_id = f"ses_{index}"
        db._write(
            """INSERT INTO agent_sessions
               (id,run_id,origin_ns,target_ns,prediction_input_id,status,enqueued_at_ns)
               VALUES (?,?,?,?,?,?,?)""",
            (session_id, run_id, target - 1, target, None, "COMPLETED", target - 2),
        )
        db.save_session_mechanical_evaluation(
            run_id=run_id,
            session_id=session_id,
            aggregated_prediction_id=None,
            direction="UP",
            base_price="1.0",
            realized_price="1.1",
            realized_return=realized,
            direction_correct=realized > 0,
            price_deviation=0.0,
        )
        for role in config.enabled_roles:
            db.save_role_output(
                output_id=new_id("roleout"),
                run_id=run_id,
                session_id=session_id,
                role_id=role.id,
                choice="UP" if realized > 0 else "DOWN",
                score=0.8,
                signals=[],
                status="OK",
                started_at_ns=target - 1,
                completed_at_ns=target,
                latency_ms=1.0,
                error=None,
                llm_call_id=None,
                probabilities=probabilities,
                parse_status="ok",
            )
    return run_id


def test_realized_class_signs():
    assert realized_class(0.01) == "UP"
    assert realized_class(-0.01) == "DOWN"
    assert realized_class(0.0) == "NEUTRAL"
    assert realized_class(None) is None


def test_score_role_samples_metrics():
    samples = [
        {"probabilities": {"UP": 1.0, "DOWN": 0.0, "NEUTRAL": 0.0}, "choice": "UP", "realized": "UP"},
        {"probabilities": {"UP": 0.0, "DOWN": 1.0, "NEUTRAL": 0.0}, "choice": "DOWN", "realized": "DOWN"},
    ]
    score = score_role_samples(samples)
    assert score is not None
    assert score["sample_count"] == 2
    assert score["brier"] == pytest.approx(0.0)
    assert score["accuracy"] == 1.0
    assert score["log_loss"] == pytest.approx(0.0, abs=1e-9)


def test_weights_stay_equal_until_sample_gate(db, config):
    manager = WeightManager(db, config)
    run_id = _seed(
        db,
        config,
        sessions=2,
        realized=0.01,
        probabilities={"UP": 0.9, "DOWN": 0.05, "NEUTRAL": 0.05},
    )
    evaluation, weights = manager.apply_deterministic(run_id, "audit_insufficient")
    assert evaluation["all_ready"] is False
    assert weights is None
    assert db.get_latest_role_weight(run_id)["version"] == 1


def test_deterministic_weight_update_from_brier(db, config):
    manager = WeightManager(db, config)
    run_id = _seed(
        db,
        config,
        sessions=5,
        realized=0.01,
        probabilities={"UP": 0.9, "DOWN": 0.05, "NEUTRAL": 0.05},
    )
    evaluation, weights = manager.apply_deterministic(run_id, "audit_ready")
    assert evaluation["all_ready"] is True
    assert weights is not None
    latest = db.get_latest_role_weight(run_id)
    assert latest["version"] == 2
    for role in config.enabled_roles:
        assert weights[role.id] == pytest.approx(latest["weights"][role.id])
        assert weights[role.id] > 1.0
        assert weights[role.id] <= config.role_weight.max_weight
    scores = db._rows("SELECT * FROM role_probability_scores WHERE run_id=?", (run_id,))
    assert len(scores) == len(config.enabled_roles)
    assert all(row["brier"] is not None for row in scores)


def _seed_prediction_samples(db: Database, config, count: int) -> str:
    """Seed matured aggregated predictions with snapshots and realized returns."""
    run_id = "run_test"
    now = now_ns()
    for index in range(count):
        origin = now - 120_000_000_000 - index * 60_000_000_000
        target = origin + 60_000_000_000
        input_id = db.create_prediction_input(
            run_id, origin, target, origin,
            {"quote": {"mid": "150.0"}, "indicators": {"close": 150.0}},
            "sha",
        )
        session_id = f"ses_{index}"
        prediction_id = new_id("pred")
        db.save_aggregated_prediction(
            {
                "id": prediction_id,
                "run_id": run_id,
                "session_id": session_id,
                "origin_ns": origin,
                "available_at_ns": origin,
                "target_ns": target,
                "status": "EXPIRED",
                "direction": "UP",
                "expected_return": 0.0,
                "confidence": 0.5,
                "expected_volatility": 0.0,
                "agreement": 0.0,
                "base_mid": "150.0",
                "base_bid": "150.0",
                "base_ask": "150.0",
                "created_at_ns": target,
                "snapshot_id": input_id,
                "deterministic": {"data_quality": "real", "real_frac": 1.0, "missing_fields": []},
            }
        )
        db.save_session_mechanical_evaluation(
            run_id=run_id,
            session_id=session_id,
            aggregated_prediction_id=prediction_id,
            direction="UP",
            base_price="150.0",
            realized_price="150.45",
            realized_return=0.003,
            direction_correct=True,
            price_deviation=0.003,
        )
    return run_id


def test_estimation_validation_disabled_returns_none(db, config):
    config.decision.estimator = "disabled"
    service = AuditService(db, config, None, WeightManager(db, config))
    run_id = _seed_prediction_samples(db, config, 8)
    assert service._estimation_validation(run_id) is None


def test_estimation_validation_ridge_records_report_without_auto_enable(db, config):
    config.decision.estimator = "ridge"
    config.decision.estimator_min_samples = 5
    config.decision.min_real_fraction = 0.0
    service = AuditService(db, config, None, WeightManager(db, config))
    run_id = _seed_prediction_samples(db, config, 8)

    result = service._estimation_validation(run_id)
    assert result is not None
    assert result["name"] == "ridge"
    assert result["auto_enabled"] is False
    assert result["samples"] == 8
    assert result["report"]["candidate"] == "ridge"
    assert result["report"]["passed"] is False


def test_estimation_validation_excludes_synthetic_samples(db, config):
    run_id = "run_test"
    now = now_ns()
    input_id = db.create_prediction_input(
        run_id, now - 120_000_000_000, now - 60_000_000_000, now - 120_000_000_000,
        {"quote": {"mid": "150.0"}}, "sha",
    )
    prediction_id = new_id("pred")
    db.save_aggregated_prediction(
        {
            "id": prediction_id,
            "run_id": run_id,
            "session_id": "ses_x",
            "origin_ns": now - 120_000_000_000,
            "available_at_ns": now - 120_000_000_000,
            "target_ns": now - 60_000_000_000,
            "status": "EXPIRED",
            "direction": "UP",
            "expected_return": 0.0,
            "confidence": 0.5,
            "expected_volatility": 0.0,
            "agreement": 0.0,
            "base_mid": "150.0",
            "base_bid": "150.0",
            "base_ask": "150.0",
            "created_at_ns": now - 60_000_000_000,
            "snapshot_id": input_id,
            "deterministic": {"data_quality": "synthetic", "real_frac": 0.0, "missing_fields": []},
        }
    )
    db.save_session_mechanical_evaluation(
        run_id=run_id, session_id="ses_x", aggregated_prediction_id=prediction_id,
        direction="UP", base_price="150.0", realized_price="151.0",
        realized_return=0.006, direction_correct=True, price_deviation=0.006,
    )

    config.decision.estimator = "ridge"
    config.decision.estimator_min_samples = 1
    config.decision.min_real_fraction = 0.5
    service = AuditService(db, config, None, WeightManager(db, config))
    # The only matured sample is synthetic and must be excluded, leaving none.
    assert service._estimation_validation(run_id) is None


def test_weight_change_is_bounded_by_max_change_per_audit(db, config):
    manager = WeightManager(db, config)
    run_id = _seed(
        db,
        config,
        sessions=5,
        realized=0.01,
        probabilities={"UP": 1.0, "DOWN": 0.0, "NEUTRAL": 0.0},
    )
    _, weights = manager.apply_deterministic(run_id, "audit_bounded")
    assert weights is not None
    for role in config.enabled_roles:
        assert weights[role.id] == pytest.approx(
            min(
                config.role_weight.max_weight,
                1.0 + config.role_weight.max_change_per_audit,
            )
        )
