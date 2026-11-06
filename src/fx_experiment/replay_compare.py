from __future__ import annotations

import json
import math
from typing import Any

from .evaluation import EVAL_HORIZONS_S, Evaluator
from .storage import Database


def _mid_pct(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct / 100.0
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    frac = rank - lower
    return ordered[lower] * (1 - frac) + ordered[upper] * frac


def _round_trip_cost_rate(mid: float, ask: float, bid: float, pip_size: float, slippage_pips: float) -> float:
    if not mid:
        return 0.0
    half_spread = max(0.0, (ask - bid) / 2.0)
    slip = float(slippage_pips) * float(pip_size)
    return (half_spread + slip) * 2.0 / mid


def _direction_label(direction: str) -> str:
    return str(direction or "NEUTRAL")


def compare_replay(
    db: Database,
    *,
    source_run_id: str,
    replay_run_id: str,
    source_cfg: Any = None,
    replay_cfg: Any = None,
    cost_config: Any = None,
) -> dict[str, Any]:
    """Compare two runs on their shared (linked) prediction origins.

    Returns an aggregate of both runs' directional participation, candidate
    acceptance, accuracy/matured returns (net of round-trip costs), latency,
    and token costs.  Only origins present in both runs (and, for replay,
    linked through ``snapshot_replay_points`` when either run is a replay)
    participate in the comparison.
    """
    source_run = db.get_run(source_run_id)
    replay_run = db.get_run(replay_run_id)
    if source_run is None:
        raise ValueError(f"source run not found: {source_run_id}")
    if replay_run is None:
        raise ValueError(f"replay run not found: {replay_run_id}")

    joined = [
        dict(row)
        for row in db._rows(
            """SELECT p.origin_ns, p.source_session_id, p.replay_session_id,
                      s.expected_return AS src_expected_return, s.direction AS src_direction,
                      s.base_mid AS src_mid, s.base_ask AS src_ask, s.base_bid AS src_bid,
                      s.directional_participation AS src_participation,
                      s.deterministic_json AS src_det, r.id AS replay_prediction_id,
                      r.expected_return AS rpl_expected_return, r.direction AS rpl_direction,
                      r.base_mid AS rpl_mid, r.base_ask AS rpl_ask, r.base_bid AS rpl_bid,
                      r.directional_participation AS rpl_participation,
                      r.deterministic_json AS rpl_det, s.id AS src_prediction_id
                 FROM snapshot_replay_points p
                 JOIN aggregated_predictions s ON s.session_id = p.source_session_id
                 JOIN aggregated_predictions r ON r.session_id = p.replay_session_id
                WHERE p.replay_run_id = ? AND p.source_run_id = ?
                ORDER BY p.origin_ns""",
            (replay_run_id, source_run_id),
        )
    ]

    def _det(raw: Any) -> dict[str, Any]:
        try:
            return json.loads(raw) if isinstance(raw, str) and raw.strip() else {}
        except json.JSONDecodeError:
            return {}

    def _cost_rate(row: dict[str, Any], pip_size: float, slippage_pips: float) -> float:
        try:
            mid = float(row["rpl_mid"]) if "rpl_mid" in row else 0.0
            ask = float(row["rpl_ask"])
            bid = float(row["rpl_bid"])
        except (TypeError, ValueError, KeyError):
            return 0.0
        return _round_trip_cost_rate(mid, ask, bid, pip_size, slippage_pips)

    pip_size = float(getattr(getattr(replay_cfg, "market", None), "pip_size", 0.01) if replay_cfg else 0.01)
    slippage_pips = float(getattr(getattr(replay_cfg, "trading", None), "slippage_pips", 0.1) if replay_cfg else 0.1)
    # Cost model for display-only net returns: round-trip (spread + 2x slippage).

    def _candidates(det: dict[str, Any]) -> tuple[str | None, bool]:
        signal = (det or {}).get("signal") or {}
        return signal.get("direction"), bool(signal.get("eligible"))

    # -- run-level aggregates ----------------------------------------- #
    def _aggregate(run_id: str) -> dict[str, Any]:
        llm_calls = db.get_llm_calls(run_id)
        latencies = [float(c["latency_ms"]) for c in llm_calls]
        by_purpose: dict[str, list[float]] = {}
        failures: dict[str, int] = {}
        tokens: dict[str, int] = {"input": 0, "output": 0, "cached": 0}
        for call in llm_calls:
            purpose = str(call.get("purpose") or "unknown")
            by_purpose.setdefault(purpose, []).append(float(call["latency_ms"]))
            if int(call.get("success") or 0) != 1:
                failures[purpose] = failures.get(purpose, 0) + 1
            usage = call.get("usage") or {}
            tokens["input"] += int(usage.get("prompt_tokens") or 0)
            tokens["output"] += int(usage.get("completion_tokens") or 0)
            details = usage.get("prompt_tokens_details") or {}
            if isinstance(details, dict):
                tokens["cached"] += int(details.get("cached_tokens") or 0)
        return {
            "llm_calls": len(llm_calls),
            "llm_latency_p50_ms": _mid_pct(latencies, 50),
            "llm_latency_p95_ms": _mid_pct(latencies, 95),
            "llm_failures": failures,
            "llm_failures_total": sum(failures.values()),
            "input_tokens": tokens["input"],
            "output_tokens": tokens["output"],
            "cached_input_tokens": tokens["cached"],
            "tokens_total": tokens["input"] + tokens["output"],
            "usage_coverage_pct": (
                round(
                    100.0
                    * sum(
                        1
                        for c in llm_calls
                        if any(int(v or 0) for v in ((c.get("usage") or {}).get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")))
                    )
                    / max(1, len(llm_calls)),
                    1,
                )
            ),
            "by_purpose_latency_p50": {k: _mid_pct(v, 50) for k, v in by_purpose.items()},
        }

    source_metrics = _aggregate(source_run_id)
    replay_metrics = _aggregate(replay_run_id)

    matched: list[dict[str, Any]] = []
    for row in joined:
        src_det = _det(row.get("src_det"))
        rpl_det = _det(row.get("rpl_det"))
        src_cand, src_elig = _candidates(src_det)
        rpl_cand, rpl_elig = _candidates(rpl_det)
        src_cand_acc = src_det.get("candidate_accepted")
        if src_cand_acc is None:
            src_cand_acc = (_det_integration(db, row.get("source_session_id")) or {}).get("candidate_accepted")
        rpl_cand_acc = rpl_det.get("candidate_accepted")
        if rpl_cand_acc is None:
            rpl_cand_acc = (_det_integration(db, row.get("replay_session_id")) or {}).get("candidate_accepted")
        matched.append(
            {
                "origin_ns": int(row["origin_ns"]),
                "source_direction": _direction_label(row.get("src_direction")),
                "replay_direction": _direction_label(row.get("rpl_direction")),
                "source_participation": _as_float(row.get("src_participation")),
                "replay_participation": _as_float(row.get("rpl_participation")),
                "source_expected_return": _as_float(row.get("src_expected_return")),
                "replay_expected_return": _as_float(row.get("rpl_expected_return")),
                "source_candidate": src_cand,
                "replay_candidate": rpl_cand,
                "source_eligible": src_elig,
                "replay_eligible": rpl_elig,
                "source_candidate_accepted": src_cand_acc,
                "replay_candidate_accepted": rpl_cand_acc,
                "cost_rate": _cost_rate(row, pip_size, slippage_pips),
            }
        )

    def _side(metrics: list[dict[str, Any]], key: str) -> list[Any]:
        return [m[key] for m in metrics if m[key] is not None]

    def _accept_counts(metrics: list[dict[str, Any]], key_accepted: str, key_elig: str) -> dict[str, int]:
        accepted = sum(1 for m in metrics if m[key_accepted] is True)
        rejected = sum(1 for m in metrics if m[key_accepted] is False)
        eligible = sum(1 for m in metrics if m[key_elig])
        return {"eligible": eligible, "accepted": accepted, "rejected": rejected}

    # Evaluation on matured horizons only.  Replay predictions are evaluated
    # on demand using the source run's tick history (replays persist no ticks).
    if replay_cfg is not None:
        Evaluator(db, replay_cfg).evaluate_run(replay_run_id, market_run_id=source_run_id)

    def _mid_rows(run_id: str) -> list[dict[str, Any]]:
        return [
            r for r in db.get_evaluations(run_id)
            if str(r.get("agent_prediction_id") or "") == "" and str(r.get("basis") or "mid") == "mid"
        ]

    eval_rows = _mid_rows(source_run_id)
    replay_eval_rows = _mid_rows(replay_run_id)

    src_eval = _horizon_stats(eval_rows)
    rpl_eval = _horizon_stats(replay_eval_rows)

    net_src = _net_returns(eval_rows, source_run_id, db, pip_size, slippage_pips)
    net_rpl = _net_returns(replay_eval_rows, replay_run_id, db, pip_size, slippage_pips)

    return {
        "source_run_id": source_run_id,
        "replay_run_id": replay_run_id,
        "points": len(matched),
        "source": {
            **source_metrics,
            "directional_participation_mean": _mean(_side(matched, "source_participation")),
            "acceptance": _accept_counts(matched, "source_candidate_accepted", "source_eligible"),
        },
        "replay": {
            **replay_metrics,
            "directional_participation_mean": _mean(_side(matched, "replay_participation")),
            "acceptance": _accept_counts(matched, "replay_candidate_accepted", "replay_eligible"),
        },
        "matched": matched,
        "evaluation": {"source": src_eval, "replay": rpl_eval},
        "net_returns": {"source": net_src, "replay": net_rpl},
    }


def _det_integration(db: Database, session_id: Any) -> dict[str, Any] | None:
    if session_id is None:
        return None
    try:
        parsed = db._row(
            """SELECT parsed_json FROM llm_calls
               WHERE session_id=? AND purpose='integration' AND parsed_json IS NOT NULL
               ORDER BY id DESC LIMIT 1""",
            (str(session_id),),
        )
    except Exception:
        return None
    if parsed is None:
        return None
    try:
        return json.loads(parsed["parsed_json"])
    except Exception:
        return None


def _as_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _mean(values: list[Any]) -> float | None:
    floats = [float(v) for v in values if v is not None]
    return round(sum(floats) / len(floats), 6) if floats else None


def _horizon_stats(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = str(int(row.get("horizon_s") or 0))
        bucket = stats.setdefault(key, {"n": 0, "direction_correct": 0, "realized_returns": []})
        bucket["n"] += 1
        bucket["direction_correct"] += int(bool(row.get("direction_correct")))
        ret = row.get("realized_return")
        if ret is not None:
            bucket["realized_returns"].append(float(ret))
    for key, bucket in stats.items():
        bucket["direction_accuracy"] = round(bucket["direction_correct"] / bucket["n"], 4) if bucket["n"] else None
        rets = bucket.pop("realized_returns")
        bucket["mean_realized_return"] = round(sum(rets) / len(rets), 8) if rets else None
    return stats


def _net_returns(
    rows: list[dict[str, Any]],
    run_id: str,
    db: Database,
    pip_size: float,
    slippage_pips: float,
) -> dict[str, dict[str, Any]]:
    """Mean realized return per horizon, net of round-trip costs."""
    costs: dict[str, list[float]] = {str(h): [] for h in EVAL_HORIZONS_S}
    preds = list(db.get_aggregated_predictions(run_id))
    prediction_rows: dict[str, dict[str, Any]] = {str(p["id"]): p for p in preds}
    for row in rows:
        horizon = str(int(row.get("horizon_s") or 0))
        pred = prediction_rows.get(str(row.get("aggregated_prediction_id") or ""))
        base_mid = float(row.get("price") or 0)
        ret = row.get("realized_return")
        if ret is None:
            continue
        if pred is not None:
            try:
                mid = float(pred.get("base_mid") or 0)
                ask = float(pred.get("base_ask") or mid)
                bid = float(pred.get("base_bid") or mid)
                cost = _round_trip_cost_rate(mid, ask, bid, pip_size, slippage_pips)
            except (TypeError, ValueError):
                cost = 0.0
        else:
            cost = 0.0
        costs[horizon].append(float(ret) - cost)
    return {
        horizon: {
            "n": len(values),
            "mean_net_return": round(sum(values) / len(values), 8) if values else None,
        }
        for horizon, values in costs.items()
    }


__all__ = ["compare_replay"]
