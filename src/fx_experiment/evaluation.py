from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any

from .config import ExperimentConfig
from .models import now_ns
from .storage import Database

EVAL_HORIZONS_S = (0, 10, 30, 60)


def _pct(values: list[float], pct: float) -> float | None:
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


def _f(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


class Evaluator:
    """Computes prediction evaluations and experiment metrics from stored data."""

    def __init__(self, db: Database, config: ExperimentConfig) -> None:
        self.db = db
        self.config = config
        self._evaluated: set[tuple[str, str, int, str]] = set()
        for row in db.get_evaluations_for_cache():
            self._evaluated.add(
                (
                    row["aggregated_prediction_id"],
                    row["agent_prediction_id"],
                    int(row["horizon_s"]),
                    row["basis"],
                )
            )

    def evaluate_run(self, run_id: str, *, market_run_id: str | None = None) -> int:
        """Evaluate matured predictions; market data may come from another run.

        ``market_run_id`` lets a replay run reuse the *source* run's tick
        history (replays persist no ticks).  Defaults to ``run_id``.
        """
        now = now_ns()
        tick_run_id = market_run_id or run_id
        written = 0
        # Mechanical direction evaluation per session (refreshed pipeline).
        for row in self.db.aggregated_predictions_for_eval(run_id, now):
            try:
                origin_ns = int(row["origin_ns"])
                target_ns = int(row["target_ns"])
                base_mid = Decimal(str(row["base_mid"]))
                direction = str(row["direction"])
                price_row = self.db.get_tick_at_or_after(tick_run_id, target_ns)
                if not price_row:
                    continue
                realized_price = Decimal(str(price_row["mid"]))
                realized = float((realized_price - base_mid) / base_mid) if base_mid else 0.0
                threshold = float(self.config.prediction.neutral_accuracy_threshold)
                if direction == "UP":
                    correct = realized > threshold
                elif direction == "DOWN":
                    correct = realized < -threshold
                else:
                    correct = abs(realized) <= threshold
                self.db.save_session_mechanical_evaluation(
                    run_id=run_id,
                    session_id=str(row["session_id"]),
                    aggregated_prediction_id=str(row["id"]),
                    direction=direction,
                    base_price=str(base_mid),
                    realized_price=str(realized_price),
                    realized_return=realized,
                    direction_correct=correct,
                    price_deviation=abs(realized),
                )
            except Exception:
                pass

        for row in self.db.aggregated_predictions_for_eval(run_id, now):
            origin_ns = int(row["origin_ns"])
            base_mid = Decimal(str(row["base_mid"]))
            expected_return = float(row["expected_return"])
            expected_vol = float(row["expected_volatility"])
            direction = str(row["direction"])
            flip_ms = self._flip_time_ms(tick_run_id, row)
            for horizon in EVAL_HORIZONS_S:
                key = (str(row["id"]), "", horizon, "mid")
                if key in self._evaluated:
                    continue
                price_row = self.db.get_tick_at_or_after(tick_run_id, origin_ns + horizon * 1_000_000_000)
                if not price_row:
                    continue
                price = Decimal(str(price_row["mid"]))
                realized = float((price - base_mid) / base_mid) if base_mid else 0.0
                correct = self._direction_correct(direction, realized)
                self.db.save_evaluation(
                    run_id=run_id,
                    aggregated_prediction_id=str(row["id"]),
                    agent_prediction_id="",
                    horizon_s=horizon,
                    basis="mid",
                    price=str(price),
                    price_ts_ns=int(price_row["received_ts_ns"]),
                    realized_return=realized,
                    direction_correct=correct,
                    expected_return_error=expected_return - realized,
                    range_error=max(0.0, abs(realized) - expected_vol),
                    flip_time_ms=flip_ms,
                )
                self._evaluated.add(key)
                written += 1
        for row in self.db.agent_predictions_for_eval(run_id, now):
            origin_ns = int(row["origin_ns"])
            snapshot = row.get("snapshot") or {}
            quote = snapshot.get("quote") or {}
            base_mid = Decimal(str(quote.get("mid", "0")))
            if base_mid <= 0:
                continue
            expected_return = float(row["expected_return"] or 0.0)
            expected_vol = float(row["expected_volatility"] or 0.0)
            direction = str(row["direction"] or "NEUTRAL")
            for horizon in EVAL_HORIZONS_S:
                key = ("", str(row["id"]), horizon, "mid")
                if key in self._evaluated:
                    continue
                price_row = self.db.get_tick_at_or_after(tick_run_id, origin_ns + horizon * 1_000_000_000)
                if not price_row:
                    continue
                price = Decimal(str(price_row["mid"]))
                realized = float((price - base_mid) / base_mid)
                self.db.save_evaluation(
                    run_id=run_id,
                    aggregated_prediction_id="",
                    agent_prediction_id=str(row["id"]),
                    horizon_s=horizon,
                    basis="mid",
                    price=str(price),
                    price_ts_ns=int(price_row["received_ts_ns"]),
                    realized_return=realized,
                    direction_correct=self._direction_correct(direction, realized),
                    expected_return_error=expected_return - realized,
                    range_error=max(0.0, abs(realized) - expected_vol),
                    flip_time_ms=None,
                )
                self._evaluated.add(key)
                written += 1
        return written

    def _direction_correct(self, direction: str, realized: float) -> bool:
        threshold = float(self.config.prediction.neutral_accuracy_threshold)
        if direction == "UP":
            return realized > threshold
        if direction == "DOWN":
            return realized < -threshold
        return abs(realized) <= threshold

    def _flip_time_ms(self, run_id: str, prediction: dict[str, Any]) -> int | None:
        direction = str(prediction["direction"])
        if direction == "NEUTRAL":
            return None
        origin = int(prediction["origin_ns"])
        target = int(prediction["target_ns"])
        base = Decimal(str(prediction["base_mid"]))
        expected_vol = max(1e-8, float(prediction["expected_volatility"]))
        threshold = expected_vol * 0.5
        ticks = self.db.get_ticks_between(run_id, origin, target, limit=5000)
        for tick in ticks:
            mid = Decimal(str(tick["mid"]))
            ret = float((mid - base) / base)
            if direction == "UP" and ret < -threshold:
                return int((int(tick["received_ts_ns"]) - origin) / 1_000_000)
            if direction == "DOWN" and ret > threshold:
                return int((int(tick["received_ts_ns"]) - origin) / 1_000_000)
        return None

    def _role_signal_metrics(self, run_id: str) -> dict[str, Any]:
        rows = self.db._rows(
            "SELECT role_id, verdict, COUNT(*) AS n FROM role_signal_evaluations WHERE run_id=? GROUP BY role_id, verdict",
            (run_id,),
        )
        metrics: dict[str, dict[str, int]] = {}
        for row in rows:
            role = str(row["role_id"])
            verdict = str(row["verdict"])
            count = int(row["n"])
            metrics.setdefault(role, {"YES": 0, "NO": 0, "UNVERIFIABLE": 0})
            if verdict in metrics[role]:
                metrics[role][verdict] += count
        result: dict[str, Any] = {}
        for role, counts in metrics.items():
            denom = counts["YES"] + counts["NO"]
            result[role] = {
                **counts,
                "total": counts["YES"] + counts["NO"] + counts["UNVERIFIABLE"],
                "accuracy": (counts["YES"] / denom) if denom else None,
            }
        return result

    def _latest_role_weights(self, run_id: str) -> dict[str, Any] | None:
        row = self.db.get_latest_role_weight(run_id)
        if not row:
            return None
        return {"version": row["version"], "weights": row["weights"], "applied_at_ns": row["applied_at_ns"]}

    # ------------------------------------------------------------------ #
    # Metrics
    # ------------------------------------------------------------------ #

    def metrics(self, run_id: str) -> dict[str, Any]:
        run = self.db.get_run(run_id) or {}
        sessions = self.db.get_sessions(run_id)
        session_counts = self.db.count_sessions(run_id)
        prediction_counts = self.db.count_predictions(run_id)
        eval_by_horizon = {
            int(row["horizon_s"]): {
                "n": int(row["n"]),
                "direction_accuracy": _f(row["accuracy"]),
                "mean_abs_return_error": _f(row["mean_abs_error"]),
                "mean_range_error": _f(row["mean_range_error"]),
                "mean_realized_return": _f(row["mean_realized_return"]),
            }
            for row in self.db.aggregate_eval_metrics(run_id)
        }
        agent_metrics: dict[str, dict[str, Any]] = defaultdict(dict)
        for row in self.db.agent_eval_metrics(run_id):
            agent_metrics[str(row["agent_id"])][str(row["horizon_s"])] = {
                "n": int(row["n"]),
                "direction_accuracy": _f(row["accuracy"]),
                "mean_abs_return_error": _f(row["mean_abs_error"]),
            }
        queue_waits = [float(s["queue_wait_ms"]) for s in sessions if s.get("queue_wait_ms") is not None]
        inference = [float(s["inference_ms"]) for s in sessions if s.get("inference_ms") is not None]
        llm_latencies = self.db.get_llm_latencies(run_id)
        agent_latencies = self.db.get_llm_latencies(run_id, purpose="agent")
        aggregator_latencies = self.db.get_llm_latencies(run_id, purpose="aggregator")
        systemone_latencies = self.db.get_systemone_latencies(run_id)

        llm_calls = self.db.get_llm_calls(run_id)
        by_purpose: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "calls": 0,
                "failed": 0,
                "parse_failed": 0,
                "latencies": [],
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cached_input_tokens": 0,
                "calls_with_usage": 0,
                "prompt_bytes": 0,
            }
        )
        for call in llm_calls:
            bucket = by_purpose[str(call.get("purpose") or "unknown")]
            bucket["calls"] += 1
            if int(call.get("success") or 0) != 1:
                bucket["failed"] += 1
            if str(call.get("parse_status") or "ok") != "ok":
                bucket["parse_failed"] += 1
            bucket["latencies"].append(float(call.get("latency_ms") or 0.0))
            bucket["prompt_bytes"] += int(call.get("prompt_bytes") or 0)
            usage = call.get("usage") or {}
            # Role paths through local System One record None ({}) when the
            # provider reports no usage block.
            if not any(int(v or 0) for v in (usage.get("prompt_tokens"), usage.get("completion_tokens"), usage.get("total_tokens"))):
                continue
            bucket["calls_with_usage"] += 1
            inp = int(usage.get("prompt_tokens") or 0)
            out = int(usage.get("completion_tokens") or 0)
            total = int(usage.get("total_tokens") or (inp + out))
            cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0) if isinstance(
                usage.get("prompt_tokens_details"), dict
            ) else 0
            bucket["input_tokens"] += inp
            bucket["output_tokens"] += out
            bucket["total_tokens"] += total
            bucket["cached_input_tokens"] += cached
        for purpose, bucket in by_purpose.items():
            lat = bucket.pop("latencies")
            bucket["latency_ms"] = {
                "p50": _pct(lat, 50),
                "p95": _pct(lat, 95),
                "p99": _pct(lat, 99),
            }
            bucket["cached_input_pct"] = (
                round(bucket["cached_input_tokens"] / bucket["input_tokens"] * 100.0, 2)
                if bucket["input_tokens"]
                else 0.0
            )
            bucket["usage_coverage_pct"] = round(bucket["calls_with_usage"] / bucket["calls"] * 100.0, 1) if bucket["calls"] else 0.0

        total_input = sum(b["input_tokens"] for b in by_purpose.values())
        total_output = sum(b["output_tokens"] for b in by_purpose.values())
        total_cached = sum(b["cached_input_tokens"] for b in by_purpose.values())
        calls_with_usage = sum(b["calls_with_usage"] for b in by_purpose.values())
        total_calls = sum(b["calls"] for b in by_purpose.values())
        total_failed = sum(b["failed"] for b in by_purpose.values())
        total_parse_failed = sum(b["parse_failed"] for b in by_purpose.values())
        predictions = self.db.get_aggregated_predictions(run_id, limit=100000)
        agreements = self.db.get_agreements(run_id)
        trades = self.db.get_trade_results(run_id)
        performance = self.db.get_performance(run_id, limit=1000000)
        decisions = self.db.decision_reason_counts(run_id)
        quality = self.db.count_data_quality(run_id)
        trade_metrics: dict[str, dict[str, Any]] = {}
        for strategy in ("A", "B", "C"):
            rows = [r for r in trades if r["strategy"] == strategy]
            nets = [float(r["net_pnl"]) for r in rows]
            gross = [float(r["gross_pnl"]) for r in rows]
            costs = [float(r["costs"]) for r in rows]
            wins = sum(1 for n in nets if n > 0)
            perf = [r for r in performance if r["strategy"] == strategy]
            max_dd = max((float(r["drawdown"]) for r in perf), default=0.0)
            trade_metrics[strategy] = {
                "trades": len(rows),
                "net_pnl_jpy": round(sum(nets), 4),
                "gross_pnl_jpy": round(sum(gross), 4),
                "costs_jpy": round(sum(costs), 4),
                "win_rate": round(wins / len(rows), 6) if rows else None,
                "avg_net_pnl_jpy": round(sum(nets) / len(nets), 4) if nets else None,
                "max_drawdown": round(max_dd, 8),
                "final_equity_jpy": _f(perf[-1]["equity"]) if perf else None,
            }
        agreement_values = [float(r["agreement"]) for r in agreements]
        effective_values = [float(r["effective_agents"]) for r in agreements]
        prediction_latencies = [float(r["latency_ms"]) for r in predictions if r.get("latency_ms") is not None]
        return {
            "run": {
                "id": run.get("id"),
                "name": run.get("name"),
                "variant": run.get("variant"),
                "status": run.get("status"),
                "started_at_ns": run.get("started_at_ns"),
                "stopped_at_ns": run.get("stopped_at_ns"),
                "config_hash": run.get("config_hash"),
                "market_provider": run.get("market_provider"),
                "symbol": run.get("symbol"),
            },
            "sessions": {
                "counts": session_counts,
                "queue_wait_ms": {
                    "p50": _pct(queue_waits, 50),
                    "p95": _pct(queue_waits, 95),
                    "p99": _pct(queue_waits, 99),
                    "max": max(queue_waits) if queue_waits else None,
                },
                "inference_ms": {
                    "p50": _pct(inference, 50),
                    "p95": _pct(inference, 95),
                    "p99": _pct(inference, 99),
                    "max": max(inference) if inference else None,
                },
            },
            "predictions": {
                "status_counts": prediction_counts,
                "aggregator_latency_ms": {
                    "p50": _pct(aggregator_latencies, 50),
                    "p95": _pct(aggregator_latencies, 95),
                    "p99": _pct(aggregator_latencies, 99),
                },
                "prediction_latency_ms": {
                    "p50": _pct(prediction_latencies, 50),
                    "p95": _pct(prediction_latencies, 95),
                    "p99": _pct(prediction_latencies, 99),
                },
                "eval_by_horizon": eval_by_horizon,
                "agents": dict(agent_metrics),
            },
            "llm": {
                "calls": len(llm_latencies),
                "agent_calls": len(agent_latencies),
                "agent_latency_ms": {
                    "p50": _pct(agent_latencies, 50),
                    "p95": _pct(agent_latencies, 95),
                    "p99": _pct(agent_latencies, 99),
                },
                "by_purpose": dict(by_purpose),
                "total_input_tokens": total_input,
                "total_output_tokens": total_output,
                "total_tokens": total_input + total_output,
                "cached_input_tokens": total_cached,
                "cached_input_pct": round(total_cached / total_input * 100.0, 2) if total_input else 0.0,
                "calls_with_usage": calls_with_usage,
                "usage_coverage_pct": round(calls_with_usage / total_calls * 100.0, 1) if total_calls else 0.0,
                "failed_calls": total_failed,
                "parse_failed_calls": total_parse_failed,
            },
            "agreement": {
                "mean": round(sum(agreement_values) / len(agreement_values), 6)
                if agreement_values
                else None,
                "effective_agents_mean": round(sum(effective_values) / len(effective_values), 4)
                if effective_values
                else None,
                "samples": len(agreement_values),
            },
            "systemone": {
                "calls": len(systemone_latencies),
                "latency_ms": {
                    "p50": _pct(systemone_latencies, 50),
                    "p95": _pct(systemone_latencies, 95),
                    "p99": _pct(systemone_latencies, 99),
                },
            },
            "roles": {
                "signal_evaluations": self._role_signal_metrics(run_id),
                "latest_weights": self._latest_role_weights(run_id),
            },
            "trading": trade_metrics,
            "decisions": decisions,
            "data_quality": quality,
            "accounts": self.db.get_accounts(run_id),
        }

    # ------------------------------------------------------------------ #
    # Exports
    # ------------------------------------------------------------------ #

    def export_predictions(self, run_id: str, path: str | Path, fmt: str = "jsonl") -> Path:
        rows = self.db.get_aggregated_predictions(run_id, limit=1000000)
        return _write_rows(rows, Path(path), fmt)

    def export_trades(self, run_id: str, path: str | Path, fmt: str = "csv") -> Path:
        return _write_rows(self.db.get_trade_results(run_id), Path(path), fmt)

    def export_decisions(self, run_id: str, path: str | Path, fmt: str = "jsonl") -> Path:
        return _write_rows(self.db.get_decision_logs(run_id, limit=1000000), Path(path), fmt)

    def export_evaluations(self, run_id: str, path: str | Path, fmt: str = "csv") -> Path:
        return _write_rows(self.db.get_evaluations(run_id), Path(path), fmt)


def _write_rows(rows: list[dict[str, Any]], path: Path, fmt: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "jsonl":
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    elif fmt == "json":
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    else:
        if not rows:
            path.write_text("", encoding="utf-8")
            return path
        fields = list(rows[0].keys())
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k) for k in fields})
    return path


__all__ = ["EVAL_HORIZONS_S", "Evaluator"]
