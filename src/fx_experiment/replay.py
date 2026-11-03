from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from . import __version__
from .broker import PaperBroker
from .config import ExperimentConfig
from .decision import DecisionEngine, PredictionContext
from .evaluation import Evaluator
from .models import Direction, PredictionStatus, Quote, SystemOneAnswer, TargetPosition, now_ns
from .storage import Database, new_id


@dataclass(slots=True)
class ReplaySystemOne:
    """Latest recorded System One answer for the current replay timestamp."""

    answers: dict[str, SystemOneAnswer]
    current_prediction_id: str | None = None

    def latest(self, prediction_id: str) -> SystemOneAnswer | None:
        if prediction_id != self.current_prediction_id:
            return None
        return self.answers.get(prediction_id)

    def latest_age_ms(self, at_ns: int | None = None) -> float | None:
        answer = self.answers.get(self.current_prediction_id or "")
        if answer is None:
            return None
        return max(0.0, ((at_ns or now_ns()) - answer.created_at_ns) / 1_000_000)


def _quote_from_tick(row: dict[str, Any]) -> Quote:
    return Quote(
        symbol=str(row["symbol"]),
        bid=Decimal(str(row["bid"])),
        ask=Decimal(str(row["ask"])),
        market_ts_ns=int(row["market_ts_ns"]),
        received_ts_ns=int(row["received_ts_ns"]),
        status=str(row.get("status") or "OPEN"),
        source=str(row.get("source") or "replay"),
        tick_id=int(row["id"]) if row.get("id") is not None else None,
        is_valid=bool(row.get("is_valid", 1)),
        anomaly_reason=row.get("anomaly_reason"),
        volume=float(row["volume"]) if row.get("volume") is not None else None,
    )


class ReplayEngine:
    """Deterministic decision/trade replay from recorded predictions and ticks.

    LLM inference is not repeated. Replaying inference would be a new experiment
    because sampling is nondeterministic. Strategy C uses the recorded System One
    answers with either their recorded delivery offsets or zero latency.
    """

    def __init__(self, config: ExperimentConfig, db: Database, source_run_id: str) -> None:
        self.config = config
        self.db = db
        self.source_run_id = source_run_id

    def _predictions(self, latency_mode: str) -> list[dict[str, Any]]:
        rows = list(reversed(self.db.get_aggregated_predictions(self.source_run_id, limit=1000000)))
        result: list[dict[str, Any]] = []
        for row in rows:
            status = str(row.get("status"))
            if status == PredictionStatus.FAILED.value:
                continue
            item = dict(row)
            if latency_mode == "zero":
                item["available_at_ns"] = int(row["origin_ns"])
                item["status"] = PredictionStatus.ACTIVE.value
            else:
                if int(row["available_at_ns"]) >= int(row["target_ns"]):
                    item["status"] = PredictionStatus.EXPIRED.value
            result.append(item)
        return result

    def _systemone_answers(
        self, latency_mode: str, predictions: list[dict[str, Any]]
    ) -> dict[str, list[tuple[int, SystemOneAnswer]]]:
        by_prediction: dict[str, list[tuple[int, SystemOneAnswer]]] = {}
        pred_origins = {str(p["id"]): int(p["origin_ns"]) for p in predictions}
        for row in self.db.get_systemone_calls(self.source_run_id):
            pred_id = row.get("prediction_id")
            if not pred_id:
                continue
            raw = {}
            try:
                raw = json.loads(row["raw_response"] or "{}")
            except json.JSONDecodeError:
                raw = {}
            choice_probs = {}
            validity_probs = {}
            try:
                answers = raw.get("answers") or {}
                choice_probs = {
                    str(k): float(v)
                    for k, v in ((answers.get("target_position") or {}).get("probabilities") or {}).items()
                }
                validity_probs = {
                    str(k): float(v)
                    for k, v in ((answers.get("prediction_validity") or {}).get("probabilities") or {}).items()
                }
            except (TypeError, ValueError):
                pass
            try:
                target = TargetPosition(str(row.get("target_position") or "FLAT").upper())
            except ValueError:
                target = TargetPosition.FLAT
            origin = pred_origins.get(str(pred_id), int(row["created_at_ns"]))
            offset = 0 if latency_mode == "zero" else max(
                0, int(row["created_at_ns"]) - origin
            )
            answer = SystemOneAnswer(
                target_position=target,
                validity_score=float(row.get("validity_score") or 0.0),
                execution_quality=float(row.get("execution_quality") or 0.0),
                choice_probabilities=choice_probs,
                choice_confidence=float(row.get("choice_confidence") or 0.0),
                validity_probabilities=validity_probs,
                created_at_ns=origin + offset,
                latency_ms=float(row.get("latency_ms") or 0.0),
                model=str(row.get("model") or ""),
                raw=raw,
                error=row.get("error"),
                prediction_id=str(pred_id),
                context_hash="",
            )
            by_prediction.setdefault(str(pred_id), []).append((origin + offset, answer))
        for values in by_prediction.values():
            values.sort(key=lambda item: item[0])
        return by_prediction

    def run(self, *, latency_mode: str = "recorded", max_ticks: int | None = None) -> str:
        started = now_ns()
        replay_id = new_id("replay")
        run_config = self.config.model_copy(
            update={
                "run": self.config.run.model_copy(
                    update={
                        "name": f"{self.config.run.name}-replay",
                        "variant": f"replay-{latency_mode}",
                        "notes": f"Replay of {self.source_run_id}",
                    }
                )
            }
        )
        # Reuse the recorded run start/stop to bound ticks.
        source_run = self.db.get_run(self.source_run_id)
        if not source_run:
            raise ValueError(f"source run not found: {self.source_run_id}")
        self.db.create_run(replay_id, run_config, __version__)
        from .prompts import PromptRegistry

        registry = PromptRegistry.load(run_config)
        registry.persist(self.db, replay_id)
        broker = PaperBroker(run_config, self.db, replay_id)
        predictions = self._predictions(latency_mode)
        answers_by_prediction = self._systemone_answers(latency_mode, predictions)
        replay_systemone = ReplaySystemOne(answers={})
        engine = DecisionEngine(
            config=run_config,
            db=self.db,
            run_id=replay_id,
            broker=broker,
            systemone_worker=replay_systemone,  # type: ignore[arg-type]
            questions_hash=registry.hashes["decision_questions"],
        )
        start_ns = int(source_run.get("started_at_ns") or started)
        end_ns = int(source_run.get("stopped_at_ns") or now_ns())
        ticks = self.db.get_ticks_between(self.source_run_id, start_ns, end_ns, limit=1000000)
        if max_ticks:
            ticks = ticks[:max_ticks]
        recent: list[dict[str, Any]] = []
        prediction_by_id = {str(p["id"]): p for p in predictions}
        prediction_ids_by_origin = sorted(predictions, key=lambda p: int(p["origin_ns"]))
        for tick in ticks:
            quote = _quote_from_tick(tick)
            at_ns = int(tick["received_ts_ns"])
            recent.append(
                {
                    "id": tick.get("id"),
                    "mid": str(tick["mid"]),
                    "bid": str(tick["bid"]),
                    "ask": str(tick["ask"]),
                    "received_ts_ns": at_ns,
                    "market_ts_ns": int(tick["market_ts_ns"]),
                }
            )
            cutoff = at_ns - 300 * 1_000_000_000
            recent = [r for r in recent if int(r["received_ts_ns"]) >= cutoff]
            active_row = None
            latest_row = None
            for p in prediction_ids_by_origin:
                if int(p["origin_ns"]) > at_ns:
                    break
                latest_row = p
                if int(p["available_at_ns"]) <= at_ns < int(p["target_ns"]):
                    active_row = p
            row = active_row or latest_row
            prediction = PredictionContext.from_row(row) if row is not None else None
            if prediction is not None:
                if active_row is None or at_ns >= prediction.target_ns:
                    prediction.status = PredictionStatus.EXPIRED.value
                else:
                    prediction.status = PredictionStatus.ACTIVE.value
                # Select the latest recorded answer that had arrived by this tick.
                if prediction.id in answers_by_prediction:
                    available = [
                        answer
                        for (answer_ts, answer) in answers_by_prediction[prediction.id]
                        if answer_ts <= at_ns
                    ]
                    if available:
                        replay_systemone.answers[prediction.id] = available[-1]
                    else:
                        replay_systemone.answers.pop(prediction.id, None)
                replay_systemone.current_prediction_id = prediction.id
            else:
                replay_systemone.answers.clear()
                replay_systemone.current_prediction_id = None
            has_position = any(a.position for a in broker.accounts.values())
            if prediction is not None or has_position:
                for strategy in ("A", "B", "C"):
                    engine.decide_and_execute(
                        strategy=strategy,
                        prediction=prediction,
                        quote=quote,
                        ticks=recent,
                        at_ns=at_ns,
                        market_tick_id=int(tick["id"]) if tick.get("id") is not None else None,
                    )
        if ticks:
            last_quote = _quote_from_tick(ticks[-1])
            at_ns = int(ticks[-1]["received_ts_ns"])
            broker.force_flat_all(last_quote, "REPLAY_END", at_ns)
            broker.mark(last_quote, at_ns)
            broker.performance_snapshot(last_quote, at_ns)
        completed = now_ns()
        result = {
            "replay_id": replay_id,
            "source_run_id": self.source_run_id,
            "latency_mode": latency_mode,
            "ticks": len(ticks),
            "predictions": len(predictions),
            "accounts": self.db.get_accounts(replay_id),
            "trades": self.db.get_trade_results(replay_id),
        }
        self.db.save_replay(
            replay_id,
            self.source_run_id,
            "decisions",
            latency_mode,
            started,
            "COMPLETED",
            result=result,
            completed_at_ns=completed,
        )
        self.db.update_run_status(replay_id, "COMPLETED", f"replay_{latency_mode}")
        return replay_id

    async def run_async(self, *, latency_mode: str = "recorded", max_ticks: int | None = None) -> str:
        return await asyncio.to_thread(self.run, latency_mode=latency_mode, max_ticks=max_ticks)


__all__ = ["ReplayEngine", "ReplaySystemOne"]
