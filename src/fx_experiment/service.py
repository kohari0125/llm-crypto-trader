from __future__ import annotations

import asyncio
import logging
import os
import resource
import signal
import sys
import time

# Hard wall-clock budgets for the *optional* LLM work done during shutdown.
# The mandatory final phase (heartbeat + STOPPED status + db close) always
# runs; a slow/hung local model during post-evaluation must not indefinitely
# delay an operator-initiated stop.
SHUTDOWN_POST_EVAL_BUDGET_S = 10.0
SHUTDOWN_AUDIT_BUDGET_S = 5.0
from collections import deque
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from . import __version__
from .broker import PaperBroker
from .clock import SYSTEM_CLOCK, Clock, next_boundary_ns
from .config import ExperimentConfig, canonical_json, sha256_text
from .decision import DecisionEngine, PredictionContext, SystemOneWorker
from .audit import AuditService, WeightManager
from .evaluation import Evaluator
from .post_evaluation import PostEvaluationService
from .indicators import CandleBuilder, build_snapshot
from .llm import ChatClient, make_chat_client, make_llm_attempt_recorder
from .market import MarketAdapter, make_market_adapter
from .models import Candle, Quote, now_ns
from .prediction import PredictionPipeline
from .role_pipeline import RolePipeline
from .prompts import PromptRegistry
from .storage import Database, new_id
from .systemone import make_systemone_client


def quote_from_tick(row: dict[str, Any]) -> Quote:
    return Quote(
        symbol=str(row["symbol"]),
        bid=Decimal(str(row["bid"])),
        ask=Decimal(str(row["ask"])),
        market_ts_ns=int(row["market_ts_ns"]),
        received_ts_ns=int(row["received_ts_ns"]),
        status=str(row.get("status") or "OPEN"),
        source=str(row.get("source") or "db"),
        tick_id=int(row["id"]) if row.get("id") is not None else None,
        is_valid=bool(row.get("is_valid", 1)),
        anomaly_reason=row.get("anomaly_reason"),
        volume=float(row["volume"]) if row.get("volume") is not None else None,
    )


class ExperimentService:
    """Coordinates market ingestion, prediction sessions, decisions, and accounting."""

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        run_id: str | None = None,
        duration_s: float | None = None,
        clock: Clock = SYSTEM_CLOCK,
    ) -> None:
        self.config = config
        self.clock = clock
        self.run_id = run_id or new_id("run")
        self.duration_s = duration_s if duration_s is not None else config.run.duration_s
        self.db = Database(config.db_path())
        self.registry = PromptRegistry.load(config)
        self.chat_client: ChatClient = make_chat_client(
            config.llm,
            seed=config.run.seed,
            recorder=make_llm_attempt_recorder(self.db, self.run_id),
        )
        self.systemone_client = make_systemone_client(config.decision, seed=config.run.seed)
        self.market: MarketAdapter = make_market_adapter(config)
        self.broker = PaperBroker(config, self.db, self.run_id)
        self.evaluator = Evaluator(self.db, config)
        self.post_evaluator = PostEvaluationService(self.db, config, self.chat_client, clock)
        self.weight_manager = WeightManager(self.db, config)
        self.audit_service = AuditService(self.db, config, self.chat_client, self.weight_manager)
        if getattr(config.prediction, "pipeline_mode", "legacy") == "refreshed":
            self.pipeline = RolePipeline(
                config=config,
                db=self.db,
                run_id=self.run_id,
                registry=self.registry,
                chat_client=self.chat_client,
                systemone_client=self.systemone_client,
                clock=clock,
            )
        else:
            self.pipeline = PredictionPipeline(
                config=config,
                db=self.db,
                run_id=self.run_id,
                registry=self.registry,
                chat_client=self.chat_client,
                clock=clock,
            )
        self.systemone_worker = SystemOneWorker(
            client=self.systemone_client,
            db=self.db,
            run_id=self.run_id,
            questions=self.registry.decision_questions["questions"],
            questions_sha256=self.registry.hashes["decision_questions"],
        )
        self.decision_engine = DecisionEngine(
            config=config,
            db=self.db,
            run_id=self.run_id,
            broker=self.broker,
            systemone_worker=self.systemone_worker,
            questions_hash=self.registry.hashes["decision_questions"],
        )
        self._quote_lock = asyncio.Lock()
        self._recent_ticks: deque[dict[str, Any]] = deque()
        self._last_valid_quote: Quote | None = None
        self._last_valid_tick_id: int | None = None
        self._last_tick_received_ns: int | None = None
        self._candle_builder = CandleBuilder(config.market.symbol, config.time.candle_interval_s)
        self._stop_event = asyncio.Event()
        self._stop_reason = "stopped"
        self._user_stop_count = 0
        self._market_status = "UNKNOWN"
        self._market_closed = False
        self._stale_reported = False
        self._decision_jitter_ms: float | None = None
        self._prepared = False
        self._logger = self._configure_logging()

    # ------------------------------------------------------------------ #
    # Setup / logging
    # ------------------------------------------------------------------ #

    def _configure_logging(self) -> logging.Logger:
        logger = logging.getLogger("fx_experiment.service")
        logger.setLevel(getattr(logging, self.config.logging.level.upper(), logging.INFO))
        logger.propagate = False
        if not logger.handlers:
            log_path = self.config.log_dir_path() / f"{self.config.run.name}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(log_path, encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logger.addHandler(handler)
        return logger

    def _log(self, level: str, message: str, **details: Any) -> None:
        getattr(self._logger, level.lower(), self._logger.info)(
            message + (" " + canonical_json(details) if details else "")
        )

    async def prepare(self) -> None:
        self.db.create_run(self.run_id, self.config, __version__)
        self.registry.persist(self.db, self.run_id)
        self.db.save_event(
            self.run_id,
            "INFO",
            "run",
            "experiment starting",
            {
                "name": self.config.run.name,
                "variant": self.config.run.variant,
                "config_hash": self.config.config_hash(),
                "market_provider": self.config.market.provider,
                "llm_provider": self.config.llm.provider,
                "decision_provider": self.config.decision.provider,
            },
        )
        self.market.on_quote = self._on_quote
        self.market.on_event = self._on_event
        await self.market.connect()
        await self.market.subscribe(self.config.market.symbol)
        await self._bootstrap_history()
        await self.pipeline.start()
        await self.systemone_worker.start()
        self._prepared = True
        quote = self._last_valid_quote
        if quote:
            self.broker.mark(quote, self.clock.now_ns())

    async def _bootstrap_history(self) -> None:
        try:
            limit = max(
                self.config.time.warmup_bars + 10,
                self.config.time.lookback_candles + 10,
            )
            candles = await self.market.get_historical_data(
                self.config.market.symbol,
                self.config.time.candle_interval_s,
                limit,
            )
            for candle in candles:
                self.db.upsert_candle(self.run_id, candle)
            count = len(
                self.db.get_candles(
                    self.run_id,
                    self.config.market.symbol,
                    self.config.time.candle_interval_s,
                    limit=limit,
                )
            )
            self.db.save_event(
                self.run_id,
                "INFO",
                "market",
                "historical candles bootstrapped",
                {"count": count, "source": self.config.market.provider},
            )
        except Exception as exc:
            self.db.save_event(
                self.run_id,
                "WARNING",
                "market",
                "historical bootstrap failed",
                {"error": f"{type(exc).__name__}: {exc}"},
            )
            self._log("warning", "historical bootstrap failed", error=str(exc))

    # ------------------------------------------------------------------ #
    # Market data
    # ------------------------------------------------------------------ #

    async def _on_event(self, kind: str, details: dict[str, Any]) -> None:
        level = "ERROR" if kind in {"error", "parse_error"} else "INFO"
        self.db.save_event(self.run_id, level, "market", kind, details)

    def _validate_quote(self, quote: Quote) -> Quote:
        reasons: list[str] = []
        if quote.bid <= 0 or quote.ask <= 0:
            reasons.append("non_positive_price")
        if quote.ask < quote.bid:
            reasons.append("crossed_quote")
        if quote.ask == quote.bid:
            reasons.append("zero_spread")
        if quote.market_ts_ns <= 0:
            reasons.append("missing_market_timestamp")
        future_tolerance_ns = (
            self.config.market.timestamp_future_tolerance_ms * 1_000_000
        )
        if quote.market_ts_ns > quote.received_ts_ns + future_tolerance_ns:
            reasons.append("future_timestamp")
        previous = self._last_valid_quote
        if previous is not None:
            jump_pips = abs(float(quote.mid - previous.mid)) / float(self.config.market.pip_size)
            if jump_pips > self.config.market.max_jump_pips:
                reasons.append(f"price_jump_{jump_pips:.1f}pips")
        if str(quote.status).upper() not in {"OPEN", "CLOSE", "CLOSED", "PREOPEN"}:
            reasons.append(f"unexpected_status_{quote.status}")
        return Quote(
            symbol=quote.symbol,
            bid=quote.bid,
            ask=quote.ask,
            market_ts_ns=quote.market_ts_ns,
            received_ts_ns=quote.received_ts_ns,
            status=quote.status,
            source=quote.source,
            tick_id=quote.tick_id,
            is_valid=not reasons,
            anomaly_reason=";".join(reasons) if reasons else None,
            volume=quote.volume,
        )

    async def _on_quote(self, quote: Quote) -> None:
        async with self._quote_lock:
            checked = self._validate_quote(quote)
            tick_id = self.db.insert_tick(self.run_id, checked, self.market.connection_id)
            checked = checked.with_tick_id(tick_id)
            self._last_tick_received_ns = checked.received_ts_ns
            if not checked.is_valid:
                self.db.save_quality_event(
                    self.run_id,
                    "invalid_quote",
                    {
                        "reason": checked.anomaly_reason,
                        "bid": str(checked.bid),
                        "ask": str(checked.ask),
                        "market_ts_ns": checked.market_ts_ns,
                        "received_ts_ns": checked.received_ts_ns,
                        "source": checked.source,
                    },
                    tick_id,
                )
                return
            self._last_valid_quote = checked
            self._last_valid_tick_id = tick_id
            self._market_status = checked.status
            self._recent_ticks.append(
                {
                    "id": tick_id,
                    "bid": str(checked.bid),
                    "ask": str(checked.ask),
                    "mid": str(checked.mid),
                    "received_ts_ns": checked.received_ts_ns,
                    "market_ts_ns": checked.market_ts_ns,
                    "volume": checked.volume,
                }
            )
            cutoff = checked.received_ts_ns - 300 * 1_000_000_000
            while self._recent_ticks and int(self._recent_ticks[0]["received_ts_ns"]) < cutoff:
                self._recent_ticks.popleft()
            finished = self._candle_builder.on_quote(checked)
            if finished is not None:
                self.db.upsert_candle(self.run_id, finished)
            partial = self._candle_builder.partial
            if partial is not None:
                self.db.upsert_candle(self.run_id, partial)

    def _flush_candles(self, at_ns: int) -> Candle | None:
        finished = self._candle_builder.flush(at_ns)
        if finished is not None:
            self.db.upsert_candle(self.run_id, finished)
        return finished

    def _capture_snapshot(self, origin_ns: int, target_ns: int) -> dict[str, Any] | None:
        row = self.db.get_tick_at_or_before(self.run_id, origin_ns)
        if not row:
            self.db.save_event(
                self.run_id,
                "WARNING",
                "prediction",
                "no quote available at prediction origin",
                {"origin_ns": origin_ns},
            )
            return None
        quote = quote_from_tick(row)
        quote_age_ms = max(0.0, (origin_ns - quote.received_ts_ns) / 1_000_000)
        if quote_age_ms > self.config.market.stale_quote_ms:
            self.db.save_quality_event(
                self.run_id,
                "stale_quote_at_origin",
                {"origin_ns": origin_ns, "quote_age_ms": quote_age_ms},
                quote.tick_id,
            )
            return None
        candles = self.db.get_candles(
            self.run_id,
            self.config.market.symbol,
            self.config.time.candle_interval_s,
            before_ns=origin_ns,
            limit=self.config.time.lookback_candles,
        )
        required = min(
            self.config.time.warmup_bars,
            self.config.time.lookback_candles,
        )
        if len(candles) < required:
            self.db.save_event(
                self.run_id,
                "WARNING",
                "prediction",
                "insufficient warmup candles at prediction origin",
                {"origin_ns": origin_ns, "candles": len(candles), "required": required},
            )
            return None
        ticks = self.db.get_ticks_between(
            self.run_id,
            origin_ns - 120 * 1_000_000_000,
            origin_ns,
            limit=10000,
        )
        captured_at_ns = self.clock.now_ns()
        return build_snapshot(
            quote=quote,
            candles=candles,
            ticks=ticks,
            origin_ns=origin_ns,
            target_ns=target_ns,
            captured_at_ns=captured_at_ns,
            pip_size=float(self.config.market.pip_size),
            lookback_candles=self.config.time.lookback_candles,
            warmup_bars=self.config.time.warmup_bars,
            market_status=self._market_status,
        )

    # ------------------------------------------------------------------ #
    # Loops
    # ------------------------------------------------------------------ #

    async def _scheduler_loop(self) -> None:
        interval_s = self.config.time.prediction_interval_s
        horizon_ns = int(self.config.time.prediction_horizon_s * 1_000_000_000)
        grace_ns = self.config.time.scheduler_grace_ms * 1_000_000
        next_origin = next_boundary_ns(self.clock.now_ns(), interval_s)
        while not self._stop_event.is_set():
            await self.clock.sleep_until_ns(next_origin + grace_ns)
            if self._stop_event.is_set():
                break
            self._flush_candles(next_origin)
            snapshot = self._capture_snapshot(next_origin, next_origin + horizon_ns)
            if snapshot is not None:
                session_id = self.pipeline.enqueue(
                    origin_ns=next_origin,
                    target_ns=next_origin + horizon_ns,
                    snapshot=snapshot,
                    captured_at_ns=int(snapshot["captured_at_ns"]),
                )
                self.db.save_event(
                    self.run_id,
                    "INFO",
                    "prediction",
                    "prediction session enqueued",
                    {
                        "session_id": session_id,
                        "origin_ns": next_origin,
                        "target_ns": next_origin + horizon_ns,
                        "queue_len": self.pipeline.queue.qsize(),
                    },
                )
            next_origin = next_boundary_ns(
                max(next_origin, self.clock.now_ns()), interval_s
            )

    def _active_prediction_row(self, at_ns: int) -> dict[str, Any] | None:
        return self.db.active_aggregated_prediction(self.run_id, at_ns) or self.db.latest_aggregated_prediction(
            self.run_id
        )

    async def _decision_loop(self) -> None:
        interval_s = self.config.time.decision_interval_ms / 1000.0
        next_tick = time.monotonic()
        last_tick = next_tick
        while not self._stop_event.is_set():
            now = self.clock.now_ns()
            # Keep status/audit state current. The decision gate re-checks
            # target_ns itself; this update cannot create a trade.
            self.db.expire_predictions(self.run_id, now)
            quote = self._last_valid_quote
            has_position = any(account.position for account in self.broker.accounts.values())
            row = self._active_prediction_row(now)
            if quote is not None and (row is not None or has_position):
                prediction = PredictionContext.from_row(row) if row is not None else None
                active = (
                    prediction is not None
                    and prediction.status == "ACTIVE"
                    and prediction.available_at_ns <= now < prediction.target_ns
                )
                if active and prediction is not None:
                    if (
                        self.config.decision.trading_enabled
                        or self.config.decision.systemone_measurement_mode
                    ):
                        state = self.decision_engine.build_systemone_state(
                            prediction=prediction,
                            quote=quote,
                            ticks=list(self._recent_ticks),
                            at_ns=now,
                            account=self.broker.accounts["C"],
                        )
                        self.systemone_worker.submit(
                            state=state,
                            prediction_id=prediction.id,
                            context_hash=sha256_text(canonical_json(state)),
                        )
                for strategy in ("A", "B", "C"):
                    try:
                        self.decision_engine.decide_and_execute(
                            strategy=strategy,
                            prediction=prediction,
                            quote=quote,
                            ticks=list(self._recent_ticks),
                            at_ns=now,
                            market_tick_id=quote.tick_id,
                        )
                    except Exception as exc:  # pragma: no cover - defensive
                        self.db.save_event(
                            self.run_id,
                            "ERROR",
                            "decision",
                            "decision loop error",
                            {"strategy": strategy, "error": f"{type(exc).__name__}: {exc}"},
                        )
                        self._log("error", "decision error", strategy=strategy, error=str(exc))
            current = time.monotonic()
            self._decision_jitter_ms = max(
                0.0, abs((current - last_tick) * 1000.0 - interval_s * 1000.0)
            )
            last_tick = current
            next_tick += interval_s
            sleep_s = max(0.0, next_tick - time.monotonic())
            if sleep_s > interval_s * 2:
                next_tick = time.monotonic()
                sleep_s = interval_s
            await asyncio.sleep(sleep_s)

    async def _snapshot_loop(self) -> None:
        interval = max(1.0, float(self.config.trading.performance_snapshot_interval_s))
        while not self._stop_event.is_set():
            await asyncio.sleep(interval)
            if self._stop_event.is_set():
                break
            quote = self._last_valid_quote
            if quote is None:
                continue
            ts = self.clock.now_ns()
            try:
                self.broker.mark(quote, ts)
                self.broker.performance_snapshot(quote, ts)
                last_age_ms = (
                    max(0.0, (ts - quote.received_ts_ns) / 1_000_000)
                    if quote is not None
                    else None
                )
                self.db.save_system_snapshot(
                    run_id=self.run_id,
                    ts_ns=ts,
                    ws_state=self.market.connection_state,
                    last_tick_age_ms=last_age_ms,
                    queue_len=self.pipeline.queue.qsize(),
                    inflight_sessions=self.pipeline.stats.inflight,
                    sessions_completed=self.pipeline.stats.completed,
                    sessions_expired=self.pipeline.stats.expired,
                    systemone_latency_ms=self.systemone_worker.p95_ms,
                    decision_jitter_ms=self._decision_jitter_ms,
                    memory_mb=self._memory_mb(),
                    details={
                        "systemone_p50_ms": self.systemone_worker.p50_ms,
                        "systemone_p99_ms": self.systemone_worker.p99_ms,
                        "systemone_errors": self.systemone_worker.errors,
                        "systemone_timeouts": self.systemone_worker.timeouts,
                        "pipeline_failed": self.pipeline.stats.failed,
                        "queue_waits": self.pipeline.stats.queued,
                    },
                )
            except Exception as exc:  # pragma: no cover - defensive
                self._log("error", "snapshot loop error", error=str(exc))

    async def _heartbeat_loop(self) -> None:
        while not self._stop_event.is_set():
            self.db.heartbeat(self.run_id)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                continue

    async def _stale_monitor_loop(self) -> None:
        while not self._stop_event.is_set():
            await asyncio.sleep(1.0)
            quote = self._last_valid_quote
            if quote is None:
                continue
            age_ms = max(0.0, (self.clock.now_ns() - quote.received_ts_ns) / 1_000_000)
            if age_ms > self.config.market.stale_quote_ms:
                if not self._stale_reported:
                    self._stale_reported = True
                    self.db.save_quality_event(
                        self.run_id,
                        "stale_quote",
                        {"age_ms": age_ms, "threshold_ms": self.config.market.stale_quote_ms},
                        quote.tick_id,
                    )
                    self.db.save_event(
                        self.run_id,
                        "WARNING",
                        "market",
                        "quote feed became stale",
                        {"age_ms": age_ms},
                    )
            else:
                if self._stale_reported:
                    self.db.save_event(
                        self.run_id,
                        "INFO",
                        "market",
                        "quote feed recovered",
                        {"age_ms": age_ms},
                    )
                self._stale_reported = False

    async def _market_status_loop(self) -> None:
        interval = max(1.0, float(self.config.market.status_poll_s))
        while not self._stop_event.is_set():
            try:
                status = await self.market.get_market_status(self.config.market.symbol)
                self._market_status = status
                closed = status.upper() != "OPEN"
                if closed and not self._market_closed:
                    self._market_closed = True
                    self.db.save_event(
                        self.run_id,
                        "WARNING",
                        "market",
                        "market not open",
                        {"status": status},
                    )
                    if (
                        self.config.trading.force_flat_on_market_close
                        and self._last_valid_quote is not None
                    ):
                        self.broker.force_flat_all(
                            self._last_valid_quote,
                            "MARKET_CLOSE",
                            self.clock.now_ns(),
                        )
                elif not closed and self._market_closed:
                    self._market_closed = False
                    self.db.save_event(
                        self.run_id, "INFO", "market", "market reopened", {"status": status}
                    )
            except Exception as exc:
                self.db.save_quality_event(
                    self.run_id,
                    "market_status_error",
                    {"error": f"{type(exc).__name__}: {exc}"},
                )
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue

    POST_EVAL_INTERVAL_S = 300.0

    async def _post_evaluation_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.post_evaluator.evaluate_run(self.run_id)
            except asyncio.TimeoutError as exc:  # noqa: UP041
                self._log("warning", "post-evaluation pass timed out", error=str(exc))
            except Exception as exc:  # pragma: no cover - defensive
                self._log("error", "post-evaluation error", error=str(exc))
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.POST_EVAL_INTERVAL_S)
            except asyncio.TimeoutError:
                continue

    async def _evaluation_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.evaluator.evaluate_run(self.run_id)
            except Exception as exc:  # pragma: no cover - defensive
                self._log("error", "evaluation error", error=str(exc))
            try:
                await self.post_evaluator.evaluate_run(self.run_id)
            except Exception as exc:  # pragma: no cover - defensive
                self._log("error", "post evaluation error", error=str(exc))
            try:
                await self.audit_service.maybe_audit(self.run_id)
            except Exception as exc:  # pragma: no cover - defensive
                self._log("error", "audit error", error=str(exc))
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                continue

    @staticmethod
    def _memory_mb() -> float | None:
        try:
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        except Exception:  # pragma: no cover
            return None

    # ------------------------------------------------------------------ #
    # Run lifecycle
    # ------------------------------------------------------------------ #

    def stop_requested(self) -> bool:
        """True once any stop (SIGINT/SIGTERM/duration/error) has been requested."""
        return self._stop_event.is_set()

    @property
    def stop_reason(self) -> str:
        return self._stop_reason

    def request_stop(self, reason: str = "stop_requested") -> None:
        # Only the two interactive signal reasons count toward the "second
        # Ctrl+C forces exit" behaviour; internal reasons (duration_elapsed,
        # background_loop_error, ...) never escalate to a hard exit.
        interactive = reason in {"sigint", "sigterm"}
        if interactive:
            self._user_stop_count += 1
            self._stop_reason = reason
            self._stop_event.set()
            if self._user_stop_count == 1:
                print(
                    f"interrupt received ({reason}) — shutting down (draining, then "
                    f"post-evaluating; max {SHUTDOWN_POST_EVAL_BUDGET_S:.0f}s of LLM work). "
                    "Press Ctrl+C again to force exit.",
                    file=sys.stderr,
                    flush=True,
                )
                try:
                    self.db.save_event(self.run_id, "WARNING", "run", "interrupt received", {"reason": reason})
                except Exception:
                    pass
                return
            # Second (or later) interactive interrupt: best-effort synchronous
            # status save, then hard exit. The graceful path already failed to
            # convince the operator that progress is ongoing.
            print(
                f"second interrupt ({reason}) — forcing exit",
                file=sys.stderr,
                flush=True,
            )
            try:
                self.db.update_run_status(self.run_id, "STOPPED", f"{reason}_forced")
                self.db.save_event(self.run_id, "WARNING", "run", "forced exit", {"reason": reason})
                self.db.close()
            except Exception:
                pass
            os._exit(128 + (signal.SIGINT if reason == "sigint" else signal.SIGTERM))
        else:
            self._stop_reason = reason
            self._stop_event.set()

    async def run(self) -> None:
        await self.prepare()
        loops = [
            asyncio.create_task(self._scheduler_loop(), name="scheduler-loop"),
            asyncio.create_task(self._decision_loop(), name="decision-loop"),
            asyncio.create_task(self._snapshot_loop(), name="snapshot-loop"),
            asyncio.create_task(self._heartbeat_loop(), name="heartbeat-loop"),
            asyncio.create_task(self._stale_monitor_loop(), name="stale-monitor-loop"),
            asyncio.create_task(self._market_status_loop(), name="market-status-loop"),
            asyncio.create_task(self._evaluation_loop(), name="evaluation-loop"),
            asyncio.create_task(self._post_evaluation_loop(), name="post-evaluation-loop"),
        ]
        stop_task = asyncio.create_task(self._stop_event.wait(), name="stop-wait")
        deadline = (
            asyncio.get_running_loop().time() + max(0.0, self.duration_s)
            if self.duration_s is not None
            else None
        )
        try:
            while not self._stop_event.is_set():
                remaining = (
                    max(0.0, deadline - asyncio.get_running_loop().time())
                    if deadline is not None
                    else None
                )
                if remaining is not None and remaining <= 0:
                    self.request_stop("duration_elapsed")
                    break
                done, _ = await asyncio.wait(
                    [stop_task, *loops],
                    timeout=remaining,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if stop_task in done:
                    break
                if not done:
                    if deadline is not None:
                        self.request_stop("duration_elapsed")
                    break
                for task in done:
                    exc = None
                    if not task.cancelled():
                        try:
                            exc = task.exception()
                        except asyncio.CancelledError:
                            exc = None
                    if exc is not None:
                        self.db.save_event(
                            self.run_id,
                            "ERROR",
                            "run",
                            "background loop failed",
                            {"task": task.get_name(), "error": repr(exc)},
                        )
                        self._log("error", "background loop failed", task=task.get_name(), error=repr(exc))
                        self.request_stop("background_loop_error")
                        break
                # A loop should not return on its own. Replace it so a transient
                # normal return cannot silently disable an experiment component.
                for index, task in enumerate(loops):
                    if task in done and task.get_name() != "stop-wait":
                        loops[index] = self._restart_loop(task.get_name())
        finally:
            await self._shutdown(loops, stop_task)

    def _restart_loop(self, name: str) -> asyncio.Task[Any]:
        factories = {
            "scheduler-loop": self._scheduler_loop,
            "decision-loop": self._decision_loop,
            "snapshot-loop": self._snapshot_loop,
            "heartbeat-loop": self._heartbeat_loop,
            "stale-monitor-loop": self._stale_monitor_loop,
            "market-status-loop": self._market_status_loop,
            "evaluation-loop": self._evaluation_loop,
            "post-evaluation-loop": self._post_evaluation_loop,
        }
        factory = factories.get(name, self._heartbeat_loop)
        return asyncio.create_task(factory(), name=name)

    async def _shutdown(
        self, loops: list[asyncio.Task[Any]], stop_task: asyncio.Task[Any]
    ) -> None:
        print(f"shutting down ({self._stop_reason})…", file=sys.stderr, flush=True)
        self._stop_event.set()
        for task in loops:
            task.cancel()
        for task in loops:
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        try:
            await self.pipeline.stop(drain=True, timeout_s=10.0)
        except Exception:
            pass
        quote = self._last_valid_quote
        if quote is not None and self.config.trading.close_positions_on_stop:
            try:
                orders = self.broker.force_flat_all(quote, "STOP", self.clock.now_ns())
                if orders:
                    self.db.save_event(
                        self.run_id,
                        "INFO",
                        "trading",
                        "positions closed on stop",
                        {"orders": len(orders)},
                    )
            except Exception as exc:
                self._log("error", "failed to flatten on stop", error=str(exc))
        if quote is not None:
            try:
                self.broker.mark(quote, self.clock.now_ns())
                self.broker.performance_snapshot(quote, self.clock.now_ns())
            except Exception:
                pass
        try:
            self.evaluator.evaluate_run(self.run_id)
        except Exception:
            pass
        # Optional LLM work at stop time is budget-capped: a slow/hung local
        # model must not delay the operator's stop. On timeout the run is
        # still marked STOPPED below, with the skip logged.
        print(f"post-evaluating predictions (max {SHUTDOWN_POST_EVAL_BUDGET_S:.0f}s)…", file=sys.stderr, flush=True)
        try:
            await asyncio.wait_for(self.post_evaluator.evaluate_run(self.run_id), timeout=SHUTDOWN_POST_EVAL_BUDGET_S)
        except TimeoutError:  # noqa: UP041 - asyncio raises builtin TimeoutError
            self._log("warning", "post-evaluation skipped (shutdown budget exhausted)")
            try:
                self.db.save_event(self.run_id, "WARNING", "run", "post-evaluation skipped (shutdown budget)", {})
            except Exception:
                pass
        except Exception:
            pass
        try:
            await asyncio.wait_for(self.audit_service.maybe_audit(self.run_id), timeout=SHUTDOWN_AUDIT_BUDGET_S)
        except TimeoutError:  # noqa: UP041
            self._log("warning", "weight audit skipped (shutdown budget exhausted)")
        except Exception:
            pass
        await self.systemone_worker.stop()
        await self.chat_client.close()
        try:
            await self.market.disconnect()
        except Exception:
            pass
        self.db.heartbeat(self.run_id)
        final_status = "COMPLETED" if self._stop_reason == "duration_elapsed" else "STOPPED"
        if self._stop_reason == "background_loop_error":
            final_status = "FAILED"
        self.db.update_run_status(self.run_id, final_status, self._stop_reason)
        self.db.save_event(
            self.run_id,
            "INFO",
            "run",
            "experiment stopped",
            {"status": final_status, "reason": self._stop_reason},
        )
        stop_task.cancel()
        self.db.close()

    def status(self) -> dict[str, Any]:
        run = self.db.get_run(self.run_id) or {}
        latest = self.db.latest_aggregated_prediction(self.run_id)
        quote = self._last_valid_quote
        return {
            "run": run,
            "run_id": self.run_id,
            "queue_len": self.pipeline.queue.qsize(),
            "inflight": self.pipeline.stats.inflight,
            "sessions_completed": self.pipeline.stats.completed,
            "sessions_expired": self.pipeline.stats.expired,
            "sessions_failed": self.pipeline.stats.failed,
            "last_tick_age_ms": (
                max(0.0, (self.clock.now_ns() - quote.received_ts_ns) / 1_000_000)
                if quote
                else None
            ),
            "last_quote": (
                {
                    "bid": str(quote.bid),
                    "ask": str(quote.ask),
                    "source": quote.source,
                }
                if quote
                else None
            ),
            "ws_state": self.market.connection_state,
            "latest_prediction": latest,
            "accounts": self.db.get_accounts(self.run_id),
        }


def utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


__all__ = ["ExperimentService", "quote_from_tick", "utc_now_iso"]
