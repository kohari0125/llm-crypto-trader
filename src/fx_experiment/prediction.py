from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from .clock import Clock, SYSTEM_CLOCK
from .config import ExperimentConfig
from .llm import AGENT_OUTPUT_SCHEMA, AGGREGATOR_OUTPUT_SCHEMA, ChatClient, ChatRequest
from .models import (
    AgentOutput,
    AggregatorOutput,
    Direction,
    LLMResponse,
    PredictionStatus,
    SessionStatus,
    now_ns,
)
from .prompts import PromptRegistry
from .storage import Database, new_id


@dataclass(slots=True)
class AgentRun:
    agent_id: str
    status: str
    output: AgentOutput | None
    raw_output: str
    latency_ms: float
    error: str | None
    llm_call_id: int | None
    prompt_sha256: str
    rendered_prompt: str | None
    started_at_ns: int
    completed_at_ns: int


@dataclass(slots=True)
class SessionResult:
    session_id: str
    prediction_id: str | None
    status: str
    origin_ns: int
    available_at_ns: int
    target_ns: int
    expired: bool
    successful_agents: int
    total_agents: int
    error: str | None = None


@dataclass(slots=True)
class SessionJob:
    session_id: str
    input_id: int
    origin_ns: int
    target_ns: int
    snapshot: dict[str, Any]
    enqueued_at_ns: int
    expired_at_enqueue: bool


@dataclass(slots=True)
class PipelineStats:
    enqueued: int = 0
    completed: int = 0
    expired: int = 0
    failed: int = 0
    queued: int = 0
    inflight: int = 0
    last_available_ns: int | None = None


class PredictionPipeline:
    """FIFO prediction sessions with parallel agents and deterministic aggregation."""

    def __init__(
        self,
        *,
        config: ExperimentConfig,
        db: Database,
        run_id: str,
        registry: PromptRegistry,
        chat_client: ChatClient,
        clock: Clock = SYSTEM_CLOCK,
    ) -> None:
        self.config = config
        self.db = db
        self.run_id = run_id
        self.registry = registry
        self.chat_client = chat_client
        self.clock = clock
        self.queue: asyncio.Queue[SessionJob | None] = asyncio.Queue()
        self._worker: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._semaphore = asyncio.Semaphore(max(1, config.llm.concurrency))
        self._last_origin_ns: int | None = None
        self.stats = PipelineStats()
        self._current_job: SessionJob | None = None

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    async def start(self) -> None:
        if self._worker is None or self._worker.done():
            self._stop.clear()
            self._worker = asyncio.create_task(self._run_worker(), name="prediction-session-worker")

    async def stop(self, *, drain: bool = False, timeout_s: float = 30.0) -> None:
        if drain:
            await self.wait_idle(timeout_s=timeout_s)
        self._stop.set()
        self.queue.put_nowait(None)
        if self._worker:
            self._worker.cancel()
            try:
                await self._worker
            except (asyncio.CancelledError, Exception):
                pass
            self._worker = None

    async def wait_idle(self, timeout_s: float = 30.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.queue.qsize() == 0 and self._current_job is None:
                return True
            await asyncio.sleep(0.05)
        return False

    # ------------------------------------------------------------------ #
    # Enqueue / worker
    # ------------------------------------------------------------------ #

    def enqueue(
        self,
        *,
        origin_ns: int,
        target_ns: int,
        snapshot: dict[str, Any],
        captured_at_ns: int,
    ) -> str | None:
        if self._last_origin_ns is not None and origin_ns <= self._last_origin_ns:
            return None
        snapshot_json = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        from .config import sha256_text

        sha = sha256_text(snapshot_json)
        input_id = self.db.create_prediction_input(
            self.run_id,
            origin_ns,
            target_ns,
            captured_at_ns,
            snapshot,
            sha,
        )
        session_id = new_id("ses")
        now = self.clock.now_ns()
        expired = now >= target_ns
        self.db.create_session(
            session_id,
            self.run_id,
            origin_ns,
            target_ns,
            input_id,
            now,
            expired,
            self.queue.qsize() + 1,
        )
        job = SessionJob(
            session_id=session_id,
            input_id=input_id,
            origin_ns=origin_ns,
            target_ns=target_ns,
            snapshot=snapshot,
            enqueued_at_ns=now,
            expired_at_enqueue=expired,
        )
        self.queue.put_nowait(job)
        self._last_origin_ns = origin_ns
        self.stats.enqueued += 1
        self.stats.queued = self.queue.qsize()
        if self.queue.qsize() > self.config.prediction.max_backlog_warn:
            self.db.save_event(
                self.run_id,
                "WARNING",
                "prediction_queue",
                "prediction session backlog exceeds warning threshold",
                {"queue_len": self.queue.qsize(), "threshold": self.config.prediction.max_backlog_warn},
            )
        return session_id

    async def _run_worker(self) -> None:
        while not self._stop.is_set():
            try:
                job = await self.queue.get()
            except asyncio.CancelledError:
                raise
            if job is None:
                self.queue.task_done()
                break
            self.stats.queued = self.queue.qsize()
            self.stats.inflight = 1
            self._current_job = job
            try:
                await self._process_session(job)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # pragma: no cover - defensive
                self.db.update_session(
                    job.session_id,
                    status=SessionStatus.FAILED.value,
                    completed_at_ns=self.clock.now_ns(),
                    error=f"{type(exc).__name__}: {exc}",
                )
                self.db.save_event(
                    self.run_id,
                    "ERROR",
                    "prediction_session",
                    "unhandled session processing error",
                    {"session_id": job.session_id, "error": f"{type(exc).__name__}: {exc}"},
                )
                self.stats.failed += 1
            finally:
                self._current_job = None
                self.stats.inflight = 0
                self.queue.task_done()
                self.stats.queued = self.queue.qsize()

    async def _process_session(self, job: SessionJob) -> SessionResult:
        started_ns = self.clock.now_ns()
        queue_wait_ms = max(0.0, (started_ns - job.enqueued_at_ns) / 1_000_000)
        self.db.update_session(
            job.session_id,
            status=SessionStatus.PROCESSING.value,
            processing_started_at_ns=started_ns,
            queue_wait_ms=queue_wait_ms,
            queue_position=0,
        )
        agents = self.config.enabled_agents
        tasks = [self._run_agent(job, agent.id) for agent in agents]
        runs = await asyncio.gather(*tasks)
        successful = [r for r in runs if r.status == "OK" and r.output is not None]
        total = len(runs)
        expired = self.clock.now_ns() >= job.target_ns or job.expired_at_enqueue

        if len(successful) < self.config.prediction.min_successful_agents:
            completed = self.clock.now_ns()
            self.db.update_session(
                job.session_id,
                status=SessionStatus.FAILED.value,
                completed_at_ns=completed,
                inference_ms=(completed - started_ns) / 1_000_000,
                error=f"only {len(successful)} of {total} agents succeeded",
                partial=1,
            )
            self.stats.failed += 1
            self.db.save_event(
                self.run_id,
                "ERROR",
                "prediction_session",
                "insufficient successful agents",
                {"session_id": job.session_id, "successful": len(successful), "total": total},
            )
            return SessionResult(
                session_id=job.session_id,
                prediction_id=None,
                status=SessionStatus.FAILED.value,
                origin_ns=job.origin_ns,
                available_at_ns=completed,
                target_ns=job.target_ns,
                expired=expired,
                successful_agents=len(successful),
                total_agents=total,
                error="insufficient successful agents",
            )

        deterministic = self._aggregate_deterministic(successful)
        self.db.save_agent_agreement(
            self.run_id,
            job.session_id,
            agreement=deterministic["agreement"],
            effective_agents=deterministic["effective_agents"],
            mean_expected_return=deterministic["mean_expected_return"],
            std_expected_return=deterministic["std_expected_return"],
            pairwise_sign_agreement=deterministic["pairwise_sign_agreement"],
            votes=deterministic,
        )
        aggregator_payload = {
            "deterministic": deterministic,
            "agent_outputs": [
                {
                    "agent_id": run.agent_id,
                    "output": run.output.to_dict() if run.output else None,
                    "latency_ms": round(run.latency_ms, 3),
                    "status": run.status,
                }
                for run in runs
            ],
        }
        aggregator_text, aggregator_output, aggregator_call_id, aggregator_error, aggregator_latency = (
            await self._run_aggregator(job, aggregator_payload)
        )
        completed = self.clock.now_ns()
        prediction_id = new_id("pred")
        status = PredictionStatus.EXPIRED.value if completed >= job.target_ns else PredictionStatus.ACTIVE.value
        consensus: list[str]
        conflicting: list[str]
        uncertainty: str
        reasoning: str
        if aggregator_output is not None:
            consensus = aggregator_output.consensus_evidence
            conflicting = aggregator_output.conflicting_evidence
            uncertainty = aggregator_output.uncertainty
            reasoning = aggregator_output.reasoning_summary
        else:
            consensus = self._collect_evidence(successful, positive=True)
            conflicting = self._collect_evidence(successful, positive=False)
            uncertainty = "Aggregator output unavailable; deterministic aggregate retained."
            reasoning = "Deterministic aggregation fallback."
        quote = job.snapshot.get("quote") or {}
        base_mid = Decimal(str(quote.get("mid", deterministic["mean_price"] or "0")))
        base_bid = Decimal(str(quote.get("bid", base_mid)))
        base_ask = Decimal(str(quote.get("ask", base_mid)))
        prediction = {
            "id": prediction_id,
            "run_id": self.run_id,
            "session_id": job.session_id,
            "origin_ns": job.origin_ns,
            "available_at_ns": completed,
            "target_ns": job.target_ns,
            "status": status,
            "direction": deterministic["direction"],
            "expected_return": deterministic["expected_return"],
            "confidence": deterministic["confidence"],
            "expected_volatility": deterministic["expected_volatility"],
            "agreement": deterministic["agreement"],
            "directional_counts": deterministic["directional_counts"],
            "consensus_evidence": consensus,
            "conflicting_evidence": conflicting,
            "uncertainty": uncertainty,
            "reasoning_summary": reasoning,
            "deterministic": deterministic,
            "llm_raw_output": aggregator_text,
            "prompt_sha256": self.registry.hashes["aggregator"],
            "latency_ms": aggregator_latency,
            "error": aggregator_error,
            "created_at_ns": completed,
            "base_mid": base_mid,
            "base_bid": base_bid,
            "base_ask": base_ask,
            "snapshot_id": job.input_id,
        }
        self.db.save_aggregated_prediction(prediction)
        session_status = SessionStatus.EXPIRED.value if expired else SessionStatus.COMPLETED.value
        self.db.update_session(
            job.session_id,
            status=session_status,
            completed_at_ns=completed,
            inference_ms=(completed - started_ns) / 1_000_000,
            partial=0 if len(successful) == total else 1,
        )
        if expired:
            self.stats.expired += 1
        else:
            self.stats.completed += 1
        self.stats.last_available_ns = completed
        _ = aggregator_call_id
        return SessionResult(
            session_id=job.session_id,
            prediction_id=prediction_id,
            status=session_status,
            origin_ns=job.origin_ns,
            available_at_ns=completed,
            target_ns=job.target_ns,
            expired=expired,
            successful_agents=len(successful),
            total_agents=total,
            error=aggregator_error,
        )

    # ------------------------------------------------------------------ #
    # Agents
    # ------------------------------------------------------------------ #

    async def _run_agent(self, job: SessionJob, agent_id: str) -> AgentRun:
        rendered = self.registry.render_agent(agent_id, job.snapshot)
        prompt_sha = self.registry.agent_prompt_hash(agent_id, rendered)
        started_ns = self.clock.now_ns()
        request = ChatRequest(
            messages=[
                {"role": "system", "content": "You are a market analyst in a short-horizon directional prediction experiment."},
                {"role": "user", "content": rendered},
            ],
            schema=AGENT_OUTPUT_SCHEMA,
            schema_name="agent_prediction",
            temperature=self.config.llm.temperature,
            max_tokens=self.config.llm.max_tokens,
            purpose="agent",
            metadata={"agent_id": agent_id, "snapshot": job.snapshot},
        )
        last_response: LLMResponse | None = None
        last_call_id: int | None = None
        output: AgentOutput | None = None
        error: str | None = None
        attempts = 0
        for attempt in range(1, 3):
            attempts = attempt
            call_started_ns = self.clock.now_ns()
            mono_started = time.monotonic()
            try:
                async with self._semaphore:
                    response = await asyncio.wait_for(
                        self.chat_client.complete(request),
                        timeout=self.config.llm.timeout_s,
                    )
            except asyncio.TimeoutError:
                response = LLMResponse(
                    error=f"timeout after {self.config.llm.timeout_s}s",
                    latency_ms=(time.monotonic() - mono_started) * 1000,
                    model=self.chat_client.model,
                )
            call_finished_ns = self.clock.now_ns()
            last_response = response
            parsed = response.parsed
            validation_error: str | None = response.error
            if response.error is None and parsed is None:
                validation_error = "empty or invalid JSON content"
            if parsed is not None:
                try:
                    output = AgentOutput.model_validate(parsed)
                    validation_error = None
                except Exception as exc:
                    output = None
                    validation_error = f"schema validation failed: {exc}"
            else:
                output = None
            success = validation_error is None and output is not None
            last_call_id = self.db.save_llm_call(
                run_id=self.run_id,
                session_id=job.session_id,
                purpose="agent",
                agent_id=agent_id,
                provider=self.chat_client.provider_name,
                model=self.chat_client.model,
                endpoint=self.chat_client.endpoint,
                request_json=response.request_json or json.dumps(request.messages, ensure_ascii=False),
                prompt_sha256=prompt_sha,
                started_at_ns=call_started_ns,
                finished_at_ns=call_finished_ns,
                latency_ms=response.latency_ms,
                attempt=attempt,
                http_status=response.http_status,
                success=success,
                error=validation_error,
                raw_response=response.raw_text,
                parsed=parsed,
                usage=response.usage,
                request_id=response.request_id,
                prompt_bytes=len(rendered.encode("utf-8")),
            )
            error = validation_error
            if success:
                break
            if attempt < 2:
                await asyncio.sleep(0.05)
        completed_ns = self.clock.now_ns()
        latency_ms = (completed_ns - started_ns) / 1_000_000
        status = "OK" if output is not None else "ERROR"
        self.db.save_agent_prediction(
            prediction_id=new_id("agentpred"),
            run_id=self.run_id,
            session_id=job.session_id,
            agent_id=agent_id,
            prompt_sha256=prompt_sha,
            rendered_prompt=rendered if self.config.prediction.store_rendered_prompts else None,
            output=output.model_dump(mode="json") if output else None,
            raw_output=last_response.raw_text if last_response else "",
            status=status,
            started_at_ns=started_ns,
            completed_at_ns=completed_ns,
            latency_ms=latency_ms,
            error=error,
            llm_call_id=last_call_id,
        )
        return AgentRun(
            agent_id=agent_id,
            status=status,
            output=output,
            raw_output=last_response.raw_text if last_response else "",
            latency_ms=latency_ms,
            error=error,
            llm_call_id=last_call_id,
            prompt_sha256=prompt_sha,
            rendered_prompt=rendered if self.config.prediction.store_rendered_prompts else None,
            started_at_ns=started_ns,
            completed_at_ns=completed_ns,
        )

    # ------------------------------------------------------------------ #
    # Deterministic aggregation
    # ------------------------------------------------------------------ #

    def _aggregate_deterministic(self, runs: list[AgentRun]) -> dict[str, Any]:
        outputs = [(run.agent_id, run.output) for run in runs if run.output is not None]
        weights = [max(0.05, output.confidence) for _, output in outputs]
        weight_sum = sum(weights)
        normalized = [w / weight_sum for w in weights]
        # A NEUTRAL agent abstains from directional return. Its confidence still
        # contributes to agreement/confidence bookkeeping, but its expected
        # return must not move the deterministic price forecast.
        weighted_return = sum(
            w * (o.expected_return if o.direction is not Direction.NEUTRAL else 0.0)
            for w, (_, o) in zip(normalized, outputs)
        )
        weighted_vol = sum(w * o.expected_volatility for w, (_, o) in zip(normalized, outputs))
        weighted_confidence = sum(w * o.confidence for w, (_, o) in zip(normalized, outputs))
        up_weight = sum(w for w, (_, o) in zip(normalized, outputs) if o.direction is Direction.UP)
        down_weight = sum(w for w, (_, o) in zip(normalized, outputs) if o.direction is Direction.DOWN)
        neutral_weight = sum(
            w for w, (_, o) in zip(normalized, outputs) if o.direction is Direction.NEUTRAL
        )
        directional_counts = {
            "UP": sum(1 for _, o in outputs if o.direction is Direction.UP),
            "DOWN": sum(1 for _, o in outputs if o.direction is Direction.DOWN),
            "NEUTRAL": sum(1 for _, o in outputs if o.direction is Direction.NEUTRAL),
        }
        net = up_weight - down_weight
        # Neutral agents contribute zero expected return, so the weighted return
        # is the primary deterministic direction signal. This avoids treating an
        # abstention as a vote for "no move" while still producing NEUTRAL when
        # the weighted expected move is exactly zero.
        if abs(weighted_return) < 1e-12:
            direction = Direction.NEUTRAL
            expected_return = 0.0
        else:
            direction = Direction.UP if weighted_return > 0 else Direction.DOWN
            expected_return = weighted_return
        effective_agents = 1.0 / sum(w * w for w in normalized) if normalized else 0.0
        mean_return = sum(o.expected_return for _, o in outputs) / len(outputs)
        variance = sum((o.expected_return - mean_return) ** 2 for _, o in outputs) / len(outputs)
        std_return = variance**0.5
        signed = [o.direction.sign for _, o in outputs if o.direction is not Direction.NEUTRAL]
        if len(signed) >= 2:
            pairs = 0
            agree = 0
            for i in range(len(signed)):
                for j in range(i + 1, len(signed)):
                    pairs += 1
                    agree += 1 if signed[i] == signed[j] else 0
            pairwise = agree / pairs
        elif signed:
            pairwise = 1.0
        else:
            pairwise = 0.0
        max_share = max(up_weight, down_weight, neutral_weight) if normalized else 0.0
        agreement = 0.5 * max_share + 0.5 * pairwise
        return {
            "direction": direction.value,
            "expected_return": round(float(expected_return), 10),
            "confidence": round(float(weighted_confidence), 6),
            "expected_volatility": round(float(weighted_vol), 8),
            "agreement": round(float(agreement), 6),
            "directional_counts": directional_counts,
            "up_weight": round(up_weight, 6),
            "down_weight": round(down_weight, 6),
            "neutral_weight": round(neutral_weight, 6),
            "net_weight": round(net, 6),
            "effective_agents": round(float(effective_agents), 4),
            "mean_expected_return": round(mean_return, 10),
            "std_expected_return": round(std_return, 10),
            "pairwise_sign_agreement": round(float(pairwise), 6),
            "weights": {agent_id: round(weight, 6) for weight, (agent_id, _) in zip(normalized, outputs)},
            "mean_price": None,
        }

    @staticmethod
    def _collect_evidence(runs: list[AgentRun], *, positive: bool) -> list[str]:
        collected: list[str] = []
        for run in runs:
            if run.output is None:
                continue
            items = run.output.key_evidence if positive else run.output.counter_evidence
            for item in items[:2]:
                collected.append(f"{run.agent_id}: {item}")
        return collected[:20]

    # ------------------------------------------------------------------ #
    # Aggregator
    # ------------------------------------------------------------------ #

    async def _run_aggregator(
        self, job: SessionJob, payload: dict[str, Any]
    ) -> tuple[str, AggregatorOutput | None, int | None, str | None, float]:
        rendered = self.registry.render_aggregator(payload)
        request = ChatRequest(
            messages=[
                {"role": "system", "content": "You are the aggregation stage of a short-horizon directional prediction experiment."},
                {"role": "user", "content": rendered},
            ],
            schema=AGGREGATOR_OUTPUT_SCHEMA,
            schema_name="aggregated_prediction",
            temperature=self.config.aggregator.temperature,
            max_tokens=self.config.aggregator.max_tokens,
            purpose="aggregator",
            metadata={
                "aggregates": payload["deterministic"],
                "agent_outputs": [
                    {"agent_id": item["agent_id"], **(item["output"] or {})}
                    for item in payload["agent_outputs"]
                    if item.get("output")
                ],
            },
        )
        last_text = ""
        last_error: str | None = None
        last_call_id: int | None = None
        started = time.monotonic()
        for attempt in range(1, 3):
            call_started_ns = self.clock.now_ns()
            try:
                async with self._semaphore:
                    response = await asyncio.wait_for(
                        self.chat_client.complete(request),
                        timeout=self.config.llm.timeout_s,
                    )
            except asyncio.TimeoutError:
                response = LLMResponse(
                    error=f"timeout after {self.config.llm.timeout_s}s",
                    model=self.chat_client.model,
                )
            call_finished_ns = self.clock.now_ns()
            last_text = response.raw_text
            parsed = response.parsed
            output: AggregatorOutput | None = None
            validation_error = response.error
            if parsed is not None:
                try:
                    output = AggregatorOutput.model_validate(parsed)
                    validation_error = None
                except Exception as exc:
                    validation_error = f"schema validation failed: {exc}"
            elif validation_error is None:
                validation_error = "empty or invalid JSON content"
            last_error = validation_error
            last_call_id = self.db.save_llm_call(
                run_id=self.run_id,
                session_id=job.session_id,
                purpose="aggregator",
                agent_id=None,
                provider=self.chat_client.provider_name,
                model=self.chat_client.model,
                endpoint=self.chat_client.endpoint,
                request_json=response.request_json or json.dumps(request.messages, ensure_ascii=False),
                prompt_sha256=self.registry.hashes["aggregator"],
                started_at_ns=call_started_ns,
                finished_at_ns=call_finished_ns,
                latency_ms=response.latency_ms,
                attempt=attempt,
                http_status=response.http_status,
                success=validation_error is None and output is not None,
                error=validation_error,
                raw_response=response.raw_text,
                parsed=parsed,
                usage=response.usage,
                request_id=response.request_id,
                prompt_bytes=len(rendered.encode("utf-8")),
            )
            if output is not None:
                # Numeric aggregates are authoritative and computed in code.
                deterministic = payload["deterministic"]
                output.direction = Direction(deterministic["direction"])
                output.expected_return = float(deterministic["expected_return"])
                output.confidence = float(deterministic["confidence"])
                output.expected_volatility = float(deterministic["expected_volatility"])
                output.agreement = float(deterministic["agreement"])
                return last_text, output, last_call_id, None, (time.monotonic() - started) * 1000
            if attempt < 2:
                await asyncio.sleep(0.05)
        return last_text, None, last_call_id, last_error, (time.monotonic() - started) * 1000


__all__ = [
    "PipelineStats",
    "PredictionPipeline",
    "SessionJob",
    "SessionResult",
]
