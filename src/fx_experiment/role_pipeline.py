from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from .aggregation import aggregate_role_probabilities
from .clock import Clock, SYSTEM_CLOCK
from .config import ExperimentConfig
from .llm import ChatClient, ChatRequest
from .models import (
    Direction,
    INTEGRATION_OUTPUT_SCHEMA,
    IntegrationOutput,
    PredictionStatus,
    ROLE_OUTPUT_SCHEMA,
    RoleOutput,
    SessionStatus,
    now_ns,
)
from .prompts import PromptRegistry
from .storage import Database, new_id


@dataclass(slots=True)
class RoleRun:
    role_id: str
    status: str
    output: RoleOutput | None
    raw_output: str
    latency_ms: float
    error: str | None
    llm_call_id: int | None
    prompt_sha256: str
    rendered_prompt: str | None
    started_at_ns: int
    completed_at_ns: int
    timed_out: bool = False
    parse_status: str = "ok"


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


class RolePipeline:
    """Refreshed pipeline: 8 System-One roles in parallel + LLM integration."""

    def __init__(
        self,
        *,
        config: ExperimentConfig,
        db: Database,
        run_id: str,
        registry: PromptRegistry,
        chat_client: ChatClient,
        systemone_client: Any = None,
        clock: Clock = SYSTEM_CLOCK,
        estimator: Any = None,
    ) -> None:
        self.config = config
        self.db = db
        self.run_id = run_id
        self.registry = registry
        self.chat_client = chat_client
        if estimator is None:
            from .estimators import make_estimator

            estimator = make_estimator(
                config.decision.estimator,
                min_samples=config.decision.estimator_min_samples,
                alpha=config.decision.estimator_alpha,
            )
        self.estimator = estimator
        self.systemone_client = systemone_client
        self.clock = clock
        self.queue: asyncio.Queue[SessionJob | None] = asyncio.Queue()
        self._worker: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._semaphore = asyncio.Semaphore(max(1, config.llm.concurrency))
        self._last_origin_ns: int | None = None
        self.stats = PipelineStats()
        self._current_job: SessionJob | None = None
        # Ensure an initial role weight version exists.
        if self.db.get_latest_role_weight(run_id) is None:
            weights = {r.id: float(r.initial_weight) for r in config.enabled_roles}
            self.db.save_role_weight(
                weight_id=new_id("rw"),
                run_id=run_id,
                version=1,
                weights=weights,
                applied_at_ns=now_ns(),
            )

    async def start(self) -> None:
        if self._worker is None or self._worker.done():
            self._stop.clear()
            self._worker = asyncio.create_task(self._run_worker(), name="role-session-worker")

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

    def enqueue(self, *, origin_ns, target_ns, snapshot, captured_at_ns) -> str | None:
        if self._last_origin_ns is not None and origin_ns <= self._last_origin_ns:
            return None
        snapshot_json = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        from .config import sha256_text

        sha = sha256_text(snapshot_json)
        input_id = self.db.create_prediction_input(self.run_id, origin_ns, target_ns, captured_at_ns, snapshot, sha)
        session_id = new_id("ses")
        now = self.clock.now_ns()
        expired = now >= target_ns
        self.db.create_session(session_id, self.run_id, origin_ns, target_ns, input_id, now, expired, self.queue.qsize() + 1)
        job = SessionJob(session_id=session_id, input_id=input_id, origin_ns=origin_ns, target_ns=target_ns, snapshot=snapshot, enqueued_at_ns=now, expired_at_enqueue=expired)
        self.queue.put_nowait(job)
        self._last_origin_ns = origin_ns
        self.stats.enqueued += 1
        self.stats.queued = self.queue.qsize()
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
            except Exception as exc:
                import traceback
                traceback.print_exception(type(exc), exc, exc.__traceback__)
                self.db.update_session(job.session_id, status=SessionStatus.FAILED.value, completed_at_ns=self.clock.now_ns(), error=f"{type(exc).__name__}: {exc}")
                self.stats.failed += 1
            finally:
                self._current_job = None
                self.stats.inflight = 0
                self.queue.task_done()
                self.stats.queued = self.queue.qsize()

    def _refit_estimator(self, as_of_ns: int) -> None:
        """Walk-forward refit of the configured estimator from matured real samples.

        Only real-market data is used (synthetic rows are excluded), the
        estimator is fitted only once enough matured samples exist, and this
        never enables trading. Estimators that need no training (disabled/zero)
        are skipped to avoid unnecessary DB work.
        """
        name = getattr(self.estimator, "name", "disabled")
        if name in {"disabled", "zero", "none", "off"}:
            return
        try:
            rows = self.db.matured_prediction_samples(self.run_id, as_of_ns)
        except Exception:
            return
        from .estimators import features_from_snapshot

        min_real = float(self.config.decision.min_real_fraction)
        usable = []
        for row in rows:
            realized = row.get("realized_return")
            if realized is None:
                continue
            if row.get("data_quality") == "synthetic":
                continue
            real_frac = row.get("real_frac")
            if real_frac is not None and float(real_frac) < min_real:
                continue
            usable.append(
                {
                    "origin_ns": row.get("origin_ns"),
                    "target_ns": row.get("target_ns"),
                    "features": features_from_snapshot(row.get("snapshot") or {}),
                    "target": float(realized),
                    "source": "real",
                }
            )
        if len(usable) < int(self.config.decision.estimator_min_samples):
            return
        try:
            self.estimator.fit(usable)
        except Exception:
            return

    async def _process_session(self, job: SessionJob) -> None:
        started_ns = self.clock.now_ns()
        queue_wait_ms = max(0.0, (started_ns - job.enqueued_at_ns) / 1_000_000)
        self.db.update_session(job.session_id, status=SessionStatus.PROCESSING.value, processing_started_at_ns=started_ns, queue_wait_ms=queue_wait_ms, queue_position=0)
        weight_row = self.db.get_latest_role_weight(self.run_id)
        weight_version = weight_row["version"] if weight_row else 1
        weight_map = weight_row["weights"] if weight_row else {}
        # update session column if possible
        try:
            self.db._write("UPDATE agent_sessions SET role_weight_version=? WHERE id=?", (str(weight_version), job.session_id))
        except Exception:
            pass

        roles = self.config.enabled_roles
        total = len(roles)
        tasks = [self._run_role(job, role.id) for role in roles]
        runs = await asyncio.gather(*tasks, return_exceptions=True)
        successful = [r for r in runs if isinstance(r, RoleRun) and r.status == "OK" and r.output is not None]
        failed = [r for r in runs if isinstance(r, RoleRun) and r.status != "OK"]
        expired = self.clock.now_ns() >= job.target_ns or job.expired_at_enqueue

        if len(successful) < 1:
            failed_errors = "; ".join(f"{f.role_id}({f.status}): {f.error}" for f in failed if isinstance(f, RoleRun))
            completed = self.clock.now_ns()
            self.db.update_session(job.session_id, status=SessionStatus.FAILED.value, completed_at_ns=completed, inference_ms=(completed - started_ns) / 1_000_000, error=f"only {len(successful)} of {total} roles succeeded ({failed_errors})" if failed_errors else f"only {len(successful)} of {total} roles succeeded", partial=1)
            self.stats.failed += 1
            return

        # Persist role outputs (including failed ones)
        completed_ns = self.clock.now_ns()
        for run in runs:
            if isinstance(run, Exception):
                # Convert exception to a RoleRun with error info
                error_run = RoleRun(
                    role_id=f"unknown_{runs.index(run)}",
                    status="ERROR",
                    output=None,
                    raw_output="",
                    latency_ms=0,
                    error=f"unexpected exception: {run}",
                    llm_call_id=None,
                    prompt_sha256="",
                    rendered_prompt=None,
                    started_at_ns=started_ns,
                    completed_at_ns=completed_ns,
                    timed_out=False,
                    parse_status="failed",
                )
                runs[runs.index(run)] = error_run
                continue
            self.db.save_role_output(
                output_id=new_id("roleout"),
                run_id=self.run_id,
                session_id=job.session_id,
                role_id=run.role_id,
                choice=run.output.choice.value if run.output else None,
                score=run.output.score if run.output else None,
                signals=[s.model_dump(mode="json") for s in run.output.signals] if run.output else None,
                status=run.status,
                started_at_ns=run.started_at_ns,
                completed_at_ns=run.completed_at_ns,
                latency_ms=run.latency_ms,
                error=run.error,
                llm_call_id=run.llm_call_id,
                timed_out=run.timed_out,
                probabilities=run.output.probabilities if run.output else None,
                parse_status=run.parse_status,
            )

        # Integration LLM
        role_outputs_payload = [
            {
                "role_id": r.role_id,
                "choice": r.output.choice.value,
                "score": r.output.score,
                "probabilities": r.output.normalized_probabilities(),
                "signals": [s.model_dump(mode="json") for s in r.output.signals],
            }
            for r in successful
        ]
        aggregate = aggregate_role_probabilities(
            [
                {
                    "role_id": r.role_id,
                    "choice": r.output.choice.value if r.output else None,
                    "probabilities": r.output.normalized_probabilities() if r.output else None,
                    "status": r.status,
                    "parse_status": r.parse_status,
                }
                for r in runs
                if isinstance(r, RoleRun)
            ],
            weight_map,
        )
        integration_text, integration_output, integration_call_id, integration_error, integration_latency, aggregator_parse_status = await self._run_integration(
            job, role_outputs_payload, weight_map, aggregate
        )
        completed = self.clock.now_ns()

        # Map decision to direction. A failed/unparseable aggregator response
        # becomes HOLD; it never silently inherits a role vote or a fabricated
        # direction.
        if aggregator_parse_status != "ok" or integration_output is None:
            decision = "HOLD"
        else:
            decision = integration_output.decision
        direction = "UP" if decision == "BUY" else "DOWN" if decision == "SELL" else "NEUTRAL"
        confidence = integration_output.confidence if integration_output and aggregator_parse_status == "ok" else 0.0
        reasoning = integration_output.reasoning_summary if integration_output else "Integration unavailable."

        quote = job.snapshot.get("quote") or {}
        base_mid = Decimal(str(quote.get("mid", "0")))
        base_bid = Decimal(str(quote.get("bid", base_mid)))
        base_ask = Decimal(str(quote.get("ask", base_mid)))
        from .estimators import features_from_snapshot, horizon_volatility_from_snapshot

        self._refit_estimator(self.clock.now_ns())
        expected_volatility = horizon_volatility_from_snapshot(job.snapshot) or 0.0
        estimate = self.estimator.predict(features_from_snapshot(job.snapshot))
        if estimate is None:
            expected_return = 0.0
            expected_return_source = "disabled" if self.estimator.name == "disabled" else "unavailable"
        else:
            expected_return = float(estimate)
            expected_return_source = "estimator"
        data_notes = job.snapshot.get("data_notes") or {}
        missing_essential = list(data_notes.get("missing_essential") or [])

        prediction_id = new_id("pred")
        status = PredictionStatus.EXPIRED.value if completed >= job.target_ns else PredictionStatus.ACTIVE.value
        prediction = {
            "id": prediction_id,
            "run_id": self.run_id,
            "session_id": job.session_id,
            "origin_ns": job.origin_ns,
            "available_at_ns": completed,
            "target_ns": job.target_ns,
            "status": status,
            "direction": direction,
            "expected_return": expected_return,
            "confidence": confidence,
            "expected_volatility": expected_volatility,
            "agreement": aggregate.directional_agreement,
            "directional_counts": aggregate.directional_counts,
            "consensus_evidence": [],
            "conflicting_evidence": [],
            "uncertainty": "",
            "reasoning_summary": reasoning,
            "deterministic": {
                "role_outputs": role_outputs_payload,
                "weights": weight_map,
                "weight_version": weight_version,
                "aggregation": aggregate.as_payload(),
                "aggregator_parse_status": aggregator_parse_status,
                "role_parse_statuses": {r.role_id: r.parse_status for r in successful},
                "data_quality": data_notes.get("data_quality") or "unknown",
                "real_frac": data_notes.get("real_frac"),
                "missing_fields": missing_essential,
            },
            "llm_raw_output": integration_text,
            "prompt_sha256": self.registry.hashes.get("integration", ""),
            "latency_ms": integration_latency,
            "error": integration_error,
            "created_at_ns": completed,
            "base_mid": base_mid,
            "base_bid": base_bid,
            "base_ask": base_ask,
            "snapshot_id": job.input_id,
            "directional_score": aggregate.directional_score,
            "neutral_ratio": aggregate.neutral_ratio,
            "directional_participation": aggregate.directional_participation,
            "directional_agreement": aggregate.directional_agreement,
            "expected_return_source": expected_return_source,
            "estimator_name": self.estimator.name,
            "aggregator_parse_status": aggregator_parse_status,
        }
        self.db.save_aggregated_prediction(prediction)

        session_status = SessionStatus.EXPIRED.value if expired else SessionStatus.COMPLETED.value
        partial_failures = len(failed) if isinstance(failed, list) and all(isinstance(r, RoleRun) for r in failed) else 0
        all_success = (len(successful) == total)
        self.db.update_session(job.session_id, status=session_status, completed_at_ns=completed, inference_ms=(completed - started_ns) / 1_000_000, partial=0 if all_success else 1)
        if expired:
            self.stats.expired += 1
        else:
            self.stats.completed += 1
        self.stats.last_available_ns = completed

    async def _run_role(self, job: SessionJob, role_id: str) -> RoleRun:
        from .models import Direction
        from .systemone import SystemOneRequest

        # Look up field specs for this role (Case B minimal snapshot).
        role_config = next((r for r in self.config.roles if r.id == role_id), None)
        field_specs = role_config.fields if role_config else []
        from .indicators import build_role_snapshot_with_missing

        if field_specs:
            role_snapshot, missing_fields = build_role_snapshot_with_missing(job.snapshot, field_specs)
        else:
            role_snapshot, missing_fields = job.snapshot, []
        data_notes = job.snapshot.get("data_notes", {}) if isinstance(job.snapshot, dict) else {}

        rendered = self.registry.render_role(role_id, job.snapshot, field_specs)
        prompt_sha = self.registry.agent_prompt_hash(role_id, rendered) if hasattr(self.registry, "agent_prompt_hash") else __import__("hashlib").sha256(rendered.encode()).hexdigest()
        started_ns = self.clock.now_ns()
        client = self.systemone_client
        call_id = None
        output = None
        error = None
        timed_out = False
        raw_text = ""
        latency_ms = 0.0
        status = "PENDING"
        parse_status = "ok"
        if client is not None:
            request = SystemOneRequest(
                state={
                    "role_id": role_id,
                    "snapshot": role_snapshot,
                    "missing_fields": missing_fields,
                    "data_quality": data_notes.get("data_quality"),
                    "real_frac": data_notes.get("real_frac"),
                },
                questions={"role_output": {"type": "role_output", "instructions": rendered}},
                prediction_id=None,
                context_hash="",
            )
            call_started_ns = self.clock.now_ns()
            try:
                async with self._semaphore:
                    answer = await asyncio.wait_for(
                        client.ask_role(request),
                        timeout=self.config.decision.systemone_timeout_ms / 1000.0,
                    )
            except asyncio.TimeoutError:
                timed_out = True
                answer = None
            call_finished_ns = self.clock.now_ns()
            if answer is not None:
                output = answer.output
                raw_text = str(answer.raw)
                latency_ms = answer.latency_ms
                error = answer.error
                parse_status = getattr(answer, "parse_status", "ok")
                status = "OK" if output is not None else ("PARSE_FAILED" if parse_status == "failed" else "ERROR")
                if timed_out:
                    status = "TIMEOUT"
                    parse_status = "failed"
            else:
                status = "TIMEOUT"
                parse_status = "failed"
                error = f"timeout after {self.config.decision.systemone_timeout_ms}ms"
            call_id = self.db.save_llm_call(
                run_id=self.run_id,
                session_id=job.session_id,
                purpose="role",
                agent_id=role_id,
                provider=client.provider_name,
                model=client.model,
                endpoint=client.endpoint,
                request_json=json.dumps({
                    "state": request.state,
                    "questions": request.questions,
                    "prediction_id": request.prediction_id,
                    "context_hash": request.context_hash,
                }, default=str, ensure_ascii=False),
                prompt_sha256=prompt_sha,
                started_at_ns=call_started_ns,
                finished_at_ns=call_finished_ns,
                latency_ms=latency_ms,
                attempt=1,
                http_status=getattr(answer, "raw", {}).get("error_status") if answer else None,
                success=(output is not None and not timed_out),
                error=error,
                raw_response=str(answer.raw) if answer else "",
                parsed=None,
                usage=None,
                parse_status=parse_status,
            )
            if output is not None and output.role_id != role_id:
                output.role_id = role_id
        else:
            # Legacy chat fallback (already handles its own save_llm_call)
            completed_ns = self.clock.now_ns()
            latency_ms = (completed_ns - started_ns) / 1_000_000
            return RoleRun(
                role_id=role_id,
                status="ERROR",
                output=output,
                raw_output="systemone_client is None",
                latency_ms=latency_ms,
                error="systemone_client is None",
                llm_call_id=None,
                prompt_sha256=prompt_sha,
                rendered_prompt=rendered,
                started_at_ns=started_ns,
                completed_at_ns=completed_ns,
                timed_out=False,
                parse_status="failed",
            )
        completed_ns = self.clock.now_ns()
        if latency_ms == 0.0 and call_id is not None:
            latency_ms = (completed_ns - started_ns) / 1_000_000
        return RoleRun(
            role_id=role_id,
            status=status,
            output=output,
            raw_output=raw_text,
            latency_ms=latency_ms,
            error=error,
            llm_call_id=call_id,
            prompt_sha256=prompt_sha,
            rendered_prompt=rendered,
            started_at_ns=started_ns,
            completed_at_ns=completed_ns,
            timed_out=timed_out,
            parse_status=parse_status,
        )

    async def _run_integration(self, job, role_outputs, weight_map, aggregate):
        payload = {
            "role_outputs": role_outputs,
            "weights": weight_map,
            "deterministic_aggregation": aggregate.as_payload(),
        }
        rendered = (
            "You are the semantic aggregator. Python has already computed the "
            "authoritative weighted probabilities, directional score, participation, "
            "neutral ratio, and directional agreement. Do not recompute or contradict "
            "those numbers.\n\n"
            "Your only job is to choose the final semantic direction: BUY, SELL, or HOLD. "
            "Rules:\n"
            "- You may choose HOLD even when directional_score is non-zero.\n"
            "- A non-zero directional_score is not proof of edge and must not force a trade.\n"
            "- Never invent an expected return; it is supplied separately or left disabled.\n"
            "- If data quality is synthetic/mixed or key fields are missing, prefer HOLD.\n"
            "- If the role outputs conflict or participation is low, HOLD is acceptable.\n\n"
            f"Deterministic aggregation and role outputs:\n{json.dumps(payload, sort_keys=True)}\n\n"
            "Return exactly one JSON object with decision (BUY/SELL/HOLD), confidence "
            "(0..1), and reasoning_summary. Do not wrap it in Markdown fences. Do not add "
            "commentary outside the JSON object."
        )
        request = ChatRequest(
            messages=[{"role": "system", "content": rendered}],
            schema=INTEGRATION_OUTPUT_SCHEMA,
            schema_name="integration_decision",
            temperature=self.config.llm.temperature,
            max_tokens=self.config.llm.max_tokens,
            purpose="integration",
            metadata={"role_outputs": role_outputs},
        )
        started = time.monotonic()
        last_text = ""
        last_error = None
        last_call_id = None
        last_parse_status = "failed"
        output = None
        for attempt in range(1, 3):
            call_started_ns = self.clock.now_ns()
            try:
                async with self._semaphore:
                    response = await asyncio.wait_for(self.chat_client.complete(request), timeout=self.config.llm.timeout_s)
            except asyncio.TimeoutError:
                response = None
            call_finished_ns = self.clock.now_ns()
            if response is None:
                last_error = f"timeout after {self.config.llm.timeout_s}s"
                last_parse_status = "failed"
                break
            last_text = response.raw_text
            last_parse_status = getattr(response, "parse_status", "ok" if response.parsed else "failed")
            parsed = response.parsed
            validation_error = response.error
            if parsed is not None:
                try:
                    output = IntegrationOutput.model_validate(parsed)
                    validation_error = None
                except Exception as exc:
                    validation_error = f"schema validation failed: {exc}"
            elif validation_error is None:
                validation_error = "empty or invalid JSON content"
            last_error = validation_error
            if validation_error is not None:
                last_parse_status = "failed"
            last_call_id = self.db.save_llm_call(
                run_id=self.run_id,
                session_id=job.session_id,
                purpose="integration",
                agent_id=None,
                provider=self.chat_client.provider_name,
                model=self.chat_client.model,
                endpoint=self.chat_client.endpoint,
                request_json=response.request_json or json.dumps(request.messages, ensure_ascii=False),
                prompt_sha256="",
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
                parse_status="ok" if validation_error is None and output is not None else "failed",
            )
            if output is not None:
                return last_text, output, last_call_id, None, (time.monotonic() - started) * 1000, "ok"
            if attempt < 2:
                await asyncio.sleep(0.05)
        return last_text, None, last_call_id, last_error, (time.monotonic() - started) * 1000, last_parse_status


__all__ = ["PipelineStats", "RolePipeline", "SessionJob", "RoleRun"]