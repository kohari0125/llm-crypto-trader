from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from .clock import Clock, SYSTEM_CLOCK
from .config import ExperimentConfig
from .llm import ChatClient, ChatRequest
from .models import POST_EVALUATION_OUTPUT_SCHEMA, PostEvaluationOutput, now_ns
from .storage import Database


class PostEvaluationService:
    def __init__(self, db: Database, config: ExperimentConfig, chat_client: ChatClient, clock: Clock = SYSTEM_CLOCK):
        self.db = db
        self.config = config
        self.chat_client = chat_client
        self.clock = clock
        self._semaphore = asyncio.Semaphore(max(1, config.llm.concurrency))

    async def evaluate_run(self, run_id: str) -> int:
        written = 0
        now = now_ns()
        for row in self.db.aggregated_predictions_for_eval(run_id, now):
            session_id = str(row["session_id"])
            existing = self.db.get_role_signal_evaluations(session_id)
            if existing:
                continue
            role_outputs = self.db.get_role_outputs(session_id)
            if not role_outputs:
                continue
            origin_ns = int(row["origin_ns"])
            target_ns = int(row["target_ns"])
            ticks = self.db.get_ticks_between(run_id, origin_ns, target_ns, limit=200)
            mids = [float(t.get("mid") or 0) for t in ticks]
            digest = json.dumps(
                {
                    "n": len(mids),
                    "first": mids[0] if mids else None,
                    "last": mids[-1] if mids else None,
                    "high": max(mids) if mids else None,
                    "low": min(mids) if mids else None,
                },
                separators=(",", ":"),
            )
            prompt = (
                "You are a post-evaluation judge. For each role signal below, determine whether the "
                "predicted market phenomenon actually occurred between origin and expiry. "
                "Use only data from origin to expiry. Do not judge price direction. "
                "Return JSON with verdicts: YES/NO/UNVERIFIABLE.\n\n"
                f"Origin_ns={origin_ns} Target_ns={target_ns}\n"
                f"Role outputs: {json.dumps(role_outputs, sort_keys=True, default=str)}\n"
                f"Ticks digest: {digest}\n"
            )
            request = ChatRequest(
                messages=[
                    {"role": "system", "content": "You are the post-evaluation stage of a short-horizon directional prediction experiment."},
                    {"role": "user", "content": prompt},
                ],
                schema=POST_EVALUATION_OUTPUT_SCHEMA,
                schema_name="post_evaluation",
                temperature=0.2,
                max_tokens=self.config.llm.max_tokens,
                purpose="post_eval",
                metadata={"session_id": session_id, "role_outputs": role_outputs},
            )
            try:
                async with self._semaphore:
                    response = await asyncio.wait_for(self.chat_client.complete(request), timeout=self.config.llm.timeout_s)
            except Exception:
                response = None
            if response is None or response.parsed is None:
                continue
            try:
                output = PostEvaluationOutput.model_validate(response.parsed)
            except Exception:
                continue
            for v in output.verdicts:
                self.db.save_role_signal_evaluation(
                    run_id=run_id,
                    session_id=session_id,
                    role_id=v.role_id,
                    signal_id=v.signal_id,
                    verdict=v.verdict,
                    evidence={"text": v.evidence},
                )
                written += 1
            self.db.save_llm_call(
                run_id=run_id,
                session_id=session_id,
                purpose="post_eval",
                agent_id=None,
                provider=self.chat_client.provider_name,
                model=self.chat_client.model,
                endpoint=self.chat_client.endpoint,
                request_json=response.request_json,
                prompt_sha256="",
                started_at_ns=now,
                finished_at_ns=now_ns(),
                latency_ms=response.latency_ms,
                attempt=1,
                http_status=response.http_status,
                success=True,
                error=None,
                raw_response=response.raw_text,
                parsed=response.parsed,
                usage=response.usage,
                request_id=response.request_id,
                prompt_bytes=len(prompt.encode("utf-8")),
            )
        return written


__all__ = ["PostEvaluationService"]