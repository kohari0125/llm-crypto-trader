from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import random
import re
import time
from dataclasses import dataclass, field
from collections.abc import Callable
from typing import Any, Protocol

import httpx

from .config import LLMConfig
from .models import AGENT_OUTPUT_SCHEMA, AGGREGATOR_OUTPUT_SCHEMA, Direction, LLMResponse, now_ns

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ChatRequest:
    messages: list[dict[str, str]]
    schema: dict[str, Any]
    schema_name: str
    temperature: float
    max_tokens: int
    purpose: str = "agent"
    metadata: dict[str, Any] = field(default_factory=dict)


class ChatClient(Protocol):
    provider_name: str
    model: str
    endpoint: str

    async def complete(self, request: ChatRequest) -> LLMResponse: ...

    async def close(self) -> None: ...


def _balanced_json_object(text: str) -> str | None:
    """Return the first balanced ``{...}`` object in *text*, if any."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _strip_control_chars(text: str) -> str:
    """Drop ASCII C0/C1 control characters (keeps \\n \\r \\t).

    Chat servers occasionally leak raw control bytes into otherwise-valid JSON,
    which no parser accepts even though the structure is recoverable.
    """
    return "".join(
        ch for ch in text if ch in "\n\r\t" or (ord(ch) >= 32 and not 127 <= ord(ch) <= 159)
    )


_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def _repair_trailing_commas(text: str) -> str:
    """Remove a comma immediately before a closing brace/bracket (JSON5-ism)."""
    return _TRAILING_COMMA_RE.sub(r"\1", text)


def _json_candidates(text: str) -> list[str]:
    """Yield plausible JSON substrings in preference order.

    Handles whole-text JSON, fenced JSON blocks, prose before/after a fence,
    multiple fences, control-byte leakage, and trailing commas.  Every
    candidate still goes through json.loads + the caller's schema validation,
    so none of these widen what is accepted as valid output.
    """
    text = text.strip()
    if not text:
        return []
    candidates: list[str] = [text]
    fenced = [
        match.strip()
        for match in re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    ]
    candidates.extend(fenced)
    for source in [text, *fenced]:
        obj = _balanced_json_object(source)
        if obj is not None:
            candidates.append(obj)
    grown = list(candidates)
    for candidate in candidates:
        stripped = _strip_control_chars(candidate)
        if stripped != candidate:
            grown.append(stripped)
        repaired = _repair_trailing_commas(candidate)
        if repaired != candidate:
            grown.append(repaired)
        if stripped != candidate:
            repaired_stripped = _repair_trailing_commas(stripped)
            if repaired_stripped != stripped:
                grown.append(repaired_stripped)
    candidates = grown
    deduped: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate and candidate not in seen:
            seen.add(candidate)
            deduped.append(candidate)
    return deduped


def _parse_json_text(text: str) -> tuple[dict[str, Any] | None, str]:
    """Parse *text* into a JSON object, returning ``(parsed, status)``."""
    if not text or not text.strip():
        return None, "empty"
    for candidate in _json_candidates(text):
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(parsed, dict):
            return parsed, "ok"
    return None, "failed"


def _strip_fences(text: str) -> str:
    """Backward-compatible helper returning the best JSON candidate."""
    candidates = _json_candidates(text)
    return candidates[0] if candidates else text.strip()


def _extract_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content", "")
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content)


class OpenAICompatChatClient:
    provider_name = "openai_compat"

    def __init__(
        self,
        config: LLMConfig,
        recorder: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.config = config
        self.model = config.model
        self.base_url = config.base_url.rstrip("/")
        self.endpoint = f"{self.base_url}/chat/completions"
        self._client = httpx.AsyncClient(timeout=config.timeout_s)
        self.recorder = recorder

    def _headers(self) -> dict[str, str]:
        key = os.environ.get(self.config.api_key_env, "")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _payload(self, request: ChatRequest, structured_mode: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": request.messages,
            "temperature": request.temperature,
            "top_p": self.config.top_p,
            "max_tokens": request.max_tokens,
            "stream": False,
        }
        if self.config.seed is not None:
            payload["seed"] = self.config.seed
        if structured_mode == "json_schema":
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": request.schema_name,
                    "strict": True,
                    "schema": request.schema,
                },
            }
        elif structured_mode in ("json_object", "prompt", "text"):
            # Some OpenAI-compatible servers (e.g. LM Studio) accept only
            # 'json_schema' or 'text' as response_format.type and reject
            # 'json_object'. The prompt enforces JSON output, which is parsed
            # in complete(). "text" is also the runtime fallback mode.
            payload["response_format"] = {"type": "text"}
        # Disable thinking/reasoning traces so the model returns clean JSON
        # and does not spend max_tokens on chain-of-thought. These are only
        # sent when configured; set them to None/{} to use server defaults.
        if self.config.reasoning_effort is not None:
            payload["reasoning_effort"] = self.config.reasoning_effort
        if self.config.chat_template_kwargs:
            payload["chat_template_kwargs"] = self.config.chat_template_kwargs
        payload.update(self.config.extra_body)
        return payload

    async def complete(self, request: ChatRequest) -> LLMResponse:
        started = time.monotonic()
        mode = self.config.structured_output
        attempts = 0
        budget = self.config.max_retries + 1
        last_error: str | None = None
        last_status: int | None = None
        last_request_json = ""
        last_response_text = ""
        while attempts < budget:
            attempts += 1
            attempt_started = time.monotonic()
            attempt_started_ns = now_ns()
            payload = self._payload(request, mode)
            last_request_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
            try:
                response = await self._client.post(self.endpoint, json=payload, headers=self._headers())
                last_status = response.status_code
                last_response_text = response.text
                if response.status_code in (400, 404, 422) and mode == "json_schema":
                    # The server rejected constrained decoding (e.g. it only
                    # accepts 'json_schema'/'text' and not 'json_object', or the
                    # schema is too large for its decoder). Fall back to 'text';
                    # the prompt enforces JSON output, which is then parsed here.
                    # The shape correction does not consume the retry budget.
                    body_snippet = response.text[:500]
                    logger.warning(
                        "LLM server rejected json_schema (HTTP %s); falling back to "
                        "UNCONSTRAINED text mode for %s: %s",
                        response.status_code,
                        request.schema_name,
                        body_snippet,
                    )
                    if self.recorder is not None:
                        try:
                            self.recorder(
                                {
                                    "purpose": request.purpose,
                                    "model": self.model,
                                    "provider": self.provider_name,
                                    "endpoint": self.endpoint,
                                    "request_json": last_request_json,
                                    "http_status": response.status_code,
                                    "response_text": response.text[:2000],
                                    "error": (
                                        f"json_schema rejected (HTTP {response.status_code}): {body_snippet}"
                                    ),
                                    "latency_ms": (time.monotonic() - attempt_started) * 1000,
                                    "started_at_ns": attempt_started_ns,
                                    "finished_at_ns": now_ns(),
                                    "attempt": attempts,
                                    "prompt_bytes": len(
                                        json.dumps(request.messages, ensure_ascii=False).encode("utf-8")
                                    ),
                                }
                            )
                        except Exception:
                            logger.exception("LLM attempt recorder failed")
                    mode = "text"
                    attempts -= 1
                    continue
                if response.status_code == 429 or response.status_code >= 500:
                    await asyncio.sleep(min(2.0, 0.15 * attempts))
                    continue
                response.raise_for_status()
                body = response.json()
                content = _extract_content(body)
                parsed, parse_status = _parse_json_text(content)
                if parsed is None:
                    error = "empty response content" if parse_status == "empty" else "invalid JSON content"
                else:
                    error = None
                return LLMResponse(
                    raw_text=content,
                    request_id=body.get("id") if isinstance(body.get("id"), str) else None,
                    parsed=parsed,
                    usage=body.get("usage", {}) or {},
                    latency_ms=(time.monotonic() - started) * 1000,
                    http_status=response.status_code,
                    model=str(body.get("model", self.model)),
                    error=error,
                    attempts=attempts,
                    request_json=last_request_json,
                    response_json=last_response_text,
                    parse_status=parse_status,
                    parse_ok=parsed is not None,
                )
            except (httpx.HTTPError, json.JSONDecodeError, ValueError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempts < budget:
                    await asyncio.sleep(min(2.0, 0.15 * attempts))
                    continue
                break
        return LLMResponse(
            raw_text=last_response_text,
            parsed=None,
            usage={},
            latency_ms=(time.monotonic() - started) * 1000,
            http_status=last_status,
            model=self.model,
            error=last_error or "LLM request failed",
            attempts=attempts,
            request_json=last_request_json,
            response_json=last_response_text,
            parse_status="failed",
            parse_ok=False,
        )

    async def close(self) -> None:
        await self._client.aclose()


class FakeChatClient:
    """Deterministic chat model used for offline runs and tests."""

    provider_name = "fake"
    endpoint = "fake://chat/completions"

    def __init__(self, config: LLMConfig, seed: int | None = None) -> None:
        self.config = config
        self.model = config.model
        self._rng = random.Random(seed if seed is not None else (config.seed or 0))
        self._closed = False

    async def complete(self, request: ChatRequest) -> LLMResponse:
        started = time.monotonic()
        await asyncio.sleep(max(0, self.config.fake_latency_ms) / 1000.0)
        if self.config.fake_failure_rate > 0 and self._rng.random() < self.config.fake_failure_rate:
            return LLMResponse(
                error="fake transient failure",
                latency_ms=(time.monotonic() - started) * 1000,
                model=self.model,
                attempts=1,
            )
        if request.purpose == "aggregator":
            output = self._aggregate(request.metadata)
        elif request.purpose == "role":
            output = self._role(request.metadata)
        elif request.purpose == "role_batch":
            batch = request.metadata.get("batch", [])
            snapshot = request.metadata.get("snapshot") or {}
            output = {
                "outputs": [
                    self._role({"role_id": str(entry.get("role_id", "role")), "snapshot": snapshot})
                    for entry in batch
                ]
            }
        elif request.purpose == "integration":
            output = self._integrate(request.metadata)
        elif request.purpose == "post_eval":
            output = self._post_eval(request.metadata)
        elif request.purpose == "audit":
            output = self._audit(request.metadata)
        else:
            output = self._agent(request.metadata)
        raw = json.dumps(output, sort_keys=True)
        return LLMResponse(
            raw_text=raw,
            request_id=f"fake-{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:12]}",
            parsed=output,
            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            latency_ms=(time.monotonic() - started) * 1000,
            http_status=200,
            model=self.model,
            error=None,
            attempts=1,
            request_json=json.dumps(
                {"model": self.model, "messages": request.messages, "purpose": request.purpose},
                ensure_ascii=False,
            ),
            response_json=raw,
        )

    def _agent(self, meta: dict[str, Any]) -> dict[str, Any]:
        agent_id = str(meta.get("agent_id", "agent"))
        snapshot = meta.get("snapshot") or {}
        returns = snapshot.get("returns") or {}
        indicators = snapshot.get("indicators") or {}
        r5 = _as_float(returns.get("5s"))
        r60 = _as_float(returns.get("60s"))
        if agent_id in {"risk", "volatility"}:
            sign = 0
        elif agent_id in {"mean_reversion", "contrarian"}:
            base = r5 if r5 is not None else r60
            sign = -1 if base and base > 0 else (1 if base and base < 0 else 0)
        elif agent_id in {"momentum", "price_action"}:
            base = r5 if r5 is not None else r60
            sign = 1 if base and base > 0 else (-1 if base and base < 0 else 0)
        elif agent_id == "trend":
            sign = 1 if r60 and r60 > 0 else (-1 if r60 and r60 < 0 else 0)
        elif agent_id == "technical":
            macd = indicators.get("macd") or {}
            hist = _as_float(macd.get("histogram"))
            sign = 1 if hist and hist > 0 else (-1 if hist and hist < 0 else 0)
        else:
            digest = sum(ord(c) for c in agent_id)
            sign = 1 if digest % 3 == 0 else (-1 if digest % 3 == 1 else 0)
        direction = Direction.UP if sign > 0 else Direction.DOWN if sign < 0 else Direction.NEUTRAL
        vol = _as_float((indicators.get("realized_volatility") or {}).get("5")) or 0.0005
        expected = sign * max(0.0005, min(0.004, (abs(r5 or r60 or 0.0) * 0.35) + vol * 0.15))
        confidence = 0.58 if sign else 0.42
        return {
            "direction": direction.value,
            "expected_return": round(expected, 8),
            "confidence": confidence,
            "expected_volatility": round(max(0.0002, vol * 1.2), 8),
            "key_evidence": [
                f"Fake {agent_id}: 5s return={r5}, 60s return={r60}, realized_vol={vol}",
            ],
            "counter_evidence": [
                "Synthetic/fake model output; not a real market forecast.",
            ],
            "invalidation_conditions": [
                "Price moves against the expected direction beyond one expected volatility unit.",
            ],
            "reasoning_summary": f"Deterministic fake {agent_id} response for offline verification.",
        }

    def _role(self, meta: dict[str, Any]) -> dict[str, Any]:
        role_id = str(meta.get("role_id", "role"))
        snapshot = meta.get("snapshot") or {}
        returns = snapshot.get("returns") or {}
        indicators = snapshot.get("indicators") or {}
        r5 = _as_float(returns.get("5s"))
        r60 = _as_float(returns.get("60s"))
        # Default directional sign by role family.
        if "contrarian" in role_id or "mean_reversion" in role_id:
            base = r5 if r5 is not None else r60
            sign = -1 if base and base > 0 else (1 if base and base < 0 else 0)
        elif "risk" in role_id:
            sign = 0
        elif "volatility" in role_id:
            sign = 0
        else:
            base = r5 if r5 is not None else r60
            sign = 1 if base and base > 0 else (-1 if base and base < 0 else 0)
        direction = Direction.UP if sign > 0 else Direction.DOWN if sign < 0 else Direction.NEUTRAL
        vol = _as_float((indicators.get("realized_volatility") or {}).get("5")) or 0.0005
        score = 0.6 if sign else 0.4
        signals = []
        # Generic signal per role.
        signals.append(
            {
                "signal_id": f"{role_id}_primary",
                "condition": "short-horizon return sign",
                "detected": sign != 0,
                "strength": 0.7 if sign else 0.3,
            }
        )
        return {
            "role_id": role_id,
            "choice": direction.value,
            "score": round(score, 6),
            "signals": signals,
        }

    def _integrate(self, meta: dict[str, Any]) -> dict[str, Any]:
        roles = meta.get("role_outputs") or []
        buys = sum(1 for r in roles if r.get("choice") == "UP")
        sells = sum(1 for r in roles if r.get("choice") == "DOWN")
        if buys > sells:
            decision = "BUY"
        elif sells > buys:
            decision = "SELL"
        else:
            decision = "HOLD"
        return {
            "decision": decision,
            "confidence": 0.6,
            "reasoning_summary": f"Integrated from {len(roles)} roles: {buys} UP / {sells} DOWN.",
        }

    def _audit(self, meta: dict[str, Any]) -> dict[str, Any]:
        return {"proposals": [], "reasoning_summary": "fake audit: no changes"}

    def _post_eval(self, meta: dict[str, Any]) -> dict[str, Any]:
        role_outputs = meta.get("role_outputs") or []
        verdicts = []
        for ro in role_outputs:
            for sig in ro.get("signals", []):
                verdicts.append(
                    {
                        "role_id": ro.get("role_id", ""),
                        "signal_id": sig.get("signal_id", ""),
                        "verdict": "YES" if sig.get("detected") else "NO",
                        "evidence": "fake evaluation",
                    }
                )
        return {"verdicts": verdicts}

    def _aggregate(self, meta: dict[str, Any]) -> dict[str, Any]:
        agg = meta.get("aggregates") or {}
        outputs = meta.get("agent_outputs") or []
        direction = str(agg.get("direction", "NEUTRAL"))
        evidence = []
        for output in outputs[:3]:
            for item in output.get("key_evidence", [])[:1]:
                evidence.append(f"{output.get('agent_id', 'agent')}: {item}")
        return {
            "direction": direction,
            "expected_return": float(agg.get("expected_return", 0.0)),
            "confidence": float(agg.get("confidence", 0.0)),
            "expected_volatility": float(agg.get("expected_volatility", 0.0005)),
            "agreement": float(agg.get("agreement", 0.0)),
            "consensus_evidence": evidence,
            "conflicting_evidence": [],
            "uncertainty": "Fake aggregator: uncertainty is not independently estimated.",
            "reasoning_summary": "Deterministic fake aggregation of the supplied agent outputs.",
        }

    async def close(self) -> None:
        self._closed = True


def _as_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def make_llm_attempt_recorder(db: Any, run_id: str) -> Callable[[dict[str, Any]], None]:
    """Persist one llm_calls row per server-rejected json_schema attempt.

    The chat client does not hold a database handle; callers opt in by
    building this recorder and handing it to ``make_chat_client``.  Every
    recorder failure is swallowed (with a log) so a bookkeeping hiccup can
    never break the prediction pipeline.
    """

    def _record(row: dict[str, Any]) -> None:
        try:
            db.save_llm_call(
                run_id=run_id,
                session_id=None,
                purpose=str(row.get("purpose") or "unknown"),
                agent_id=None,
                provider=str(row.get("provider") or "openai_compat"),
                model=str(row.get("model") or ""),
                endpoint=row.get("endpoint"),
                request_json=str(row.get("request_json") or ""),
                prompt_sha256=None,
                started_at_ns=int(row.get("started_at_ns") or 0),
                finished_at_ns=int(row.get("finished_at_ns") or 0),
                latency_ms=float(row.get("latency_ms") or 0.0),
                attempt=int(row.get("attempt") or 1),
                http_status=row.get("http_status"),
                success=False,
                error=row.get("error"),
                raw_response=str(row.get("response_text") or ""),
                parsed=None,
                usage=None,
                parse_status="failed",
                request_id=None,
                prompt_bytes=row.get("prompt_bytes"),
            )
        except Exception:
            logger.exception("failed to record rejected json_schema attempt")

    return _record


def make_chat_client(
    config: LLMConfig,
    seed: int | None = None,
    recorder: Callable[[dict[str, Any]], None] | None = None,
) -> ChatClient:
    if config.provider == "fake":
        return FakeChatClient(config, seed=seed)
    return OpenAICompatChatClient(config, recorder=recorder)


__all__ = [
    "ChatClient",
    "ChatRequest",
    "FakeChatClient",
    "OpenAICompatChatClient",
    "make_chat_client",
    "make_llm_attempt_recorder",
    "AGENT_OUTPUT_SCHEMA",
    "AGGREGATOR_OUTPUT_SCHEMA",
]
