from __future__ import annotations

import asyncio
import json
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from .config import DecisionConfig
from .models import RoleOutput, RoleSignal, SystemOneAnswer, TargetPosition, now_ns


@dataclass(slots=True)
class SystemOneRequest:
    state: dict[str, Any]
    questions: dict[str, Any]
    prediction_id: str | None = None
    context_hash: str = ""


@dataclass(slots=True)
class SystemOneRoleAnswer:
    output: RoleOutput | None
    raw: dict[str, Any]
    latency_ms: float
    error: str | None = None
    parse_status: str = "ok"
    """'ok' when a role output was parsed; 'failed' when the response was not."""


class SystemOneClient(Protocol):
    provider_name: str
    model: str
    endpoint: str

    async def ask(self, request: SystemOneRequest) -> SystemOneAnswer: ...

    async def ask_role(self, request: SystemOneRequest) -> SystemOneRoleAnswer: ...

    async def close(self) -> None: ...


def systemone_endpoint(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1/systemone"):
        return base
    if base.endswith("/v1"):
        return f"{base}/systemone"
    return f"{base}/v1/systemone"


class OpenAICompatSystemOneClient:
    provider_name = "systemone"

    def __init__(self, config: DecisionConfig) -> None:
        self.config = config
        self.model = config.model
        self.endpoint = systemone_endpoint(config.base_url)
        connect_s = config.systemone_connect_ms / 1000.0
        read_s = config.systemone_timeout_ms / 1000.0
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(5.0, connect=connect_s, read=read_s, pool=5.0)
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.config.api_key_env, "")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    async def ask(self, request: SystemOneRequest) -> SystemOneAnswer:
        started = time.monotonic()
        state = request.state or {}
        # Build LM Studio-compatible payload: state must be a string,
        # questions must be flat with type/criteria/instructions.
        prediction = state.get("prediction") or {}
        market = state.get("market") or {}
        position = state.get("position") or {}
        features = state.get("features") or {}
        costs = state.get("costs") or {}
        timing = state.get("timing") or {}
        state_str = json.dumps({
            "prediction": prediction,
            "market": market,
            "position": position,
            "features": features,
            "costs": costs,
            "timing": timing,
        }, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        questions: dict[str, dict[str, Any]] = {}
        q = request.questions
        # Build three flat questions matching SystemOne API types:
        #   target_position (choice), prediction_validity (score), execution_quality (noul)
        if "target_position" in q:
            tq = q["target_position"]
            questions["target_position"] = {
                "type": "choice",
                "criteria": {"LONG": "go long", "SHORT": "go short", "FLAT": "stay flat"},
                "instructions": tq.get("instructions", ""),
            }
        if "prediction_validity" in q:
            pq = q.get("prediction_validity")
            if isinstance(pq, dict):
                questions["prediction_validity"] = {
                    "type": "score",
                    "criteria": ["invalidated", "weak", "partially valid", "valid", "strongly valid"],
                    "instructions": pq.get("instructions", ""),
                }
        if "execution_quality" in q:
            eq = q.get("execution_quality")
            if isinstance(eq, dict):
                questions["execution_quality"] = {
                    "type": "noul",
                    "instructions": eq.get("instructions", ""),
                }
        if not questions:
            questions = {"unknown": {"type": "score", "instructions": str(request.questions)}}

        payload = {
            "model": self.model,
            "state": state_str,
            "questions": questions,
        }
        try:
            response = await self._client.post(self.endpoint, json=payload, headers=self._headers())
            response.raise_for_status()
            body = response.json()
            answers = body.get("answers") or {}
            # LM Studio returns flat answers keyed by question_id
            choice_answer = answers.get("target_position") or {}
            choice = str(choice_answer.get("choice", "FLAT")).upper()
            try:
                target = TargetPosition(choice)
            except ValueError:
                target = TargetPosition.FLAT
            validity_answer = answers.get("prediction_validity") or {}
            validity_score_val = float(validity_answer.get("score", validity_answer.get("validity", 0.0)))
            legend = validity_answer.get("legend") or {}
            levels = max(1, len(legend) - 1)
            validity = max(0.0, min(1.0, validity_score_val / levels)) if levels else 0.0
            execution_answer = answers.get("execution_quality") or {}
            execution = max(0.0, min(1.0, float(execution_answer.get("noul", 0.0))))
            return SystemOneAnswer(
                target_position=target,
                validity_score=validity,
                execution_quality=execution,
                choice_probabilities={
                    str(k): float(v) for k, v in (choice_answer.get("probabilities") or {}).items()
                },
                choice_confidence=float(choice_answer.get("confidence", 0.0)),
                validity_probabilities={
                    str(k): float(v) for k, v in (validity_answer.get("probabilities") or {}).items()
                },
                created_at_ns=now_ns(),
                latency_ms=(time.monotonic() - started) * 1000,
                model=str(body.get("model", self.model)),
                raw=body,
                prediction_id=request.prediction_id,
                context_hash=request.context_hash,
            )
        except httpx.HTTPStatusError as exc:
            status_code = getattr(exc, "response", None)
            try:
                raw_body = status_code.json() if status_code is not None else {}
            except (ValueError, TypeError):
                raw_body = {}
            if isinstance(raw_body, dict):
                body_str = json.dumps(raw_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)[:4000]
            else:
                body_str = str(raw_body)[:4000]
            return SystemOneAnswer(
                target_position=TargetPosition.FLAT,
                validity_score=0.0,
                execution_quality=0.0,
                created_at_ns=now_ns(),
                latency_ms=(time.monotonic() - started) * 1000,
                model=self.model,
                raw={"error_status": getattr(exc, "response", None), "error_body": body_str},
                error=f"HTTP {getattr(exc, 'response', None).status_code}: {exc}",
                prediction_id=request.prediction_id,
                context_hash=request.context_hash,
            )
        except (ValueError, TypeError, KeyError) as exc:
            return SystemOneAnswer(
                target_position=TargetPosition.FLAT,
                validity_score=0.0,
                execution_quality=0.0,
                created_at_ns=now_ns(),
                latency_ms=(time.monotonic() - started) * 1000,
                model=self.model,
                raw={"error": f"{type(exc).__name__}: {exc}"},
                error=f"{type(exc).__name__}: {exc}",
                prediction_id=request.prediction_id,
                context_hash=request.context_hash,
            )

    async def ask_role(self, request: SystemOneRequest) -> SystemOneRoleAnswer:
        started = time.monotonic()
        state = request.state or {}
        role_id = str(state.get("role_id", "unknown"))
        # Build LM Studio-compatible payload: state must be a string,
        # questions must be flat with type/criteria/instructions.
        snapshot_json = json.dumps(state.get("snapshot", {}), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        questions: dict[str, dict[str, Any]] = {}
        if "role_output" in request.questions:
            q = request.questions["role_output"]
            questions["role_output"] = {
                "type": "choice",
                "criteria": {"UP": "buy/long signal", "NEUTRAL": "no clear signal", "DOWN": "sell/short signal"},
                "instructions": q.get("instructions", ""),
            }
        else:
            questions = {"unknown": {"type": "score", "instructions": str(request.questions)}}

        # Build a minimal state string with role context for the decision model.
        state_str = json.dumps(
            {"role_id": role_id, "snapshot": json.loads(snapshot_json)},
            separators=(",", ":"),
        )
        payload = {
            "model": self.model,
            "state": state_str,
            "questions": questions,
        }
        try:
            response = await self._client.post(self.endpoint, json=payload, headers=self._headers())
            response.raise_for_status()
            body = response.json()
            answers = body.get("answers") or {}
            role_answer = answers.get("role_output") or {}
            if not isinstance(role_answer, dict) or not role_answer:
                return SystemOneRoleAnswer(
                    output=None,
                    raw=body,
                    latency_ms=(time.monotonic() - started) * 1000,
                    error="role_output missing from System One response",
                    parse_status="failed",
                )
            role_id = str(state.get("role_id", role_answer.get("role_id", role_id)))
            choice_raw = str(role_answer.get("choice", "NEUTRAL")).upper()
            from .models import Direction

            try:
                choice = Direction(choice_raw)
            except ValueError:
                choice = Direction.NEUTRAL
            # LM Studio returns 'confidence' (float 0-1) and 'probabilities' dict.
            # Fall back to 'score' if present (legacy format).
            score = float(role_answer.get("score") or role_answer.get("confidence") or 0.0)
            probabilities = {
                str(key).upper(): float(value)
                for key, value in (role_answer.get("probabilities") or {}).items()
                if isinstance(value, (int, float))
            }
            signals_raw = role_answer.get("signals") or []
            signals = []
            for item in signals_raw:
                try:
                    signals.append(RoleSignal.model_validate(item))
                except Exception:
                    continue
            output = RoleOutput(
                role_id=role_id,
                choice=choice,
                score=score,
                signals=signals,
                probabilities=probabilities,
                parse_status="ok",
            )
            return SystemOneRoleAnswer(
                output=output,
                raw=body,
                latency_ms=(time.monotonic() - started) * 1000,
                error=None,
                parse_status="ok",
            )
        except httpx.HTTPStatusError as exc:
            resp = getattr(exc, "response", None)
            try:
                raw_body = resp.json() if resp is not None else {}
            except (ValueError, TypeError):
                raw_body = {}
            if isinstance(raw_body, dict):
                body_str = json.dumps(raw_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)[:4000]
            else:
                body_str = str(raw_body)[:4000]
            return SystemOneRoleAnswer(
                output=None,
                raw={"error_status": getattr(resp, "status_code", None), "error_body": body_str},
                latency_ms=(time.monotonic() - started) * 1000,
                error=f"HTTP {getattr(resp, 'status_code', None)}: {exc}",
                parse_status="failed",
            )
        except (ValueError, TypeError, KeyError) as exc:
            return SystemOneRoleAnswer(
                output=None,
                raw={"error": f"{type(exc).__name__}: {exc}"},
                latency_ms=(time.monotonic() - started) * 1000,
                error=f"{type(exc).__name__}: {exc}",
                parse_status="failed",
            )

    async def close(self) -> None:
        await self._client.aclose()


class FakeSystemOneClient:
    """Deterministic stand-in for a local System One decision model."""

    provider_name = "fake_systemone"
    endpoint = "fake://v1/systemone"

    def __init__(self, config: DecisionConfig, seed: int | None = None) -> None:
        self.config = config
        self.model = config.model
        self._rng = random.Random(seed if seed is not None else 0)

    async def ask(self, request: SystemOneRequest) -> SystemOneAnswer:
        started = time.monotonic()
        await asyncio.sleep(max(0, self.config.fake_latency_ms) / 1000.0)
        if self.config.fake_failure_rate > 0 and self._rng.random() < self.config.fake_failure_rate:
            return SystemOneAnswer(
                target_position=TargetPosition.FLAT,
                validity_score=0.0,
                execution_quality=0.0,
                created_at_ns=now_ns(),
                latency_ms=(time.monotonic() - started) * 1000,
                model=self.model,
                error="fake system one timeout",
                prediction_id=request.prediction_id,
                context_hash=request.context_hash,
            )
        state = request.state
        prediction = state.get("prediction") or {}
        market = state.get("market") or {}
        position = state.get("position") or {}
        direction = str(prediction.get("direction", "NEUTRAL")).upper()
        validity = float(state.get("features", {}).get("validity", 0.0))
        alignment = float(state.get("features", {}).get("alignment", 0.0))
        expected_remaining = float(prediction.get("expected_remaining_return", 0.0))
        cost = float(state.get("costs", {}).get("round_trip_return", 0.0))
        remaining = float(state.get("timing", {}).get("remaining_s", 0.0))
        current_side = str(position.get("side") or "").upper()
        edge = abs(expected_remaining) - cost
        execution = max(0.0, min(1.0, 0.5 + edge / max(1e-9, abs(expected_remaining) + cost)))
        target = TargetPosition.FLAT
        if direction in {"UP", "DOWN"} and remaining >= self.config.min_remaining_s and edge > 0:
            follow = TargetPosition.LONG if direction == "UP" else TargetPosition.SHORT
            fade = TargetPosition.SHORT if direction == "UP" else TargetPosition.LONG
            if validity >= 0.5 and alignment >= 0:
                target = follow
            elif validity < 0.45 and alignment < 0:
                target = fade
            elif current_side == follow.value and validity >= 0.4:
                target = follow
            elif current_side == fade.value and validity < 0.4:
                target = fade
        validity_levels = ["invalidated", "weak", "partially valid", "valid", "strongly valid"]
        score = max(0.0, min(4.0, validity * 4.0))
        probs = {str(i): 0.0 for i in range(5)}
        nearest = int(round(score))
        probs[str(nearest)] = 1.0
        choice_probs = {"LONG": 0.0, "SHORT": 0.0, "FLAT": 0.0}
        choice_probs[target.value] = 1.0
        return SystemOneAnswer(
            target_position=target,
            validity_score=validity,
            execution_quality=execution,
            choice_probabilities=choice_probs,
            choice_confidence=1.0 if target is not TargetPosition.FLAT else 0.6,
            validity_probabilities=probs,
            created_at_ns=now_ns(),
            latency_ms=(time.monotonic() - started) * 1000,
            model=self.model,
            raw={
                "answers": {
                    "target_position": {
                        "type": "choice",
                        "choice": target.value,
                        "probabilities": choice_probs,
                        "confidence": 1.0,
                    },
                    "prediction_validity": {
                        "type": "score",
                        "score": score,
                        "legend": {str(i): name for i, name in enumerate(validity_levels)},
                        "probabilities": probs,
                        "confidence": 1.0,
                    },
                    "execution_quality": {"type": "noul", "noul": execution},
                },
                "usage": {"input_tokens": len(json.dumps(state)), "output_tokens": 0},
                "fake": True,
            },
            prediction_id=request.prediction_id,
            context_hash=request.context_hash,
        )

    async def ask_role(self, request: SystemOneRequest) -> SystemOneRoleAnswer:
        started = time.monotonic()
        await asyncio.sleep(max(0, self.config.fake_latency_ms) / 1000.0)
        if self.config.fake_failure_rate > 0 and self._rng.random() < self.config.fake_failure_rate:
            return SystemOneRoleAnswer(
                output=None,
                raw={},
                latency_ms=(time.monotonic() - started) * 1000,
                error="fake system one timeout",
                parse_status="failed",
            )
        state = request.state or {}
        role_id = str(state.get("role_id", "role"))
        snapshot = state.get("snapshot") or {}
        returns = snapshot.get("returns") or {}
        indicators = snapshot.get("indicators") or {}
        r5 = None
        try:
            r5 = float(returns.get("5s"))
        except (TypeError, ValueError):
            r5 = None
        r60 = None
        try:
            r60 = float(returns.get("60s"))
        except (TypeError, ValueError):
            r60 = None

        if "contrarian" in role_id or "mean_reversion" in role_id:
            base = r5 if r5 is not None else r60
            sign = -1 if base and base > 0 else (1 if base and base < 0 else 0)
        elif "risk" in role_id or "volatility" in role_id:
            sign = 0
        else:
            base = r5 if r5 is not None else r60
            sign = 1 if base and base > 0 else (-1 if base and base < 0 else 0)
        from .models import Direction

        direction = Direction.UP if sign > 0 else Direction.DOWN if sign < 0 else Direction.NEUTRAL
        vol = 0.0005
        try:
            vol = float((indicators.get("realized_volatility") or {}).get("5")) or 0.0005
        except (TypeError, ValueError):
            vol = 0.0005
        score = 0.6 if sign else 0.4
        signals = [
            {
                "signal_id": f"{role_id}_primary",
                "condition": "short-horizon return sign",
                "detected": sign != 0,
                "strength": 0.7 if sign else 0.3,
            }
        ]
        probabilities = {
            "UP": 0.6 if sign > 0 else (0.2 if sign < 0 else 0.2),
            "DOWN": 0.6 if sign < 0 else (0.2 if sign > 0 else 0.2),
            "NEUTRAL": 0.2 if sign != 0 else 0.6,
        }
        output = RoleOutput(
            role_id=role_id,
            choice=direction,
            score=round(score, 6),
            signals=[RoleSignal.model_validate(s) for s in signals],
            probabilities=probabilities,
            parse_status="ok",
        )
        return SystemOneRoleAnswer(
            output=output,
            raw={"answers": {"role_output": output.model_dump(mode="json")}, "fake": True},
            latency_ms=(time.monotonic() - started) * 1000,
            error=None,
            parse_status="ok",
        )

    async def close(self) -> None:
        return None


def make_systemone_client(config: DecisionConfig, seed: int | None = None) -> SystemOneClient:
    if config.provider == "fake_systemone":
        return FakeSystemOneClient(config, seed=seed)
    return OpenAICompatSystemOneClient(config)


__all__ = [
    "FakeSystemOneClient",
    "OpenAICompatSystemOneClient",
    "SystemOneClient",
    "SystemOneRequest",
    "make_systemone_client",
    "systemone_endpoint",
]
