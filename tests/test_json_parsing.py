from __future__ import annotations

import json

import httpx
import pytest

from fx_experiment.config import LLMConfig
from fx_experiment.llm import (
    ChatRequest,
    OpenAICompatChatClient,
    _json_candidates,
    _parse_json_text,
)


def _request() -> ChatRequest:
    return ChatRequest(
        messages=[{"role": "user", "content": "hi"}],
        schema={"type": "object"},
        schema_name="test",
        temperature=0.0,
        max_tokens=100,
    )


@pytest.mark.parametrize(
    "text",
    [
        '{"decision": "BUY"}',
        'Here is my answer:\n{"decision": "BUY"}\nThanks!',
        '```json\n{"decision": "BUY"}\n```',
        'Sure. ```json\n{"decision": "BUY"}\n```\nThat is all.',
        '```\n{"decision": "BUY"}\n```',
        'prefix ```json\n{"decision": "BUY"}\n``` suffix ```json\n{"ignored": true}\n```',
    ],
)
def test_parse_json_handles_prose_and_fences(text: str):
    parsed, status = _parse_json_text(text)
    assert status == "ok"
    assert parsed == {"decision": "BUY"}


def test_parse_json_reports_empty_and_failed():
    assert _parse_json_text("") == (None, "empty")
    assert _parse_json_text("   ") == (None, "empty")
    parsed, status = _parse_json_text("no json here at all")
    assert parsed is None
    assert status == "failed"


def test_json_candidates_are_deduplicated():
    text = '{"a": 1}'
    candidates = _json_candidates(text)
    assert candidates[0] == text
    assert len(candidates) == len(set(candidates))


def _client(handler) -> OpenAICompatChatClient:
    client = OpenAICompatChatClient(LLMConfig(provider="openai_compat", max_retries=0))
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


def _response(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "mock",
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {},
        },
    )


@pytest.mark.asyncio
async def test_complete_parses_prose_wrapped_json_and_sets_status():
    client = _client(lambda request: _response('Here you go:\n{"decision": "SELL"}\nDone.'))
    response = await client.complete(_request())
    await client.close()
    assert response.parsed == {"decision": "SELL"}
    assert response.parse_ok is True
    assert response.parse_status == "ok"
    assert response.error is None


@pytest.mark.asyncio
async def test_complete_marks_unparseable_response_without_raising():
    client = _client(lambda request: _response("definitely not json"))
    response = await client.complete(_request())
    await client.close()
    assert response.parsed is None
    assert response.parse_ok is False
    assert response.parse_status == "failed"
    assert response.error is not None
