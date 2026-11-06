from __future__ import annotations

import json

import httpx
import pytest

from fx_experiment.config import LLMConfig
from fx_experiment.llm import ChatRequest, OpenAICompatChatClient

# The LM Studio-style server at REMOVED:1234 rejects grammars whose
# token table exceeds LOCALS_MAX_TABLE_GB ("schema or regex is too large",
# HTTP 400), e.g. string maxLength expansions. Wire schemas must stay small;
# see tests/test_wire_schemas.py.
ACCEPTED_TYPES = {"json_schema", "text"}
REJECTION_BODY = {"error": "'response_format.type' must be 'json_schema' or 'text'"}


def _request() -> ChatRequest:
    return ChatRequest(
        messages=[{"role": "user", "content": "hi"}],
        schema={"type": "object"},
        schema_name="test",
        temperature=0.7,
        max_tokens=100,
    )


def _ok_response(body: dict) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": body["model"],
            "choices": [{"message": {"role": "assistant", "content": "{}"}}],
            "usage": {},
        },
    )


def _client(handler, max_retries: int = 0) -> OpenAICompatChatClient:
    config = LLMConfig(provider="openai_compat", max_retries=max_retries)
    client = OpenAICompatChatClient(config)
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


def test_payload_never_sends_rejected_response_format_type():
    client = OpenAICompatChatClient(LLMConfig(provider="openai_compat"))
    for mode in ("json_schema", "json_object", "prompt"):
        payload = client._payload(_request(), mode)
        assert payload["response_format"]["type"] in ACCEPTED_TYPES, mode


@pytest.mark.asyncio
async def test_succeeds_when_server_accepts_json_schema():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        rf_type = body["response_format"]["type"]
        seen.append(rf_type)
        if rf_type not in ACCEPTED_TYPES:
            return httpx.Response(400, json=REJECTION_BODY)
        return _ok_response(body)

    client = _client(handler)
    response = await client.complete(_request())
    await client.close()
    assert seen == ["json_schema"]
    assert response.error is None
    assert response.http_status == 200


@pytest.mark.asyncio
async def test_falls_back_to_text_when_server_rejects_json_schema():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        rf_type = body["response_format"]["type"]
        seen.append(rf_type)
        if rf_type != "text":
            return httpx.Response(400, json=REJECTION_BODY)
        return _ok_response(body)

    client = _client(handler)
    response = await client.complete(_request())
    await client.close()
    assert "json_object" not in seen
    assert seen == ["json_schema", "text"]
    assert response.error is None
    assert response.parsed == {}
    assert response.attempts == 1  # shape correction is not a retry


@pytest.mark.asyncio
async def test_rejected_json_schema_attempt_is_recorded_and_logged(caplog):
    import logging

    seen: list[str] = []
    recorded: list[dict] = []
    rejection = {
        "error": {
            "message": "the schema or regex is too large: LOCALS_MAX_TABLE_GB",
            "type": "server_error",
            "code": "400",
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        rf_type = body["response_format"]["type"]
        seen.append(rf_type)
        if rf_type == "json_schema":
            return httpx.Response(400, json=rejection)
        return _ok_response(body)

    client = _client(handler)
    client.recorder = recorded.append
    with caplog.at_level(logging.WARNING, logger="fx_experiment.llm"):
        response = await client.complete(
            ChatRequest(
                messages=[{"role": "user", "content": "hi"}],
                schema={"type": "object"},
                schema_name="test",
                temperature=0.7,
                max_tokens=100,
                purpose="test",
            )
        )
    await client.close()

    assert seen == ["json_schema", "text"]
    assert response.http_status == 200
    assert len(recorded) == 1
    row = recorded[0]
    assert row["http_status"] == 400
    assert row["purpose"] == "test"
    assert row["attempt"] == 1
    assert "LOCALS_MAX_TABLE_GB" in row["error"]
    assert "json_schema" in row["request_json"]
    assert any("LOCALS_MAX_TABLE_GB" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_transient_500_does_not_record_attempt():
    recorded: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    client = _client(handler, max_retries=1)
    client.recorder = recorded.append
    response = await client.complete(_request())
    await client.close()
    assert response.http_status == 500
    assert recorded == []


@pytest.mark.asyncio
async def test_retries_same_shape_on_transient_500():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        rf_type = body["response_format"]["type"]
        seen.append(rf_type)
        if len(seen) == 1:
            return httpx.Response(500, json={"error": "boom"})
        return _ok_response(body)

    client = _client(handler, max_retries=1)
    response = await client.complete(_request())
    await client.close()
    assert seen == ["json_schema", "json_schema"]
    assert response.error is None
    assert response.attempts == 2  # transient retries do consume the budget


def test_payload_includes_thinking_disable_params_by_default():
    client = OpenAICompatChatClient(LLMConfig(provider="openai_compat"))
    payload = client._payload(_request(), "json_schema")
    assert payload.get("reasoning_effort") == "none"
    assert payload.get("chat_template_kwargs") == {"enable_thinking": False}


def test_payload_omits_thinking_params_when_disabled():
    client = OpenAICompatChatClient(
        LLMConfig(
            provider="openai_compat",
            reasoning_effort=None,
            chat_template_kwargs={},
        )
    )
    payload = client._payload(_request(), "json_schema")
    assert "reasoning_effort" not in payload
    assert "chat_template_kwargs" not in payload
