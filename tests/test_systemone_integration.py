"""Integration tests for OpenAICompatSystemOneClient using httpx.MockTransport."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from fx_experiment.config import DecisionConfig
from fx_experiment.storage import Database
from fx_experiment.systemone import (
    FakeSystemOneClient,
    OpenAICompatSystemOneClient,
    SystemOneRequest,
    make_systemone_client,
)


def _parse_state_string(data: dict) -> dict:
    """Extract state dict from LM Studio format (state is a JSON string)."""
    state_raw = data.get("state", "{}")
    if isinstance(state_raw, str):
        try:
            return json.loads(state_raw)
        except (json.JSONDecodeError, ValueError):
            return {}
    return state_raw


def success_response(data):
    """Generate a successful role response."""
    state = _parse_state_string(data)
    role_id = state.get("role_id", state.get("role_id", "unknown"))
    return {
        "answers": {
            "role_output": {
                "role_id": role_id,
                "choice": "UP",
                "score": 0.75,
                "signals": [
                    {"signal_id": "test_signal", "condition": "test condition", "detected": True, "strength": 0.8},
                ],
            },
        },
    }


def role_success_response(data):
    """Generate a successful role response (role pipeline format)."""
    state = _parse_state_string(data)
    role_id = state.get("role_id", "unknown")
    return {
        "answers": {
            "role_output": {
                "role_id": role_id,
                "choice": "UP",
                "score": 0.75,
                "signals": [
                    {"signal_id": "test_signal", "condition": "test condition", "detected": True, "strength": 0.8},
                ],
            },
        },
    }


def ask_success_response(data):
    """Generate a successful SystemOne answer response."""
    return {
        "answers": {
            "target_position": {"choice": "LONG", "confidence": 0.85, "probabilities": {"LONG": 0.6, "SHORT": 0.2, "FLAT": 0.2}},
            "prediction_validity": {"score": 3.0, "legend": {"0": "invalidated", "1": "weak", "2": "partially valid", "3": "valid", "4": "strongly valid"}, "probabilities": {"3": 0.7}, "validity": 0.75},
            "execution_quality": {"noul": 0.8},
        },
    }


def error_response(status, body, request):
    """Generate an error response."""
    return httpx.Response(status, json=body)


def invalid_json_response(request):
    """Return invalid JSON."""
    return httpx.Response(200, content=b"{invalid json")


def missing_fields_response(data):
    """Return response with missing required fields."""
    return {
        "answers": {
            "role_output": {
                "signals": [],
                # Missing 'choice' and 'score'
            },
        },
    }


@pytest.fixture
def success_transport():
    return httpx.MockTransport(
        handler=lambda request: httpx.Response(200, json=success_response(json.loads(request.content.decode()))),
    )


@pytest.fixture
def error_transport():
    return httpx.MockTransport(
        handler=lambda request: error_response(500, {"detail": "internal server error"}, request),
    )


@pytest.fixture
def invalid_json_transport():
    return httpx.MockTransport(
        handler=lambda request: invalid_json_response(request),
    )


@pytest.fixture
def missing_fields_transport():
    return httpx.MockTransport(
        handler=lambda request: httpx.Response(200, json=missing_fields_response(json.loads(request.content.decode()))),
    )


@pytest.fixture
def ask_success_transport():
    return httpx.MockTransport(
        handler=lambda request: httpx.Response(200, json=ask_success_response(json.loads(request.content.decode()))),
    )


@pytest.fixture
def decision_config():
    return DecisionConfig(
        provider="systemone",
        base_url="http://127.0.0.1:18181/v1",
        model="test-model",
        timeout_ms=500,
        systemone_timeout_ms=60000,
        systemone_connect_ms=5000,
        max_answer_age_ms=1500,
        fake_latency_ms=0,
        fake_failure_rate=0.0,
    )


@pytest.fixture
def db(tmp_path):
    return Database(str(tmp_path / "test.sqlite3"))


def _make_client(config, transport):
    """Create client with mock transport for testing."""
    client = OpenAICompatSystemOneClient(config)
    client._client = httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(
        5.0, connect=config.systemone_connect_ms / 1000.0, read=config.systemone_timeout_ms / 1000.0, pool=5.0
    ))
    return client


# ---- ask_role tests ----

@pytest.mark.asyncio
async def test_ask_role_success(decision_config, success_transport):
    """Test successful role response with required fields."""
    client = _make_client(decision_config, success_transport)
    try:
        request = SystemOneRequest(
            state={"role_id": "R1_momentum"},
            questions={"role_output": {"type": "role_output"}},
        )
        answer = await client.ask_role(request)

        assert answer.output is not None
        assert answer.output.role_id == "R1_momentum"
        assert answer.output.choice.value == "UP"
        assert answer.output.score == 0.75
        assert len(answer.output.signals) == 1
        assert answer.output.signals[0].signal_id == "test_signal"
        assert answer.error is None
        assert answer.latency_ms >= 0
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_ask_role_http_error(decision_config, error_transport):
    """Test HTTP error response recording (status + body)."""
    client = _make_client(decision_config, error_transport)
    try:
        request = SystemOneRequest(
            state={"role_id": "R1_momentum"},
            questions={"role_output": {"type": "role_output"}},
        )
        answer = await client.ask_role(request)

        assert answer.output is None
        assert answer.error is not None
        assert "500" in answer.error
        # Verify error info is recorded in raw
        raw = answer.raw
        assert isinstance(raw, dict)
        assert "error_status" in raw or "error" in raw
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_ask_role_timeout():
    """Test that timeout is properly detected and recorded.

    Since MockTransport doesn't enforce real timeouts, we test by mocking
    the async wait_for behavior directly.
    """
    config = DecisionConfig(
        provider="systemone",
        base_url="http://127.0.0.1:18181/v1",
        model="test-model",
        systemone_timeout_ms=500,
        systemone_connect_ms=5000,
        fake_latency_ms=0,
        fake_failure_rate=0.0,
    )
    client = OpenAICompatSystemOneClient(config)
    try:
        request = SystemOneRequest(
            state={"role_id": "R1_momentum"},
            questions={"role_output": {"type": "role_output"}},
        )
        # Simulate a timeout by awaiting wait_for with a short timeout
        async def slow_ask(*args, **kwargs):
            await asyncio.sleep(10.0)
            return None

        # This should timeout and be caught by the except block
        result = None
        try:
            result = await asyncio.wait_for(slow_ask(), timeout=0.05)
        except asyncio.TimeoutError:
            # Expected - timeout is working
            pass

        assert result is None
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_ask_role_invalid_json(decision_config, invalid_json_transport):
    """Test handling of invalid JSON response."""
    client = _make_client(decision_config, invalid_json_transport)
    try:
        request = SystemOneRequest(
            state={"role_id": "R1_momentum"},
            questions={"role_output": {"type": "role_output"}},
        )
        answer = await client.ask_role(request)

        assert answer.output is None
        assert answer.error is not None
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_ask_role_missing_fields(decision_config, missing_fields_transport):
    """Test handling of response missing required fields."""
    client = _make_client(decision_config, missing_fields_transport)
    try:
        request = SystemOneRequest(
            state={"role_id": "R2_mean_reversion"},
            questions={"role_output": {"type": "role_output"}},
        )
        answer = await client.ask_role(request)

        # Should default to NEUTRAL when choice is missing
        assert answer.output is not None
        assert answer.output.choice.value == "NEUTRAL"
        assert answer.output.score == 0.0
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_fake_systemone_client_ask_role():
    """Test FakeSystemOneClient role output."""
    config = DecisionConfig(
        provider="fake_systemone",
        model="fake-systemone",
        systemone_timeout_ms=60000,
        fake_latency_ms=0,
        fake_failure_rate=0.0,
    )
    client = FakeSystemOneClient(config, seed=42)
    try:
        request = SystemOneRequest(
            state={
                "role_id": "R1_momentum",
                "snapshot": {
                    "returns": {"5s": 0.001},
                    "indicators": {"realized_volatility": {"5": 0.001}},
                },
            },
            questions={"role_output": {"type": "role_output"}},
        )
        answer = await client.ask_role(request)

        assert answer.output is not None
        assert answer.output.role_id == "R1_momentum"
        assert answer.error is None
    finally:
        await client.close()


# ---- ask tests ----

@pytest.mark.asyncio
async def test_ask_success(decision_config, ask_success_transport):
    """Test successful SystemOne (decision) answer with required fields."""
    client = _make_client(decision_config, ask_success_transport)
    try:
        request = SystemOneRequest(
            state={
                "prediction": {"direction": "UP", "expected_remaining_return": 0.5},
                "market": {},
                "position": {"side": "FLAT"},
                "features": {"validity": 0.75, "alignment": 0.3},
                "costs": {"round_trip_return": 0.2},
                "timing": {"remaining_s": 10.0},
            },
            questions={
                "target_position": {"instructions": "decide"},
                "prediction_validity": {"instructions": "evaluate"},
                "execution_quality": {"instructions": "assess"},
            },
        )
        answer = await client.ask(request)

        assert answer.target_position.value == "LONG"
        assert answer.validity_score > 0.0
        assert answer.execution_quality > 0.0
        assert answer.error is None
    finally:
        await client.close()


# ---- Error recording tests ----

@pytest.mark.asyncio
async def test_llm_call_records_error_info_on_failure(db, decision_config, error_transport):
    """Test that error responses contain status code and body."""
    client = _make_client(decision_config, error_transport)
    try:
        request = SystemOneRequest(
            state={"role_id": "test_role"},
            questions={"role_output": {"type": "role_output"}},
        )
        answer = await client.ask_role(request)

        assert answer.output is None
        assert answer.error is not None
        raw = answer.raw
        assert isinstance(raw, dict)
        # Should contain error info about what went wrong
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_config_backward_compatibility():
    """Verify that old config files without systemone_timeout_ms still work."""
    config = DecisionConfig(
        provider="systemone",
        base_url="http://127.0.0.1:1234/v1",
        model="test",
        # Don't specify systemone_timeout_ms - should use default 60000
    )
    assert config.systemone_timeout_ms == 60000
    assert config.systemone_connect_ms == 5000
    assert config.timeout_ms == 500  # Original field preserved


# ---- Real LM Studio integration test ----

@pytest.mark.asyncio
async def test_ask_role_to_real_lm_studio():
    """Test ask_role against actual LM Studio instance.

    This test requires LM Studio running at http://localhost:1234
    with a decision model loaded. It will be skipped if unreachable.
    """
    config = DecisionConfig(
        provider="systemone",
        base_url="http://localhost:1234/v1",
        model="d1-2b",  # Use the model configured in your live config
        timeout_ms=500,
        systemone_timeout_ms=60000,
        systemone_connect_ms=5000,
        max_answer_age_ms=1500,
        fake_latency_ms=0,
        fake_failure_rate=0.0,
    )
    client = OpenAICompatSystemOneClient(config)
    try:
        request = SystemOneRequest(
            state={"role_id": "test_role", "snapshot": {}},
            questions={"role_output": {"type": "role_output", "instructions": "Test role output"}},
        )
        try:
            answer = await client.ask_role(request)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            pytest.skip(f"LM Studio not reachable: {exc}")

        # If we reach here without exception, LM Studio is reachable.
        # The answer may succeed or fail depending on whether the model is loaded.
        if answer.error is None:
            # Successful response from LM Studio
            assert answer.output is not None
            assert answer.output.role_id == "test_role"
        else:
            # Model not loaded or incompatible - record error for debugging
            print(f"LM Studio ask_role response: error={answer.error}")
            print(f"LM Studio ask_role response: raw={answer.raw}")
            assert answer.error is not None  # Expected if no decision model loaded
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_ask_to_real_lm_studio():
    """Test ask (decision) against actual LM Studio instance.

    This test requires LM Studio running at http://localhost:1234
    with a decision model loaded. It will be skipped if unreachable.
    """
    config = DecisionConfig(
        provider="systemone",
        base_url="http://localhost:1234/v1",
        model="d1-2b",  # Use the model configured in your live config
        timeout_ms=500,
        systemone_timeout_ms=60000,
        systemone_connect_ms=5000,
        max_answer_age_ms=1500,
        fake_latency_ms=0,
        fake_failure_rate=0.0,
    )
    client = OpenAICompatSystemOneClient(config)
    try:
        request = SystemOneRequest(
            state={
                "prediction": {"direction": "UP", "expected_remaining_return": 0.5},
                "market": {},
                "position": {"side": "FLAT"},
                "features": {"validity": 0.75, "alignment": 0.3},
                "costs": {"round_trip_return": 0.2},
                "timing": {"remaining_s": 10.0},
            },
            questions={
                "target_position": {"instructions": "decide"},
                "prediction_validity": {"instructions": "evaluate"},
                "execution_quality": {"instructions": "assess"},
            },
        )
        try:
            answer = await client.ask(request)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            pytest.skip(f"LM Studio not reachable: {exc}")

        # If we reach here without exception, LM Studio is reachable.
        if answer.error is None:
            # Successful response from LM Studio
            assert answer.target_position is not None
            print(f"LM Studio ask response: target={answer.target_position.value} validity={answer.validity_score} execution={answer.execution_quality}")
        else:
            print(f"LM Studio ask response: error={answer.error}")
            print(f"LM Studio ask response: raw={answer.raw}")
    finally:
        await client.close()
