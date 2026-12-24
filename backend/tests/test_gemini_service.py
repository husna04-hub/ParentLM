"""Unit tests for GeminiService retry, backoff, and response parsing logic."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from backend.app.services.gemini_service import (
    GeminiAuthError,
    GeminiConfigurationError,
    GeminiRateLimitError,
    GeminiResponseError,
    GeminiService,
    GeminiUpstreamError,
    GeminiValidationError,
    _compute_backoff_delay,
)

from .conftest import make_gemini_success, make_settings


def test_missing_key_raises_configuration_error():
    service = GeminiService(make_settings(gemini_api_key=None))
    with pytest.raises(GeminiConfigurationError):
        asyncio.run(service.generate_reply(message="hello", history=[], documents=[]))


def test_exponential_backoff_growth_and_cap():
    d0 = _compute_backoff_delay(0, base_delay=1.0, max_delay=16.0)
    d1 = _compute_backoff_delay(1, base_delay=1.0, max_delay=16.0)
    d2 = _compute_backoff_delay(2, base_delay=1.0, max_delay=16.0)
    d_cap = _compute_backoff_delay(10, base_delay=1.0, max_delay=8.0)

    assert 1.0 <= d0 <= 1.1
    assert 2.0 <= d1 <= 2.2
    assert 4.0 <= d2 <= 4.4
    assert d_cap <= 8.0


def test_retry_after_header_capped_to_max_delay(noop_sleep):
    delays, sleep_fn = noop_sleep
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(status_code=429, headers={"Retry-After": "999"})
        return make_gemini_success("ok")

    service = GeminiService(
        make_settings(gemini_max_retries=2, gemini_retry_max_delay=5.0),
        transport=httpx.MockTransport(handler),
        sleep_fn=sleep_fn,
    )
    reply, attempts = asyncio.run(service.generate_reply(message="hi", history=[], documents=[]))
    assert reply == "ok"
    assert attempts == 2
    assert delays == [5.0]


@pytest.mark.parametrize(
    "status_code,expected_exc",
    [
        (400, GeminiValidationError),
        (401, GeminiAuthError),
        (403, GeminiAuthError),
        (404, GeminiUpstreamError),
        (422, GeminiValidationError),
    ],
)
def test_permanent_errors_never_retried(status_code, expected_exc, noop_sleep):
    delays, sleep_fn = noop_sleep
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(status_code=status_code, json={"error": {"message": "fail"}})

    service = GeminiService(
        make_settings(gemini_max_retries=3),
        transport=httpx.MockTransport(handler),
        sleep_fn=sleep_fn,
    )
    with pytest.raises(expected_exc) as exc_info:
        asyncio.run(service.generate_reply(message="hi", history=[], documents=[]))

    assert exc_info.value.retryable is False
    assert calls["count"] == 1
    assert delays == []


def test_timeout_retries_then_raises_504(noop_sleep):
    delays, sleep_fn = noop_sleep
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        raise httpx.ReadTimeout("timed out")

    service = GeminiService(
        make_settings(gemini_max_retries=2),
        transport=httpx.MockTransport(handler),
        sleep_fn=sleep_fn,
    )
    with pytest.raises(GeminiUpstreamError) as exc_info:
        asyncio.run(service.generate_reply(message="hi", history=[], documents=[]))

    assert exc_info.value.status_code == 504
    assert exc_info.value.retryable is True
    assert calls["count"] == 3
    assert len(delays) == 2


def test_connect_error_retries_then_succeeds(noop_sleep):
    delays, sleep_fn = noop_sleep
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] < 3:
            raise httpx.ConnectError("connection reset")
        return make_gemini_success("connected on 3rd try")

    service = GeminiService(
        make_settings(gemini_max_retries=3),
        transport=httpx.MockTransport(handler),
        sleep_fn=sleep_fn,
    )
    reply, attempts = asyncio.run(service.generate_reply(message="hi", history=[], documents=[]))
    assert reply == "connected on 3rd try"
    assert attempts == 3
    assert len(delays) == 2


def test_blocked_and_malformed_responses_not_retried(noop_sleep):
    delays, sleep_fn = noop_sleep

    for bad_response in [
        httpx.Response(status_code=200, json={"promptFeedback": {"blockReason": "SAFETY"}}),
        httpx.Response(status_code=200, json={"candidates": []}),
        httpx.Response(status_code=200, content=b"not-json"),
    ]:
        calls = {"count": 0}

        def handler(request: httpx.Request, resp=bad_response) -> httpx.Response:
            calls["count"] += 1
            return resp

        service = GeminiService(
            make_settings(gemini_max_retries=3),
            transport=httpx.MockTransport(handler),
            sleep_fn=sleep_fn,
        )
        with pytest.raises(GeminiResponseError):
            asyncio.run(service.generate_reply(message="hi", history=[], documents=[]))

        assert calls["count"] == 1

    assert delays == []
