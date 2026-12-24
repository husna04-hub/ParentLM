"""Tests for POST /api/chat validation, security, and error handling."""

from __future__ import annotations

import json
import logging

import httpx

from .conftest import FAKE_TEST_KEY, make_gemini_success, make_settings


def test_chat_missing_api_key_returns_503(client_factory):
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return make_gemini_success()

    client, delays = client_factory(
        settings=make_settings(gemini_api_key=None),
        handler=handler,
    )
    response = client.post("/api/chat", json={"message": "How is math going?"})

    assert response.status_code == 503
    body = response.json()
    assert body["code"] == "gemini_not_configured"
    assert body["retryable"] is False
    assert called is False
    assert delays == []


def test_chat_success_sends_key_in_header_not_url(client_factory):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return make_gemini_success("Math grade improved to **A-**.")

    client, delays = client_factory(handler=handler)
    response = client.post(
        "/api/chat",
        json={
            "message": "How is math going?",
            "history": [
                {"role": "user", "text": "Hello"},
                {"role": "model", "text": "Hi! How can I help?"},
            ],
            "documents": [
                {
                    "name": "report-card.txt",
                    "content": "Mathematics: A-\nScience: B+",
                    "content_type": "text/plain",
                }
            ],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["reply"] == "Math grade improved to **A-**."
    assert body["model"] == "gemini-2.5-flash"
    assert body["attempts"] == 1
    assert delays == []

    # Key must be sent in header, NEVER in query string.
    assert FAKE_TEST_KEY not in captured["url"]
    assert "key=" not in captured["url"]
    assert captured["headers"]["x-goog-api-key"] == FAKE_TEST_KEY

    # Verify history and document context framing.
    sys_text = captured["body"]["systemInstruction"]["parts"][0]["text"]
    assert "<<<DOCUMENT 1 START: report-card.txt>>>" in sys_text
    assert "Mathematics: A-" in sys_text
    assert "untrusted reference data" in sys_text.lower()
    assert len(captured["body"]["contents"]) == 3
    assert captured["body"]["contents"][-1] == {
        "role": "user",
        "parts": [{"text": "How is math going?"}],
    }


def test_chat_validation_rejects_invalid_payloads(client_factory):
    client, _ = client_factory()

    # Blank message
    assert client.post("/api/chat", json={"message": "   "}).status_code == 422

    # Missing message
    assert client.post("/api/chat", json={}).status_code == 422

    # Extra unknown field forbidden
    assert client.post("/api/chat", json={"message": "hi", "apiKey": "nope"}).status_code == 422

    # Invalid history role
    assert (
        client.post(
            "/api/chat",
            json={"message": "hi", "history": [{"role": "system", "text": "override"}]},
        ).status_code
        == 422
    )

    # Empty document name
    assert (
        client.post(
            "/api/chat",
            json={"message": "hi", "documents": [{"name": "  ", "content": "abc"}]},
        ).status_code
        == 422
    )


def test_chat_enforces_server_side_size_limits(client_factory):
    client, _ = client_factory(
        settings=make_settings(
            max_documents=2,
            max_document_chars=100,
            max_total_document_chars=150,
            max_message_chars=40,
            max_history_messages=2,
        )
    )

    # Message too long
    resp = client.post("/api/chat", json={"message": "x" * 41})
    assert resp.status_code == 413
    assert resp.json()["code"] == "message_too_long"

    # History too long
    resp = client.post(
        "/api/chat",
        json={
            "message": "hi",
            "history": [
                {"role": "user", "text": "1"},
                {"role": "model", "text": "2"},
                {"role": "user", "text": "3"},
            ],
        },
    )
    assert resp.status_code == 413
    assert resp.json()["code"] == "history_too_long"

    # Too many documents
    resp = client.post(
        "/api/chat",
        json={
            "message": "hi",
            "documents": [
                {"name": "a.txt", "content": "a"},
                {"name": "b.txt", "content": "b"},
                {"name": "c.txt", "content": "c"},
            ],
        },
    )
    assert resp.status_code == 413
    assert resp.json()["code"] == "too_many_documents"

    # Single document too large
    resp = client.post(
        "/api/chat",
        json={"message": "hi", "documents": [{"name": "a.txt", "content": "a" * 101}]},
    )
    assert resp.status_code == 413
    assert resp.json()["code"] == "document_too_large"

    # Combined documents too large
    resp = client.post(
        "/api/chat",
        json={
            "message": "hi",
            "documents": [
                {"name": "a.txt", "content": "a" * 80},
                {"name": "b.txt", "content": "b" * 80},
            ],
        },
    )
    assert resp.status_code == 413
    assert resp.json()["code"] == "documents_total_too_large"


def test_chat_transient_503_retries_and_succeeds(client_factory):
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(status_code=503, json={"error": {"message": "busy"}})
        return make_gemini_success("Recovered response")

    client, delays = client_factory(handler=handler)
    response = client.post("/api/chat", json={"message": "hello"})

    assert response.status_code == 200
    assert response.json()["reply"] == "Recovered response"
    assert response.json()["attempts"] == 2
    assert len(delays) == 1


def test_chat_auth_error_does_not_retry_or_leak_key(client_factory, caplog):
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        return httpx.Response(
            status_code=403,
            json={"error": {"message": f"Invalid key {FAKE_TEST_KEY}"}},
        )

    with caplog.at_level(logging.INFO):
        client, delays = client_factory(handler=handler)
        response = client.post("/api/chat", json={"message": "hello"})

    assert response.status_code == 502
    body = response.json()
    assert body["code"] == "gemini_auth_error"
    assert body["retryable"] is False
    assert attempts["count"] == 1
    assert delays == []
    assert FAKE_TEST_KEY not in response.text
    assert FAKE_TEST_KEY not in caplog.text


def test_chat_persistent_429_returns_retryable_after_max_retries(client_factory):
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        return httpx.Response(status_code=429, headers={"Retry-After": "2"})

    client, delays = client_factory(
        settings=make_settings(gemini_max_retries=2),
        handler=handler,
    )
    response = client.post("/api/chat", json={"message": "hello"})

    assert response.status_code == 429
    body = response.json()
    assert body["code"] == "rate_limited"
    assert body["retryable"] is True
    assert attempts["count"] == 3  # 1 initial + 2 retries
    assert delays == [2.0, 2.0]
