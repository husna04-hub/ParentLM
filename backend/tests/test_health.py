"""Tests for health, readiness, security headers, CORS, and frontend serving."""

from __future__ import annotations

from .conftest import FAKE_TEST_KEY, make_settings


def test_health_configured(client_factory):
    client, _ = client_factory(settings=make_settings(gemini_api_key=FAKE_TEST_KEY))
    response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "ParentLM API"
    assert body["gemini_configured"] is True
    assert body["model"] == "gemini-2.5-flash"
    assert "timestamp" in body
    assert FAKE_TEST_KEY not in response.text
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"


def test_health_unconfigured(client_factory):
    client, _ = client_factory(settings=make_settings(gemini_api_key=None))
    response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["gemini_configured"] is False


def test_readiness_when_configured(client_factory):
    client, _ = client_factory(settings=make_settings(gemini_api_key=FAKE_TEST_KEY))
    response = client.get("/api/health/ready")

    assert response.status_code == 200
    body = response.json()
    assert body["ready"] is True
    assert body["gemini_configured"] is True


def test_readiness_when_missing_api_key(client_factory):
    client, _ = client_factory(settings=make_settings(gemini_api_key=None))
    response = client.get("/api/health/ready")

    assert response.status_code == 503
    body = response.json()
    assert body["ready"] is False
    assert body["gemini_configured"] is False
    assert "GEMINI_API_KEY" in body["detail"]


def test_serves_existing_frontend_index(client_factory):
    client, _ = client_factory()
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "ParentLM" in response.text
    assert "dompurify" in response.text.lower()
    assert "api-key-input" not in response.text
    assert "generativelanguage.googleapis.com" not in response.text
    assert "your child" not in response.text.lower()
    assert "my child" not in response.text.lower()


def test_cors_allows_configured_origin_and_blocks_unknown(client_factory):
    client, _ = client_factory(
        settings=make_settings(cors_origins=["http://127.0.0.1:5500"])
    )

    allowed = client.options(
        "/api/chat",
        headers={
            "Origin": "http://127.0.0.1:5500",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert allowed.headers.get("access-control-allow-origin") == "http://127.0.0.1:5500"

    blocked = client.options(
        "/api/chat",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert blocked.headers.get("access-control-allow-origin") is None
