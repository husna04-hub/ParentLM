"""Shared pytest fixtures for ParentLM backend tests."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Optional

import httpx
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.config import Settings
from backend.app.main import create_app


FAKE_TEST_KEY = "test-only-dummy-key-1234567890"


def make_settings(**overrides) -> Settings:
    """Create isolated Settings for tests without touching real .env files."""
    defaults = {
        "gemini_api_key": FAKE_TEST_KEY,
        "gemini_model": "gemini-2.5-flash",
        "gemini_api_base_url": "https://generativelanguage.googleapis.com/v1beta",
        "gemini_timeout_seconds": 10.0,
        "gemini_max_retries": 3,
        "gemini_retry_base_delay": 1.0,
        "gemini_retry_max_delay": 16.0,
        "max_documents": 5,
        "max_document_chars": 500,
        "max_total_document_chars": 1000,
        "max_message_chars": 200,
        "max_history_messages": 6,
        "cors_origins": ["http://127.0.0.1:5500", "http://localhost:8000"],
        "log_level": "INFO",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def make_gemini_success(text: str = "Your child is doing great in Math!") -> httpx.Response:
    return httpx.Response(
        status_code=200,
        json={
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": text}],
                    }
                }
            ]
        },
    )


@pytest.fixture
def noop_sleep() -> tuple[list[float], Callable]:
    """Capture sleep delays without actually waiting."""
    delays: list[float] = []

    async def _sleep(seconds: float) -> None:
        delays.append(seconds)

    return delays, _sleep


@pytest.fixture
def client_factory(noop_sleep):
    """Factory creating a TestClient with mocked Gemini transport."""
    delays, sleep_fn = noop_sleep

    def _build(
        *,
        settings: Optional[Settings] = None,
        handler: Optional[Callable[[httpx.Request], httpx.Response]] = None,
    ) -> tuple[TestClient, list[float]]:
        transport = httpx.MockTransport(handler) if handler else None
        app = create_app(
            settings=settings or make_settings(),
            gemini_transport=transport,
            gemini_sleep_fn=sleep_fn,
        )
        return TestClient(app), delays

    return _build
