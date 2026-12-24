"""Tests for configuration loading, validation, and secret protection."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.app.config import Settings, load_settings_from_env

from .conftest import FAKE_TEST_KEY


def test_placeholder_and_blank_keys_treated_as_missing():
    for raw_key in [None, "", "   ", "your_gemini_api_key_here", "REPLACE_ME"]:
        settings = Settings(gemini_api_key=raw_key)
        assert settings.gemini_configured is False
        assert settings.get_gemini_api_key() is None


def test_secret_key_never_exposed_in_repr_or_dump():
    settings = Settings(gemini_api_key=FAKE_TEST_KEY)
    assert settings.gemini_configured is True
    assert FAKE_TEST_KEY not in repr(settings)
    assert FAKE_TEST_KEY not in str(settings)
    assert FAKE_TEST_KEY not in settings.model_dump_json()


def test_invalid_model_name_rejected():
    with pytest.raises(ValidationError):
        Settings(gemini_model="gemini-2.5-flash?key=bad")

    with pytest.raises(ValidationError):
        Settings(gemini_model="../models/evil")


def test_invalid_base_url_rejected():
    with pytest.raises(ValidationError):
        Settings(gemini_api_base_url="ftp://example.com")

    with pytest.raises(ValidationError):
        Settings(gemini_api_base_url="https://example.com/v1beta?key=leak")


def test_wildcard_cors_rejected():
    with pytest.raises(ValidationError):
        Settings(cors_origins=["*"])


def test_retry_and_document_cross_field_validation():
    with pytest.raises(ValidationError):
        Settings(gemini_retry_base_delay=5.0, gemini_retry_max_delay=2.0)

    with pytest.raises(ValidationError):
        Settings(max_document_chars=5000, max_total_document_chars=1000)


def test_env_loading_respects_existing_process_env(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=from-dotenv-key-123456\nGEMINI_MODEL=gemini-2.5-pro\nGEMINI_MAX_RETRIES=2\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MAX_RETRIES", raising=False)

    settings = load_settings_from_env(env_file=env_file)
    assert settings.get_gemini_api_key() == "from-dotenv-key-123456"
    assert settings.gemini_model == "gemini-2.5-flash"  # process env wins
    assert settings.gemini_max_retries == 2


def test_non_integer_env_var_raises_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_MAX_RETRIES", "not-a-number")
    with pytest.raises(ValueError, match="GEMINI_MAX_RETRIES"):
        load_settings_from_env(env_file=tmp_path / "nonexistent.env")


def test_system_prompt_env_override_and_blank_normalization(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_SYSTEM_PROMPT", "   ")
    blank_settings = load_settings_from_env(env_file=tmp_path / "nonexistent.env")
    assert blank_settings.gemini_system_prompt is None

    monkeypatch.setenv("GEMINI_SYSTEM_PROMPT", "  Custom ParentLM prompt.  ")
    custom_settings = load_settings_from_env(env_file=tmp_path / "nonexistent.env")
    assert custom_settings.gemini_system_prompt == "Custom ParentLM prompt."
