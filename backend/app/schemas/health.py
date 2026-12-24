"""Health check response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class HealthResponse(BaseModel):
    """Non-sensitive service health and Gemini configuration status."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    service: str
    version: str
    gemini_configured: bool
    model: str
    timestamp: datetime


class ReadinessResponse(BaseModel):
    """Readiness status indicating whether chat requests can be processed."""

    model_config = ConfigDict(extra="forbid")

    ready: bool
    gemini_configured: bool
    detail: str
