"""Health and readiness check endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Response, status

from ..config import Settings, get_settings
from ..schemas.health import HealthResponse, ReadinessResponse

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return service liveness and non-sensitive configuration status."""
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        gemini_configured=settings.gemini_configured,
        model=settings.gemini_model,
        timestamp=datetime.now(timezone.utc),
    )


@router.get("/health/ready", response_model=ReadinessResponse)
async def readiness_check(
    response: Response,
    settings: Settings = Depends(get_settings),
) -> ReadinessResponse:
    """Return readiness status based on whether GEMINI_API_KEY is configured."""
    if settings.gemini_configured:
        return ReadinessResponse(
            ready=True,
            gemini_configured=True,
            detail="Backend is ready to handle chat requests.",
        )

    response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(
        ready=False,
        gemini_configured=False,
        detail="GEMINI_API_KEY is not configured on the backend. Add it to .env and restart the server.",
    )
