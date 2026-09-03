"""Health endpoint."""

from fastapi import APIRouter

from app.config import settings
from app.schemas.health import HealthResponse

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse, summary="Check backend availability")
def health() -> HealthResponse:
    """Return process health without inspecting or accepting page data."""

    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        phase="phase-1",
        privacy_boundary="sanitized-context-only",
    )

