"""Health response schema."""

from typing import Literal

from pydantic import BaseModel, ConfigDict


class HealthResponse(BaseModel):
    """Stable response used by local tooling and the extension connection check."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
    service: str
    version: str
    phase: Literal["phase-1"]
    privacy_boundary: Literal["sanitized-context-only"]

