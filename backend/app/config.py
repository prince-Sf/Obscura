"""Environment-backed configuration for the backend.

The Phase 1 backend has no model client and therefore never handles an API key.
Provider credentials will be added in a later phase and will remain server-side.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _csv(value: str) -> tuple[str, ...]:
    """Parse a comma-separated environment value without returning blank items."""

    return tuple(item.strip() for item in value.split(",") if item.strip())


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings intentionally kept small until the agent API exists."""

    app_name: str = "Obscura Backend"
    app_version: str = "0.1.0"
    environment: str = "development"
    cors_origins: tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    )

    @classmethod
    def from_env(cls) -> "Settings":
        defaults = cls()
        configured_origins = os.getenv("OBSCURA_CORS_ORIGINS")
        return cls(
            app_name=os.getenv("OBSCURA_APP_NAME", defaults.app_name),
            app_version=os.getenv("OBSCURA_APP_VERSION", defaults.app_version),
            environment=os.getenv("OBSCURA_ENVIRONMENT", defaults.environment),
            cors_origins=(
                _csv(configured_origins)
                if configured_origins
                else defaults.cors_origins
            ),
        )


settings = Settings.from_env()
