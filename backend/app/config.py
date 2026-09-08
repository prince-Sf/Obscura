"""Environment-backed configuration for the local Obscura backend."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _csv(value: str) -> tuple[str, ...]:
    """Parse a comma-separated environment value without returning blank items."""

    return tuple(item.strip() for item in value.split(",") if item.strip())


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings; provider credentials never cross this process boundary."""

    app_name: str = "Obscura Backend"
    app_version: str = "0.1.0"
    environment: str = "development"
    cors_origins: tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    )
    openai_model: str = "gpt-4.1-mini"
    openai_timeout_seconds: float = 45.0
    openai_api_key: str | None = None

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
            openai_model=os.getenv("OPENAI_MODEL", defaults.openai_model),
            openai_timeout_seconds=float(
                os.getenv("OPENAI_TIMEOUT_SECONDS", str(defaults.openai_timeout_seconds))
            ),
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        )


settings = Settings.from_env()
