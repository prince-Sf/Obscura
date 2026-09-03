"""Phase 1 API smoke tests."""

import asyncio

from httpx import ASGITransport, AsyncClient

from app.main import app


def test_health_reports_phase_and_privacy_boundary() -> None:
    async def request_health():
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get("/api/health")

    response = asyncio.run(request_health())

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "Obscura Backend",
        "version": "0.1.0",
        "phase": "phase-1",
        "privacy_boundary": "sanitized-context-only",
    }
