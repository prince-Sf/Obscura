"""Contract and provider-boundary tests for the controlled demo endpoint."""

import asyncio
from dataclasses import replace

import httpx
import pytest

from app.api import agent as agent_api
from app.config import settings
from app.main import app
from app.schemas.agent import AgentRequest
from app.services import agent_reasoning


def _payload() -> dict:
    return {
        "instruction": "Click Update Profile",
        "sanitized_image": "data:image/png;base64," + ("A" * 64),
        "ui_context": [
            {
                "id": "update-profile",
                "type": "button",
                "role": "button",
                "label": "Update Profile",
                "bbox": {"x": 10, "y": 20, "width": 100, "height": 32},
                "enabled": True,
            }
        ],
    }


def test_agent_request_rejects_unknown_or_original_screenshot_fields() -> None:
    with pytest.raises(ValueError):
        AgentRequest(**{**_payload(), "original_screenshot": "data:image/png;base64," + ("B" * 64)})
    with pytest.raises(ValueError):
        AgentRequest(**{**_payload(), "sanitized_image": "not-a-data-url"})


def test_action_contract_rejects_unbounded_or_executable_shapes() -> None:
    with pytest.raises(ValueError):
        AgentRequest(**{**_payload(), "ui_context": [{**_payload()["ui_context"][0], "id": "button;alert(1)"}]})


def test_provider_call_contains_only_sanitized_image(monkeypatch: pytest.MonkeyPatch) -> None:
    observed: dict = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {
                "output_text": '{"action":"click","target":{"type":"obscura_id","value":"update-profile"},"text":null,"amount":null,"reason":"The requested control is visible."}'
            }

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def post(self, _url, **kwargs):
            observed.update(kwargs["json"])
            return FakeResponse()

    monkeypatch.setattr(httpx, "AsyncClient", lambda **_kwargs: FakeClient())
    request = AgentRequest(**{**_payload(), "instruction": "Click Update Profile for demo@example.test at +1 555 010 2026"})
    result, duration = asyncio.run(
        agent_reasoning.request_structured_action(request, replace(settings, openai_api_key="test-key"))
    )

    assert result.action == "click"
    assert result.target.value == "update-profile"
    assert duration >= 0
    assert observed["input"][1]["content"][1]["image_url"] == request.sanitized_image
    provider_text = observed["input"][1]["content"][0]["text"]
    assert "demo@example.test" not in provider_text
    assert "+1 555 010 2026" not in provider_text
    assert "[redacted email]" in provider_text
    assert "[redacted phone]" in provider_text
    assert "original_screenshot" not in observed
    assert "raw" not in str(observed).lower()


def test_agent_endpoint_returns_503_without_server_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent_api, "settings", replace(settings, openai_api_key=None))

    async def request_agent():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post("/api/agent", json=_payload())

    response = asyncio.run(request_agent())
    assert response.status_code == 503
    assert "OPENAI_API_KEY" in response.json()["detail"]
