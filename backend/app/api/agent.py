"""Sanitized screenshot reasoning endpoint for the controlled demo."""

from fastapi import APIRouter, HTTPException

from app.config import settings
from app.schemas.agent import AgentRequest, AgentResponse
from app.services.agent_reasoning import (
    AgentConfigurationError,
    AgentProviderError,
    request_structured_action,
)

router = APIRouter(tags=["agent"])


@router.post("/agent", response_model=AgentResponse, summary="Reason over a locally sanitized screenshot")
async def agent(request: AgentRequest) -> AgentResponse:
    """Send only the client-created sanitized image to the server-side provider."""

    try:
        action, reasoning_ms = await request_structured_action(request, settings)
    except AgentConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except AgentProviderError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error

    return AgentResponse(
        ok=True,
        action=action,
        model=settings.openai_model,
        reasoning_ms=round(reasoning_ms, 2),
    )
