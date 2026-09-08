"""Strict, sanitized-only contract for the internal-round demo agent path."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SafeBoundingBox(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: float = Field(ge=0, le=10000)
    y: float = Field(ge=0, le=10000)
    width: float = Field(gt=0, le=10000)
    height: float = Field(gt=0, le=10000)


class SafeUiContextItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
    type: str = Field(min_length=1, max_length=40)
    role: str = Field(min_length=1, max_length=40)
    label: str = Field(min_length=1, max_length=120)
    bbox: SafeBoundingBox
    enabled: bool


class AgentRequest(BaseModel):
    """Request accepted by the backend after local screenshot sanitization."""

    model_config = ConfigDict(extra="forbid")

    instruction: str = Field(min_length=1, max_length=500)
    sanitized_image: str = Field(min_length=32, max_length=12_000_000)
    ui_context: list[SafeUiContextItem] = Field(default_factory=list, max_length=80)

    @field_validator("sanitized_image")
    @classmethod
    def validate_sanitized_image(cls, value: str) -> str:
        if not value.startswith("data:image/png;base64,"):
            raise ValueError("sanitized_image must be a PNG data URL")
        encoded = value.split(",", 1)[1]
        if not encoded or any(character.isspace() for character in encoded):
            raise ValueError("sanitized_image must contain compact base64")
        return value


class ActionTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["obscura_id", "text"]
    value: str = Field(min_length=1, max_length=120)


class AgentAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["click", "type", "scroll", "none"]
    target: ActionTarget | None
    text: str | None = Field(default=None, max_length=200)
    amount: int | None = Field(default=None, ge=-800, le=800)
    reason: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def validate_action_shape(self) -> "AgentAction":
        if self.action in {"click", "type"} and self.target is None:
            raise ValueError("click and type actions require a target")
        if self.action == "type" and self.text is None:
            raise ValueError("type actions require text")
        if self.action == "scroll" and (self.target is not None or self.amount is None):
            raise ValueError("scroll actions require only a bounded amount")
        if self.action == "none" and (self.target is not None or self.text is not None or self.amount is not None):
            raise ValueError("none actions cannot contain an executable payload")
        return self


class AgentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: Literal[True]
    action: AgentAction
    model: str
    reasoning_ms: float = Field(ge=0)
