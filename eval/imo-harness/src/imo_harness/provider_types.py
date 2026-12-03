"""Response fields returned by the HTTP provider."""

from typing import Any, TypedDict


class ModelResponse(TypedDict, total=False):
    text: str
    reasoning: str
    finish_reason: str | None
    usage: dict[str, Any]
    response_uid: str
    provider_response_id: str | None
    attempt: int
    mock: bool
