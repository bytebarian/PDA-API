"""Read the installed model inventory from the configured Ollama instance."""

from __future__ import annotations

import asyncio

import httpx
from pydantic import AliasChoices, BaseModel, Field, field_validator

from app.core.config import Settings

MAX_DISCOVERY_TIMEOUT_SECONDS = 5


class OllamaUnavailableError(Exception):
    """Ollama did not return a usable model inventory."""


class _OllamaModel(BaseModel):
    model_id: str = Field(validation_alias=AliasChoices("model", "name"))

    @field_validator("model_id")
    @classmethod
    def validate_model_id(cls, value: str) -> str:
        if not value.strip() or value != value.strip():
            raise ValueError("Invalid Ollama model ID")
        return value


class _OllamaTags(BaseModel):
    models: list[_OllamaModel]


async def list_installed_models(settings: Settings) -> list[str]:
    """Return unique, sorted model IDs with their original tags."""
    timeout = min(settings.ollama_timeout_seconds, MAX_DISCOVERY_TIMEOUT_SECONDS)
    try:
        async with asyncio.timeout(timeout), httpx.AsyncClient(
            base_url=settings.ollama_base_url.rstrip("/"),
            timeout=float(timeout),
        ) as client:
            response = await client.get("/api/tags")
            response.raise_for_status()
            tags = _OllamaTags.model_validate_json(response.content)
    except (TimeoutError, httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
        raise OllamaUnavailableError from exc

    return sorted({model.model_id for model in tags.models})
