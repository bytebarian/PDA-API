"""HTTP endpoints for application settings."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.adapters.llm.ollama_inventory import (
    OllamaUnavailableError,
    list_installed_models,
)
from app.core.config import Settings
from app.core.config import get_settings as get_runtime_settings
from app.db.session import get_db
from app.schemas.app_settings import (
    AppSettingsRead,
    AppSettingsUpdate,
    OllamaModelsRead,
    OllamaUnavailableDetail,
    OllamaUnavailableResponse,
)
from app.services.settings_service import ModelNotInstalledError, SettingsService

router = APIRouter(prefix="/settings", tags=["settings"])

_OLLAMA_UNAVAILABLE_RESPONSE = {
    "model": OllamaUnavailableResponse,
    "description": "Ollama model discovery failed and can be retried.",
}


def get_settings_service(
    db: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_runtime_settings)],
) -> SettingsService:
    return SettingsService(db, settings)


def _ollama_unavailable() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=OllamaUnavailableDetail().model_dump(),
    )


@router.get(
    "",
    response_model=AppSettingsRead,
    summary="Return current application settings",
    description=(
        "Return the singleton application settings row.  "
        "A row is created from canonical defaults when none exists yet."
    ),
)
async def get_settings(
    service: Annotated[SettingsService, Depends(get_settings_service)],
) -> AppSettingsRead:
    row = await service.get_settings()
    return AppSettingsRead.model_validate(row)


@router.get(
    "/ollama/models",
    response_model=OllamaModelsRead,
    responses={503: _OLLAMA_UNAVAILABLE_RESPONSE},
    summary="Discover installed Ollama models",
)
async def get_ollama_models(
    settings: Annotated[Settings, Depends(get_runtime_settings)],
) -> OllamaModelsRead:
    try:
        return OllamaModelsRead(models=await list_installed_models(settings))
    except OllamaUnavailableError as exc:
        raise _ollama_unavailable() from exc


@router.patch(
    "",
    response_model=AppSettingsRead,
    responses={503: _OLLAMA_UNAVAILABLE_RESPONSE},
    summary="Partially update application settings",
    description=(
        "Apply a partial update to the singleton application settings row. "
        "A changed `llm_model` must be installed on the configured Ollama instance."
    ),
)
async def patch_settings(
    update: AppSettingsUpdate,
    service: Annotated[SettingsService, Depends(get_settings_service)],
) -> AppSettingsRead:
    try:
        row = await service.update_settings(update)
    except OllamaUnavailableError as exc:
        raise _ollama_unavailable() from exc
    except ModelNotInstalledError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=[{"loc": ["body", "llm_model"], "msg": str(exc), "type": "model_not_installed"}],
        ) from exc
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.errors(),
        ) from exc
    return AppSettingsRead.model_validate(row)
