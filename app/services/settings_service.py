"""Service for managing the singleton application settings."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from app.adapters.llm.ollama_inventory import (
    OllamaUnavailableError,
    list_installed_models,
)
from app.core.config import Settings, get_settings
from app.models.app_settings import AppSettings
from app.repositories.settings_repository import SettingsRepository
from app.schemas.app_settings import AppSettingsUpdate


class ModelNotInstalledError(ValueError):
    """The requested model is absent from the configured Ollama instance."""


class SettingsService:
    """Business logic for reading and updating application settings."""

    def __init__(self, db: AsyncSession, settings: Settings | None = None) -> None:
        self._db = db
        self._settings = settings
        self._repo = SettingsRepository(db)

    async def get_settings(self) -> AppSettings:
        """Return the singleton settings row, creating it from defaults when absent."""
        row = await self._repo.get_or_create()
        await self._commit()
        return row

    async def update_settings(self, update: AppSettingsUpdate) -> AppSettings:
        """Apply a partial update and return the updated settings row.

        Only fields explicitly set in the update payload (non-None values) are
        written. A changed model must be installed on the configured Ollama instance.
        """
        row = await self._repo.get_or_create()
        changes = {
            field: value
            for field, value in update.model_dump(exclude_unset=True).items()
            if value is not None
        }
        model = changes.get("llm_model")
        if model is not None and model != row.llm_model:
            try:
                installed_models = await list_installed_models(self._settings or get_settings())
                if model not in installed_models:
                    raise ModelNotInstalledError(f"Model '{model}' is not installed in Ollama.")
            except (OllamaUnavailableError, ModelNotInstalledError):
                await self._db.rollback()
                raise
        if not changes:
            await self._commit()
            return row
        row = await self._repo.update(row, changes)
        await self._commit()
        return row

    async def _commit(self) -> None:
        """Commit the settings transaction and leave the session reusable on failure."""
        try:
            await self._db.commit()
        except Exception:
            await self._db.rollback()
            raise
