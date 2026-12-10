"""Tests for application settings API endpoints and model-selection logic."""

from __future__ import annotations

import uuid
from collections.abc import AsyncGenerator, Generator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

import app.models  # noqa: F401 – ensure all models are registered
from app.core.config import Settings, get_settings
from app.db.base import Base
from app.db.session import get_db
from app.main import app as fastapi_app
from app.repositories.settings_repository import SettingsRepository
from app.schemas.app_settings import (
    DEFAULT_LLM_MODEL,
    SUPPORTED_LLM_MODELS,
    AppSettingsUpdate,
)
from app.services.settings_service import SettingsService

DISCOVERED_MODEL = "team/custom-model:Q4_K_M"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def ollama_tags(monkeypatch: pytest.MonkeyPatch) -> Mock:
    handler = Mock(
        return_value=httpx.Response(
            200,
            json={"models": [{"model": model} for model in (*SUPPORTED_LLM_MODELS, DISCOVERED_MODEL)]},
        )
    )
    client_class = httpx.AsyncClient

    def mock_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        return client_class(*args, **kwargs, transport=httpx.MockTransport(handler))

    monkeypatch.setattr(httpx, "AsyncClient", mock_client)
    return handler


@pytest.fixture
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=False,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    async with factory() as session:
        yield session

    await engine.dispose()


@pytest.fixture
def api_settings(tmp_path: Path) -> Settings:
    return Settings(
        storage_path=tmp_path,  # type: ignore[arg-type]
        embedding_provider="fake",
        embedding_model="test-fake-model",
        embedding_dimensions=8,
        model_provider="mock",
        model_name=DEFAULT_LLM_MODEL,
        _env_file=None,  # type: ignore[call-arg]
    )


@pytest.fixture
def api_client(
    db_session: AsyncSession,
    api_settings: Settings,
) -> Generator[TestClient, None, None]:
    async def override_get_db() -> AsyncGenerator[AsyncSession, None]:
        yield db_session

    fastapi_app.dependency_overrides[get_db] = override_get_db
    fastapi_app.dependency_overrides[get_settings] = lambda: api_settings

    with TestClient(fastapi_app) as client:
        yield client

    fastapi_app.dependency_overrides.clear()
    get_settings.cache_clear()


# ---------------------------------------------------------------------------
# SettingsRepository tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_settings_repository_get_returns_none_when_empty(
    db_session: AsyncSession,
) -> None:
    repo = SettingsRepository(db_session)
    result = await repo.get()
    assert result is None


@pytest.mark.asyncio
async def test_settings_repository_get_or_create_creates_row(
    db_session: AsyncSession,
) -> None:
    repo = SettingsRepository(db_session)
    row = await repo.get_or_create()
    assert row is not None
    assert row.llm_model == DEFAULT_LLM_MODEL
    assert row.llm_provider == "local"


@pytest.mark.asyncio
async def test_settings_repository_get_or_create_idempotent(
    db_session: AsyncSession,
) -> None:
    repo = SettingsRepository(db_session)
    first = await repo.get_or_create()
    second = await repo.get_or_create()
    assert first.id == second.id


@pytest.mark.asyncio
async def test_settings_repository_update(
    db_session: AsyncSession,
) -> None:
    repo = SettingsRepository(db_session)
    row = await repo.get_or_create()
    updated = await repo.update(row, {"llm_model": "llama3.1:8b"})
    assert updated.llm_model == "llama3.1:8b"


# ---------------------------------------------------------------------------
# SettingsService tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_settings_service_get_creates_default_on_first_call(
    db_session: AsyncSession,
) -> None:
    service = SettingsService(db_session)
    row = await service.get_settings()
    assert row.llm_model == DEFAULT_LLM_MODEL


@pytest.mark.asyncio
async def test_settings_service_update_llm_model(
    db_session: AsyncSession,
) -> None:
    service = SettingsService(db_session)
    update = AppSettingsUpdate(llm_model="llama3.2:3b")
    row = await service.update_settings(update)
    assert row.llm_model == "llama3.2:3b"


@pytest.mark.asyncio
async def test_settings_service_update_preserves_unset_fields(
    db_session: AsyncSession,
) -> None:
    service = SettingsService(db_session)
    # First set an initial state
    await service.update_settings(AppSettingsUpdate(llm_model="llama3.2:3b"))
    # Then update a different field
    row = await service.update_settings(AppSettingsUpdate(telemetry_enabled=True))
    assert row.llm_model == "llama3.2:3b"
    assert row.telemetry_enabled is True


@pytest.mark.asyncio
async def test_settings_service_update_persists_in_new_session(tmp_path: Path) -> None:
    """A successful update must survive the request session being closed."""
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'settings.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    async with factory() as write_session:
        service = SettingsService(write_session)
        await service.update_settings(AppSettingsUpdate(llm_model="gemma3:1b"))

    async with factory() as read_session:
        persisted = await SettingsRepository(read_session).get()

    assert persisted is not None
    assert persisted.llm_model == "gemma3:1b"
    await engine.dispose()


# ---------------------------------------------------------------------------
# AppSettingsUpdate validation
# ---------------------------------------------------------------------------


def test_app_settings_update_accepts_discovered_model() -> None:
    assert AppSettingsUpdate(llm_model=DISCOVERED_MODEL).llm_model == DISCOVERED_MODEL


def test_app_settings_update_accepts_none_llm_model() -> None:
    update = AppSettingsUpdate(llm_model=None)
    assert update.llm_model is None


# ---------------------------------------------------------------------------
# GET /settings endpoint
# ---------------------------------------------------------------------------


def test_get_settings_returns_200(api_client: TestClient) -> None:
    response = api_client.get("/settings")
    assert response.status_code == 200


def test_get_settings_returns_default_llm_model(api_client: TestClient) -> None:
    response = api_client.get("/settings")
    data = response.json()
    assert data["llm_model"] == DEFAULT_LLM_MODEL


def test_get_settings_response_has_required_fields(api_client: TestClient) -> None:
    response = api_client.get("/settings")
    data = response.json()
    assert "id" in data
    assert "llm_model" in data
    assert "llm_provider" in data
    assert "created_at" in data
    assert "updated_at" in data


def test_get_settings_is_idempotent(api_client: TestClient) -> None:
    first = api_client.get("/settings").json()
    second = api_client.get("/settings").json()
    assert first["id"] == second["id"]
    assert first["llm_model"] == second["llm_model"]


# ---------------------------------------------------------------------------
# PATCH /settings endpoint
# ---------------------------------------------------------------------------


def test_patch_settings_updates_llm_model(api_client: TestClient) -> None:
    response = api_client.patch("/settings", json={"llm_model": "llama3.2:3b"})
    assert response.status_code == 200
    assert response.json()["llm_model"] == "llama3.2:3b"


def test_patch_settings_rejects_unknown_model_without_saving(api_client: TestClient) -> None:
    before = api_client.get("/settings").json()
    response = api_client.patch(
        "/settings", json={"llm_model": "unknown:tag", "telemetry_enabled": True}
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "llm_model"]
    assert response.json()["detail"][0]["type"] == "model_not_installed"
    assert api_client.get("/settings").json() == before


def test_patch_settings_rejects_empty_model_string(api_client: TestClient) -> None:
    response = api_client.patch("/settings", json={"llm_model": ""})
    assert response.status_code == 422


@pytest.mark.parametrize("model", sorted(SUPPORTED_LLM_MODELS))
def test_patch_settings_accepts_installed_models(
    api_client: TestClient, model: str
) -> None:
    response = api_client.patch("/settings", json={"llm_model": model})
    assert response.status_code == 200
    assert response.json()["llm_model"] == model


def test_patch_settings_persists_across_get(api_client: TestClient) -> None:
    api_client.patch("/settings", json={"llm_model": "gemma3:1b"})
    get_response = api_client.get("/settings")
    assert get_response.json()["llm_model"] == "gemma3:1b"


def test_discovery_uses_the_configured_ollama_instance(
    api_client: TestClient, api_settings: Settings, ollama_tags: Mock
) -> None:
    inventories = {
        "http://ollama-one:11434/api/tags": [
            {"name": DISCOVERED_MODEL},
            {"model": "alpha:latest"},
            {"model": DISCOVERED_MODEL, "name": DISCOVERED_MODEL},
        ],
        "http://ollama-two:11434/ollama/api/tags": [{"model": "other:latest"}],
    }

    def get_inventory(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        return httpx.Response(200, json={"models": inventories[str(request.url)]})

    ollama_tags.side_effect = get_inventory
    api_settings.ollama_base_url = "http://ollama-one:11434/"
    response = api_client.get("/settings/ollama/models")
    assert response.status_code == 200
    assert response.json() == {"models": ["alpha:latest", DISCOVERED_MODEL]}

    api_settings.ollama_base_url = "http://ollama-two:11434/ollama/"
    response = api_client.get("/settings/ollama/models")
    assert response.status_code == 200
    assert response.json() == {"models": ["other:latest"]}


def test_empty_inventory_preserves_saved_model(
    api_client: TestClient, ollama_tags: Mock
) -> None:
    before = api_client.get("/settings").json()
    ollama_tags.return_value = httpx.Response(200, json={"models": []})
    response = api_client.get("/settings/ollama/models")
    assert response.status_code == 200
    assert response.json() == {"models": []}
    assert api_client.get("/settings").json() == before


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ReadTimeout("Ollama timed out"),
        httpx.ConnectError("Ollama is unreachable"),
        httpx.Response(502),
        httpx.Response(200, text="invalid JSON"),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"models": {}}),
        httpx.Response(200, json={"models": [{"model": "   "}]}),
        httpx.Response(200, json={"models": [{"model": 123}]}),
    ],
)
def test_discovery_reports_unusable_inventory(
    api_client: TestClient, ollama_tags: Mock, failure: Exception | httpx.Response
) -> None:
    if isinstance(failure, Exception):
        ollama_tags.side_effect = failure
    else:
        ollama_tags.return_value = failure

    response = api_client.get("/settings/ollama/models")
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "ollama_unavailable"


def test_outage_only_blocks_model_changes(api_client: TestClient, ollama_tags: Mock) -> None:
    saved = api_client.patch("/settings", json={"llm_model": DISCOVERED_MODEL})
    assert saved.status_code == 200
    ollama_tags.reset_mock()
    ollama_tags.side_effect = httpx.ConnectError("Ollama is offline")

    assert api_client.get("/settings").json() == saved.json()
    assert api_client.patch("/settings", json={"chunk_size": 1100}).status_code == 200
    unchanged = api_client.patch(
        "/settings", json={"llm_model": DISCOVERED_MODEL, "chunk_size": 1200}
    )
    assert unchanged.status_code == 200
    assert unchanged.json()["chunk_size"] == 1200
    assert api_client.patch("/settings", json={"llm_model": None}).json() == unchanged.json()
    ollama_tags.assert_not_called()

    rejected = api_client.patch(
        "/settings", json={"llm_model": "alpha:latest", "chunk_size": 1300}
    )
    assert rejected.status_code == 503
    assert rejected.json()["detail"]["code"] == "ollama_unavailable"
    assert api_client.get("/settings").json() == unchanged.json()
    ollama_tags.assert_called_once()


# ---------------------------------------------------------------------------
# Chat model resolution from persisted settings
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_uses_persisted_model_when_no_request_override(
    db_session: AsyncSession,
    api_client: TestClient,
) -> None:
    from app.adapters.llm.mock import MockChatModelProvider
    from app.schemas.chat import ChatAskRequest
    from app.schemas.hybrid_search import HybridSearchResponse, HybridSearchResult
    from app.services.chat_service import ChatService

    saved = api_client.patch("/settings", json={"llm_model": DISCOVERED_MODEL})
    assert saved.status_code == 200
    assert api_client.get("/settings").json()["llm_model"] == DISCOVERED_MODEL

    captured: list[str] = []

    class CapturingMockProvider(MockChatModelProvider):
        async def generate(self, messages, *, model, **kwargs):  # type: ignore[override]
            captured.append(model)
            return await super().generate(messages, model=model, **kwargs)

    chunk_id = uuid.uuid4()
    document_id = uuid.uuid4()
    hybrid_service = MagicMock()
    hybrid_service.hybrid_search = AsyncMock(
        return_value=HybridSearchResponse(
            query="test",
            top_k=8,
            fusion_strategy="rrf",
            embedding_model="fake",
            filters_applied={},
            candidate_document_count=1,
            candidate_chunk_count=1,
            vector_candidate_count=1,
            full_text_candidate_count=1,
            result_count=1,
            results=[
                HybridSearchResult(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    document_name="test.pdf",
                    document_path="/test.pdf",
                    category="other",
                    file_type="pdf",
                    page_number=1,
                    chunk_index=0,
                    start_offset=0,
                    end_offset=10,
                    text="Some relevant context.",
                    excerpt="Some relevant context.",
                    score=0.9,
                    vector_score=0.9,
                    full_text_score=None,
                    vector_rank=1,
                    full_text_rank=None,
                    matched_by=["vector"],
                    metadata={},
                )
            ],
        )
    )

    chat_svc = ChatService(
        db_session,
        hybrid_search_service=hybrid_service,
        search_service=MagicMock(),
        model_provider=CapturingMockProvider(answer="Context says something. [S1]"),
        settings=Settings(model_provider="mock", model_name=DEFAULT_LLM_MODEL, _env_file=None),  # type: ignore[call-arg]
    )

    await chat_svc.ask_question(ChatAskRequest(question="What does the doc say?"))

    # Model resolved from persisted settings, not env default
    assert captured == [DISCOVERED_MODEL]


@pytest.mark.asyncio
async def test_chat_request_model_override_takes_precedence(
    db_session: AsyncSession,
) -> None:
    from app.adapters.llm.mock import MockChatModelProvider
    from app.schemas.chat import ChatAskRequest
    from app.schemas.hybrid_search import HybridSearchResponse, HybridSearchResult
    from app.services.chat_service import ChatService

    # Persist one model
    service = SettingsService(db_session)
    await service.update_settings(AppSettingsUpdate(llm_model="llama3.2:3b"))

    captured: list[str] = []

    class CapturingMockProvider(MockChatModelProvider):
        async def generate(self, messages, *, model, **kwargs):  # type: ignore[override]
            captured.append(model)
            return await super().generate(messages, model=model, **kwargs)

    chunk_id = uuid.uuid4()
    document_id = uuid.uuid4()
    hybrid_service = MagicMock()
    hybrid_service.hybrid_search = AsyncMock(
        return_value=HybridSearchResponse(
            query="test",
            top_k=8,
            fusion_strategy="rrf",
            embedding_model="fake",
            filters_applied={},
            candidate_document_count=1,
            candidate_chunk_count=1,
            vector_candidate_count=1,
            full_text_candidate_count=1,
            result_count=1,
            results=[
                HybridSearchResult(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    document_name="test.pdf",
                    document_path="/test.pdf",
                    category="other",
                    file_type="pdf",
                    page_number=1,
                    chunk_index=0,
                    start_offset=0,
                    end_offset=10,
                    text="Some relevant context.",
                    excerpt="Some relevant context.",
                    score=0.9,
                    vector_score=0.9,
                    full_text_score=None,
                    vector_rank=1,
                    full_text_rank=None,
                    matched_by=["vector"],
                    metadata={},
                )
            ],
        )
    )

    chat_svc = ChatService(
        db_session,
        hybrid_search_service=hybrid_service,
        search_service=MagicMock(),
        model_provider=CapturingMockProvider(answer="Context says something. [S1]"),
        settings=Settings(model_provider="mock", model_name=DEFAULT_LLM_MODEL, _env_file=None),  # type: ignore[call-arg]
    )

    # Override with a different supported model
    await chat_svc.ask_question(
        ChatAskRequest(question="What does the doc say?", model="llama3.1:8b")
    )

    # The per-request override takes precedence
    assert captured == ["llama3.1:8b"]


@pytest.mark.asyncio
async def test_chat_rejects_unsupported_request_model(
    db_session: AsyncSession,
) -> None:
    from app.adapters.llm.mock import MockChatModelProvider
    from app.schemas.chat import ChatAskRequest
    from app.schemas.hybrid_search import HybridSearchResponse, HybridSearchResult
    from app.services.chat_service import ChatModelNotSupportedError, ChatService

    chunk_id = uuid.uuid4()
    document_id = uuid.uuid4()
    hybrid_service = MagicMock()
    hybrid_service.hybrid_search = AsyncMock(
        return_value=HybridSearchResponse(
            query="test",
            top_k=8,
            fusion_strategy="rrf",
            embedding_model="fake",
            filters_applied={},
            candidate_document_count=1,
            candidate_chunk_count=1,
            vector_candidate_count=1,
            full_text_candidate_count=1,
            result_count=1,
            results=[
                HybridSearchResult(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    document_name="test.pdf",
                    document_path="/test.pdf",
                    category="other",
                    file_type="pdf",
                    page_number=1,
                    chunk_index=0,
                    start_offset=0,
                    end_offset=10,
                    text="Some relevant context.",
                    excerpt="Some relevant context.",
                    score=0.9,
                    vector_score=0.9,
                    full_text_score=None,
                    vector_rank=1,
                    full_text_rank=None,
                    matched_by=["vector"],
                    metadata={},
                )
            ],
        )
    )

    chat_svc = ChatService(
        db_session,
        hybrid_search_service=hybrid_service,
        search_service=MagicMock(),
        model_provider=MockChatModelProvider(),
        settings=Settings(model_provider="mock", model_name=DEFAULT_LLM_MODEL, _env_file=None),  # type: ignore[call-arg]
    )

    with pytest.raises(ChatModelNotSupportedError):
        await chat_svc.ask_question(
            ChatAskRequest(question="test?", model="gpt-4o-mini")
        )


@pytest.mark.asyncio
async def test_chat_falls_back_to_env_default_when_no_db_row(
    db_session: AsyncSession,
) -> None:
    from app.adapters.llm.mock import MockChatModelProvider
    from app.schemas.chat import ChatAskRequest
    from app.schemas.hybrid_search import HybridSearchResponse, HybridSearchResult
    from app.services.chat_service import ChatService

    captured: list[str] = []

    class CapturingMockProvider(MockChatModelProvider):
        async def generate(self, messages, *, model, **kwargs):  # type: ignore[override]
            captured.append(model)
            return await super().generate(messages, model=model, **kwargs)

    chunk_id = uuid.uuid4()
    document_id = uuid.uuid4()
    hybrid_service = MagicMock()
    hybrid_service.hybrid_search = AsyncMock(
        return_value=HybridSearchResponse(
            query="test",
            top_k=8,
            fusion_strategy="rrf",
            embedding_model="fake",
            filters_applied={},
            candidate_document_count=1,
            candidate_chunk_count=1,
            vector_candidate_count=1,
            full_text_candidate_count=1,
            result_count=1,
            results=[
                HybridSearchResult(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    document_name="test.pdf",
                    document_path="/test.pdf",
                    category="other",
                    file_type="pdf",
                    page_number=1,
                    chunk_index=0,
                    start_offset=0,
                    end_offset=10,
                    text="Some relevant context.",
                    excerpt="Some relevant context.",
                    score=0.9,
                    vector_score=0.9,
                    full_text_score=None,
                    vector_rank=1,
                    full_text_rank=None,
                    matched_by=["vector"],
                    metadata={},
                )
            ],
        )
    )

    env_model = "llama3.1:8b-instruct-q8_0"
    chat_svc = ChatService(
        db_session,
        hybrid_search_service=hybrid_service,
        search_service=MagicMock(),
        model_provider=CapturingMockProvider(answer="Context says something. [S1]"),
        settings=Settings(
            model_provider="mock",
            model_name=env_model,
            _env_file=None,  # type: ignore[call-arg]
        ),
    )

    # No app_settings row in DB → falls back to env model_name
    await chat_svc.ask_question(ChatAskRequest(question="What does the doc say?"))

    assert captured == [env_model]
