"""Tests for Tier 3: Semantic Memory + WriteBack (Qdrant-backed)."""

import pytest
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import httpx

from src.cortex.semantic_memory import (
    KnowledgeUnit,
    SemanticMemoryStore,
)


# ---------------------------------------------------------------------------
# KnowledgeUnit dataclass
# ---------------------------------------------------------------------------

def test_knowledge_unit_to_dict():
    """KnowledgeUnit.to_dict should serialize all fields."""
    ku = KnowledgeUnit(
        id="ku1",
        content="Pattern: always use dependency injection",
        source_type="task_completion",
        source_ref="task-123",
    )
    d = ku.to_dict()
    assert d["id"] == "ku1"
    assert d["source_type"] == "task_completion"
    assert d["source_ref"] == "task-123"
    assert "created_at" in d


def test_knowledge_unit_from_dict():
    """KnowledgeUnit.from_dict should roundtrip correctly."""
    ku = KnowledgeUnit(
        id="ku1",
        content="Use async everywhere",
        source_type="git_history",
        source_ref="abc123",
        importance=3.0,
    )
    d = ku.to_dict()
    restored = KnowledgeUnit.from_dict(d)
    assert restored.id == ku.id
    assert restored.content == ku.content
    assert restored.source_type == ku.source_type
    assert restored.source_ref == ku.source_ref
    assert restored.importance == ku.importance


def test_knowledge_unit_defaults():
    """KnowledgeUnit should have sensible defaults."""
    ku = KnowledgeUnit(
        id="ku1", content="test", source_type="test", source_ref="ref"
    )
    assert ku.importance == 1.0
    assert ku.access_count == 0
    assert ku.last_accessed is None
    assert ku.embedding is None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_response(json_data, status_code=200):
    """Create a mock httpx.Response."""
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    resp.json.return_value = json_data
    resp.raise_for_status = MagicMock()
    return resp


def _fake_embedding():
    return [0.1] * 768


# ---------------------------------------------------------------------------
# SemanticMemoryStore.store
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_store_knowledge_unit():
    """store() should embed content and PUT to Qdrant."""
    store = SemanticMemoryStore(
        qdrant_host="http://qdrant:6333",
        ollama_host="http://ollama:11434",
    )
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post.return_value = _make_mock_response({"embedding": _fake_embedding()})
    mock_client.put.return_value = _make_mock_response({"result": {"status": "completed"}})
    store._client = mock_client

    ku = KnowledgeUnit(
        id="ku1", content="DI pattern", source_type="task_completion", source_ref="task-1"
    )
    await store.store(ku)

    mock_client.post.assert_called_once()
    mock_client.put.assert_called_once()
    put_args = mock_client.put.call_args
    assert "/points" in put_args[0][0]

    await store.close()


@pytest.mark.asyncio
async def test_store_no_embedding():
    """store() should silently return if embedding fails."""
    store = SemanticMemoryStore()
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post.return_value = _make_mock_response({"embedding": []})
    store._client = mock_client

    ku = KnowledgeUnit(
        id="ku1", content="test", source_type="test", source_ref="ref"
    )
    await store.store(ku)
    mock_client.put.assert_not_called()

    await store.close()


# ---------------------------------------------------------------------------
# SemanticMemoryStore.query
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_query_knowledge():
    """query() should search Qdrant by embedding similarity."""
    store = SemanticMemoryStore()
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    ku_data = KnowledgeUnit(
        id="ku1", content="DI pattern", source_type="task_completion", source_ref="t1"
    ).to_dict()

    mock_client.post.side_effect = [
        _make_mock_response({"embedding": _fake_embedding()}),
        _make_mock_response({"result": [{"payload": ku_data, "score": 0.9}]}),
    ]
    store._client = mock_client

    results = await store.query("dependency injection")
    assert len(results) == 1
    assert results[0].id == "ku1"

    await store.close()


@pytest.mark.asyncio
async def test_query_with_source_type_filter():
    """query() with source_type should include filter."""
    store = SemanticMemoryStore()
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    mock_client.post.side_effect = [
        _make_mock_response({"embedding": _fake_embedding()}),
        _make_mock_response({"result": []}),
    ]
    store._client = mock_client

    await store.query("test", source_type="git_history")

    search_call = mock_client.post.call_args_list[1]
    search_body = search_call[1]["json"]
    assert "filter" in search_body
    assert search_body["filter"]["must"][0]["key"] == "source_type"
    assert search_body["filter"]["must"][0]["match"]["value"] == "git_history"

    await store.close()


@pytest.mark.asyncio
async def test_query_no_embedding():
    """query() should return empty list if embedding fails."""
    store = SemanticMemoryStore()
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post.return_value = _make_mock_response({"embedding": []})
    store._client = mock_client

    results = await store.query("test")
    assert results == []

    await store.close()


# ---------------------------------------------------------------------------
# SemanticMemoryStore.write_back
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_write_back():
    """write_back() should create a KnowledgeUnit from task completion data."""
    store = SemanticMemoryStore()
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post.return_value = _make_mock_response({"embedding": _fake_embedding()})
    mock_client.put.return_value = _make_mock_response({"result": {"status": "completed"}})
    store._client = mock_client

    ku = await store.write_back(
        task_summary="Refactored auth module to use DI",
        files_changed=["src/auth.py", "src/di.py"],
        decisions=["Used constructor injection", "Added interface for testability"],
    )

    assert ku.source_type == "task_completion"
    assert ku.importance == 2.0  # elevated importance
    assert "Refactored auth module" in ku.content
    assert "src/auth.py" in ku.content
    assert "constructor injection" in ku.content

    await store.close()


@pytest.mark.asyncio
async def test_write_back_empty_lists():
    """write_back() should handle empty files and decisions."""
    store = SemanticMemoryStore()
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post.return_value = _make_mock_response({"embedding": _fake_embedding()})
    mock_client.put.return_value = _make_mock_response({"result": {"status": "completed"}})
    store._client = mock_client

    ku = await store.write_back(
        task_summary="Quick fix",
        files_changed=[],
        decisions=[],
    )

    assert "none" in ku.content
    assert ku.source_type == "task_completion"

    await store.close()


# ---------------------------------------------------------------------------
# SemanticMemoryStore.ensure_collection
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ensure_collection_exists():
    """ensure_collection() should not create if already exists."""
    store = SemanticMemoryStore()
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.get.return_value = _make_mock_response({"result": {"status": "green"}})
    store._client = mock_client

    await store.ensure_collection()

    mock_client.get.assert_called_once()
    mock_client.put.assert_not_called()

    await store.close()


@pytest.mark.asyncio
async def test_ensure_collection_creates():
    """ensure_collection() should create collection if missing."""
    store = SemanticMemoryStore()
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.get.return_value = _make_mock_response({}, status_code=404)
    mock_client.put.return_value = _make_mock_response({"result": True})
    store._client = mock_client

    await store.ensure_collection()

    mock_client.put.assert_called_once()
    body = mock_client.put.call_args[1]["json"]
    assert body["vectors"]["size"] == 768
    assert body["vectors"]["distance"] == "Cosine"

    await store.close()


# ---------------------------------------------------------------------------
# SemanticMemoryStore.close
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_close():
    """close() should close the httpx client."""
    store = SemanticMemoryStore()
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    store._client = mock_client

    await store.close()
    mock_client.aclose.assert_called_once()
    assert store._client is None
