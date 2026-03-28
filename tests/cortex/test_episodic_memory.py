"""Tests for Tier 2: Episodic Memory (Qdrant-backed)."""

import pytest
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from src.cortex.episodic_memory import (
    DEFAULT_EXPIRY_DAYS,
    Episode,
    EpisodicMemoryStore,
)


# ---------------------------------------------------------------------------
# Episode dataclass
# ---------------------------------------------------------------------------

def test_episode_auto_expiry():
    """Episode should auto-set expires_at to 28 days from created_at."""
    now = datetime.now()
    ep = Episode(id="ep1", session_id="s1", category="decision", content="chose X", created_at=now)
    expected = now + timedelta(days=DEFAULT_EXPIRY_DAYS)
    assert abs((ep.expires_at - expected).total_seconds()) < 1


def test_episode_to_dict():
    """Episode.to_dict should serialize all fields."""
    ep = Episode(id="ep1", session_id="s1", category="error", content="boom")
    d = ep.to_dict()
    assert d["id"] == "ep1"
    assert d["session_id"] == "s1"
    assert d["category"] == "error"
    assert d["content"] == "boom"
    assert "created_at" in d
    assert "expires_at" in d


def test_episode_from_dict():
    """Episode.from_dict should roundtrip correctly."""
    ep = Episode(id="ep1", session_id="s1", category="action", content="did thing")
    d = ep.to_dict()
    restored = Episode.from_dict(d)
    assert restored.id == ep.id
    assert restored.session_id == ep.session_id
    assert restored.category == ep.category
    assert restored.content == ep.content


def test_episode_token_estimate():
    """Episode should estimate tokens from content length."""
    ep = Episode(id="ep1", session_id="s1", category="action", content="a" * 100)
    assert ep.token_estimate == 100 // 4 + 1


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
    """Return a fake 768-dim embedding."""
    return [0.1] * 768


# ---------------------------------------------------------------------------
# EpisodicMemoryStore.store
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_store_episode():
    """store() should embed content and PUT to Qdrant."""
    store = EpisodicMemoryStore(
        qdrant_host="http://qdrant:6333",
        ollama_host="http://ollama:11434",
    )

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post.return_value = _make_mock_response({"embedding": _fake_embedding()})
    mock_client.put.return_value = _make_mock_response({"result": {"status": "completed"}})
    store._client = mock_client

    ep = Episode(id="ep1", session_id="s1", category="decision", content="chose X")
    await store.store(ep)

    # Embedding call
    mock_client.post.assert_called_once()
    call_args = mock_client.post.call_args
    assert "/api/embeddings" in call_args[0][0]

    # Qdrant upsert call
    mock_client.put.assert_called_once()
    put_args = mock_client.put.call_args
    assert "/points" in put_args[0][0]

    await store.close()


@pytest.mark.asyncio
async def test_store_episode_no_embedding():
    """store() should silently return if embedding fails."""
    store = EpisodicMemoryStore()
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post.return_value = _make_mock_response({"embedding": []})
    store._client = mock_client

    ep = Episode(id="ep1", session_id="s1", category="error", content="boom")
    await store.store(ep)

    # Should NOT attempt to put to Qdrant
    mock_client.put.assert_not_called()

    await store.close()


# ---------------------------------------------------------------------------
# EpisodicMemoryStore.query
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_query_episodes():
    """query() should search Qdrant by embedding similarity."""
    store = EpisodicMemoryStore()
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    ep_data = Episode(
        id="ep1", session_id="s1", category="decision", content="chose X"
    ).to_dict()

    # First call: embedding, second call: search
    mock_client.post.side_effect = [
        _make_mock_response({"embedding": _fake_embedding()}),
        _make_mock_response({"result": [{"payload": ep_data, "score": 0.95}]}),
    ]
    store._client = mock_client

    results = await store.query("architecture decision")
    assert len(results) == 1
    assert results[0].id == "ep1"

    await store.close()


@pytest.mark.asyncio
async def test_query_with_session_filter():
    """query() with session_id should include filter in search body."""
    store = EpisodicMemoryStore()
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    mock_client.post.side_effect = [
        _make_mock_response({"embedding": _fake_embedding()}),
        _make_mock_response({"result": []}),
    ]
    store._client = mock_client

    await store.query("test", session_id="session-42")

    # Second call is the search
    search_call = mock_client.post.call_args_list[1]
    search_body = search_call[1]["json"]
    assert "filter" in search_body
    assert search_body["filter"]["must"][0]["key"] == "session_id"
    assert search_body["filter"]["must"][0]["match"]["value"] == "session-42"

    await store.close()


@pytest.mark.asyncio
async def test_query_no_embedding():
    """query() should return empty list if embedding fails."""
    store = EpisodicMemoryStore()
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post.return_value = _make_mock_response({"embedding": []})
    store._client = mock_client

    results = await store.query("test")
    assert results == []

    await store.close()


# ---------------------------------------------------------------------------
# EpisodicMemoryStore.get_session
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_session():
    """get_session() should scroll Qdrant filtered by session_id."""
    store = EpisodicMemoryStore()
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    ep1 = Episode(
        id="ep1", session_id="s1", category="action", content="first",
        created_at=datetime(2026, 1, 1),
    ).to_dict()
    ep2 = Episode(
        id="ep2", session_id="s1", category="error", content="second",
        created_at=datetime(2026, 1, 2),
    ).to_dict()

    mock_client.post.return_value = _make_mock_response({
        "result": {
            "points": [
                {"payload": ep2},
                {"payload": ep1},
            ]
        }
    })
    store._client = mock_client

    episodes = await store.get_session("s1")
    assert len(episodes) == 2
    # Should be sorted by created_at
    assert episodes[0].id == "ep1"
    assert episodes[1].id == "ep2"

    await store.close()


# ---------------------------------------------------------------------------
# EpisodicMemoryStore.rebuild_context
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_rebuild_context():
    """rebuild_context() should select most important episodes within token budget."""
    store = EpisodicMemoryStore()
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    eps = []
    for i in range(5):
        ep = Episode(
            id=f"ep{i}", session_id="s1", category="action",
            content="x" * 100,  # ~26 tokens each
            importance=float(i),
        )
        eps.append(ep.to_dict())

    mock_client.post.return_value = _make_mock_response({
        "result": {"points": [{"payload": d} for d in eps]}
    })
    store._client = mock_client

    result = await store.rebuild_context("s1", max_tokens=60)
    # Should return most important ones within budget
    assert len(result) > 0
    # Most important should be first
    importances = [e.importance for e in result]
    assert importances == sorted(importances, reverse=True)

    await store.close()


# ---------------------------------------------------------------------------
# EpisodicMemoryStore.ensure_collection
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ensure_collection_exists():
    """ensure_collection() should check if collection exists first."""
    store = EpisodicMemoryStore()
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.get.return_value = _make_mock_response({"result": {"status": "green"}})
    store._client = mock_client

    await store.ensure_collection()

    mock_client.get.assert_called_once()
    mock_client.put.assert_not_called()

    await store.close()


@pytest.mark.asyncio
async def test_ensure_collection_creates():
    """ensure_collection() should create collection if not found."""
    store = EpisodicMemoryStore()
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.get.return_value = _make_mock_response({}, status_code=404)
    mock_client.put.return_value = _make_mock_response({"result": True})
    store._client = mock_client

    await store.ensure_collection()

    mock_client.put.assert_called_once()
    put_args = mock_client.put.call_args
    assert "/collections/" in put_args[0][0]
    body = put_args[1]["json"]
    assert body["vectors"]["size"] == 768
    assert body["vectors"]["distance"] == "Cosine"

    await store.close()


# ---------------------------------------------------------------------------
# EpisodicMemoryStore.close
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_close():
    """close() should close the httpx client."""
    store = EpisodicMemoryStore()
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    store._client = mock_client

    await store.close()
    mock_client.aclose.assert_called_once()
    assert store._client is None
