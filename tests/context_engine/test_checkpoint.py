import pytest
from unittest.mock import AsyncMock, MagicMock, patch
import json

from src.context_engine.checkpoint import (
    CheckpointManager,
    SemanticCheckpoint,
    CHECKPOINT_COLLECTION,
    CHECKPOINT_VECTOR_SIZE,
)


def test_checkpoint_collection_constants():
    """Collection name and vector size must match spec."""
    assert CHECKPOINT_COLLECTION == "scaffolding_checkpoints"
    assert CHECKPOINT_VECTOR_SIZE == 768


def test_semantic_checkpoint_dataclass():
    """SemanticCheckpoint must hold step info, summary, files changed, decisions."""
    cp = SemanticCheckpoint(
        step_id="step_1",
        step_description="Add rate limiting decorator",
        summary="Added RateLimiter class to auth/middleware.py",
        files_changed=["auth/middleware.py", "redis.py"],
        tests_results={"test_rate_limit_basic": "PASS", "test_rate_limit_exceeded": "PASS"},
        decisions=["Used sliding window algorithm over fixed window for burst handling"],
        task_id="task-abc-123",
    )
    assert cp.step_id == "step_1"
    assert len(cp.files_changed) == 2
    assert cp.decisions[0].startswith("Used sliding")


def test_semantic_checkpoint_to_text():
    """to_text() must produce a compact ~200 token summary for embedding."""
    cp = SemanticCheckpoint(
        step_id="step_1",
        step_description="Add rate limiting decorator",
        summary="Added RateLimiter class to auth/middleware.py",
        files_changed=["auth/middleware.py", "redis.py"],
        tests_results={"test_rate_limit_basic": "PASS"},
        decisions=["Used sliding window algorithm"],
        task_id="task-abc-123",
    )
    text = cp.to_text()
    assert "step_1" in text
    assert "rate limiting" in text.lower() or "RateLimiter" in text
    assert "auth/middleware.py" in text
    assert "PASS" in text
    # Should be compact (under 300 tokens ~ 1200 chars)
    assert len(text) < 1500


def test_semantic_checkpoint_to_dict_roundtrip():
    """to_dict() and from_dict() should roundtrip cleanly."""
    cp = SemanticCheckpoint(
        step_id="step_1",
        step_description="Add rate limiting",
        summary="Added rate limiter",
        files_changed=["auth.py"],
        tests_results={"test_basic": "PASS"},
        decisions=["Used token bucket"],
        task_id="task-123",
        timestamp="2026-03-27T10:00:00",
        checkpoint_id="cp-abc",
    )
    d = cp.to_dict()
    restored = SemanticCheckpoint.from_dict(d)
    assert restored.step_id == cp.step_id
    assert restored.summary == cp.summary
    assert restored.checkpoint_id == cp.checkpoint_id
    assert restored.timestamp == cp.timestamp


@pytest.mark.asyncio
async def test_checkpoint_manager_ensure_collection():
    """ensure_collection() must create the Qdrant collection if it doesn't exist."""
    manager = CheckpointManager(
        qdrant_host="http://localhost:6333",
        ollama_host="http://localhost:11434",
    )

    mock_client = AsyncMock()
    # Simulate collection not found
    not_found_response = MagicMock()
    not_found_response.status_code = 404
    mock_client.get.return_value = not_found_response

    # Simulate successful creation
    created_response = MagicMock()
    created_response.status_code = 200
    mock_client.put.return_value = created_response

    manager._client = mock_client

    await manager.ensure_collection()

    mock_client.get.assert_called_once_with(
        f"http://localhost:6333/collections/{CHECKPOINT_COLLECTION}"
    )
    mock_client.put.assert_called_once()
    put_call = mock_client.put.call_args
    assert put_call[1]["json"]["vectors"]["size"] == 768
    assert put_call[1]["json"]["vectors"]["distance"] == "Cosine"


@pytest.mark.asyncio
async def test_checkpoint_manager_ensure_collection_already_exists():
    """ensure_collection() should skip creation if collection exists."""
    manager = CheckpointManager(
        qdrant_host="http://localhost:6333",
        ollama_host="http://localhost:11434",
    )

    mock_client = AsyncMock()
    ok_response = MagicMock()
    ok_response.status_code = 200
    mock_client.get.return_value = ok_response

    manager._client = mock_client

    await manager.ensure_collection()

    mock_client.get.assert_called_once()
    mock_client.put.assert_not_called()


@pytest.mark.asyncio
async def test_checkpoint_manager_write_checkpoint():
    """write_checkpoint() should embed text and store in Qdrant."""
    manager = CheckpointManager(
        qdrant_host="http://localhost:6333",
        ollama_host="http://localhost:11434",
    )

    mock_client = AsyncMock()
    # Mock embedding response
    embed_response = MagicMock()
    embed_response.status_code = 200
    embed_response.json.return_value = {"embedding": [0.1] * 768}
    embed_response.raise_for_status = MagicMock()

    # Mock Qdrant put response
    put_response = MagicMock()
    put_response.status_code = 200

    mock_client.post.return_value = embed_response
    mock_client.put.return_value = put_response

    manager._client = mock_client

    cp = SemanticCheckpoint(
        step_id="step_1",
        step_description="Add auth",
        summary="Added auth middleware",
        files_changed=["auth.py"],
        tests_results={"test_auth": "PASS"},
        decisions=["Used JWT"],
        task_id="task-123",
    )

    result = await manager.write_checkpoint(cp)
    assert result == cp.checkpoint_id

    # Should have called Ollama for embedding
    mock_client.post.assert_called_once()
    # Should have called Qdrant to store
    mock_client.put.assert_called_once()


@pytest.mark.asyncio
async def test_checkpoint_manager_read_checkpoints():
    """read_checkpoints() should filter by task_id and return sorted checkpoints."""
    manager = CheckpointManager(
        qdrant_host="http://localhost:6333",
        ollama_host="http://localhost:11434",
    )

    mock_client = AsyncMock()
    scroll_response = MagicMock()
    scroll_response.status_code = 200
    scroll_response.raise_for_status = MagicMock()
    scroll_response.json.return_value = {
        "result": {
            "points": [
                {
                    "payload": {
                        "step_id": "step_2",
                        "step_description": "Add tests",
                        "summary": "Added test suite",
                        "files_changed": ["test_auth.py"],
                        "tests_results": {"test_auth": "PASS"},
                        "decisions": [],
                        "task_id": "task-123",
                        "timestamp": "2026-03-27T10:01:00",
                        "checkpoint_id": "cp-2",
                    }
                },
                {
                    "payload": {
                        "step_id": "step_1",
                        "step_description": "Add auth",
                        "summary": "Added auth",
                        "files_changed": ["auth.py"],
                        "tests_results": {},
                        "decisions": ["Used JWT"],
                        "task_id": "task-123",
                        "timestamp": "2026-03-27T10:00:00",
                        "checkpoint_id": "cp-1",
                    }
                },
            ]
        }
    }
    mock_client.post.return_value = scroll_response
    manager._client = mock_client

    checkpoints = await manager.read_checkpoints("task-123")
    assert len(checkpoints) == 2
    # Should be sorted by timestamp
    assert checkpoints[0].step_id == "step_1"
    assert checkpoints[1].step_id == "step_2"


@pytest.mark.asyncio
async def test_checkpoint_manager_search_relevant():
    """search_relevant() should return semantically similar checkpoints."""
    manager = CheckpointManager(
        qdrant_host="http://localhost:6333",
        ollama_host="http://localhost:11434",
    )

    mock_client = AsyncMock()

    # Mock embedding response
    embed_response = MagicMock()
    embed_response.status_code = 200
    embed_response.json.return_value = {"embedding": [0.1] * 768}
    embed_response.raise_for_status = MagicMock()

    # Mock search response
    search_response = MagicMock()
    search_response.status_code = 200
    search_response.raise_for_status = MagicMock()
    search_response.json.return_value = {
        "result": [
            {
                "score": 0.95,
                "payload": {
                    "step_id": "step_1",
                    "step_description": "Add rate limiting",
                    "summary": "Added rate limiter with sliding window",
                    "files_changed": ["auth.py"],
                    "tests_results": {"test_rate": "PASS"},
                    "decisions": ["Used sliding window"],
                    "task_id": "task-old",
                    "timestamp": "2026-03-20T10:00:00",
                    "checkpoint_id": "cp-old",
                },
            }
        ]
    }

    # First call is embedding, second call is search
    mock_client.post.side_effect = [embed_response, search_response]
    manager._client = mock_client

    results = await manager.search_relevant("rate limiting middleware")
    assert len(results) == 1
    assert results[0].step_description == "Add rate limiting"
