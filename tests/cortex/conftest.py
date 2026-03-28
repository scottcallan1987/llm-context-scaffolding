import pytest
import sqlite3


@pytest.fixture
def mock_db():
    """Mock database connection for cortex tests."""
    db = sqlite3.connect(":memory:")
    yield db
    db.close()


@pytest.fixture
def mock_qdrant_responses():
    """Mock Qdrant HTTP responses for cortex tests."""
    return {
        "collection_exists": {"result": {"status": "green", "points_count": 0}},
        "search_results": {"result": []},
        "upsert_ok": {"result": {"status": "completed"}},
    }
