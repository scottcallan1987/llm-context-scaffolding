import pytest

@pytest.fixture
def mock_db(tmp_path):
    """Mock database connection for benchmark tests."""
    import sqlite3
    db = sqlite3.connect(":memory:")
    yield db
    db.close()
