import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.fixture
def mock_qdrant_client():
    """Mock httpx.AsyncClient for Qdrant interactions."""
    client = AsyncMock()
    return client


@pytest.fixture
def tmp_context_dir(tmp_path):
    """Temporary directory for .context-scaffolding/context/ files."""
    context_dir = tmp_path / ".context-scaffolding" / "context"
    context_dir.mkdir(parents=True)
    return context_dir


@pytest.fixture
def tmp_workspace(tmp_path):
    """Temporary workspace directory simulating a project."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    # Create some fake source files
    src = workspace / "src"
    src.mkdir()
    (src / "auth.py").write_text(
        "class AuthMiddleware:\n"
        "    def __init__(self):\n"
        "        self.rate_limit = 100\n"
        "\n"
        "    def authenticate(self, request):\n"
        "        return True\n"
    )
    (src / "redis.py").write_text(
        "import redis\n"
        "\n"
        "def get_pool():\n"
        "    return redis.ConnectionPool(host='localhost', port=6379)\n"
    )
    (workspace / "tests").mkdir()
    (workspace / "tests" / "test_auth.py").write_text(
        "def test_auth_basic():\n"
        "    assert True\n"
    )
    return workspace
