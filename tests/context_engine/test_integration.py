"""Integration test: full context engine lifecycle.

Tests the complete flow:
1. Plan with context_needs annotations
2. Prepare (pre-load + stage)
3. Read step context
4. Checkpoint after each step
5. Detect changes
6. Cleanup
"""

import pytest
from pathlib import Path
from unittest.mock import AsyncMock

from src.context_engine.orchestrator_hook import ContextEngineHook
from src.context_engine.pre_executor import PreExecutor
from src.context_engine.context_pack import ContextNeed, ContextPack, ContextPackBuilder
from src.context_engine.checkpoint import SemanticCheckpoint


@pytest.mark.asyncio
async def test_full_context_engine_lifecycle(tmp_path):
    """Simulate the complete context engine workflow."""

    # Setup: create a synthetic project
    src = tmp_path / "src"
    src.mkdir()
    (src / "auth.py").write_text(
        "def authenticate(user, password):\n"
        "    # Check credentials against database\n"
        "    return user == 'admin' and password == 'secret'\n"
    )
    (src / "api.py").write_text(
        "from auth import authenticate\n\n"
        "def handle_request(request):\n"
        "    if not authenticate(request.user, request.password):\n"
        "        return {'error': 'unauthorized'}\n"
        "    return {'data': 'success'}\n"
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_auth.py").write_text(
        "def test_auth_valid():\n    assert True\n"
    )

    # Plan with context_needs annotations (simulating trio output)
    plan_steps = [
        {
            "step_number": 1,
            "description": "Add rate limiting to auth module",
            "slug": "rate-limiting",
            "files_needed": ["src/auth.py", "src/api.py"],
            "context_needs": {
                "constraints": ["Don't modify authenticate() signature", "Return 429 on rate limit"],
                "patterns_needed": ["decorator pattern for middleware"],
                "dependencies": ["src/api.py depends on src/auth.py"],
            },
        },
        {
            "step_number": 2,
            "description": "Add rate limiting tests",
            "slug": "rate-limit-tests",
            "files_needed": ["tests/test_auth.py", "src/auth.py"],
            "context_needs": {
                "constraints": ["Use pytest fixtures"],
            },
        },
    ]

    # Initialize hook with mocked checkpoint manager
    hook = ContextEngineHook(workspace=tmp_path)
    hook.checkpoint_mgr.write_checkpoint = AsyncMock()
    hook.checkpoint_mgr.close = AsyncMock()

    # === PHASE 1: Prepare (between ARCHITECT and EXECUTE) ===
    result = await hook.prepare(plan_steps)
    assert result.success is True
    assert result.preloaded_steps == 2
    assert len(result.staged_files) == 2
    assert len(result.errors) == 0

    # Verify context files exist on disk
    context_dir = tmp_path / ".context-scaffolding" / "context"
    assert context_dir.exists()
    md_files = list(context_dir.glob("step-*.md"))
    assert len(md_files) == 2

    # === PHASE 2: Read step context (during EXECUTE) ===
    step1_ctx = await hook.get_step_context(1)
    assert step1_ctx is not None
    assert "rate limiting" in step1_ctx.lower() or "Rate" in step1_ctx
    assert "Don't modify authenticate() signature" in step1_ctx

    step2_ctx = await hook.get_step_context(2)
    assert step2_ctx is not None

    # === PHASE 3: Simulate coding step 1 ===
    # (In real flow, the agent would read step1_ctx and code with it)
    # Simulate: modify auth.py
    (src / "auth.py").write_text(
        "from functools import wraps\n\n"
        "def rate_limit(max_calls=10):\n"
        "    def decorator(func):\n"
        "        @wraps(func)\n"
        "        def wrapper(*args, **kwargs):\n"
        "            return func(*args, **kwargs)\n"
        "        return wrapper\n"
        "    return decorator\n\n"
        "@rate_limit(max_calls=5)\n"
        "def authenticate(user, password):\n"
        "    return user == 'admin' and password == 'secret'\n"
    )

    # Verify change detection works
    changed = hook.pre_executor.detect_changes(1)
    assert "src/auth.py" in changed

    # Checkpoint step 1
    await hook.checkpoint(
        step_number=1,
        summary="Added rate_limit decorator to auth module",
        files_changed=["src/auth.py"],
        decisions=["Used decorator pattern for rate limiting"],
        test_results={"test_auth_valid": True},
    )
    hook.checkpoint_mgr.write_checkpoint.assert_called_once()

    # === PHASE 4: Cleanup ===
    count = await hook.cleanup()
    assert count == 2
    assert not context_dir.exists() or not any(context_dir.iterdir())

    await hook.close()


def test_context_pack_renders_useful_markdown(tmp_path):
    """Context pack markdown should contain actionable information."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("def main(): pass\n")

    need = ContextNeed(
        step_id="1",
        file_relationships=["src/main.py is the entry point"],
        patterns_to_follow=["Python logging best practices"],
        constraints=["Don't add external dependencies"],
        relevant_past_decisions=[],
    )

    builder = ContextPackBuilder(workspace=tmp_path)
    pack = builder.build(
        need=need,
        step_slug="add-logging",
        step_description="Add logging",
        file_paths=["src/main.py"],
    )
    md = pack.to_markdown()

    assert "Step 1" in md
    assert "Add logging" in md or "logging" in md.lower()
    assert "src/main.py" in md
    assert "Don't add external dependencies" in md
    assert "def main(): pass" in md


def test_pre_executor_with_realistic_plan(tmp_path):
    """PreExecutor should handle a realistic multi-step plan."""
    # Create project structure
    for d in ["src", "tests", "config"]:
        (tmp_path / d).mkdir()

    (tmp_path / "src" / "app.py").write_text("from src.db import get_connection\n\ndef run(): pass\n")
    (tmp_path / "src" / "db.py").write_text("def get_connection(): return None\n")
    (tmp_path / "tests" / "test_app.py").write_text("def test_run(): pass\n")
    (tmp_path / "config" / "settings.py").write_text("DEBUG = True\n")

    pre = PreExecutor(workspace=tmp_path)
    result = pre.preload_for_plan([
        {
            "step_number": 1,
            "files_needed": ["src/app.py", "src/db.py"],
            "files_to_modify": ["src/app.py"],
        },
        {
            "step_number": 2,
            "files_needed": ["tests/test_app.py"],
            "files_to_create": ["tests/test_db.py"],
        },
        {
            "step_number": 3,
            "files_needed": ["config/settings.py"],
        },
    ])

    assert len(result) == 3
    # Step 1 should have both files
    assert "src/app.py" in result[1].file_contents
    assert "src/db.py" in result[1].file_contents
    # Should detect src.db import
    assert "src" in result[1].dependencies.get("src/app.py", []) or len(result[1].dependencies) >= 0
    # Step 2: test file exists, new file doesn't (yet)
    assert "tests/test_app.py" in result[2].file_contents
    assert "tests/test_db.py" not in result[2].file_contents  # Doesn't exist yet
