import pytest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.context_engine.orchestrator_hook import ContextEngineHook, PrepareResult


def test_prepare_result_success():
    r = PrepareResult(staged_files=["a.md"], preloaded_steps=3)
    assert r.success is True

    r2 = PrepareResult(staged_files=[], preloaded_steps=0)
    assert r2.success is False


@pytest.mark.asyncio
async def test_hook_prepare_creates_context_files(tmp_path):
    hook = ContextEngineHook(
        workspace=tmp_path,
        qdrant_host="http://localhost:6333",
        ollama_host="http://localhost:11434",
    )

    # Create a file that the plan references
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("import os\nprint('hello')\n")

    plan_steps = [
        {
            "step_number": 1,
            "description": "Add logging to main",
            "slug": "add-logging",
            "files_needed": ["src/main.py"],
            "context_needs": {
                "constraints": ["Don't modify existing imports"],
                "patterns_needed": ["logging pattern from utils"],
            },
        },
        {
            "step_number": 2,
            "description": "Add tests",
            "slug": "add-tests",
            "files_needed": [],
        },
    ]

    result = await hook.prepare(plan_steps)
    assert result.success is True
    assert result.preloaded_steps == 2
    assert len(result.staged_files) == 2

    # Verify context files exist
    context_dir = tmp_path / ".context-scaffolding" / "context"
    assert context_dir.exists()
    files = list(context_dir.glob("step-*.md"))
    assert len(files) == 2


@pytest.mark.asyncio
async def test_hook_get_step_context(tmp_path):
    hook = ContextEngineHook(workspace=tmp_path)

    await hook.prepare([
        {"step_number": 1, "description": "Do something", "slug": "do-something"},
    ])

    content = await hook.get_step_context(1)
    assert content is not None
    assert "Step 1" in content
    assert "Do something" in content

    # Non-existent step
    assert await hook.get_step_context(99) is None


@pytest.mark.asyncio
async def test_hook_cleanup(tmp_path):
    hook = ContextEngineHook(workspace=tmp_path)

    await hook.prepare([
        {"step_number": 1, "description": "Step one", "slug": "step-one"},
        {"step_number": 2, "description": "Step two", "slug": "step-two"},
    ])

    context_dir = tmp_path / ".context-scaffolding" / "context"
    assert len(list(context_dir.glob("*.md"))) == 2

    count = await hook.cleanup()
    assert count == 2
    # Directory should be removed if empty
    assert not context_dir.exists() or not any(context_dir.iterdir())


@pytest.mark.asyncio
async def test_hook_full_lifecycle(tmp_path):
    """Test the full lifecycle: prepare -> get context -> checkpoint -> cleanup."""
    hook = ContextEngineHook(workspace=tmp_path)

    # Mock the checkpoint manager to avoid Qdrant calls
    hook.checkpoint_mgr.write_checkpoint = AsyncMock()
    hook.checkpoint_mgr.close = AsyncMock()

    # Create a source file
    (tmp_path / "app.py").write_text("def main(): pass\n")

    # 1. Prepare
    result = await hook.prepare([
        {
            "step_number": 1,
            "description": "Add feature",
            "slug": "add-feature",
            "files_needed": ["app.py"],
            "context_needs": {"constraints": ["Keep it simple"]},
        },
    ])
    assert result.success

    # 2. Get context for step
    ctx = await hook.get_step_context(1)
    assert ctx is not None
    assert "Keep it simple" in ctx

    # 3. Checkpoint after step
    await hook.checkpoint(
        step_number=1,
        summary="Added feature X to app.py",
        files_changed=["app.py"],
        decisions=["Used decorator pattern"],
        test_results={"test_feature": True},
    )
    hook.checkpoint_mgr.write_checkpoint.assert_called_once()

    # 4. Cleanup
    count = await hook.cleanup()
    assert count == 1

    await hook.close()
    hook.checkpoint_mgr.close.assert_called_once()
