import pytest
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from dataclasses import dataclass, field

from src.context_engine.staging_agent import (
    ContextStagingAgent,
    parse_context_needs,
    StagingResult,
)
from src.context_engine.context_pack import ContextNeed


@dataclass
class MockPlanStep:
    """Minimal PlanStep mock for testing."""
    id: str
    description: str
    file_path: str = None
    action: str = "create"
    dependencies: list = field(default_factory=list)
    test_file: str = None
    context_needs: dict = field(default_factory=dict)


def test_parse_context_needs_from_plan_step():
    """parse_context_needs extracts ContextNeed from a plan step's annotations."""
    step = MockPlanStep(
        id="step_1",
        description="Add rate limiting to auth middleware",
        file_path="src/auth/middleware.py",
        context_needs={
            "file_relationships": ["middleware.py depends on redis.py"],
            "patterns_to_follow": ["All middleware uses decorator pattern"],
            "constraints": ["Don't break auth middleware chain"],
            "relevant_past_decisions": ["Rate limiting test needs expire() mock"],
        },
    )
    need = parse_context_needs(step)
    assert need.step_id == "step_1"
    assert len(need.file_relationships) == 1
    assert "decorator pattern" in need.patterns_to_follow[0]


def test_parse_context_needs_empty():
    """parse_context_needs returns empty ContextNeed for steps without annotations."""
    step = MockPlanStep(
        id="step_2",
        description="Create new test file",
        context_needs={},
    )
    need = parse_context_needs(step)
    assert need.step_id == "step_2"
    assert len(need.file_relationships) == 0
    assert len(need.constraints) == 0


def test_parse_context_needs_missing_field():
    """parse_context_needs handles steps with no context_needs attribute."""
    step = MagicMock()
    step.id = "step_3"
    step.description = "Something"
    step.context_needs = None
    del step.context_needs  # simulate missing attribute
    need = parse_context_needs(step)
    assert need.step_id == "step_3"


@pytest.mark.asyncio
async def test_staging_agent_stage_plan(tmp_workspace):
    """stage_plan() generates markdown files for all plan steps."""
    steps = [
        MockPlanStep(
            id="step_1",
            description="Modify auth middleware",
            file_path="src/auth.py",
            context_needs={
                "file_relationships": ["auth.py uses redis.py"],
                "patterns_to_follow": ["Decorator pattern"],
                "constraints": ["Keep backward compat"],
            },
        ),
        MockPlanStep(
            id="step_2",
            description="Add tests",
            file_path="tests/test_auth.py",
            context_needs={
                "patterns_to_follow": ["pytest fixtures"],
            },
        ),
    ]

    agent = ContextStagingAgent(
        workspace=tmp_workspace,
        ollama_host="http://localhost:11434",
        qdrant_host="http://localhost:6333",
    )

    # Mock the Qdrant query (returns no past patterns)
    agent._query_qdrant_patterns = AsyncMock(return_value=[])
    # Mock the Ollama enrichment call (returns the input text unchanged)
    agent._enrich_with_llm = AsyncMock(side_effect=lambda text, _desc: text)

    result = await agent.stage_plan(steps, task_id="task-123")

    assert isinstance(result, StagingResult)
    assert result.steps_staged == 2
    assert len(result.context_files) == 2

    # Verify markdown files were created
    context_dir = tmp_workspace / ".context-scaffolding" / "context"
    assert context_dir.exists()
    md_files = list(context_dir.glob("step-*.md"))
    assert len(md_files) == 2


@pytest.mark.asyncio
async def test_staging_agent_queries_qdrant(tmp_workspace):
    """stage_plan() queries Qdrant for relevant past patterns."""
    steps = [
        MockPlanStep(
            id="step_1",
            description="Add rate limiting",
            file_path="src/auth.py",
            context_needs={
                "patterns_to_follow": ["Decorator pattern"],
            },
        ),
    ]

    agent = ContextStagingAgent(
        workspace=tmp_workspace,
        ollama_host="http://localhost:11434",
        qdrant_host="http://localhost:6333",
    )

    agent._query_qdrant_patterns = AsyncMock(
        return_value=["Past: Used sliding window for rate limits (2026-03-15)"]
    )
    agent._enrich_with_llm = AsyncMock(side_effect=lambda text, _desc: text)

    result = await agent.stage_plan(steps, task_id="task-123")
    agent._query_qdrant_patterns.assert_called_once()

    # Check past pattern made it into the context file
    context_dir = tmp_workspace / ".context-scaffolding" / "context"
    md_file = list(context_dir.glob("step-*.md"))[0]
    content = md_file.read_text()
    assert "sliding window" in content


@pytest.mark.asyncio
async def test_staging_agent_cleanup(tmp_workspace):
    """cleanup() removes all staged context files."""
    context_dir = tmp_workspace / ".context-scaffolding" / "context"
    context_dir.mkdir(parents=True, exist_ok=True)
    (context_dir / "step-1-test.md").write_text("test context")
    (context_dir / "step-2-test.md").write_text("test context")

    agent = ContextStagingAgent(
        workspace=tmp_workspace,
        ollama_host="http://localhost:11434",
        qdrant_host="http://localhost:6333",
    )
    agent.cleanup()

    assert not list(context_dir.glob("step-*.md"))


def test_staging_result_dataclass():
    """StagingResult tracks staging outcomes."""
    result = StagingResult(
        steps_staged=3,
        context_files=[
            Path("/tmp/step-1-foo.md"),
            Path("/tmp/step-2-bar.md"),
            Path("/tmp/step-3-baz.md"),
        ],
        total_tokens_estimated=1200,
        errors=[],
    )
    assert result.steps_staged == 3
    assert result.success is True


def test_staging_result_with_errors():
    """StagingResult reports partial success."""
    result = StagingResult(
        steps_staged=2,
        context_files=[Path("/tmp/step-1-foo.md")],
        total_tokens_estimated=400,
        errors=["Step 2: Qdrant query timeout"],
    )
    assert result.success is False
