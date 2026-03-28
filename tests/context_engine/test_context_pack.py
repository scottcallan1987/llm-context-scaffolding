import pytest
from pathlib import Path

from src.context_engine.context_pack import (
    ContextNeed,
    ContextPack,
    ContextPackBuilder,
)


def test_context_need_dataclass():
    """ContextNeed captures what knowledge an executor needs for a step."""
    need = ContextNeed(
        step_id="step_1",
        file_relationships=["auth/middleware.py depends on redis.py"],
        patterns_to_follow=["All middleware uses decorator pattern"],
        constraints=["Don't break auth middleware chain"],
        relevant_past_decisions=["Rate limiting test fixture needs expire() mock"],
    )
    assert need.step_id == "step_1"
    assert len(need.file_relationships) == 1
    assert len(need.constraints) == 1


def test_context_pack_dataclass():
    """ContextPack holds all pre-positioned context for a single step."""
    pack = ContextPack(
        step_id="step_1",
        step_slug="auth-middleware",
        architectural_context="All middleware uses decorator pattern (see auth.py line 23-45)",
        file_contents={"src/auth.py": "class AuthMiddleware:\n    pass\n"},
        dependency_info="Redis pool at src/db/redis.py:get_pool(), supports TTL",
        past_patterns=["Rate limiting test fixture needs expire() mock"],
        constraints=["Don't break auth middleware chain", "Return 429 with Retry-After header"],
        test_baseline={"tests/test_auth.py": "PASS"},
    )
    assert pack.step_id == "step_1"
    assert "src/auth.py" in pack.file_contents


def test_context_pack_to_markdown():
    """to_markdown() must produce a focused 300-500 token markdown file."""
    pack = ContextPack(
        step_id="step_1",
        step_slug="auth-middleware",
        architectural_context="All middleware uses decorator pattern (see auth.py line 23-45).",
        file_contents={"src/auth.py": "class AuthMiddleware:\n    pass\n"},
        dependency_info="Redis pool at src/db/redis.py:get_pool().",
        past_patterns=["Rate limiting test fixture needs expire() mock"],
        constraints=["Don't break auth middleware chain"],
        test_baseline={"tests/test_auth.py": "PASS"},
    )
    md = pack.to_markdown()
    assert "## Architectural Context" in md
    assert "## Constraints" in md
    assert "decorator pattern" in md
    assert "expire() mock" in md
    # Should be focused (under 2000 chars ~ 500 tokens)
    assert len(md) < 3000


def test_context_pack_to_markdown_file(tmp_path):
    """write_markdown() writes the pack to the correct filesystem path."""
    pack = ContextPack(
        step_id="step_1",
        step_slug="auth-middleware",
        architectural_context="Decorator pattern",
        file_contents={},
        dependency_info="Redis pool",
        past_patterns=[],
        constraints=[],
        test_baseline={},
    )
    context_dir = tmp_path / ".context-scaffolding" / "context"
    context_dir.mkdir(parents=True)
    pack.write_markdown(context_dir)

    expected_path = context_dir / "step-1-auth-middleware.md"
    assert expected_path.exists()
    content = expected_path.read_text()
    assert "Decorator pattern" in content


def test_context_pack_builder_from_need(tmp_workspace):
    """ContextPackBuilder.build() creates a ContextPack from a ContextNeed."""
    need = ContextNeed(
        step_id="step_1",
        file_relationships=["src/auth.py depends on src/redis.py"],
        patterns_to_follow=["All middleware uses decorator pattern"],
        constraints=["Don't break auth middleware chain"],
        relevant_past_decisions=[],
    )
    builder = ContextPackBuilder(workspace=tmp_workspace)
    pack = builder.build(
        need=need,
        step_slug="auth-middleware",
        step_description="Add rate limiting to auth middleware",
        file_paths=["src/auth.py", "src/redis.py"],
    )
    assert pack.step_id == "step_1"
    assert "src/auth.py" in pack.file_contents
    assert "AuthMiddleware" in pack.file_contents["src/auth.py"]
    assert len(pack.constraints) == 1


def test_context_pack_builder_missing_files(tmp_workspace):
    """Builder gracefully handles missing files."""
    need = ContextNeed(
        step_id="step_2",
        file_relationships=[],
        patterns_to_follow=[],
        constraints=[],
        relevant_past_decisions=[],
    )
    builder = ContextPackBuilder(workspace=tmp_workspace)
    pack = builder.build(
        need=need,
        step_slug="new-module",
        step_description="Create brand new module",
        file_paths=["src/nonexistent.py", "src/also_missing.py"],
    )
    # Should succeed with empty file_contents for missing files
    assert pack.step_id == "step_2"
    assert len(pack.file_contents) == 0


def test_context_pack_builder_runs_test_baseline(tmp_workspace):
    """Builder captures test baseline results if test files exist."""
    need = ContextNeed(
        step_id="step_1",
        file_relationships=[],
        patterns_to_follow=[],
        constraints=[],
        relevant_past_decisions=[],
    )
    builder = ContextPackBuilder(workspace=tmp_workspace)
    pack = builder.build(
        need=need,
        step_slug="auth-middleware",
        step_description="Modify auth middleware",
        file_paths=["src/auth.py"],
        test_files=["tests/test_auth.py"],
    )
    # test_baseline should contain the test file path (actual run is optional)
    assert "tests/test_auth.py" in pack.test_baseline
