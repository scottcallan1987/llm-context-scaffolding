import pytest
from pathlib import Path

from src.context_engine.pre_executor import PreExecutor, PreloadedContext


def test_preloaded_context_defaults():
    ctx = PreloadedContext(step_number=1)
    assert ctx.step_number == 1
    assert ctx.file_contents == {}
    assert ctx.file_hashes == {}
    assert ctx.dependencies == {}


def test_preload_reads_existing_files(tmp_path):
    # Create synthetic files
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("import os\nprint('hello')\n")
    (tmp_path / "src" / "utils.py").write_text("def helper(): pass\n")

    pre = PreExecutor(workspace=tmp_path)
    result = pre.preload_for_plan([
        {"step_number": 1, "files_needed": ["src/main.py", "src/utils.py"]},
    ])

    assert 1 in result
    ctx = result[1]
    assert "src/main.py" in ctx.file_contents
    assert "src/utils.py" in ctx.file_contents
    assert "import os" in ctx.file_contents["src/main.py"]
    assert len(ctx.file_hashes) == 2


def test_preload_handles_missing_files(tmp_path):
    pre = PreExecutor(workspace=tmp_path)
    result = pre.preload_for_plan([
        {"step_number": 1, "files_needed": ["nonexistent.py"]},
    ])

    ctx = result[1]
    assert "nonexistent.py" not in ctx.file_contents


def test_get_context(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    pre = PreExecutor(workspace=tmp_path)
    pre.preload_for_plan([{"step_number": 1, "files_needed": ["a.py"]}])

    assert pre.get_context(1) is not None
    assert pre.get_context(99) is None


def test_detect_changes(tmp_path):
    (tmp_path / "a.py").write_text("original content\n")
    pre = PreExecutor(workspace=tmp_path)
    pre.preload_for_plan([{"step_number": 1, "files_needed": ["a.py"]}])

    # No changes yet
    assert pre.detect_changes(1) == []

    # Modify the file
    (tmp_path / "a.py").write_text("modified content\n")
    changed = pre.detect_changes(1)
    assert "a.py" in changed


def test_detect_changes_deleted_file(tmp_path):
    (tmp_path / "a.py").write_text("content\n")
    pre = PreExecutor(workspace=tmp_path)
    pre.preload_for_plan([{"step_number": 1, "files_needed": ["a.py"]}])

    (tmp_path / "a.py").unlink()
    changed = pre.detect_changes(1)
    assert "a.py" in changed


def test_extract_imports(tmp_path):
    (tmp_path / "mod.py").write_text(
        "import os\nimport sys\nfrom pathlib import Path\nfrom datetime import datetime\n"
    )
    pre = PreExecutor(workspace=tmp_path)
    result = pre.preload_for_plan([{"step_number": 1, "files_needed": ["mod.py"]}])

    deps = result[1].dependencies.get("mod.py", [])
    assert "os" in deps
    assert "sys" in deps
    assert "pathlib" in deps
    assert "datetime" in deps


def test_multiple_steps(tmp_path):
    (tmp_path / "a.py").write_text("a = 1\n")
    (tmp_path / "b.py").write_text("b = 2\n")

    pre = PreExecutor(workspace=tmp_path)
    result = pre.preload_for_plan([
        {"step_number": 1, "files_needed": ["a.py"]},
        {"step_number": 2, "files_needed": ["b.py"]},
    ])

    assert len(result) == 2
    assert "a.py" in result[1].file_contents
    assert "b.py" in result[2].file_contents
