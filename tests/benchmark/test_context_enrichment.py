"""Tests for context enrichment module."""

import pytest
from types import SimpleNamespace

from src.benchmark.context_enrichment import (
    _extract_files,
    _extract_functions,
    _extract_relationships,
    enrich_task_prompt,
)


# ---------------------------------------------------------------------------
# _extract_files
# ---------------------------------------------------------------------------

class TestExtractFiles:
    def test_file_colon_pattern(self):
        context = (
            "# file: utils.py\n"
            "def add(a, b):\n    return a + b\n"
            "# file: main.py\n"
            "from utils import add\nprint(add(1, 2))\n"
        )
        files = _extract_files(context)
        assert "utils.py" in files
        assert "main.py" in files
        assert "def add" in files["utils.py"]

    def test_dash_separator_pattern(self):
        context = (
            "--- utils.py ---\n"
            "def add(a, b):\n    return a + b\n"
            "--- main.py ---\n"
            "from utils import add\nprint(add(1, 2))\n"
        )
        files = _extract_files(context)
        assert "utils.py" in files
        assert "main.py" in files

    def test_comment_header_pattern(self):
        """The pattern used by multifile_coherence tasks: # filename.py separated by ---."""
        context = (
            "# utils.py\n"
            "def calculate_total(items):\n    return sum(items)\n"
            "\n---\n"
            "# service.py\n"
            "from utils import calculate_total\n"
            "total = calculate_total([1, 2])\n"
        )
        files = _extract_files(context)
        assert "utils.py" in files
        assert "service.py" in files
        assert "calculate_total" in files["utils.py"]

    def test_no_files_returns_empty(self):
        assert _extract_files("just some plain text") == {}

    def test_empty_string(self):
        assert _extract_files("") == {}


# ---------------------------------------------------------------------------
# _extract_functions
# ---------------------------------------------------------------------------

class TestExtractFunctions:
    def test_finds_defs(self):
        code = (
            "def foo(a):\n    pass\n"
            "def bar(b, c):\n    pass\n"
        )
        funcs = _extract_functions(code)
        assert "foo" in funcs
        assert "bar" in funcs

    def test_finds_methods(self):
        code = (
            "class Svc:\n"
            "    def process(self, data):\n        pass\n"
            "    def validate(self, x):\n        pass\n"
        )
        funcs = _extract_functions(code)
        assert "process" in funcs
        assert "validate" in funcs

    def test_no_functions(self):
        assert _extract_functions("x = 1\ny = 2\n") == []


# ---------------------------------------------------------------------------
# _extract_relationships
# ---------------------------------------------------------------------------

class TestExtractRelationships:
    def test_detects_cross_file_calls(self):
        files = {
            "utils.py": "def calculate_total(items):\n    return sum(items)\n",
            "service.py": "from utils import calculate_total\ntotal = calculate_total([1])\n",
        }
        rels = _extract_relationships(files)
        assert "service.py" in rels
        assert any("calculate_total()" in r for r in rels["service.py"])

    def test_no_cross_file_calls(self):
        files = {
            "a.py": "def foo():\n    pass\nfoo()\n",
            "b.py": "def bar():\n    pass\nbar()\n",
        }
        rels = _extract_relationships(files)
        # No cross-file calls, should be empty
        assert rels == {}

    def test_multiple_callers(self):
        files = {
            "utils.py": "def helper():\n    pass\n",
            "a.py": "helper()\n",
            "b.py": "helper()\n",
        }
        rels = _extract_relationships(files)
        assert "a.py" in rels
        assert "b.py" in rels


# ---------------------------------------------------------------------------
# enrich_task_prompt
# ---------------------------------------------------------------------------

class TestEnrichTaskPrompt:
    def _make_task(self, prompt, context_text=None):
        return SimpleNamespace(prompt=prompt, context_text=context_text)

    def test_no_context_returns_original(self):
        task = self._make_task("do something")
        assert enrich_task_prompt(task) == "do something"

    def test_no_files_in_context_returns_original(self):
        task = self._make_task("do something", context_text="just plain text")
        assert enrich_task_prompt(task) == "do something"

    def test_adds_structural_info(self):
        context = (
            "# utils.py\n"
            "def calculate_total(items):\n    return sum(items)\n"
            "\n---\n"
            "# service.py\n"
            "from utils import calculate_total\n"
            "total = calculate_total([1, 2])\n"
        )
        task = self._make_task("Rename calculate_total", context_text=context)
        enriched = enrich_task_prompt(task)

        assert "## File Structure and Relationships" in enriched
        assert "utils.py" in enriched
        assert "service.py" in enriched
        assert "calculate_total" in enriched
        assert "MUST update ALL callers" in enriched
        # Original prompt should still be present
        assert "Rename calculate_total" in enriched

    def test_includes_call_relationships(self):
        context = (
            "# utils.py\n"
            "def calculate_total(items):\n    return sum(items)\n"
            "\n---\n"
            "# main.py\n"
            "from utils import calculate_total\n"
            "print(calculate_total([10, 20]))\n"
        )
        task = self._make_task("Rename it", context_text=context)
        enriched = enrich_task_prompt(task)
        assert "Call Relationships" in enriched
        assert "main.py calls calculate_total()" in enriched

    def test_none_context_returns_original(self):
        task = self._make_task("hello", context_text=None)
        assert enrich_task_prompt(task) == "hello"
