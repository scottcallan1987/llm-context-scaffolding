"""Tests for adversarial test generator (mocked httpx)."""

from unittest.mock import AsyncMock, patch

import pytest

from src.consensus.adversarial import (
    ADVERSARIAL_PROMPT,
    VALID_CATEGORIES,
    AdversarialTest,
    AdversarialTestGenerator,
)


class TestAdversarialTest:
    """Test AdversarialTest dataclass."""

    def test_creation(self):
        t = AdversarialTest(
            id="abc123",
            target_function="my_func",
            test_description="Test empty input",
            test_code="assert my_func('') == ''",
            category="edge_case",
        )
        assert t.id == "abc123"
        assert t.target_function == "my_func"
        assert t.found_bug is None

    def test_found_bug_default_none(self):
        t = AdversarialTest(
            id="x", target_function="f", test_description="d",
            test_code="pass", category="boundary",
        )
        assert t.found_bug is None

    def test_found_bug_can_be_set(self):
        t = AdversarialTest(
            id="x", target_function="f", test_description="d",
            test_code="pass", category="boundary", found_bug=True,
        )
        assert t.found_bug is True


class TestParseTests:
    """Test _parse_tests parsing logic."""

    def setup_method(self):
        self.gen = AdversarialTestGenerator()

    def test_parse_single_test(self):
        text = (
            "Some preamble text.\n"
            "### Test 1\n"
            "Description: Test empty list\n"
            "Category: edge_case\n"
            "```python\n"
            "def test_adversarial_1():\n"
            "    assert my_func([]) == []\n"
            "```\n"
        )
        tests = self.gen._parse_tests(text, "my_func")
        assert len(tests) == 1
        assert tests[0].test_description == "Test empty list"
        assert tests[0].category == "edge_case"
        assert "assert my_func([]) == []" in tests[0].test_code
        assert tests[0].target_function == "my_func"

    def test_parse_multiple_tests(self):
        text = (
            "### Test 1\n"
            "Description: Test None input\n"
            "Category: null_input\n"
            "```python\n"
            "def test_adversarial_1():\n"
            "    assert my_func(None) is None\n"
            "```\n"
            "### Test 2\n"
            "Description: Test boundary zero\n"
            "Category: boundary\n"
            "```python\n"
            "def test_adversarial_2():\n"
            "    assert my_func(0) == 0\n"
            "```\n"
        )
        tests = self.gen._parse_tests(text, "my_func")
        assert len(tests) == 2
        assert tests[0].category == "null_input"
        assert tests[1].category == "boundary"

    def test_parse_empty_response(self):
        tests = self.gen._parse_tests("", "my_func")
        assert tests == []

    def test_parse_no_code_block(self):
        text = (
            "### Test 1\n"
            "Description: Test something\n"
            "Category: edge_case\n"
            "No code block here.\n"
        )
        tests = self.gen._parse_tests(text, "my_func")
        assert tests == []

    def test_parse_invalid_category_defaults_to_edge_case(self):
        text = (
            "### Test 1\n"
            "Description: Something\n"
            "Category: invalid_category\n"
            "```python\n"
            "def test_x():\n"
            "    pass\n"
            "```\n"
        )
        tests = self.gen._parse_tests(text, "f")
        assert len(tests) == 1
        assert tests[0].category == "edge_case"

    def test_parse_all_valid_categories(self):
        for cat in VALID_CATEGORIES:
            text = (
                "### Test 1\n"
                f"Category: {cat}\n"
                "```python\n"
                "def test_x(): pass\n"
                "```\n"
            )
            tests = self.gen._parse_tests(text, "f")
            assert len(tests) == 1
            assert tests[0].category == cat

    def test_parse_missing_description_uses_default(self):
        text = (
            "### Test 1\n"
            "Category: edge_case\n"
            "```python\n"
            "def test_x(): pass\n"
            "```\n"
        )
        tests = self.gen._parse_tests(text, "my_func")
        assert tests[0].test_description == "Adversarial test for my_func"

    def test_parse_unique_ids(self):
        text = (
            "### Test 1\n"
            "```python\n"
            "def test_1(): pass\n"
            "```\n"
            "### Test 2\n"
            "```python\n"
            "def test_2(): pass\n"
            "```\n"
        )
        tests = self.gen._parse_tests(text, "f")
        assert tests[0].id != tests[1].id


class TestAdversarialTestGeneratorGenerate:
    """Test generate method with mocked httpx."""

    @pytest.mark.asyncio
    async def test_generate_success(self):
        from unittest.mock import MagicMock

        mock_response_text = (
            "### Test 1\n"
            "Description: Empty input\n"
            "Category: edge_case\n"
            "```python\n"
            "def test_adversarial_1():\n"
            "    assert func('') == ''\n"
            "```\n"
        )
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"response": mock_response_text}
        mock_resp.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_resp
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("src.consensus.adversarial.httpx.AsyncClient", return_value=mock_client):
            gen = AdversarialTestGenerator()
            tests = await gen.generate("def func(x): return x", "func", count=1)

        assert len(tests) == 1
        assert tests[0].target_function == "func"

    @pytest.mark.asyncio
    async def test_generate_returns_empty_on_error(self):
        mock_client = AsyncMock()
        mock_client.post.side_effect = Exception("Connection refused")
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("src.consensus.adversarial.httpx.AsyncClient", return_value=mock_client):
            gen = AdversarialTestGenerator()
            tests = await gen.generate("def func(x): return x", "func")

        assert tests == []

    @pytest.mark.asyncio
    async def test_generate_empty_response(self):
        from unittest.mock import MagicMock

        mock_resp = MagicMock()
        mock_resp.json.return_value = {"response": ""}
        mock_resp.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_resp
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("src.consensus.adversarial.httpx.AsyncClient", return_value=mock_client):
            gen = AdversarialTestGenerator()
            tests = await gen.generate("def func(x): return x", "func")

        assert tests == []


class TestAdversarialTestGeneratorInit:
    """Test constructor defaults."""

    def test_defaults(self):
        gen = AdversarialTestGenerator()
        assert gen.ollama_host == "http://localhost:11434"
        assert gen.model == "qwen3.5:4b"
        assert gen.timeout == 60

    def test_custom_values(self):
        gen = AdversarialTestGenerator(
            ollama_host="http://custom:1234/",
            model="llama3",
            timeout=120,
        )
        assert gen.ollama_host == "http://custom:1234"
        assert gen.model == "llama3"
        assert gen.timeout == 120

    def test_trailing_slash_stripped(self):
        gen = AdversarialTestGenerator(ollama_host="http://localhost:11434/")
        assert gen.ollama_host == "http://localhost:11434"
