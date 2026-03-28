"""Tests for local judge module (mocked httpx)."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.consensus.local_judge import (
    JUDGE_PROMPT,
    JudgmentResult,
    LocalJudge,
)


class TestJudgmentResult:
    """Test JudgmentResult dataclass."""

    def test_should_escalate_when_failed(self):
        result = JudgmentResult(passed=False, confidence=0.9)
        assert result.should_escalate is True

    def test_should_escalate_when_low_confidence(self):
        result = JudgmentResult(passed=True, confidence=0.5)
        assert result.should_escalate is True

    def test_should_not_escalate_when_passed_and_confident(self):
        result = JudgmentResult(passed=True, confidence=0.9)
        assert result.should_escalate is False

    def test_should_escalate_at_threshold(self):
        result = JudgmentResult(passed=True, confidence=0.7)
        assert result.should_escalate is False

    def test_should_escalate_just_below_threshold(self):
        result = JudgmentResult(passed=True, confidence=0.69)
        assert result.should_escalate is True


class TestLocalJudgeParseResponse:
    """Test response parsing logic."""

    def setup_method(self):
        self.judge = LocalJudge()

    def test_parse_pass_response(self):
        text = "PASS\nConfidence: 0.95\nIssues: none"
        result = self.judge._parse_response(text, tokens=42)
        assert result.passed is True
        assert result.confidence == 0.95
        assert result.issues == []
        assert result.tokens_used == 42

    def test_parse_fail_response(self):
        text = "FAIL\nConfidence: 0.8\nIssues: Missing error handling"
        result = self.judge._parse_response(text, tokens=30)
        assert result.passed is False
        assert result.confidence == 0.8
        assert "Missing error handling" in result.issues

    def test_parse_fail_overrides_pass(self):
        # If both "pass" and "fail" appear, fail wins
        text = "FAIL - does not pass basic checks\nConfidence: 0.6"
        result = self.judge._parse_response(text, tokens=10)
        assert result.passed is False

    def test_parse_issues_with_bullet_list(self):
        text = (
            "FAIL\n"
            "Confidence: 0.7\n"
            "Issues:\n"
            "- No input validation\n"
            "- Missing docstring\n"
        )
        result = self.judge._parse_response(text, tokens=20)
        assert result.passed is False
        assert len(result.issues) >= 2

    def test_parse_default_confidence_when_missing(self):
        text = "PASS\nNo issues found."
        result = self.judge._parse_response(text, tokens=5)
        assert result.confidence == 0.5  # default

    def test_reasoning_truncated(self):
        long_text = "PASS\n" + "x" * 1000
        result = self.judge._parse_response(long_text, tokens=1)
        assert len(result.reasoning) <= 500


class TestLocalJudgeAsync:
    """Test async judge method with mocked httpx."""

    @pytest.mark.asyncio
    async def test_judge_pass(self):
        judge = LocalJudge()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {
            "response": "PASS\nConfidence: 0.9\nIssues: none",
            "eval_count": 50,
        }

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.post = AsyncMock(return_value=mock_response)

        with patch("src.consensus.local_judge.httpx.AsyncClient", return_value=mock_client):
            result = await judge.judge("def add(a, b): return a + b", context="simple math")

        assert result.passed is True
        assert result.confidence == 0.9
        assert result.tokens_used == 50

    @pytest.mark.asyncio
    async def test_judge_fail(self):
        judge = LocalJudge()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {
            "response": "FAIL\nConfidence: 0.8\nIssues: No error handling",
            "eval_count": 35,
        }

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.post = AsyncMock(return_value=mock_response)

        with patch("src.consensus.local_judge.httpx.AsyncClient", return_value=mock_client):
            result = await judge.judge("def divide(a, b): return a / b")

        assert result.passed is False
        assert result.should_escalate is True

    @pytest.mark.asyncio
    async def test_judge_fails_open_on_connection_error(self):
        judge = LocalJudge()
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.post = AsyncMock(side_effect=ConnectionError("refused"))

        with patch("src.consensus.local_judge.httpx.AsyncClient", return_value=mock_client):
            result = await judge.judge("def foo(): pass")

        # Fails open: passes to trio
        assert result.passed is True
        assert result.confidence == 0.0
        assert "unavailable" in result.reasoning.lower()

    @pytest.mark.asyncio
    async def test_judge_fails_open_on_timeout(self):
        judge = LocalJudge(timeout=1)
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.post = AsyncMock(side_effect=TimeoutError("timed out"))

        with patch("src.consensus.local_judge.httpx.AsyncClient", return_value=mock_client):
            result = await judge.judge("def foo(): pass")

        assert result.passed is True
        assert result.confidence == 0.0


class TestJudgePrompt:
    """Test prompt template."""

    def test_prompt_includes_code_and_context(self):
        prompt = JUDGE_PROMPT.format(code="def x(): pass", context="utility function")
        assert "def x(): pass" in prompt
        assert "utility function" in prompt

    def test_prompt_has_expected_structure(self):
        prompt = JUDGE_PROMPT.format(code="...", context="...")
        assert "PASS or FAIL" in prompt
        assert "Confidence" in prompt
        assert "Issues" in prompt
