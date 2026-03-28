import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from src.benchmark.researcher import (
    AutoResearcher,
    ResearchFinding,
)


@pytest.mark.asyncio
async def test_identify_weakness():
    researcher = AutoResearcher()
    scores = {
        "context_retention": 0.67,
        "multifile_coherence": 0.0,
        "architectural_reasoning": 1.0,
        "fix_iterations": 1.0,
    }
    weakness = await researcher.identify_weakness(scores)
    assert weakness == "multifile_coherence"


@pytest.mark.asyncio
async def test_identify_weakness_empty():
    researcher = AutoResearcher()
    weakness = await researcher.identify_weakness({})
    assert weakness == "context_retention"


def test_parse_arxiv_results():
    researcher = AutoResearcher()
    text = """1. Memory-Keyed Attention for Long Context
   Authors: Someone
   Published: 2026-03-21
   URL: http://arxiv.org/abs/2603.20586
   This paper proposes a novel attention mechanism that integrates multi-level KV caches for efficient long-context reasoning.

2. Active Context Compression
   Authors: Other Person
   Published: 2026-01-12
   URL: http://arxiv.org/abs/2601.07190
   Large Language Model agents struggle with context bloat during extended software engineering tasks."""

    papers = researcher._parse_arxiv_results(text)
    assert len(papers) == 2
    assert "Memory-Keyed" in papers[0]["title"]
    assert papers[0]["url"] == "http://arxiv.org/abs/2603.20586"


def test_research_finding_dataclass():
    finding = ResearchFinding(
        id="test-1",
        title="Test Technique",
        source="arxiv",
        summary="A great technique",
        technique="Apply X to Y",
        target_dimension="multifile_coherence",
    )
    assert finding.relevance_score == 0.0
    assert finding.source == "arxiv"


@pytest.mark.asyncio
async def test_brainstorm_fallback():
    """When MCP is unavailable, falls back to Ollama brainstorming."""
    researcher = AutoResearcher(smcp_url="http://nonexistent:9999")

    # Mock httpx.AsyncClient to control both MCP and Ollama calls
    with patch("httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

        # First call fails (MCP), second succeeds (Ollama)
        mock_resp_fail = MagicMock()
        mock_resp_fail.status_code = 500

        mock_resp_ok = MagicMock()
        mock_resp_ok.status_code = 200
        mock_resp_ok.json.return_value = {
            "response": "1. Technique A\nDescription of technique A\n\n1. Technique B\nDescription of B"
        }

        mock_client.post = AsyncMock(side_effect=[mock_resp_fail, mock_resp_ok])

        findings = await researcher.research_technique("multifile_coherence")
        # Should have at least attempted research
        assert isinstance(findings, list)
