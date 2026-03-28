"""Autonomous researcher: discovers techniques to improve the benchmark.

Adapted from Karpathy's autoresearch:
- Identifies weakest benchmark dimension
- Searches for techniques via arxiv/web
- Proposes improvements
- Tests them against the benchmark
- Keeps improvements, discards regressions

Uses MCP research tools (deep_research, arxiv_search).
"""

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import httpx

logger = logging.getLogger(__name__)


def _log(msg: str) -> None:
    print(msg, flush=True)


@dataclass
class ResearchFinding:
    """A technique discovered through research."""

    id: str
    title: str
    source: str  # "arxiv", "web", "deep_research"
    summary: str
    technique: str  # Actionable technique description
    target_dimension: str  # Which benchmark dimension this could improve
    relevance_score: float = 0.0  # 0-1 estimated relevance
    url: str = ""
    discovered_at: datetime = field(default_factory=datetime.now)


@dataclass
class ExperimentResult:
    """Result of testing a discovered technique."""

    finding: ResearchFinding
    baseline_id: str
    after_id: str
    improved: bool
    deltas: dict = field(default_factory=dict)
    verdict: str = ""  # "KEEP" or "DISCARD"


class AutoResearcher:
    """Discovers and tests techniques to improve coding ability."""

    def __init__(
        self,
        smcp_url: str = "http://localhost:8090",
        ollama_host: str = "http://localhost:11434",
        timeout: int = 120,
    ):
        self.smcp_url = smcp_url.rstrip("/")
        self.ollama_host = ollama_host.rstrip("/")
        self.timeout = timeout
        self._findings: list[ResearchFinding] = []

    async def identify_weakness(self, run_scores: dict[str, float]) -> str:
        """Identify the weakest benchmark dimension from scores.

        Args:
            run_scores: dict of dimension_name -> score

        Returns:
            Name of the weakest dimension.
        """
        if not run_scores:
            return "context_retention"
        return min(run_scores, key=run_scores.get)

    async def research_technique(
        self, dimension: str, max_results: int = 5
    ) -> list[ResearchFinding]:
        """Search for techniques to improve a specific dimension.

        Uses MCP tools (arxiv_search, deep_research) via the S-MCP HTTP API.
        Falls back to Ollama brainstorming if MCP is unavailable.
        """
        findings = []

        # Map dimensions to search queries
        queries = {
            "context_retention": "improving LLM context retention long context coding agent 2026",
            "multifile_coherence": "multi-file code refactoring AI agent cross-file consistency 2026",
            "architectural_reasoning": "AI code architectural understanding design pattern recognition 2026",
            "autonomy": "autonomous AI coding agent long-running task self-correction 2026",
            "fix_iterations": "AI debugging fewer iterations self-correcting code generation 2026",
            "novel_solving": "cross-file bug detection root cause analysis AI agent 2026",
        }
        query = queries.get(dimension, f"improving AI coding {dimension} 2026")

        _log(f"  Researching: {query}")

        # Try arxiv_search via MCP
        arxiv_results = await self._call_mcp_tool(
            "arxiv_search",
            {
                "query": query,
                "max_results": max_results,
                "sort_by": "submittedDate",
                "days_back": 90,
            },
        )

        if arxiv_results and "result" in arxiv_results:
            # Parse arxiv results (they come as a text string)
            result_text = arxiv_results["result"]
            # Extract paper titles and URLs from the formatted text
            papers = self._parse_arxiv_results(result_text)
            for paper in papers[:max_results]:
                findings.append(
                    ResearchFinding(
                        id=str(uuid.uuid4())[:8],
                        title=paper.get("title", "Unknown"),
                        source="arxiv",
                        summary=paper.get("abstract", "")[:500],
                        technique=f"Apply technique from: {paper.get('title', 'Unknown')}",
                        target_dimension=dimension,
                        url=paper.get("url", ""),
                    )
                )

        # If no MCP results, use Ollama to brainstorm
        if not findings:
            _log("  MCP unavailable, brainstorming with Ollama...")
            brainstormed = await self._brainstorm_with_ollama(dimension)
            findings.extend(brainstormed)

        self._findings.extend(findings)
        _log(f"  Found {len(findings)} techniques for {dimension}")
        return findings

    async def _call_mcp_tool(self, tool_name: str, params: dict) -> Optional[dict]:
        """Call an MCP tool via the S-MCP HTTP API."""
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(
                    f"{self.smcp_url}/api/tools/{tool_name}",
                    json=params,
                )
                if resp.status_code == 200:
                    return resp.json()
                logger.debug("MCP tool %s returned %d", tool_name, resp.status_code)
                return None
        except Exception as e:
            logger.debug("MCP tool %s failed: %s", tool_name, e)
            return None

    async def _brainstorm_with_ollama(self, dimension: str) -> list[ResearchFinding]:
        """Use Ollama to brainstorm techniques when MCP is unavailable."""
        prompt = (
            f"You are an AI research scientist. Suggest 3 concrete, implementable techniques "
            f"to improve an AI coding agent's performance on '{dimension}' tasks.\n\n"
            f"For each technique, provide:\n"
            f"1. A short title\n"
            f"2. A one-paragraph description of the technique\n"
            f"3. Why it would help with {dimension}\n\n"
            f"Focus on techniques that can be implemented in a Python coding agent "
            f"using local LLMs (4B-30B parameters) with 40GB VRAM."
        )

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(
                    f"{self.ollama_host}/api/generate",
                    json={
                        "model": "qwen3.5:4b",
                        "prompt": prompt,
                        "stream": False,
                        "options": {"num_ctx": 8192},
                    },
                )
                data = resp.json()
                response = data.get("response", "")

                # Parse into findings (simple split on numbered items)
                findings = []
                sections = response.split("\n1.")
                if len(sections) < 2:
                    sections = response.split("\n#")

                for i, section in enumerate(sections[1:], 1):
                    findings.append(
                        ResearchFinding(
                            id=str(uuid.uuid4())[:8],
                            title=f"Brainstormed technique {i} for {dimension}",
                            source="ollama_brainstorm",
                            summary=section[:500].strip(),
                            technique=section[:200].strip(),
                            target_dimension=dimension,
                        )
                    )

                return findings[:3]
        except Exception as e:
            logger.warning("Ollama brainstorm failed: %s", e)
            return []

    def _parse_arxiv_results(self, text: str) -> list[dict]:
        """Parse arxiv search results text into structured data."""
        papers = []
        current: dict = {}
        for line in text.split("\n"):
            line = line.strip()
            if line and line[0].isdigit() and ". " in line:
                if current:
                    papers.append(current)
                current = {"title": line.split(". ", 1)[-1] if ". " in line else line}
            elif line.startswith("URL:"):
                current["url"] = line.split("URL:", 1)[-1].strip()
            elif line.startswith("Published:"):
                current["date"] = line.split("Published:", 1)[-1].strip()
            elif not line.startswith("Authors:") and len(line) > 50:
                current["abstract"] = current.get("abstract", "") + " " + line
        if current:
            papers.append(current)
        return papers

    def get_findings(self) -> list[ResearchFinding]:
        """Get all research findings from this session."""
        return list(self._findings)
