"""Context Staging Agent -- pre-positions knowledge for zero-context coding.

A lightweight agent (Qwen 3.5:4b) that runs during planning to generate
focused markdown files where they will be needed. The trio ensemble creates
the plan with `context_needs` annotations. The staging agent reads these,
queries Qdrant + CodeGraphContext, and generates focused 300-500 token
markdown files at `.context/step-{N}-{slug}.md`.

These REPLACE traditional context retrieval.
"""

import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import httpx

from .context_pack import ContextNeed, ContextPack, ContextPackBuilder


def _slugify(text: str) -> str:
    """Convert text to a URL-friendly slug."""
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower().strip())
    return slug.strip("-")[:40]


def parse_context_needs(step: Any) -> ContextNeed:
    """Extract ContextNeed from a plan step's context_needs annotations.

    Args:
        step: A PlanStep (or any object with id, description, context_needs attrs)

    Returns:
        ContextNeed with parsed annotations, or empty ContextNeed if none found
    """
    step_id = getattr(step, "id", "unknown")
    needs_dict = getattr(step, "context_needs", None) or {}

    return ContextNeed(
        step_id=step_id,
        file_relationships=needs_dict.get("file_relationships", []),
        patterns_to_follow=needs_dict.get("patterns_to_follow", []),
        constraints=needs_dict.get("constraints", []),
        relevant_past_decisions=needs_dict.get("relevant_past_decisions", []),
    )


@dataclass
class StagingResult:
    """Result of staging context for a plan."""

    steps_staged: int
    context_files: list[Path]
    total_tokens_estimated: int
    errors: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        """True if all steps staged without errors."""
        return len(self.errors) == 0 and self.steps_staged == len(self.context_files)


class ContextStagingAgent:
    """Generates pre-positioned markdown from trio plan annotations.

    Runs on Qwen 3.5:4b during the planning phase. For each plan step:
    1. Parse context_needs annotations
    2. Query Qdrant for relevant past patterns/episodes
    3. Read referenced files from workspace
    4. Generate focused markdown (300-500 tokens per step)
    5. Drop files at .context/step-{N}-{slug}.md
    """

    def __init__(
        self,
        workspace: Path,
        ollama_host: str = "http://localhost:11434",
        qdrant_host: str = "http://localhost:6333",
        staging_model: str = "qwen3.5:4b",
        embedding_model: str = "nomic-embed-text",
    ):
        self.workspace = Path(workspace)
        self.ollama_host = ollama_host.rstrip("/")
        self.qdrant_host = qdrant_host.rstrip("/")
        self.staging_model = staging_model
        self.embedding_model = embedding_model
        self.context_dir = self.workspace / ".context-scaffolding" / "context"
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=60.0)
        return self._client

    async def _get_embedding(self, text: str) -> list[float]:
        """Get embedding via Ollama."""
        client = await self._get_client()
        try:
            response = await client.post(
                f"{self.ollama_host}/api/embeddings",
                json={"model": self.embedding_model, "prompt": text},
            )
            response.raise_for_status()
            return response.json().get("embedding", [])
        except Exception:
            return []

    async def _query_qdrant_patterns(
        self, query_text: str, collection: str = "scaffolding_episodes", limit: int = 3
    ) -> list[str]:
        """Query Qdrant for relevant past patterns.

        Args:
            query_text: Text to search for
            collection: Qdrant collection name
            limit: Max results to return

        Returns:
            List of relevant pattern strings
        """
        embedding = await self._get_embedding(query_text)
        if not embedding:
            return []

        client = await self._get_client()
        try:
            response = await client.post(
                f"{self.qdrant_host}/collections/{collection}/points/search",
                json={
                    "vector": embedding,
                    "limit": limit,
                    "with_payload": True,
                },
            )
            response.raise_for_status()
            results = response.json().get("result", [])
            patterns = []
            for r in results:
                payload = r.get("payload", {})
                # Extract readable text from various payload formats
                text = (
                    payload.get("summary")
                    or payload.get("approach")
                    or payload.get("task_description")
                    or str(payload)
                )
                patterns.append(text)
            return patterns
        except Exception:
            return []

    async def _enrich_with_llm(self, context_text: str, step_description: str) -> str:
        """Use Qwen 3.5:4b to enrich and focus the context.

        Takes raw gathered context and produces a focused 300-500 token
        summary optimized for the executor.
        """
        client = await self._get_client()
        prompt = (
            "You are a context preparation agent. Given the following raw context "
            "and step description, produce a focused markdown summary (300-500 tokens) "
            "that an AI coding agent will need to complete this step. "
            "Include: architectural patterns, constraints, relevant file snippets, "
            "and past decisions. Be concise and precise.\n\n"
            f"Step: {step_description}\n\n"
            f"Raw Context:\n{context_text}\n\n"
            "Focused Summary:"
        )

        try:
            response = await client.post(
                f"{self.ollama_host}/api/generate",
                json={
                    "model": self.staging_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"num_predict": 600, "temperature": 0.3},
                },
                timeout=120.0,
            )
            response.raise_for_status()
            return response.json().get("response", context_text)
        except Exception:
            return context_text

    async def stage_plan(
        self,
        plan_steps: list[Any],
        task_id: str = "",
    ) -> StagingResult:
        """Stage context for all steps in a plan.

        Args:
            plan_steps: List of PlanStep objects with context_needs annotations
            task_id: Unique task identifier

        Returns:
            StagingResult with staging outcomes
        """
        if not task_id:
            task_id = str(uuid.uuid4())

        # Ensure context directory exists
        self.context_dir.mkdir(parents=True, exist_ok=True)

        builder = ContextPackBuilder(workspace=self.workspace)
        context_files: list[Path] = []
        errors: list[str] = []
        total_tokens = 0

        for step in plan_steps:
            try:
                # 1. Parse context needs
                need = parse_context_needs(step)

                # 2. Query Qdrant for past patterns
                query_text = getattr(step, "description", str(step))
                past_patterns = await self._query_qdrant_patterns(query_text)
                need.relevant_past_decisions.extend(past_patterns)

                # 3. Determine files to read
                file_path = getattr(step, "file_path", None)
                file_paths = [file_path] if file_path else []
                test_file = getattr(step, "test_file", None)
                test_files = [test_file] if test_file else []

                # 4. Build context pack
                slug = _slugify(getattr(step, "description", step.id)[:40])
                pack = builder.build(
                    need=need,
                    step_slug=slug,
                    step_description=query_text,
                    file_paths=file_paths,
                    test_files=test_files,
                )

                # 5. Optionally enrich with LLM
                raw_md = pack.to_markdown()
                enriched = await self._enrich_with_llm(raw_md, query_text)

                # 6. Write to filesystem
                filename = f"step-{need.step_id.replace('step_', '')}-{slug}.md"
                filepath = self.context_dir / filename
                filepath.write_text(enriched, encoding="utf-8")
                context_files.append(filepath)

                # Estimate tokens (~4 chars per token)
                total_tokens += len(enriched) // 4

            except Exception as e:
                step_id = getattr(step, "id", "unknown")
                errors.append(f"Step {step_id}: {str(e)}")

        return StagingResult(
            steps_staged=len(plan_steps),
            context_files=context_files,
            total_tokens_estimated=total_tokens,
            errors=errors,
        )

    def cleanup(self) -> None:
        """Remove all staged context files."""
        if self.context_dir.exists():
            for f in self.context_dir.glob("step-*.md"):
                f.unlink(missing_ok=True)

    async def archive_to_qdrant(self, collection: str = "context_archive") -> int:
        """Archive staged context files to Qdrant before deletion.

        Returns:
            Number of files archived
        """
        if not self.context_dir.exists():
            return 0

        archived = 0
        for f in self.context_dir.glob("step-*.md"):
            content = f.read_text(encoding="utf-8")
            embedding = await self._get_embedding(content)
            if not embedding:
                continue

            client = await self._get_client()
            point_id = str(uuid.uuid4())
            try:
                await client.put(
                    f"{self.qdrant_host}/collections/{collection}/points",
                    json={
                        "points": [
                            {
                                "id": point_id,
                                "vector": embedding,
                                "payload": {
                                    "filename": f.name,
                                    "content": content,
                                },
                            }
                        ]
                    },
                )
                archived += 1
            except Exception:
                pass

        return archived

    async def close(self) -> None:
        """Close HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None
