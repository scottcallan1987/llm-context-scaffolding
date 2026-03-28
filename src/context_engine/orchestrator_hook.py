"""Hook to integrate the context engine into the orchestrator.

Inserted between ARCHITECT (plan creation) and EXECUTE (implementation).

Flow:
1. Trio creates plan with context_needs annotations (ARCHITECT phase)
2. >>> ContextEngineHook.prepare() <<<
   - Pre-loads all files/tests/deps (PreExecutor)
   - Stages context markdown files (ContextStagingAgent)
3. For each step in EXECUTE phase:
   - ContextEngineHook.get_step_context() returns pre-positioned markdown
   - After step: ContextEngineHook.checkpoint() stores what happened
4. After all steps: ContextEngineHook.cleanup()
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from .checkpoint import CheckpointManager, SemanticCheckpoint
from .pre_executor import PreExecutor

logger = logging.getLogger(__name__)


@dataclass
class PrepareResult:
    """Result of the prepare phase."""
    staged_files: list[str] = field(default_factory=list)
    preloaded_steps: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.preloaded_steps > 0


class ContextEngineHook:
    """Integrates context engine into the orchestrator flow."""

    def __init__(
        self,
        workspace: Path,
        qdrant_host: str = "http://localhost:6333",
        ollama_host: str = "http://localhost:11434",
    ):
        self.workspace = Path(workspace)
        self.qdrant_host = qdrant_host
        self.ollama_host = ollama_host
        self.pre_executor = PreExecutor(workspace)
        self.checkpoint_mgr = CheckpointManager(
            qdrant_host=qdrant_host,
            ollama_host=ollama_host,
        )
        self._context_dir = self.workspace / ".context-scaffolding" / "context"
        self._staged_files: list[Path] = []
        self._step_count = 0

    async def prepare(self, plan_steps: list[dict]) -> PrepareResult:
        """Pre-load and stage everything. Called after ARCHITECT, before EXECUTE."""
        result = PrepareResult()

        try:
            # Pre-load all files
            preloaded = self.pre_executor.preload_for_plan(plan_steps)
            result.preloaded_steps = len(preloaded)
        except Exception as e:
            logger.error("Pre-execution failed: %s", e)
            result.errors.append(f"Pre-execution failed: {e}")

        try:
            # Stage context markdown files
            self._context_dir.mkdir(parents=True, exist_ok=True)
            for step in plan_steps:
                step_num = step.get("step_number", 0)
                slug = step.get("slug", step.get("description", "step")[:30])
                slug = "".join(c if c.isalnum() or c == "-" else "-" for c in slug.lower()).strip("-")

                # Build minimal context markdown from pre-loaded data
                ctx = self.pre_executor.get_context(step_num)
                lines = [f"# Step {step_num}: {step.get('description', 'Unknown')}"]

                if "context_needs" in step:
                    needs = step["context_needs"]
                    if needs.get("constraints"):
                        lines.append("\n## Constraints")
                        for c in needs["constraints"]:
                            lines.append(f"- {c}")
                    if needs.get("patterns_needed"):
                        lines.append("\n## Patterns to Follow")
                        for p in needs["patterns_needed"]:
                            lines.append(f"- {p}")

                if ctx and ctx.dependencies:
                    lines.append("\n## Dependencies")
                    for fpath, deps in ctx.dependencies.items():
                        lines.append(f"- {fpath} imports: {', '.join(deps)}")

                md_path = self._context_dir / f"step-{step_num:02d}-{slug}.md"
                md_path.write_text("\n".join(lines), encoding="utf-8")
                self._staged_files.append(md_path)
                result.staged_files.append(str(md_path.relative_to(self.workspace)))

            self._step_count = len(plan_steps)

        except Exception as e:
            logger.error("Context staging failed: %s", e)
            result.errors.append(f"Staging failed: {e}")

        return result

    async def get_step_context(self, step_number: int) -> Optional[str]:
        """Read the pre-positioned markdown for a step."""
        for f in self._staged_files:
            if f.name.startswith(f"step-{step_number:02d}-"):
                if f.exists():
                    return f.read_text(encoding="utf-8")
        return None

    async def checkpoint(
        self,
        step_number: int,
        summary: str,
        files_changed: list[str],
        decisions: list[str],
        test_results: dict,
    ) -> None:
        """Write semantic checkpoint after a step completes."""
        cp = SemanticCheckpoint(
            step_id=f"cp-{step_number}-{datetime.now().strftime('%Y%m%d%H%M%S')}",
            step_description=summary,
            summary=summary,
            files_changed=files_changed,
            decisions=decisions,
            tests_results=test_results,
            task_id=f"task-{step_number}",
        )
        try:
            await self.checkpoint_mgr.write_checkpoint(cp)
        except Exception as e:
            logger.warning("Checkpoint write failed (non-fatal): %s", e)

    async def cleanup(self, archive: bool = False) -> int:
        """Remove staged context files. Returns number of files cleaned."""
        count = 0
        for f in self._staged_files:
            if f.exists():
                f.unlink()
                count += 1
        self._staged_files.clear()

        # Remove context directory if empty
        if self._context_dir.exists() and not any(self._context_dir.iterdir()):
            self._context_dir.rmdir()

        return count

    async def close(self) -> None:
        """Clean up resources."""
        await self.checkpoint_mgr.close()
