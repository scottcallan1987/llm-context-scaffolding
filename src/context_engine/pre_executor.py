"""Deterministic pre-execution: load everything needed BEFORE coding.

Since the trio's plan specifies every file, test, and dependency,
we can pre-load ALL of it before writing a single line of code.
This is NOT speculative -- it's deterministic because the plan is
already verified by majority vote.
"""

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class PreloadedContext:
    """Everything pre-loaded for a single plan step."""
    step_number: int
    file_contents: dict[str, str] = field(default_factory=dict)
    file_hashes: dict[str, str] = field(default_factory=dict)
    dependencies: dict[str, list[str]] = field(default_factory=dict)


class PreExecutor:
    """Pre-loads all files and dependencies for a plan before execution."""

    def __init__(self, workspace: Path):
        self.workspace = Path(workspace)
        self._cache: dict[int, PreloadedContext] = {}

    def preload_for_plan(self, plan_steps: list[dict]) -> dict[int, PreloadedContext]:
        """Pre-load all files mentioned in every plan step."""
        self._cache.clear()
        for i, step in enumerate(plan_steps):
            step_num = step.get("step_number", i + 1)
            ctx = PreloadedContext(step_number=step_num)

            # Collect all file paths from the step
            files = set()
            for key in ("files_needed", "files_to_modify", "files_to_create", "files"):
                files.update(step.get(key, []))

            # Read and hash each file
            for fpath in files:
                full_path = self.workspace / fpath
                if full_path.exists() and full_path.is_file():
                    try:
                        content = full_path.read_text(encoding="utf-8", errors="replace")
                        ctx.file_contents[fpath] = content
                        ctx.file_hashes[fpath] = hashlib.sha256(
                            content.encode("utf-8")
                        ).hexdigest()
                    except Exception as e:
                        logger.warning("Failed to read %s: %s", fpath, e)
                else:
                    logger.debug("File not found (may be created): %s", fpath)

            # Extract simple import-based dependencies
            for fpath, content in ctx.file_contents.items():
                deps = self._extract_imports(content)
                if deps:
                    ctx.dependencies[fpath] = deps

            self._cache[step_num] = ctx

        return dict(self._cache)

    def get_context(self, step_number: int) -> Optional[PreloadedContext]:
        """Get pre-loaded context for a specific step."""
        return self._cache.get(step_number)

    def detect_changes(self, step_number: int) -> list[str]:
        """Compare current file state to pre-loaded hashes. Return changed files."""
        ctx = self._cache.get(step_number)
        if ctx is None:
            return []

        changed = []
        for fpath, original_hash in ctx.file_hashes.items():
            full_path = self.workspace / fpath
            if not full_path.exists():
                changed.append(fpath)
                continue
            try:
                current = full_path.read_text(encoding="utf-8", errors="replace")
                current_hash = hashlib.sha256(current.encode("utf-8")).hexdigest()
                if current_hash != original_hash:
                    changed.append(fpath)
            except Exception:
                changed.append(fpath)

        return changed

    @staticmethod
    def _extract_imports(content: str) -> list[str]:
        """Extract imported module names from Python source."""
        imports = []
        for line in content.splitlines():
            line = line.strip()
            if line.startswith("import "):
                parts = line.split()
                if len(parts) >= 2:
                    imports.append(parts[1].split(".")[0])
            elif line.startswith("from ") and " import " in line:
                parts = line.split()
                if len(parts) >= 2:
                    imports.append(parts[1].split(".")[0])
        return imports
