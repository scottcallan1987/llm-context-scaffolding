"""Context Pack -- the pre-positioned knowledge unit for a single plan step.

A ContextPack holds all the context an executor needs for one step:
architectural patterns, file contents, dependencies, past decisions,
constraints, and test baselines. It renders to a focused 300-500 token
markdown file that replaces traditional context retrieval.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ContextNeed:
    """What knowledge the executor will need for a step.

    Parsed from the trio ensemble's `context_needs` annotations.
    """

    step_id: str
    file_relationships: list[str] = field(default_factory=list)
    patterns_to_follow: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    relevant_past_decisions: list[str] = field(default_factory=list)


@dataclass
class ContextPack:
    """All pre-positioned context for a single plan step.

    Rendered to markdown and dropped at .context/step-{N}-{slug}.md
    before the executor runs.
    """

    step_id: str
    step_slug: str
    architectural_context: str
    file_contents: dict[str, str]  # path -> content
    dependency_info: str
    past_patterns: list[str]
    constraints: list[str]
    test_baseline: dict[str, str]  # test_path -> PASS/FAIL/UNKNOWN

    def to_markdown(self) -> str:
        """Render to a focused markdown string (target: 300-500 tokens)."""
        sections = []

        sections.append(f"# Context: Step {self.step_id}")
        sections.append("")

        if self.architectural_context:
            sections.append("## Architectural Context")
            sections.append(self.architectural_context)
            sections.append("")

        if self.dependency_info:
            sections.append("## Dependencies")
            sections.append(self.dependency_info)
            sections.append("")

        if self.constraints:
            sections.append("## Constraints")
            for c in self.constraints:
                sections.append(f"- {c}")
            sections.append("")

        if self.past_patterns:
            sections.append("## Past Patterns")
            for p in self.past_patterns:
                sections.append(f"- {p}")
            sections.append("")

        if self.file_contents:
            sections.append("## Key File Snippets")
            for path, content in self.file_contents.items():
                # Truncate to keep markdown focused
                lines = content.strip().split("\n")
                snippet = "\n".join(lines[:30])
                if len(lines) > 30:
                    snippet += f"\n# ... ({len(lines) - 30} more lines)"
                sections.append(f"### {path}")
                sections.append(f"```python\n{snippet}\n```")
            sections.append("")

        if self.test_baseline:
            sections.append("## Test Baseline")
            for test_path, status in self.test_baseline.items():
                sections.append(f"- `{test_path}`: {status}")
            sections.append("")

        return "\n".join(sections)

    def write_markdown(self, context_dir: Path) -> Path:
        """Write markdown to context dir as step-{N}-{slug}.md."""
        filename = f"step-{self.step_id.replace('step_', '')}-{self.step_slug}.md"
        filepath = context_dir / filename
        filepath.write_text(self.to_markdown(), encoding="utf-8")
        return filepath


class ContextPackBuilder:
    """Builds ContextPacks from ContextNeeds and workspace files.

    Reads actual file contents from the workspace, captures test baselines,
    and assembles everything into a focused pack.
    """

    def __init__(self, workspace: Path):
        self.workspace = Path(workspace)

    def build(
        self,
        need: ContextNeed,
        step_slug: str,
        step_description: str,
        file_paths: Optional[list[str]] = None,
        test_files: Optional[list[str]] = None,
    ) -> ContextPack:
        """Build a ContextPack from a ContextNeed.

        Args:
            need: What knowledge the executor needs
            step_slug: URL-friendly slug for the step
            step_description: Human-readable step description
            file_paths: Source files to include content from
            test_files: Test files to capture baseline for
        """
        # Read file contents
        file_contents: dict[str, str] = {}
        for fp in file_paths or []:
            full_path = self.workspace / fp
            if full_path.exists() and full_path.is_file():
                try:
                    file_contents[fp] = full_path.read_text(encoding="utf-8")
                except Exception:
                    pass

        # Build architectural context from patterns
        arch_parts = []
        if need.patterns_to_follow:
            arch_parts.extend(need.patterns_to_follow)
        if need.file_relationships:
            arch_parts.append("File relationships: " + "; ".join(need.file_relationships))
        architectural_context = "\n".join(arch_parts) if arch_parts else step_description

        # Capture test baseline
        test_baseline: dict[str, str] = {}
        for tf in test_files or []:
            test_path = self.workspace / tf
            if test_path.exists():
                test_baseline[tf] = "EXISTS"
            else:
                test_baseline[tf] = "MISSING"

        return ContextPack(
            step_id=need.step_id,
            step_slug=step_slug,
            architectural_context=architectural_context,
            file_contents=file_contents,
            dependency_info="\n".join(need.file_relationships) if need.file_relationships else "",
            past_patterns=need.relevant_past_decisions,
            constraints=need.constraints,
            test_baseline=test_baseline,
        )
