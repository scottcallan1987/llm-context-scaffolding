"""Git history distiller: extract intent-to-code mappings from commits.

Inspired by MemCoder (Feb 2026): distills historical human experience
to extract latent intent-to-code mappings from past commits.
"""

import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class GitMapping:
    """An intent-to-code mapping extracted from a commit."""

    commit_hash: str
    message: str
    file_path: str
    intent: str  # Extracted "why" from the commit
    pattern_type: str  # "feat", "fix", "refactor", "perf", etc.
    diff_summary: str = ""


class GitDistiller:
    """Extracts intent-to-code mappings from git history."""

    # Conventional commit pattern
    COMMIT_PATTERN = re.compile(
        r"^(feat|fix|refactor|perf|test|docs|style|chore|ci|build)"
        r"(?:\(([^)]+)\))?\s*:\s*(.+)",
        re.IGNORECASE,
    )

    def __init__(self, repo_path: Path):
        self.repo_path = Path(repo_path)

    def distill(self, max_commits: int = 100) -> list[GitMapping]:
        """Extract mappings from recent commits."""
        commits = self._get_commits(max_commits)
        mappings = []
        for commit in commits:
            parsed = self._parse_commit(commit)
            if parsed:
                mappings.extend(parsed)
        return mappings

    def _get_commits(self, limit: int) -> list[dict]:
        """Get recent commits with files changed."""
        try:
            result = subprocess.run(
                [
                    "git",
                    "log",
                    f"--max-count={limit}",
                    "--format=%H%n%s%n%b%n---END---",
                    "--name-only",
                ],
                capture_output=True,
                text=True,
                cwd=self.repo_path,
                timeout=30,
            )
            if result.returncode != 0:
                logger.warning("git log failed: %s", result.stderr)
                return []
            return self._parse_git_log(result.stdout)
        except (subprocess.SubprocessError, FileNotFoundError) as e:
            logger.warning("Git not available: %s", e)
            return []

    def _parse_git_log(self, output: str) -> list[dict]:
        """Parse git log output into structured commits."""
        commits = []
        blocks = output.split("---END---")
        for block in blocks:
            block = block.strip()
            if not block:
                continue
            lines = block.strip().split("\n")
            if len(lines) < 2:
                continue
            commit_hash = lines[0].strip()
            subject = lines[1].strip()
            # Files are listed after the empty line
            files = [
                line.strip()
                for line in lines[2:]
                if line.strip() and not line.startswith(" ")
            ]
            # Filter out body text (non-file paths)
            files = [
                f
                for f in files
                if "/" in f or f.endswith((".py", ".js", ".ts", ".go", ".rs"))
            ]
            if commit_hash and subject:
                commits.append(
                    {
                        "hash": commit_hash[:12],
                        "subject": subject,
                        "files": files,
                    }
                )
        return commits

    def _parse_commit(self, commit: dict) -> list[GitMapping]:
        """Parse a single commit into mappings."""
        match = self.COMMIT_PATTERN.match(commit["subject"])
        if not match:
            # Non-conventional commit, use full subject as intent
            pattern_type = "other"
            intent = commit["subject"]
        else:
            pattern_type = match.group(1).lower()
            scope = match.group(2) or ""
            description = match.group(3)
            intent = f"{description} (scope: {scope})" if scope else description

        mappings = []
        for fpath in commit.get("files", []):
            mappings.append(
                GitMapping(
                    commit_hash=commit["hash"],
                    message=commit["subject"],
                    file_path=fpath,
                    intent=intent,
                    pattern_type=pattern_type,
                )
            )

        # If no files, create one mapping for the commit itself
        if not mappings:
            mappings.append(
                GitMapping(
                    commit_hash=commit["hash"],
                    message=commit["subject"],
                    file_path="",
                    intent=intent,
                    pattern_type=pattern_type,
                )
            )

        return mappings
