"""Tests for the git history distiller."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.cortex.git_distiller import GitDistiller, GitMapping


class TestGitDistillerParsing:
    """Test commit message parsing without subprocess."""

    def setup_method(self):
        self.distiller = GitDistiller(repo_path=Path("/tmp/fake-repo"))

    def test_conventional_feat_commit(self):
        commit = {
            "hash": "abc123def456",
            "subject": "feat(cortex): add working memory compression",
            "files": ["src/cortex/working_memory.py"],
        }
        mappings = self.distiller._parse_commit(commit)
        assert len(mappings) == 1
        m = mappings[0]
        assert m.pattern_type == "feat"
        assert m.intent == "add working memory compression (scope: cortex)"
        assert m.file_path == "src/cortex/working_memory.py"

    def test_conventional_fix_commit(self):
        commit = {
            "hash": "def456abc123",
            "subject": "fix: resolve token counting bug",
            "files": ["src/utils.py"],
        }
        mappings = self.distiller._parse_commit(commit)
        assert len(mappings) == 1
        assert mappings[0].pattern_type == "fix"
        assert mappings[0].intent == "resolve token counting bug"

    def test_conventional_refactor_no_scope(self):
        commit = {
            "hash": "111222333444",
            "subject": "refactor: simplify episodic store API",
            "files": [],
        }
        mappings = self.distiller._parse_commit(commit)
        assert len(mappings) == 1
        assert mappings[0].pattern_type == "refactor"
        assert "(scope:" not in mappings[0].intent

    def test_non_conventional_commit_fallback(self):
        commit = {
            "hash": "aaa111bbb222",
            "subject": "Update README with new instructions",
            "files": ["README.md"],
        }
        mappings = self.distiller._parse_commit(commit)
        assert len(mappings) == 1
        assert mappings[0].pattern_type == "other"
        assert mappings[0].intent == "Update README with new instructions"

    def test_multiple_files_in_commit(self):
        commit = {
            "hash": "multi12345678",
            "subject": "feat(api): add new endpoints",
            "files": ["src/api/routes.py", "src/api/models.py", "tests/test_api.py"],
        }
        mappings = self.distiller._parse_commit(commit)
        assert len(mappings) == 3
        for m in mappings:
            assert m.pattern_type == "feat"
            assert m.commit_hash == "multi12345678"

    def test_commit_with_no_files_creates_single_mapping(self):
        commit = {
            "hash": "nofiles123456",
            "subject": "chore: update dependencies",
            "files": [],
        }
        mappings = self.distiller._parse_commit(commit)
        assert len(mappings) == 1
        assert mappings[0].file_path == ""
        assert mappings[0].pattern_type == "chore"


class TestGitLogParsing:
    """Test raw git log output parsing."""

    def setup_method(self):
        self.distiller = GitDistiller(repo_path=Path("/tmp/fake-repo"))

    def test_parse_git_log_with_files(self):
        output = (
            "abc123def456789012345678901234567890abcd\n"
            "feat(cortex): add memory tiers\n"
            "\n"
            "src/cortex/working_memory.py\n"
            "src/cortex/episodic_memory.py\n"
            "---END---\n"
        )
        commits = self.distiller._parse_git_log(output)
        assert len(commits) == 1
        assert commits[0]["hash"] == "abc123def456"
        assert commits[0]["subject"] == "feat(cortex): add memory tiers"
        assert len(commits[0]["files"]) == 2

    def test_parse_empty_git_log(self):
        commits = self.distiller._parse_git_log("")
        assert commits == []

    def test_parse_multiple_commits(self):
        output = (
            "aaaa11112222333344445555666677778888aaaa\n"
            "feat: first commit\n"
            "\n"
            "src/first.py\n"
            "---END---\n"
            "bbbb11112222333344445555666677778888bbbb\n"
            "fix: second commit\n"
            "\n"
            "src/second.py\n"
            "---END---\n"
        )
        commits = self.distiller._parse_git_log(output)
        assert len(commits) == 2


class TestGitDistillerSubprocess:
    """Test subprocess interaction with mocks."""

    def setup_method(self):
        self.distiller = GitDistiller(repo_path=Path("/tmp/fake-repo"))

    @patch("src.cortex.git_distiller.subprocess.run")
    def test_distill_calls_git_log(self, mock_run):
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout=(
                "abc123def456789012345678901234567890abcd\n"
                "feat: add feature\n"
                "\n"
                "src/feature.py\n"
                "---END---\n"
            ),
            stderr="",
        )
        mappings = self.distiller.distill(max_commits=50)
        mock_run.assert_called_once()
        call_args = mock_run.call_args
        assert "git" in call_args[0][0]
        assert "--max-count=50" in call_args[0][0]
        assert len(mappings) == 1

    @patch("src.cortex.git_distiller.subprocess.run")
    def test_git_failure_returns_empty(self, mock_run):
        mock_run.return_value = MagicMock(
            returncode=128,
            stdout="",
            stderr="fatal: not a git repository",
        )
        mappings = self.distiller.distill()
        assert mappings == []

    @patch("src.cortex.git_distiller.subprocess.run")
    def test_git_not_found_returns_empty(self, mock_run):
        mock_run.side_effect = FileNotFoundError("git not found")
        mappings = self.distiller.distill()
        assert mappings == []

    @patch("src.cortex.git_distiller.subprocess.run")
    def test_git_timeout_returns_empty(self, mock_run):
        import subprocess as sp

        mock_run.side_effect = sp.TimeoutExpired(cmd="git", timeout=30)
        mappings = self.distiller.distill()
        assert mappings == []
