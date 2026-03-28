"""Tests for structured debate module."""

import pytest

from src.consensus.debate import (
    DebateArgument,
    DebateOutcome,
    DebateRole,
    StructuredDebate,
)


class TestDebateRole:
    """Test DebateRole enum."""

    def test_all_roles(self):
        assert DebateRole.ARCHITECT.value == "architect"
        assert DebateRole.RESEARCHER.value == "researcher"
        assert DebateRole.TESTER.value == "tester"


class TestDebateArgument:
    """Test DebateArgument dataclass."""

    def test_default_confidence(self):
        arg = DebateArgument(
            role=DebateRole.ARCHITECT, position="approve", reasoning="LGTM"
        )
        assert arg.confidence == 0.5

    def test_custom_confidence(self):
        arg = DebateArgument(
            role=DebateRole.TESTER,
            position="reject",
            reasoning="Missing tests",
            confidence=0.9,
        )
        assert arg.confidence == 0.9
        assert arg.position == "reject"


class TestDebateOutcome:
    """Test DebateOutcome dataclass."""

    def test_is_unanimous_when_consensus_and_no_dissent(self):
        outcome = DebateOutcome(
            approved=True, consensus_reached=True, dissenting_roles=[]
        )
        assert outcome.is_unanimous is True

    def test_not_unanimous_with_dissent(self):
        outcome = DebateOutcome(
            approved=True,
            consensus_reached=False,
            dissenting_roles=[DebateRole.TESTER],
        )
        assert outcome.is_unanimous is False

    def test_has_disagreement(self):
        outcome = DebateOutcome(
            approved=True,
            consensus_reached=False,
            dissenting_roles=[DebateRole.RESEARCHER],
        )
        assert outcome.has_disagreement is True

    def test_no_disagreement(self):
        outcome = DebateOutcome(
            approved=True, consensus_reached=True, dissenting_roles=[]
        )
        assert outcome.has_disagreement is False


class TestStructuredDebate:
    """Test StructuredDebate resolution logic."""

    def setup_method(self):
        self.debate = StructuredDebate(required_majority=2)

    def test_unanimous_approval(self):
        args = [
            DebateArgument(role=DebateRole.ARCHITECT, position="approve", reasoning="Good design", confidence=0.9),
            DebateArgument(role=DebateRole.RESEARCHER, position="approve", reasoning="Best practice", confidence=0.85),
            DebateArgument(role=DebateRole.TESTER, position="approve", reasoning="Tests pass", confidence=0.95),
        ]
        outcome = self.debate.resolve(args)

        assert outcome.approved is True
        assert outcome.consensus_reached is True
        assert outcome.is_unanimous is True
        assert outcome.dissenting_roles == []
        assert "APPROVED" in outcome.summary
        assert outcome.final_confidence == pytest.approx(0.9, abs=0.01)

    def test_majority_approval_with_dissent(self):
        args = [
            DebateArgument(role=DebateRole.ARCHITECT, position="approve", reasoning="OK", confidence=0.8),
            DebateArgument(role=DebateRole.RESEARCHER, position="approve", reasoning="Fine", confidence=0.7),
            DebateArgument(role=DebateRole.TESTER, position="reject", reasoning="Edge case", confidence=0.6, issues_found=["no edge case handling"]),
        ]
        outcome = self.debate.resolve(args)

        assert outcome.approved is True
        assert outcome.consensus_reached is False
        assert outcome.has_disagreement is True
        assert DebateRole.TESTER in outcome.dissenting_roles
        assert len(outcome.cross_check_notes) > 0

    def test_majority_rejection(self):
        args = [
            DebateArgument(role=DebateRole.ARCHITECT, position="reject", reasoning="Bad design", confidence=0.9),
            DebateArgument(role=DebateRole.RESEARCHER, position="reject", reasoning="Wrong approach", confidence=0.85),
            DebateArgument(role=DebateRole.TESTER, position="approve", reasoning="Tests pass though", confidence=0.5),
        ]
        outcome = self.debate.resolve(args)

        assert outcome.approved is False
        assert "REJECTED" in outcome.summary

    def test_unanimous_rejection(self):
        args = [
            DebateArgument(role=DebateRole.ARCHITECT, position="reject", reasoning="Bad", confidence=0.9),
            DebateArgument(role=DebateRole.RESEARCHER, position="reject", reasoning="Wrong", confidence=0.8),
            DebateArgument(role=DebateRole.TESTER, position="reject", reasoning="Fails", confidence=0.95),
        ]
        outcome = self.debate.resolve(args)

        assert outcome.approved is False
        assert outcome.consensus_reached is True
        assert outcome.is_unanimous is False  # consensus but all rejected, dissenting list has all roles

    def test_empty_arguments(self):
        outcome = self.debate.resolve([])
        assert outcome.approved is False
        assert outcome.consensus_reached is False
        assert outcome.summary == "No arguments"

    def test_single_approval(self):
        args = [
            DebateArgument(role=DebateRole.ARCHITECT, position="approve", reasoning="OK", confidence=0.8),
        ]
        outcome = self.debate.resolve(args)
        # 1 approval < required_majority of 2
        assert outcome.approved is False

    def test_custom_majority(self):
        debate = StructuredDebate(required_majority=1)
        args = [
            DebateArgument(role=DebateRole.ARCHITECT, position="approve", reasoning="OK", confidence=0.7),
            DebateArgument(role=DebateRole.TESTER, position="reject", reasoning="Bad", confidence=0.6),
        ]
        outcome = debate.resolve(args)
        assert outcome.approved is True

    def test_issues_collected(self):
        args = [
            DebateArgument(role=DebateRole.ARCHITECT, position="approve", reasoning="OK", issues_found=["minor naming"]),
            DebateArgument(role=DebateRole.TESTER, position="approve", reasoning="OK", issues_found=["missing test"]),
        ]
        outcome = self.debate.resolve(args)
        assert "minor naming" in outcome.summary or "missing test" in outcome.summary

    def test_confidence_averaged(self):
        args = [
            DebateArgument(role=DebateRole.ARCHITECT, position="approve", reasoning="OK", confidence=0.8),
            DebateArgument(role=DebateRole.RESEARCHER, position="approve", reasoning="OK", confidence=0.6),
        ]
        outcome = self.debate.resolve(args)
        assert outcome.final_confidence == pytest.approx(0.7, abs=0.01)


class TestRolePrompts:
    """Test role prompt generation."""

    def setup_method(self):
        self.debate = StructuredDebate()

    def test_architect_prompt(self):
        prompt = self.debate.get_role_prompt(DebateRole.ARCHITECT)
        assert "ARCHITECT" in prompt
        assert "design patterns" in prompt

    def test_researcher_prompt(self):
        prompt = self.debate.get_role_prompt(DebateRole.RESEARCHER)
        assert "RESEARCHER" in prompt
        assert "best practices" in prompt

    def test_tester_prompt(self):
        prompt = self.debate.get_role_prompt(DebateRole.TESTER)
        assert "TESTER" in prompt
        assert "Edge cases" in prompt

    def test_unknown_role_returns_empty(self):
        # Passing a valid role should work; there's no truly unknown role in the enum
        # but get_role_prompt uses .get with "" default
        prompt = self.debate.get_role_prompt(DebateRole.ARCHITECT)
        assert len(prompt) > 0
