"""Structured debate protocol for ensemble review.

Replaces simple majority voting with role-specialized debate:
- Claude Code: architect + reviewer (structural quality)
- Gemini CLI: researcher + planner (approach validation)
- Codex CLI: executor + tester (implementation feasibility)

Based on Grok 4.20 pattern (Feb 2026): structured debate rounds
with cross-checking reduce hallucination by 65%.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


class DebateRole(Enum):
    ARCHITECT = "architect"  # Claude Code
    RESEARCHER = "researcher"  # Gemini CLI
    TESTER = "tester"  # Codex CLI


@dataclass
class DebateArgument:
    """A single argument in a debate round."""
    role: DebateRole
    position: str  # "approve" or "reject"
    reasoning: str
    confidence: float = 0.5  # 0.0 to 1.0
    issues_found: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class DebateOutcome:
    """Result of a structured debate."""
    approved: bool
    consensus_reached: bool
    arguments: list[DebateArgument] = field(default_factory=list)
    cross_check_notes: list[str] = field(default_factory=list)
    dissenting_roles: list[DebateRole] = field(default_factory=list)
    final_confidence: float = 0.0
    summary: str = ""

    @property
    def is_unanimous(self) -> bool:
        return self.consensus_reached and len(self.dissenting_roles) == 0

    @property
    def has_disagreement(self) -> bool:
        """Whether there was meaningful disagreement worth storing."""
        return len(self.dissenting_roles) > 0


class StructuredDebate:
    """Conducts structured debate between ensemble members."""

    ROLE_PROMPTS = {
        DebateRole.ARCHITECT: (
            "You are reviewing as the ARCHITECT. Focus on:\n"
            "- Code structure and design patterns\n"
            "- Separation of concerns\n"
            "- API design and naming\n"
            "- Consistency with existing architecture"
        ),
        DebateRole.RESEARCHER: (
            "You are reviewing as the RESEARCHER. Focus on:\n"
            "- Is this the right approach? Are there better alternatives?\n"
            "- Does this follow established best practices?\n"
            "- Are there known issues with this pattern?\n"
            "- Does the implementation match the requirements?"
        ),
        DebateRole.TESTER: (
            "You are reviewing as the TESTER. Focus on:\n"
            "- Edge cases and error handling\n"
            "- Test coverage and quality\n"
            "- Input validation\n"
            "- Performance implications"
        ),
    }

    def __init__(self, required_majority: int = 2):
        self.required_majority = required_majority  # Out of 3

    def resolve(self, arguments: list[DebateArgument]) -> DebateOutcome:
        """Resolve a debate from collected arguments."""
        if not arguments:
            return DebateOutcome(approved=False, consensus_reached=False, summary="No arguments")

        approvals = [a for a in arguments if a.position == "approve"]
        rejections = [a for a in arguments if a.position == "reject"]
        dissenting = [a.role for a in rejections]

        approved = len(approvals) >= self.required_majority
        consensus = len(approvals) == len(arguments) or len(rejections) == len(arguments)

        # Aggregate confidence
        if arguments:
            avg_confidence = sum(a.confidence for a in arguments) / len(arguments)
        else:
            avg_confidence = 0.0

        # Collect all issues and suggestions
        all_issues = []
        all_suggestions = []
        for arg in arguments:
            all_issues.extend(arg.issues_found)
            all_suggestions.extend(arg.suggestions)

        # Build cross-check notes (where roles disagree)
        cross_checks = []
        if dissenting:
            for d in dissenting:
                matching = [a for a in arguments if a.role == d]
                for a in matching:
                    cross_checks.append(f"{d.value} disagreed: {a.reasoning[:200]}")

        # Summary
        verdict = "APPROVED" if approved else "REJECTED"
        summary = (
            f"{verdict} ({len(approvals)}/{len(arguments)} approve, "
            f"confidence: {avg_confidence:.2f})"
        )
        if all_issues:
            summary += f"\nIssues: {', '.join(all_issues[:5])}"

        return DebateOutcome(
            approved=approved,
            consensus_reached=consensus,
            arguments=arguments,
            cross_check_notes=cross_checks,
            dissenting_roles=dissenting,
            final_confidence=avg_confidence,
            summary=summary,
        )

    def get_role_prompt(self, role: DebateRole) -> str:
        """Get the review prompt for a specific role."""
        return self.ROLE_PROMPTS.get(role, "")
