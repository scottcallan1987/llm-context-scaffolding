"""Sprint contracts: negotiate success criteria BEFORE coding.

Based on Anthropic's harness pattern (Mar 2026): generator and evaluator
agree on a contract before implementation begins.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class ContractStatus(Enum):
    PROPOSED = "proposed"
    NEGOTIATING = "negotiating"
    AGREED = "agreed"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class SprintContract:
    """Agreement between coder and evaluator for a single step."""
    id: str
    step_description: str
    files_changing: list[str] = field(default_factory=list)
    success_criteria: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    status: ContractStatus = ContractStatus.PROPOSED
    created_at: datetime = field(default_factory=datetime.now)

    def is_met(self, results: dict) -> bool:
        """Check if all success criteria are met given results."""
        if not self.success_criteria:
            return True
        met_count = sum(
            1 for criterion in self.success_criteria
            if results.get(criterion, False)
        )
        return met_count == len(self.success_criteria)

    def to_prompt(self) -> str:
        """Render contract as a prompt section for the model."""
        lines = [f"## Sprint Contract: {self.step_description}"]
        if self.files_changing:
            lines.append("\n### Files You May Change")
            for f in self.files_changing:
                lines.append(f"- {f}")
        if self.success_criteria:
            lines.append("\n### Success Criteria (ALL must pass)")
            for c in self.success_criteria:
                lines.append(f"- [ ] {c}")
        if self.constraints:
            lines.append("\n### Constraints (DO NOT violate)")
            for c in self.constraints:
                lines.append(f"- {c}")
        return "\n".join(lines)


class ContractNegotiator:
    """Negotiates sprint contracts between coder and evaluator."""

    @staticmethod
    def propose(step: dict) -> SprintContract:
        """Create initial contract proposal from a plan step."""
        import uuid
        return SprintContract(
            id=str(uuid.uuid4())[:8],
            step_description=step.get("description", ""),
            files_changing=step.get("files_to_modify", []) + step.get("files_to_create", []),
            success_criteria=step.get("success_criteria", []),
            constraints=step.get("constraints", []),
        )

    @staticmethod
    def evaluate(contract: SprintContract, results: dict) -> tuple[bool, list[str]]:
        """Evaluate whether a contract was fulfilled.

        Returns (passed, list_of_unmet_criteria).
        """
        unmet = []
        for criterion in contract.success_criteria:
            if not results.get(criterion, False):
                unmet.append(criterion)
        passed = len(unmet) == 0
        contract.status = ContractStatus.COMPLETED if passed else ContractStatus.FAILED
        return passed, unmet
