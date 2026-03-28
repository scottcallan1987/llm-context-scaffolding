"""Consensus Engine: facade for the full adversarial consensus system.

Orchestrates: local judge -> structured debate -> consensus replay.
Can be plugged into the existing orchestrator without modifying it.
"""

import logging
import uuid
from dataclasses import dataclass, field
from typing import Optional

from .adversarial import AdversarialTest, AdversarialTestGenerator
from .debate import DebateArgument, DebateOutcome, DebateRole, StructuredDebate
from .local_judge import JudgmentResult, LocalJudge
from .replay import ConsensusReplayManager, Criticality, ReplayEntry
from .sprint_contract import ContractNegotiator, SprintContract

logger = logging.getLogger(__name__)


@dataclass
class ConsensusResult:
    """Full result of the consensus process."""
    contract: Optional[SprintContract] = None
    local_judgment: Optional[JudgmentResult] = None
    debate_outcome: Optional[DebateOutcome] = None
    adversarial_tests: list[AdversarialTest] = field(default_factory=list)
    replays_injected: int = 0
    approved: bool = False
    escalated_to_trio: bool = False

    @property
    def summary(self) -> str:
        parts: list[str] = []
        if self.local_judgment:
            j = self.local_judgment
            parts.append(f"Local Judge: {'PASS' if j.passed else 'FAIL'} ({j.confidence:.0%})")
        if self.debate_outcome:
            parts.append(f"Debate: {self.debate_outcome.summary}")
        if self.adversarial_tests:
            parts.append(f"Adversarial tests: {len(self.adversarial_tests)} generated")
        parts.append(f"Final: {'APPROVED' if self.approved else 'REJECTED'}")
        return " | ".join(parts)


class ConsensusEngine:
    """Facade for the full adversarial consensus system."""

    def __init__(
        self,
        ollama_host: str = "http://localhost:11434",
        judge_model: str = "qwen3.5:4b",
        adversarial_model: str = "qwen3.5:4b",
    ):
        self.judge = LocalJudge(ollama_host=ollama_host, model=judge_model)
        self.debate = StructuredDebate()
        self.replay_manager = ConsensusReplayManager()
        self.adversarial = AdversarialTestGenerator(
            ollama_host=ollama_host, model=adversarial_model,
        )

    def create_contract(self, step: dict) -> SprintContract:
        """Create a sprint contract for a plan step."""
        return ContractNegotiator.propose(step)

    async def review_code(
        self,
        code: str,
        context: str = "",
        contract: Optional[SprintContract] = None,
        ensemble_arguments: Optional[list[DebateArgument]] = None,
    ) -> ConsensusResult:
        """Full consensus review: judge -> debate -> replay context."""
        result = ConsensusResult(contract=contract)

        # Step 1: Local judge pre-screening
        judgment = await self.judge.judge(code, context)
        result.local_judgment = judgment

        if judgment.should_escalate:
            result.escalated_to_trio = True

            # Step 2: Inject relevant past disagreements as context
            if contract:
                replays = self.replay_manager.get_context_for_step(
                    contract.step_description
                )
                result.replays_injected = len(replays)

            # Step 3: Structured debate (if ensemble arguments provided)
            if ensemble_arguments:
                outcome = self.debate.resolve(ensemble_arguments)
                result.debate_outcome = outcome
                result.approved = outcome.approved

                # Store disagreements for future replay
                if outcome.has_disagreement:
                    self._store_disagreement(outcome, contract)
            else:
                # No ensemble arguments = judge decides
                result.approved = judgment.passed
        else:
            # Judge is confident: skip trio
            result.approved = judgment.passed
            result.escalated_to_trio = False

        return result

    def _store_disagreement(
        self,
        outcome: DebateOutcome,
        contract: Optional[SprintContract],
    ) -> None:
        """Store a debate disagreement for future replay."""
        topic = contract.step_description if contract else "code review"
        dissenting = [r.value for r in outcome.dissenting_roles]

        # Determine criticality from issue severity
        criticality = Criticality.MEDIUM
        if any(
            "bug" in n.lower() or "security" in n.lower()
            for n in outcome.cross_check_notes
        ):
            criticality = Criticality.HIGH

        entry = ReplayEntry(
            id=str(uuid.uuid4())[:8],
            debate_id=str(uuid.uuid4())[:8],
            topic=topic,
            disagreement_summary=outcome.summary,
            dissenting_roles=dissenting,
            resolution="approved" if outcome.approved else "rejected",
            criticality=criticality,
        )
        self.replay_manager.store(entry)
