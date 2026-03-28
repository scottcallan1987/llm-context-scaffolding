"""Tests for the ConsensusEngine facade."""

from unittest.mock import AsyncMock, patch

import pytest

from src.consensus.debate import DebateArgument, DebateOutcome, DebateRole
from src.consensus.engine import ConsensusEngine, ConsensusResult
from src.consensus.local_judge import JudgmentResult
from src.consensus.replay import Criticality
from src.consensus.sprint_contract import ContractStatus


class TestConsensusResult:
    """Test ConsensusResult dataclass and summary property."""

    def test_default_values(self):
        r = ConsensusResult()
        assert r.contract is None
        assert r.local_judgment is None
        assert r.debate_outcome is None
        assert r.adversarial_tests == []
        assert r.replays_injected == 0
        assert r.approved is False
        assert r.escalated_to_trio is False

    def test_summary_approved_no_judgment(self):
        r = ConsensusResult(approved=True)
        assert r.summary == "Final: APPROVED"

    def test_summary_rejected(self):
        r = ConsensusResult(approved=False)
        assert r.summary == "Final: REJECTED"

    def test_summary_with_judgment(self):
        j = JudgmentResult(passed=True, confidence=0.85)
        r = ConsensusResult(local_judgment=j, approved=True)
        assert "Local Judge: PASS (85%)" in r.summary
        assert "APPROVED" in r.summary

    def test_summary_with_debate(self):
        outcome = DebateOutcome(
            approved=True, consensus_reached=True,
            summary="APPROVED (3/3 approve, confidence: 0.90)",
        )
        r = ConsensusResult(debate_outcome=outcome, approved=True)
        assert "Debate:" in r.summary

    def test_summary_with_adversarial_tests(self):
        from src.consensus.adversarial import AdversarialTest
        tests = [
            AdversarialTest(id="1", target_function="f", test_description="d",
                            test_code="pass", category="edge_case"),
            AdversarialTest(id="2", target_function="f", test_description="d",
                            test_code="pass", category="boundary"),
        ]
        r = ConsensusResult(adversarial_tests=tests, approved=False)
        assert "Adversarial tests: 2 generated" in r.summary


class TestConsensusEngineInit:
    """Test engine construction."""

    def test_default_init(self):
        engine = ConsensusEngine()
        assert engine.judge is not None
        assert engine.debate is not None
        assert engine.replay_manager is not None
        assert engine.adversarial is not None

    def test_custom_host(self):
        engine = ConsensusEngine(ollama_host="http://custom:9999")
        assert engine.judge.ollama_host == "http://custom:9999"
        assert engine.adversarial.ollama_host == "http://custom:9999"


class TestConsensusEngineCreateContract:
    """Test contract creation."""

    def test_create_contract(self):
        engine = ConsensusEngine()
        step = {
            "description": "Add error handling",
            "files_to_modify": ["main.py"],
            "files_to_create": [],
            "success_criteria": ["tests pass"],
            "constraints": ["no breaking changes"],
        }
        contract = engine.create_contract(step)
        assert contract.step_description == "Add error handling"
        assert "main.py" in contract.files_changing
        assert contract.status == ContractStatus.PROPOSED


class TestConsensusEngineReviewCode:
    """Test review_code flow with mocked judge."""

    @pytest.mark.asyncio
    async def test_confident_pass_skips_trio(self):
        """When judge is confident and passes, skip trio entirely."""
        engine = ConsensusEngine()
        engine.judge.judge = AsyncMock(return_value=JudgmentResult(
            passed=True, confidence=0.95,
        ))

        result = await engine.review_code("def foo(): return 1")
        assert result.approved is True
        assert result.escalated_to_trio is False

    @pytest.mark.asyncio
    async def test_low_confidence_escalates(self):
        """When judge has low confidence, escalate to trio."""
        engine = ConsensusEngine()
        engine.judge.judge = AsyncMock(return_value=JudgmentResult(
            passed=True, confidence=0.5,
        ))

        result = await engine.review_code("def foo(): return 1")
        assert result.escalated_to_trio is True
        # No ensemble arguments -> judge decides
        assert result.approved is True

    @pytest.mark.asyncio
    async def test_failed_judge_escalates(self):
        """When judge fails, escalate to trio."""
        engine = ConsensusEngine()
        engine.judge.judge = AsyncMock(return_value=JudgmentResult(
            passed=False, confidence=0.9,
        ))

        result = await engine.review_code("def foo(): return 1")
        assert result.escalated_to_trio is True
        # No ensemble arguments -> judge decides (failed)
        assert result.approved is False

    @pytest.mark.asyncio
    async def test_debate_with_arguments(self):
        """When ensemble arguments provided, conduct debate."""
        engine = ConsensusEngine()
        engine.judge.judge = AsyncMock(return_value=JudgmentResult(
            passed=False, confidence=0.4,
        ))

        args = [
            DebateArgument(role=DebateRole.ARCHITECT, position="approve",
                           reasoning="Good structure", confidence=0.8),
            DebateArgument(role=DebateRole.RESEARCHER, position="approve",
                           reasoning="Good approach", confidence=0.7),
            DebateArgument(role=DebateRole.TESTER, position="reject",
                           reasoning="Missing tests", confidence=0.6,
                           issues_found=["no tests"]),
        ]

        result = await engine.review_code(
            "def foo(): return 1", ensemble_arguments=args,
        )
        assert result.escalated_to_trio is True
        assert result.debate_outcome is not None
        assert result.approved is True  # 2/3 approve
        assert result.debate_outcome.has_disagreement is True

    @pytest.mark.asyncio
    async def test_replay_injection_with_contract(self):
        """Replays are injected when contract is provided."""
        engine = ConsensusEngine()
        engine.judge.judge = AsyncMock(return_value=JudgmentResult(
            passed=False, confidence=0.3,
        ))

        contract = engine.create_contract({
            "description": "fix authentication",
            "files_to_modify": [],
            "files_to_create": [],
            "success_criteria": [],
            "constraints": [],
        })

        result = await engine.review_code(
            "def auth(): pass", contract=contract,
        )
        assert result.escalated_to_trio is True
        assert result.replays_injected == 0  # No prior replays


class TestConsensusEngineStoreDisagreement:
    """Test disagreement storage."""

    def test_stores_disagreement(self):
        engine = ConsensusEngine()
        contract = engine.create_contract({
            "description": "update parser",
            "files_to_modify": [],
            "files_to_create": [],
            "success_criteria": [],
            "constraints": [],
        })

        outcome = DebateOutcome(
            approved=False,
            consensus_reached=False,
            dissenting_roles=[DebateRole.TESTER],
            cross_check_notes=["tester disagreed: missing edge cases"],
            summary="REJECTED (1/3 approve)",
        )

        engine._store_disagreement(outcome, contract)
        assert len(engine.replay_manager._entries) == 1

        entry = list(engine.replay_manager._entries.values())[0]
        assert entry.topic == "update parser"
        assert entry.resolution == "rejected"
        assert entry.criticality == Criticality.MEDIUM

    def test_stores_high_criticality_for_bug(self):
        engine = ConsensusEngine()

        outcome = DebateOutcome(
            approved=False,
            consensus_reached=False,
            dissenting_roles=[DebateRole.TESTER],
            cross_check_notes=["tester disagreed: found a bug in validation"],
            summary="REJECTED",
        )

        engine._store_disagreement(outcome, None)
        entry = list(engine.replay_manager._entries.values())[0]
        assert entry.criticality == Criticality.HIGH

    def test_stores_high_criticality_for_security(self):
        engine = ConsensusEngine()

        outcome = DebateOutcome(
            approved=False,
            consensus_reached=False,
            dissenting_roles=[DebateRole.ARCHITECT],
            cross_check_notes=["architect disagreed: security vulnerability"],
            summary="REJECTED",
        )

        engine._store_disagreement(outcome, None)
        entry = list(engine.replay_manager._entries.values())[0]
        assert entry.criticality == Criticality.HIGH
