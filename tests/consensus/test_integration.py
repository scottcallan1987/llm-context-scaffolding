"""Full integration test for the adversarial consensus system.

Tests the complete flow: contract -> judge -> debate -> replay -> adversarial.
"""

from unittest.mock import AsyncMock, patch

import pytest

from src.consensus.adversarial import AdversarialTestGenerator
from src.consensus.debate import DebateArgument, DebateRole
from src.consensus.engine import ConsensusEngine
from src.consensus.local_judge import JudgmentResult
from src.consensus.replay import Criticality
from src.consensus.sprint_contract import ContractStatus


class TestFullConsensusFlow:
    """Integration test for the full consensus pipeline."""

    @pytest.mark.asyncio
    async def test_complete_flow(self):
        """End-to-end: contract -> judge -> debate -> replay -> adversarial."""
        engine = ConsensusEngine()

        # 1. Create sprint contract from plan step
        step = {
            "description": "Add input validation to user registration",
            "files_to_modify": ["auth/register.py"],
            "files_to_create": ["auth/validators.py"],
            "success_criteria": ["validates email format", "rejects empty passwords"],
            "constraints": ["no external API calls", "must be synchronous"],
        }
        contract = engine.create_contract(step)

        assert contract.step_description == "Add input validation to user registration"
        assert "auth/register.py" in contract.files_changing
        assert "auth/validators.py" in contract.files_changing
        assert len(contract.success_criteria) == 2
        assert len(contract.constraints) == 2
        assert contract.status == ContractStatus.PROPOSED

        # 2. Run local judge (mock Ollama response)
        engine.judge.judge = AsyncMock(return_value=JudgmentResult(
            passed=False,
            confidence=0.4,
            issues=["missing email validation regex"],
            reasoning="Code lacks proper input validation",
            model_used="qwen3.5:4b",
            tokens_used=150,
        ))

        code = '''
def register_user(email, password):
    """Register a new user."""
    if not email or not password:
        raise ValueError("Email and password required")
    return {"email": email, "status": "registered"}
'''

        # 3. Conduct structured debate with 3 arguments
        architect_arg = DebateArgument(
            role=DebateRole.ARCHITECT,
            position="reject",
            reasoning="Missing email format validation, no password strength check",
            confidence=0.8,
            issues_found=["no email regex", "no password policy"],
            suggestions=["add email validation", "add password strength check"],
        )
        researcher_arg = DebateArgument(
            role=DebateRole.RESEARCHER,
            position="reject",
            reasoning="Registration should follow OWASP guidelines for input validation",
            confidence=0.7,
            issues_found=["doesn't follow security best practices"],
            suggestions=["use established validation library"],
        )
        tester_arg = DebateArgument(
            role=DebateRole.TESTER,
            position="approve",
            reasoning="Basic functionality works, handles empty inputs",
            confidence=0.5,
            issues_found=[],
            suggestions=["add more edge case tests"],
        )

        ensemble_args = [architect_arg, researcher_arg, tester_arg]

        result = await engine.review_code(
            code=code,
            context="User registration endpoint",
            contract=contract,
            ensemble_arguments=ensemble_args,
        )

        # Verify judge escalated (low confidence)
        assert result.escalated_to_trio is True
        assert result.local_judgment is not None
        assert result.local_judgment.passed is False
        assert result.local_judgment.confidence == 0.4

        # Verify debate outcome (2/3 reject = rejected)
        assert result.debate_outcome is not None
        assert result.approved is False
        assert result.debate_outcome.has_disagreement is True
        assert len(result.debate_outcome.dissenting_roles) == 2

        # 4. Verify disagreement was stored in replay manager
        assert len(engine.replay_manager._entries) == 1
        stored_entry = list(engine.replay_manager._entries.values())[0]
        assert stored_entry.topic == "Add input validation to user registration"
        assert stored_entry.resolution == "rejected"
        assert "architect" in stored_entry.dissenting_roles
        assert "researcher" in stored_entry.dissenting_roles

        # 5. Generate adversarial tests (mock Ollama)
        mock_adversarial_response = (
            "Here are adversarial tests:\n"
            "### Test 1\n"
            "Description: Test with SQL injection in email\n"
            "Category: edge_case\n"
            "```python\n"
            "def test_adversarial_sql_injection():\n"
            "    result = register_user(\"'; DROP TABLE users; --\", \"password\")\n"
            "    assert result is not None\n"
            "```\n"
            "### Test 2\n"
            "Description: Test with extremely long email\n"
            "Category: boundary\n"
            "```python\n"
            "def test_adversarial_long_email():\n"
            "    long_email = 'a' * 10000 + '@example.com'\n"
            "    result = register_user(long_email, 'password')\n"
            "```\n"
            "### Test 3\n"
            "Description: Test with None password\n"
            "Category: null_input\n"
            "```python\n"
            "def test_adversarial_none_password():\n"
            "    import pytest\n"
            "    with pytest.raises(ValueError):\n"
            "        register_user('test@test.com', None)\n"
            "```\n"
        )

        from unittest.mock import MagicMock

        mock_resp = MagicMock()
        mock_resp.json.return_value = {"response": mock_adversarial_response}
        mock_resp.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_resp
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("src.consensus.adversarial.httpx.AsyncClient", return_value=mock_client):
            adv_tests = await engine.adversarial.generate(
                code, "register_user", count=3,
            )

        assert len(adv_tests) == 3
        categories = {t.category for t in adv_tests}
        assert "edge_case" in categories
        assert "boundary" in categories
        assert "null_input" in categories

        # Attach adversarial tests to the result
        result.adversarial_tests = adv_tests

        # 6. Get replay context for related topic
        replay_context = engine.replay_manager.get_context_for_step(
            "input validation"
        )
        assert len(replay_context) == 1
        assert "input validation" in replay_context[0].lower()

        # 7. Verify ConsensusResult summary
        summary = result.summary
        assert "Local Judge: FAIL (40%)" in summary
        assert "Debate:" in summary
        assert "Adversarial tests: 3 generated" in summary
        assert "Final: REJECTED" in summary

    @pytest.mark.asyncio
    async def test_confident_judge_skips_everything(self):
        """When judge is confident, skip debate and replay entirely."""
        engine = ConsensusEngine()
        engine.judge.judge = AsyncMock(return_value=JudgmentResult(
            passed=True, confidence=0.95,
        ))

        result = await engine.review_code("def add(a, b): return a + b")

        assert result.approved is True
        assert result.escalated_to_trio is False
        assert result.debate_outcome is None
        assert result.replays_injected == 0
        assert "APPROVED" in result.summary

    @pytest.mark.asyncio
    async def test_replay_accumulation_across_reviews(self):
        """Disagreements accumulate and provide context for later reviews."""
        engine = ConsensusEngine()

        # First review: creates a disagreement
        engine.judge.judge = AsyncMock(return_value=JudgmentResult(
            passed=False, confidence=0.3,
        ))

        contract1 = engine.create_contract({
            "description": "implement authentication",
            "files_to_modify": [],
            "files_to_create": [],
            "success_criteria": [],
            "constraints": [],
        })

        args1 = [
            DebateArgument(role=DebateRole.ARCHITECT, position="approve",
                           reasoning="Looks good", confidence=0.8),
            DebateArgument(role=DebateRole.RESEARCHER, position="approve",
                           reasoning="Good approach", confidence=0.7),
            DebateArgument(role=DebateRole.TESTER, position="reject",
                           reasoning="Security bug in auth flow",
                           confidence=0.9,
                           issues_found=["security issue"]),
        ]

        await engine.review_code(
            "def auth(): pass", contract=contract1, ensemble_arguments=args1,
        )

        assert len(engine.replay_manager._entries) == 1

        # Second review on related topic: should find the prior disagreement
        # The replay manager uses keyword matching: searches if contract
        # step_description is found within stored entry topics. So we use
        # a substring of the stored topic ("implement authentication").
        contract2 = engine.create_contract({
            "description": "authentication",
            "files_to_modify": [],
            "files_to_create": [],
            "success_criteria": [],
            "constraints": [],
        })

        result2 = await engine.review_code(
            "def auth_v2(): pass", contract=contract2,
        )

        # Should have injected the prior replay about "authentication"
        assert result2.replays_injected == 1

    @pytest.mark.asyncio
    async def test_contract_evaluation(self):
        """Test that contract evaluation works end-to-end."""
        from src.consensus.sprint_contract import ContractNegotiator

        engine = ConsensusEngine()

        contract = engine.create_contract({
            "description": "Add sorting to list endpoint",
            "files_to_modify": ["api/list.py"],
            "files_to_create": [],
            "success_criteria": ["sort ascending works", "sort descending works"],
            "constraints": [],
        })

        # Evaluate: all criteria met
        passed, unmet = ContractNegotiator.evaluate(
            contract,
            {"sort ascending works": True, "sort descending works": True},
        )
        assert passed is True
        assert unmet == []
        assert contract.status == ContractStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_contract_evaluation_partial_failure(self):
        """Contract fails when not all criteria are met."""
        from src.consensus.sprint_contract import ContractNegotiator

        engine = ConsensusEngine()

        contract = engine.create_contract({
            "description": "Add sorting",
            "files_to_modify": [],
            "files_to_create": [],
            "success_criteria": ["sort ascending works", "sort descending works"],
            "constraints": [],
        })

        passed, unmet = ContractNegotiator.evaluate(
            contract,
            {"sort ascending works": True, "sort descending works": False},
        )
        assert passed is False
        assert "sort descending works" in unmet
        assert contract.status == ContractStatus.FAILED
