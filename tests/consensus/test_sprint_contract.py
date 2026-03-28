"""Tests for sprint contract module."""

import pytest

from src.consensus.sprint_contract import (
    ContractNegotiator,
    ContractStatus,
    SprintContract,
)


class TestSprintContract:
    """Test SprintContract dataclass behavior."""

    def test_default_status_is_proposed(self):
        contract = SprintContract(id="c1", step_description="Add login")
        assert contract.status == ContractStatus.PROPOSED

    def test_is_met_with_all_criteria_passing(self):
        contract = SprintContract(
            id="c1",
            step_description="Add tests",
            success_criteria=["tests_pass", "coverage_above_80"],
        )
        results = {"tests_pass": True, "coverage_above_80": True}
        assert contract.is_met(results) is True

    def test_is_met_with_missing_criterion(self):
        contract = SprintContract(
            id="c1",
            step_description="Add tests",
            success_criteria=["tests_pass", "coverage_above_80"],
        )
        results = {"tests_pass": True}
        assert contract.is_met(results) is False

    def test_is_met_with_failing_criterion(self):
        contract = SprintContract(
            id="c1",
            step_description="Add tests",
            success_criteria=["tests_pass", "coverage_above_80"],
        )
        results = {"tests_pass": True, "coverage_above_80": False}
        assert contract.is_met(results) is False

    def test_is_met_with_no_criteria(self):
        contract = SprintContract(id="c1", step_description="Trivial step")
        assert contract.is_met({}) is True

    def test_to_prompt_contains_step_description(self):
        contract = SprintContract(id="c1", step_description="Refactor auth")
        prompt = contract.to_prompt()
        assert "Refactor auth" in prompt

    def test_to_prompt_contains_files(self):
        contract = SprintContract(
            id="c1",
            step_description="Update API",
            files_changing=["src/api.py", "src/models.py"],
        )
        prompt = contract.to_prompt()
        assert "src/api.py" in prompt
        assert "src/models.py" in prompt
        assert "Files You May Change" in prompt

    def test_to_prompt_contains_criteria(self):
        contract = SprintContract(
            id="c1",
            step_description="Add feature",
            success_criteria=["tests_pass"],
        )
        prompt = contract.to_prompt()
        assert "tests_pass" in prompt
        assert "Success Criteria" in prompt

    def test_to_prompt_contains_constraints(self):
        contract = SprintContract(
            id="c1",
            step_description="Modify DB",
            constraints=["Do not drop existing tables"],
        )
        prompt = contract.to_prompt()
        assert "Do not drop existing tables" in prompt
        assert "Constraints" in prompt

    def test_to_prompt_empty_sections_omitted(self):
        contract = SprintContract(id="c1", step_description="Simple step")
        prompt = contract.to_prompt()
        assert "Files You May Change" not in prompt
        assert "Success Criteria" not in prompt
        assert "Constraints" not in prompt


class TestContractNegotiator:
    """Test ContractNegotiator static methods."""

    def test_propose_from_step_dict(self):
        step = {
            "description": "Add authentication",
            "files_to_modify": ["src/auth.py"],
            "files_to_create": ["src/middleware.py"],
            "success_criteria": ["tests_pass", "no_regressions"],
            "constraints": ["Do not change public API"],
        }
        contract = ContractNegotiator.propose(step)

        assert contract.step_description == "Add authentication"
        assert "src/auth.py" in contract.files_changing
        assert "src/middleware.py" in contract.files_changing
        assert len(contract.success_criteria) == 2
        assert len(contract.constraints) == 1
        assert contract.status == ContractStatus.PROPOSED
        assert len(contract.id) == 8

    def test_propose_with_empty_step(self):
        contract = ContractNegotiator.propose({})
        assert contract.step_description == ""
        assert contract.files_changing == []
        assert contract.success_criteria == []
        assert contract.constraints == []

    def test_evaluate_all_met(self):
        contract = SprintContract(
            id="c1",
            step_description="Test",
            success_criteria=["a", "b"],
        )
        passed, unmet = ContractNegotiator.evaluate(
            contract, {"a": True, "b": True}
        )
        assert passed is True
        assert unmet == []
        assert contract.status == ContractStatus.COMPLETED

    def test_evaluate_some_unmet(self):
        contract = SprintContract(
            id="c1",
            step_description="Test",
            success_criteria=["a", "b", "c"],
        )
        passed, unmet = ContractNegotiator.evaluate(
            contract, {"a": True, "b": False, "c": True}
        )
        assert passed is False
        assert unmet == ["b"]
        assert contract.status == ContractStatus.FAILED

    def test_evaluate_no_criteria(self):
        contract = SprintContract(id="c1", step_description="No criteria")
        passed, unmet = ContractNegotiator.evaluate(contract, {})
        assert passed is True
        assert unmet == []
        assert contract.status == ContractStatus.COMPLETED


class TestContractStatus:
    """Test ContractStatus enum."""

    def test_all_statuses_exist(self):
        assert ContractStatus.PROPOSED.value == "proposed"
        assert ContractStatus.NEGOTIATING.value == "negotiating"
        assert ContractStatus.AGREED.value == "agreed"
        assert ContractStatus.COMPLETED.value == "completed"
        assert ContractStatus.FAILED.value == "failed"
