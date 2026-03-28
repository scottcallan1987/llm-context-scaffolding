"""Reverse Context Strategy: start full, drain backwards.

Traditional: context starts empty, fills up, rots.
Reverse: context starts FULL with entire plan + code, drains as steps complete.

The insight: the hardest part (understanding full scope) happens when
you have the most context. The easiest part (final steps) happens
when you've freed up the most space.

As each step completes:
1. Detailed plan step -> replaced by 200-token checkpoint summary
2. Context GROWS in available space (opposite of context rot)
3. If context runs low, inject from Qdrant

This is "context liberation" -- the opposite of context rot.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


def _log(msg: str) -> None:
    print(msg, flush=True)


@dataclass
class ContextBudget:
    """Tracks the context budget as it drains/frees."""
    max_tokens: int
    plan_tokens: int = 0
    code_tokens: int = 0
    checkpoint_tokens: int = 0
    system_tokens: int = 2000  # Fixed system prompt

    @property
    def used_tokens(self) -> int:
        return self.plan_tokens + self.code_tokens + self.checkpoint_tokens + self.system_tokens

    @property
    def free_tokens(self) -> int:
        return max(0, self.max_tokens - self.used_tokens)

    @property
    def utilization(self) -> float:
        return self.used_tokens / self.max_tokens if self.max_tokens > 0 else 0.0


@dataclass
class ReverseContextState:
    """State of the reverse context at any point in execution."""
    total_steps: int
    completed_steps: int = 0
    budget: ContextBudget = field(default_factory=lambda: ContextBudget(max_tokens=32768))
    plan_sections: dict[int, str] = field(default_factory=dict)  # step -> plan text
    checkpoints: dict[int, str] = field(default_factory=dict)  # step -> checkpoint summary
    active_code: dict[str, str] = field(default_factory=dict)  # file -> content

    @property
    def progress(self) -> float:
        return self.completed_steps / self.total_steps if self.total_steps > 0 else 0.0


class ReverseContextManager:
    """Manages context that starts full and drains as work completes.

    Usage:
        mgr = ReverseContextManager(max_tokens=32768)
        mgr.load_plan(plan_steps)     # Fill context with entire plan
        mgr.load_code(files)           # Load all relevant code

        # For each step:
        context = mgr.get_context()    # Get current context string
        # ... model uses context to code ...
        mgr.complete_step(step_num, checkpoint_summary)  # Drain: replace plan with checkpoint

        # Context grows freer with each step!
    """

    def __init__(self, max_tokens: int = 32768):
        self.state = ReverseContextState(
            total_steps=0,
            budget=ContextBudget(max_tokens=max_tokens),
        )

    def load_plan(self, plan_steps: list[dict]) -> None:
        """Load the full plan into context. This is the 'start full' part."""
        self.state.total_steps = len(plan_steps)
        total_plan_tokens = 0

        for step in plan_steps:
            num = step.get("step_number", 0)
            # Build rich plan text for this step
            text = f"### Step {num}: {step.get('description', '')}\n"
            if step.get("files_to_modify"):
                text += f"Files to modify: {', '.join(step['files_to_modify'])}\n"
            if step.get("files_to_create"):
                text += f"Files to create: {', '.join(step['files_to_create'])}\n"
            if step.get("success_criteria"):
                text += "Success criteria:\n"
                for c in step["success_criteria"]:
                    text += f"  - {c}\n"
            if step.get("constraints"):
                text += "Constraints:\n"
                for c in step["constraints"]:
                    text += f"  - {c}\n"
            if step.get("context_needs"):
                needs = step["context_needs"]
                if needs.get("patterns_needed"):
                    text += f"Patterns: {', '.join(needs['patterns_needed'])}\n"

            self.state.plan_sections[num] = text
            total_plan_tokens += len(text) // 4

        self.state.budget.plan_tokens = total_plan_tokens
        _log(f"[REVERSE CTX] Loaded plan: {len(plan_steps)} steps, ~{total_plan_tokens} tokens")

    def load_code(self, files: dict[str, str]) -> None:
        """Load all relevant code files into context."""
        total = 0
        for path, content in files.items():
            self.state.active_code[path] = content
            total += len(content) // 4

        self.state.budget.code_tokens = total
        _log(f"[REVERSE CTX] Loaded code: {len(files)} files, ~{total} tokens")

    def complete_step(self, step_number: int, checkpoint: str) -> dict:
        """Replace a plan step with a compact checkpoint.

        This is the 'drain' part -- detailed plan text is replaced
        by a ~200 token checkpoint summary, FREEING context space.

        Returns stats about the context change.
        """
        old_text = self.state.plan_sections.get(step_number, "")
        old_tokens = len(old_text) // 4
        checkpoint_tokens = len(checkpoint) // 4

        # Replace plan section with checkpoint
        self.state.checkpoints[step_number] = checkpoint
        if step_number in self.state.plan_sections:
            del self.state.plan_sections[step_number]

        # Update budget
        self.state.budget.plan_tokens -= old_tokens
        self.state.budget.checkpoint_tokens += checkpoint_tokens
        self.state.completed_steps += 1

        freed = old_tokens - checkpoint_tokens
        stats = {
            "step": step_number,
            "tokens_freed": freed,
            "plan_tokens_before": old_tokens,
            "checkpoint_tokens": checkpoint_tokens,
            "total_free": self.state.budget.free_tokens,
            "utilization": round(self.state.budget.utilization, 2),
            "progress": round(self.state.progress, 2),
        }

        _log(
            f"[REVERSE CTX] Step {step_number} complete: "
            f"freed {freed} tokens, "
            f"{self.state.budget.free_tokens} free, "
            f"{self.state.budget.utilization:.0%} used, "
            f"{self.state.progress:.0%} done"
        )

        return stats

    def get_context(self) -> str:
        """Build the current context string for the model.

        Structure:
        1. Completed steps (checkpoints only -- compact)
        2. Remaining plan steps (full detail)
        3. Active code files
        """
        sections = []

        # Completed steps as checkpoints
        if self.state.checkpoints:
            sections.append("## Completed Steps")
            for num in sorted(self.state.checkpoints):
                sections.append(f"- Step {num}: {self.state.checkpoints[num]}")

        # Remaining plan steps (full detail)
        if self.state.plan_sections:
            sections.append("\n## Remaining Steps")
            for num in sorted(self.state.plan_sections):
                sections.append(self.state.plan_sections[num])

        # Active code
        if self.state.active_code:
            sections.append("\n## Current Code")
            for path, content in self.state.active_code.items():
                sections.append(f"\n### {path}\n```python\n{content}\n```")

        return "\n".join(sections)

    def get_stats(self) -> dict:
        """Get current context statistics."""
        b = self.state.budget
        return {
            "max_tokens": b.max_tokens,
            "used_tokens": b.used_tokens,
            "free_tokens": b.free_tokens,
            "utilization": round(b.utilization, 2),
            "plan_tokens": b.plan_tokens,
            "code_tokens": b.code_tokens,
            "checkpoint_tokens": b.checkpoint_tokens,
            "completed_steps": self.state.completed_steps,
            "total_steps": self.state.total_steps,
            "progress": round(self.state.progress, 2),
        }

    def needs_injection(self, threshold: float = 0.9) -> bool:
        """Check if context is running low and needs Qdrant injection."""
        return self.state.budget.utilization >= threshold
