"""Enhanced orchestrator with context engine, cortex, and consensus.

Wraps the existing orchestrator to add:
- Context staging between ARCHITECT and EXECUTE (zero-context coding)
- Cognitive cortex for persistent memory
- Consensus engine for adversarial review

Usage:
    from src.integration.enhanced_orchestrator import EnhancedOrchestrator

    orchestrator = EnhancedOrchestrator(workspace=Path("."))
    result = await orchestrator.handle_request("Add rate limiting")
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


# Lazy imports to avoid breaking if subsystems aren't available
def _import_context_engine():
    try:
        from src.context_engine.orchestrator_hook import ContextEngineHook

        return ContextEngineHook
    except ImportError:
        logger.debug("Context engine not available")
        return None


def _import_cortex():
    try:
        from src.cortex.memory_controller import MemoryController
        from src.cortex.working_memory import MemoryCategory, WorkingMemory

        return MemoryController, WorkingMemory, MemoryCategory
    except ImportError:
        logger.debug("Cognitive cortex not available")
        return None, None, None


def _import_consensus():
    try:
        from src.consensus.engine import ConsensusEngine
        from src.consensus.sprint_contract import ContractNegotiator

        return ConsensusEngine, ContractNegotiator
    except ImportError:
        logger.debug("Consensus engine not available")
        return None, None


@dataclass
class EnhancedConfig:
    """Configuration for the enhanced orchestrator."""

    # Context Engine
    context_engine_enabled: bool = True
    context_staging_model: str = "qwen3.5:4b"

    # Cognitive Cortex
    cortex_enabled: bool = True
    working_memory_max_tokens: int = 8000
    compression_threshold: float = 0.8

    # Consensus
    consensus_enabled: bool = True
    local_judge_model: str = "qwen3.5:4b"
    adversarial_enabled: bool = True

    # Infrastructure
    qdrant_host: str = "http://localhost:6333"
    ollama_host: str = "http://localhost:11434"


@dataclass
class EnhancedResult:
    """Result from the enhanced orchestrator."""

    success: bool = False
    feature_name: str = ""
    files_created: list[str] = field(default_factory=list)
    files_modified: list[str] = field(default_factory=list)

    # Context engine stats
    context_files_staged: int = 0
    checkpoints_written: int = 0

    # Cortex stats
    memory_compressions: int = 0
    memory_promotions: int = 0
    memory_crystallizations: int = 0

    # Consensus stats
    local_judge_calls: int = 0
    trio_escalations: int = 0
    debates_conducted: int = 0
    disagreements_stored: int = 0

    error: Optional[str] = None
    duration_seconds: float = 0.0


class EnhancedOrchestrator:
    """Orchestrator enhanced with context engine, cortex, and consensus.

    Designed to work alongside the existing orchestrator without
    modifying it. Can be used as a drop-in replacement or as an
    additional layer.
    """

    def __init__(
        self,
        workspace: Path,
        config: Optional[EnhancedConfig] = None,
    ):
        self.workspace = Path(workspace)
        self.config = config or EnhancedConfig()

        # Initialize subsystems (lazy, graceful degradation)
        self._context_hook = None
        self._cortex = None
        self._consensus = None
        self._init_subsystems()

    def _init_subsystems(self) -> None:
        """Initialize available subsystems."""
        cfg = self.config

        # Context Engine
        if cfg.context_engine_enabled:
            ContextEngineHook = _import_context_engine()
            if ContextEngineHook:
                self._context_hook = ContextEngineHook(
                    workspace=self.workspace,
                    qdrant_host=cfg.qdrant_host,
                    ollama_host=cfg.ollama_host,
                )
                logger.info("Context engine initialized")

        # Cognitive Cortex
        if cfg.cortex_enabled:
            MemoryController, WorkingMemory, MemoryCategory = _import_cortex()
            if MemoryController and WorkingMemory:
                wm = WorkingMemory(
                    max_tokens=cfg.working_memory_max_tokens,
                    compression_threshold=cfg.compression_threshold,
                )
                self._cortex = MemoryController(working_memory=wm)
                logger.info("Cognitive cortex initialized")

        # Consensus Engine
        if cfg.consensus_enabled:
            ConsensusEngine, _ = _import_consensus()
            if ConsensusEngine:
                self._consensus = ConsensusEngine(
                    ollama_host=cfg.ollama_host,
                    judge_model=cfg.local_judge_model,
                )
                logger.info("Consensus engine initialized")

    async def prepare_context(self, plan_steps: list[dict]) -> dict:
        """Phase 3.5: Stage context between ARCHITECT and EXECUTE."""
        if not self._context_hook:
            return {"skipped": True, "reason": "context engine not available"}

        result = await self._context_hook.prepare(plan_steps)
        return {
            "success": result.success,
            "staged_files": result.staged_files,
            "preloaded_steps": result.preloaded_steps,
            "errors": result.errors,
        }

    async def get_step_context(self, step_number: int) -> Optional[str]:
        """Get pre-positioned context markdown for a step."""
        if not self._context_hook:
            return None
        return await self._context_hook.get_step_context(step_number)

    async def record_memory(
        self, category: str, content: str, importance: float = 1.0
    ) -> None:
        """Record an entry in the cognitive cortex."""
        if not self._cortex:
            return
        _, _, MemoryCategory = _import_cortex()
        if MemoryCategory:
            try:
                cat = MemoryCategory(category)
            except ValueError:
                cat = MemoryCategory.ACTION
            await self._cortex.record(cat, content, importance)

    async def review_with_consensus(
        self, code: str, context: str = "", step: Optional[dict] = None
    ) -> dict:
        """Review code using the consensus engine."""
        if not self._consensus:
            return {"skipped": True, "reason": "consensus engine not available"}

        contract = None
        if step:
            _, ContractNegotiator = _import_consensus()
            if ContractNegotiator:
                contract = ContractNegotiator.propose(step)

        result = await self._consensus.review_code(
            code=code,
            context=context,
            contract=contract,
        )
        return {
            "approved": result.approved,
            "escalated": result.escalated_to_trio,
            "summary": result.summary,
            "local_judgment": {
                "passed": result.local_judgment.passed,
                "confidence": result.local_judgment.confidence,
            }
            if result.local_judgment
            else None,
        }

    async def checkpoint(
        self,
        step_number: int,
        summary: str,
        files_changed: list[str],
        decisions: list[str],
        test_results: dict,
    ) -> None:
        """Write semantic checkpoint after a step completes."""
        if self._context_hook:
            await self._context_hook.checkpoint(
                step_number, summary, files_changed, decisions, test_results
            )

        # Also crystallize to cortex semantic memory
        if self._cortex:
            await self._cortex.crystallize(summary, files_changed, decisions)

    async def cleanup(self) -> None:
        """Clean up all subsystems."""
        if self._context_hook:
            await self._context_hook.cleanup()
            await self._context_hook.close()
        if self._cortex:
            await self._cortex.close()

    def get_stats(self) -> dict:
        """Get stats from all subsystems."""
        stats: dict[str, Any] = {"subsystems": []}
        if self._context_hook:
            stats["subsystems"].append("context_engine")
        if self._cortex:
            stats["subsystems"].append("cortex")
            stats["cortex"] = self._cortex.get_stats()
        if self._consensus:
            stats["subsystems"].append("consensus")
        return stats
