"""Tests for Tier 1: Working Memory."""

import pytest
from src.cortex.working_memory import (
    CATEGORY_PRIORITY,
    CompressionResult,
    MemoryCategory,
    MemoryEntry,
    WorkingMemory,
)


# ---------------------------------------------------------------------------
# MemoryEntry basics
# ---------------------------------------------------------------------------

def test_entry_auto_token_estimate():
    """MemoryEntry should auto-estimate tokens from content length."""
    entry = MemoryEntry(id="e1", category=MemoryCategory.ACTION, content="hello world")
    assert entry.token_estimate > 0
    # ~11 chars / 4 + 1 = 3
    assert entry.token_estimate == len("hello world") // 4 + 1


def test_entry_explicit_token_estimate():
    """Explicit token_estimate should not be overridden."""
    entry = MemoryEntry(
        id="e1", category=MemoryCategory.ACTION, content="x", token_estimate=42
    )
    assert entry.token_estimate == 42


# ---------------------------------------------------------------------------
# Add entries
# ---------------------------------------------------------------------------

def test_add_entry():
    """Adding an entry should make it retrievable."""
    wm = WorkingMemory(max_tokens=10000)
    entry = MemoryEntry(id="e1", category=MemoryCategory.ACTION, content="did something")
    result = wm.add(entry)
    assert result is None  # no compression triggered
    assert len(wm.get_entries()) == 1
    assert wm.get_entries()[0].id == "e1"


def test_add_multiple_entries():
    """Multiple entries should all be stored."""
    wm = WorkingMemory(max_tokens=10000)
    for i in range(5):
        wm.add(MemoryEntry(id=f"e{i}", category=MemoryCategory.ACTION, content=f"action {i}"))
    assert len(wm.get_entries()) == 5


# ---------------------------------------------------------------------------
# Token tracking
# ---------------------------------------------------------------------------

def test_current_tokens():
    """current_tokens should sum all entry token estimates."""
    wm = WorkingMemory(max_tokens=10000)
    wm.add(MemoryEntry(id="e1", category=MemoryCategory.ACTION, content="a" * 40, token_estimate=10))
    wm.add(MemoryEntry(id="e2", category=MemoryCategory.ERROR, content="b" * 40, token_estimate=20))
    assert wm.current_tokens == 30


def test_utilization():
    """utilization should be current_tokens / max_tokens."""
    wm = WorkingMemory(max_tokens=100)
    wm.add(MemoryEntry(id="e1", category=MemoryCategory.ACTION, content="x", token_estimate=50))
    assert wm.utilization == pytest.approx(0.5)


def test_utilization_zero_max():
    """utilization should be 0 when max_tokens is 0."""
    wm = WorkingMemory(max_tokens=0)
    assert wm.utilization == 0


# ---------------------------------------------------------------------------
# Compression triggers at threshold
# ---------------------------------------------------------------------------

def test_compression_triggers_at_threshold():
    """Compression should trigger when utilization >= threshold."""
    wm = WorkingMemory(max_tokens=100, compression_threshold=0.8)
    # Add entries totaling >= 80 tokens
    for i in range(10):
        result = wm.add(
            MemoryEntry(id=f"e{i}", category=MemoryCategory.FILE_READ, content="x", token_estimate=10)
        )
    # Compression should have triggered at least once
    assert wm.compression_count >= 1
    # After compression, should have fewer than 10 entries
    assert len(wm.get_entries()) < 10
    # Tokens should be less than the original 100
    assert wm.current_tokens < 100


def test_compression_returns_result():
    """Compression should return a CompressionResult with evicted entries."""
    wm = WorkingMemory(max_tokens=100, compression_threshold=0.5)
    for i in range(10):
        wm.add(
            MemoryEntry(id=f"e{i}", category=MemoryCategory.FILE_READ, content="x", token_estimate=10)
        )
    # At least one compression should have occurred
    assert wm.compression_count >= 1


# ---------------------------------------------------------------------------
# Priority-based eviction
# ---------------------------------------------------------------------------

def test_priority_eviction_keeps_decisions():
    """Compression should keep high-priority DECISION entries over FILE_READs."""
    wm = WorkingMemory(max_tokens=100, compression_threshold=0.8)

    # Add a high-priority decision
    wm.add(MemoryEntry(
        id="decision1", category=MemoryCategory.DECISION,
        content="chose architecture", importance=5.0, token_estimate=10,
    ))
    # Fill with low-priority file reads
    for i in range(10):
        wm.add(MemoryEntry(
            id=f"read{i}", category=MemoryCategory.FILE_READ,
            content=f"read file {i}", importance=1.0, token_estimate=10,
        ))

    # Decision should survive compression
    entry_ids = {e.id for e in wm.get_entries()}
    assert "decision1" in entry_ids


def test_priority_order():
    """Category priorities should follow expected order."""
    assert CATEGORY_PRIORITY[MemoryCategory.DECISION] > CATEGORY_PRIORITY[MemoryCategory.ERROR]
    assert CATEGORY_PRIORITY[MemoryCategory.ERROR] > CATEGORY_PRIORITY[MemoryCategory.PLAN_STEP]
    assert CATEGORY_PRIORITY[MemoryCategory.PLAN_STEP] > CATEGORY_PRIORITY[MemoryCategory.ACTION]
    assert CATEGORY_PRIORITY[MemoryCategory.ACTION] > CATEGORY_PRIORITY[MemoryCategory.TOOL_RESULT]
    assert CATEGORY_PRIORITY[MemoryCategory.TOOL_RESULT] > CATEGORY_PRIORITY[MemoryCategory.FILE_READ]


# ---------------------------------------------------------------------------
# Category filtering
# ---------------------------------------------------------------------------

def test_get_entries_by_category():
    """get_entries should filter by category when specified."""
    wm = WorkingMemory(max_tokens=10000)
    wm.add(MemoryEntry(id="e1", category=MemoryCategory.DECISION, content="decided"))
    wm.add(MemoryEntry(id="e2", category=MemoryCategory.ERROR, content="error"))
    wm.add(MemoryEntry(id="e3", category=MemoryCategory.DECISION, content="decided again"))

    decisions = wm.get_entries(MemoryCategory.DECISION)
    assert len(decisions) == 2
    assert all(e.category == MemoryCategory.DECISION for e in decisions)


def test_get_entries_no_filter():
    """get_entries without category should return all."""
    wm = WorkingMemory(max_tokens=10000)
    wm.add(MemoryEntry(id="e1", category=MemoryCategory.DECISION, content="a"))
    wm.add(MemoryEntry(id="e2", category=MemoryCategory.ERROR, content="b"))
    assert len(wm.get_entries()) == 2


# ---------------------------------------------------------------------------
# Context string rendering
# ---------------------------------------------------------------------------

def test_context_string_empty():
    """Empty working memory should render empty string."""
    wm = WorkingMemory()
    assert wm.to_context_string() == ""


def test_context_string_with_entries():
    """to_context_string should include category prefixes."""
    wm = WorkingMemory(max_tokens=10000)
    wm.add(MemoryEntry(id="e1", category=MemoryCategory.DECISION, content="chose X"))
    wm.add(MemoryEntry(id="e2", category=MemoryCategory.ERROR, content="failed Y"))

    ctx = wm.to_context_string()
    assert "## Working Memory" in ctx
    assert "[decision]" in ctx
    assert "[error]" in ctx
    assert "chose X" in ctx
    assert "failed Y" in ctx


# ---------------------------------------------------------------------------
# Clear returns entries
# ---------------------------------------------------------------------------

def test_clear_returns_all_entries():
    """clear() should return all entries and leave memory empty."""
    wm = WorkingMemory(max_tokens=10000)
    wm.add(MemoryEntry(id="e1", category=MemoryCategory.ACTION, content="a"))
    wm.add(MemoryEntry(id="e2", category=MemoryCategory.ERROR, content="b"))

    cleared = wm.clear()
    assert len(cleared) == 2
    assert len(wm.get_entries()) == 0
    assert wm.current_tokens == 0


# ---------------------------------------------------------------------------
# Manual compress
# ---------------------------------------------------------------------------

def test_manual_compress():
    """Calling compress() directly should work."""
    wm = WorkingMemory(max_tokens=100)
    for i in range(10):
        wm._entries.append(
            MemoryEntry(id=f"e{i}", category=MemoryCategory.FILE_READ, content="x", token_estimate=10)
        )
    result = wm.compress()
    assert isinstance(result, CompressionResult)
    assert result.entries_before == 10
    assert result.entries_after < 10
    assert result.tokens_before == 100
    assert result.tokens_after <= 50
    assert len(result.evicted) > 0
    assert result.summary != ""
