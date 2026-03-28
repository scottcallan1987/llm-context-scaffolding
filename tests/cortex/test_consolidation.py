"""Tests for sleep-inspired memory consolidation."""

import math
from datetime import datetime, timedelta

import pytest

from src.cortex.consolidation import (
    DECAY_HALF_LIFE_DAYS,
    ConsolidationResult,
    SleepConsolidation,
    compute_decay,
    should_merge,
)


class TestComputeDecay:
    def test_no_decay_for_new_entry(self):
        assert compute_decay(1.0, days_old=0) == 1.0

    def test_half_life_halves_importance(self):
        result = compute_decay(1.0, days_old=90)
        assert abs(result - 0.5) < 0.001

    def test_two_half_lives_quarters_importance(self):
        result = compute_decay(1.0, days_old=180)
        assert abs(result - 0.25) < 0.001

    def test_negative_days_returns_original(self):
        assert compute_decay(2.0, days_old=-5) == 2.0

    def test_custom_half_life(self):
        result = compute_decay(1.0, days_old=30, half_life=30)
        assert abs(result - 0.5) < 0.001

    def test_high_importance_decays_proportionally(self):
        result = compute_decay(4.0, days_old=90)
        assert abs(result - 2.0) < 0.001


class TestShouldMerge:
    def test_above_threshold_merges(self):
        assert should_merge(0.90) is True

    def test_below_threshold_no_merge(self):
        assert should_merge(0.80) is False

    def test_exact_threshold_merges(self):
        assert should_merge(0.85) is True

    def test_custom_threshold(self):
        assert should_merge(0.70, threshold=0.70) is True
        assert should_merge(0.69, threshold=0.70) is False


class TestConsolidationResult:
    def test_total_actions(self):
        r = ConsolidationResult(merged=1, strengthened=2, decayed=3, removed=4)
        assert r.total_actions == 10

    def test_default_zeros(self):
        r = ConsolidationResult()
        assert r.total_actions == 0


class TestSleepConsolidationDecay:
    def setup_method(self):
        self.consolidation = SleepConsolidation()

    def test_apply_decay_to_old_entries(self):
        now = datetime(2026, 3, 27)
        entries = [
            {
                "importance": 1.0,
                "created_at": now - timedelta(days=90),
            },
        ]
        result = self.consolidation.apply_decay(entries, now=now)
        assert result.decayed == 1
        assert abs(entries[0]["importance"] - 0.5) < 0.01

    def test_decay_removes_very_old_entries(self):
        now = datetime(2026, 3, 27)
        entries = [
            {
                "importance": 0.1,
                "created_at": now - timedelta(days=365),
            },
        ]
        result = self.consolidation.apply_decay(entries, now=now)
        assert result.removed == 1
        assert len(entries) == 0

    def test_decay_preserves_recent_entries(self):
        now = datetime(2026, 3, 27)
        entries = [
            {
                "importance": 1.0,
                "created_at": now,
            },
        ]
        result = self.consolidation.apply_decay(entries, now=now)
        assert result.decayed == 0
        assert result.removed == 0
        assert entries[0]["importance"] == 1.0

    def test_decay_with_string_datetime(self):
        now = datetime(2026, 3, 27)
        entries = [
            {
                "importance": 1.0,
                "created_at": (now - timedelta(days=90)).isoformat(),
            },
        ]
        result = self.consolidation.apply_decay(entries, now=now)
        assert result.decayed == 1

    def test_decay_skips_invalid_datetime_string(self):
        now = datetime(2026, 3, 27)
        entries = [
            {
                "importance": 1.0,
                "created_at": "not-a-date",
            },
        ]
        result = self.consolidation.apply_decay(entries, now=now)
        assert result.decayed == 0
        assert result.removed == 0


class TestSleepConsolidationStrengthen:
    def setup_method(self):
        self.consolidation = SleepConsolidation()

    def test_strengthen_accessed_entries(self):
        entries = [
            {"importance": 1.0, "access_count": 5},
            {"importance": 1.0, "access_count": 0},
        ]
        result = self.consolidation.strengthen_accessed(entries)
        assert result.strengthened == 1
        assert entries[0]["importance"] > 1.0
        assert entries[1]["importance"] == 1.0

    def test_strengthen_caps_at_five(self):
        entries = [
            {"importance": 4.9, "access_count": 1000},
        ]
        self.consolidation.strengthen_accessed(entries)
        assert entries[0]["importance"] <= 5.0

    def test_logarithmic_boost(self):
        entries_low = [{"importance": 1.0, "access_count": 1}]
        entries_high = [{"importance": 1.0, "access_count": 100}]
        self.consolidation.strengthen_accessed(entries_low)
        self.consolidation.strengthen_accessed(entries_high)
        # Higher access count should give bigger boost
        assert entries_high[0]["importance"] > entries_low[0]["importance"]


class TestCosineSimilarity:
    def setup_method(self):
        self.consolidation = SleepConsolidation()

    def test_identical_vectors(self):
        v = [1.0, 2.0, 3.0]
        sim = self.consolidation._cosine_similarity(v, v)
        assert abs(sim - 1.0) < 0.001

    def test_orthogonal_vectors(self):
        a = [1.0, 0.0]
        b = [0.0, 1.0]
        sim = self.consolidation._cosine_similarity(a, b)
        assert abs(sim) < 0.001

    def test_opposite_vectors(self):
        a = [1.0, 0.0]
        b = [-1.0, 0.0]
        sim = self.consolidation._cosine_similarity(a, b)
        assert abs(sim - (-1.0)) < 0.001

    def test_empty_vectors(self):
        assert self.consolidation._cosine_similarity([], []) == 0.0

    def test_different_length_vectors(self):
        assert self.consolidation._cosine_similarity([1.0], [1.0, 2.0]) == 0.0

    def test_zero_vector(self):
        assert self.consolidation._cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0


class TestFindMergeCandidates:
    def setup_method(self):
        self.consolidation = SleepConsolidation()

    def test_find_similar_pairs(self):
        entries = [{"content": "a"}, {"content": "b"}, {"content": "c"}]
        # Near-identical embeddings for first two
        embeddings = [
            [1.0, 0.0, 0.0],
            [0.99, 0.01, 0.0],
            [0.0, 0.0, 1.0],
        ]
        candidates = self.consolidation.find_merge_candidates(entries, embeddings)
        assert len(candidates) == 1
        assert candidates[0][0] == 0
        assert candidates[0][1] == 1
        assert candidates[0][2] > 0.85

    def test_no_candidates_for_different_vectors(self):
        entries = [{"content": "a"}, {"content": "b"}]
        embeddings = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
        candidates = self.consolidation.find_merge_candidates(entries, embeddings)
        assert len(candidates) == 0

    def test_candidates_sorted_by_similarity_descending(self):
        entries = [{"content": "a"}, {"content": "b"}, {"content": "c"}]
        embeddings = [
            [1.0, 0.0],
            [0.95, 0.05],
            [0.99, 0.01],
        ]
        candidates = self.consolidation.find_merge_candidates(entries, embeddings)
        # All three pairs might be above threshold; check descending order
        for i in range(len(candidates) - 1):
            assert candidates[i][2] >= candidates[i + 1][2]
