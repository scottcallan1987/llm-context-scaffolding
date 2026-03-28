"""Tests for consensus replay module."""

from datetime import datetime, timedelta

import pytest

from src.consensus.replay import (
    BASE_INTERVALS,
    ConsensusReplayManager,
    Criticality,
    ReplayEntry,
    get_replay_interval,
)


class TestCriticality:
    """Test Criticality enum."""

    def test_ordering(self):
        assert Criticality.LOW.value < Criticality.MEDIUM.value
        assert Criticality.MEDIUM.value < Criticality.HIGH.value
        assert Criticality.HIGH.value < Criticality.CRITICAL.value


class TestGetReplayInterval:
    """Test Ebbinghaus interval calculation."""

    def test_first_interval_medium(self):
        interval = get_replay_interval(0, Criticality.MEDIUM)
        assert interval == 1.0  # BASE_INTERVALS[0] * 1.0

    def test_first_interval_critical(self):
        interval = get_replay_interval(0, Criticality.CRITICAL)
        assert interval == 0.5  # BASE_INTERVALS[0] * 0.5

    def test_first_interval_low(self):
        interval = get_replay_interval(0, Criticality.LOW)
        assert interval == 1.5  # BASE_INTERVALS[0] * 1.5

    def test_intervals_increase(self):
        prev = 0
        for i in range(len(BASE_INTERVALS)):
            interval = get_replay_interval(i, Criticality.MEDIUM)
            assert interval > prev
            prev = interval

    def test_beyond_base_intervals_doubles(self):
        last_base = BASE_INTERVALS[-1]  # 120
        # replay_count == len(BASE_INTERVALS) => base = 120 * 2^1 = 240
        interval = get_replay_interval(len(BASE_INTERVALS), Criticality.MEDIUM)
        assert interval == last_base * 2

    def test_criticality_high_shorter_than_medium(self):
        high = get_replay_interval(3, Criticality.HIGH)
        medium = get_replay_interval(3, Criticality.MEDIUM)
        assert high < medium

    def test_criticality_low_longer_than_medium(self):
        low = get_replay_interval(3, Criticality.LOW)
        medium = get_replay_interval(3, Criticality.MEDIUM)
        assert low > medium


class TestReplayEntry:
    """Test ReplayEntry dataclass."""

    def test_post_init_sets_next_replay(self):
        now = datetime(2026, 3, 27, 12, 0, 0)
        entry = ReplayEntry(
            id="r1",
            debate_id="d1",
            topic="auth",
            disagreement_summary="disagree on auth approach",
            created_at=now,
        )
        assert entry.next_replay_at is not None
        assert entry.next_replay_at > now

    def test_mark_replayed_increments_count(self):
        entry = ReplayEntry(
            id="r1",
            debate_id="d1",
            topic="auth",
            disagreement_summary="disagree",
            created_at=datetime(2026, 3, 27),
        )
        assert entry.replay_count == 0
        entry.mark_replayed()
        assert entry.replay_count == 1
        assert entry.last_replayed_at is not None

    def test_mark_replayed_reschedules(self):
        entry = ReplayEntry(
            id="r1",
            debate_id="d1",
            topic="auth",
            disagreement_summary="disagree",
            created_at=datetime(2026, 3, 27),
        )
        first_next = entry.next_replay_at
        entry.mark_replayed()
        second_next = entry.next_replay_at
        # After replay, next_replay_at should be later
        assert second_next > first_next

    def test_to_context_string(self):
        entry = ReplayEntry(
            id="r1",
            debate_id="d1",
            topic="error handling",
            disagreement_summary="should use try/except",
            resolution="adopted try/except pattern",
            dissenting_roles=["tester"],
            criticality=Criticality.HIGH,
        )
        ctx = entry.to_context_string()
        assert "HIGH" in ctx
        assert "error handling" in ctx
        assert "should use try/except" in ctx
        assert "adopted try/except pattern" in ctx
        assert "tester" in ctx

    def test_critical_replays_sooner(self):
        now = datetime(2026, 3, 27)
        critical = ReplayEntry(
            id="r1", debate_id="d1", topic="t", disagreement_summary="d",
            criticality=Criticality.CRITICAL, created_at=now,
        )
        low = ReplayEntry(
            id="r2", debate_id="d2", topic="t", disagreement_summary="d",
            criticality=Criticality.LOW, created_at=now,
        )
        assert critical.next_replay_at < low.next_replay_at


class TestConsensusReplayManager:
    """Test ConsensusReplayManager."""

    def setup_method(self):
        self.manager = ConsensusReplayManager()

    def test_store_and_retrieve(self):
        entry = ReplayEntry(
            id="r1", debate_id="d1", topic="auth",
            disagreement_summary="disagree",
        )
        self.manager.store(entry)
        assert len(self.manager._entries) == 1

    def test_get_due_replays(self):
        past = datetime.now() - timedelta(days=10)
        entry = ReplayEntry(
            id="r1", debate_id="d1", topic="auth",
            disagreement_summary="disagree",
            created_at=past,
            next_replay_at=past + timedelta(days=1),
        )
        self.manager.store(entry)
        due = self.manager.get_due_replays()
        assert len(due) == 1
        assert due[0].id == "r1"

    def test_no_due_replays_when_future(self):
        future = datetime.now() + timedelta(days=100)
        entry = ReplayEntry(
            id="r1", debate_id="d1", topic="auth",
            disagreement_summary="disagree",
            next_replay_at=future,
        )
        self.manager.store(entry)
        due = self.manager.get_due_replays()
        assert len(due) == 0

    def test_get_by_criticality(self):
        self.manager.store(ReplayEntry(
            id="r1", debate_id="d1", topic="t", disagreement_summary="d",
            criticality=Criticality.LOW,
        ))
        self.manager.store(ReplayEntry(
            id="r2", debate_id="d2", topic="t", disagreement_summary="d",
            criticality=Criticality.HIGH,
        ))
        self.manager.store(ReplayEntry(
            id="r3", debate_id="d3", topic="t", disagreement_summary="d",
            criticality=Criticality.CRITICAL,
        ))

        high_plus = self.manager.get_by_criticality(Criticality.HIGH)
        assert len(high_plus) == 2  # HIGH and CRITICAL

    def test_replay_marks_and_reschedules(self):
        entry = ReplayEntry(
            id="r1", debate_id="d1", topic="auth",
            disagreement_summary="disagree",
            created_at=datetime(2026, 3, 20),
        )
        self.manager.store(entry)

        result = self.manager.replay("r1")
        assert result is not None
        assert result.replay_count == 1
        assert result.last_replayed_at is not None

    def test_replay_nonexistent_returns_none(self):
        result = self.manager.replay("nonexistent")
        assert result is None

    def test_get_context_for_step_keyword_match(self):
        self.manager.store(ReplayEntry(
            id="r1", debate_id="d1",
            topic="authentication flow",
            disagreement_summary="OAuth vs JWT",
            criticality=Criticality.HIGH,
        ))
        self.manager.store(ReplayEntry(
            id="r2", debate_id="d2",
            topic="database schema",
            disagreement_summary="normalized vs denormalized",
            criticality=Criticality.MEDIUM,
        ))

        contexts = self.manager.get_context_for_step("authentication")
        assert len(contexts) == 1
        assert "OAuth" in contexts[0]

    def test_get_context_for_step_no_match(self):
        self.manager.store(ReplayEntry(
            id="r1", debate_id="d1", topic="auth",
            disagreement_summary="disagree",
        ))
        contexts = self.manager.get_context_for_step("unrelated_topic_xyz")
        assert len(contexts) == 0

    def test_get_context_respects_max_entries(self):
        for i in range(10):
            self.manager.store(ReplayEntry(
                id=f"r{i}", debate_id=f"d{i}",
                topic="auth patterns",
                disagreement_summary="auth disagreement",
            ))
        contexts = self.manager.get_context_for_step("auth", max_entries=3)
        assert len(contexts) == 3

    def test_get_context_sorted_by_criticality(self):
        self.manager.store(ReplayEntry(
            id="r1", debate_id="d1", topic="auth",
            disagreement_summary="auth low", criticality=Criticality.LOW,
        ))
        self.manager.store(ReplayEntry(
            id="r2", debate_id="d2", topic="auth",
            disagreement_summary="auth critical", criticality=Criticality.CRITICAL,
        ))

        contexts = self.manager.get_context_for_step("auth")
        assert "CRITICAL" in contexts[0]
        assert "LOW" in contexts[1]
