"""Autonomy benchmark: multi-step feature implementation tasks."""

from __future__ import annotations

import random

from src.benchmark.suite import (
    BenchmarkDimension,
    BenchmarkTask,
)


def _validate_kv_store(output: str) -> float:
    """Validate key-value store implementation. Returns score 0.0-1.0."""
    requirements = [
        "def get",
        "def set",
        "def delete",
        "json",
        "def save" if "def save" in output or "json.dump" in output else "json.dump",
        "def load" if "def load" in output or "json.load" in output else "json.load",
    ]
    met = sum(1 for req in requirements if req in output)
    return met / len(requirements)


def _validate_task_queue(output: str) -> float:
    """Validate task queue implementation. Returns score 0.0-1.0."""
    requirements = [
        "def enqueue" if "def enqueue" in output or "def add" in output else "def enqueue",
        "def dequeue" if "def dequeue" in output or "def pop" in output or "def get" in output else "def dequeue",
        "class",
        "def __init__",
        "priority" if "priority" in output.lower() else "",
    ]
    # Filter out empty strings (unfulfilled alt-requirements)
    check_reqs = [r for r in requirements if r]
    met = sum(1 for req in check_reqs if req in output)
    return met / max(len(check_reqs), 1)


def _validate_config_manager(output: str) -> float:
    """Validate config manager implementation. Returns score 0.0-1.0."""
    requirements = [
        "def get",
        "def set",
        "class",
        "def __init__",
        "default",
    ]
    met = sum(1 for req in requirements if req in output)
    return met / len(requirements)


def create_autonomy_tasks() -> list[BenchmarkTask]:
    """Create autonomy benchmark tasks for multi-step feature implementation."""
    random.seed(42)
    tasks: list[BenchmarkTask] = []

    tasks.append(BenchmarkTask(
        id="autonomy-kv-store",
        dimension=BenchmarkDimension.AUTONOMY,
        prompt=(
            "Create a simple key-value store class in Python with the following requirements:\n"
            "1. get(key) - returns the value for a key, or None if not found\n"
            "2. set(key, value) - stores a key-value pair\n"
            "3. delete(key) - removes a key, returns True if existed\n"
            "4. save(filepath) - persists the store to a JSON file\n"
            "5. load(filepath) - loads the store from a JSON file\n"
            "6. keys() - returns all keys\n\n"
            "Provide the complete implementation."
        ),
        expected_answer=None,
        context_tokens=0,
        context_text="",
        setup_code="",
        validation_fn=_validate_kv_store,
        time_budget_seconds=300,
        metadata={"requirements_count": 6},
    ))

    tasks.append(BenchmarkTask(
        id="autonomy-task-queue",
        dimension=BenchmarkDimension.AUTONOMY,
        prompt=(
            "Create a priority task queue class in Python with the following requirements:\n"
            "1. enqueue(task, priority) - add a task with a numeric priority (lower = higher priority)\n"
            "2. dequeue() - remove and return the highest priority task\n"
            "3. peek() - return the highest priority task without removing it\n"
            "4. is_empty() - return True if queue is empty\n"
            "5. size() - return the number of tasks in the queue\n"
            "6. Use a heap-based implementation for efficiency\n\n"
            "Provide the complete implementation."
        ),
        expected_answer=None,
        context_tokens=0,
        context_text="",
        setup_code="",
        validation_fn=_validate_task_queue,
        time_budget_seconds=300,
        metadata={"requirements_count": 6},
    ))

    tasks.append(BenchmarkTask(
        id="autonomy-config-manager",
        dimension=BenchmarkDimension.AUTONOMY,
        prompt=(
            "Create a configuration manager class in Python with the following requirements:\n"
            "1. get(key, default=None) - get a config value with optional default\n"
            "2. set(key, value) - set a config value\n"
            "3. Support nested keys using dot notation (e.g., 'database.host')\n"
            "4. load_from_dict(data) - load configuration from a dictionary\n"
            "5. to_dict() - export all configuration as a dictionary\n"
            "6. has(key) - check if a key exists\n\n"
            "Provide the complete implementation."
        ),
        expected_answer=None,
        context_tokens=0,
        context_text="",
        setup_code="",
        validation_fn=_validate_config_manager,
        time_budget_seconds=300,
        metadata={"requirements_count": 6},
    ))

    return tasks
