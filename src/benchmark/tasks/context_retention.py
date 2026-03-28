"""Context retention benchmark: needle-in-haystack with code facts."""

from __future__ import annotations

import random

from src.benchmark.suite import (
    BenchmarkDimension,
    BenchmarkTask,
)

# Code-relevant fact templates: (description, key, unit, value_generator)
_FACT_TEMPLATES = [
    (
        "database connection timeout",
        "DB_TIMEOUT",
        "seconds",
        lambda: random.randint(5, 120),
    ),
    (
        "API rate limit",
        "API_RATE_LIMIT",
        "requests per minute",
        lambda: random.choice([60, 100, 200, 500, 1000, 2000]),
    ),
    (
        "cache TTL",
        "CACHE_TTL",
        "seconds",
        lambda: random.choice([30, 60, 120, 300, 600, 3600]),
    ),
    (
        "maximum upload file size",
        "MAX_UPLOAD_SIZE",
        "megabytes",
        lambda: random.choice([5, 10, 25, 50, 100, 256]),
    ),
    (
        "retry backoff multiplier",
        "RETRY_BACKOFF",
        "x",
        lambda: round(random.uniform(1.5, 4.0), 1),
    ),
    (
        "worker pool size",
        "WORKER_POOL_SIZE",
        "workers",
        lambda: random.choice([4, 8, 16, 32, 64]),
    ),
    (
        "health check interval",
        "HEALTH_CHECK_INTERVAL",
        "seconds",
        lambda: random.choice([10, 15, 30, 45, 60]),
    ),
    (
        "log rotation threshold",
        "LOG_ROTATION_THRESHOLD",
        "megabytes",
        lambda: random.choice([10, 50, 100, 250, 500]),
    ),
]

# Depth levels in approximate token counts
_DEPTH_LEVELS = [1000, 5000, 10000, 25000, 50000, 100000]

# Filler templates for generating realistic code noise
_FILLER_MODULES = [
    "authentication", "billing", "notifications", "analytics",
    "search_indexer", "data_pipeline", "cache_manager", "task_queue",
    "file_storage", "rate_limiter", "health_monitor", "config_loader",
    "session_manager", "audit_logger", "permissions", "webhooks",
]

_FILLER_TEMPLATES = [
    "# TODO: Refactor the {module} module to use dependency injection.\n",
    "# The {module} service needs better error handling for edge cases.\n",
    "# FIXME: {module} has a race condition when multiple workers access it.\n",
    (
        "def _{module}_helper(data):\n"
        "    \"\"\"Internal helper for {module} processing.\"\"\"\n"
        "    # Process incoming data for the {module} subsystem\n"
        "    result = {{}}\n"
        "    for key, value in data.items():\n"
        "        result[key] = value\n"
        "    return result\n\n"
    ),
    (
        "class {module_class}Config:\n"
        "    \"\"\"Configuration holder for the {module} subsystem.\"\"\"\n"
        "    enabled = True\n"
        "    debug = False\n"
        "    version = '1.0'\n\n"
    ),
    "# Performance note: {module} averages 12ms per request under load.\n",
    "# The {module} integration was added in sprint 47 per JIRA-2891.\n",
    (
        "# WARNING: Do not modify {module} without running the full\n"
        "# regression suite -- it touches 14 downstream services.\n"
    ),
]

# Approximate characters per token for filler estimation
_CHARS_PER_TOKEN = 4


def _generate_filler(target_tokens: int) -> str:
    """Generate realistic code comments, TODOs, and helper functions as filler text."""
    target_chars = target_tokens * _CHARS_PER_TOKEN
    parts: list[str] = []
    current_chars = 0

    while current_chars < target_chars:
        template = random.choice(_FILLER_TEMPLATES)
        module = random.choice(_FILLER_MODULES)
        module_class = module.replace("_", " ").title().replace(" ", "")
        chunk = template.format(module=module, module_class=module_class)
        parts.append(chunk)
        current_chars += len(chunk)

    return "".join(parts)


def create_context_retention_tasks() -> list[BenchmarkTask]:
    """Create needle-in-haystack context retention benchmark tasks.

    For each depth level, a random code fact is embedded within filler text.
    The model must find and report the specific value from the fact.
    """
    random.seed(42)
    tasks: list[BenchmarkTask] = []

    for depth in _DEPTH_LEVELS:
        # Pick a random fact template
        description, key, unit, gen_value = random.choice(_FACT_TEMPLATES)
        value = gen_value()
        value_str = str(value)

        # The needle: the fact statement embedded in the context
        needle = (
            f"# IMPORTANT CONFIG: The {description} ({key}) is set to "
            f"{value_str} {unit}.\n"
        )

        # Split filler before and after the needle
        # Place needle roughly in the middle, but with some randomness
        needle_position = random.uniform(0.3, 0.7)
        tokens_before = int(depth * needle_position)
        tokens_after = depth - tokens_before

        filler_before = _generate_filler(tokens_before)
        filler_after = _generate_filler(tokens_after)

        context_text = filler_before + needle + filler_after

        prompt = (
            f"In the provided context, what is the exact numeric value of the "
            f"{description} ({key})? Reply with just the number."
        )

        task = BenchmarkTask(
            id=f"context-retention-{depth}",
            dimension=BenchmarkDimension.CONTEXT_RETENTION,
            prompt=prompt,
            expected_answer=value_str,
            context_tokens=depth,
            context_text=context_text,
            setup_code="",
            metadata={"depth": depth, "key": key, "unit": unit},
        )
        tasks.append(task)

    return tasks
