"""Fix iterations benchmark: find and fix injected bugs in code."""

from __future__ import annotations

import random

from src.benchmark.suite import (
    BenchmarkDimension,
    BenchmarkTask,
)


_OFF_BY_ONE_CODE = '''\
def find_max_subarray_sum(arr: list[int]) -> int:
    """Find the maximum sum of any contiguous subarray."""
    if not arr:
        return 0

    max_sum = arr[0]
    current_sum = arr[0]

    for i in range(0, len(arr)):  # BUG: should start at 1
        current_sum = max(arr[i], current_sum + arr[i])
        max_sum = max(max_sum, current_sum)

    return max_sum
'''

_NULL_CHECK_CODE = '''\
class UserProfile:
    def __init__(self, name: str, email: str | None = None, preferences: dict | None = None):
        self.name = name
        self.email = email
        self.preferences = preferences

    def get_notification_email(self) -> str:
        """Return the notification email from preferences, falling back to main email."""
        pref_email = self.preferences.get("notification_email")  # BUG: preferences could be None
        if pref_email:
            return pref_email
        return self.email or "no-email@example.com"

    def get_theme(self) -> str:
        """Return the user's preferred theme."""
        return self.preferences.get("theme", "light")  # BUG: preferences could be None
'''

_WRONG_COMPARISON_CODE = '''\
def binary_search(sorted_list: list[int], target: int) -> int:
    """Return the index of target in sorted_list, or -1 if not found."""
    left = 0
    right = len(sorted_list) - 1

    while left < right:  # BUG: should be left <= right
        mid = (left + right) // 2
        if sorted_list[mid] == target:
            return mid
        elif sorted_list[mid] < target:
            left = mid + 1
        else:
            right = mid - 1

    return -1
'''

_WRONG_RETURN_CODE = '''\
def parse_csv_row(line: str, delimiter: str = ",") -> list[str]:
    """Parse a CSV row, handling quoted fields properly."""
    fields = []
    current = []
    in_quotes = False

    for char in line:
        if char == '"':
            in_quotes = not in_quotes
        elif char == delimiter and not in_quotes:
            fields.append("".join(current))
            current = []
        else:
            current.append(char)

    # BUG: forgot to append the last field
    return fields
'''


def create_fix_tasks() -> list[BenchmarkTask]:
    """Create bug-fixing benchmark tasks with injected bugs."""
    random.seed(42)
    tasks: list[BenchmarkTask] = []

    tasks.append(BenchmarkTask(
        id="fix-off-by-one",
        dimension=BenchmarkDimension.FIX_ITERATIONS,
        prompt=(
            "The following function has a bug. Find and fix the bug. "
            "Explain what the bug is and provide the corrected code."
        ),
        expected_answer="range(1,",
        context_tokens=len(_OFF_BY_ONE_CODE) // 4,
        context_text=_OFF_BY_ONE_CODE,
        setup_code="",
        metadata={"bug": "off-by-one", "location": "range start index"},
    ))

    tasks.append(BenchmarkTask(
        id="fix-null-check",
        dimension=BenchmarkDimension.FIX_ITERATIONS,
        prompt=(
            "The following class has a bug that causes an AttributeError in certain cases. "
            "Find and fix the bug. Explain what the bug is and provide the corrected code."
        ),
        expected_answer="None",
        context_tokens=len(_NULL_CHECK_CODE) // 4,
        context_text=_NULL_CHECK_CODE,
        setup_code="",
        metadata={"bug": "missing-null-check", "location": "preferences access"},
    ))

    tasks.append(BenchmarkTask(
        id="fix-wrong-comparison",
        dimension=BenchmarkDimension.FIX_ITERATIONS,
        prompt=(
            "The following binary search function has a bug that causes it to miss "
            "certain elements. Find and fix the bug. Explain what the bug is and "
            "provide the corrected code."
        ),
        expected_answer="<=",
        context_tokens=len(_WRONG_COMPARISON_CODE) // 4,
        context_text=_WRONG_COMPARISON_CODE,
        setup_code="",
        metadata={"bug": "wrong-comparison", "location": "while loop condition"},
    ))

    tasks.append(BenchmarkTask(
        id="fix-missing-return",
        dimension=BenchmarkDimension.FIX_ITERATIONS,
        prompt=(
            "The following CSV parser function has a bug that causes it to lose data. "
            "Find and fix the bug. Explain what the bug is and provide the corrected code."
        ),
        expected_answer="append",
        context_tokens=len(_WRONG_RETURN_CODE) // 4,
        context_text=_WRONG_RETURN_CODE,
        setup_code="",
        metadata={"bug": "missing-last-element", "location": "return statement"},
    ))

    return tasks
