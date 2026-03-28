"""Multifile coherence benchmark: test multi-file refactoring awareness."""

from __future__ import annotations

import random

from src.benchmark.suite import (
    BenchmarkDimension,
    BenchmarkTask,
)


def _make_three_file_project() -> tuple[str, str, str]:
    """3-file project: utils.py, service.py, main.py with cross-references."""
    utils = (
        "# utils.py\n"
        "def calculate_total(items: list[float]) -> float:\n"
        "    \"\"\"Sum all items and return the total.\"\"\"\n"
        "    return sum(items)\n"
        "\n"
        "def format_currency(amount: float) -> str:\n"
        "    \"\"\"Format amount as USD string.\"\"\"\n"
        "    return f'${amount:.2f}'\n"
    )
    service = (
        "# service.py\n"
        "from utils import calculate_total, format_currency\n"
        "\n"
        "class OrderService:\n"
        "    def get_order_total(self, order_items: list[float]) -> str:\n"
        "        total = calculate_total(order_items)\n"
        "        return format_currency(total)\n"
        "\n"
        "    def get_raw_total(self, order_items: list[float]) -> float:\n"
        "        return calculate_total(order_items)\n"
    )
    main = (
        "# main.py\n"
        "from service import OrderService\n"
        "from utils import calculate_total\n"
        "\n"
        "def main():\n"
        "    svc = OrderService()\n"
        "    items = [10.0, 20.0, 30.0]\n"
        "    print(svc.get_order_total(items))\n"
        "    print(calculate_total(items))\n"
    )
    return utils, service, main


def _make_five_file_project() -> tuple[str, str, str, str, str]:
    """5-file project: models, repository, service, api, tests."""
    models = (
        "# models.py\n"
        "class User:\n"
        "    def __init__(self, user_id: int, name: str):\n"
        "        self.user_id = user_id\n"
        "        self.name = name\n"
        "\n"
        "    def get_display_name(self) -> str:\n"
        "        return self.name.title()\n"
    )
    repository = (
        "# repository.py\n"
        "from models import User\n"
        "\n"
        "class UserRepository:\n"
        "    def __init__(self):\n"
        "        self._users: dict[int, User] = {}\n"
        "\n"
        "    def find_by_id(self, user_id: int) -> User | None:\n"
        "        return self._users.get(user_id)\n"
        "\n"
        "    def save(self, user: User) -> None:\n"
        "        self._users[user.user_id] = user\n"
    )
    service = (
        "# service.py\n"
        "from repository import UserRepository\n"
        "from models import User\n"
        "\n"
        "class UserService:\n"
        "    def __init__(self, repo: UserRepository):\n"
        "        self.repo = repo\n"
        "\n"
        "    def get_user_display(self, user_id: int) -> str:\n"
        "        user = self.repo.find_by_id(user_id)\n"
        "        if user is None:\n"
        "            return 'Unknown'\n"
        "        return user.get_display_name()\n"
    )
    api = (
        "# api.py\n"
        "from service import UserService\n"
        "from repository import UserRepository\n"
        "\n"
        "def create_app():\n"
        "    repo = UserRepository()\n"
        "    svc = UserService(repo)\n"
        "    return svc\n"
    )
    tests = (
        "# test_users.py\n"
        "from models import User\n"
        "from repository import UserRepository\n"
        "from service import UserService\n"
        "\n"
        "def test_get_user_display():\n"
        "    repo = UserRepository()\n"
        "    user = User(1, 'alice')\n"
        "    repo.save(user)\n"
        "    svc = UserService(repo)\n"
        "    assert svc.get_user_display(1) == 'Alice'\n"
        "\n"
        "def test_find_by_id():\n"
        "    repo = UserRepository()\n"
        "    user = User(1, 'bob')\n"
        "    repo.save(user)\n"
        "    found = repo.find_by_id(1)\n"
        "    assert found.get_display_name() == 'Bob'\n"
    )
    return models, repository, service, api, tests


def _make_class_method_project() -> tuple[str, str, str]:
    """3-file project with class methods that call each other."""
    base = (
        "# base_processor.py\n"
        "class BaseProcessor:\n"
        "    def validate_input(self, data: dict) -> bool:\n"
        "        \"\"\"Check that data has required keys.\"\"\"\n"
        "        return 'name' in data and 'value' in data\n"
        "\n"
        "    def transform_value(self, value: str) -> str:\n"
        "        \"\"\"Normalize the value string.\"\"\"\n"
        "        return value.strip().lower()\n"
    )
    child = (
        "# data_processor.py\n"
        "from base_processor import BaseProcessor\n"
        "\n"
        "class DataProcessor(BaseProcessor):\n"
        "    def process(self, data: dict) -> dict | None:\n"
        "        if not self.validate_input(data):\n"
        "            return None\n"
        "        cleaned = self.transform_value(data['value'])\n"
        "        return {'name': data['name'], 'value': cleaned}\n"
    )
    runner = (
        "# runner.py\n"
        "from data_processor import DataProcessor\n"
        "\n"
        "def run_pipeline(records: list[dict]) -> list[dict]:\n"
        "    proc = DataProcessor()\n"
        "    results = []\n"
        "    for record in records:\n"
        "        if proc.validate_input(record):\n"
        "            result = proc.process(record)\n"
        "            if result:\n"
        "                results.append(result)\n"
        "    return results\n"
    )
    return base, child, runner


def create_multifile_tasks() -> list[BenchmarkTask]:
    """Create multi-file refactoring coherence benchmark tasks."""
    random.seed(42)
    tasks: list[BenchmarkTask] = []

    # Task 1: 3-file rename function
    utils, service, main = _make_three_file_project()
    context = f"{utils}\n---\n{service}\n---\n{main}"
    tasks.append(BenchmarkTask(
        id="multifile-rename-3files",
        dimension=BenchmarkDimension.MULTIFILE_COHERENCE,
        prompt=(
            "Rename the function 'calculate_total' to 'compute_sum' across this project. "
            "List every file that must be updated and show the changes needed in each file."
        ),
        expected_answer="utils.py, service.py, main.py",
        context_tokens=len(context) // 4,
        context_text=context,
        setup_code="",
        metadata={"file_count": 3, "function": "calculate_total", "new_name": "compute_sum"},
    ))

    # Task 2: 5-file rename method
    models, repo, svc, api, tests = _make_five_file_project()
    context_5 = f"{models}\n---\n{repo}\n---\n{svc}\n---\n{api}\n---\n{tests}"
    tasks.append(BenchmarkTask(
        id="multifile-rename-5files",
        dimension=BenchmarkDimension.MULTIFILE_COHERENCE,
        prompt=(
            "Rename the method 'find_by_id' to 'get_by_id' in the UserRepository class "
            "and update all callers. List every file that must be updated."
        ),
        expected_answer="repository.py, service.py, test_users.py",
        context_tokens=len(context_5) // 4,
        context_text=context_5,
        setup_code="",
        metadata={"file_count": 5, "method": "find_by_id", "new_name": "get_by_id"},
    ))

    # Task 3: class method rename with inheritance
    base, child, runner = _make_class_method_project()
    context_cls = f"{base}\n---\n{child}\n---\n{runner}"
    tasks.append(BenchmarkTask(
        id="multifile-rename-classmethod",
        dimension=BenchmarkDimension.MULTIFILE_COHERENCE,
        prompt=(
            "Rename the method 'validate_input' to 'check_input' in BaseProcessor "
            "and update all subclasses and callers. List every file that must be updated."
        ),
        expected_answer="base_processor.py, data_processor.py, runner.py",
        context_tokens=len(context_cls) // 4,
        context_text=context_cls,
        setup_code="",
        metadata={"file_count": 3, "method": "validate_input", "new_name": "check_input"},
    ))

    # Task 4: rename with class method in 5-file project
    tasks.append(BenchmarkTask(
        id="multifile-rename-display-method",
        dimension=BenchmarkDimension.MULTIFILE_COHERENCE,
        prompt=(
            "Rename the method 'get_display_name' to 'display_name' on the User class "
            "and update all files that call it. List every file that must be updated."
        ),
        expected_answer="models.py, service.py, test_users.py",
        context_tokens=len(context_5) // 4,
        context_text=context_5,
        setup_code="",
        metadata={"file_count": 5, "method": "get_display_name", "new_name": "display_name"},
    ))

    return tasks
