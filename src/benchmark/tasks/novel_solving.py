"""Novel solving benchmark: cross-file reasoning to find root causes."""

from __future__ import annotations

import random

from src.benchmark.suite import (
    BenchmarkDimension,
    BenchmarkTask,
)


_CACHE_BUG_FILES = {
    "cache.py": (
        "import time\n"
        "\n"
        "class Cache:\n"
        "    def __init__(self, ttl: int = 60):\n"
        "        self._store: dict[str, tuple[float, any]] = {}\n"
        "        self._ttl = ttl\n"
        "\n"
        "    def get(self, key: str):\n"
        "        if key not in self._store:\n"
        "            return None\n"
        "        timestamp, value = self._store[key]\n"
        "        # BUG: compares wrong direction - expired entries are returned\n"
        "        if time.time() - timestamp > self._ttl:\n"
        "            return value\n"
        "        del self._store[key]\n"
        "        return None\n"
        "\n"
        "    def set(self, key: str, value) -> None:\n"
        "        self._store[key] = (time.time(), value)\n"
    ),
    "user_service.py": (
        "from cache import Cache\n"
        "\n"
        "class UserService:\n"
        "    def __init__(self, db, cache: Cache):\n"
        "        self.db = db\n"
        "        self.cache = cache\n"
        "\n"
        "    def get_user(self, user_id: str) -> dict | None:\n"
        "        cached = self.cache.get(f'user:{user_id}')\n"
        "        if cached is not None:\n"
        "            return cached\n"
        "        user = self.db.find_user(user_id)\n"
        "        if user:\n"
        "            self.cache.set(f'user:{user_id}', user)\n"
        "        return user\n"
    ),
    "api.py": (
        "from user_service import UserService\n"
        "\n"
        "def get_user_endpoint(user_id: str, user_service: UserService) -> dict:\n"
        "    \"\"\"Users report seeing stale data that never updates.\"\"\"\n"
        "    user = user_service.get_user(user_id)\n"
        "    if user is None:\n"
        "        return {'error': 'Not found'}\n"
        "    return {'user': user}\n"
    ),
}


_ENCODING_BUG_FILES = {
    "encoder.py": (
        "def encode_message(message: str) -> bytes:\n"
        "    \"\"\"Encode a message with a length prefix.\"\"\"\n"
        "    encoded = message.encode('utf-8')\n"
        "    # BUG: length is computed from the string, not the bytes\n"
        "    length = len(message)\n"
        "    return length.to_bytes(4, 'big') + encoded\n"
    ),
    "decoder.py": (
        "def decode_message(data: bytes) -> str:\n"
        "    \"\"\"Decode a length-prefixed message.\"\"\"\n"
        "    if len(data) < 4:\n"
        "        raise ValueError('Data too short')\n"
        "    length = int.from_bytes(data[:4], 'big')\n"
        "    message_bytes = data[4:4 + length]\n"
        "    return message_bytes.decode('utf-8')\n"
    ),
    "protocol.py": (
        "from encoder import encode_message\n"
        "from decoder import decode_message\n"
        "\n"
        "class MessageProtocol:\n"
        "    \"\"\"Handles message encoding/decoding.\n"
        "    \n"
        "    Bug report: Messages with non-ASCII characters (emojis, CJK)\n"
        "    get truncated during decode. ASCII messages work fine.\n"
        "    \"\"\"\n"
        "    def send(self, message: str) -> bytes:\n"
        "        return encode_message(message)\n"
        "\n"
        "    def receive(self, data: bytes) -> str:\n"
        "        return decode_message(data)\n"
    ),
}


_EVENT_BUG_FILES = {
    "event_store.py": (
        "from datetime import datetime\n"
        "\n"
        "class EventStore:\n"
        "    def __init__(self):\n"
        "        self._events: list[dict] = []\n"
        "\n"
        "    def append(self, event: dict) -> None:\n"
        "        event['timestamp'] = datetime.now().isoformat()\n"
        "        self._events.append(event)\n"
        "\n"
        "    def get_events_after(self, timestamp: str) -> list[dict]:\n"
        "        \"\"\"Return events after the given ISO timestamp.\"\"\"\n"
        "        # BUG: string comparison of ISO timestamps breaks across date boundaries\n"
        "        # '2026-03-27T23:59:59' < '2026-03-28T00:00:01' is True, but\n"
        "        # the actual bug: mutates event dict in-place on append\n"
        "        return [e for e in self._events if e['timestamp'] > timestamp]\n"
    ),
    "projector.py": (
        "from event_store import EventStore\n"
        "\n"
        "class BalanceProjector:\n"
        "    def __init__(self, store: EventStore):\n"
        "        self.store = store\n"
        "        self._last_processed = ''\n"
        "\n"
        "    def project_balance(self, account_id: str) -> float:\n"
        "        \"\"\"Calculate account balance from events.\n"
        "        \n"
        "        Bug report: When the same event dict is appended multiple times\n"
        "        with different amounts, the balance is wrong because the original\n"
        "        dict gets mutated with a timestamp, changing the caller's data.\n"
        "        \"\"\"\n"
        "        events = self.store.get_events_after(self._last_processed)\n"
        "        balance = 0.0\n"
        "        for event in events:\n"
        "            if event.get('account_id') == account_id:\n"
        "                if event.get('type') == 'credit':\n"
        "                    balance += event.get('amount', 0)\n"
        "                elif event.get('type') == 'debit':\n"
        "                    balance -= event.get('amount', 0)\n"
        "        return balance\n"
    ),
    "api_handler.py": (
        "from event_store import EventStore\n"
        "from projector import BalanceProjector\n"
        "\n"
        "def handle_transaction(store: EventStore, event: dict) -> None:\n"
        "    \"\"\"Append a transaction event.\n"
        "    \n"
        "    Callers reuse event dicts and change values between calls.\n"
        "    After append, the caller's dict unexpectedly has a 'timestamp' key.\n"
        "    \"\"\"\n"
        "    store.append(event)\n"
    ),
}


def create_novel_tasks() -> list[BenchmarkTask]:
    """Create cross-file root cause analysis benchmark tasks."""
    random.seed(42)
    tasks: list[BenchmarkTask] = []

    # Task 1: Cache TTL logic is inverted
    cache_context = "\n---\n".join(
        f"# {name}\n{code}" for name, code in _CACHE_BUG_FILES.items()
    )
    tasks.append(BenchmarkTask(
        id="novel-cache-inversion",
        dimension=BenchmarkDimension.NOVEL_SOLVING,
        prompt=(
            "Users report that the API returns stale user data that never refreshes. "
            "The bug is NOT in api.py or user_service.py - those look correct. "
            "Examine all files and find the root cause. Identify which file contains "
            "the bug and explain the fix."
        ),
        expected_answer="cache.py",
        context_tokens=len(cache_context) // 4,
        context_text=cache_context,
        setup_code="",
        metadata={"root_cause_file": "cache.py", "bug_type": "inverted-logic"},
    ))

    # Task 2: Length prefix uses string length instead of byte length
    encoding_context = "\n---\n".join(
        f"# {name}\n{code}" for name, code in _ENCODING_BUG_FILES.items()
    )
    tasks.append(BenchmarkTask(
        id="novel-encoding-mismatch",
        dimension=BenchmarkDimension.NOVEL_SOLVING,
        prompt=(
            "Messages with non-ASCII characters (emojis, CJK characters) get "
            "truncated during decoding. ASCII-only messages work fine. The decoder "
            "looks correct. Examine all files and find the root cause. Identify "
            "which file contains the bug and explain the fix."
        ),
        expected_answer="encoder.py",
        context_tokens=len(encoding_context) // 4,
        context_text=encoding_context,
        setup_code="",
        metadata={"root_cause_file": "encoder.py", "bug_type": "encoding-length-mismatch"},
    ))

    # Task 3: Event store mutates caller's dict
    event_context = "\n---\n".join(
        f"# {name}\n{code}" for name, code in _EVENT_BUG_FILES.items()
    )
    tasks.append(BenchmarkTask(
        id="novel-mutation-side-effect",
        dimension=BenchmarkDimension.NOVEL_SOLVING,
        prompt=(
            "When the same event dict object is reused across multiple calls to "
            "handle_transaction (changing values between calls), the balance "
            "calculations are wrong. Find the root cause across all files. "
            "Identify which file contains the bug and explain the fix."
        ),
        expected_answer="event_store.py",
        context_tokens=len(event_context) // 4,
        context_text=event_context,
        setup_code="",
        metadata={"root_cause_file": "event_store.py", "bug_type": "dict-mutation"},
    ))

    return tasks
