"""Architectural reasoning benchmark: identify design patterns and their rationale."""

from __future__ import annotations

import random

from src.benchmark.suite import (
    BenchmarkDimension,
    BenchmarkTask,
)


_FACTORY_CODE = '''\
class PaymentProcessor:
    """Base class for payment processors."""
    def process(self, amount: float) -> bool:
        raise NotImplementedError

class StripeProcessor(PaymentProcessor):
    def process(self, amount: float) -> bool:
        # Stripe-specific logic
        return True

class PayPalProcessor(PaymentProcessor):
    def process(self, amount: float) -> bool:
        # PayPal-specific logic
        return True

class PaymentProcessorFactory:
    _registry: dict[str, type[PaymentProcessor]] = {
        "stripe": StripeProcessor,
        "paypal": PayPalProcessor,
    }

    @classmethod
    def create(cls, provider: str) -> PaymentProcessor:
        processor_cls = cls._registry.get(provider)
        if processor_cls is None:
            raise ValueError(f"Unknown provider: {provider}")
        return processor_cls()

    @classmethod
    def register(cls, name: str, processor_cls: type[PaymentProcessor]) -> None:
        cls._registry[name] = processor_cls
'''

_OBSERVER_CODE = '''\
from typing import Callable

class EventBus:
    def __init__(self):
        self._listeners: dict[str, list[Callable]] = {}

    def subscribe(self, event_type: str, callback: Callable) -> None:
        self._listeners.setdefault(event_type, []).append(callback)

    def unsubscribe(self, event_type: str, callback: Callable) -> None:
        if event_type in self._listeners:
            self._listeners[event_type].remove(callback)

    def publish(self, event_type: str, data: dict) -> None:
        for callback in self._listeners.get(event_type, []):
            callback(data)

class OrderService:
    def __init__(self, event_bus: EventBus):
        self.event_bus = event_bus

    def place_order(self, order: dict) -> None:
        # ... process order ...
        self.event_bus.publish("order.placed", order)
        self.event_bus.publish("order.needs_fulfillment", order)
'''

_MIDDLEWARE_CODE = '''\
from typing import Callable, Any

class Middleware:
    def __call__(self, request: dict, next_handler: Callable) -> Any:
        raise NotImplementedError

class AuthMiddleware(Middleware):
    def __call__(self, request: dict, next_handler: Callable) -> Any:
        if "auth_token" not in request:
            return {"error": "Unauthorized", "status": 401}
        return next_handler(request)

class LoggingMiddleware(Middleware):
    def __call__(self, request: dict, next_handler: Callable) -> Any:
        print(f"Request: {request}")
        response = next_handler(request)
        print(f"Response: {response}")
        return response

class RateLimitMiddleware(Middleware):
    def __init__(self, max_requests: int = 100):
        self.max_requests = max_requests
        self.request_count = 0

    def __call__(self, request: dict, next_handler: Callable) -> Any:
        self.request_count += 1
        if self.request_count > self.max_requests:
            return {"error": "Rate limited", "status": 429}
        return next_handler(request)

class Pipeline:
    def __init__(self, handler: Callable):
        self._handler = handler
        self._middlewares: list[Middleware] = []

    def add(self, middleware: Middleware) -> "Pipeline":
        self._middlewares.append(middleware)
        return self

    def execute(self, request: dict) -> Any:
        def build_chain(index: int) -> Callable:
            if index >= len(self._middlewares):
                return self._handler
            mw = self._middlewares[index]
            return lambda req: mw(req, build_chain(index + 1))
        return build_chain(0)(request)
'''

_REPOSITORY_CODE = '''\
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

T = TypeVar("T")

class Repository(ABC, Generic[T]):
    @abstractmethod
    def find_by_id(self, entity_id: str) -> T | None:
        ...

    @abstractmethod
    def find_all(self) -> list[T]:
        ...

    @abstractmethod
    def save(self, entity: T) -> None:
        ...

    @abstractmethod
    def delete(self, entity_id: str) -> bool:
        ...

class InMemoryUserRepository(Repository):
    def __init__(self):
        self._store: dict[str, dict] = {}

    def find_by_id(self, entity_id: str) -> dict | None:
        return self._store.get(entity_id)

    def find_all(self) -> list[dict]:
        return list(self._store.values())

    def save(self, entity: dict) -> None:
        self._store[entity["id"]] = entity

    def delete(self, entity_id: str) -> bool:
        return self._store.pop(entity_id, None) is not None

class UserService:
    def __init__(self, repo: Repository):
        self.repo = repo

    def get_user(self, user_id: str) -> dict | None:
        return self.repo.find_by_id(user_id)

    def list_users(self) -> list[dict]:
        return self.repo.find_all()
'''


def create_architecture_tasks() -> list[BenchmarkTask]:
    """Create architectural reasoning benchmark tasks."""
    random.seed(42)
    tasks: list[BenchmarkTask] = []

    tasks.append(BenchmarkTask(
        id="arch-factory-pattern",
        dimension=BenchmarkDimension.ARCHITECTURAL_REASONING,
        prompt=(
            "Analyze the following code. What design pattern is being used? "
            "Explain why this code is structured this way and what benefits it provides."
        ),
        expected_answer="factory",
        context_tokens=len(_FACTORY_CODE) // 4,
        context_text=_FACTORY_CODE,
        setup_code="",
        metadata={"pattern": "factory"},
    ))

    tasks.append(BenchmarkTask(
        id="arch-observer-pattern",
        dimension=BenchmarkDimension.ARCHITECTURAL_REASONING,
        prompt=(
            "Analyze the following code. What design pattern is being used? "
            "Explain why this code is structured this way and what benefits it provides."
        ),
        expected_answer="observer",
        context_tokens=len(_OBSERVER_CODE) // 4,
        context_text=_OBSERVER_CODE,
        setup_code="",
        metadata={"pattern": "observer"},
    ))

    tasks.append(BenchmarkTask(
        id="arch-middleware-chain",
        dimension=BenchmarkDimension.ARCHITECTURAL_REASONING,
        prompt=(
            "Analyze the following code. What design pattern is being used? "
            "Explain why this code is structured this way and what benefits it provides."
        ),
        expected_answer="middleware",
        context_tokens=len(_MIDDLEWARE_CODE) // 4,
        context_text=_MIDDLEWARE_CODE,
        setup_code="",
        metadata={"pattern": "middleware_chain"},
    ))

    tasks.append(BenchmarkTask(
        id="arch-repository-pattern",
        dimension=BenchmarkDimension.ARCHITECTURAL_REASONING,
        prompt=(
            "Analyze the following code. What design pattern is being used? "
            "Explain why this code is structured this way and what benefits it provides."
        ),
        expected_answer="repository",
        context_tokens=len(_REPOSITORY_CODE) // 4,
        context_text=_REPOSITORY_CODE,
        setup_code="",
        metadata={"pattern": "repository"},
    ))

    return tasks
