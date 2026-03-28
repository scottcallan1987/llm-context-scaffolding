"""Adversarial test generator: actively try to break code.

Based on Agentic Verifier paper (Feb 2026): generates targeted
test inputs to expose behavioral discrepancies. +10-15% accuracy
improvement over standard testing.
"""

import logging
import uuid
from dataclasses import dataclass, field
from typing import Optional

import httpx

logger = logging.getLogger(__name__)


@dataclass
class AdversarialTest:
    """A generated adversarial test case."""
    id: str
    target_function: str
    test_description: str
    test_code: str
    category: str  # "edge_case", "boundary", "null_input", "type_error", "concurrency"
    found_bug: Optional[bool] = None


VALID_CATEGORIES = frozenset({
    "edge_case", "boundary", "null_input", "type_error", "concurrency",
})

ADVERSARIAL_PROMPT = """Generate adversarial test cases for this function. Try to BREAK it.

Function:
```
{code}
```

Generate {count} test cases targeting:
1. Edge cases (empty input, single element, huge input)
2. Boundary values (0, -1, MAX_INT, empty string)
3. Null/None inputs
4. Type mismatches
5. Unexpected but valid inputs

For each test, output:
- Description: what you're testing
- Category: edge_case, boundary, null_input, type_error
- Test code: a pytest function

Format each test as:
### Test N
Description: ...
Category: ...
```python
def test_adversarial_N():
    ...
```
"""


class AdversarialTestGenerator:
    """Generates adversarial tests to find bugs in code."""

    def __init__(
        self,
        ollama_host: str = "http://localhost:11434",
        model: str = "qwen3.5:4b",
        timeout: int = 60,
    ):
        self.ollama_host = ollama_host.rstrip("/")
        self.model = model
        self.timeout = timeout

    async def generate(
        self, code: str, function_name: str = "", count: int = 5
    ) -> list[AdversarialTest]:
        """Generate adversarial test cases for a code snippet."""
        prompt = ADVERSARIAL_PROMPT.format(code=code, count=count)

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(
                    f"{self.ollama_host}/api/generate",
                    json={"model": self.model, "prompt": prompt, "stream": False},
                )
                resp.raise_for_status()
                data = resp.json()

            response = data.get("response", "")
            return self._parse_tests(response, function_name)

        except Exception as e:
            logger.warning("Adversarial test generation failed: %s", e)
            return []

    def _parse_tests(self, text: str, function_name: str) -> list[AdversarialTest]:
        """Parse generated tests from model output."""
        tests: list[AdversarialTest] = []
        sections = text.split("### Test")

        for section in sections[1:]:  # Skip preamble
            lines = section.strip().split("\n")
            description = ""
            category = "edge_case"
            code_lines: list[str] = []
            in_code = False

            for line in lines:
                stripped = line.strip()
                if stripped.startswith("Description:"):
                    description = stripped.split(":", 1)[-1].strip()
                elif stripped.startswith("Category:"):
                    cat = stripped.split(":", 1)[-1].strip().lower()
                    if cat in VALID_CATEGORIES:
                        category = cat
                elif stripped.startswith("```python"):
                    in_code = True
                elif stripped == "```" and in_code:
                    in_code = False
                elif in_code:
                    code_lines.append(line)

            if code_lines:
                tests.append(AdversarialTest(
                    id=str(uuid.uuid4())[:8],
                    target_function=function_name,
                    test_description=description or f"Adversarial test for {function_name}",
                    test_code="\n".join(code_lines),
                    category=category,
                ))

        return tests
