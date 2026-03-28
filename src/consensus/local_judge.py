"""Fast local judge: pre-screen code before sending to expensive trio.

Based on ICSE 2026 SLM-as-Judge paper: fine-tuned 0.5B-3B model
achieves near-GPT-4 code correctness judgment.

Runs on ~0.3GB VRAM. Catches obvious issues locally.
Fails open: if judge is uncertain or unavailable, passes to trio.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import httpx

logger = logging.getLogger(__name__)


@dataclass
class JudgmentResult:
    """Result of a local code judgment."""
    passed: bool
    confidence: float  # 0.0 to 1.0
    issues: list[str] = field(default_factory=list)
    reasoning: str = ""
    model_used: str = ""
    tokens_used: int = 0

    @property
    def should_escalate(self) -> bool:
        """Whether to escalate to the trio ensemble."""
        return not self.passed or self.confidence < 0.7


JUDGE_PROMPT = """Review this code for correctness. Be concise.

Code:
```
{code}
```

Context: {context}

Respond with:
PASS or FAIL
Confidence: 0.0-1.0
Issues: (list any problems, or "none")
"""


class LocalJudge:
    """Pre-screens code using a small local model before trio review."""

    def __init__(
        self,
        ollama_host: str = "http://localhost:11434",
        model: str = "qwen3.5:4b",
        confidence_threshold: float = 0.7,
        timeout: int = 30,
    ):
        self.ollama_host = ollama_host.rstrip("/")
        self.model = model
        self.confidence_threshold = confidence_threshold
        self.timeout = timeout

    async def judge(self, code: str, context: str = "") -> JudgmentResult:
        """Judge code correctness. Fails open on errors."""
        prompt = JUDGE_PROMPT.format(code=code, context=context)

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(
                    f"{self.ollama_host}/api/generate",
                    json={"model": self.model, "prompt": prompt, "stream": False},
                )
                resp.raise_for_status()
                data = resp.json()

            response_text = data.get("response", "")
            tokens = data.get("eval_count", 0)
            return self._parse_response(response_text, tokens)

        except Exception as e:
            logger.warning("Local judge failed (failing open): %s", e)
            return JudgmentResult(
                passed=True,  # Fail open
                confidence=0.0,
                reasoning=f"Judge unavailable: {e}",
                model_used=self.model,
            )

    def _parse_response(self, text: str, tokens: int) -> JudgmentResult:
        """Parse the judge model's response."""
        text_lower = text.lower()

        passed = "pass" in text_lower and "fail" not in text_lower

        # Extract confidence
        confidence = 0.5
        for line in text.split("\n"):
            if "confidence" in line.lower():
                try:
                    # Find any float in the line
                    parts = line.replace(":", " ").split()
                    for part in parts:
                        try:
                            val = float(part)
                            if 0 <= val <= 1:
                                confidence = val
                                break
                        except ValueError:
                            continue
                except Exception:
                    pass

        # Extract issues
        issues = []
        in_issues = False
        for line in text.split("\n"):
            if "issue" in line.lower():
                in_issues = True
                content = line.split(":", 1)[-1].strip()
                if content and content.lower() != "none":
                    issues.append(content)
            elif in_issues and line.strip().startswith("-"):
                issues.append(line.strip().lstrip("- "))

        return JudgmentResult(
            passed=passed,
            confidence=confidence,
            issues=issues,
            reasoning=text[:500],
            model_used=self.model,
            tokens_used=tokens,
        )
