"""Letter-choice grade for a calendar case: preferred, feasible, or neither."""

from __future__ import annotations

import re
from typing import Any

_ANSWER_RE = re.compile(r"\s*([ABC])\.?\s*", re.IGNORECASE)


def parse_choice(text: str | None) -> str | None:
    if text is None:
        return None
    m = _ANSWER_RE.fullmatch(text)
    return m.group(1).upper() if m else None


def lora_score(case: dict[str, Any], answer: str | None) -> float:
    """Per-case LoRA eval score: preferred=1, feasible-only=0.5, else 0."""
    if answer is None:
        return 0.0
    if answer == case["expected"]:
        return 1.0
    if answer in case["feasible"]:
        return 0.5
    return 0.0


def grade_prediction(case: dict[str, Any], raw_answer: str) -> dict[str, Any]:
    answer = parse_choice(raw_answer)
    return {
        "id": case["id"],
        "user": case.get("user"),
        "slice": case.get("slice"),
        "expected": case.get("expected"),
        "answer": answer if answer is not None else raw_answer.strip(),
        "raw": raw_answer.strip(),
        "lora_score": lora_score(case, answer),
        "preferred": int(answer == case["expected"]),
        "feasible": int(bool(answer) and answer in case["feasible"]),
        "invalid": int(answer is None),
    }
