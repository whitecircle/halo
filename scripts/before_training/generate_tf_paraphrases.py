"""Schema-constrained Nebius Token Factory paraphrases for hard-holdout-v1.

Reads ``NEBIUS_API_KEY`` from the environment. Never logs the key.
Outputs JSON consumed by ``prepare.py --hard-holdout-v1``.
Labels stay with prepare's oracle — this file only expands surface text.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from openai import OpenAI

MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
OUT_DEFAULT = Path(__file__).resolve().parent / "data" / "tf_paraphrases_v1.json"

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["train_requests", "holdout_requests", "calendar_templates"],
    "properties": {
        "train_requests": {
            "type": "array",
            "minItems": 12,
            "maxItems": 24,
            "items": {"type": "string", "minLength": 8, "maxLength": 120},
            "description": "Workout-slot request paraphrases for training rows.",
        },
        "holdout_requests": {
            "type": "array",
            "minItems": 6,
            "maxItems": 16,
            "items": {"type": "string", "minLength": 8, "maxLength": 120},
            "description": "Request paraphrases for locked holdout (disjoint wording OK).",
        },
        "calendar_templates": {
            "type": "array",
            "minItems": 3,
            "maxItems": 8,
            "items": {"type": "string", "minLength": 20, "maxLength": 220},
            "description": (
                "Calendar prose templates that MUST include the exact placeholders "
                "{early}, {late}, {before_status}, {after_status} and no other braces."
            ),
        },
    },
}

SYSTEM = (
    "You write short English paraphrases for a synthetic workout-scheduling coach. "
    "Return only JSON matching the schema. Do not invent times, availability, or answer letters."
)

USER = """Generate paraphrases for a coach that picks a workout slot from a calendar.

train_requests: at least 12 distinct one-line requests asking which workout time to take.
holdout_requests: at least 6 distinct one-line requests (different wording from train).
calendar_templates: at least 3 templates. Each template MUST contain exactly these
placeholders and no others: {early} {late} {before_status} {after_status}.
before_status/after_status will be the literals free or busy.
Example shape (do not copy verbatim):
"Before work at {early}: {before_status}. After work at {late}: {after_status}."

No markdown. No explanations outside the JSON object.
"""


def _validate(payload: dict) -> dict:
    for key in ("train_requests", "holdout_requests", "calendar_templates"):
        items = payload.get(key)
        if not isinstance(items, list) or not items:
            raise ValueError(f"missing or empty {key}")
        cleaned = []
        for item in items:
            if not isinstance(item, str):
                raise ValueError(f"{key} entry not a string")
            text = " ".join(item.split()).strip()
            if not text:
                raise ValueError(f"empty string in {key}")
            cleaned.append(text)
        payload[key] = cleaned

    required = ("{early}", "{late}", "{before_status}", "{after_status}")
    valid_templates = []
    for tmpl in payload["calendar_templates"]:
        if all(token in tmpl for token in required):
            # Reject templates with extra {placeholders}.
            extras = [
                part.split("}")[0]
                for part in tmpl.split("{")[1:]
                if part.split("}")[0] not in ("early", "late", "before_status", "after_status")
            ]
            if not extras:
                valid_templates.append(tmpl)
    if len(valid_templates) < 3:
        raise ValueError(f"need ≥3 valid calendar templates, got {len(valid_templates)}")
    payload["calendar_templates"] = valid_templates

    if len(payload["train_requests"]) < 3:
        raise ValueError("need ≥3 train_requests")
    if len(payload["holdout_requests"]) < 3:
        raise ValueError("need ≥3 holdout_requests")
    return payload


def main() -> int:
    key = os.environ.get("NEBIUS_API_KEY")
    if not key:
        sys.stderr.write("NEBIUS_API_KEY is not set\n")
        return 2

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_DEFAULT
    out.parent.mkdir(parents=True, exist_ok=True)

    client = OpenAI(base_url=BASE_URL, api_key=key)
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "hard_holdout_paraphrases",
                "strict": True,
                "schema": SCHEMA,
            },
        },
        temperature=0.7,
        max_tokens=2048,
    )
    raw = response.choices[0].message.content
    if not raw:
        raise RuntimeError("empty TF completion")
    payload = _validate(json.loads(raw))
    payload["meta"] = {
        "model": MODEL,
        "base_url": BASE_URL,
        "purpose": "hard-holdout-v1 surface paraphrases; labels from prepare.py oracle",
        "n_train_requests": len(payload["train_requests"]),
        "n_holdout_requests": len(payload["holdout_requests"]),
        "n_calendar_templates": len(payload["calendar_templates"]),
    }
    out.write_text(json.dumps(payload, indent=2) + "\n")
    sys.stdout.write(json.dumps(payload["meta"], indent=2) + "\n")
    sys.stdout.write(f"wrote {out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
