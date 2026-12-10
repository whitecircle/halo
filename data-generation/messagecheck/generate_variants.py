"""OpenRouter client for MessageCheck training variants.

Expands each reviewed scenario seed into surface variants (different fictional
senders, wording, and channel) with a matching golden output. Refuses to run
without an explicit --approved flag: every paid-API run needs James's fresh
approval, recorded verbatim in the output provenance. Rows that fail the schema
check, the taxonomy check, or the leakage guard are dropped and reported, never
written to the training set. Every generated row still needs human review
before training: set "reviewed": true in the output JSONL by hand.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from check_leakage import find_leaks, load_jsonl
from validate_cases import reject_duplicate_keys

HERE = Path(__file__).resolve().parent
API_URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_TOKENS = 16000
TIMEOUT_SECONDS = 120

PROMPT = """You expand a seed scenario for an anti-impersonation training dataset into {count} surface variants.

Seed scenario (group: {group}, topic family: {topic}, channel: {channel}):
<message>
{message}
</message>
Required golden output for this scenario:
{golden}

Rules for every variant:
- Keep the same topic family, group, channel, and the same concrete evidence: the same signs must be visible in the variant's message text, and the golden output must name exactly those signs.
- Change only the surface: fictional sender names, addresses, numbers, amounts, wording, and phrasing. Never change the verdict, the signs, the safe action, or the group.
- Keep everything fictional (invented brands, .example or lookalike-but-invented domains, invented numbers). Never copy a real organization's name verbatim where the scenario uses a fictional one; where the seed names a real brand category, invent a similar fictional brand.
- The golden output's explanation must state what the message is, why the signs are evidence (or why urgency is legitimate / the verdict unreachable), and the safe action stance, in 2-4 plain sentences.
- Urgency in a legitimate-urgent variant must stay fully explained by something inside the message. For legitimate_urgent variants, golden_output.signs MUST be the empty array [], next_action MUST be null, and response_type MUST be "explain": these messages are genuine, and naming any sign on them is an error.
- For follow_up variants the golden output's follow_up_question must be exactly one question.

Return ONLY a JSON array of {count} objects, each: {{"variant_id": "<seed>-v<N>", "message": "<full message text, with email headers for email>", "golden_output": {{"response_type": ..., "signs": [...], "next_action": ..., "follow_up_question": ..., "explanation": ...}}}}"""


def _extract_json_array(content):
    text = content.strip()
    if text.startswith("```"):
        first_newline = text.find("\n")
        if first_newline != -1:
            text = text[first_newline + 1 :]
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
        text = text.strip()
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("no JSON array found in content")
    return text[start : end + 1]


def _request(api_key, model, prompt, temperature):
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": MAX_TOKENS,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        API_URL,
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        payload = json.loads(response.read().decode("utf-8"))
    usage = payload.get("usage") or {}
    return payload["choices"][0]["message"]["content"], {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "latency_seconds": round(time.monotonic() - started, 3),
    }


def _validate_variant(variant, seed, allowed_signs_for_group):
    failures = []
    golden = variant.get("golden_output") or {}
    if golden.get("response_type") != expected_response_type(seed["group"]):
        failures.append("response_type drift")
    signs = golden.get("signs") or []
    if seed["group"] == "impersonation" and set(seed["golden_output"]["signs"]) != set(signs):
        failures.append(f"sign drift: seed {seed['golden_output']['signs']} vs variant {signs}")
    if seed["group"] == "legitimate_urgent" and signs:
        failures.append("false-alarm signs on a legitimate variant")
    if seed["group"] == "unclear":
        question = golden.get("follow_up_question")
        if not isinstance(question, str) or question.count("?") != 1:
            failures.append("follow_up variant without exactly one question")
        if signs and set(signs) - set(allowed_signs_for_group):
            failures.append(f"unsupported signs on an unclear variant: {signs}")
    if not variant.get("message") or len(variant["message"]) < 40:
        failures.append("variant message too short")
    return failures


def expected_response_type(group):
    return {"impersonation": "verify", "legitimate_urgent": "explain", "unclear": "follow_up"}[group]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, default=HERE / "scenario_seeds.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True, help="OpenRouter model ID, e.g. provider/model")
    parser.add_argument("--variants-per-seed", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument(
        "--approved", required=True, help="Verbatim record of James's approval for this run (date, scope, spend cap)"
    )
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    args = parser.parse_args(argv)

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        parser.error(f"no API key in ${args.api_key_env}; every OpenRouter run needs James's fresh approval first")

    seeds = load_jsonl(args.seeds)
    allowed_unclear_signs = {"unsolicited_pressure"}
    kept, dropped = [], []
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "requests": 0}
    for seed in seeds:
        prompt = PROMPT.format(
            count=args.variants_per_seed,
            group=seed["group"],
            topic=seed["topic"],
            channel=seed["channel"],
            message=seed["message"],
            golden=json.dumps(seed["golden_output"], ensure_ascii=False),
        )
        try:
            content, usage = _request(api_key, args.model, prompt, args.temperature)
        except urllib.error.HTTPError as error:
            sys.stdout.write(json.dumps({"seed_id": seed["seed_id"], "error": f"HTTP {error.code}"}) + "\n")
            continue
        total_usage["prompt_tokens"] += usage["prompt_tokens"] or 0
        total_usage["completion_tokens"] += usage["completion_tokens"] or 0
        total_usage["requests"] += 1
        try:
            variants = json.loads(_extract_json_array(content), object_pairs_hook=reject_duplicate_keys)
        except ValueError as error:
            raw_dir = args.output.parent / (args.output.name + ".raw")
            raw_dir.mkdir(parents=True, exist_ok=True)
            (raw_dir / f"{seed['seed_id']}.txt").write_text(content, encoding="utf-8")
            dropped.append({"seed_id": seed["seed_id"], "reason": f"unparseable generation: {error}"})
            continue
        for variant in variants:
            row = {
                "variant_id": variant.get("variant_id") or f"{seed['seed_id']}-v{len(kept) + len(dropped) + 1}",
                "seed_id": seed["seed_id"],
                "group": seed["group"],
                "topic": seed["topic"],
                "channel": seed["channel"],
                "message": variant.get("message", ""),
                "golden_output": variant.get("golden_output"),
                "reviewed": False,
                "provenance": {
                    "service": "openrouter",
                    "model": args.model,
                    "temperature": args.temperature,
                    "approval": args.approved,
                    "generated_at": datetime.now(UTC).isoformat(),
                },
            }
            failures = _validate_variant(row, seed, allowed_unclear_signs)
            if not failures:
                leaks = find_leaks([row])
                failures = [leak["reason"] for leak in leaks]
            if failures:
                dropped.append({"variant_id": row["variant_id"], "reasons": failures})
            else:
                kept.append(row)
    args.output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in kept) + "\n",
        encoding="utf-8",
    )
    report = {
        "kept": len(kept),
        "dropped": len(dropped),
        "usage": total_usage,
        "model": args.model,
        "output": str(args.output),
    }
    sys.stdout.write(json.dumps(report, ensure_ascii=False, sort_keys=True) + "\n")
    if dropped:
        sys.stdout.write("\n".join(json.dumps(row, sort_keys=True) for row in dropped) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
