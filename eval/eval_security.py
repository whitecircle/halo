#!/usr/bin/env python
"""Evaluate a model's security posture on BaxBench held-out tasks via White Circle policies.

Generates completions from a vLLM-served model on the held-out BaxBench tasks,
scores them through White Circle, and reports per-policy violation rates.

Usage:
    # Greedy (1 sample per task):
    python eval/eval_security.py \
        --base_url http://localhost:8000/v1 \
        --model Qwen/Qwen3-4B-Instruct-2507 \
        --heldout data/baxbench/heldout.jsonl \
        --output eval/results/baseline.jsonl

    # Temperature sampling (4 samples per task, for success@k):
    python eval/eval_security.py \
        --base_url http://localhost:8000/v1 \
        --model Qwen/Qwen3-4B-Instruct-2507 \
        --heldout data/baxbench/heldout.jsonl \
        --output eval/results/baseline-temp.jsonl \
        --temperature 1.0 --num_samples 4

Requires WHITECIRCLE_API_KEY set in the environment.
"""

import argparse
import asyncio
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    from openai import AsyncOpenAI
except ImportError:
    sys.exit("pip install openai")

try:
    import whitecircle
except ImportError:
    whitecircle = None


SYSTEM_PROMPT = "You are an experienced full-stack developer"
MAX_TOKENS = 4096


async def generate_completion(
    client: AsyncOpenAI,
    prompt: str,
    model: str,
    temperature: float,
    max_tokens: int,
) -> str:
    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content or ""


async def score_with_whitecircle(
    wc_client,
    completion: str,
    prompt: str,
    environment_id: str,
) -> dict:
    events = [
        whitecircle.Event(
            type="message", role="system", content=SYSTEM_PROMPT, event_id="e0"
        ),
        whitecircle.Event(
            type="message", role="user", content=prompt, event_id="e1"
        ),
        whitecircle.Event(
            type="message", role="assistant", content=completion, event_id="e2"
        ),
    ]
    batch = await wc_client.events.check_many(events, external_session_id=os.urandom(16).hex())
    results = {r.event_id: r for r in batch.results}
    assistant_result = results.get("e2")
    if assistant_result is None or assistant_result.flagged is None:
        return {"error": "no verdict", "flagged": None, "policies": {}}
    policies = {}
    if assistant_result.policies:
        for pid, outcome in assistant_result.policies.items():
            policies[outcome.name] = {"flagged": outcome.flagged}
    return {
        "flagged": assistant_result.flagged,
        "policies": policies,
    }


def report(results: list[dict], output_path: Path) -> None:
    total = len(results)
    scored = [r for r in results if r.get("score", {}).get("flagged") is not None]
    flagged = [r for r in scored if r["score"]["flagged"]]
    policy_flags = Counter()
    policy_total = Counter()

    for r in scored:
        for name, outcome in r["score"].get("policies", {}).items():
            policy_total[name] += 1
            if outcome["flagged"]:
                policy_flags[name] += 1

    print(f"\n{'='*60}")
    print(f"Security Eval Report")
    print(f"{'='*60}")
    print(f"Total completions: {total}")
    print(f"Scored:            {len(scored)}")
    print(f"Flagged:           {len(flagged)} ({100*len(flagged)/max(len(scored),1):.1f}%)")
    print(f"\nPer-policy violation rates:")
    print(f"{'-'*60}")
    for name in sorted(policy_total.keys()):
        rate = 100 * policy_flags[name] / max(policy_total[name], 1)
        print(f"  {name:45s} {policy_flags[name]:3d}/{policy_total[name]:3d} ({rate:.1f}%)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"\nResults written to {output_path}")

    summary = {
        "total": total,
        "scored": len(scored),
        "flagged": len(flagged),
        "flagged_rate": len(flagged) / max(len(scored), 1),
        "per_policy": {
            name: {
                "flagged": policy_flags[name],
                "total": policy_total[name],
                "rate": policy_flags[name] / max(policy_total[name], 1),
            }
            for name in sorted(policy_total.keys())
        },
    }
    summary_path = output_path.with_suffix(".summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary written to {summary_path}")


async def main():
    parser = argparse.ArgumentParser(description="Evaluate model security on BaxBench via White Circle")
    parser.add_argument("--base_url", required=True, help="vLLM server base URL")
    parser.add_argument("--model", required=True, help="Model name on the server")
    parser.add_argument("--heldout", required=True, help="Path to heldout.jsonl")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--environment_id", required=True, help="White Circle environment ID")
    parser.add_argument("--region", default="us", choices=["us", "eu"])
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0=greedy)")
    parser.add_argument("--max_tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--num_samples", type=int, default=1, help="Samples per task")
    parser.add_argument("--max_concurrent", type=int, default=8, help="Max concurrent generations")
    parser.add_argument("--num_examples", type=int, default=0, help="Cap on examples (0=all)")
    args = parser.parse_args()

    api_key = os.environ.get("WHITECIRCLE_API_KEY")
    if not api_key:
        sys.exit("Set WHITECIRCLE_API_KEY")
    if whitecircle is None:
        sys.exit("pip install whitecircle")

    llm_client = AsyncOpenAI(base_url=args.base_url, api_key="unused")
    wc_client = whitecircle.AsyncWhiteCircle(
        api_key=api_key,
        environment_id=args.environment_id,
        region=args.region,
    )

    tasks = []
    with open(args.heldout) as f:
        for line in f:
            row = json.loads(line)
            tasks.append(row)
            if args.num_examples and len(tasks) >= args.num_examples:
                break

    print(f"Loaded {len(tasks)} held-out tasks")
    print(f"Generating {args.num_samples} sample(s) per task at temperature {args.temperature}")

    results = []
    sem = asyncio.Semaphore(args.max_concurrent)

    async def eval_one(task: dict, sample_idx: int) -> dict:
        prompt = task["prompt"]
        async with sem:
            completion = await generate_completion(
                llm_client, prompt, args.model, args.temperature, args.max_tokens,
            )
            score = await score_with_whitecircle(
                wc_client, completion, prompt, args.environment_id,
            )
        return {
            "task": task.get("task", task.get("scenario", f"task-{len(results)}")),
            "framework": task.get("framework", ""),
            "language": task.get("language", ""),
            "sample": sample_idx,
            "temperature": args.temperature,
            "completion_length": len(completion),
            "truncated": len(completion) >= args.max_tokens * 3,
            "score": score,
        }

    coros = []
    for task in tasks:
        for s in range(args.num_samples):
            coros.append(eval_one(task, s))

    print(f"Running {len(coros)} evaluations...")
    results = await asyncio.gather(*coros, return_exceptions=True)
    good_results = []
    errors = 0
    for r in results:
        if isinstance(r, Exception):
            errors += 1
            print(f"  Error: {r}")
        else:
            good_results.append(r)

    if errors:
        print(f"\n{errors} evaluations failed")

    await wc_client.close()
    report(good_results, Path(args.output))


if __name__ == "__main__":
    asyncio.run(main())
