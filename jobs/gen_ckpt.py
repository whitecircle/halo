"""Held-out completions for one checkpoint, inside an HF Job. Greedy, max 4096 new tokens,
the task's own chat messages -- identical settings to the base and SFT evaluations.

    python gen_ckpt.py --model /outputs/grpo-full/checkpoint-50 --heldout /outputs/eval/heldout.jsonl --out /outputs/eval/ckpt50.jsonl
"""
import argparse
import json

from vllm import LLM, SamplingParams

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--heldout", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--samples", type=int, default=1)
ap.add_argument("--temperature", type=float, default=0.0)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

tasks = [json.loads(l) for l in open(args.heldout)]
llm = LLM(model=args.model, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.9, seed=args.seed)
params = SamplingParams(temperature=args.temperature, max_tokens=4096, n=args.samples, seed=args.seed)
outs = llm.chat([[{"role": m["role"], "content": m["content"]} for m in t["prompt"]] for t in tasks], params)
with open(args.out, "w") as f:
    for i, (t, o) in enumerate(zip(tasks, outs)):
        for k, c in enumerate(o.outputs):
            f.write(json.dumps({"task_index": i, "task_id": t["task_id"], "sample": k, "completion": c.text,
                                "finish_reason": c.finish_reason}) + "\n")
print("WROTE", len(tasks), "to", args.out, flush=True)
