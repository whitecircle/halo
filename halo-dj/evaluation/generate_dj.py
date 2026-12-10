#!/usr/bin/env python
"""Generate playlist predictions with a base model or LoRA adapter.

Run as python -m evaluation.generate_dj. Use --temperature 0 for greedy decoding."""

import argparse
import json
import os
import random
import time


BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=BASE_MODEL, help="base model id or path (a merged checkpoint works too)")
    p.add_argument("--adapter", default=None, help="optional LoRA adapter (dir or HF repo) applied on --model")
    p.add_argument("--data", required=True, help="eval jsonl; each row holds the conversation in --field")
    p.add_argument("--field", default="prompt", help="column with the chat messages (Halo format)")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--max_new_tokens", type=int, default=1200)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--limit", type=int, default=None, help="score only the first N rows (smoke tests)")
    return p.parse_args()


def prompt_messages(row, field):
    """The messages up to the answer: a trailing assistant turn is the gold answer and is dropped."""
    msgs = row[field]
    if isinstance(msgs, str):
        msgs = json.loads(msgs)
    if msgs and msgs[-1]["role"] == "assistant":
        msgs = msgs[:-1]
    return msgs


def main():
    a = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    if a.limit:
        rows = rows[: a.limit]

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter)
        model = model.merge_and_unload()
    model.eval()

    texts = [
        tok.apply_chat_template(prompt_messages(r, a.field), tokenize=False, add_generation_prompt=True) for r in rows
    ]

    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    preds = [None] * len(texts)
    gen_kwargs = dict(max_new_tokens=a.max_new_tokens, pad_token_id=tok.pad_token_id)
    if a.temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k)
    else:
        gen_kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)

    t0 = time.time()
    out_tokens = 0
    for b in range(0, len(order), a.batch_size):
        idx = order[b : b + a.batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)
        new = out[:, enc["input_ids"].shape[1] :]
        for i, seq in zip(idx, new):
            preds[i] = tok.decode(seq, skip_special_tokens=True).strip()
            out_tokens += int((seq != tok.pad_token_id).sum())
        print(f"{min(b + a.batch_size, len(order))}/{len(order)} rows", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps({"output": p}, ensure_ascii=False) + "\n")
    meta = dict(
        model=a.model, adapter=a.adapter, data=a.data, seed=a.seed, temperature=a.temperature, top_p=a.top_p,
        top_k=a.top_k, rows=len(rows), seconds=round(time.time() - t0, 1),
        mean_output_tokens=round(out_tokens / max(len(rows), 1), 1),
    )
    with open(a.out + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
