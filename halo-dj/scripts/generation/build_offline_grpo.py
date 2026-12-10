#!/usr/bin/env python
"""Sample playlist completions from training prompts and score offline-GRPO groups.

Input rows must include avoid_tags and match the current SFT training split.
Use the seed-42 preparation command in docs/training.md."""

import argparse
import json
import os
import random

from evaluation.eval import CONSTRAINTS, parse, score_row


def reward(row, text):
    ids = parse(text)
    if ids is None:
        return -1.0
    s = score_row(row, ids)
    single = sum(s[k] for k in CONSTRAINTS) / len(CONSTRAINTS)
    return round(0.4 * s["constraints_ok"] + 0.1 * single + 0.3 * s["mood_precision"] + 0.2 * s["gold_overlap"], 4)


def validate_training_rows(rows, training_path):
    """Reject stale rows and held-out prompts before any model is loaded."""
    if not rows or any('avoid_tags' not in row for row in rows):
        raise ValueError('Empty or stale train rows; rebuild with --write_train_eval')
    with open(training_path, encoding='utf-8') as stream:
        training = [json.loads(line) for line in stream if line.strip()]
    key = lambda prompt: json.dumps(prompt, ensure_ascii=False, sort_keys=True)
    training_prompts = {key(row['prompt'][:2]) for row in training}
    if any(key(row['prompt']) not in training_prompts for row in rows):
        raise ValueError('Input contains prompts outside the current SFT training split')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="merged SFT checkpoint (or base + --adapter)")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--training-data", default="data/synthetic/jamendo/sft_train.jsonl",
                    help="verify every input prompt belongs to the current SFT training data")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n_prompts", type=int, default=1500)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_new_tokens", type=int, default=1200)
    ap.add_argument("--batch_size", type=int, default=8, help="prompts per batch; each expands to k sequences")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    validate_training_rows(rows, a.training_data)
    if a.k < 2 or a.batch_size < 1 or a.n_prompts < 1:
        ap.error('Require k >= 2, batch_size >= 1 and n_prompts >= 1')
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    random.Random(a.seed).shuffle(rows)
    rows = rows[: a.n_prompts]

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.eval()

    kept = dropped = 0
    all_rewards = []
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for b in range(0, len(rows), a.batch_size):
            batch = rows[b : b + a.batch_size]
            texts = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in batch]
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, do_sample=True, temperature=a.temperature, top_p=a.top_p, top_k=0,
                                     max_new_tokens=a.max_new_tokens, num_return_sequences=a.k,
                                     pad_token_id=tok.pad_token_id)
            new = out[:, enc["input_ids"].shape[1] :]
            for j, row in enumerate(batch):
                comps = [tok.decode(new[j * a.k + i], skip_special_tokens=True).strip() for i in range(a.k)]
                rews = [reward(row, c) for c in comps]
                all_rewards += rews
                if len(set(rews)) == 1:
                    dropped += 1
                    continue
                kept += 1
                f.write(json.dumps({"prompt": row["prompt"],
                                    "completions": [[{"role": "assistant", "content": c}] for c in comps],
                                    "rewards": rews}, ensure_ascii=False) + "\n")
            print(f"{min(b + a.batch_size, len(rows))}/{len(rows)} prompts, kept {kept}, dropped {dropped}", flush=True)

    stats = {"prompts": len(rows), "kept_groups": kept, "dropped_flat_groups": dropped, "k": a.k,
             "mean_reward": round(sum(all_rewards) / max(len(all_rewards), 1), 4),
             "share_unparseable": round(sum(r == -1.0 for r in all_rewards) / max(len(all_rewards), 1), 4)}
    json.dump(stats, open(a.out + ".stats.json", "w"), indent=2)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
