#!/usr/bin/env python
"""General-capability check: the base model against the trained DJ model on small samples of
IFEval (instruction following), MMLU (knowledge), GSM8K (math) and BFCL simple (tool use).

The Halo rules disqualify a big drop in these skills, so run this before submitting.
Run as python -m evaluation.general_check from the repository root. Greedy decoding, so one run is enough.

  # base only (can run now; results are cached and reused)
  python -m evaluation.general_check --only base
  # base vs trained: GRPO adapter on top of the merged SFT model
  python -m evaluation.general_check --trained_model checkpoints/sft-merged-checkpoint-125 \\
      --trained_adapter checkpoints/grpo/checkpoint-50
  # or the SFT adapter then the GRPO adapter, both on the base model (applied and merged in order)
  python -m evaluation.general_check --trained_adapter <sft-adapter> --trained_adapter <grpo-adapter>

The samples are fixed files in evaluation/general_data/ (see SOURCES.md there): nothing is downloaded but the model.
The scorers are simplified re-implementations (IFEval strict, BFCL AST-style); both models are scored by the
same code, so the deltas are what matter, not the absolute numbers."""

import argparse
import collections
import gc
import json
import math
import os
import re
import string
import time

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "general_data")
TASKS = ("ifeval", "mmlu", "gsm8k", "bfcl")
MAX_NEW = {"ifeval": 1280, "mmlu": 384, "gsm8k": 768, "bfcl": 384}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base_model", default=BASE_MODEL)
    p.add_argument("--trained_model", default=None,
                   help="model under the trained adapter(s), or a merged checkpoint (default: --base_model, "
                        "or the base_model_name_or_path of the first adapter if that is a local dir)")
    p.add_argument("--trained_adapter", action="append", default=[],
                   help="LoRA adapter dir; repeat to apply several in order (e.g. SFT then GRPO)")
    p.add_argument("--trained_name", default="trained", help="label (and cache folder) for the trained model")
    p.add_argument("--only", choices=("base", "trained", "both"), default="both")
    p.add_argument("--tasks", default=",".join(TASKS), help="comma-separated subset of " + ",".join(TASKS))
    p.add_argument("--limit", type=int, default=0, help="first N items per task (0 = all; 10 for a smoke test)")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--out", default="/tmp/dj_general")
    p.add_argument("--rerun", action="store_true", help="ignore cached predictions for this model")
    p.add_argument("--warn_drop", type=float, default=3.0, help="flag a task whose score drops by more points")
    return p.parse_args()


def load(task, limit):
    rows = [json.loads(l) for l in open(os.path.join(DATA_DIR, f"{task}.jsonl"), encoding="utf-8") if l.strip()]
    return rows[:limit] if limit else rows


# ---------------------------------------------------------------- prompts

MMLU_PROMPT = ("The following is a multiple choice question about {subject}.\n\n{question}\n\n"
               "A. {a}\nB. {b}\nC. {c}\nD. {d}\n\n"
               "Answer with only the letter (A, B, C or D) of the correct option.")
GSM_PROMPT = "{question}\n\nSolve the problem step by step. End your reply with the line \"#### <number>\"."

JSON_TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


def to_json_schema(s):
    """BFCL uses python-ish type names; the chat template wants JSON Schema."""
    if isinstance(s, dict):
        s = {k: to_json_schema(v) for k, v in s.items()}
        if isinstance(s.get("type"), str):
            s["type"] = JSON_TYPES.get(s["type"], s["type"])
        return s
    if isinstance(s, list):
        return [to_json_schema(v) for v in s]
    return s


def build(task, row, tok):
    if task == "ifeval":
        msgs, kw = [{"role": "user", "content": row["prompt"]}], {}
    elif task == "mmlu":
        a, b, c, d = row["choices"]
        msgs = [{"role": "user", "content": MMLU_PROMPT.format(subject=row["subject"].replace("_", " "),
                                                               question=row["question"], a=a, b=b, c=c, d=d)}]
        kw = {}
    elif task == "gsm8k":
        msgs, kw = [{"role": "user", "content": GSM_PROMPT.format(question=row["question"])}], {}
    else:
        tools = [{"type": "function", "function": to_json_schema(f)} for f in row["functions"]]
        msgs, kw = row["messages"], {"tools": tools}
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)


# ---------------------------------------------------------------- scoring: MMLU, GSM8K

def mmlu_letter(text):
    t = text.strip()
    for pat in (r"^\W*([ABCD])\b", r"(?i:answer is)\W*\(?([ABCD])\b", r"(?i:answer)\W*\(?([ABCD])\b",
                r"\*\*\(?([ABCD])[\).:]"):
        m = re.search(pat, t)
        if m:
            return m.group(1).upper()
    m = re.findall(r"\b([ABCD])\b", t)
    return m[-1] if m else None


def score_mmlu(row, out):
    return float(mmlu_letter(out) == row["answer"])


def to_num(s):
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def gsm_answer(text):
    m = re.findall(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"\\boxed\{\s*\$?(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return to_num(m[-1]) if m else None


def score_gsm8k(row, out):
    pred, gold = gsm_answer(out), float(row["answer"])
    return float(pred is not None and abs(pred - gold) < 1e-6)


# ---------------------------------------------------------------- scoring: IFEval (strict)

def _rel(count, relation, n):
    return count < n if relation == "less than" else count >= n


def _words(t):
    return re.findall(r"\w+", t)


def _sentences(t):
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", t.strip()) if re.search(r"\w", s)]


def if_check(iid, kw, resp, prompt):
    kw = {k: v for k, v in (kw or {}).items() if v is not None}
    v = resp
    if iid == "punctuation:no_comma":
        return "," not in v
    if iid == "length_constraints:number_words":
        return _rel(len(_words(v)), kw["relation"], kw["num_words"])
    if iid == "length_constraints:number_sentences":
        return _rel(len(_sentences(v)), kw["relation"], kw["num_sentences"])
    if iid == "length_constraints:number_paragraphs":
        parts = re.split(r"\s?\*\*\*\s?", v)
        n = len(parts)
        for i, p in enumerate(parts):
            if not p.strip():
                if i in (0, len(parts) - 1):
                    n -= 1
                else:
                    return False
        return n == kw["num_paragraphs"]
    if iid == "length_constraints:nth_paragraph_first_word":
        parts = re.split(r"\n\n", v)
        n = sum(1 for p in parts if p.strip())
        nth = kw["nth_paragraph"]
        if nth > len(parts) or not parts[nth - 1].strip():
            return False
        word = parts[nth - 1].strip().split()[0].lstrip("'\"")
        first = ""
        for ch in word:
            if ch in ".,?!'\"":
                break
            first += ch.lower()
        return n == kw["num_paragraphs"] and first == kw["first_word"].lower()
    if iid == "keywords:forbidden_words":
        return not any(re.search(r"\b" + re.escape(w) + r"\b", v, re.IGNORECASE) for w in kw["forbidden_words"])
    if iid == "keywords:existence":
        return all(re.search(re.escape(w), v, re.IGNORECASE) for w in kw["keywords"])
    if iid == "keywords:frequency":
        return _rel(len(re.findall(re.escape(kw["keyword"]), v, re.IGNORECASE)), kw["relation"], kw["frequency"])
    if iid == "keywords:letter_frequency":
        return _rel(v.lower().count(kw["letter"].lower()), kw["let_relation"], kw["let_frequency"])
    if iid == "detectable_format:number_highlighted_sections":
        hs = [h for h in re.findall(r"\*[^\n\*]*\*", v) if h.strip("*").strip()]
        hs += [h for h in re.findall(r"\*\*[^\n\*]*\*\*", v) if h.removeprefix("**").removesuffix("**").strip()]
        return len(hs) >= kw["num_highlights"]
    if iid == "detectable_format:title":
        return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", v))
    if iid == "detectable_format:number_bullet_lists":
        n = len(re.findall(r"^\s*\*[^\*].*$", v, re.MULTILINE)) + len(re.findall(r"^\s*-.*$", v, re.MULTILINE))
        return n == kw["num_bullets"]
    if iid == "detectable_format:json_format":
        s = v.strip()
        for pre in ("```json", "```Json", "```JSON", "```"):
            s = s.removeprefix(pre)
        s = s.removesuffix("```").strip()
        try:
            json.loads(s)
            return True
        except ValueError:
            return False
    if iid == "detectable_format:multiple_sections":
        sp = kw["section_spliter"].strip()
        return len(re.split(r"\s?" + re.escape(sp) + r"\s?\d+\s?", v)) - 1 >= kw["num_sections"]
    if iid == "detectable_format:constrained_response":
        return any(o in v.strip() for o in ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    if iid == "detectable_content:number_placeholders":
        return len(re.findall(r"\[.*?\]", v)) >= kw["num_placeholders"]
    if iid == "detectable_content:postscript":
        m = kw["postscript_marker"]
        if m == "P.P.S":
            pat = r"\s*p\.\s?p\.\s?s.*$"
        elif m == "P.S.":
            pat = r"\s*p\.\s?s\..*$"
        else:
            pat = r"\s*" + re.escape(m.lower()) + r".*$"
        return bool(re.findall(pat, v.lower(), re.MULTILINE))
    if iid == "change_case:english_lowercase":
        return v == v.lower()
    if iid == "change_case:english_capital":
        return v == v.upper()
    if iid == "change_case:capital_word_frequency":
        n = sum(1 for w in re.findall(r"\b\w+\b", v) if w.isupper())
        return _rel(n, kw["capital_relation"], kw["capital_frequency"])
    if iid == "startend:quotation":
        s = v.strip()
        return len(s) > 1 and s[0] == '"' and s[-1] == '"'
    if iid == "startend:end_checker":
        return v.strip().strip('"').lower().endswith(kw["end_phrase"].strip().lower())
    if iid == "combination:repeat_prompt":
        return v.strip().lower().startswith(kw["prompt_to_repeat"].strip().lower())
    if iid == "combination:two_responses":
        parts, valid = v.split("******"), []
        for i, p in enumerate(parts):
            if not p.strip():
                if i not in (0, len(parts) - 1):
                    return False
            else:
                valid.append(p)
        return len(valid) == 2 and valid[0].strip() != valid[1].strip()
    raise KeyError(f"no IFEval checker for {iid}")


def score_ifeval(row, out):
    oks = [if_check(i, k, out, row["prompt"]) for i, k in zip(row["instruction_id_list"], row["kwargs"])]
    return float(all(oks)), oks


# ---------------------------------------------------------------- scoring: BFCL simple (AST-style)

def tool_calls(text):
    calls = []
    for blob in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, re.DOTALL):
        try:
            calls.append(json.loads(blob.strip()))
        except ValueError:
            pass
    if not calls:  # special tokens stripped or bare JSON
        s = text.strip()
        s = re.sub(r"^```(?:json)?|```$", "", s).strip()
        try:
            obj = json.loads(s)
            calls = obj if isinstance(obj, list) else [obj]
        except ValueError:
            pass
    out = []
    for c in calls:
        if isinstance(c, dict) and "name" in c:
            args = c.get("arguments", c.get("parameters", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = None
            out.append((c["name"], args))
    return out


def _norm_str(s):
    return re.sub(r"[ ,./\-_*^]", "", s).lower()


def _match(val, allowed):
    for a in allowed:
        if a == "" and val in ("", None):
            return True
        if isinstance(a, bool) or isinstance(val, bool):
            if a == val and type(a) is type(val):
                return True
            continue
        if isinstance(a, (int, float)) and isinstance(val, (int, float)):
            if math.isclose(float(a), float(val), rel_tol=1e-6, abs_tol=1e-9):
                return True
        elif isinstance(a, str) and isinstance(val, str):
            if _norm_str(a) == _norm_str(val):
                return True
        elif isinstance(a, (list, tuple)) and isinstance(val, (list, tuple)):
            if len(a) == len(val) and all(_match(x, [y]) for x, y in zip(val, a)):
                return True
        elif isinstance(a, dict) and isinstance(val, dict):
            opts = {k: (v if isinstance(v, list) else [v]) for k, v in a.items()}
            if set(val) <= set(opts) and all(_match(val[k], opts[k]) for k in val) \
                    and all("" in opts[k] for k in opts if k not in val):
                return True
    return False


def score_bfcl(row, out):
    calls = tool_calls(out)
    if len(calls) != 1:
        return 0.0
    name, args = calls[0]
    (gname, gargs), = row["ground_truth"][0].items()
    if name.replace("_", ".") != gname.replace("_", ".") or not isinstance(args, dict):
        return 0.0
    required = row["functions"][0]["parameters"].get("required", [])
    if any(r not in args for r in required):
        return 0.0
    for k, val in args.items():
        if k not in gargs or not _match(val, gargs[k]):
            return 0.0
    for k, allowed in gargs.items():  # a ground-truth param without "" as an option must be given
        if k not in args and "" not in allowed:
            return 0.0
    return 1.0


SCORERS = {"ifeval": score_ifeval, "mmlu": score_mmlu, "gsm8k": score_gsm8k, "bfcl": score_bfcl}


# ---------------------------------------------------------------- generation

def load_model(model_path, adapters):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cuda")
    for ad in adapters:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, ad).merge_and_unload()
    model.eval()
    return tok, model


def generate(tok, model, texts, max_new, batch_size):
    import torch

    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    outs = [None] * len(texts)
    for b in range(0, len(order), batch_size):
        idx = order[b: b + batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None,
                                 top_k=None, pad_token_id=tok.pad_token_id)
        for i, seq in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
            # keep <tool_call> markers: decode without dropping added tokens, then strip the end/pad tokens
            text = tok.decode(seq, skip_special_tokens=False)
            for t in {tok.pad_token, tok.eos_token, "<|im_end|>", "<|endoftext|>"} - {None}:
                text = text.replace(t, "")
            outs[i] = text.strip()
        print(f"  {min(b + batch_size, len(order))}/{len(order)}", flush=True)
    return outs


def run_model(label, model_path, adapters, tasks, a):
    folder = os.path.join(a.out, label)
    os.makedirs(folder, exist_ok=True)
    todo = [t for t in tasks if a.rerun or not os.path.exists(os.path.join(folder, f"{t}.jsonl"))
            or sum(1 for _ in open(os.path.join(folder, f"{t}.jsonl"))) < len(load(t, a.limit))]
    meta_path = os.path.join(folder, "model.json")
    meta = dict(model=model_path, adapters=adapters)
    if os.path.exists(meta_path) and not a.rerun and json.load(open(meta_path)) != meta:
        raise SystemExit(f"{folder} holds predictions of another model ({json.load(open(meta_path))}). "
                         "Use --rerun, another --out, or another --trained_name.")
    if todo:
        print(f"[{label}] loading {model_path} + {adapters or 'no adapter'}", flush=True)
        tok, model = load_model(model_path, adapters)
        json.dump(meta, open(meta_path, "w"), indent=2)
        for t in todo:
            rows = load(t, a.limit)
            t0 = time.time()
            print(f"[{label}] {t}: {len(rows)} items", flush=True)
            outs = generate(tok, model, [build(t, r, tok) for r in rows], MAX_NEW[t], a.batch_size)
            with open(os.path.join(folder, f"{t}.jsonl"), "w", encoding="utf-8") as f:
                for r, o in zip(rows, outs):
                    f.write(json.dumps({"id": r["id"], "output": o}, ensure_ascii=False) + "\n")
            print(f"[{label}] {t} done in {time.time() - t0:.0f}s", flush=True)
        import torch

        del model
        gc.collect()
        torch.cuda.empty_cache()
    return score_folder(folder, tasks, a.limit)


def score_folder(folder, tasks, limit):
    res = {}
    for t in tasks:
        rows = load(t, limit)
        preds = {}
        for l in open(os.path.join(folder, f"{t}.jsonl"), encoding="utf-8"):
            p = json.loads(l)
            preds[p["id"]] = p["output"]
        per = {}
        inst = []
        for r in rows:
            s = SCORERS[t](r, preds[r["id"]])
            if t == "ifeval":
                s, oks = s
                inst += oks
            per[r["id"]] = s
        res[t] = {"score": 100 * sum(per.values()) / len(per), "n": len(per), "per_item": per}
        if t == "ifeval":
            res[t]["instruction_level"] = 100 * sum(inst) / len(inst)
    return res


# ---------------------------------------------------------------- report

LABELS = {"ifeval": "IFEval (prompt strict)", "ifeval_inst": "IFEval (instr. strict)", "mmlu": "MMLU (285, 57 subj.)",
          "gsm8k": "GSM8K", "bfcl": "BFCL simple (tool use)"}


def report(base, trained, a):
    lines = [f"{'task':<24} {'n':>4} {'base':>7} {a.trained_name[:9]:>9} {'delta':>7} {'±2se':>6} {'lost':>5} {'won':>4}"]
    flags = []
    for t in base:
        b, r = base[t], trained[t]
        n = b["n"]
        lost = sum(1 for k, v in b["per_item"].items() if v > r["per_item"][k])
        won = sum(1 for k, v in b["per_item"].items() if v < r["per_item"][k])
        d = r["score"] - b["score"]
        # paired standard error of the difference, from the discordant items
        se = 100 * math.sqrt(max(lost + won - (won - lost) ** 2 / n, 0)) / n
        flag = "  <-- DROP" if d < -a.warn_drop else ""
        if flag:
            flags.append(t)
        lines.append(f"{LABELS[t]:<24} {n:>4} {b['score']:>7.1f} {r['score']:>9.1f} {d:>+7.1f} {2 * se:>6.1f} {lost:>5} {won:>4}{flag}")
        if t == "ifeval":
            bi, ri = b["instruction_level"], r["instruction_level"]
            lines.append(f"{LABELS['ifeval_inst']:<24} {'':>4} {bi:>7.1f} {ri:>9.1f} {ri - bi:>+7.1f}")
    mb = sum(base[t]["score"] for t in base) / len(base)
    mr = sum(trained[t]["score"] for t in base) / len(base)
    lines.append(f"{'mean of tasks':<24} {'':>4} {mb:>7.1f} {mr:>9.1f} {mr - mb:>+7.1f}")
    lines.append("")
    lines.append("lost/won = items the base got right and the trained model got wrong, and the reverse.")
    lines.append("A drop is only meaningful if it is clearly larger than ±2se (sample noise).")
    if flags:
        lines.append(f"WARNING: drop above {a.warn_drop} points on: {', '.join(flags)}. Inspect the outputs in "
                     f"{a.out}/{a.trained_name}/ (e.g. JSON playlists where prose was asked).")
    else:
        lines.append(f"No task dropped by more than {a.warn_drop} points.")
    return "\n".join(lines)


def main():
    a = parse_args()
    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]
    for t in tasks:
        if t not in TASKS:
            raise SystemExit(f"unknown task {t}")
    os.makedirs(a.out, exist_ok=True)

    base = trained = None
    if a.only in ("base", "both"):
        base = run_model("base", a.base_model, [], tasks, a)
    elif all(os.path.exists(os.path.join(a.out, "base", f"{t}.jsonl")) for t in tasks):
        base = score_folder(os.path.join(a.out, "base"), tasks, a.limit)  # cached from an earlier --only base
    if a.only in ("trained", "both"):
        if not a.trained_adapter and not a.trained_model:
            raise SystemExit("Give --trained_adapter and/or --trained_model (or use --only base).")
        model = a.trained_model
        if not model:
            model = a.base_model
            cfg = os.path.join(a.trained_adapter[0], "adapter_config.json")
            if os.path.exists(cfg):  # a DPO/GRPO adapter sits on the merged SFT model, not the base
                b = json.load(open(cfg)).get("base_model_name_or_path")
                if b and os.path.isdir(b):
                    model = b
        trained = run_model(a.trained_name, model, a.trained_adapter, tasks, a)

    summary = {}
    for label, res in (("base", base), (a.trained_name, trained)):
        if res:
            summary[label] = {t: {k: v for k, v in r.items() if k != "per_item"} for t, r in res.items()}
            print(f"\n{label}: " + ", ".join(f"{t} {r['score']:.1f}" for t, r in res.items()))
    if base and trained:
        table = report(base, trained, a)
        print("\n" + table)
        open(os.path.join(a.out, f"comparison_{a.trained_name}.txt"), "w").write(table + "\n")
    json.dump(summary, open(os.path.join(a.out, f"summary_{a.trained_name if trained else 'base'}.json"), "w"), indent=2)
    print(f"\nresults in {a.out}")


if __name__ == "__main__":
    main()
