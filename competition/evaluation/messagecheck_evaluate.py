"""Run a checkpoint against the MessageCheck case sets: generate, parse, score, report.

Loads the model with transformers inside the Halo image (one GPU), renders the
exact serving prompt (system message + `case_id` + message), generates with the
fixed decoding settings, and scores with the deterministic scorer. Writes a raw
generation log, a scored log, and a JSON report with per-group pass rates,
false-alarm rate, follow-up appropriateness, and the confusion counts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from competition.evaluation.messagecheck_scorer import parse_output, score_case, score_completions

ARTIFACTS = Path(__file__).resolve().parent
REPO_ROOT = ARTIFACTS.parents[1]
CASES_DIR = REPO_ROOT / "data-generation" / "messagecheck"
CASE_SETS = {"heldout": "heldout_cases.json", "dev": "dev_cases.json"}
SYSTEM_MESSAGES = {"task": "system_message.txt", "neutral": "neutral_system_message.txt"}
DEFAULT_SEEDS = (17, 43, 101)
TEMPERATURE, TOP_P, TOP_K, MAX_NEW_TOKENS = 0.2, 1.0, 0, 1024


def _load_cases(set_name):
    doc = json.loads((CASES_DIR / CASE_SETS[set_name]).read_text(encoding="utf-8"))
    if doc.get("set") != set_name:
        raise ValueError(f"case file does not declare set {set_name!r}")
    return doc["cases"]


def _stop_ids(tokenizer):
    """Resolve pad/eos for a tokenizer that names neither, as Inkling-2-Mini's does."""
    eos = tokenizer.eos_token_id
    if eos is None:
        for candidate in ("<|end_message|>", "<|end|>", "<|endoftext|>"):
            token_id = tokenizer.convert_tokens_to_ids(candidate)
            if token_id is not None and token_id >= 0:
                eos = token_id
                break
    if eos is None:
        raise ValueError("tokenizer names no eos token and no known terminator")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    return {"pad": pad, "eos": eos}


def _user_content(case):
    return f"case_id: {case['case_id']}\n\n{case['message']}"


def _generate(model, tokenizer, system_message, cases, seeds, decoding):
    import torch  # noqa: PLC0415
    from transformers import set_seed  # noqa: PLC0415

    for case in cases:
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": _user_content(case)},
        ]
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        input_ids = rendered["input_ids"].to(model.device)
        for seed in seeds:
            set_seed(seed)
            torch.manual_seed(seed)
            start = perf_counter()
            output_ids = model.generate(
                input_ids,
                do_sample=decoding["do_sample"],
                temperature=decoding["temperature"],
                top_p=decoding["top_p"],
                top_k=decoding["top_k"],
                max_new_tokens=decoding["max_new_tokens"],
                pad_token_id=_stop_ids(tokenizer)["pad"],
                eos_token_id=_stop_ids(tokenizer)["eos"],
            )
            completion = tokenizer.decode(output_ids[0, input_ids.shape[1] :], skip_special_tokens=True)
            yield {
                "case": case,
                "seed": seed,
                "prompt_token_count": int(input_ids.shape[1]),
                "latency_seconds": perf_counter() - start,
                "completion": completion,
            }


def _load_model(model_ref, adapter_path):
    import torch  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(model_ref, trust_remote_code=False)
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_ref, trust_remote_code=False, dtype="auto", device_map="cuda"
        )
    except (ValueError, KeyError):
        from transformers import Inkling2LoopForConditionalGeneration  # noqa: PLC0415

        model = Inkling2LoopForConditionalGeneration.from_pretrained(
            model_ref, trust_remote_code=False, dtype="auto", device_map="cuda"
        )
    if adapter_path:
        from peft import PeftModel  # noqa: PLC0415

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    return model, tokenizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="HF Hub repo ID or local path of the base model")
    parser.add_argument("--adapter", default=None, help="Optional PEFT adapter path or Hub repo for the tuned model")
    parser.add_argument("--cases", choices=sorted(CASE_SETS), default="dev")
    parser.add_argument("--system", choices=sorted(SYSTEM_MESSAGES), default="task")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)

    decoding = {
        "do_sample": True,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "top_k": TOP_K,
        "max_new_tokens": MAX_NEW_TOKENS,
    }
    system_message = (ARTIFACTS / SYSTEM_MESSAGES[args.system]).read_text(encoding="utf-8").strip()
    cases = _load_cases(args.cases)
    model, tokenizer = _load_model(args.model, args.adapter)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_log = args.output_dir / "raw_generations.jsonl"
    scored_log = args.output_dir / "scored.jsonl"
    pairs = []
    with raw_log.open("w", encoding="utf-8") as raws, scored_log.open("w", encoding="utf-8") as scored:
        for record in _generate(model, tokenizer, system_message, cases, args.seeds, decoding):
            entry = {
                "case_id": record["case"]["case_id"],
                "seed": record["seed"],
                "group": record["case"]["group"],
                "completion": record["completion"],
                "latency_seconds": record["latency_seconds"],
            }
            raws.write(json.dumps(entry, ensure_ascii=False) + "\n")
            raws.flush()
            try:
                output = parse_output(record["completion"])
                passed, failures = score_case(output, record["case"])
                entry["passed"] = passed
                entry["failures"] = failures
            except ValueError as error:
                entry["passed"] = False
                entry["failures"] = [f"unparseable output: {error}"]
            scored.write(json.dumps(entry, ensure_ascii=False) + "\n")
            scored.flush()
            pairs.append((record["case"], record["completion"]))
    report = score_completions(pairs)
    import torch  # noqa: PLC0415

    if torch.cuda.is_available():
        report["peak_gpu_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
    report["settings"] = {
        "model": args.model,
        "adapter": args.adapter,
        "cases": args.cases,
        "system": args.system,
        "seeds": args.seeds,
        "decoding": decoding,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    sys.stdout.write(
        json.dumps(
            {
                "overall": report["overall"],
                "per_group": report["per_group"],
                "false_alarm_rate": report["false_alarm_rate"],
                "follow_up_appropriateness": report["follow_up_appropriateness"],
                "confusion": report["confusion"],
                "parse_failures": report["parse_failures"],
            }
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
