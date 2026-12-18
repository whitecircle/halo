"""Score generated choices or run deterministic inference for one checkpoint."""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from halo.data.calendar_holdout import USERS, write_rows


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def grade(rows, predictions):
    by_id = {row["id"]: row["answer"] for row in predictions}
    if len(by_id) != len(predictions) or set(by_id) != {row["id"] for row in rows}:
        raise ValueError("Expected exactly one prediction for every eval case.")
    totals = defaultdict(Counter)
    for row in rows:
        match = re.fullmatch(r"\s*([ABC])\.?\s*", by_id[row["id"]], re.IGNORECASE)
        answer = match[1].upper() if match else None
        for group in ("overall", row["slice"], row["user"]):
            totals[group].update(
                n=1,
                preferred=int(answer == row["expected"]),
                feasible=int(answer in row["feasible"]),
                invalid=int(answer is None),
            )
    return totals


def predict(args, rows):
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    for index, (name, path) in enumerate(args.adapter):
        if index == 0:
            model = PeftModel.from_pretrained(model, path, adapter_name=name)
        else:
            model.load_adapter(path, adapter_name=name)
    model.eval()
    adapters = dict(args.adapter)
    with torch.inference_mode():
        for row in rows:
            if adapters:
                model.set_adapter("shared" if "shared" in adapters else row["user"])
            messages = row["messages"]
            if args.profile_card:
                profile = f"The user prefers workouts {USERS[row['user']]} if that time is free."
                messages = [{"role": "user", "content": profile + "\n" + messages[0]["content"]}]
            batch = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)
            tokens = model.generate(**batch, max_new_tokens=8, do_sample=False)
            answer = tokenizer.decode(tokens[0, batch["input_ids"].shape[1] :], skip_special_tokens=True)
            yield {"id": row["id"], "answer": answer.strip()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--model", help="Run inference first when a base checkpoint is supplied")
    parser.add_argument("--adapter", nargs=2, action="append", default=[], metavar=("NAME", "PATH"))
    parser.add_argument("--profile-card", action="store_true")
    args = parser.parse_args()
    names = [name for name, _ in args.adapter]
    if names and (
        not args.model or len(set(names)) != len(names) or (set(names) != {"shared"} and set(names) != set(USERS))
    ):
        parser.error("Specify a model and either a shared adapter or one adapter per user.")
    rows = read_rows(args.cases)
    if args.model:
        write_rows(args.predictions, predict(args, rows))
    totals = grade(rows, read_rows(args.predictions))
    report = {}
    for group, counts in sorted(totals.items()):
        n = counts["n"]
        report[group] = {
            "n": n,
            "preferred": counts["preferred"] / n,
            "feasible": counts["feasible"] / n,
            "invalid": counts["invalid"] / n,
        }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
