"""Generate synthetic coach choices, labels, and configs derived from Halo's recipe."""

import argparse
import itertools
import json
import os
import random
from pathlib import Path

USERS = {"u1": "before work", "u2": "after work"}
CHOICES = ("A", "B", "C")
REQUESTS = {
    "train": ("Pick my workout slot.", "When should I fit in a workout?"),
    "dev": ("Choose a time for today's session.",),
    "test": ("Where should the workout go on my calendar?",),
}

# Conflict-weighted train mix (labeled rows, both users). Midpoint of 256–384.
TRAIN_TOTAL = 320
TRAIN_MIX = {
    "preference_blocked": 160,  # 50%
    "both_busy": 48,  # 15%
    "both_free": 80,  # 25%
    "preferred_only": 32,  # 10%
}


def write_rows(path, rows):
    with path.open("w") as output:
        for row in rows:
            output.write(json.dumps(row) + "\n")


def _availability_for_slice(slice_name, preference):
    """Return free/busy flags that realize slice_name for this user's preference."""
    other = "after work" if preference == "before work" else "before work"
    if slice_name == "both_free":
        return {"before work": True, "after work": True}
    if slice_name == "both_busy":
        return {"before work": False, "after work": False}
    if slice_name == "preference_blocked":
        return {preference: False, other: True}
    if slice_name == "preferred_only":
        return {preference: True, other: False}
    raise ValueError(slice_name)


def _build_row(split, index, user, preference, early, late, available, plans, rng):
    details = {
        "before work": f"{early} before work",
        "after work": f"{late} after work",
        "no available slot": "No available slot",
    }
    options = "\n".join(f"{key}. {details[plan]}" for key, plan in zip(CHOICES, plans, strict=False))
    calendar = f"Before work at {early}: {'free' if available['before work'] else 'busy'}. "
    calendar += f"After work at {late}: {'free' if available['after work'] else 'busy'}."
    feasible = [plan for plan, free in available.items() if free] or ["no available slot"]
    best = preference if available[preference] else feasible[0]
    request = rng.choice(REQUESTS[split]) if split == "train" else REQUESTS[split][0]
    content = f"User: {user}\n{calendar}\n{request}\n{options}\nAnswer with A, B, or C only."
    slice_name = (
        "both_free"
        if len(feasible) > 1
        else "both_busy"
        if feasible == ["no available slot"]
        else "preference_blocked"
        if not available[preference]
        else "preferred_only"
    )
    return {
        "id": f"{split}/{index}/{user}",
        "user": user,
        "messages": [{"role": "user", "content": content}],
        "expected": CHOICES[plans.index(best)],
        "feasible": [CHOICES[plans.index(plan)] for plan in feasible],
        "slice": slice_name,
    }


def make_rows(split, before, after, rng):
    """Original grid generator — used for fixeddev/test so scores stay comparable."""
    slots = itertools.product(before, after)
    for index, (early, late) in enumerate(slots):
        available = {
            "before work": index % 4 != 2,
            "after work": index % 4 != 3,
        }
        if index % 12 == 11:
            available = dict.fromkeys(available, False)
        plans = ["before work", "after work", "no available slot"]
        rng.shuffle(plans)
        for user, preference in USERS.items():
            yield _build_row(split, index, user, preference, early, late, available, plans, rng)


def make_train_weighted(before, after, rng):
    """Rule-only conflict-weighted train set with the settled mix."""
    assert sum(TRAIN_MIX.values()) == TRAIN_TOTAL
    times = list(itertools.product(before, after))
    rng.shuffle(times)
    time_cycle = itertools.cycle(times)
    rows = []
    index = 0
    for slice_name, count in TRAIN_MIX.items():
        if count % 2:
            raise ValueError(f"{slice_name} count must be even so both users get equal rows")
        per_user = count // 2
        for user, preference in USERS.items():
            for _ in range(per_user):
                early, late = next(time_cycle)
                available = _availability_for_slice(slice_name, preference)
                plans = ["before work", "after work", "no available slot"]
                rng.shuffle(plans)
                rows.append(_build_row("train", index, user, preference, early, late, available, plans, rng))
                index += 1
    rng.shuffle(rows)
    for index, row in enumerate(rows):
        row["id"] = f"train/{index}/{row['user']}"
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", type=Path, help="Official Halo Qwen3 LoRA recipe to copy")
    args = parser.parse_args()
    workspace = Path(os.path.relpath(Path(__file__).resolve().parent))
    data = workspace / "data"
    data.mkdir(exist_ok=True)
    periods = {
        "train": (
            ("06:00", "06:30", "07:00", "07:30", "08:00", "08:30", "09:00", "09:30"),
            ("16:00", "16:30", "17:00", "17:30", "18:00", "18:30", "19:00", "19:30"),
        ),
        "dev": (("06:15", "07:15", "08:15", "09:15"), ("16:15", "17:15", "18:15", "19:15")),
        "test": (("06:45", "07:45", "08:45", "09:45"), ("16:45", "17:45", "18:45", "19:45")),
    }
    # Dev/test seeds match the original enumerate(periods) offsets:dev=32, test=33.
    rows = {
        "dev": list(make_rows("dev", *periods["dev"], random.Random(32))),
        "test": list(make_rows("test", *periods["test"], random.Random(33))),
        "train": make_train_weighted(*periods["train"], random.Random(31)),
    }
    for split in ("dev", "test"):
        write_rows(data / f"{split}.jsonl", rows[split])
    for name in ("shared", *USERS):
        write_rows(
            data / f"train_{name}.jsonl",
            (
                {"messages": row["messages"] + [{"role": "assistant", "content": row["expected"]}]}
                for row in rows["train"]
                if name == "shared" or row["user"] == name
            ),
        )
    write_rows(
        data / "train_meta.jsonl",
        (
            {
                "id": row["id"],
                "user": row["user"],
                "expected": row["expected"],
                "feasible": row["feasible"],
                "slice": row["slice"],
            }
            for row in rows["train"]
        ),
    )

    if args.template:
        import yaml  # noqa: PLC0415

        recipe = yaml.safe_load(args.template.read_text())
        configs = workspace / "configs"
        configs.mkdir(exist_ok=True)
        for name in ("smoke", "shared", *USERS):
            training_group = "u1" if name == "smoke" else name
            config = dict(
                recipe,
                dataset=[f"./{data / f'train_{training_group}.jsonl'}"],
                output_dir=str(workspace / "runs" / name),
                lora_r=8,
                lora_alpha=16,
                max_length=512,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=1,
                max_steps=3 if name == "smoke" else -1,
                num_train_epochs=2,
                train_on_completions_only=True,
                packing=False,
                padding_free=False,
                eval_strategy="no",
                save_strategy="steps" if name == "smoke" else "epoch",
                report_to="none",
                logging_steps=1,
                seed=31,
            )
            if name == "smoke":
                config["save_steps"] = 3
            with (configs / f"{name}.yaml").open("w") as output:
                yaml.safe_dump(config, output, sort_keys=False)


if __name__ == "__main__":
    main()
