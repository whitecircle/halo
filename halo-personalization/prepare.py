"""Generate synthetic coach choices, labels, and configs derived from Halo's recipe.

Clean shared split: ``train_shared.jsonl`` holds only user-agnostic calendar
examples (no ``User: u1|u2`` and no preference-conflict labels). Preference and
conflict personalization live only in ``train_u1`` / ``train_u2``.
"""

import argparse
import itertools
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

USERS = {"u1": "before work", "u2": "after work"}
CHOICES = ("A", "B", "C")
REQUESTS = {
    "train": ("Pick my workout slot.", "When should I fit in a workout?"),
    "dev": ("Choose a time for today's session.",),
    "test": ("Where should the workout go on my calendar?",),
}

# Shared: user-agnostic only. both_free uses a fixed calendar convention
# (before work when both slots are free), not a personal preference.
SHARED_MIX = {
    "both_free": 96,
    "both_busy": 64,
}

# Per-user personalization: conflict + preference-labeled both_free / both_busy.
USER_MIX = {
    "preference_blocked": 80,
    "preferred_only": 16,
    "both_free": 40,
    "both_busy": 24,
}

# Agnostic shared labels both_free with this fixed convention.
SHARED_CONVENTION_PREFERENCE = "before work"


def write_rows(path, rows):
    with path.open("w") as output:
        for row in rows:
            output.write(json.dumps(row) + "\n")


def _availability_for_slice(slice_name, preference):
    """Return free/busy flags that realize slice_name for this preference."""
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


def _best_plan(available, preference):
    """Preferred slot when free, otherwise any free slot, else no available slot."""
    feasible = [plan for plan, free in available.items() if free] or ["no available slot"]
    return preference if available.get(preference) else feasible[0]


def _slice_name(available, preference):
    feasible = [plan for plan, free in available.items() if free]
    if len(feasible) > 1:
        return "both_free"
    if not feasible:
        return "both_busy"
    if preference is not None and not available[preference]:
        return "preference_blocked"
    return "preferred_only"


def _build_row(split, index, user, preference, early, late, available, plans, rng, *, tag_user: bool):
    details = {
        "before work": f"{early} before work",
        "after work": f"{late} after work",
        "no available slot": "No available slot",
    }
    options = "\n".join(f"{key}. {details[plan]}" for key, plan in zip(CHOICES, plans, strict=False))
    calendar = f"Before work at {early}: {'free' if available['before work'] else 'busy'}. "
    calendar += f"After work at {late}: {'free' if available['after work'] else 'busy'}."
    feasible = [plan for plan, free in available.items() if free] or ["no available slot"]
    best = _best_plan(available, preference)
    request = rng.choice(REQUESTS[split]) if split == "train" else REQUESTS[split][0]
    header = f"User: {user}\n" if tag_user else ""
    content = f"{header}{calendar}\n{request}\n{options}\nAnswer with A, B, or C only."
    return {
        "id": f"{split}/{index}/{user if tag_user else 'shared'}",
        "user": user if tag_user else "shared",
        "messages": [{"role": "user", "content": content}],
        "expected": CHOICES[plans.index(best)],
        "feasible": [CHOICES[plans.index(plan)] for plan in feasible],
        "slice": _slice_name(available, preference if tag_user else None),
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
            yield _build_row(split, index, user, preference, early, late, available, plans, rng, tag_user=True)


def _emit_mix(mix, before, after, rng, *, tag_user: bool, user: str, preference: str, id_prefix: str):
    times = list(itertools.product(before, after))
    rng.shuffle(times)
    time_cycle = itertools.cycle(times)
    rows = []
    index = 0
    for slice_name, count in mix.items():
        for _ in range(count):
            early, late = next(time_cycle)
            available = _availability_for_slice(slice_name, preference)
            plans = ["before work", "after work", "no available slot"]
            rng.shuffle(plans)
            rows.append(
                _build_row(
                    "train",
                    index,
                    user,
                    preference,
                    early,
                    late,
                    available,
                    plans,
                    rng,
                    tag_user=tag_user,
                )
            )
            index += 1
    rng.shuffle(rows)
    for index, row in enumerate(rows):
        row["id"] = f"{id_prefix}/{index}/{row['user']}"
    return rows


def make_shared_train(before, after, rng):
    """User-agnostic shared train: no User:u1|u2 tag; no conflict personalization."""
    return _emit_mix(
        SHARED_MIX,
        before,
        after,
        rng,
        tag_user=False,
        user="shared",
        preference=SHARED_CONVENTION_PREFERENCE,
        id_prefix="train_shared",
    )


def make_user_train(user: str, preference: str, before, after, rng):
    """Per-user personalization train: User tag + conflict / preference slices."""
    return _emit_mix(
        USER_MIX,
        before,
        after,
        rng,
        tag_user=True,
        user=user,
        preference=preference,
        id_prefix=f"train_{user}",
    )


def _sft_messages(row):
    return {"messages": row["messages"] + [{"role": "assistant", "content": row["expected"]}]}


def _meta(row, split):
    return {
        "id": row["id"],
        "user": row["user"],
        "expected": row["expected"],
        "feasible": row["feasible"],
        "slice": row["slice"],
        "split": split,
    }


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
    shared = make_shared_train(*periods["train"], random.Random(31))
    user_rows = {
        user: make_user_train(user, preference, *periods["train"], random.Random(31 + i))
        for i, (user, preference) in enumerate(USERS.items(), start=1)
    }
    dev = list(make_rows("dev", *periods["dev"], random.Random(32)))
    test = list(make_rows("test", *periods["test"], random.Random(33)))

    write_rows(data / "dev.jsonl", dev)
    write_rows(data / "test.jsonl", test)
    write_rows(data / "train_shared.jsonl", (_sft_messages(row) for row in shared))
    for user in USERS:
        write_rows(data / f"train_{user}.jsonl", (_sft_messages(row) for row in user_rows[user]))
    meta = [_meta(row, "shared") for row in shared]
    for user in USERS:
        meta.extend(_meta(row, user) for row in user_rows[user])
    write_rows(data / "train_meta.jsonl", meta)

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

    def mix_counts(rows):
        return dict(Counter(row["slice"] for row in rows))

    sys.stdout.write(
        json.dumps(
            {
                "shared_n": len(shared),
                "shared_slices": mix_counts(shared),
                "shared_has_user_tag": any("User: u" in row["messages"][0]["content"] for row in shared),
                "u1_n": len(user_rows["u1"]),
                "u1_slices": mix_counts(user_rows["u1"]),
                "u2_n": len(user_rows["u2"]),
                "u2_slices": mix_counts(user_rows["u2"]),
                "dev_n": len(dev),
                "test_n": len(test),
                "shared_mix": SHARED_MIX,
                "user_mix": USER_MIX,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
