"""Generate synthetic coach choices, labels, and configs derived from Halo's recipe.

Clean shared split: ``train_shared.jsonl`` holds only user-agnostic calendar
examples (no ``User: u1|u2`` and no preference-conflict labels). Preference and
conflict personalization live only in ``train_u1`` / ``train_u2``.

``--hard-holdout-v1`` expands denser train times, conflict-heavy mixes, Token
Factory paraphrases (surface only), and a locked ``holdout_hard.jsonl``
(128/user) with times disjoint from train. Labels always come from the oracle
below — never from the teacher model.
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

# hard-holdout-v1: ~500 shared / ~1000 per user; ≥50% preference_blocked on user+holdout.
HARD_SHARED_MIX = {
    "both_free": 300,
    "both_busy": 200,
}
HARD_USER_MIX = {
    "preference_blocked": 520,
    "preferred_only": 80,
    "both_free": 240,
    "both_busy": 160,
}
HARD_HOLDOUT_MIX = {
    "preference_blocked": 64,
    "preferred_only": 16,
    "both_free": 32,
    "both_busy": 16,
}

DEFAULT_CALENDAR_TEMPLATE = "Before work at {early}: {before_status}. After work at {late}: {after_status}."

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


def _format_calendar(template: str, early: str, late: str, available: dict) -> str:
    return template.format(
        early=early,
        late=late,
        before_status="free" if available["before work"] else "busy",
        after_status="free" if available["after work"] else "busy",
    )


def _build_row(
    split,
    index,
    user,
    preference,
    early,
    late,
    available,
    plans,
    rng,
    *,
    tag_user: bool,
    requests: tuple[str, ...] | list[str] | None = None,
    calendar_templates: tuple[str, ...] | list[str] | None = None,
):
    details = {
        "before work": f"{early} before work",
        "after work": f"{late} after work",
        "no available slot": "No available slot",
    }
    options = "\n".join(f"{key}. {details[plan]}" for key, plan in zip(CHOICES, plans, strict=False))
    templates = list(calendar_templates) if calendar_templates else [DEFAULT_CALENDAR_TEMPLATE]
    calendar = _format_calendar(rng.choice(templates), early, late, available)
    feasible = [plan for plan, free in available.items() if free] or ["no available slot"]
    best = _best_plan(available, preference)
    pool = requests if requests is not None else REQUESTS[split]
    if split == "train" or (isinstance(pool, (list, tuple)) and len(pool) > 1):
        request = rng.choice(tuple(pool))
    else:
        request = pool[0] if isinstance(pool, (list, tuple)) else pool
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


def _emit_mix(
    mix,
    before,
    after,
    rng,
    *,
    tag_user: bool,
    user: str,
    preference: str,
    id_prefix: str,
    requests: tuple[str, ...] | list[str] | None = None,
    calendar_templates: tuple[str, ...] | list[str] | None = None,
):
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
                    requests=requests,
                    calendar_templates=calendar_templates,
                )
            )
            index += 1
    rng.shuffle(rows)
    for index, row in enumerate(rows):
        row["id"] = f"{id_prefix}/{index}/{row['user']}"
    return rows


def make_shared_train(before, after, rng, *, mix=None, requests=None, calendar_templates=None):
    """User-agnostic shared train: no User:u1|u2 tag; no conflict personalization."""
    return _emit_mix(
        mix or SHARED_MIX,
        before,
        after,
        rng,
        tag_user=False,
        user="shared",
        preference=SHARED_CONVENTION_PREFERENCE,
        id_prefix="train_shared",
        requests=requests,
        calendar_templates=calendar_templates,
    )


def make_user_train(
    user: str,
    preference: str,
    before,
    after,
    rng,
    *,
    mix=None,
    requests=None,
    calendar_templates=None,
):
    """Per-user personalization train: User tag + conflict / preference slices."""
    return _emit_mix(
        mix or USER_MIX,
        before,
        after,
        rng,
        tag_user=True,
        user=user,
        preference=preference,
        id_prefix=f"train_{user}",
        requests=requests,
        calendar_templates=calendar_templates,
    )


def make_hard_holdout(user: str, preference: str, before, after, rng, *, requests, calendar_templates):
    """Locked hard holdout for one user (128 rows); times must be disjoint from train."""
    return _emit_mix(
        HARD_HOLDOUT_MIX,
        before,
        after,
        rng,
        tag_user=True,
        user=user,
        preference=preference,
        id_prefix=f"holdout_hard/{user}",
        requests=requests,
        calendar_templates=calendar_templates,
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


def _load_paraphrases(path: Path) -> dict:
    payload = json.loads(path.read_text())
    for key in ("train_requests", "holdout_requests", "calendar_templates"):
        if key not in payload or not payload[key]:
            raise SystemExit(f"paraphrases file missing {key}: {path}")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", type=Path, help="Official Halo Qwen3 LoRA recipe to copy")
    parser.add_argument(
        "--hard-holdout-v1",
        action="store_true",
        help="Emit denser conflict-heavy train + locked holdout_hard.jsonl (128/user)",
    )
    parser.add_argument(
        "--paraphrases",
        type=Path,
        default=None,
        help="TF paraphrase JSON from generate_tf_paraphrases.py (required with --hard-holdout-v1)",
    )
    args = parser.parse_args()
    workspace = Path(os.path.relpath(Path(__file__).resolve().parent))
    data = workspace / "data"
    data.mkdir(exist_ok=True)

    if args.hard_holdout_v1:
        if args.paraphrases is None:
            args.paraphrases = data / "tf_paraphrases_v1.json"
        paraphrases = _load_paraphrases(args.paraphrases)
        train_requests = tuple(paraphrases["train_requests"])
        holdout_requests = tuple(paraphrases["holdout_requests"])
        calendar_templates = tuple(paraphrases["calendar_templates"])

        # 2× denser than the original 8×8 :00/:30 grid; holdout uses disjoint :05/:25 offsets.
        train_before = (
            "06:00",
            "06:20",
            "06:30",
            "06:40",
            "07:00",
            "07:20",
            "07:30",
            "07:40",
            "08:00",
            "08:20",
            "08:30",
            "08:40",
            "09:00",
            "09:20",
            "09:30",
            "09:40",
        )
        train_after = (
            "16:00",
            "16:20",
            "16:30",
            "16:40",
            "17:00",
            "17:20",
            "17:30",
            "17:40",
            "18:00",
            "18:20",
            "18:30",
            "18:40",
            "19:00",
            "19:20",
            "19:30",
            "19:40",
        )
        holdout_before = (
            "06:05",
            "06:25",
            "06:45",
            "07:05",
            "07:25",
            "07:45",
            "08:05",
            "08:25",
        )
        holdout_after = (
            "16:05",
            "16:25",
            "16:45",
            "17:05",
            "17:25",
            "17:45",
            "18:05",
            "18:25",
        )
        train_set = set(itertools.product(train_before, train_after))
        holdout_set = set(itertools.product(holdout_before, holdout_after))
        overlap = train_set & holdout_set
        if overlap:
            raise SystemExit(f"train/holdout time overlap: {sorted(overlap)[:5]}")

        shared = make_shared_train(
            train_before,
            train_after,
            random.Random(41),
            mix=HARD_SHARED_MIX,
            requests=train_requests,
            calendar_templates=calendar_templates,
        )
        user_rows = {
            user: make_user_train(
                user,
                preference,
                train_before,
                train_after,
                random.Random(41 + i),
                mix=HARD_USER_MIX,
                requests=train_requests,
                calendar_templates=calendar_templates,
            )
            for i, (user, preference) in enumerate(USERS.items(), start=1)
        }
        holdout_rows = []
        for i, (user, preference) in enumerate(USERS.items(), start=1):
            holdout_rows.extend(
                make_hard_holdout(
                    user,
                    preference,
                    holdout_before,
                    holdout_after,
                    random.Random(91 + i),
                    requests=holdout_requests,
                    calendar_templates=calendar_templates,
                )
            )

        # Keep small original-styledev for smoke; hard eval is holdout_hard.jsonl.
        periods_dev = (("06:15", "07:15", "08:15", "09:15"), ("16:15", "17:15", "18:15", "19:15"))
        periods_test = (("06:45", "07:45", "08:45", "09:45"), ("16:45", "17:45", "18:45", "19:45"))
        dev = list(make_rows("dev", *periods_dev, random.Random(32)))
        test = list(make_rows("test", *periods_test, random.Random(33)))

        write_rows(data / "dev.jsonl", dev)
        write_rows(data / "test.jsonl", test)
        write_rows(data / "holdout_hard.jsonl", holdout_rows)
        write_rows(data / "train_shared.jsonl", (_sft_messages(row) for row in shared))
        for user in USERS:
            write_rows(data / f"train_{user}.jsonl", (_sft_messages(row) for row in user_rows[user]))
        meta = [_meta(row, "shared") for row in shared]
        for user in USERS:
            meta.extend(_meta(row, user) for row in user_rows[user])
        meta.extend(_meta(row, "holdout_hard") for row in holdout_rows)
        write_rows(data / "train_meta.jsonl", meta)

        def mix_counts(rows):
            return dict(Counter(row["slice"] for row in rows))

        holdout_by_user = {user: [row for row in holdout_rows if row["user"] == user] for user in USERS}
        sys.stdout.write(
            json.dumps(
                {
                    "mode": "hard-holdout-v1",
                    "paraphrases": str(args.paraphrases),
                    "shared_n": len(shared),
                    "shared_slices": mix_counts(shared),
                    "shared_has_user_tag": any("User: u" in row["messages"][0]["content"] for row in shared),
                    "u1_n": len(user_rows["u1"]),
                    "u1_slices": mix_counts(user_rows["u1"]),
                    "u2_n": len(user_rows["u2"]),
                    "u2_slices": mix_counts(user_rows["u2"]),
                    "holdout_hard_n": len(holdout_rows),
                    "holdout_hard_per_user": {u: len(holdout_by_user[u]) for u in USERS},
                    "holdout_hard_slices": {u: mix_counts(holdout_by_user[u]) for u in USERS},
                    "train_time_pairs": len(train_set),
                    "holdout_time_pairs": len(holdout_set),
                    "time_overlap": 0,
                    "n_train_requests": len(train_requests),
                    "n_holdout_requests": len(holdout_requests),
                    "n_calendar_templates": len(calendar_templates),
                    "shared_mix": HARD_SHARED_MIX,
                    "user_mix": HARD_USER_MIX,
                    "holdout_mix": HARD_HOLDOUT_MIX,
                    "dev_n": len(dev),
                    "test_n": len(test),
                },
                indent=2,
            )
            + "\n"
        )
        return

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
