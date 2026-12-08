"""Generate synthetic coach choices, labels, and configs derived from Halo's recipe.

Clean shared split: ``train_shared.jsonl`` holds only user-agnostic calendar
examples (no ``User: u1|u2`` and no preference-conflict labels). Preference and
conflict personalization live only in ``train_u1`` / ``train_u2``.

``--hard-holdout-v1`` expands denser train times, conflict-heavy mixes, Token
Factory paraphrases (surface only), and a locked ``holdout_hard.jsonl``.
Call ``build_hard_holdout_v2()`` for the v2 dataset (symmetric shared baseline,
≥70% preference_blocked, 256 holdout rows/user, mixed holdout requests).
Call ``build_hard_holdout_v3()`` for v3: strict preference_blocked (skip when the
preferred slot is busy), majority both_free, and holdout paraphrases in train.
Call ``build_hard_holdout_v4()`` for v4: same strict blocked + majority both_free,
plus after-first / multi-window calendars and none-first option boards so the
before-listed-first prior no longer softens u1.
Labels always come from the oracle below — never from the teacher model.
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

# hard-holdout-v2: shared teaches free-slot feasibility only (no both_free preference);
# ≥70% preference_blocked on user train + holdout; 256 holdout rows/user.
HARD_V2_SHARED_MIX = {
    "before_only": 200,
    "after_only": 200,
    "both_busy": 200,
}
HARD_V2_USER_MIX = {
    "preference_blocked": 750,
    "preferred_only": 50,
    "both_free": 150,
    "both_busy": 50,
}
HARD_V2_HOLDOUT_MIX = {
    "preference_blocked": 192,
    "preferred_only": 16,
    "both_free": 32,
    "both_busy": 16,
}

# hard-holdout-v3: shared still feasibility-only; preference_blocked is strict
# (expected = none when preferred busy); holdout majority both_free; 256/user.
HARD_V3_SHARED_MIX = {
    "before_only": 200,
    "after_only": 200,
    "both_busy": 200,
}
HARD_V3_USER_MIX = {
    "both_free": 450,
    "preference_blocked": 400,
    "preferred_only": 100,
    "both_busy": 50,
}
HARD_V3_HOLDOUT_MIX = {
    "both_free": 128,
    "preference_blocked": 96,
    "preferred_only": 16,
    "both_busy": 16,
}

# hard-holdout-v4: keep strict blocked + majority both_free; harden surfaces that
# help u1's before-prior (after-first / multi-window calendars, none-first boards).
HARD_V4_SHARED_MIX = {
    "before_only": 200,
    "after_only": 200,
    "both_busy": 200,
}
HARD_V4_USER_MIX = {
    "both_free": 500,
    "preference_blocked": 350,
    "preferred_only": 100,
    "both_busy": 50,
}
HARD_V4_HOLDOUT_MIX = {
    "both_free": 160,
    "preference_blocked": 64,
    "preferred_only": 16,
    "both_busy": 16,
}

DEFAULT_CALENDAR_TEMPLATE = "Before work at {early}: {before_status}. After work at {late}: {after_status}."

# v4 surface pool: after-first listing + midday distractor windows (not a choice).
V4_CALENDAR_TEMPLATES = (
    "Before work at {early}: {before_status}. After work at {late}: {after_status}.",
    "Morning workout at {early}: {before_status}. Evening session at {late}: {after_status}.",
    "After work at {late}: {after_status}. Before work at {early}: {before_status}.",
    "Evening session at {late}: {after_status}. Morning workout at {early}: {before_status}.",
    ("Before work at {early}: {before_status}. Midday at {mid}: {mid_status}. After work at {late}: {after_status}."),
    ("After work at {late}: {after_status}. Midday at {mid}: {mid_status}. Before work at {early}: {before_status}."),
    (
        "Evening session at {late}: {after_status}. Midday window {mid} is {mid_status}. "
        "Morning workout at {early}: {before_status}."
    ),
    (
        "Morning workout at {early}: {before_status}. Midday window {mid} is {mid_status}. "
        "Evening session at {late}: {after_status}."
    ),
)

# Agnostic shared labels both_free with this fixed convention (legacy / v1 only).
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
    if slice_name == "before_only":
        return {"before work": True, "after work": False}
    if slice_name == "after_only":
        return {"before work": False, "after work": True}
    if slice_name == "preference_blocked":
        return {preference: False, other: True}
    if slice_name == "preferred_only":
        return {preference: True, other: False}
    raise ValueError(slice_name)


def _best_plan(available, preference):
    """Preferred slot when free, otherwise any free slot, else no available slot."""
    feasible = [plan for plan, free in available.items() if free] or ["no available slot"]
    return preference if available.get(preference) else feasible[0]


def _oracle_plans(available, preference, *, strict_preference_blocked: bool):
    """Return (best, feasible_plans) for labeling.

    Strict preference_blocked: when the preferred slot is busy, expected is
    ``no available slot`` even if the other slot is free. The free non-preferred
    slot stays feasible-only so shared feasibility cannot preferred-hit.
    """
    free_plans = [plan for plan, free in available.items() if free]
    if strict_preference_blocked and not available.get(preference):
        feasible = list(dict.fromkeys(["no available slot", *free_plans]))
        return "no available slot", feasible
    feasible = free_plans or ["no available slot"]
    return _best_plan(available, preference), feasible


def _slice_name(available, preference):
    feasible = [plan for plan, free in available.items() if free]
    if len(feasible) > 1:
        return "both_free"
    if not feasible:
        return "both_busy"
    if preference is None:
        return "before_only" if feasible[0] == "before work" else "after_only"
    if not available[preference]:
        return "preference_blocked"
    return "preferred_only"


def _format_calendar(
    template: str,
    early: str,
    late: str,
    available: dict,
    *,
    mid: str = "12:30",
    mid_status: str = "busy",
) -> str:
    return template.format(
        early=early,
        late=late,
        mid=mid,
        before_status="free" if available["before work"] else "busy",
        after_status="free" if available["after work"] else "busy",
        mid_status=mid_status,
    )


def _mid_status_for_slice(available: dict) -> str:
    """Distractor midday: free when both workout slots are free, else busy."""
    if available.get("before work") and available.get("after work"):
        return "free"
    return "busy"


def _choose_plans(rng, *, none_first: bool) -> list[str]:
    """Option board. ``none_first`` pins the none distractor as letter A."""
    plans = ["before work", "after work", "no available slot"]
    if none_first:
        rest = ["before work", "after work"]
        rng.shuffle(rest)
        return ["no available slot", *rest]
    rng.shuffle(plans)
    return plans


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
    strict_preference_blocked: bool = False,
):
    details = {
        "before work": f"{early} before work",
        "after work": f"{late} after work",
        "no available slot": "No available slot",
    }
    options = "\n".join(f"{key}. {details[plan]}" for key, plan in zip(CHOICES, plans, strict=False))
    templates = list(calendar_templates) if calendar_templates else [DEFAULT_CALENDAR_TEMPLATE]
    calendar = _format_calendar(
        rng.choice(templates),
        early,
        late,
        available,
        mid_status=_mid_status_for_slice(available),
    )
    best, feasible = _oracle_plans(
        available,
        preference,
        strict_preference_blocked=strict_preference_blocked and tag_user,
    )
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
    strict_preference_blocked: bool = False,
    none_first_fraction: float = 0.0,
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
            none_first = none_first_fraction > 0 and rng.random() < none_first_fraction
            plans = _choose_plans(rng, none_first=none_first)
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
                    strict_preference_blocked=(strict_preference_blocked and slice_name == "preference_blocked"),
                )
            )
            index += 1
    rng.shuffle(rows)
    for index, row in enumerate(rows):
        row["id"] = f"{id_prefix}/{index}/{row['user']}"
    return rows


def make_shared_train(
    before,
    after,
    rng,
    *,
    mix=None,
    requests=None,
    calendar_templates=None,
    none_first_fraction: float = 0.0,
):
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
        none_first_fraction=none_first_fraction,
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
    strict_preference_blocked: bool = False,
    none_first_fraction: float = 0.0,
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
        strict_preference_blocked=strict_preference_blocked,
        none_first_fraction=none_first_fraction,
    )


def make_hard_holdout(
    user: str,
    preference: str,
    before,
    after,
    rng,
    *,
    requests,
    calendar_templates,
    mix=None,
    strict_preference_blocked: bool = False,
    none_first_fraction: float = 0.0,
):
    """Locked hard holdout for one user; times must be disjoint from train."""
    return _emit_mix(
        mix or HARD_HOLDOUT_MIX,
        before,
        after,
        rng,
        tag_user=True,
        user=user,
        preference=preference,
        id_prefix=f"holdout_hard/{user}",
        requests=requests,
        calendar_templates=calendar_templates,
        strict_preference_blocked=strict_preference_blocked,
        none_first_fraction=none_first_fraction,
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


def _dense_train_times():
    """2× denser than the original 8×8 :00/:30 grid."""
    before = (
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
    after = (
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
    return before, after


def _holdout_v1_times():
    before = ("06:05", "06:25", "06:45", "07:05", "07:25", "07:45", "08:05", "08:25")
    after = ("16:05", "16:25", "16:45", "17:05", "17:25", "17:45", "18:05", "18:25")
    return before, after


def _holdout_v2_times():
    """16×16 holdout grid on :05/:15/:25/:45 — disjoint from dense train clocks."""
    before = (
        "06:05",
        "06:15",
        "06:25",
        "06:45",
        "07:05",
        "07:15",
        "07:25",
        "07:45",
        "08:05",
        "08:15",
        "08:25",
        "08:45",
        "09:05",
        "09:15",
        "09:25",
        "09:45",
    )
    after = (
        "16:05",
        "16:15",
        "16:25",
        "16:45",
        "17:05",
        "17:15",
        "17:25",
        "17:45",
        "18:05",
        "18:15",
        "18:25",
        "18:45",
        "19:05",
        "19:15",
        "19:25",
        "19:45",
    )
    return before, after


def _mix_counts(rows):
    return dict(Counter(row["slice"] for row in rows))


def _expected_plan_text(row) -> str | None:
    content = row["messages"][0]["content"]
    needle = f"{row['expected']}. "
    for line in content.split("\n"):
        if line.startswith(needle):
            return line[len(needle) :].strip().lower()
    return None


def _option_a_text(row) -> str | None:
    for line in row["messages"][0]["content"].split("\n"):
        if line.startswith("A. "):
            return line[3:].strip().lower()
    return None


def _calendar_mentions_after_before_first(content: str) -> bool:
    """True when the calendar line lists after/evening before before/morning."""
    calendar = content.split("\n")[1] if content.startswith("User:") else content.split("\n")[0]
    lower = calendar.lower()
    after_positions = [lower.find(m) for m in ("after work", "evening") if m in lower]
    before_positions = [lower.find(m) for m in ("before work", "morning") if m in lower]
    if not after_positions or not before_positions:
        return False
    return min(after_positions) < min(before_positions)


def _surface_stats(rows) -> dict:
    n = len(rows) or 1
    after_first = sum(1 for row in rows if _calendar_mentions_after_before_first(row["messages"][0]["content"]))
    multi_window = sum(1 for row in rows if "midday" in row["messages"][0]["content"].lower())
    none_first = sum(1 for row in rows if (_option_a_text(row) or "").startswith("no available"))
    return {
        "n": len(rows),
        "after_first_calendar": after_first,
        "after_first_calendar_rate": after_first / n,
        "multi_window": multi_window,
        "multi_window_rate": multi_window / n,
        "none_first_board": none_first,
        "none_first_board_rate": none_first / n,
    }


def _preference_mirror(holdout_by_user: dict) -> dict:
    """Confirm u1/u2 both_free expected plans are mirrors (before vs after)."""
    out = {}
    for user, rows in holdout_by_user.items():
        bf = [row for row in rows if row["slice"] == "both_free"]
        texts = [_expected_plan_text(row) or "" for row in bf]
        before_n = sum(1 for text in texts if "before work" in text)
        after_n = sum(1 for text in texts if "after work" in text)
        none_n = sum(1 for text in texts if "no available" in text)
        pref = USERS[user]
        out[user] = {
            "both_free_n": len(bf),
            "expected_before": before_n,
            "expected_after": after_n,
            "expected_none": none_n,
            "user_pref": pref,
            "all_match_pref": (before_n == len(bf) if pref == "before work" else after_n == len(bf)),
        }
    return out


def _write_split_bundle(data: Path, *, shared, user_rows, holdout_rows, dev, test):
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


def build_hard_holdout_v2(
    *,
    workspace: Path | None = None,
    paraphrases_path: Path | None = None,
    write: bool = True,
) -> dict:
    """Build hard-holdout-v2 datasets; call from Python (no dedicated CLI flag).

    Symmetric shared baseline: ``before_only`` / ``after_only`` / ``both_busy`` only
    (no both_free before-work convention). User train and holdout are ≥70%
    ``preference_blocked``. Holdout is 256 rows/user with mixed TF request wording.
    """
    package_root = Path(__file__).resolve().parent
    root = Path(workspace) if workspace is not None else package_root
    data = root / "data"
    data.mkdir(exist_ok=True)
    # Paraphrases live with the package by default so a temp workspace still reuses them.
    paraphrases_path = paraphrases_path or (package_root / "data" / "tf_paraphrases_v1.json")
    paraphrases = _load_paraphrases(paraphrases_path)
    train_requests = tuple(paraphrases["train_requests"])
    holdout_only = tuple(paraphrases["holdout_requests"])
    # Mixed holdout pool: neutral train-style + alt/better holdout phrasing.
    mixed_holdout_requests = tuple(dict.fromkeys([*train_requests, *holdout_only]))
    calendar_templates = tuple(paraphrases["calendar_templates"])

    train_before, train_after = _dense_train_times()
    holdout_before, holdout_after = _holdout_v2_times()
    train_set = set(itertools.product(train_before, train_after))
    holdout_set = set(itertools.product(holdout_before, holdout_after))
    overlap = train_set & holdout_set
    if overlap:
        raise ValueError(f"train/holdout time overlap: {sorted(overlap)[:5]}")

    shared = make_shared_train(
        train_before,
        train_after,
        random.Random(51),
        mix=HARD_V2_SHARED_MIX,
        requests=train_requests,
        calendar_templates=calendar_templates,
    )
    if any(row["slice"] == "both_free" for row in shared):
        raise ValueError("v2 shared must not emit both_free rows")

    user_rows = {
        user: make_user_train(
            user,
            preference,
            train_before,
            train_after,
            random.Random(51 + i),
            mix=HARD_V2_USER_MIX,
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
                random.Random(101 + i),
                requests=mixed_holdout_requests,
                calendar_templates=calendar_templates,
                mix=HARD_V2_HOLDOUT_MIX,
            )
        )

    # Smoke grids on :10/:50 — unused by dense train or v2 holdout clocks.
    periods_dev = (("06:10", "07:10", "08:10", "09:10"), ("16:10", "17:10", "18:10", "19:10"))
    periods_test = (("06:50", "07:50", "08:50", "09:50"), ("16:50", "17:50", "18:50", "19:50"))
    dev = list(make_rows("dev", *periods_dev, random.Random(32)))
    test = list(make_rows("test", *periods_test, random.Random(33)))

    if write:
        _write_split_bundle(
            data,
            shared=shared,
            user_rows=user_rows,
            holdout_rows=holdout_rows,
            dev=dev,
            test=test,
        )

    holdout_by_user = {user: [row for row in holdout_rows if row["user"] == user] for user in USERS}
    for user, rows in holdout_by_user.items():
        if len(rows) != 256:
            raise ValueError(f"{user} holdout expected 256 rows, got {len(rows)}")
        blocked = sum(1 for row in rows if row["slice"] == "preference_blocked") / len(rows)
        if blocked < 0.70:
            raise ValueError(f"{user} holdout preference_blocked={blocked:.3f} < 0.70")
    for user, rows in user_rows.items():
        blocked = sum(1 for row in rows if row["slice"] == "preference_blocked") / len(rows)
        if blocked < 0.70:
            raise ValueError(f"{user} train preference_blocked={blocked:.3f} < 0.70")

    # On both_free, a before-work convention matches u1 and fights u2 — both still need a Δ
    # because shared v2 never trains both_free.
    both_free_vs_before = {}
    for user, rows in holdout_by_user.items():
        bf = [row for row in rows if row["slice"] == "both_free"]
        pref = USERS[user]
        # before-convention on both_free always picks before; u2 disagrees on every such row.
        both_free_vs_before[user] = {
            "n": len(bf),
            "user_pref": pref,
            "disagree_with_before_convention": len(bf) if pref != "before work" else 0,
        }

    summary = {
        "mode": "hard-holdout-v2",
        "paraphrases": str(paraphrases_path),
        "shared_n": len(shared),
        "shared_slices": _mix_counts(shared),
        "shared_has_user_tag": any("User: u" in row["messages"][0]["content"] for row in shared),
        "shared_has_both_free": any(row["slice"] == "both_free" for row in shared),
        "u1_n": len(user_rows["u1"]),
        "u1_slices": _mix_counts(user_rows["u1"]),
        "u2_n": len(user_rows["u2"]),
        "u2_slices": _mix_counts(user_rows["u2"]),
        "holdout_hard_n": len(holdout_rows),
        "holdout_hard_per_user": {u: len(holdout_by_user[u]) for u in USERS},
        "holdout_hard_slices": {u: _mix_counts(holdout_by_user[u]) for u in USERS},
        "both_free_vs_before_convention": both_free_vs_before,
        "train_time_pairs": len(train_set),
        "holdout_time_pairs": len(holdout_set),
        "time_overlap": 0,
        "n_train_requests": len(train_requests),
        "n_holdout_requests_mixed": len(mixed_holdout_requests),
        "n_calendar_templates": len(calendar_templates),
        "shared_mix": HARD_V2_SHARED_MIX,
        "user_mix": HARD_V2_USER_MIX,
        "holdout_mix": HARD_V2_HOLDOUT_MIX,
        "dev_n": len(dev),
        "test_n": len(test),
        "wrote": write,
        "kickoff": {
            "data": str(data / "holdout_hard.jsonl"),
            "modal_pipeline": "modal run modal_clean_shared_pipeline.py",
            "modal_residual": "modal run modal_clean_shared_residual.py",
            "modal_four_way": "modal run modal_clean_shared_four_way.py",
            "clear_stale_residual": (
                "modal volume rm -r halo-native-runs export/cw-stb-u1-residual-r8; "
                "modal volume rm -r halo-native-runs export/cw-stb-u2-residual-r8; "
                "modal volume rm -r halo-native-runs export/cw-stb-shared-clean-merged"
            ),
        },
    }
    return summary


def build_hard_holdout_v3(
    *,
    workspace: Path | None = None,
    paraphrases_path: Path | None = None,
    write: bool = True,
) -> dict:
    """Build hard-holdout-v3 datasets; call from Python (no dedicated CLI flag).

    Same symmetric shared mix as v2. ``preference_blocked`` uses a strict oracle
    (skip / none when preferred is busy). Holdout is majority ``both_free``.
    Train request pool includes former holdout-only paraphrases.
    """
    package_root = Path(__file__).resolve().parent
    root = Path(workspace) if workspace is not None else package_root
    data = root / "data"
    data.mkdir(exist_ok=True)
    paraphrases_path = paraphrases_path or (package_root / "data" / "tf_paraphrases_v1.json")
    paraphrases = _load_paraphrases(paraphrases_path)
    train_only = tuple(paraphrases["train_requests"])
    holdout_only = tuple(paraphrases["holdout_requests"])
    # Train every surface that holdout may draw, including "alternative time".
    train_requests = tuple(dict.fromkeys([*train_only, *holdout_only]))
    mixed_holdout_requests = train_requests
    calendar_templates = tuple(paraphrases["calendar_templates"])

    train_before, train_after = _dense_train_times()
    holdout_before, holdout_after = _holdout_v2_times()
    train_set = set(itertools.product(train_before, train_after))
    holdout_set = set(itertools.product(holdout_before, holdout_after))
    overlap = train_set & holdout_set
    if overlap:
        raise ValueError(f"train/holdout time overlap: {sorted(overlap)[:5]}")

    shared = make_shared_train(
        train_before,
        train_after,
        random.Random(61),
        mix=HARD_V3_SHARED_MIX,
        requests=train_only,
        calendar_templates=calendar_templates,
    )
    if any(row["slice"] == "both_free" for row in shared):
        raise ValueError("v3 shared must not emit both_free rows")

    user_rows = {
        user: make_user_train(
            user,
            preference,
            train_before,
            train_after,
            random.Random(61 + i),
            mix=HARD_V3_USER_MIX,
            requests=train_requests,
            calendar_templates=calendar_templates,
            strict_preference_blocked=True,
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
                random.Random(111 + i),
                requests=mixed_holdout_requests,
                calendar_templates=calendar_templates,
                mix=HARD_V3_HOLDOUT_MIX,
                strict_preference_blocked=True,
            )
        )

    periods_dev = (("06:10", "07:10", "08:10", "09:10"), ("16:10", "17:10", "18:10", "19:10"))
    periods_test = (("06:50", "07:50", "08:50", "09:50"), ("16:50", "17:50", "18:50", "19:50"))
    dev = list(make_rows("dev", *periods_dev, random.Random(32)))
    test = list(make_rows("test", *periods_test, random.Random(33)))

    if write:
        _write_split_bundle(
            data,
            shared=shared,
            user_rows=user_rows,
            holdout_rows=holdout_rows,
            dev=dev,
            test=test,
        )

    holdout_by_user = {user: [row for row in holdout_rows if row["user"] == user] for user in USERS}
    for user, rows in holdout_by_user.items():
        if len(rows) != 256:
            raise ValueError(f"{user} holdout expected 256 rows, got {len(rows)}")
        both_free_n = sum(1 for row in rows if row["slice"] == "both_free")
        if both_free_n != HARD_V3_HOLDOUT_MIX["both_free"]:
            raise ValueError(f"{user} holdout both_free={both_free_n}, expected {HARD_V3_HOLDOUT_MIX['both_free']}")
        blocked_rows = [row for row in rows if row["slice"] == "preference_blocked"]
        for row in blocked_rows:
            content = row["messages"][0]["content"]
            expected_plan = None
            for line in content.split("\n"):
                if line.startswith(f"{row['expected']}. "):
                    expected_plan = line[3:].strip().lower()
                    break
            if expected_plan is None or "no available" not in expected_plan:
                raise ValueError(f"{row['id']} strict preference_blocked expected none, got {expected_plan!r}")
            if len(row["feasible"]) < 2:
                raise ValueError(f"{row['id']} strict blocked needs feasible none+other, got {row['feasible']}")

    alt = "Is there an alternative time for my exercise?"
    if alt not in train_requests:
        raise ValueError("v3 train pool must include the holdout alternative-time paraphrase")
    alt_in_train = any(alt in row["messages"][0]["content"] for rows in user_rows.values() for row in rows)
    if not alt_in_train:
        raise ValueError("v3 user train emitted no alternative-time paraphrase rows")

    both_free_vs_before = {}
    for user, rows in holdout_by_user.items():
        bf = [row for row in rows if row["slice"] == "both_free"]
        pref = USERS[user]
        both_free_vs_before[user] = {
            "n": len(bf),
            "user_pref": pref,
            "disagree_with_before_convention": len(bf) if pref != "before work" else 0,
        }

    summary = {
        "mode": "hard-holdout-v3",
        "paraphrases": str(paraphrases_path),
        "strict_preference_blocked": True,
        "shared_n": len(shared),
        "shared_slices": _mix_counts(shared),
        "shared_has_user_tag": any("User: u" in row["messages"][0]["content"] for row in shared),
        "shared_has_both_free": any(row["slice"] == "both_free" for row in shared),
        "u1_n": len(user_rows["u1"]),
        "u1_slices": _mix_counts(user_rows["u1"]),
        "u2_n": len(user_rows["u2"]),
        "u2_slices": _mix_counts(user_rows["u2"]),
        "holdout_hard_n": len(holdout_rows),
        "holdout_hard_per_user": {u: len(holdout_by_user[u]) for u in USERS},
        "holdout_hard_slices": {u: _mix_counts(holdout_by_user[u]) for u in USERS},
        "both_free_vs_before_convention": both_free_vs_before,
        "train_time_pairs": len(train_set),
        "holdout_time_pairs": len(holdout_set),
        "time_overlap": 0,
        "n_train_requests": len(train_requests),
        "n_holdout_requests_mixed": len(mixed_holdout_requests),
        "n_calendar_templates": len(calendar_templates),
        "alternative_time_in_train_pool": True,
        "shared_mix": HARD_V3_SHARED_MIX,
        "user_mix": HARD_V3_USER_MIX,
        "holdout_mix": HARD_V3_HOLDOUT_MIX,
        "dev_n": len(dev),
        "test_n": len(test),
        "wrote": write,
        "kickoff": {
            "data": str(data / "holdout_hard.jsonl"),
            "modal_pipeline": "modal run modal_clean_shared_pipeline.py",
            "modal_residual": "modal run modal_clean_shared_residual.py",
            "modal_four_way": "modal run modal_clean_shared_four_way.py",
            "clear_stale_residual": (
                "modal volume rm -r halo-native-runs export/cw-stb-u1-residual-r8; "
                "modal volume rm -r halo-native-runs export/cw-stb-u2-residual-r8; "
                "modal volume rm -r halo-native-runs export/cw-stb-shared-clean-merged"
            ),
        },
    }
    return summary


def build_hard_holdout_v4(
    *,
    workspace: Path | None = None,
    paraphrases_path: Path | None = None,
    write: bool = True,
) -> dict:
    """Build hard-holdout-v4 datasets; call from Python (no dedicated CLI flag).

    Same strict ``preference_blocked`` and majority ``both_free`` as v3, plus
    after-first / multi-window calendars and none-first option boards so the
    before-listed-first prior does not soften u1 relative to u2.
    """
    package_root = Path(__file__).resolve().parent
    root = Path(workspace) if workspace is not None else package_root
    data = root / "data"
    data.mkdir(exist_ok=True)
    paraphrases_path = paraphrases_path or (package_root / "data" / "tf_paraphrases_v1.json")
    paraphrases = _load_paraphrases(paraphrases_path)
    train_only = tuple(paraphrases["train_requests"])
    holdout_only = tuple(paraphrases["holdout_requests"])
    train_requests = tuple(dict.fromkeys([*train_only, *holdout_only]))
    mixed_holdout_requests = train_requests
    # v4 calendars replace TF before-first-only templates.
    calendar_templates = V4_CALENDAR_TEMPLATES

    train_before, train_after = _dense_train_times()
    holdout_before, holdout_after = _holdout_v2_times()
    train_set = set(itertools.product(train_before, train_after))
    holdout_set = set(itertools.product(holdout_before, holdout_after))
    overlap = train_set & holdout_set
    if overlap:
        raise ValueError(f"train/holdout time overlap: {sorted(overlap)[:5]}")

    shared = make_shared_train(
        train_before,
        train_after,
        random.Random(71),
        mix=HARD_V4_SHARED_MIX,
        requests=train_only,
        calendar_templates=calendar_templates,
        none_first_fraction=0.25,
    )
    if any(row["slice"] == "both_free" for row in shared):
        raise ValueError("v4 shared must not emit both_free rows")

    user_rows = {
        user: make_user_train(
            user,
            preference,
            train_before,
            train_after,
            random.Random(71 + i),
            mix=HARD_V4_USER_MIX,
            requests=train_requests,
            calendar_templates=calendar_templates,
            strict_preference_blocked=True,
            none_first_fraction=0.35,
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
                random.Random(121 + i),
                requests=mixed_holdout_requests,
                calendar_templates=calendar_templates,
                mix=HARD_V4_HOLDOUT_MIX,
                strict_preference_blocked=True,
                none_first_fraction=0.55,
            )
        )

    periods_dev = (("06:10", "07:10", "08:10", "09:10"), ("16:10", "17:10", "18:10", "19:10"))
    periods_test = (("06:50", "07:50", "08:50", "09:50"), ("16:50", "17:50", "18:50", "19:50"))
    dev = list(make_rows("dev", *periods_dev, random.Random(32)))
    test = list(make_rows("test", *periods_test, random.Random(33)))

    if write:
        _write_split_bundle(
            data,
            shared=shared,
            user_rows=user_rows,
            holdout_rows=holdout_rows,
            dev=dev,
            test=test,
        )

    holdout_by_user = {user: [row for row in holdout_rows if row["user"] == user] for user in USERS}
    for user, rows in holdout_by_user.items():
        if len(rows) != 256:
            raise ValueError(f"{user} holdout expected 256 rows, got {len(rows)}")
        both_free_n = sum(1 for row in rows if row["slice"] == "both_free")
        if both_free_n != HARD_V4_HOLDOUT_MIX["both_free"]:
            raise ValueError(f"{user} holdout both_free={both_free_n}, expected {HARD_V4_HOLDOUT_MIX['both_free']}")
        if both_free_n / len(rows) < 0.5:
            raise ValueError(f"{user} holdout both_free rate {both_free_n / len(rows):.3f} < 0.5")
        blocked_rows = [row for row in rows if row["slice"] == "preference_blocked"]
        for row in blocked_rows:
            expected_plan = _expected_plan_text(row)
            if expected_plan is None or "no available" not in expected_plan:
                raise ValueError(f"{row['id']} strict preference_blocked expected none, got {expected_plan!r}")
            if len(row["feasible"]) < 2:
                raise ValueError(f"{row['id']} strict blocked needs feasible none+other, got {row['feasible']}")

    alt = "Is there an alternative time for my exercise?"
    if alt not in train_requests:
        raise ValueError("v4 train pool must include the holdout alternative-time paraphrase")
    alt_in_train = any(alt in row["messages"][0]["content"] for rows in user_rows.values() for row in rows)
    if not alt_in_train:
        raise ValueError("v4 user train emitted no alternative-time paraphrase rows")

    mirror = _preference_mirror(holdout_by_user)
    for user, stats in mirror.items():
        if not stats["all_match_pref"]:
            raise ValueError(f"{user} both_free expected plans do not match preference: {stats}")
    if mirror["u1"]["expected_before"] != mirror["u2"]["expected_after"]:
        raise ValueError(f"u1/u2 both_free preference mirror broken: {mirror}")

    holdout_surfaces = {user: _surface_stats(rows) for user, rows in holdout_by_user.items()}
    for user, stats in holdout_surfaces.items():
        if stats["after_first_calendar"] < 1:
            raise ValueError(f"{user} holdout missing after-first calendars")
        if stats["multi_window"] < 1:
            raise ValueError(f"{user} holdout missing multi-window calendars")
        if stats["none_first_board"] < 1:
            raise ValueError(f"{user} holdout missing none-first option boards")

    both_free_vs_before = {}
    for user, rows in holdout_by_user.items():
        bf = [row for row in rows if row["slice"] == "both_free"]
        pref = USERS[user]
        both_free_vs_before[user] = {
            "n": len(bf),
            "user_pref": pref,
            "disagree_with_before_convention": len(bf) if pref != "before work" else 0,
        }

    summary = {
        "mode": "hard-holdout-v4",
        "paraphrases": str(paraphrases_path),
        "strict_preference_blocked": True,
        "calendar_templates": list(calendar_templates),
        "shared_n": len(shared),
        "shared_slices": _mix_counts(shared),
        "shared_has_user_tag": any("User: u" in row["messages"][0]["content"] for row in shared),
        "shared_has_both_free": any(row["slice"] == "both_free" for row in shared),
        "u1_n": len(user_rows["u1"]),
        "u1_slices": _mix_counts(user_rows["u1"]),
        "u2_n": len(user_rows["u2"]),
        "u2_slices": _mix_counts(user_rows["u2"]),
        "holdout_hard_n": len(holdout_rows),
        "holdout_hard_per_user": {u: len(holdout_by_user[u]) for u in USERS},
        "holdout_hard_slices": {u: _mix_counts(holdout_by_user[u]) for u in USERS},
        "holdout_surfaces": holdout_surfaces,
        "preference_mirror": mirror,
        "both_free_vs_before_convention": both_free_vs_before,
        "train_time_pairs": len(train_set),
        "holdout_time_pairs": len(holdout_set),
        "time_overlap": 0,
        "n_train_requests": len(train_requests),
        "n_holdout_requests_mixed": len(mixed_holdout_requests),
        "n_calendar_templates": len(calendar_templates),
        "alternative_time_in_train_pool": True,
        "shared_mix": HARD_V4_SHARED_MIX,
        "user_mix": HARD_V4_USER_MIX,
        "holdout_mix": HARD_V4_HOLDOUT_MIX,
        "none_first_fraction_train": 0.35,
        "none_first_fraction_holdout": 0.55,
        "dev_n": len(dev),
        "test_n": len(test),
        "wrote": write,
        "kickoff": {
            "data": str(data / "holdout_hard.jsonl"),
            "modal_pipeline": "modal run modal_clean_shared_pipeline.py",
            "modal_residual": "modal run modal_clean_shared_residual.py",
            "modal_four_way": "modal run modal_clean_shared_four_way.py",
            "clear_stale_residual": (
                "modal volume rm -r halo-native-runs export/cw-stb-u1-residual-r8; "
                "modal volume rm -r halo-native-runs export/cw-stb-u2-residual-r8; "
                "modal volume rm -r halo-native-runs export/cw-stb-shared-clean-merged"
            ),
        },
    }
    return summary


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

        train_before, train_after = _dense_train_times()
        holdout_before, holdout_after = _holdout_v1_times()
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

        _write_split_bundle(
            data,
            shared=shared,
            user_rows=user_rows,
            holdout_rows=holdout_rows,
            dev=dev,
            test=test,
        )

        holdout_by_user = {user: [row for row in holdout_rows if row["user"] == user] for user in USERS}
        sys.stdout.write(
            json.dumps(
                {
                    "mode": "hard-holdout-v1",
                    "paraphrases": str(args.paraphrases),
                    "shared_n": len(shared),
                    "shared_slices": _mix_counts(shared),
                    "shared_has_user_tag": any("User: u" in row["messages"][0]["content"] for row in shared),
                    "u1_n": len(user_rows["u1"]),
                    "u1_slices": _mix_counts(user_rows["u1"]),
                    "u2_n": len(user_rows["u2"]),
                    "u2_slices": _mix_counts(user_rows["u2"]),
                    "holdout_hard_n": len(holdout_rows),
                    "holdout_hard_per_user": {u: len(holdout_by_user[u]) for u in USERS},
                    "holdout_hard_slices": {u: _mix_counts(holdout_by_user[u]) for u in USERS},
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

    sys.stdout.write(
        json.dumps(
            {
                "shared_n": len(shared),
                "shared_slices": _mix_counts(shared),
                "shared_has_user_tag": any("User: u" in row["messages"][0]["content"] for row in shared),
                "u1_n": len(user_rows["u1"]),
                "u1_slices": _mix_counts(user_rows["u1"]),
                "u2_n": len(user_rows["u2"]),
                "u2_slices": _mix_counts(user_rows["u2"]),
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
