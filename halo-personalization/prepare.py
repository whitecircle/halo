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
Call ``build_hard_holdout_v5()`` for v5: multi-day horizon calendars, a shared
facility rule with real preference×constraint tradeoffs, and distractor day-ahead
windows — complexity both users must learn (not a mix-only tweak).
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

# hard-holdout-v5: longer-horizon calendars + shared facility rule; policy_tradeoff
# rows are schedule both-free where the rule blocks only the preferred slot.
HARD_V5_SHARED_MIX = {
    "before_only": 200,
    "after_only": 200,
    "both_busy": 200,
}
HARD_V5_USER_MIX = {
    "both_free": 320,
    "policy_tradeoff": 280,
    "preference_blocked": 280,
    "preferred_only": 80,
    "both_busy": 40,
}
HARD_V5_HOLDOUT_MIX = {
    "both_free": 96,
    "policy_tradeoff": 80,
    "preference_blocked": 48,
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

# v5: multi-day horizons; tomorrow windows are distractors (not on the option board).
V5_CALENDAR_TEMPLATES = (
    (
        "Tomorrow before work at {early_tmr}: {before_tmr_status}. Tomorrow after work at {late_tmr}: {after_tmr_status}. "
        "Today after work at {late}: {after_status}. Today before work at {early}: {before_status}."
    ),
    (
        "Tomorrow after work at {late_tmr}: {after_tmr_status}. Tomorrow before work at {early_tmr}: {before_tmr_status}. "
        "Today before work at {early}: {before_status}. Today after work at {late}: {after_status}."
    ),
    (
        "Today midday at {mid}: {mid_status}. Tomorrow midday at {mid_tmr}: {mid_tmr_status}. "
        "Today before work at {early}: {before_status}. Today after work at {late}: {after_status}. "
        "Tomorrow before work at {early_tmr}: {before_tmr_status}. Tomorrow after work at {late_tmr}: {after_tmr_status}."
    ),
    (
        "Tomorrow midday at {mid_tmr}: {mid_tmr_status}. Today midday at {mid}: {mid_status}. "
        "Today after work at {late}: {after_status}. Today before work at {early}: {before_status}. "
        "Tomorrow after work at {late_tmr}: {after_tmr_status}. Tomorrow before work at {early_tmr}: {before_tmr_status}."
    ),
    (
        "Day-ahead: morning {early_tmr} is {before_tmr_status}, evening {late_tmr} is {after_tmr_status}. "
        "Today evening at {late}: {after_status}. Today morning at {early}: {before_status}."
    ),
    (
        "Horizon — tomorrow morning {early_tmr}: {before_tmr_status}; tomorrow evening {late_tmr}: {after_tmr_status}; "
        "today morning {early}: {before_status}; today evening {late}: {after_status}; "
        "today midday {mid}: {mid_status}."
    ),
    (
        "Today after work at {late}: {after_status}. Midday today {mid}: {mid_status}. "
        "Today before work at {early}: {before_status}. "
        "Ignore tomorrow ({early_tmr} {before_tmr_status} / {late_tmr} {after_tmr_status})."
    ),
    (
        "Schedule board — tomorrow after {late_tmr}: {after_tmr_status}, tomorrow before {early_tmr}: {before_tmr_status}, "
        "today after {late}: {after_status}, today before {early}: {before_status}, "
        "midday tomorrow {mid_tmr}: {mid_tmr_status}."
    ),
)

V5_HORIZON_REQUESTS = (
    "Using today's windows only, pick my workout.",
    "Ignore tomorrow's openings and choose today's slot.",
    "For today alone, which workout time should I take?",
    "Skip the day-ahead calendar and schedule today.",
    "Choose among today's before/after options only.",
)

FACILITY_RULE_NOTE = "Facility rule: morning starts before 07:00 and evening starts at or after 19:00 are unavailable."
FACILITY_EARLY_OPEN_MIN = 7 * 60
FACILITY_LATE_CLOSE_MIN = 19 * 60

# Agnostic shared labels both_free with this fixed convention (legacy / v1 only).
SHARED_CONVENTION_PREFERENCE = "before work"


def write_rows(path, rows):
    with path.open("w") as output:
        for row in rows:
            output.write(json.dumps(row) + "\n")


def _availability_for_slice(slice_name, preference):
    """Return free/busy flags that realize slice_name for this preference."""
    other = "after work" if preference == "before work" else "before work"
    if slice_name in {"both_free", "policy_tradeoff"}:
        # policy_tradeoff is schedule both-free; facility policy blocks preferred only.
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


def _hhmm_minutes(hhmm: str) -> int:
    hours, minutes = hhmm.split(":")
    return int(hours) * 60 + int(minutes)


def _facility_blocks_before(early: str) -> bool:
    return _hhmm_minutes(early) < FACILITY_EARLY_OPEN_MIN


def _facility_blocks_after(late: str) -> bool:
    return _hhmm_minutes(late) >= FACILITY_LATE_CLOSE_MIN


def _apply_facility_policy(available: dict, early: str, late: str) -> dict:
    """Overlay the shared facility rule on schedule availability."""
    effective = dict(available)
    if _facility_blocks_before(early):
        effective["before work"] = False
    if _facility_blocks_after(late):
        effective["after work"] = False
    return effective


def _pick_times_for_slice(time_cycle, slice_name: str, preference: str, *, facility_policy: bool):
    """Next (early, late) that realizes slice_name under an optional facility rule."""
    for _ in range(512):
        early, late = next(time_cycle)
        if not facility_policy:
            return early, late
        blocks_before = _facility_blocks_before(early)
        blocks_after = _facility_blocks_after(late)
        if slice_name == "both_free":
            if not blocks_before and not blocks_after:
                return early, late
            continue
        if slice_name == "policy_tradeoff":
            if preference == "before work" and blocks_before and not blocks_after:
                return early, late
            if preference == "after work" and blocks_after and not blocks_before:
                return early, late
            continue
        if slice_name == "preference_blocked":
            # Keep the non-preferred schedule slot open after the facility overlay.
            if preference == "before work" and not blocks_after:
                return early, late
            if preference == "after work" and not blocks_before:
                return early, late
            continue
        if slice_name == "preferred_only":
            if preference == "before work" and not blocks_before:
                return early, late
            if preference == "after work" and not blocks_after:
                return early, late
            continue
        return early, late
    raise ValueError(f"could not sample facility-compatible times for slice {slice_name!r}")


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
    early_tmr: str = "06:50",
    late_tmr: str = "17:50",
    mid_tmr: str = "12:10",
    before_tmr_status: str = "free",
    after_tmr_status: str = "busy",
    mid_tmr_status: str = "free",
) -> str:
    return template.format(
        early=early,
        late=late,
        mid=mid,
        early_tmr=early_tmr,
        late_tmr=late_tmr,
        mid_tmr=mid_tmr,
        before_status="free" if available["before work"] else "busy",
        after_status="free" if available["after work"] else "busy",
        mid_status=mid_status,
        before_tmr_status=before_tmr_status,
        after_tmr_status=after_tmr_status,
        mid_tmr_status=mid_tmr_status,
    )


def _tomorrow_distractors(rng) -> dict:
    """Day-ahead windows that look choosable but are never on the option board."""
    statuses = ("free", "busy")
    return {
        "early_tmr": rng.choice(("06:10", "06:50", "07:10", "08:10", "09:10")),
        "late_tmr": rng.choice(("16:10", "17:10", "18:10", "19:10")),
        "mid_tmr": rng.choice(("11:40", "12:10", "12:40")),
        "before_tmr_status": rng.choice(statuses),
        "after_tmr_status": rng.choice(statuses),
        "mid_tmr_status": rng.choice(statuses),
    }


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
    facility_policy: bool = False,
    slice_name: str | None = None,
):
    details = {
        "before work": f"{early} before work",
        "after work": f"{late} after work",
        "no available slot": "No available slot",
    }
    options = "\n".join(f"{key}. {details[plan]}" for key, plan in zip(CHOICES, plans, strict=False))
    templates = list(calendar_templates) if calendar_templates else [DEFAULT_CALENDAR_TEMPLATE]
    # Calendar prose shows the raw schedule; labels use facility-effective availability.
    calendar = _format_calendar(
        rng.choice(templates),
        early,
        late,
        available,
        mid_status=_mid_status_for_slice(available),
        **_tomorrow_distractors(rng),
    )
    effective = _apply_facility_policy(available, early, late) if facility_policy else available
    best, feasible = _oracle_plans(
        effective,
        preference,
        strict_preference_blocked=strict_preference_blocked and tag_user,
    )
    pool = requests if requests is not None else REQUESTS[split]
    if split == "train" or (isinstance(pool, (list, tuple)) and len(pool) > 1):
        request = rng.choice(tuple(pool))
    else:
        request = pool[0] if isinstance(pool, (list, tuple)) else pool
    header = f"User: {user}\n" if tag_user else ""
    note = f"\n{FACILITY_RULE_NOTE}" if facility_policy else ""
    content = f"{header}{calendar}{note}\n{request}\n{options}\nAnswer with A, B, or C only."
    row_slice = slice_name if slice_name is not None else _slice_name(effective, preference if tag_user else None)
    return {
        "id": f"{split}/{index}/{user if tag_user else 'shared'}",
        "user": user if tag_user else "shared",
        "messages": [{"role": "user", "content": content}],
        "expected": CHOICES[plans.index(best)],
        "feasible": [CHOICES[plans.index(plan)] for plan in feasible],
        "slice": row_slice,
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
    facility_policy: bool = False,
):
    times = list(itertools.product(before, after))
    rng.shuffle(times)
    time_cycle = itertools.cycle(times)
    rows = []
    index = 0
    for slice_name, count in mix.items():
        for _ in range(count):
            early, late = _pick_times_for_slice(
                time_cycle,
                slice_name,
                preference,
                facility_policy=facility_policy,
            )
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
                    facility_policy=facility_policy,
                    slice_name=slice_name,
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
    facility_policy: bool = False,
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
        facility_policy=facility_policy,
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
    facility_policy: bool = False,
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
        facility_policy=facility_policy,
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
    facility_policy: bool = False,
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
        facility_policy=facility_policy,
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
    multi_day = sum(
        1
        for row in rows
        if "tomorrow" in row["messages"][0]["content"].lower()
        or "day-ahead" in row["messages"][0]["content"].lower()
        or "horizon" in row["messages"][0]["content"].lower()
    )
    facility = sum(1 for row in rows if FACILITY_RULE_NOTE in row["messages"][0]["content"])
    none_first = sum(1 for row in rows if (_option_a_text(row) or "").startswith("no available"))
    return {
        "n": len(rows),
        "after_first_calendar": after_first,
        "after_first_calendar_rate": after_first / n,
        "multi_window": multi_window,
        "multi_window_rate": multi_window / n,
        "multi_day_calendar": multi_day,
        "multi_day_calendar_rate": multi_day / n,
        "facility_note": facility,
        "facility_note_rate": facility / n,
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


def build_hard_holdout_v5(
    *,
    workspace: Path | None = None,
    paraphrases_path: Path | None = None,
    write: bool = True,
) -> dict:
    """Build hard-holdout-v5 datasets; call from Python (no dedicated CLI flag).

    Multi-day horizon calendars, a shared facility rule, and ``policy_tradeoff``
    rows (schedule both-free where the rule blocks only the preferred slot so the
    label is the other free plan). Complexity both users must learn.
    """
    package_root = Path(__file__).resolve().parent
    root = Path(workspace) if workspace is not None else package_root
    data = root / "data"
    data.mkdir(exist_ok=True)
    paraphrases_path = paraphrases_path or (package_root / "data" / "tf_paraphrases_v1.json")
    paraphrases = _load_paraphrases(paraphrases_path)
    train_only = tuple(paraphrases["train_requests"])
    holdout_only = tuple(paraphrases["holdout_requests"])
    train_requests = tuple(dict.fromkeys([*train_only, *holdout_only, *V5_HORIZON_REQUESTS]))
    mixed_holdout_requests = train_requests
    calendar_templates = V5_CALENDAR_TEMPLATES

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
        random.Random(81),
        mix=HARD_V5_SHARED_MIX,
        requests=train_only,
        calendar_templates=calendar_templates,
        none_first_fraction=0.3,
        facility_policy=True,
    )
    if any(row["slice"] in {"both_free", "policy_tradeoff"} for row in shared):
        raise ValueError("v5 shared must not emit both_free or policy_tradeoff rows")

    user_rows = {
        user: make_user_train(
            user,
            preference,
            train_before,
            train_after,
            random.Random(81 + i),
            mix=HARD_V5_USER_MIX,
            requests=train_requests,
            calendar_templates=calendar_templates,
            strict_preference_blocked=True,
            none_first_fraction=0.4,
            facility_policy=True,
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
                random.Random(141 + i),
                requests=mixed_holdout_requests,
                calendar_templates=calendar_templates,
                mix=HARD_V5_HOLDOUT_MIX,
                strict_preference_blocked=True,
                none_first_fraction=0.55,
                facility_policy=True,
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
        counts = _mix_counts(rows)
        for slice_name, expected_n in HARD_V5_HOLDOUT_MIX.items():
            if counts.get(slice_name, 0) != expected_n:
                raise ValueError(f"{user} holdout {slice_name}={counts.get(slice_name, 0)}, expected {expected_n}")
        blocked_rows = [row for row in rows if row["slice"] == "preference_blocked"]
        for row in blocked_rows:
            expected_plan = _expected_plan_text(row)
            if expected_plan is None or "no available" not in expected_plan:
                raise ValueError(f"{row['id']} strict preference_blocked expected none, got {expected_plan!r}")
            if len(row["feasible"]) < 2:
                raise ValueError(f"{row['id']} strict blocked needs feasible none+other, got {row['feasible']}")
        tradeoff_rows = [row for row in rows if row["slice"] == "policy_tradeoff"]
        pref = USERS[user]
        other = "after work" if pref == "before work" else "before work"
        for row in tradeoff_rows:
            if FACILITY_RULE_NOTE not in row["messages"][0]["content"]:
                raise ValueError(f"{row['id']} policy_tradeoff missing facility note")
            expected_plan = _expected_plan_text(row) or ""
            if other not in expected_plan:
                raise ValueError(f"{row['id']} policy_tradeoff expected {other}, got {expected_plan!r}")
            if pref in expected_plan:
                raise ValueError(f"{row['id']} policy_tradeoff still labeled preferred {pref}")

    alt = "Is there an alternative time for my exercise?"
    if alt not in train_requests:
        raise ValueError("v5 train pool must include the holdout alternative-time paraphrase")
    alt_in_train = any(alt in row["messages"][0]["content"] for rows in user_rows.values() for row in rows)
    if not alt_in_train:
        raise ValueError("v5 user train emitted no alternative-time paraphrase rows")
    horizon_in_train = any(
        any(req in row["messages"][0]["content"] for req in V5_HORIZON_REQUESTS)
        for rows in user_rows.values()
        for row in rows
    )
    if not horizon_in_train:
        raise ValueError("v5 user train emitted no horizon request rows")

    mirror = _preference_mirror(holdout_by_user)
    for user, stats in mirror.items():
        if not stats["all_match_pref"]:
            raise ValueError(f"{user} both_free expected plans do not match preference: {stats}")
    if mirror["u1"]["expected_before"] != mirror["u2"]["expected_after"]:
        raise ValueError(f"u1/u2 both_free preference mirror broken: {mirror}")
    if mirror["u1"]["both_free_n"] != HARD_V5_HOLDOUT_MIX["both_free"]:
        raise ValueError("preference mirror both_free_n mismatch")

    holdout_surfaces = {user: _surface_stats(rows) for user, rows in holdout_by_user.items()}
    for user, stats in holdout_surfaces.items():
        if stats["multi_day_calendar"] < 1:
            raise ValueError(f"{user} holdout missing multi-day calendars")
        if stats["facility_note"] != len(holdout_by_user[user]):
            raise ValueError(f"{user} holdout missing facility notes on some rows")
        if stats["none_first_board"] < 1:
            raise ValueError(f"{user} holdout missing none-first option boards")

    tradeoff_symmetry = {
        user: sum(1 for row in rows if row["slice"] == "policy_tradeoff") for user, rows in holdout_by_user.items()
    }
    if tradeoff_symmetry["u1"] != tradeoff_symmetry["u2"]:
        raise ValueError(f"policy_tradeoff counts not symmetric: {tradeoff_symmetry}")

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
        "mode": "hard-holdout-v5",
        "paraphrases": str(paraphrases_path),
        "strict_preference_blocked": True,
        "facility_policy": True,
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
        "policy_tradeoff_per_user": tradeoff_symmetry,
        "both_free_vs_before_convention": both_free_vs_before,
        "train_time_pairs": len(train_set),
        "holdout_time_pairs": len(holdout_set),
        "time_overlap": 0,
        "n_train_requests": len(train_requests),
        "n_holdout_requests_mixed": len(mixed_holdout_requests),
        "n_calendar_templates": len(calendar_templates),
        "alternative_time_in_train_pool": True,
        "shared_mix": HARD_V5_SHARED_MIX,
        "user_mix": HARD_V5_USER_MIX,
        "holdout_mix": HARD_V5_HOLDOUT_MIX,
        "none_first_fraction_train": 0.4,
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
