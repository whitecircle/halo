"""Labeled letter pairs for a DPO edit, and the learning-rate pick from a train-loss probe.

The rejected letter is one of the two letters already on the row. Nothing here samples a completion.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from halo.data.jsonl import read_jsonl

# Factor grid from the v5 DPO plan. The pick is train loss only.
FACTOR_LRS = (5e-7, 5e-6, 5e-5)
# Log grid around the SFT latent rate 0.03. Ten steps, then the full run uses the pick.
LATENT_PROBE_LRS = (3e-4, 3e-3, 0.03, 0.3)
LATENT_PROBE_STEPS = 10
# Relative ‖z − z0‖ / ‖z0‖ after ten SFT steps at 0.03 sits near 0.10. Above the high
# end the step has left that scale.
LATENT_Z_SHIFT_LO = 0.01
LATENT_Z_SHIFT_HI = 0.5
_LETTERS = ("A", "B", "C")
_NONE = "no available"


def validate_dpo_beta(beta: float) -> None:
    """Reject a non-finite or non-positive preference scale."""
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError(f"DPO beta must be finite and > 0, got {beta}")


def dpo_gap(chosen_logp, rejected_logp, ref_chosen_logp, ref_rejected_logp, *, beta: float, kl_beta: float):
    """Scale the scalar or tensor preference gap, omitting the reference at zero KL weight."""
    validate_dpo_beta(beta)
    if kl_beta < 0:
        raise ValueError(f"kl_beta must be >= 0, got {kl_beta}")
    gap = chosen_logp - rejected_logp
    if kl_beta:
        gap = gap - kl_beta * (ref_chosen_logp - ref_rejected_logp)
    return beta * gap


def dpo_loss_value(
    chosen_logp: float,
    rejected_logp: float,
    ref_chosen_logp: float,
    ref_rejected_logp: float,
    *,
    beta: float = 1.0,
    kl_beta: float = 0.0,
) -> float:
    """Scalar sigmoid DPO. ``kl_beta`` 0 leaves the reference gap out of the loss.

    The torch loss uses the same gap. ``-log σ(gap)`` is ``log(1 + exp(-gap))``.
    """
    gap = dpo_gap(chosen_logp, rejected_logp, ref_chosen_logp, ref_rejected_logp, beta=beta, kl_beta=kl_beta)
    if gap >= 0:
        return math.log1p(math.exp(-gap))
    return -gap + math.log1p(math.exp(gap))


def parse_choice_options(user_content: str) -> dict[str, str]:
    """``A``/``B``/``C`` lines on the calendar board. Raises when a letter is missing."""
    options: dict[str, str] = {}
    for line in user_content.splitlines():
        if len(line) > 3 and line[0] in _LETTERS and line[1:3] == ". ":
            options[line[0]] = line[3:]
    missing = [letter for letter in _LETTERS if letter not in options]
    if missing:
        raise ValueError(f"choice board is missing {missing}; expected one line each for A, B, and C")
    return options


def resolve_rejected_letter(user_content: str, chosen: str, feasible: Sequence[str]) -> str:
    """The other labeled letter. A clock time wins over "No available slot" when only one time is wrong.

    When the label is "No available slot" and one other letter is still feasible, that letter is
    the rejection. When both wrong letters are clock times and neither is feasible, the earlier
    letter in A, B, C is the rejection.
    """
    if chosen not in _LETTERS:
        raise ValueError(f"chosen letter must be A, B, or C, got {chosen!r}")
    options = parse_choice_options(user_content)
    wrong = [letter for letter in _LETTERS if letter != chosen]
    times = [letter for letter in wrong if _NONE not in options[letter].lower()]
    if len(times) == 1:
        return times[0]
    other_feasible = [letter for letter in wrong if letter in set(feasible)]
    if len(other_feasible) == 1:
        return other_feasible[0]
    if len(times) == 2:
        return times[0]
    raise ValueError(f"no rejected letter for chosen {chosen} with feasible {list(feasible)}")


def aligned_preference_rows(train_data: Path | str, train_meta: Path | str, user: str) -> list[dict[str, Any]]:
    """One chosen/rejected message pair per train row, aligned with that user's meta rows.

    The assistant text has to be the meta ``expected`` letter. The two files are the v5 split:
    ``train_{user}.jsonl`` and the matching rows of ``train_meta.jsonl``.
    """
    train = read_jsonl(train_data)
    meta = [row for row in read_jsonl(train_meta) if row.get("split") == user]
    if len(train) != len(meta):
        raise ValueError(
            f"{user} has {len(train)} train rows and {len(meta)} meta rows; rebuild the split so they align"
        )
    pairs: list[dict[str, Any]] = []
    for row, info in zip(train, meta, strict=True):
        messages = row["messages"]
        if len(messages) != 2 or messages[-1].get("role") != "assistant":
            raise ValueError(f"{info.get('id')} is not a user turn plus one assistant letter")
        chosen = str(messages[-1]["content"]).strip()
        if chosen != info["expected"]:
            raise ValueError(f"{info['id']} assistant letter {chosen!r} does not match expected {info['expected']!r}")
        rejected = resolve_rejected_letter(messages[0]["content"], chosen, info["feasible"])
        user_turn = messages[0]
        pairs.append(
            {
                "id": info["id"],
                "slice": info["slice"],
                "chosen": chosen,
                "rejected": rejected,
                "chosen_messages": [user_turn, {"role": "assistant", "content": chosen}],
                "rejected_messages": [user_turn, {"role": "assistant", "content": rejected}],
            }
        )
    return pairs


def _loss_is_falling(losses: Sequence[float]) -> bool:
    """Late-quarter mean below the early-quarter mean, after the first logged row.

    The first row is one pair, drawn before the warmup has moved the weights, so it is
    not a baseline for the rest of the shuffle.
    """
    body = list(losses[1:] if len(losses) > 1 else losses)
    if len(body) < 2:
        return False
    quarter = max(1, len(body) // 4)
    early = sum(body[:quarter]) / quarter
    late = sum(body[-quarter:]) / quarter
    return late < early


def summarize_loss_log(log: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """First and last loss, whether the run stayed finite, and the last latent shift when logged."""
    losses = [float(row["loss"]) for row in log]
    finite = bool(losses) and all(math.isfinite(value) for value in losses)
    first = log[0] if log else {}
    last = log[-1] if log else {}
    return {
        "steps_ran": len(log),
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "finite": finite,
        "falling": bool(finite and _loss_is_falling(losses)),
        "token_kl_first": first.get("token_kl"),
        "token_kl_last": last.get("token_kl"),
        "reference_gap_first": first.get("reference_gap"),
        "z_shift_rel": last.get("z_shift_rel"),
        "product_norm_last": last.get("product_norm"),
    }


def resolve_factor_lr(runs: Sequence[Mapping[str, Any]]) -> float | None:
    """Largest probe rate whose loss is finite and lower at the end than at step 0. ``None`` if none qualify."""
    ok = [row for row in runs if row.get("finite") and row.get("falling")]
    if not ok:
        return None
    return float(max(ok, key=lambda row: float(row["lr"]))["lr"])


def resolve_latent_lr(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Largest finite, falling probe rate whose relative ``z`` shift stays at or under the blow-up cap.

    Prefers a shift on the order of the SFT edit's early steps. A smaller finite shift is the
    fallback. A shift above the cap, or a loss that does not fall, is not a full-run rate.
    """
    usable = []
    for row in runs:
        shift = row.get("z_shift_rel")
        if not (row.get("finite") and row.get("falling") and shift is not None and math.isfinite(float(shift))):
            continue
        shift_f = float(shift)
        if shift_f < 1e-4 or shift_f > LATENT_Z_SHIFT_HI:
            continue
        usable.append((shift_f, row))
    band = [row for shift, row in usable if shift >= LATENT_Z_SHIFT_LO]
    pool = band or [row for _, row in usable]
    if not pool:
        return {"lr": None, "band": None}
    best = max(pool, key=lambda row: float(row["lr"]))
    return {
        "lr": float(best["lr"]),
        "band": "sft_order" if band else "below_sft_order",
    }
