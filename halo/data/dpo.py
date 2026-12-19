"""Preference loss and exact training pass checks."""

import math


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


def resolve_one_pass_steps(n_rows: int, batch_size: int = 1) -> int:
    """Return the number of full batches in one pass, refusing a partial last batch."""
    if n_rows < 1 or batch_size < 1 or n_rows % batch_size:
        raise ValueError(f"Expected positive n_rows={n_rows} divisible by positive batch_size={batch_size}")
    return n_rows // batch_size


def require_full_pass(n_rows: int, steps: int, batch_size: int = 1) -> int:
    """Return steps only if they cover the rows exactly once."""
    expected = resolve_one_pass_steps(n_rows, batch_size)
    if steps != expected:
        raise ValueError(
            f"One pass over {n_rows} rows at batch_size={batch_size} requires {expected} steps, got {steps}"
        )
    return steps
