"""Per-loss-type reduction shared by the non-PP loss and the pipeline. Hand-derived on two rows: row 0 has three loss
tokens and group size 2 (weight 0.5), row 1 has two loss tokens and group size 4 (weight 0.25)."""

import pytest
import torch

from halo.trainers.grpo.objective.offline_loss import (
    LOSS_TYPES,
    offline_loss,
    offline_loss_normalizer,
    offline_loss_numerator,
)

PER_TOKEN_LOSS = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 7.0]])
MASK = torch.tensor([[1, 1, 1], [1, 1, 0]])
GROUP_SIZES = torch.tensor([2, 4])
MAX_COMPLETION_LENGTH = 3

# (numerator, denominator) per loss type; the masked 7.0 never enters.
EXPECTED = {
    # per-row means of the weighted tokens: (0.5 + 1 + 1.5) / 3 + (1 + 1.25) / 2; summed weights 0.75
    "grpo": (2.125, 0.75),
    # weighted token sum 3 + 2.25; weighted token count 0.5 * 3 + 0.25 * 2
    "dapo": (5.25, 2.0),
    # weighted token sum; summed weights x max_completion_length
    "dr_grpo": (5.25, 2.25),
}


@pytest.mark.parametrize("loss_type", LOSS_TYPES)
def test_reduction_matches_hand_derived_values(loss_type):
    numerator = offline_loss_numerator(PER_TOKEN_LOSS, MASK, GROUP_SIZES, loss_type=loss_type)
    denominator = offline_loss_normalizer(
        MASK.sum(dim=1), GROUP_SIZES, loss_type=loss_type, max_completion_length=MAX_COMPLETION_LENGTH
    )
    assert (numerator.item(), denominator.item()) == pytest.approx(EXPECTED[loss_type])


def test_microbatch_numerators_sum_to_the_batch_numerator():
    """The pipeline divides once per step, so each loss type's numerator must be row-local."""
    for loss_type in LOSS_TYPES:
        whole = offline_loss_numerator(PER_TOKEN_LOSS, MASK, GROUP_SIZES, loss_type=loss_type)
        split = sum(
            offline_loss_numerator(
                PER_TOKEN_LOSS[i : i + 1], MASK[i : i + 1], GROUP_SIZES[i : i + 1], loss_type=loss_type
            )
            for i in range(2)
        )
        assert torch.allclose(whole, split), loss_type


def test_a_weighted_token_count_below_one_is_the_dapo_denominator():
    """One row of 4 tokens in a group of 8 weighs 0.5: the loss is the token mean, not half of it."""
    per_token = torch.full((1, 4), 3.0)
    mask = torch.ones(1, 4)
    group_size = torch.tensor([8])
    normalizer = offline_loss_normalizer(mask.sum(dim=1), group_size, loss_type="dapo", max_completion_length=4)
    assert normalizer.item() == 0.5
    loss = offline_loss(per_token, mask, group_size, loss_type="dapo", max_completion_length=4)
    assert loss.item() == 3.0


def test_rows_without_a_supervised_token_divide_their_zero_numerator_by_one():
    empty = torch.zeros_like(MASK)
    normalizer = offline_loss_normalizer(
        empty.sum(dim=1), GROUP_SIZES, loss_type="dapo", max_completion_length=MAX_COMPLETION_LENGTH
    )
    assert normalizer.item() == 0.0
    loss = offline_loss(
        PER_TOKEN_LOSS, empty, GROUP_SIZES, loss_type="dapo", max_completion_length=MAX_COMPLETION_LENGTH
    )
    assert loss.item() == 0.0


def test_a_row_without_a_supervised_token_adds_zero_to_the_grpo_numerator():
    """``grpo`` averages each row over its own tokens, which for such a row is 0 over 0."""
    empty = torch.zeros_like(MASK)
    assert offline_loss_numerator(PER_TOKEN_LOSS, empty, GROUP_SIZES, loss_type="grpo").item() == 0.0


def test_unknown_loss_type_is_refused():
    with pytest.raises(ValueError, match="Unknown loss type"):
        offline_loss_normalizer(
            MASK.sum(dim=1), GROUP_SIZES, loss_type="nonsense", max_completion_length=MAX_COMPLETION_LENGTH
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
