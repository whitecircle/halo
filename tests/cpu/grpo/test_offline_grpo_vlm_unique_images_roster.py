#!/usr/bin/env python
"""Every composite of the tiny roster, two rows of one image: after a no-grad probe forward, the distinct image encoded
once and indexed into slot order gives the logits and gradients of the forward over both rows' pixels, in fp32. A
family whose features hold no entry per image keeps the per-row encode, and one whose backbone takes no
``mm_encoder_outputs`` installs no hooks, each pinned so a transformers bump that changes a family's
``image_outputs`` fails here. A probe over images of one token each settles nothing, as an entry per image token
holds one vector there too."""

import pytest
import torch
from accelerate import PartialState

from halo.data.vlm_render import IMAGE_LIST_SIZES_KEY, IMAGE_SLOTS_KEY, SEQUENCE_ALIGNED_VISION_KEYS
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.trainers.image_encodes import build_image_encodes
from tests.common.composite_rows import COMPOSITE_FAMILIES, composite_model_and_rows, row_losses

PartialState(cpu=True)

_TAKES_NO_FEATURES = {"llama4", "nemotron_h_omni"}
_NO_ENTRY_PER_IMAGE = {"inkling_mm_model"}
# The tiny image encodes to one token, so the probe settles nothing and the test turns the distinct encode on.
_ONE_TOKEN_IMAGES = {"cohere2_vision", "step3p7"}
_LOGITS_TOLERANCE = 1e-5
# Of each gradient's largest entry; the floor, of the largest entry of any gradient, covers a gradient near zero on
# both sides, such as a tower's key bias, which softmax ignores.
_GRADIENT_TOLERANCE = 4e-5
_GRADIENT_FLOOR = 1e-7


def _batch_and_distinct(row: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Two copies of ``row``, and its image as the batch's one distinct image."""
    batch = {key: torch.cat([value, value]) for key, value in row.items()}
    text = {"input_ids", "attention_mask", "labels", *SEQUENCE_ALIGNED_VISION_KEYS}
    distinct = {key: value for key, value in row.items() if key not in text}
    return batch, distinct | {IMAGE_SLOTS_KEY: torch.tensor([0, 0]), IMAGE_LIST_SIZES_KEY: torch.tensor([1])}


def _forward(model, batch: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        model(**{key: value for key, value in batch.items() if key != "labels"})


def _logits_and_gradients(model, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.zero_grad()
    logits = model(**{key: value for key, value in batch.items() if key != "labels"}).logits
    row_losses(logits, batch["labels"]).sum().backward()
    gradients = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
    return logits.detach(), gradients


def test_the_pinned_families_are_on_the_roster():
    assert set(COMPOSITE_FAMILIES) >= _TAKES_NO_FEATURES | _NO_ENTRY_PER_IMAGE | _ONE_TOKEN_IMAGES


@pytest.mark.parametrize("family", sorted(COMPOSITE_FAMILIES))
def test_the_distinct_encode_matches_every_rows_pixels(family):
    torch.manual_seed(0)
    model, row, _ = composite_model_and_rows(family)
    encodes = build_image_encodes(model, reference_reads_policy=False)
    if family in _TAKES_NO_FEATURES:
        assert encodes is None
        return
    batch, distinct = _batch_and_distinct(row)
    handed = []
    hidden_state_backbone(model).register_forward_pre_hook(
        lambda _module, _args, kwargs: handed.append(kwargs.get("mm_encoder_outputs") is not None), with_kwargs=True
    )
    with encodes.encoding(distinct):
        _forward(model, batch)
    if family in _ONE_TOKEN_IMAGES:
        assert encodes._indexes_features is None and not encodes._indexes_single_images
        encodes._indexes_features = True
    want_logits, want = _logits_and_gradients(model, batch)
    with encodes.encoding(distinct):
        got_logits, got = _logits_and_gradients(model, batch)
    engaged = family not in _NO_ENTRY_PER_IMAGE
    assert encodes._indexes(distinct) == engaged
    assert handed == [False, False, engaged], handed
    assert (got_logits - want_logits).abs().max() <= _LOGITS_TOLERANCE
    assert got.keys() == want.keys()
    floor = _GRADIENT_FLOOR * max(gradient.abs().max() for gradient in want.values())
    for name, gradient in want.items():
        error = (got[name] - gradient).abs().max()
        assert error <= _GRADIENT_TOLERANCE * gradient.abs().max() + floor, (name, error.item())


def test_a_probe_over_one_token_images_keeps_a_later_batch_on_its_pixels():
    """Inkling's image_outputs hold an entry per image token: a later batch of four-token images encodes every row
    instead of indexing one entry per image."""
    torch.manual_seed(0)
    model, row, _ = composite_model_and_rows("inkling_mm_model")
    encodes = build_image_encodes(model, reference_reads_policy=False)
    handed = []
    hidden_state_backbone(model).register_forward_pre_hook(
        lambda _module, _args, kwargs: handed.append(kwargs.get("mm_encoder_outputs") is not None), with_kwargs=True
    )
    ids = torch.tensor([[6, model.config.image_token_id, 8, 9]])
    one_token = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "pixel_values": row["pixel_values"][:1]}
    for single in (one_token, row, row):
        batch, distinct = _batch_and_distinct(single)
        with encodes.encoding(distinct):
            _forward(model, batch)
    assert encodes._indexes_features is False and not encodes._indexes_single_images
    assert handed == [False, False, False]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
