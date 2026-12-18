#!/usr/bin/env python
"""Each tiny composite's own forward, on a text-only batch holding every media placeholder id its config names, either
hands its input embedding those ids or other ones; which it does must be what ``replaces_media_placeholder_ids``
declares for its config, the verdict the pipeline-parallel row refusal reads."""

import pytest
import torch
from transformers import AutoModelForImageTextToText

from halo.models.media_placeholders import media_placeholder_ids, replaces_media_placeholder_ids
from tests.common.composite_rows import COMPOSITE_FAMILIES
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

COMPOSITES = {
    **COMPOSITE_FAMILIES,
    **{name: family for name, family in TINY_MOE_FAMILIES.items() if family.load_class is AutoModelForImageTextToText},
}
ROW_LENGTH = 24
# Ordinary ids are drawn below this, clear of 0, a replacement's likeliest target.
TEXT_ID_CEILING = 400


def _model_holding_its_placeholders(family):
    """The tiny composite, at a vocabulary wide enough to embed every placeholder id its config names."""
    torch.manual_seed(0)
    model = tiny_family_model(family)
    placeholders = media_placeholder_ids(model.config)
    if placeholders and max(placeholders) >= model.get_input_embeddings().num_embeddings:
        torch.manual_seed(0)
        model = tiny_family_model(family, overrides={"vocab_size": max(placeholders) + 64})
    return model.eval()


def _text_row_holding(model, placeholders: list[int]) -> tuple[torch.Tensor, list[int]]:
    """A row of ordinary ids with each placeholder at its own position, and those positions. No ordinary id is one any
    config level names as a token."""
    special = {0} | {
        value
        for level in (model.config, model.config.get_text_config())
        for field, value in vars(level).items()
        if field.endswith(("_token_id", "_token_index")) and isinstance(value, int)
    }
    ceiling = min(TEXT_ID_CEILING, model.get_input_embeddings().num_embeddings)
    pool = torch.tensor([token_id for token_id in range(1, ceiling) if token_id not in special])
    ids = pool[torch.randint(len(pool), (1, ROW_LENGTH), generator=torch.Generator().manual_seed(7))]
    positions = [ROW_LENGTH * (index + 1) // (len(placeholders) + 1) for index in range(len(placeholders))]
    for position, token_id in zip(positions, placeholders, strict=True):
        ids[0, position] = token_id
    return ids, positions


def _embedded_ids(model, ids: torch.Tensor) -> torch.Tensor:
    """The ids the input embedding receives on the model's own forward."""
    received = []
    hook = model.get_input_embeddings().register_forward_pre_hook(
        lambda module, args: received.append(args[0].detach().clone())
    )
    try:
        with torch.no_grad():
            model(input_ids=ids, attention_mask=torch.ones_like(ids))
    finally:
        hook.remove()
    return received[0]


@pytest.mark.parametrize("name", sorted(COMPOSITES))
def test_the_declaration_is_what_the_forward_embeds(name):
    model = _model_holding_its_placeholders(COMPOSITES[name])
    placeholders = sorted(media_placeholder_ids(model.config))
    assert placeholders, f"{name}'s config names no media placeholder id, so the roster measures nothing for it"
    ids, positions = _text_row_holding(model, placeholders)
    embedded = _embedded_ids(model, ids)[0]
    received = {token_id: int(embedded[position]) for token_id, position in zip(placeholders, positions, strict=True)}
    replaced = {token_id for token_id, got in received.items() if got != token_id}
    assert replaced in (set(), set(placeholders)), f"{name} replaces some placeholder ids and keeps others: {received}"
    declared = replaces_media_placeholder_ids(model.config)
    assert bool(replaced) == declared, (
        f"{name} ({model.config.model_type}) embeds its placeholder ids as {received} (placeholder id -> id embedded), "
        f"but replaces_media_placeholder_ids declares {declared}: declare the model type there with what its forward "
        f"does."
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
