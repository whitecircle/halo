#!/usr/bin/env python
"""Gemma 4 unified consumes raw audio features instead of silently training pad embeddings at audio placeholders."""

import pytest
import torch

from halo.data.collators.vlm import VLMDataCollator
from tests.common.tiny_models import tiny_gemma4_unified_model
from tests.common.tiny_processors import tiny_audio_row, tiny_processor


def _audio_grads(model) -> dict[str, torch.Tensor | None]:
    return {
        name: None if param.grad is None else param.grad.detach().clone()
        for name, param in model.named_parameters()
        if name.startswith("model.embed_audio.")
    }


def test_omitted_input_features_change_outputs_and_audio_gradients():
    torch.manual_seed(0)
    processor = tiny_processor("gemma4_unified")
    model = tiny_gemma4_unified_model(processor).eval()
    collator = VLMDataCollator(processor, processor.tokenizer, 4096, train_on_completions_only=False)
    batch = collator([tiny_audio_row()])
    assert batch["input_features"].shape == (1, 4, 640)
    assert (batch["input_ids"] == processor.audio_token_id).sum() == 4

    with_audio = model(**batch, use_cache=False)
    with_audio.loss.backward()
    audio_grads = _audio_grads(model)

    model.zero_grad(set_to_none=True)
    without_audio = model(**{key: value for key, value in batch.items() if key != "input_features"}, use_cache=False)
    without_audio.loss.backward()
    omitted_grads = _audio_grads(model)

    assert torch.isfinite(with_audio.loss)
    assert torch.isfinite(without_audio.loss)
    assert not torch.allclose(with_audio.logits, without_audio.logits)
    assert audio_grads
    assert all(grad is None or torch.isfinite(grad).all() for grad in audio_grads.values())
    assert any(grad is not None and torch.any(grad != 0) for grad in audio_grads.values())
    assert all(grad is None or not torch.any(grad != 0) for grad in omitted_grads.values())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
