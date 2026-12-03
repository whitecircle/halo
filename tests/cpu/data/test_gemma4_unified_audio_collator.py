#!/usr/bin/env python
"""Halo masks the complete audio span produced by Gemma 4 unified's real processor."""

import pytest
import torch

from halo.data.collators.vlm import VLMDataCollator
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from tests.common.tiny_processors import tiny_audio_row, tiny_processor


def test_audio_placeholders_and_boundary_tokens_are_masked():
    processor = tiny_processor("gemma4_unified")
    collator = VLMDataCollator(processor, processor.tokenizer, 4096, train_on_completions_only=False)

    batch = collator([tiny_audio_row()])

    span_ids = torch.tensor(
        [
            processor.audio_token_id,
            processor.tokenizer.convert_tokens_to_ids(processor.boa_token),
            processor.tokenizer.convert_tokens_to_ids(processor.eoa_token),
        ]
    )
    span = torch.isin(batch["input_ids"], span_ids)
    assert batch["input_features"].shape == (1, 4, 640)
    assert span.sum() == 6
    assert (batch["labels"][span] == LABEL_IGNORE_INDEX).all()
    assert (batch["labels"][~span] != LABEL_IGNORE_INDEX).all()


def test_a_row_with_two_clips_expands_each_into_its_own_span():
    """The real processor takes one flat list in placeholder order: each clip's features and span must be its own."""
    processor = tiny_processor("gemma4_unified")
    collator = VLMDataCollator(processor, processor.tokenizer, 4096, train_on_completions_only=False)

    batch = collator([tiny_audio_row(2000, 6000)])

    per_clip = batch["input_features_mask"].sum(dim=-1).tolist()
    assert len(per_clip) == 2 and per_clip[0] < per_clip[1], per_clip
    assert (batch["input_ids"] == processor.audio_token_id).sum() == sum(per_clip)
    assert (batch["labels"][batch["input_ids"] == processor.audio_token_id] == LABEL_IGNORE_INDEX).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
