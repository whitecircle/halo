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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
