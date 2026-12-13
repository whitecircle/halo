#!/usr/bin/env python
"""Audio rows survive teacher preparation and self-distillation collation, including masked spans on both SDPG branches."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from datasets import Dataset, DatasetDict

from halo.configs.sft import SFTScriptArguments
from halo.data.collators.self_distill import SelfDistillVLMDataCollator
from halo.data.pipeline import vlm_rows
from halo.data.vlm_detection import VLM_AUDIO_COLUMN
from halo.entrypoints.data_setup import prepare_raw_vlm_split
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from tests.cpu.data.test_vlm_audio_rows import (
    _AUDIO_TOKEN_ID,
    _BOA_TOKEN_ID,
    _EOA_TOKEN_ID,
    _audio_turns,
    _AudioProcessor,
    _mapped_row,
    _wav,
)


def _assert_audio_reaches_model_batch(batch, prefix=""):
    input_ids = batch[f"{prefix}input_ids"]
    labels = batch[f"{prefix}labels"]
    audio_span = torch.isin(input_ids, torch.tensor([_AUDIO_TOKEN_ID, _BOA_TOKEN_ID, _EOA_TOKEN_ID]))
    assert audio_span.any(), "the processor did not expand the audio placeholder"
    assert (labels[audio_span] == LABEL_IGNORE_INDEX).all()
    assert (labels[~audio_span & (batch[f"{prefix}attention_mask"] != 0)] != LABEL_IGNORE_INDEX).any()


def test_teacher_preparation_collates_audio_features_and_masks_their_labels(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    monkeypatch.setattr(vlm_rows, "_filter_vlm_over_length", lambda ds, *args: ds)
    split = Dataset.from_dict({"messages": [_audio_turns()], VLM_AUDIO_COLUMN: [[_wav(np.arange(2000))]]})
    args = SFTScriptArguments(conversation_field="messages", train_on_completions_only=False)
    training_config = SimpleNamespace(dataset_num_proc=1, max_length=4096, remove_unused_columns=True)
    processor = _AudioProcessor()

    train, _, collator = prepare_raw_vlm_split(
        DatasetDict({"train": split, "test": split}),
        args,
        training_config,
        processor,
        processor.tokenizer,
        None,
        None,
        desc="teacher audio rows",
    )
    batch = collator([train[0]])

    audio_tokens = (batch["input_ids"] == _AUDIO_TOKEN_ID).sum()
    assert batch["input_features"].shape[:2] == (1, audio_tokens.item())
    assert batch["input_features_mask"].shape == (1, audio_tokens.item())
    assert batch["input_features_mask"].all()
    _assert_audio_reaches_model_batch(batch)


def test_self_distillation_masks_audio_on_student_and_hinted_teacher():
    processor = _AudioProcessor()
    collator = SelfDistillVLMDataCollator(
        processor,
        processor.tokenizer,
        4096,
        response_prompt_template="assistant :",
        train_on_completions_only=True,
        hint_template=" [Hint] {answer}",
        answer_field="answer",
        solution_field=None,
        confidence_power=1.0,
    )
    row = {**_mapped_row([_wav(np.arange(2000))]), "answer": "A"}

    batch = collator([row])

    assert len(processor.calls) == 2
    student_call, teacher_call = processor.calls
    assert len(student_call["audio"]) == len(teacher_call["audio"]) == 1
    assert "Hint" not in student_call["text"][0]
    assert "Hint" in teacher_call["text"][0]
    assert batch["input_features"].shape[0] == batch["input_features_mask"].shape[0] == 1
    assert batch["input_features_mask"].all()
    _assert_audio_reaches_model_batch(batch)
    _assert_audio_reaches_model_batch(batch, "teacher_")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
