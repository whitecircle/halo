"""Completion-only label masking for Theta GD-matched edits."""

from __future__ import annotations

import sys

import pytest

from halo.trainers.lora_edit import GD_ASSISTANT_TEMPLATE, GD_MAX_LENGTH, completion_label_ids


def test_completion_label_ids_matches_halo_padded_span():
    import types  # noqa: PLC0415

    # CPU-only hosts: skip hub-kernel re-decoration (needs CUDA); completion spans do not use hub kernels.
    sys.modules.setdefault(
        "halo.kernels.hub_kernel_dispatch",
        types.ModuleType("halo.kernels.hub_kernel_dispatch"),
    )

    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo.data.completion_spans import PADDED_SPAN_POLICY, build_training_labels  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", trust_remote_code=True)
    messages = [
        {"role": "user", "content": "Do bees make honey from nectar?"},
        {"role": "assistant", "content": "Yes"},
    ]
    text = tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    ids, labels = completion_label_ids(tok, text)
    enc = tok(text, truncation=True, max_length=GD_MAX_LENGTH, return_tensors="pt")
    halo = build_training_labels(
        enc.input_ids,
        tok,
        GD_ASSISTANT_TEMPLATE,
        train_on_completions_only=True,
        span_policy=PADDED_SPAN_POLICY,
    )
    assert ids.tolist() == enc.input_ids[0].tolist()
    assert labels.tolist() == halo[0].tolist()
    n_train = int((labels != -100).sum())
    assert n_train == 9, f"expected 9 trained tokens on row 0, got {n_train}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
