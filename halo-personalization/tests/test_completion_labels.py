"""Completion-only label masking for Theta GD-matched edits."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(_SRC))

from halo_pers.tree.gd import GD_ASSISTANT_TEMPLATE, completion_label_ids, sft_texts  # noqa: E402


def test_completion_label_ids_masks_prompt():
    from transformers import AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", trust_remote_code=True)
    row = (
        Path(__file__).resolve().parents[1] / "data" / "train_u1.jsonl"
    ).read_text().splitlines()[0]
    import json  # noqa: PLC0415

    text = tok.apply_chat_template(
        json.loads(row)["messages"],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    ids, labels = completion_label_ids(tok, text)
    n_train = int((labels != -100).sum())
    assert 1 <= n_train <= 12
    assert GD_ASSISTANT_TEMPLATE in text