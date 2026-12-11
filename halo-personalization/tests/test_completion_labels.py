"""Completion-only label masking for Theta GD-matched edits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(_SRC))

from halo_pers.tree.gd import GD_ASSISTANT_TEMPLATE, completion_label_ids  # noqa: E402


def test_completion_label_ids_matches_halo_padded_span():
    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo.data.completion_spans import PADDED_SPAN_POLICY, build_training_labels  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", trust_remote_code=True)
    row = (Path(__file__).resolve().parents[1] / "data" / "train_u1.jsonl").read_text().splitlines()[0]
    text = tok.apply_chat_template(
        json.loads(row)["messages"],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    ids, labels = completion_label_ids(tok, text)
    halo = build_training_labels(
        ids,
        tok,
        GD_ASSISTANT_TEMPLATE,
        train_on_completions_only=True,
        span_policy=PADDED_SPAN_POLICY,
    )
    assert labels.tolist() == halo.tolist()
    n_train = int((labels != -100).sum())
    assert n_train == 9, f"expected 9 trained tokens on row 0, got {n_train}"
