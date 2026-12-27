"""A stub tokenizer that right-pads rows to the longest of the batch, for the collator tests."""

from unittest.mock import MagicMock

import torch


def padding_tokenizer(
    pad_token_id: int = 0, eos_token_id: int = 1, response_template_ids: tuple[int, ...] = (10, 11)
) -> MagicMock:
    """``encode`` returns ``response_template_ids``."""
    tok = MagicMock()
    tok.pad_token_id = pad_token_id
    tok.eos_token_id = eos_token_id
    tok.padding_side = "right"
    tok.model_max_length = 4096
    tok.encode.return_value = list(response_template_ids)

    def _pad(features, **kwargs):
        width = max(len(f["input_ids"]) for f in features)
        out = {"input_ids": [], "attention_mask": []}
        for f in features:
            ids = list(f["input_ids"])
            mask = list(f.get("attention_mask", [1] * len(ids)))
            out["input_ids"].append(ids + [pad_token_id] * (width - len(ids)))
            out["attention_mask"].append(mask + [0] * (width - len(ids)))
        return {key: torch.tensor(value) for key, value in out.items()}

    tok.pad.side_effect = _pad
    return tok
