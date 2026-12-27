"""Prompt and response token rows padded into a supervised batch, the teacher's carrying a hint after the prompt."""

import torch

from halo.kernels.logprobs import LABEL_IGNORE_INDEX


def supervised_rows(rows, *, hint=()):
    """Right-padded ``(input_ids, attention_mask, labels)``, labels on the response tokens only."""
    sequences = [[*prompt, *hint, *response] for prompt, response in rows]
    width = max(map(len, sequences))
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    mask = torch.zeros_like(ids)
    labels = torch.full_like(ids, LABEL_IGNORE_INDEX)
    for row, (sequence, (_, response)) in enumerate(zip(sequences, rows, strict=True)):
        ids[row, : len(sequence)] = torch.tensor(sequence)
        mask[row, : len(sequence)] = 1
        labels[row, len(sequence) - len(response) : len(sequence)] = torch.tensor(response, dtype=torch.long)
    return ids, mask, labels
