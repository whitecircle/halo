#!/usr/bin/env python
"""The patched Inkling-2-Mini against stock transformers: the same tiny weights, logits and every gradient in fp32. The
stock run is a fresh interpreter that never imports the toolkit, so none of its patches reach it."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch
from transformers import AutoModelForCausalLM

from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# The patched block and message residuals are matmuls where upstream runs its eager attention.
TOLERANCE = 1e-4
LENGTH = 40

# Stock transformers calls the CUDA-only causal_conv1d package on CPU too (the toolkit's dispatch routes by device), so
# the stock run hides it and takes transformers' own torch reference convolution.
_STOCK = """
import sys, torch
sys.modules["causal_conv1d"] = None
from transformers import AutoModelForCausalLM
assert not any(name == "halo" or name.startswith("halo.") for name in sys.modules)
model_dir, out = sys.argv[1], sys.argv[2]
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="eager").train()
input_ids = torch.load(f"{model_dir}/input_ids.pt")
logits = model(input_ids=input_ids, use_cache=False).logits
logits.square().mean().backward()
grads = {name: param.grad for name, param in model.named_parameters() if param.grad is not None}
torch.save({"logits": logits.detach(), "grads": grads}, out)
"""


def _gap(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual - expected).abs().max() / expected.abs().max().clamp(min=1e-12)).item()


@pytest.fixture(scope="module")
def stock(tmp_path_factory):
    """The tiny Mini's directory and stock transformers' logits and gradients on it."""
    root = tmp_path_factory.mktemp("inkling2_loop_stock")
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    model.save_pretrained(root / "model")
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    torch.save(
        torch.randint(3, vocab, (1, LENGTH), generator=torch.Generator().manual_seed(1)),
        root / "model" / "input_ids.pt",
    )
    subprocess.run(
        [sys.executable, "-I", "-c", _STOCK, str(root / "model"), str(root / "stock.pt")], check=True, timeout=600
    )
    return root / "model", torch.load(root / "stock.pt")


def test_the_patched_model_matches_stock_transformers(stock):
    model_dir, expected = stock
    apply_inkling2_patches()
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="eager").train()
    logits = model(input_ids=torch.load(model_dir / "input_ids.pt"), use_cache=False).logits
    logits.square().mean().backward()
    grads = {name: param.grad for name, param in model.named_parameters() if param.grad is not None}

    assert _gap(logits.detach(), expected["logits"]) < TOLERANCE
    assert grads.keys() == expected["grads"].keys()
    assert any("_message_gate." in name for name in grads), "premise: the later passes take a gradient"
    gaps = {name: _gap(grad, expected["grads"][name]) for name, grad in grads.items()}
    # Written as not-below, so a NaN gap fails too.
    assert not {name: gap for name, gap in gaps.items() if not gap < TOLERANCE}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
