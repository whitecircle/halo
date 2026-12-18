#!/usr/bin/env python
"""Offline GRPO's chunked log-prob path must match the full-logits path without materializing ``[B, T, vocab]`` logits,
and ``drop_degenerate_groups`` must drop only the groups every method maps to zero advantage."""

from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows, verify_degenerate_drop
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.models import TINY_QWEN3_CONFIG

SEED = 17
PROMPT_LENS = (5, 3, 7)
COMPLETION_LENS = (6, 4, 2)


def _tiny_model():
    torch.manual_seed(SEED)
    return Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG)).float().train()


def _stub_trainer(chunked: bool) -> OfflineGRPOTrainer:
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer._use_chunked_grpo_logprobs = chunked
    trainer.temperature = 1.0
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda m, **kw: m)
    trainer.args = SimpleNamespace(policy_gradient_formulation="reinforce")
    trainer.beta = 0.0
    return trainer


def _collated_batch(vocab_size: int):
    torch.manual_seed(SEED + 1)
    max_p, max_c = max(PROMPT_LENS), max(COMPLETION_LENS)
    input_ids = torch.zeros(len(PROMPT_LENS), max_p + max_c, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for i, (p_len, c_len) in enumerate(zip(PROMPT_LENS, COMPLETION_LENS, strict=True)):
        tokens = torch.randint(1, vocab_size, (p_len + c_len,))
        input_ids[i, max_p - p_len : max_p + c_len] = tokens
        attention_mask[i, max_p - p_len : max_p + c_len] = 1
    return input_ids, attention_mask, max_c


def _logps(model, chunked):
    input_ids, attention_mask, logits_to_keep = _collated_batch(model.config.vocab_size)
    return _stub_trainer(chunked)._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep, {})


def _clamped_logps(model, chunked, advantages, min_log_prob):
    trainer = _stub_trainer(chunked)
    _, sample_values = trainer._token_objective(_logps(model, chunked), advantages, None, min_log_prob)
    return sample_values["logps"], sample_values["logps_unclamped"]


def test_chunked_matches_full_path():
    model = _tiny_model()
    torch.testing.assert_close(_logps(model, chunked=True), _logps(model, chunked=False), atol=1e-4, rtol=1e-4)


def test_chunked_min_log_prob_clamp_matches_full_path():
    # The floor must bind only on negative-advantage rows, identically on both paths.
    model = _tiny_model()
    advantages = torch.tensor([1.0, -1.0, -0.5])
    floor = -2.0
    full_clamped, full_unclamped = _clamped_logps(model, False, advantages, floor)
    chunk_clamped, chunk_unclamped = _clamped_logps(model, True, advantages, floor)

    torch.testing.assert_close(chunk_clamped, full_clamped, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(chunk_unclamped, full_unclamped, atol=1e-4, rtol=1e-4)
    assert (chunk_clamped[1:] >= floor).all()
    torch.testing.assert_close(chunk_clamped[0], chunk_unclamped[0])
    assert (chunk_unclamped < floor).any(), "fixture too easy: nothing fell below the floor"


def test_chunked_backward_matches_full_path():
    grads = {}
    for chunked in (False, True):
        model = _tiny_model()
        _logps(model, chunked=chunked).sum().backward()
        grads[chunked] = {
            "lm_head": model.lm_head.weight.grad.clone(),
            "embed": model.model.embed_tokens.weight.grad.clone(),
            "q_proj": model.model.layers[0].self_attn.q_proj.weight.grad.clone(),
        }
    for name in grads[False]:
        torch.testing.assert_close(grads[True][name], grads[False][name], atol=1e-4, rtol=1e-4, msg=name)


def _lora_model(target_modules):
    model = get_peft_model(
        _tiny_model(), LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8, target_modules=target_modules)
    )
    # lora_B starts at zero, which makes adapter-on equal adapter-off and the comparison unable to fail.
    for name, param in model.named_parameters():
        if "lora_B" in name:
            param.data.normal_(0, 0.05)
    return model


def test_chunked_matches_full_path_under_peft():
    # The chunked forward must unwrap PeftModel the way TRL does, with the adapters active.
    model = _lora_model(["q_proj", "v_proj"])
    full = _logps(model, chunked=False)
    chunk = _logps(model, chunked=True)
    base = _logps(_tiny_model(), chunked=False)
    assert (full - base).abs().max() > 1e-3, "LoRA deltas inert; test cannot catch a dropped adapter"
    torch.testing.assert_close(chunk, full, atol=1e-4, rtol=1e-4)


def test_chunked_matches_full_path_with_lora_on_lm_head():
    """The sweep adds the head adapter's delta, so the log-probs and the adapter's gradients match PEFT's own head."""
    grads = {}
    for chunked in (False, True):
        model = _lora_model(["q_proj", "lm_head"])
        logps = _logps(model, chunked=chunked)
        logps.sum().backward()
        grads[chunked] = logps.detach(), {n: p.grad for n, p in model.named_parameters() if "lm_head.lora_" in n}
    with model.disable_adapter(), torch.no_grad():
        base = _logps(model, chunked=True)
    assert (base - grads[False][0]).abs().max() > 1e-3, "LoRA deltas inert; test cannot catch a dropped adapter"
    torch.testing.assert_close(grads[True][0], grads[False][0], atol=1e-4, rtol=1e-4)
    assert len(grads[False][1]) == 2
    for name, grad in grads[False][1].items():
        torch.testing.assert_close(grads[True][1][name], grad, atol=1e-4, rtol=1e-4, msg=name)


class _OneTokenTokenizer:
    bos_token_id = None
    eos_token_id = None

    def __call__(self, text, **kwargs):
        return {"input_ids": [1]}


_TOKENIZE_KWARGS = {
    "processing_class": _OneTokenTokenizer(),
    "max_prompt_length": None,
    "max_completion_length": None,
    "advantage_method": "z_norm",
    "best_completion_emphasis": 0.0,
}


def _groups_batch():
    return {
        "prompt": ["graded", "exactly-tied", "singleton", "near-tied"],
        "completions": [["a", "b"], ["a", "b", "c"], ["a"], ["a", "b"]],
        "rewards": [[1.0, 0.0], [0.5, 0.5, 0.5], [1.0], [0.3, 0.3 + 5e-7]],
    }


def test_drop_degenerate_groups_drops_exact_ties_and_singletons_only():
    out = tokenize_offline_grpo_rows(_groups_batch(), [0, 1, 2, 3], drop_degenerate_groups=True, **_TOKENIZE_KWARGS)
    # A near-tie survives because the rank methods give it full-scale advantages (quantile_norm: ±0.674), so dropping
    # it would change the objective.
    assert out["group_id"] == [0, 0, 3, 3]
    assert out["group_size"] == [2, 2, 2, 2]
    assert len(out["advantage"]) == 4


def test_drop_degenerate_groups_off_keeps_everything():
    out = tokenize_offline_grpo_rows(_groups_batch(), [0, 1, 2, 3], drop_degenerate_groups=False, **_TOKENIZE_KWARGS)
    assert out["group_id"] == [0, 0, 1, 1, 1, 2, 3, 3]


def test_verify_degenerate_drop_refuses_empty_dataset():
    args = SimpleNamespace(drop_degenerate_groups=True)
    kept = Dataset.from_dict({"group_id": [0, 0]})
    verify_degenerate_drop(args, kept, num_groups_in=3, what="training")
    with pytest.raises(ValueError, match="removed every training group"):
        verify_degenerate_drop(args, Dataset.from_dict({"group_id": []}), num_groups_in=3, what="training")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
