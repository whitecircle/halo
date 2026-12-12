"""Actual DPO entrypoints over tiny local models; CPU runs the native head tiles eagerly."""

import inspect
from collections import defaultdict
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    Gemma2Config,
    Gemma2ForCausalLM,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)
from trl import DPOConfig
from trl.trainer.dpo_trainer import DataCollatorForPreference

import halo.trainers.head_projection as head_projection
import halo.trainers.hidden_state_forward as hidden_state_forward
import halo.trainers.preference.chunked_dpo as chunked_dpo
import tests.common.dpo_scoring as dpo_scoring
from halo.configs.parallelism_arguments import ParallelismArguments, parallelism_config_from_args
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.head_transform import HeadTransform
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.preference.chunked_dpo import CHUNKED_DPO_SCORER, DPO_SCORER_KEY, reject_chunked_dpo_options
from halo.trainers.preference.dpo import DistributedDPOTrainer
from tests.common.dpo_scoring import assert_dpo_gradients_match
from tests.common.models import TINY_QWEN3_MOE_CONFIG
from tests.common.preference_precompute import column, precompute_trainer, token_rows


def _model(family="qwen3"):
    torch.manual_seed(31)
    kwargs = {
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "max_position_embeddings": 64,
        "attention_dropout": 0.0,
        "pad_token_id": 0,
        "eos_token_id": 1,
        "bos_token_id": 2,
        "tie_word_embeddings": False,
    }
    if family == "gemma2":
        config = Gemma2Config(**kwargs, final_logit_softcapping=0.7, attn_logit_softcapping=1.5)
        config._attn_implementation = "eager"
        return Gemma2ForCausalLM(config)
    config = Qwen3Config(**kwargs)
    config._attn_implementation = "eager"
    return Qwen3ForCausalLM(config)


def _rows():
    return [
        {"prompt_ids": [2, 4], "chosen_ids": [6, 7, 8, 1], "rejected_ids": [9, 1]},
        {"prompt_ids": [2, 5, 6], "chosen_ids": [10, 1], "rejected_ids": [11, 12, 13, 1]},
    ]


def _batch():
    return DataCollatorForPreference(pad_token_id=0)(_rows())


def test_distributed_scoring_fixture_pins_scored_ids_and_masks():
    batch = dpo_scoring._batch(0, "cpu")
    dpo_scoring._assert_fixture_tokens(batch)
    altered = {name: value.clone() for name, value in batch.items()}
    # A second terminator on a padded row can fool two scorers reading the same wrong batch.
    altered["input_ids"][2, 4] = 1
    altered["attention_mask"][2, 4] = 1
    altered["completion_mask"][2, 4] = 1
    with pytest.raises(AssertionError, match="completion mask changed"):
        dpo_scoring._assert_fixture_tokens(altered)


def _loss_trainer(model, *, bounded):
    trainer = precompute_trainer("dpo")
    del trainer.compute_ref_log_probs
    trainer.use_chunked_dpo_logprobs = bounded
    trainer._head_transforms = {}
    trainer._dpo_scored_datasets = {}
    trainer.model = model
    trainer.ref_model = None
    trainer.accelerator.unwrap_model = lambda wrapped: wrapped
    trainer.accelerator.autocast = nullcontext
    trainer.accelerator.gather = lambda values: values
    trainer.beta = 0.7
    trainer.precompute_ref_logps = True
    trainer.loss_types = ["sigmoid"]
    trainer.loss_weights = [1.7]
    trainer.use_weighting = False
    trainer.f_divergence_type = "reverse_kl"
    trainer._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    trainer.aux_loss_enabled = False
    trainer._tp_size = 1
    trainer._total_train_tokens = 0
    return trainer


def _reference_batch(trainer, model):
    batch = _batch()
    chosen, rejected = trainer.compute_ref_log_probs(model, batch)
    assert not chosen.requires_grad and not rejected.requires_grad
    assert chosen.dtype == rejected.dtype == torch.float32
    batch.update(
        ref_chosen_logps=chosen - torch.tensor([0.3, -0.8]), ref_rejected_logps=rejected + torch.tensor([0.4, 0.1])
    )
    return batch


def _configure_cpu_backward(trainer):
    trainer.state = SimpleNamespace(global_step=1)
    trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.05)
    trainer.compute_loss_context_manager = nullcontext
    trainer._finish_fsdp2_backward = lambda model: None
    trainer._get_sharded_expert_param_ids = lambda: set()
    trainer.accelerator.backward = lambda loss: loss.backward()
    trainer._get_grad_norm = lambda model: torch.cat(
        [parameter.grad.detach().reshape(-1) for parameter in model.parameters() if parameter.grad is not None]
    ).norm()


def full_head_derivative(
    hidden, weight, targets, upstream, *, quantize_logits_gradient=False, round_forward_logits=False
):
    """Compare the rounded-head backward with the full-plane derivative on the same operands."""
    with torch.enable_grad(), torch.autocast(hidden.device.type, enabled=False):
        h = hidden.detach().float().requires_grad_()
        w = weight.detach().to(hidden.dtype).float().requires_grad_()
        logits = F.linear(h, w)
        if round_forward_logits:
            logits = logits.to(hidden.dtype).float()
        if quantize_logits_gradient:
            dtype = hidden.dtype if quantize_logits_gradient is True else quantize_logits_gradient
            logits.register_hook(lambda gradient: gradient.to(dtype).float())
        logps = logits.log_softmax(-1).gather(1, targets[:, None]).squeeze(1)
        dh, dw = torch.autograd.grad(logps, (h, w), upstream.float())
    return {"logps": logps.detach(), "hidden": dh.to(hidden.dtype), "weight": dw.to(weight.dtype)}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_pinned_full_head_derivative_separates_logits_gradient_rounding(dtype):
    generator = torch.Generator().manual_seed(102)
    hidden = torch.randn(7, 16, generator=generator).to(dtype)
    weight = torch.randn(32, 16, generator=generator).to(dtype)
    targets = torch.arange(7) + 3
    upstream = torch.linspace(-0.2312345, 0.5432123, 7)
    exact = full_head_derivative(hidden, weight, targets, upstream)
    rounded = full_head_derivative(hidden, weight, targets, upstream, quantize_logits_gradient=True)
    logits = F.linear(hidden.float(), weight.float())
    derivative = (F.one_hot(targets, weight.shape[0]) - logits.softmax(-1)) * upstream[:, None]
    for output, dz in ((exact, derivative), (rounded, derivative.to(dtype).float())):
        torch.testing.assert_close(output["hidden"], (dz @ weight.float()).to(dtype), atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(output["weight"], (dz.T @ hidden.float()).to(dtype), atol=2e-6, rtol=2e-5)
    assert torch.equal(exact["logps"], rounded["logps"])
    assert torch.equal(exact["hidden"], rounded["hidden"]) == (dtype == torch.float32)


def test_bf16_matched_head_keeps_fp32_master_gradient_and_rejects_wrong_rounding():
    generator = torch.Generator().manual_seed(102)
    hidden = torch.randn(7, 16, generator=generator).to(torch.bfloat16).requires_grad_()
    head = torch.nn.Linear(16, 32, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.randn(head.weight.shape, generator=generator))
    targets = torch.arange(7) + 3
    upstream = torch.linspace(-0.2312345, 0.5432123, 7)
    logits = dpo_scoring._fp32_head_logits(head, hidden, backward_dtype=torch.bfloat16)
    logps = logits.log_softmax(-1).gather(1, targets[:, None]).squeeze(1)
    got_hidden, got_weight = torch.autograd.grad(logps, (hidden, head.weight), upstream)
    matched = full_head_derivative(hidden, head.weight, targets, upstream, quantize_logits_gradient=True)
    torch.testing.assert_close(logps, matched["logps"], rtol=0, atol=0)
    torch.testing.assert_close(got_hidden, matched["hidden"], rtol=0, atol=0)
    torch.testing.assert_close(got_weight, matched["weight"], rtol=0, atol=0)
    for wrong in (
        full_head_derivative(hidden, head.weight, targets, upstream, quantize_logits_gradient=torch.float16),
        full_head_derivative(hidden, head.weight, targets, upstream, round_forward_logits=True),
    ):
        relative = (got_weight - wrong["weight"]).norm() / got_weight.norm()
        assert relative > dpo_scoring.FP32_GRAD_REL_L2


def test_bf16_same_state_control_leaves_independent_trajectory_intact_on_cpu():
    bounded = _loss_trainer(_model().to(torch.bfloat16), bounded=True)
    full = _loss_trainer(_model().to(torch.bfloat16), bounded=False)
    for trainer in (bounded, full):
        _configure_cpu_backward(trainer)
    batch = _reference_batch(full, full.model)
    got, relative, independent = dpo_scoring._compare_backward(bounded, full, batch, family="dense", bf16=True)
    assert got.isfinite() and independent.isfinite() and relative < dpo_scoring.FP32_GRAD_REL_L2
    assert full.state.global_step == 1 and all(parameter.grad is not None for parameter in full.model.parameters())


@pytest.mark.parametrize("family", ["qwen3", "gemma2"])
def test_actual_loss_gradients_and_three_updates_match_full_logits(family):
    policy, oracle = _model(family), _model(family)
    bounded, full = _loss_trainer(policy, bounded=True), _loss_trainer(oracle, bounded=False)
    batch = _reference_batch(full, oracle)
    optimizers = [torch.optim.AdamW(model.parameters(), lr=0.002) for model in (policy, oracle)]
    initial = policy.lm_head.weight.detach().clone()
    for _ in range(3):
        for optimizer in optimizers:
            optimizer.zero_grad()
        losses = [trainer.compute_loss(model, batch) for trainer, model in ((bounded, policy), (full, oracle))]
        torch.testing.assert_close(*losses, rtol=2e-5, atol=2e-6)
        for loss in losses:
            loss.backward()
        for (name, parameter), (other_name, expected) in zip(
            policy.named_parameters(), oracle.named_parameters(), strict=True
        ):
            assert name == other_name
            assert parameter.grad is not None, name
            torch.testing.assert_close(parameter.grad, expected.grad, rtol=2e-4, atol=2e-5, msg=name)
        for optimizer in optimizers:
            optimizer.step()
        for parameter, expected in zip(policy.parameters(), oracle.parameters(), strict=True):
            torch.testing.assert_close(parameter, expected, rtol=2e-4, atol=2e-5)
    assert (policy.lm_head.weight - initial).abs().max() > 0.001
    for metric in ("entropy", "num_tokens", "logps/chosen", "logps/rejected", "rewards/margins", "rewards/accuracies"):
        torch.testing.assert_close(
            torch.tensor(bounded._metrics["train"][metric]),
            torch.tensor(full._metrics["train"][metric]),
            rtol=2e-5,
            atol=2e-5,
        )
    assert not any(name.startswith("logits/") for name in bounded._metrics["train"])


def test_no_grad_reference_sweep_matches_full_logits_and_stores_fp32():
    model = _model()
    bounded, full = (_loss_trainer(model, bounded=mode) for mode in (True, False))
    for trainer in (bounded, full):
        trainer.data_collator = DataCollatorForPreference(pad_token_id=0)
    swept = bounded._precompute_ref_logps(Dataset.from_list(_rows()), "train", 1)
    expected = full.compute_ref_log_probs(model, _batch())
    for name, want in zip(bounded.REFERENCE_COLUMNS, expected, strict=True):
        assert swept.features[name].dtype == "float32"
        torch.testing.assert_close(column(swept, name), want, rtol=2e-5, atol=2e-6)
    assert bounded._reference_logps_by_split["train"]["settings"][DPO_SCORER_KEY] == CHUNKED_DPO_SCORER
    assert bounded._precompute_ref_logps(swept, "train", 1) is swept
    assert all(parameter.grad is None for parameter in model.parameters())


def test_bounded_warmup_covers_reference_and_training_and_clears_grads(monkeypatch):
    trainer = _loss_trainer(_model(), bounded=True)
    trainer.model.eval()
    trainer.compute_loss_context_manager = nullcontext
    events = []

    def score(model, batch, *, compute_entropy):
        events.append((compute_entropy, torch.is_grad_enabled()))
        assert batch["input_ids"].shape == (2, 3)
        return model.lm_head.weight.sum().expand(2, 2), None

    trainer._chunked_dpo_logps = score
    trainer._finish_fsdp2_backward = lambda model: events.append("backward finished")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        DistributedTrainerMixin, "_configure_distributed_modes", lambda self: events.append("configured")
    )
    monkeypatch.setattr(hidden_state_forward, "barrier", lambda: events.append("barrier"))
    trainer._configure_distributed_modes()
    assert events == ["configured", (False, False), (True, True), "backward finished", "barrier"]
    assert not trainer.model.training
    assert all(parameter.grad is None for parameter in trainer.model.parameters())


def test_bf16_storage_matches_fp32_head_on_rounded_operands(monkeypatch):
    policy, oracle = _model().bfloat16(), _model().bfloat16()
    bounded, full = _loss_trainer(policy, bounded=True), _loss_trainer(oracle, bounded=False)
    monkeypatch.setattr(
        oracle.lm_head, "forward", lambda hidden: F.linear(hidden.float(), oracle.lm_head.weight.float())
    )
    batch = _reference_batch(full, oracle)
    tokens, entropy = bounded._chunked_dpo_logps(policy, batch, compute_entropy=True)
    logits = oracle(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False).logits[
        :, :-1
    ]
    log_softmax = logits.log_softmax(-1)
    mask = batch["completion_mask"][:, 1:].bool()
    expected = log_softmax.gather(-1, batch["input_ids"][:, 1:, None]).squeeze(-1).masked_fill(~mask, 0.0)
    torch.testing.assert_close(tokens, expected, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(
        tokens.sum(1, dtype=torch.float64), expected.sum(1, dtype=torch.float64), rtol=2e-5, atol=2e-6
    )
    torch.testing.assert_close(entropy[mask], -(log_softmax.exp() * log_softmax).sum(-1)[mask], rtol=2e-5, atol=2e-6)
    losses = [trainer.compute_loss(model, batch) for trainer, model in ((bounded, policy), (full, oracle))]
    torch.testing.assert_close(*losses, rtol=2e-5, atol=2e-6)
    for loss in losses:
        loss.backward()
    for (name, parameter), expected_parameter in zip(policy.named_parameters(), oracle.parameters(), strict=True):
        error = (parameter.grad.float() - expected_parameter.grad.float()).norm()
        scale = expected_parameter.grad.float().norm().clamp_min(1e-12)
        assert error / scale < 5e-3, name


def test_frozen_head_and_no_full_logits_forward():
    model = _model()
    model.lm_head.weight.requires_grad_(False)
    trainer = _loss_trainer(model, bounded=True)

    def full_head(*args, **kwargs):
        raise AssertionError("bounded scoring called the vocabulary-wide head forward")

    model.lm_head.register_forward_pre_hook(full_head)
    batch = _reference_batch(trainer, model)
    trainer.compute_loss(model, batch).backward()
    assert model.lm_head.weight.grad is None
    assert model.model.embed_tokens.weight.grad.abs().max() > 1e-5


def test_gradient_checkpointing_loss_and_all_gradients_match_full_head():
    policy, oracle = _model(), _model()
    for model in (policy, oracle):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    bounded, full = _loss_trainer(policy, bounded=True), _loss_trainer(oracle, bounded=False)
    for trainer in (bounded, full):
        trainer.args.gradient_checkpointing_kwargs = {"use_reentrant": False}
    batch = _reference_batch(full, oracle)
    assert policy.is_gradient_checkpointing and oracle.is_gradient_checkpointing
    got, want = bounded.compute_loss(policy, batch), full.compute_loss(oracle, batch)
    torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-6)
    got.backward()
    want.backward()
    assert_dpo_gradients_match(
        {name: parameter.grad for name, parameter in policy.named_parameters()},
        {name: parameter.grad for name, parameter in oracle.named_parameters()},
        bf16=False,
    )


def test_explicit_reference_scores_its_own_weights_not_the_policy():
    policy, reference = _model(), _model()
    with torch.no_grad():
        reference.lm_head.weight.add_(torch.randn_like(reference.lm_head.weight) * 0.2)
    bounded = _loss_trainer(policy, bounded=True)
    full = _loss_trainer(reference, bounded=False)
    actual = bounded.compute_ref_log_probs(reference, _batch())
    expected = full.compute_ref_log_probs(reference, _batch())
    live = bounded.compute_ref_log_probs(policy, _batch())
    for got, want, wrong in zip(actual, expected, live, strict=True):
        torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-6)
        assert (got - wrong).abs().max() > 0.01
    assert all(parameter.grad is None for model in (policy, reference) for parameter in model.parameters())


@pytest.mark.parametrize("empty", [True, False], ids=["empty", "truncated"])
def test_zero_target_batch_keeps_connected_zero_gradients(empty):
    model = _model()
    trainer = _loss_trainer(model, bounded=True)
    rows = [{"prompt_ids": [2, 4, 5], "chosen_ids": [] if empty else [6, 7], "rejected_ids": [] if empty else [8]}]
    batch = DataCollatorForPreference(pad_token_id=0, max_length=None if empty else 2)(rows)
    assert not batch["completion_mask"].any()
    batch.update(ref_chosen_logps=torch.zeros(1), ref_rejected_logps=torch.zeros(1))
    loss = trainer.compute_loss(model, batch)
    assert loss.requires_grad and torch.isfinite(loss)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert parameter.grad.count_nonzero() == 0, name
    assert trainer._metrics["train"]["entropy"] == [0.0]


def test_head_is_read_inside_wrapped_root_and_each_backbone_gets_fresh_scope(monkeypatch):
    model = _model()
    trainer = _loss_trainer(model, bounded=True)
    state = {"active": False, "roots": 0, "heads": 0, "generations": 0}

    class Root(torch.nn.Module):
        def forward(self, *args, **kwargs):
            assert all(not isinstance(arg, dict) for arg in args), "FP32 references must not enter root input casting"
            state["active"] = True
            state["roots"] += 1
            try:
                return model(*args, **kwargs)
            finally:
                state["active"] = False

    materialize = head_projection.materialize_dtensor

    def read_head(parameter):
        assert state["active"], "head read outlived root FSDP unshard"
        state["heads"] += 1
        return materialize(parameter)

    def generation():
        state["generations"] += 1

    monkeypatch.setattr(head_projection, "materialize_dtensor", read_head)
    monkeypatch.setattr(hidden_state_forward, "bump_forward_generation", generation)
    root = Root()
    trainer.accelerator.unwrap_model = lambda wrapped: model
    batch = _reference_batch(trainer, root)
    trainer.compute_loss(root, batch).backward()
    assert state == {"active": False, "roots": 2, "heads": 2, "generations": 2}


@pytest.mark.parametrize("prior_success", [False, True], ids=["first-call", "after-success"])
def test_redirection_restores_forward_if_root_hook_fails(prior_success):
    model = _model()
    trainer = _loss_trainer(model, bounded=True)
    if prior_success:
        trainer.compute_ref_log_probs(model, _batch())
    assert ("forward" in vars(model)) is prior_success
    original = model.forward

    def fail(*args):
        raise RuntimeError("root unshard failure")

    hook = model.register_forward_pre_hook(fail)
    with pytest.raises(RuntimeError, match="root unshard failure"):
        trainer.compute_ref_log_probs(model, _batch())
    hook.remove()
    assert model.forward == original
    assert ("forward" in vars(model)) is prior_success
    assert torch.isfinite(model(**{k: v for k, v in _batch().items() if k != "completion_mask"}).logits).all()


@pytest.mark.parametrize("mutation", ["mask", "shift", "pairs", "transform"])
def test_wrong_scoring_changes_loss_and_parameter_gradients(mutation, monkeypatch):
    policy = _model("gemma2")
    trainer = _loss_trainer(policy, bounded=True)
    batch = _reference_batch(trainer, policy)
    correct = trainer.compute_loss(policy, batch)
    correct_gradient = torch.autograd.grad(correct, policy.lm_head.weight)[0]
    wrong = {name: value.clone() for name, value in batch.items()}
    if mutation == "mask":
        wrong["completion_mask"][0, 1] = 1
    elif mutation == "shift":
        wrong["completion_mask"] = wrong["completion_mask"].roll(1, dims=1)
    elif mutation == "pairs":
        wrong["ref_rejected_logps"] = wrong["ref_rejected_logps"].flip(0)
    else:
        transform = trainer._head_transform(policy)
        monkeypatch.setitem(trainer._head_transforms, id(policy), type(transform)())
    changed = trainer.compute_loss(policy, wrong)
    changed_gradient = torch.autograd.grad(changed, policy.lm_head.weight)[0]
    assert (changed - correct).abs().item() > 1e-5
    assert (changed_gradient - correct_gradient).abs().max().item() > 1e-5


def test_bounded_scoring_applies_row_limit_and_both_head_scales():
    model = _model()
    trainer = _loss_trainer(model, bounded=True)
    transform = HeadTransform(hidden_scale=0.6, logit_scale=1.7, vocab_size=24)
    trainer._head_transforms[id(model)] = transform
    batch = _batch()
    mask = batch["completion_mask"][:, 1:].bool() & batch["attention_mask"][:, 1:].bool()
    actual, _ = trainer._chunked_dpo_forward(model, batch["input_ids"], batch["attention_mask"], mask, False)
    with torch.no_grad():
        hidden = model.model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False
        ).last_hidden_state
        logits = F.linear(hidden[:, :-1] * 0.6, model.lm_head.weight[:24]) * 1.7
        expected = logits.log_softmax(-1).gather(-1, batch["input_ids"][:, 1:].unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(actual[mask], expected[mask], rtol=2e-5, atol=2e-6)


def test_bounded_scoring_rejects_targets_outside_the_output_head():
    model = _model()
    trainer = _loss_trainer(model, bounded=True)
    trainer._head_transforms[id(model)] = HeadTransform(vocab_size=24)
    batch = _batch()
    mask = batch["completion_mask"][:, 1:].bool() & batch["attention_mask"][:, 1:].bool()
    batch["input_ids"][0, 2] = 25  # Input embedding accepts this ID; the output head cannot score it.

    with pytest.raises(ValueError, match="inside the output head's vocabulary"):
        trainer._chunked_dpo_forward(model, batch["input_ids"], batch["attention_mask"], mask, False)


@pytest.mark.parametrize("saved_bounded", [False, True], ids=["full-to-bounded", "bounded-to-full"])
def test_scorer_mismatch_is_refused_on_policy_from_checkpoint(tmp_path, saved_bounded):
    trainer = precompute_trainer("dpo")
    trainer.use_chunked_dpo_logprobs = saved_bounded
    trainer._dpo_scored_datasets = {}
    trainer._precompute_ref_logps(token_rows("dpo"), "train", 2)
    trainer._persist_trainer_sidecars(str(tmp_path))
    resumed = precompute_trainer("dpo", resume_checkpoint=str(tmp_path), policy_from_checkpoint=True)
    resumed.use_chunked_dpo_logprobs = not saved_bounded
    resumed._dpo_scored_datasets = {}
    with pytest.raises(ValueError, match="scores must not be mixed on resume"):
        resumed._precompute_ref_logps(token_rows("dpo"), "train", 2)
    assert resumed.compute_ref_log_probs.batches == 0


def test_same_scorer_restores_bit_exact_without_sweep(tmp_path):
    trainer = precompute_trainer("dpo")
    trainer.use_chunked_dpo_logprobs = True
    trainer._dpo_scored_datasets = {}
    expected = trainer._precompute_ref_logps(token_rows("dpo"), "train", 2)
    trainer._persist_trainer_sidecars(str(tmp_path))
    resumed = precompute_trainer("dpo", resume_checkpoint=str(tmp_path), policy_from_checkpoint=True)
    resumed.use_chunked_dpo_logprobs = True
    resumed._dpo_scored_datasets = {}
    restored = resumed._precompute_ref_logps(token_rows("dpo"), "train", 2)
    assert restored.to_dict() == expected.to_dict()
    assert resumed.compute_ref_log_probs.batches == 0
    assert resumed._precompute_ref_logps(restored, "train", 2) is restored


def test_supplied_references_are_refused_only_when_bounded():
    rows = token_rows("dpo").add_column("ref_chosen_logps", [0.0] * 4).add_column("ref_rejected_logps", [0.0] * 4)
    trainer = precompute_trainer("dpo")
    assert trainer._precompute_ref_logps(rows, "train", 2) is rows
    trainer.use_chunked_dpo_logprobs = True
    trainer._dpo_scored_datasets = {}
    with pytest.raises(ValueError, match="without scorer provenance"):
        trainer._precompute_ref_logps(rows, "train", 2)
    assert DPO_SCORER_KEY not in precompute_trainer("kto")._reference_settings()


@pytest.mark.parametrize("bounded", [False, True], ids=["full", "bounded"])
def test_missing_reference_recovery_matches_the_scorer(bounded):
    trainer = precompute_trainer("dpo")
    trainer.use_chunked_dpo_logprobs = bounded
    message = trainer._missing_reference_split("checkpoint-1", "train", trainer.REFERENCE_COLUMNS)
    assert ("supply the" in message) is not bounded
    assert "run this config for one step" in message


def _args(**changes):
    values = {
        "loss_type": ["sigmoid"],
        "f_divergence_type": "reverse_kl",
        "use_weighting": False,
        "ld_alpha": None,
        "label_smoothing": 0.0,
        "padding_free": False,
        "precompute_ref_log_probs": True,
        "sync_ref_model": False,
    }
    return SimpleNamespace(**(values | changes))


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"loss_type": ["hinge"]}, "sigmoid"),
        ({"f_divergence_type": "js_divergence"}, "reverse_kl"),
        ({"use_weighting": True}, "weighting"),
        ({"ld_alpha": 0.5}, "ld_alpha"),
        ({"label_smoothing": 0.1}, "label_smoothing"),
        ({"padding_free": True}, "padded"),
        ({"precompute_ref_log_probs": False}, "precompute"),
        ({"sync_ref_model": True}, "sync_ref_model"),
        ({"deepspeed": "config.json"}, "FSDP2"),
        ({"router_aux_loss_coef": 0.1}, "aux_loss; set moe_balancing: none or bias_update"),
    ],
)
def test_unsupported_objectives_fail_before_trainer_setup(changes, match):
    with pytest.raises(ValueError, match=match):
        reject_chunked_dpo_options(
            _model(), _args(**changes), SimpleNamespace(tp_size=1, expert_tp_size=1, cp_size=1, pp_size=1, ep_size=1)
        )


@pytest.mark.parametrize("axis", ["tp_size", "expert_tp_size", "cp_size", "pp_size"])
def test_unsupported_axes_fail_before_scoring(axis):
    axes = {"tp_size": 1, "expert_tp_size": 1, "cp_size": 1, "pp_size": 1, "ep_size": 1}
    axes[axis] = 2
    with pytest.raises(ValueError, match="TP, ETP, CP or PP"):
        reject_chunked_dpo_options(_model(), _args(), SimpleNamespace(**axes))


@pytest.mark.parametrize(
    "option,match",
    [
        ("peft_config", "full fine-tuning"),
        ("compute_metrics", "builds no logits"),
        ("preprocess_logits_for_metrics", "builds no logits"),
    ],
)
def test_adapters_and_raw_logit_metrics_are_refused(option, match):
    kwargs = {option: LoraConfig() if option == "peft_config" else lambda predictions: {}}
    with pytest.raises(ValueError, match=match):
        reject_chunked_dpo_options(
            _model(), _args(), SimpleNamespace(tp_size=1, expert_tp_size=1, cp_size=1, pp_size=1, ep_size=1), **kwargs
        )


@pytest.mark.parametrize(
    "kind,match", [("quantized", "quantized"), ("adapted_head", "plain Linear"), ("launcher", "FSDP2")]
)
def test_unqualified_loading_paths_are_refused(kind, match, monkeypatch):
    model = _model()
    if kind == "quantized":
        model.is_loaded_in_4bit = True
    elif kind == "adapted_head":
        model.lm_head.forward = lambda hidden: F.linear(hidden, model.lm_head.weight) + 0.1
    else:
        monkeypatch.setattr(chunked_dpo, "is_accelerate_launch", lambda: True)
    with pytest.raises(ValueError, match=match):
        reject_chunked_dpo_options(
            model, _args(), SimpleNamespace(tp_size=1, expert_tp_size=1, cp_size=1, pp_size=1, ep_size=1)
        )


def test_multimodal_config_is_refused_before_scoring():
    model = _model()
    model.config.vision_config = SimpleNamespace()
    with pytest.raises(ValueError, match="text-only"):
        reject_chunked_dpo_options(
            model, _args(), SimpleNamespace(tp_size=1, expert_tp_size=1, cp_size=1, pp_size=1, ep_size=1)
        )


@pytest.mark.parametrize("ep_size", [1, 4])
def test_qwen3_moe_requires_ep2_before_scoring(ep_size):
    config = TINY_QWEN3_MOE_CONFIG | {
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 32,
        "moe_intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "head_dim": 4,
    }
    model = Qwen3MoeForCausalLM(Qwen3MoeConfig(**config, pad_token_id=0, eos_token_id=1))
    with pytest.raises(ValueError, match="Qwen3-MoE at EP2"):
        reject_chunked_dpo_options(
            model, _args(), SimpleNamespace(tp_size=1, expert_tp_size=1, cp_size=1, pp_size=1, ep_size=ep_size)
        )


def _tokenizer():
    backend = Tokenizer(
        WordLevel(
            {"[PAD]": 0, "[EOS]": 1, "[BOS]": 2, "[UNK]": 3, **{f"t{i}": i for i in range(4, 32)}}, unk_token="[UNK]"
        )
    )
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]", bos_token="[BOS]", unk_token="[UNK]"
    )


@pytest.mark.parametrize("named_eval", [False, True], ids=["single-eval", "named-eval"])
def test_real_trainer_constructs_precomputes_and_evaluates_loss_only(tmp_path, named_eval):
    args = DPOConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        report_to=[],
        max_steps=2,
        gradient_checkpointing=False,
        precompute_ref_log_probs=True,
        max_length=16,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        dataloader_num_workers=0,
        dataset_num_proc=1,
        disable_tqdm=True,
        use_liger_kernel=False,
    )
    rows = Dataset.from_list(
        [
            {"prompt": "t4 t5", "chosen": "t6 t7 t8", "rejected": "t9 t10"},
            {"prompt": "t11", "chosen": "t12", "rejected": "t13 t14 t15"},
        ]
    )
    trainer = DistributedDPOTrainer(
        model=_model(),
        args=args,
        train_dataset=rows,
        eval_dataset={"validation": rows} if named_eval else rows,
        processing_class=_tokenizer(),
        parallelism_config=ParallelismConfig(),
        use_chunked_dpo_logprobs=True,
    )
    assert not args.prediction_loss_only, "exercise evaluate()'s normal no-metrics loss-only dispatch"
    assert trainer.train_dataset.features["ref_chosen_logps"].dtype == "float32"
    held = trainer.eval_dataset["validation"] if named_eval else trainer.eval_dataset
    metrics = trainer.evaluate()
    loss = next(value for key, value in metrics.items() if key.endswith("_loss"))
    assert torch.isfinite(torch.tensor(loss))
    held_metrics = trainer.evaluate(eval_dataset=held)
    torch.testing.assert_close(
        torch.tensor(next(value for key, value in held_metrics.items() if key.endswith("_loss"))),
        torch.tensor(loss),
        rtol=0,
        atol=0,
    )
    with pytest.raises(ValueError, match="without scorer provenance"):
        trainer.evaluate(eval_dataset=held.select(range(2)))
    trainer.state.global_step = 1
    held_metrics = trainer.evaluate(eval_dataset=held)
    torch.testing.assert_close(
        torch.tensor(next(value for key, value in held_metrics.items() if key.endswith("_loss"))),
        torch.tensor(loss),
        rtol=0,
        atol=0,
    )
    batch = trainer.data_collator([trainer.train_dataset[i] for i in range(2)])
    with pytest.raises(ValueError, match="does not return raw logits"):
        trainer.compute_loss(trainer.model, batch, return_outputs=True)


@pytest.mark.parametrize("precompute_batch", [None, 4], ids=["split-batches", "precompute-batch"])
def test_trls_reference_sweeps_fit_the_mok_budget(tmp_path, monkeypatch, precompute_batch):
    """MoK sizes its buffers once from the config's budget, so every batch the real constructor sweeps the reference
    at, times DPO's rows per example, must fit the rows that budget declares."""
    swept: list[int] = []
    sweep = DistributedDPOTrainer._sweep_reference_logps

    def recorded(self, dataset, name, batch_size, needed):
        swept.append(batch_size)
        return sweep(self, dataset, name, batch_size, needed)

    monkeypatch.setattr(DistributedDPOTrainer, "_sweep_reference_logps", recorded)
    args = DPOConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        report_to=[],
        max_steps=1,
        gradient_checkpointing=False,
        precompute_ref_log_probs=True,
        precompute_ref_batch_size=precompute_batch,
        max_length=16,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=3,
        dataloader_num_workers=0,
        dataset_num_proc=1,
        disable_tqdm=True,
        use_liger_kernel=False,
    )
    rows = Dataset.from_list(
        [
            {"prompt": "t4 t5", "chosen": "t6 t7 t8", "rejected": "t9 t10"},
            {"prompt": "t11", "chosen": "t12", "rejected": "t13 t14 t15"},
        ]
    )
    DistributedDPOTrainer(
        model=_model(),
        args=args,
        train_dataset=rows,
        eval_dataset=rows,
        processing_class=_tokenizer(),
        parallelism_config=ParallelismConfig(),
    )
    budget = parallelism_config_from_args(
        ParallelismArguments(moe_backend="mok", fsdp_shard_ep1_experts=False),
        trainer_cls=DistributedDPOTrainer,
        training_config=args,
    ).ep_rows_per_device
    assert len(swept) == 2, "the train and eval splits each sweep"
    assert max(swept) * DistributedDPOTrainer.FORWARD_ROWS_PER_EXAMPLE <= budget, (swept, budget)


def test_real_cpu_training_checkpoint_resume_and_export(tmp_path):
    rows = Dataset.from_list(
        [
            {"prompt": "t4 t5", "chosen": "t6 t7 t8", "rejected": "t9 t10"},
            {"prompt": "t11", "chosen": "t12", "rejected": "t13 t14 t15"},
        ]
    )

    def build(model, directory, **resume):
        args = DPOConfig(
            output_dir=str(directory),
            use_cpu=True,
            bf16=False,
            report_to=[],
            max_steps=2,
            learning_rate=0.002,
            logging_steps=1,
            gradient_checkpointing=False,
            precompute_ref_log_probs=True,
            max_length=16,
            per_device_train_batch_size=2,
            dataloader_num_workers=0,
            dataset_num_proc=1,
            disable_tqdm=True,
            use_liger_kernel=False,
            save_strategy="steps",
            save_steps=1,
        )
        return DistributedDPOTrainer(
            model=model,
            args=args,
            train_dataset=rows,
            processing_class=_tokenizer(),
            parallelism_config=ParallelismConfig(),
            use_chunked_dpo_logprobs=True,
            **resume,
        )

    trainer = build(_model(), tmp_path / "continuous")
    initial = trainer.model.lm_head.weight.detach().clone()
    assert trainer.train().global_step == 2
    assert (trainer.model.lm_head.weight - initial).abs().max() > 1e-4
    checkpoint = tmp_path / "continuous" / "checkpoint-1"
    assert (checkpoint / "reference_logps.pt").is_file()
    model = Qwen3ForCausalLM.from_pretrained(checkpoint, dtype=torch.float32, attn_implementation="eager")
    resumed = build(model, tmp_path / "resumed", resume_checkpoint=str(checkpoint), policy_from_checkpoint=True)
    assert resumed.train_dataset.to_dict() == trainer.train_dataset.to_dict()
    assert resumed.train(resume_from_checkpoint=str(checkpoint)).global_step == 2
    for actual, expected in zip(resumed.model.parameters(), trainer.model.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    exported = tmp_path / "export"
    resumed.save_model(str(exported))
    stock, info = Qwen3ForCausalLM.from_pretrained(
        exported, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"]
    inputs = {key: value for key, value in _batch().items() if key != "completion_mask"}
    with torch.no_grad():
        torch.testing.assert_close(stock(**inputs).logits, resumed.model(**inputs).logits, rtol=0, atol=0)


def test_bf16_matched_oracle_uses_strict_gradient_boundary():
    limit = dpo_scoring.FP32_GRAD_REL_L2
    expected = {"backbone.weight": torch.ones(8, dtype=torch.float64)}
    inside = {"backbone.weight": expected["backbone.weight"] * (1 + limit - 1e-4)}
    outside = {"backbone.weight": expected["backbone.weight"] * (1 + limit + 1e-4)}
    assert inspect.signature(assert_dpo_gradients_match).parameters["tolerance"].default == limit
    assert assert_dpo_gradients_match(inside, expected, bf16=True) == pytest.approx(limit - 1e-4)
    with pytest.raises(AssertionError, match="relative L2"):
        assert_dpo_gradients_match(outside, expected, bf16=True)
    with pytest.raises(AssertionError, match="backbone.weight"):
        assert_dpo_gradients_match(inside, expected, bf16=False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
