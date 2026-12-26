#!/usr/bin/env python
"""TRL options the on-policy trainers would drop are refused: ``use_adaptive_entropy`` (sidecar a sharded resume never
restores), chunked ``entropy_coef`` (detached, no gradient), the bias-corrected KL at sequence level (weighed by the
row's ratio), ``IterableDataset`` (the sampler needs a length)."""

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset, IterableDataset
from trl import GRPOConfig, GRPOTrainer

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.trainers.distillation.sdpg import DistributedSDPGTrainer
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.on_policy import OnPolicyGRPOInitMixin
from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer

_ROWS = [{"prompt": "p"}] * 4


def _training_args(**fields):
    defaults = {
        "beta": 0.0,
        "use_liger_kernel": False,
        "use_adaptive_entropy": False,
        "entropy_coef": 0.0,
        "importance_sampling_level": "token",
        "use_bias_correction_kl": True,
    }
    return SimpleNamespace(**(defaults | fields))


@pytest.fixture
def begin(monkeypatch):
    monkeypatch.setattr(DistributedTrainerMixin, "_init_distributed_config", lambda self, kwargs, **_: kwargs)

    def run(ctor_args=(), *, config=None, chunked=False, custom_loader=False, **kwargs):
        trainer = object.__new__(DistributedOnlineGRPOTrainer)
        trainer._use_chunked_grpo_logprobs = chunked
        trainer._needs_custom_dataloader = lambda: custom_loader
        if not ctor_args:
            kwargs["args"] = config or _training_args()
        return trainer._begin_on_policy_init(ctor_args, kwargs)

    return run


def test_adaptive_entropy_is_refused(begin):
    with pytest.raises(ValueError, match="use_adaptive_entropy"):
        begin(config=_training_args(use_adaptive_entropy=True))


def test_an_entropy_bonus_is_refused_only_on_the_chunked_sweep(begin):
    with pytest.raises(ValueError, match="detached entropy"):
        begin(chunked=True, config=_training_args(entropy_coef=0.01))
    begin(chunked=False, config=_training_args(entropy_coef=0.01))


def test_the_bias_corrected_kl_at_sequence_level_is_refused_on_trls_default(begin, tmp_path):
    """The refused config is TRL's own: ``use_bias_correction_kl`` is on unless set off."""
    config = GRPOConfig(
        output_dir=str(tmp_path), importance_sampling_level="sequence", beta=0.04, num_generations=2, bf16=False
    )
    with pytest.raises(ValueError, match="row's sequence ratio") as refused:
        begin(config=config)
    message = str(refused.value)
    for remedy in ("use_bias_correction_kl: false", "importance_sampling_level: token", "beta: 0.0"):
        assert remedy in message, message


@pytest.mark.parametrize(
    "fields",
    [
        {"use_bias_correction_kl": False},
        {"importance_sampling_level": "token"},
        {"beta": 0.0},
    ],
    ids=["plain-k3", "token-level", "no-kl"],
)
def test_each_way_out_of_the_sequence_level_kl_refusal_passes(begin, fields):
    begin(config=_training_args(**({"importance_sampling_level": "sequence", "beta": 0.04} | fields)))


class _KLHost:
    """TRL's real ``_compute_loss`` on a bare host whose policy log-probs are a leaf tensor, at zero advantage, so only
    the KL term carries a gradient."""

    def __init__(self, logps: torch.Tensor, level: str):
        self.logps = logps
        self.importance_sampling_level = level
        self.beta = 1.0
        self.loss_type = "dapo"
        self.top_entropy_quantile, self.off_policy_mask_threshold = 1.0, None
        self.epsilon_low = self.epsilon_high = 0.2
        self.use_vllm = self.vllm_importance_sampling_correction = False
        self._entropy_bonus_enabled = self.aux_loss_enabled = False
        self.current_gradient_accumulation_steps = 1
        self.args = SimpleNamespace(delta=None, use_bias_correction_kl=True, steps_per_generation=1)
        self.accelerator = SimpleNamespace(num_processes=1, gather=lambda t: t, reduce=lambda t, reduction: t)
        self.model = SimpleNamespace(training=True)
        self._metrics = defaultdict(lambda: defaultdict(list))

    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, **kwargs):
        return self.logps, torch.zeros_like(self.logps), None


def _kl_gradients(level: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(TRL's, per-token-weighted, row-weighted)`` gradients of the KL term wrt the policy log-probs, off-policy."""
    generator = torch.Generator().manual_seed(0)
    rows, width = 2, 5
    logps = (-0.1 - torch.rand(rows, width, generator=generator, dtype=torch.float64)).requires_grad_()
    old = logps.detach() + 0.3 * torch.randn(rows, width, generator=generator, dtype=torch.float64)
    ref = logps.detach() + 0.5 * torch.randn(rows, width, generator=generator, dtype=torch.float64)
    batch = {
        "prompt_ids": torch.zeros(rows, 1, dtype=torch.long),
        "prompt_mask": torch.ones(rows, 1, dtype=torch.long),
        "completion_ids": torch.zeros(rows, width, dtype=torch.long),
        "completion_mask": torch.ones(rows, width, dtype=torch.long),
        "advantages": torch.zeros(rows, dtype=torch.float64),
        "num_items_in_batch": torch.tensor(float(rows * width)),
        "old_per_token_logps": old,
        "ref_per_token_logps": ref,
    }
    (trl,) = torch.autograd.grad(GRPOTrainer._compute_loss(_KLHost(logps, level), None, batch), logps)

    def weighted_kl_gradient(weight) -> torch.Tensor:
        k3 = torch.exp(ref - logps) - (ref - logps) - 1
        (grad,) = torch.autograd.grad((k3 * torch.exp(weight(logps - old))).sum() / (rows * width), logps)
        return grad

    per_token = weighted_kl_gradient(lambda log_ratio: log_ratio)
    row = weighted_kl_gradient(lambda log_ratio: log_ratio.mean(-1, keepdim=True))
    return trl, per_token, row


def test_trl_weighs_the_sequence_level_kl_by_the_rows_ratio():
    """What the refusal stands on. A TRL that weighs the KL by each token's ratio at either level fails here: then lift
    the refusal in reject_unhonored_trl_options."""
    trl, per_token, _ = _kl_gradients("token")
    torch.testing.assert_close(trl, per_token)
    trl, per_token, row = _kl_gradients("sequence")
    torch.testing.assert_close(trl, row)
    assert not torch.allclose(trl, per_token, atol=1e-3), "TRL now weighs the sequence-level KL per token"


@pytest.mark.parametrize(
    "datasets",
    [
        {"train_dataset": IterableDataset.from_generator(lambda: iter(_ROWS))},
        {"eval_dataset": {"held_out": IterableDataset.from_generator(lambda: iter(_ROWS))}},
    ],
    ids=["train", "eval_split"],
)
def test_an_iterable_dataset_is_refused_on_the_dp_sharded_loader(begin, datasets):
    with pytest.raises(ValueError, match="IterableDataset"):
        begin(custom_loader=True, **datasets)
    begin(custom_loader=False, **datasets)


def test_a_positional_iterable_train_dataset_is_refused(begin):
    """``GRPOTrainer(model, reward_funcs, args, train_dataset, ...)``."""
    iterable = IterableDataset.from_generator(lambda: iter(_ROWS))
    with pytest.raises(ValueError, match="train_dataset is an IterableDataset"):
        begin((None, None, _training_args(), iterable), custom_loader=True)


def test_a_map_style_dataset_passes(begin):
    begin(custom_loader=True, train_dataset=Dataset.from_list(_ROWS), eval_dataset=Dataset.from_list(_ROWS))


class _GateReached(Exception):
    pass


@pytest.mark.parametrize(
    ("trainer_cls", "kwargs"),
    [
        (DistributedOnlineGRPOTrainer, {"use_chunked_grpo_logprobs": True}),
        (
            DistributedAsyncEnvironmentalGRPOTrainer,
            {"async_config": AsyncRolloutConfig(use_chunked_grpo_logprobs=True)},
        ),
        (
            DistributedSDPGTrainer,
            {"use_chunked_grpo_logprobs": True, "sdpg_answer_field": "answer", "opd_positive_advantage_only": True},
        ),
    ],
    ids=lambda v: getattr(v, "__name__", ""),
)
def test_each_constructor_reads_the_chunked_switch_before_the_gate(monkeypatch, trainer_cls, kwargs):
    seen = []

    def begin_on_policy_init(self, args, kwargs):
        seen.append(getattr(self, "_use_chunked_grpo_logprobs", None))
        raise _GateReached

    monkeypatch.setattr(OnPolicyGRPOInitMixin, "_begin_on_policy_init", begin_on_policy_init)
    with pytest.raises(_GateReached):
        trainer_cls(**kwargs)
    assert seen == [True]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
