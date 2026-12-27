"""Halo's TRL-based trainers on tiny CPU models, built by :class:`Run` and driven through ``train()`` and
``evaluate()``. :data:`ARMS` holds each method's trainer and config class: a replacement for TRL enters there, or as
another :class:`Arm`, and everything recorded from a run stays as it is."""

from __future__ import annotations

import contextlib
import os
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from unittest import mock

import datasets
import torch
from datasets import Dataset
from transformers import PreTrainedModel, Qwen3Config, Qwen3ForSequenceClassification, TrainerCallback
from trl import DPOConfig, GRPOConfig, KTOConfig, RewardConfig, SFTConfig

from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.grpo import online
from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer
from halo.trainers.preference.dpo import DistributedDPOTrainer
from halo.trainers.preference.kto import DistributedKTOTrainer
from halo.trainers.reward.bradley_terry import DistributedRewardTrainer
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.composite_rows import noise_picture
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.tiny_models import (
    TINY_DENSE_FAMILY,
    TINY_MOE_FAMILIES,
    TINY_MOE_VLM_FAMILIES,
    padded_vocab_size,
    tiny_family_model,
    word_level_tokenizer,
)
from tests.common.tiny_processors import tiny_processor

# "or" is left out, so one reply holds an unknown token.
_WORDS = "user assistant one two three four five six seven eight nine ten is the sum of and".split()
# As the hub's templates do, it renders the tools, and a variable that also opens the reply it asks for: that prompt ends
# on a token the full conversation lacks.
_CHAT_TEMPLATE = (
    "{% for tool in tools or [] %}{{ tool['name'] }} {% endfor %}{% if effort %}{{ effort }} {% endif %}"
    "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} <eos> {% endfor %}"
    "{% if add_generation_prompt %}assistant {% if effort %}{{ effort }} {% endif %}{% endif %}"
)
_TINY_SHAPE = {
    "num_hidden_layers": 1,
    "hidden_size": 16,
    "intermediate_size": 32,
    "head_dim": 8,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
}
# Picked so that KTO's KL is above zero, where its clamp ends, and DPO's policy predicts a completion token right.
_POLICY_SEED, _REFERENCE_SEED = 18, 118
_WEIGHT_STD = 0.3
# The log-prob these weights give a token on average: the rounds below put their sampled log-probs around it, so the
# importance ratios fall on both sides of every clip bound.
_TYPICAL_LOGPROB = -4.85
# The parameters a gradient probe is kept for: both ends of the network, its attention, and an MoE's router.
_PROBED_MODULES = ("embed_tokens", "q_proj", "gate", "lm_head", "score")

# (prompt, chosen, rejected). The prompts take 7, 10, 6 and 5 tokens once templated.
PAIRS = (
    ("one and two is", "three", "four or five six"),
    ("the sum of two and four is", "six is the sum", "ten"),
    ("five and five", "ten", "the sum is nine"),
    ("eight is", "two and six is eight", "one"),
)


def _turn(role: str, content) -> dict:
    return {"role": role, "content": content}


def message_pairs(pairs=PAIRS) -> list[dict]:
    return [
        {
            "prompt": [_turn("user", prompt)],
            "chosen": [_turn("assistant", chosen)],
            "rejected": [_turn("assistant", rejected)],
        }
        for prompt, chosen, rejected in pairs
    ]


def prompt_rows() -> list[dict]:
    return [{"prompt": row["prompt"]} for row in message_pairs()]


def token_rows() -> list[dict]:
    """Four pre-tokenized rows of 9 to 6 tokens, trained past their first five."""
    rows = [([2, 4 + i, 5, 6, 1, 3, 7 + i, 8, 1], [LABEL_IGNORE_INDEX] * 5 + [3, 7 + i, 8, 1]) for i in range(4)]
    return [{"input_ids": ids[: 9 - i], "labels": labels[: 9 - i]} for i, (ids, labels) in enumerate(rows)]


def image_pairs() -> list[dict]:
    """Two pairs whose question holds a picture, in the words of :func:`tiny_processor`'s tokenizer."""

    def text(words: str) -> dict:
        return {"type": "text", "text": words}

    return [
        {
            "images": [noise_picture(i, 64, 64)],
            "prompt": [_turn("user", [{"type": "image"}, text("Describe the image")])],
            "chosen": [_turn("assistant", [text("noise " * (i + 1))])],
            "rejected": [_turn("assistant", [text("A square")])],
        }
        for i in range(2)
    ]


def unpaired(pairs: list[dict]) -> list[dict]:
    """``pairs`` as KTO's own rows, the chosen reply of every second pair and the rejected one of the others."""
    return [
        {key: value for key, value in pair.items() if key not in ("chosen", "rejected")}
        | {"completion": pair["chosen" if i % 2 else "rejected"], "label": bool(i % 2)}
        for i, pair in enumerate(pairs)
    ]


def _tokenizer():
    tokenizer = word_level_tokenizer(_WORDS)
    tokenizer.chat_template = _CHAT_TEMPLATE
    return tokenizer


def _seeded(model: PreTrainedModel, seed: int) -> PreTrainedModel:
    """``model`` in float64, every parameter drawn from ``seed``, so its values are independent of its build."""
    generator = torch.Generator().manual_seed(seed)
    model = model.double()
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=generator, dtype=param.dtype) * _WEIGHT_STD)
    return model


def _causal_model(seed: int, tokenizer) -> PreTrainedModel:
    return _seeded(tiny_family_model(TINY_DENSE_FAMILY, tokenizer, overrides=_TINY_SHAPE), seed)


def moe_model(seed: int, tokenizer) -> PreTrainedModel:
    overrides = {"num_hidden_layers": 1, "router_aux_loss_coef": 0.1, "output_router_logits": True}
    return _seeded(tiny_family_model(TINY_MOE_FAMILIES["qwen3_moe"], tokenizer, overrides=overrides), seed)


def vision_model(seed: int, processor) -> PreTrainedModel:
    return _seeded(tiny_family_model(TINY_MOE_VLM_FAMILIES["qwen3_5_moe"], processor.tokenizer), seed)


def _reward_model(seed: int, tokenizer) -> PreTrainedModel:
    vocabulary = {"vocab_size": padded_vocab_size(tokenizer), "pad_token_id": tokenizer.pad_token_id}
    config = Qwen3Config(**(TINY_QWEN3_CONFIG | _TINY_SHAPE | vocabulary), num_labels=1)
    return _seeded(Qwen3ForSequenceClassification(config), seed)


def _words(completion) -> list[str]:
    return completion[0]["content"].split()


def length_reward(completions, **_) -> list[float]:
    return [len(_words(completion)) / 4 for completion in completions]


def ten_reward(completions, **_) -> list[float]:
    return [float("ten" in _words(completion)) for completion in completions]


def partial_reward(completions, **_) -> list[float | None]:
    """:func:`length_reward`, declining to score a reply that holds a ``ten``."""
    lengths, tens = length_reward(completions), ten_reward(completions)
    return [None if ten else length for length, ten in zip(lengths, tens, strict=True)]


@dataclass(frozen=True)
class Arm:
    """What trains one method: its trainer and config class, the config fields these models need, and the model builder
    ``policy(seed, processing_class)``, called again for the reference."""

    trainer: Callable
    config: type
    fields: dict
    rows: Callable[[], list[dict]]
    policy: Callable[[int, object], PreTrainedModel] = _causal_model
    processing_class: Callable[[], object] = _tokenizer


ARMS = {
    "sft": Arm(
        DistributedSFTTrainer,
        SFTConfig,
        {"dataset_kwargs": {"skip_prepare_dataset": True}, "loss_type": "nll"},
        token_rows,
    ),
    "dpo": Arm(DistributedDPOTrainer, DPOConfig, {}, message_pairs),
    "kto": Arm(DistributedKTOTrainer, KTOConfig, {}, message_pairs),
    "reward": Arm(DistributedRewardTrainer, RewardConfig, {}, message_pairs, _reward_model),
    "grpo": Arm(
        partial(DistributedOnlineGRPOTrainer, reward_funcs=[length_reward, ten_reward]),
        GRPOConfig,
        {
            "use_vllm": True,
            "vllm_mode": "server",
            "num_generations": 2,
            "max_completion_length": 6,
            "per_device_train_batch_size": 4,
            "beta": 0.0,
        },
        prompt_rows,
    ),
}


def vision_arm(method: str, rows: Callable[[], list[dict]]) -> Arm:
    arm = ARMS[method]
    fields = {**arm.fields, "remove_unused_columns": False}
    return Arm(arm.trainer, arm.config, fields, rows, vision_model, partial(tiny_processor, "qwen3_5_moe"))


class _StubRolloutClient:
    """A vLLM server's replies without one: every call deals the same seven completions in order."""

    base_url = "http://engine"
    # Lengths differ within each group of two, and one of the first four holds a "ten" and is cut before its <eos>.
    _REPLIES = (
        "ten is the sum of",
        "eight nine <eos>",
        "six <eos>",
        "four and four is <eos>",
        "one two three <eos>",
        "seven ten <eos>",
        "two <eos>",
    )
    # The word it returns no log-prob for, which TRL reads as NaN. Only a round of six replies or more holds it.
    _UNSCORED = "seven"

    def __init__(self, **_):
        tokenizer = _tokenizer()
        self._replies = [tokenizer(reply)["input_ids"] for reply in self._REPLIES]
        self._unscored = tokenizer.convert_tokens_to_ids(self._UNSCORED)

    def read_draft_counts(self) -> None:
        """It does not draft."""

    def init_communicator(self, device) -> None:
        pass

    def generate(self, prompts, n, **_) -> dict[str, list]:
        completions = [self._replies[i % len(self._replies)] for i in range(len(prompts) * n)]
        return {
            "prompt_ids": prompts,
            "completion_ids": completions,
            "logprobs": [
                [
                    [None if token == self._unscored else _TYPICAL_LOGPROB + 0.25 * ((3 * token + at) % 5 - 2)]
                    for at, token in enumerate(completion)
                ]
                for completion in completions
            ],
            "logprob_token_ids": [[[token] for token in completion] for completion in completions],
        }


def _scored_rounds() -> Iterator[dict[str, torch.Tensor]]:
    """Two scored rounds of four rows, completions of 2 to 5 tokens. Fresh tensors, as a generated round's are."""
    prompts = torch.tensor([[0, 0, 2, 4, 5, 3], [0, 2, 6, 7, 8, 3], [2, 16, 17, 18, 19, 3], [0, 0, 0, 2, 9, 3]])
    completions = torch.tensor([[6, 1, 0, 0, 0], [10, 15, 16, 17, 1], [14, 7, 1, 0, 0], [8, 9, 10, 1, 0]])
    mask = (completions != 0).long()
    drift = torch.tensor(
        [[-0.4, 0.3, 0, 0, 0], [0.5, -0.3, 0.05, -0.6, 0.2], [0.1, -0.1, 0.35, 0, 0], [-0.25, 0.45, -0.05, 0.6, 0]],
        dtype=torch.float64,
    )
    row_drift = torch.tensor([[0.2], [0.3], [-0.1], [0.4]], dtype=torch.float64)
    ratio = torch.tensor(
        [[0.9, 1.1, 0, 0, 0], [0.7, 1.0, 1.3, 0.8, 0.95], [1.05, 0.85, 1.0, 0, 0], [1.2, 0.6, 0.75, 1.0, 0]],
        dtype=torch.float64,
    )
    advantages = torch.tensor([1.0, -0.5, 0.75, -1.25], dtype=torch.float64)
    for round_advantages, num_items in ((advantages, 20), (advantages.flip(0), 17)):
        yield {
            "prompt_ids": prompts.clone(),
            "prompt_mask": (prompts != 0).long(),
            "completion_ids": completions.clone(),
            "completion_mask": mask.clone(),
            "tool_mask": torch.tensor([[1, 1, 0, 0, 0], [1, 1, 0, 1, 1], [1, 1, 1, 0, 0], [1, 0, 1, 1, 0]]),
            "advantages": round_advantages.clone(),
            "num_items_in_batch": torch.tensor(num_items),
            "old_per_token_logps": (_TYPICAL_LOGPROB + drift) * mask,
            "sampling_per_token_logps": (_TYPICAL_LOGPROB + drift / 2 + row_drift) * mask,
            "ref_per_token_logps": (_TYPICAL_LOGPROB - drift.flip(1) / 2) * mask,
            "importance_sampling_ratio": ratio.clone(),
        }


@dataclass(frozen=True)
class Run:
    """One trainer to build: ``arm``'s, with the config ``fields`` and dataset ``rows`` that set it apart, its models at
    ``dtype``. ``scored_rounds`` hands a GRPO trainer fixed rounds in place of the ones it would generate and score."""

    arm: Arm
    fields: dict = field(default_factory=dict)
    rows: list[dict] | None = None
    dtype: torch.dtype = torch.float64
    scored_rounds: bool = False

    def build(self, scratch: Path):
        """The trainer, one optimizer step long unless the fields say otherwise. Under :func:`recording`."""
        arm = self.arm
        args = arm.config(
            **{
                "output_dir": str(scratch / "run"),
                "use_cpu": True,
                "bf16": False,
                "gradient_checkpointing": False,
                "per_device_train_batch_size": 2,
                "max_grad_norm": 0.0,
                "max_steps": 1,
                "logging_steps": 1,
                "save_strategy": "no",
                "report_to": "none",
                "disable_tqdm": True,
                "seed": 0,
                **arm.fields,
                **self.fields,
            }
        )
        processing_class = arm.processing_class()
        # SFT and reward training take no reference, and GRPO refuses one it would not read.
        reads_reference = getattr(args, "beta", 0.0) != 0.0
        reference = (
            {"ref_model": arm.policy(_REFERENCE_SEED, processing_class).to(self.dtype)} if reads_reference else {}
        )
        dataset = Dataset.from_list(self.rows or arm.rows())
        trainer = arm.trainer(
            model=arm.policy(_POLICY_SEED, processing_class).to(self.dtype),
            args=args,
            train_dataset=dataset,
            eval_dataset=dataset,
            processing_class=processing_class,
            parallelism_config=ParallelismConfig(),
            **reference,
        )
        if self.scored_rounds:
            rounds = _scored_rounds()
            trainer._generate_and_score_completions = lambda inputs: next(rounds)
        return trainer


@contextlib.contextmanager
def recording() -> Iterator[Path]:
    """What a :class:`Run` is built and driven under; yields its scratch directory. One thread, as a reduction split
    another way rounds another way. A fresh datasets cache, as a packed split read back from an earlier run would hide
    a changed packer. No rollout server to generate from or push weights to."""
    threads = torch.get_num_threads()
    with tempfile.TemporaryDirectory() as scratch:
        cache = Path(scratch) / "datasets"
        with (
            mock.patch.dict(os.environ, {"HF_DATASETS_CACHE": str(cache)}),
            mock.patch.object(datasets.config, "HF_DATASETS_CACHE", cache),
            mock.patch.object(online, "TrlVLLMClient", _StubRolloutClient),
            mock.patch.object(DistributedOnlineGRPOTrainer, "_distributed_sync_weights", lambda self: None),
        ):
            torch.set_num_threads(1)
            try:
                yield Path(scratch)
            finally:
                torch.set_num_threads(threads)


@dataclass
class Trained(TrainerCallback):
    """What a finished ``train()`` consumed and produced: each micro-batch the loss read, the loss it returned, and the
    first optimizer step's gradients. The log is no substitute for the losses, which HF accumulates in float32."""

    batches: list[dict] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    gradients: dict[str, float] = field(default_factory=dict)

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        """Each probed parameter's gradient as its dot product with cos(0), cos(1), ...: one number that moves with
        any element and with their order."""
        if state.global_step:
            return
        for name, param in model.named_parameters():
            module = name.split(".")[-2]
            if module in _PROBED_MODULES:
                gradient = param.grad.double().flatten()
                self.gradients[module] = float(gradient @ torch.arange(len(gradient), dtype=torch.float64).cos())


def train_recorded(trainer) -> Trained:
    trained = Trained()
    compute_loss = trainer.compute_loss

    def recording_compute_loss(model, inputs, *args, **kwargs):
        trained.batches.append(dict(inputs))
        loss = compute_loss(model, inputs, *args, **kwargs)
        trained.losses.append(loss.item())
        return loss

    trainer.compute_loss = recording_compute_loss
    trainer.add_callback(trained)
    trainer.train()
    return trained
