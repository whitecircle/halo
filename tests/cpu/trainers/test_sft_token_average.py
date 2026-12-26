#!/usr/bin/env python
"""SFT's token-averaged loss on multimodal ``*ForConditionalGeneration`` classes, router aux loss, MTP, CP, opt-outs,
and the unequal-batch eval escape hatch (issue #559). Compares gradients against the exact token mean, because the
logged loss barely moves on tiny random models."""

import datetime
from functools import partial
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from accelerate import Accelerator
from datasets import Dataset
from peft import LoraConfig
from torch.utils.data import IterableDataset
from transformers import (
    AutoModelForImageTextToText,
    GenerationConfig,
    PretrainedConfig,
    PreTrainedModel,
    PrinterCallback,
)
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.trainer import Trainer
from trl import SFTConfig

from halo.distributed import fsdp, mesh
from halo.distributed.context_parallel.ulysses_model import UlyssesModel
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.model_preparation import apply_family_patches
from halo.model_loading.parallel.model_source import ModelSource
from halo.model_loading.parallel.mtp_head import attach_mtp_head
from halo.models.external_tables import named_external_tables
from halo.models.mtp.spec import MtpHeadRequest, MtpObjective
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.composite_rows import COMPOSITE_FAMILIES
from tests.common.gloo import run_gloo_ranks
from tests.common.mtp_heads import MTP_TINY_FAMILIES, write_checkpoint_with_tail
from tests.common.offline_grpo import make_offline_tokenizer
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import (
    TINY_MOE_FAMILIES,
    tiny_family_model,
)

# All ids sit in [6, 37]: safely below Gemma 4's vocab_size=128 and away from special/image tokens.
_SEQ_LEN = 32
_BASE_IDS = list(range(6, 6 + _SEQ_LEN))
_TARGET_COUNTS = (1, 2, 5, 20)
_OPT_OUT_FAMILIES = frozenset(
    {
        "gemma4",
        "glm5_next",
        "inkling2",
        "inkling2_loop",
        "inkling_mm_model",
        "muse_glimmer",
        "muse_spark",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen3_vl",
        "qwen3_vl_deepstack",
        "qwen4_exp",
        "qwen4_moe",
    }
)
_ALL_FAMILIES = {**COMPOSITE_FAMILIES, "muse_spark": TINY_MOE_FAMILIES["muse_spark"]}
_PG_TIMEOUT = datetime.timedelta(seconds=120)
_GRAD_RTOL = 1e-4
_GRAD_ATOL = 1e-5
_AUX_COEF = 1.0
_MTP_WEIGHT = 0.5


def _rows(target_counts: tuple[int, ...] = _TARGET_COUNTS) -> list[dict]:
    """Fixed-length rows whose leading positions are masked (position 0 included, so unshifted losses match too)."""
    return [
        {
            "input_ids": list(_BASE_IDS),
            "attention_mask": [1] * _SEQ_LEN,
            "labels": [LABEL_IGNORE_INDEX] * (_SEQ_LEN - count) + _BASE_IDS[_SEQ_LEN - count :],
        }
        for count in target_counts
    ]


def _batch(rows: list[dict]) -> dict[str, torch.Tensor]:
    return {key: torch.tensor([row[key] for row in rows]) for key in ("input_ids", "attention_mask", "labels")}


def _trainer(
    model,
    output_dir: str,
    rows,
    *,
    batch_size: int = 1,
    grad_accum: int = 1,
    world_size: int = 1,
    rank: int = 0,
    parallelism_config=None,
    trainer_cls=DistributedSFTTrainer,
    moe_balancing: str | None = None,
    peft_config: LoraConfig | None = None,
    **config_kwargs,
) -> DistributedSFTTrainer:
    args = SFTConfig(
        output_dir=output_dir,
        use_cpu=True,
        bf16=False,
        max_length=_SEQ_LEN,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=grad_accum,
        max_steps=1,
        learning_rate=0.0,
        loss_type="nll",
        gradient_checkpointing=False,
        use_liger_kernel=False,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
        dataset_kwargs={"skip_prepare_dataset": True},
        **config_kwargs,
    )
    trainer_kwargs = {} if moe_balancing is None else {"moe_balancing": moe_balancing}
    if parallelism_config is None:
        parallelism_config = make_parallelism_config(world_size=world_size, gpus_per_node=world_size, rank=rank)
    trainer = trainer_cls(
        model=model,
        args=args,
        train_dataset=rows,
        processing_class=make_offline_tokenizer(),
        parallelism_config=parallelism_config,
        peft_config=peft_config,
        **trainer_kwargs,
    )
    trainer.remove_callback(PrinterCallback)
    return trainer


def _step_grads(
    trainer: DistributedSFTTrainer, micro_batches: list[dict[str, torch.Tensor]]
) -> dict[str, torch.Tensor]:
    trainer.model.train()
    trainer.model.zero_grad(set_to_none=True)
    trainer.current_gradient_accumulation_steps = len(micro_batches)
    _, num_items = Trainer.get_batch_samples(trainer, iter(micro_batches), len(micro_batches), torch.device("cpu"))
    for batch in micro_batches:
        trainer.training_step(trainer.model, dict(batch), num_items)
    grads = {}
    for name, param in trainer.model.named_parameters():
        if param.grad is not None:
            grad = param.grad.detach()
            if hasattr(grad, "full_tensor"):
                grad = grad.full_tensor()
            grads[name] = grad.clone()
    return grads


def _assert_grads_match(got: dict[str, torch.Tensor], want: dict[str, torch.Tensor], label: str) -> None:
    assert got.keys() == want.keys() and got, f"{label}: gradient keys changed"
    for name in sorted(want):
        torch.testing.assert_close(got[name], want[name], rtol=_GRAD_RTOL, atol=_GRAD_ATOL, msg=f"{label}: {name}")


def _attach_synthetic_ngram_tables(model) -> None:
    generator = torch.Generator().manual_seed(0)
    for _, table in named_external_tables(model):
        rows_per_part, remainder = divmod(table.rows, table.part_count)
        assert remainder == 0
        table.parts = tuple(
            torch.randn(rows_per_part, table.dim, generator=generator) for _ in range(table.part_count)
        )
        table.part_ends = torch.tensor([rows_per_part] * table.part_count).cumsum(0)


def _build_family(name: str, overrides: dict | None = None):
    if name == "inkling_mm_model":
        overrides = {"intermediate_size": 64, **(overrides or {})}
    torch.manual_seed(0)
    if name in ("qwen4_exp", "qwen4_moe"):
        config = tiny_family_model(_ALL_FAMILIES[name], overrides=overrides).config
        apply_family_patches(config, "sdpa")
        torch.manual_seed(0)
        model = AutoModelForImageTextToText.from_config(config).float()
        _attach_synthetic_ngram_tables(model)
        return model
    return tiny_family_model(_ALL_FAMILIES[name], overrides=overrides).float()


@pytest.mark.parametrize("family", sorted(_ALL_FAMILIES))
def test_gradient_accumulation_matches_the_token_mean_gradient(family, tmp_path):
    rows = _rows()
    whole = _batch(rows)
    split = [_batch([row]) for row in rows]
    trainer = _trainer(_build_family(family), str(tmp_path), Dataset.from_list(rows), batch_size=1, grad_accum=4)
    if family in _OPT_OUT_FAMILIES:
        assert trainer.model_accepts_loss_kwargs is True, family
    expected = _step_grads(trainer, [whole])
    actual = _step_grads(trainer, split)
    _assert_grads_match(actual, expected, family)


def test_peft_wrapped_vlm_enables_token_average(tmp_path):
    rows = _rows()
    peft_config = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"])
    trainer = _trainer(
        _build_family("qwen3_5_moe"),
        str(tmp_path),
        Dataset.from_list(rows),
        grad_accum=4,
        peft_config=peft_config,
    )
    assert trainer.model_accepts_loss_kwargs is True
    expected = _step_grads(trainer, [_batch(rows)])
    actual = _step_grads(trainer, [_batch([row]) for row in rows])
    _assert_grads_match(actual, expected, "qwen3_5_moe_lora")


def _two_rank_worker(rank: int, output_dir: str, families: list[str]) -> None:
    rows = _rows()
    dataset = Dataset.from_list(rows)
    local_batches = [_batch([row]) for row in rows[2 * rank : 2 * rank + 2]]
    with patch.object(fsdp, "build_dp_mesh", partial(mesh.build_dp_mesh, device_type="cpu")):
        for family in families:
            trainer = _trainer(
                _build_family(family), output_dir, dataset, batch_size=1, grad_accum=2, world_size=2, rank=rank
            )
            if family in _OPT_OUT_FAMILIES:
                assert trainer.model_accepts_loss_kwargs is True, family
            actual = _step_grads(trainer, local_batches)
            expected = torch.load(Path(output_dir) / f"expected_{family}.pt", weights_only=True)
            _assert_grads_match(actual, expected, f"2-rank {family}")
            del trainer, actual, expected


def test_two_gloo_ranks_match_the_one_rank_token_mean_gradient(tmp_path):
    rows = _rows()
    dataset = Dataset.from_list(rows)
    whole_batch = _batch(rows)
    families = sorted(_ALL_FAMILIES)
    for family in families:
        ref_trainer = _trainer(_build_family(family), str(tmp_path), dataset, batch_size=4, grad_accum=1)
        expected = _step_grads(ref_trainer, [whole_batch])
        torch.save(expected, tmp_path / f"expected_{family}.pt")
        del ref_trainer, expected
    run_gloo_ranks(_two_rank_worker, 2, str(tmp_path), families, pg_timeout=_PG_TIMEOUT)


def _router_grads(grads: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    found = {name: grad for name, grad in grads.items() if ".gate." in name}
    assert found, "expected router gradients"
    return found


@pytest.mark.parametrize("processes", [1, 2])
def test_composite_moe_router_aux_loss_stays_weighted_once_per_step(tmp_path, processes, monkeypatch):
    rows = _rows((2, 16))
    overrides = {"router_aux_loss_coef": _AUX_COEF, "output_router_logits": True}
    no_aux_overrides = {"router_aux_loss_coef": 0.0, "output_router_logits": True}

    def build_and_step(model_overrides):
        model = _build_family("qwen3_5_moe", overrides=model_overrides)
        trainer = _trainer(model, str(tmp_path), Dataset.from_list(rows), moe_balancing="aux_loss")
        assert trainer.model_accepts_loss_kwargs is True
        monkeypatch.setattr(Accelerator, "num_processes", property(lambda self: processes))
        return _step_grads(trainer, [_batch([row]) for row in rows])

    # Standalone raw mean aux loss gradient across the two micro-batches.
    aux_model = _build_family("qwen3_5_moe", overrides=overrides)
    aux_model.train()
    aux_model.zero_grad(set_to_none=True)
    for row in rows:
        (aux_model(**_batch([row])).aux_loss / len(rows)).backward()
    raw_aux_grads = {
        name: param.grad.detach().clone()
        for name, param in aux_model.named_parameters()
        if ".gate." in name and param.grad is not None
    }
    assert raw_aux_grads

    with_aux = _router_grads(build_and_step(overrides))
    without_aux = _router_grads(build_and_step(no_aux_overrides))
    for name, aux_grad in raw_aux_grads.items():
        torch.testing.assert_close(
            with_aux[name] - without_aux[name], _AUX_COEF * aux_grad, rtol=_GRAD_RTOL, atol=_GRAD_ATOL, msg=name
        )


@pytest.mark.parametrize("loss_type", ["hard", "soft"])
def test_composite_vlm_with_mtp_head_matches_the_token_mean_gradient(tmp_path, loss_type):
    ckpt = tmp_path / "ckpt"
    write_checkpoint_with_tail("qwen3_5_moe", ckpt, per_expert=True)
    rows = _rows((2, 16))
    whole = _batch(rows)
    split = [_batch([row]) for row in rows]

    def build():
        torch.manual_seed(0)
        model = tiny_family_model(MTP_TINY_FAMILIES["qwen3_5_moe"]).float()
        attach_mtp_head(
            model,
            MtpHeadRequest(MtpObjective(weight=_MTP_WEIGHT, loss_type=loss_type, scope="joint")),
            pc=make_parallelism_config(world_size=1, gpus_per_node=1),
            source=ModelSource(str(ckpt), None, str(ckpt)),
            dtype=torch.float32,
            wraps_experts=False,
            preserve_checkpoint_precision=False,
        )
        return _trainer(model, str(tmp_path / "run"), Dataset.from_list(rows), batch_size=1, grad_accum=2)

    ref = build()
    assert ref.model_accepts_loss_kwargs is True
    expected = _step_grads(ref, [whole])
    actual = _step_grads(build(), split)
    assert any(name.startswith("mtp.") for name in actual), "expected MTP head gradients"
    _assert_grads_match(actual, expected, f"mtp_{loss_type}")


def _cp_mode_worker(rank: int, output_dir: str) -> None:
    rows = _rows((4, 4))
    with patch.object(fsdp, "build_dp_mesh", partial(mesh.build_dp_mesh, device_type="cpu")):
        pc = make_parallelism_config(world_size=2, gpus_per_node=2, rank=rank, cp_size=2)
        model = _build_family("qwen3_vl")
        model.config.text_config._attn_implementation = "flash_attention_2"
        wrapped = UlyssesModel(model, pc.cp_config())
        trainer = _trainer(wrapped, output_dir, Dataset.from_list(rows), parallelism_config=pc)
    assert trainer.model_accepts_loss_kwargs is False


def test_cp_mode_keeps_loss_kwargs_disabled(tmp_path):
    run_gloo_ranks(_cp_mode_worker, 2, str(tmp_path), pg_timeout=datetime.timedelta(seconds=60))


def test_loss_is_own_mean_subclass_keeps_loss_kwargs_disabled(tmp_path):
    class _OwnMeanSFT(DistributedSFTTrainer):
        LOSS_IS_OWN_MEAN = True

    rows = _rows((2, 16))
    trainer = _trainer(_build_family("qwen3_5_moe"), str(tmp_path), Dataset.from_list(rows), trainer_cls=_OwnMeanSFT)
    assert trainer.model_accepts_loss_kwargs is False
    assert trainer.loss_is_scaled_for_ga is False


class _StandInConfig(PretrainedConfig):
    model_type = "stand_in_test"

    def __init__(self, vocab_size: int = 64, **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size


class _StandInModel(PreTrainedModel):
    """A shifted causal-LM class with no ``accepts_loss_kwargs`` flag and no ``**kwargs``; subclasses vary what the
    real families don't."""

    config_class = _StandInConfig
    stand_in_loss_type = "ForCausalLM"

    def __init__(self, config: _StandInConfig):
        super().__init__(config)
        self.loss_type = self.stand_in_loss_type
        self.generation_config = GenerationConfig()
        self.weight = torch.nn.Parameter(torch.zeros(config.vocab_size))

    def forward(self, input_ids=None, attention_mask=None, labels=None):
        raise NotImplementedError("only the trainer's construction reads this class")


class _NoFlagModel(_StandInModel):
    __module__ = "transformers.models.stand_in.modeling_no_flag"


class _UnshiftedOptOutModel(_StandInModel):
    __module__ = "transformers.models.stand_in.modeling_unshifted"
    accepts_loss_kwargs = False
    stand_in_loss_type = None


@pytest.mark.parametrize(("model_cls", "shifts_labels"), [(_NoFlagModel, True), (_UnshiftedOptOutModel, False)])
def test_only_a_flagged_shifted_loss_class_is_switched_on(model_cls, shifts_labels, tmp_path):
    trainer = _trainer(model_cls(_StandInConfig()), str(tmp_path), Dataset.from_list(_rows((2, 16))))
    assert trainer._loss_shifts_labels is shifts_labels
    assert trainer.model_accepts_loss_kwargs is False


class _RemoteOptOutModel(_StandInModel):
    """Stands in for a remote-code model whose forward accepts ``**kwargs`` yet ignores ``num_items_in_batch``."""

    __module__ = "transformers_modules.vendor.modeling_custom"
    accepts_loss_kwargs = False

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        shifted = labels[:, 1:]
        mask = shifted != LABEL_IGNORE_INDEX
        per_token = self.weight[shifted.clamp_min(0)].pow(2)
        loss = (per_token * mask).sum() / mask.sum().clamp_min(1)
        return CausalLMOutputWithPast(loss=loss)


def test_remote_code_opt_out_keeps_loss_kwargs_disabled_and_uninflated(tmp_path):
    rows = _rows()
    model = _RemoteOptOutModel(_StandInConfig())
    with torch.no_grad():
        model.weight.fill_(1.0)
    trainer = _trainer(model, str(tmp_path), Dataset.from_list(rows), batch_size=1, grad_accum=4)
    assert trainer._loss_shifts_labels, "the remote class must otherwise qualify for token averaging"
    assert trainer.model_accepts_loss_kwargs is False
    actual = _step_grads(trainer, [_batch([row]) for row in rows])["weight"]
    expected = torch.zeros_like(actual)
    for row in rows:
        valid = [token for token in row["labels"][1:] if token != LABEL_IGNORE_INDEX]
        for token in valid:
            expected[token] += 2.0 / (len(valid) * len(rows))
    torch.testing.assert_close(actual, expected, rtol=_GRAD_RTOL, atol=_GRAD_ATOL)


def test_instance_level_opt_out_is_respected(tmp_path):
    rows = _rows((2, 16))
    model = _build_family("qwen3_5")
    model.accepts_loss_kwargs = False
    trainer = _trainer(model, str(tmp_path), Dataset.from_list(rows))
    assert trainer.model_accepts_loss_kwargs is False


def _local_eval_loss(model, rows: list[dict]) -> float:
    """Mean of per-row scalar losses, matching HF's evaluation_loop at batch size 1 without token averaging."""
    model.eval()
    with torch.no_grad():
        return sum(float(model(**_batch([row])).loss) for row in rows) / len(rows)


def _check_uneven_eval(rank: int, output_dir: str, eval_dataset, rank0_rows: list[dict], accelerator_config) -> None:
    """Evaluate a split whose ranks hold different batch counts; rank 0 must log its own loss."""
    with patch.object(fsdp, "build_dp_mesh", partial(mesh.build_dp_mesh, device_type="cpu")):
        trainer = _trainer(
            _build_family("qwen3_5"),
            output_dir,
            Dataset.from_list(_rows((4, 4))),
            world_size=2,
            rank=rank,
            accelerator_config=accelerator_config,
        )
        assert trainer.model_accepts_loss_kwargs is True
        assert trainer.args.average_tokens_across_devices is True
        metrics = trainer.evaluate(eval_dataset=eval_dataset)
        assert trainer.args.average_tokens_across_devices is True
        if rank == 0:
            expected = _local_eval_loss(_build_family("qwen3_5"), rank0_rows)
            assert metrics["eval_loss"] == pytest.approx(expected, rel=1e-4)


def _eval_even_batches_false_worker(rank: int, output_dir: str) -> None:
    rows = _rows((1, 5, 20))
    # accelerate hands even_batches=False rows in round-robin order: rank 0 receives rows 0 and 2.
    _check_uneven_eval(rank, output_dir, Dataset.from_list(rows), [rows[0], rows[2]], {"even_batches": False})


def test_even_batches_false_eval_does_not_hang_and_restores_flag(tmp_path):
    run_gloo_ranks(_eval_even_batches_false_worker, 2, str(tmp_path), pg_timeout=datetime.timedelta(seconds=60))


class _PerRankStream(IterableDataset):
    column_names = ["input_ids", "attention_mask", "labels"]

    def __init__(self, rows: list[dict]):
        self._rows = rows

    def __iter__(self):
        yield from self._rows


def _eval_streaming_worker(rank: int, output_dir: str) -> None:
    rank_rows = _rows((20,) if rank == 0 else (2,))
    _check_uneven_eval(rank, output_dir, _PerRankStream(rank_rows), rank_rows, {"dispatch_batches": False})


def test_streaming_eval_logs_rank0_local_loss_and_restores_flag(tmp_path):
    run_gloo_ranks(_eval_streaming_worker, 2, str(tmp_path), pg_timeout=datetime.timedelta(seconds=60))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
