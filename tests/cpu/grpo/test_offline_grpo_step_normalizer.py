"""The offline-GRPO denominator spans the whole optimizer step: how its rows split into accumulation micro-batches,
data-parallel ranks and context-parallel shards leaves every row's gradient unchanged. The stub trainers train each
row's own per-token log-probs, so a row's gradient is its weight in the step; the real trainer runs HF's train loop."""

import copy
import datetime
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from datasets import Dataset
from torch import nn
from transformers import Trainer, TrainerCallback

from halo.data.collators.offline_grpo import (
    REF_PER_TOKEN_LOGPS_COLUMN,
    OfflineGRPOCPDataCollatorWithPadding,
    OfflineGRPODataCollatorWithPadding,
)
from halo.distributed.context_parallel.sequence_chunks import cp_chunk_bounds
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.objective.offline_loss import LOSS_TYPES
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.metrics.world_metrics import WorldMetrics
from tests.common.gloo import run_gloo_ranks
from tests.common.offline_grpo import completion_logps, make_offline_tokenizer, offline_grpo_config
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

# Row r's prompt is the single token ROW_TOKEN + r, which the stub scorers read back to pick the row's log-probs.
ROW_TOKEN = 50
WIDTH = 8
# Group A is one completion (row 0); group B is three (rows 1-3).
GROUP_SIZES = [1, 3, 3, 3]
UNEVEN_LENGTHS = [2, 3, 1, 2]
SPLITS = {
    "one micro-batch": [[0, 1, 2, 3]],
    "two micro-batches": [[0, 1], [2, 3]],
    "four micro-batches": [[0], [1], [2], [3]],
}
PATHS = ("plain", "cp")
KL_BETA = 0.2
BETAS = (0.0, KL_BETA)
GLOO_TIMEOUT = datetime.timedelta(seconds=60)
# The real-loop run: one row per micro-batch, so the 6 rows make a window of 4 and a last window of 2.
REAL_LOOP_ACCUMULATION = 4
REAL_LOOP_WINDOWS = [4, 2]


def _rows(lengths: list[int], group_sizes: list[int] = GROUP_SIZES) -> list[dict]:
    """Each row's reference log-probs sit away from the policy's, so the KL term and its gradient are live."""
    return [
        {
            "prompt_input_ids": [ROW_TOKEN + row],
            "completion_input_ids": [60 + position for position in range(length)],
            "group_id": row if size == 1 else 100 + size,
            "group_size": size,
            "advantage": 1.0 - 0.5 * row,
            REF_PER_TOKEN_LOGPS_COLUMN: [-1.5 - 0.25 * position + 0.1 * row for position in range(length)],
        }
        for row, (size, length) in enumerate(zip(group_sizes, lengths, strict=True))
    ]


def _policy(rows: int) -> torch.Tensor:
    return (-0.5 - torch.rand(rows, WIDTH, generator=torch.Generator().manual_seed(0))).requires_grad_()


def _trainer(path: str, loss_type: str, theta: torch.Tensor, beta: float, cp: tuple[int, int, object] = (1, 0, None)):
    """``cp`` is ``(cp_size, cp_rank, process_group)``; each CP rank scores its shard of the full rows."""
    cp_size, cp_rank, cp_group = cp
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=path == "cp")
    trainer.cp_config = SimpleNamespace(cp_size=cp_size, cp_rank=cp_rank, process_group=cp_group)
    trainer.model = nn.Linear(1, 1)
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"))
    trainer._peft_has_been_casted_to_bf16 = False
    trainer._precompute_reference = True
    trainer.model_accepts_loss_kwargs = False
    trainer.compute_loss_func = None
    trainer.min_log_prob = None
    trainer.beta = beta
    trainer.loss_type = loss_type
    trainer.max_completion_length = WIDTH
    trainer.args = SimpleNamespace(policy_gradient_formulation="reinforce", average_tokens_across_devices=True)
    trainer._sign_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    trainer._get_per_token_logps = lambda model, ids, mask, keep, vision_inputs: theta[ids[:, 0] - ROW_TOKEN, :keep]

    def cp_shard_logps(model, ids, mask, labels):
        start, end = cp_chunk_bounds(ids.size(1), cp_rank, cp_size)
        end = min(end, ids.size(1) - 1)
        return theta[ids[:, 0] - ROW_TOKEN, start:end], labels[:, start + 1 : end + 1]

    trainer._cp_chunked_logps = cp_shard_logps
    return trainer


def _collate(path: str, rows: list[dict], cp_size: int = 1) -> dict:
    if path == "cp":
        return OfflineGRPOCPDataCollatorWithPadding(pad_token_id=0, cp_size=cp_size)(rows)
    return OfflineGRPODataCollatorWithPadding(pad_token_id=0)(rows)


def _step_gradient(path, loss_type, rows, split, *, beta=0.0, cp=(1, 0, None)) -> torch.Tensor:
    """One optimizer step as the train loop runs it: the window's batches drawn through ``get_batch_samples``, each
    micro-batch's loss divided by the window's micro-batch count, as ``training_step`` divides an own-mean loss."""
    theta = _policy(len(rows))
    trainer = _trainer(path, loss_type, theta, beta, cp)
    batches = iter([_collate(path, [rows[index] for index in micro_batch], cp[0]) for micro_batch in split])
    batch_samples, num_items_in_batch = Trainer.get_batch_samples(trainer, batches, len(split), torch.device("cpu"))
    for batch in batch_samples:
        loss = trainer.compute_loss(trainer.model, batch, num_items_in_batch=num_items_in_batch)
        (loss / len(batch_samples)).backward()
    return theta.grad


@pytest.mark.parametrize("beta", BETAS, ids=["no_kl", "kl"])
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("loss_type", LOSS_TYPES)
def test_row_gradients_do_not_depend_on_the_micro_batch_split(path, loss_type, beta):
    rows = _rows(UNEVEN_LENGTHS)
    whole = _step_gradient(path, loss_type, rows, SPLITS["one micro-batch"], beta=beta)
    assert whole.abs().sum() > 0
    if beta:
        without_kl = _step_gradient(path, loss_type, rows, SPLITS["one micro-batch"])
        assert (whole - without_kl).abs().max() > 1e-3, "the KL term must reach the gradient"
    for name in ("two micro-batches", "four micro-batches"):
        split = _step_gradient(path, loss_type, rows, SPLITS[name], beta=beta)
        torch.testing.assert_close(split, whole, rtol=1e-6, atol=1e-7, msg=f"{name}: row weights moved")


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("loss_type", LOSS_TYPES)
@pytest.mark.parametrize("split", SPLITS)
def test_groups_whose_rows_share_a_step_count_equally(path, loss_type, split):
    rows = [{**row, "advantage": 1.0} for row in _rows([2, 2, 2, 2])]
    per_row = _step_gradient(path, loss_type, rows, SPLITS[split]).abs().sum(dim=1)
    group_a, group_b = per_row[0], per_row[1:].sum()
    torch.testing.assert_close(group_a / (group_a + group_b), torch.tensor(0.5))


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("loss_type", LOSS_TYPES)
def test_one_micro_batch_step_matches_the_micro_batch_loss_bitwise(path, loss_type):
    """At one micro-batch and one rank the step's denominator is the micro-batch's own."""
    trainer = _trainer(path, loss_type, _policy(len(GROUP_SIZES)), KL_BETA)
    batch = _collate(path, _rows(UNEVEN_LENGTHS))
    _, num_items_in_batch = Trainer.get_batch_samples(trainer, iter([batch]), 1, torch.device("cpu"))
    step = trainer.compute_loss(trainer.model, batch, num_items_in_batch=num_items_in_batch)
    micro_batch = trainer.compute_loss(trainer.model, batch)
    assert num_items_in_batch is not None
    assert torch.equal(step, micro_batch), (step, micro_batch)


def _replica_step_worker(rank: int, path, loss_type, beta, rows, splits, cp_size, expected) -> None:
    """Each data-parallel replica runs its own window; CP siblings shard the same rows. FSDP's reduce-scatter averages
    every rank's gradient, and the result is the one-rank step's."""
    world_size = dist.get_world_size()
    groups = [dist.new_group(list(range(base, base + cp_size))) for base in range(0, world_size, cp_size)]
    cp = (cp_size, rank % cp_size, groups[rank // cp_size])
    gradient = _step_gradient(path, loss_type, rows, splits[rank // cp_size], beta=beta, cp=cp)
    dist.all_reduce(gradient)
    gradient /= world_size
    torch.testing.assert_close(gradient, expected, rtol=1e-6, atol=1e-7)


def _replica_step(path, loss_type, beta, rows, splits, cp_size=1) -> None:
    expected = _step_gradient(path, loss_type, rows, [sorted(sum(sum(splits, []), []))], beta=beta)
    run_gloo_ranks(
        _replica_step_worker,
        len(splits) * cp_size,
        path,
        loss_type,
        beta,
        rows,
        splits,
        cp_size,
        expected,
        pg_timeout=GLOO_TIMEOUT,
    )


@pytest.mark.parametrize("beta", BETAS, ids=["no_kl", "kl"])
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("loss_type", LOSS_TYPES)
def test_two_data_parallel_ranks_train_the_one_rank_step(path, loss_type, beta):
    _replica_step(path, loss_type, beta, _rows(UNEVEN_LENGTHS), [[[0], [1]], [[2], [3]]])


@pytest.mark.parametrize("loss_type", LOSS_TYPES)
def test_context_parallel_siblings_under_two_replicas_train_the_one_rank_step(loss_type):
    """Ranks 0-1 and 2-3 are CP pairs over different rows, so the step's mean runs over siblings holding equal
    normalizers and replicas holding different ones."""
    _replica_step("cp", loss_type, KL_BETA, _rows(UNEVEN_LENGTHS), [[[0, 1]], [[2], [3]]], cp_size=2)


def test_a_rank_whose_weighted_token_count_is_below_one_keeps_its_share():
    """Rank 1's row is 4 tokens in a group of 8, a weighted count of 0.5: clamping it to 1 on that rank, or after the
    mean, would shrink every row's weight."""
    rows = _rows([3, 4], group_sizes=[1, 8])
    _replica_step("plain", "dapo", 0.0, rows, [[[0]], [[1]]])
    alone = _step_gradient("plain", "dapo", rows, [[1]])
    trainer = _trainer("plain", "dapo", _policy(len(rows)), 0.0)
    _, share = Trainer.get_batch_samples(trainer, iter([_collate("plain", rows[1:])]), 1, torch.device("cpu"))
    assert share.item() == 0.5
    # Each of the row's 4 tokens weighs a quarter of its REINFORCE gradient -advantage.
    torch.testing.assert_close(alone[1, :4], torch.full((4,), -0.25 * rows[1]["advantage"]))


def _pp_share_worker(rank: int, loss_type: str) -> None:
    """A pipeline replica holding a train-loop rank's rows as one batch divides by the same share."""
    rows = _rows(UNEVEN_LENGTHS)[2 * rank : 2 * rank + 2]
    trainer = _trainer("plain", loss_type, _policy(len(GROUP_SIZES)), 0.0)
    trainer.padding_value = 0
    trainer.args.max_length = 1 + WIDTH
    batch = _collate("plain", rows)
    _, share = Trainer.get_batch_samples(trainer, iter([batch]), 1, torch.device("cpu"))
    assert torch.equal(trainer._pp_step_normalizer(trainer._pp_batch_transform(batch)), share)


@pytest.mark.parametrize("loss_type", LOSS_TYPES)
def test_the_pipeline_step_normalizer_is_the_train_loop_share(loss_type):
    run_gloo_ranks(_pp_share_worker, 2, loss_type, pg_timeout=GLOO_TIMEOUT)


class _StepRecorder(TrainerCallback):
    """Each optimizer step's accumulated gradient, read before the update."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.gradients: list[dict[str, torch.Tensor]] = []

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.gradients.append({name: p.grad.detach().clone() for name, p in self.model.named_parameters()})


def _real_loop_dataset() -> Dataset:
    """A group of 2 and a group of 4 with completions of 1 to 4 words, so the two groups' weighted token counts
    differ in every window."""
    return Dataset.from_list(
        [
            {"prompt": "question alpha answer", "completions": ["yes", "no bravo maybe"], "rewards": [1.0, -1.0]},
            {
                "prompt": "question charlie answer",
                "completions": ["yes", "no delta", "maybe echo golf", "yes hotel india juliet"],
                "rewards": [1.0, -1.0, 0.5, -0.25],
            },
        ]
    )


def _real_loop_trainer(tmp_path, loss_type: str) -> OfflineGRPOTrainer:
    tokenizer = make_offline_tokenizer()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"], tokenizer).float()
    model.config._attn_implementation = "eager"
    # A zero learning rate keeps every step's weights the run-start ones the oracle scores.
    args = offline_grpo_config(
        str(tmp_path),
        steps=-1,
        save_steps=1,
        seed=0,
        kl_beta=0.0,
        learning_rate=0.0,
        evaluate=False,
        save=False,
        loss_type=loss_type,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=REAL_LOOP_ACCUMULATION,
        gradient_checkpointing=False,
        use_chunked_grpo_logprobs=False,
        use_cpu=True,
        bf16=False,
        max_completion_length=WIDTH,
    )
    return OfflineGRPOTrainer(
        model=model,
        args=args,
        train_dataset=_real_loop_dataset(),
        eval_dataset=_real_loop_dataset(),
        processing_class=tokenizer,
        parallelism_config=ParallelismConfig(),
        moe_balancing="none",
        resume_checkpoint=None,
    )


def _window_objective(model, window: list[dict], loss_type: str) -> torch.Tensor:
    """The step's REINFORCE objective over all its rows from full-vocabulary log-probs, one denominator per window."""
    numerator = denominator = 0.0
    for batch in window:
        mask = batch["completion_attention_mask"].float()
        weight = batch["group_size"].float().reciprocal()
        tokens = -completion_logps(model, batch) * batch["advantage"].float().unsqueeze(1) * mask
        if loss_type == "grpo":
            numerator = numerator + (weight * tokens.sum(1) / mask.sum(1)).sum()
            denominator = denominator + weight.sum()
        elif loss_type == "dapo":
            numerator = numerator + (weight * tokens.sum(1)).sum()
            denominator = denominator + (weight * mask.sum(1)).sum()
        else:
            numerator = numerator + (weight * tokens.sum(1)).sum()
            denominator = denominator + weight.sum() * WIDTH
    return numerator / denominator


@pytest.mark.parametrize("loss_type", LOSS_TYPES)
def test_the_train_loop_divides_each_window_by_its_own_rows_a_short_last_window_included(tmp_path, loss_type):
    """Through HF's real loop: HF divides an own-mean loss by the window's micro-batch count, a last window of 2
    included, and the share divides by that same count, so each step's gradient and logged loss are its window's
    one-denominator objective."""
    trainer = _real_loop_trainer(tmp_path, loss_type)
    oracle_model = copy.deepcopy(trainer.model)
    windows: list[list[dict]] = []
    draw = trainer.get_batch_samples

    def recording(*args, **kwargs):
        batch_samples, share = draw(*args, **kwargs)
        windows.append([{key: value.clone() for key, value in batch.items()} for batch in batch_samples])
        return batch_samples, share

    trainer.get_batch_samples = recording
    recorder = _StepRecorder(trainer.model)
    trainer.add_callback(recorder)
    trainer.train()

    assert [len(window) for window in windows] == REAL_LOOP_WINDOWS
    logged = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    for step, (window, gradients) in enumerate(zip(windows, recorder.gradients, strict=True)):
        oracle_model.zero_grad()
        objective = _window_objective(oracle_model, window, loss_type)
        objective.backward()
        assert logged[step] == pytest.approx(objective.item(), rel=1e-3, abs=1e-4), step
        for name, parameter in oracle_model.named_parameters():
            torch.testing.assert_close(gradients[name], parameter.grad, rtol=1e-4, atol=1e-6, msg=f"{step}: {name}")

    metrics = trainer.evaluate()
    assert torch.isfinite(torch.tensor(metrics["eval_loss"]))


def test_a_training_micro_batch_without_a_step_share_is_refused(tmp_path):
    """A transformers release that renames the hook would leave HF's own, which counts nothing for this trainer."""
    trainer = _real_loop_trainer(tmp_path, "dapo")
    with (
        patch.object(OfflineGRPOTrainer, "_get_num_items_in_batch", Trainer._get_num_items_in_batch),
        pytest.raises(RuntimeError, match="without its share of the optimizer step's loss denominator"),
    ):
        trainer.train()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
