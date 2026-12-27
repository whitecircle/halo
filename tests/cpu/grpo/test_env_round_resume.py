#!/usr/bin/env python
"""Resume a scored environmental GRPO round through Halo's sidecars and TRL's actual shuffle and split."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
from trl import GRPOTrainer

from halo.checkpoint.format import prefetch_pending_filename
from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.trainers.grpo.environmental import async_rollouts
from halo.trainers.grpo.environmental.loss.importance_sampling import _BreakerOptimizerSkipCallback
from halo.trainers.grpo.environmental.rollout_routing import RolloutRouting
from halo.trainers.grpo.environmental.step_batch import ROUTING_ROWS_KEY, BatchBuildFence
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.objective.loss_inputs import IMPORTANCE_RATIO_KEY
from tests.common.gloo import run_gloo_ranks


class _RoundHost(DistributedAsyncEnvironmentalGRPOTrainer):
    """Deterministic engine responses, with scores that identify the policy that built each batch."""

    def __init__(
        self, depth, *, steps=3, iterations=1, beta=0.0, routing=False, ignore_skip=False, breaker=None, etp=False
    ):
        self.async_config = AsyncRolloutConfig(
            enable_prefetch=bool(depth),
            prefetch_depth=max(depth, 1),
            routing_replay="recompute" if routing else "none",
            skip_update_masked_frac=breaker,
        )
        self._init_async_state()
        self.model = SimpleNamespace(training=True)
        self.args = SimpleNamespace(
            report_to=[],
            steps_per_generation=steps,
            num_iterations=iterations,
            gradient_accumulation_steps=1,
            ignore_data_skip=ignore_skip,
        )
        self.num_iterations = iterations
        self.beta = beta
        self.num_generations = 2
        self._train_batch_size = 6 // steps
        self.state = SimpleNamespace(global_step=0)
        self.callback_handler = SimpleNamespace(callbacks=[])
        self.accelerator = SimpleNamespace(device=torch.device("cpu"), is_main_process=False)
        self.parallelism_config = SimpleNamespace(
            data_parallel_size=1,
            get_data_parallel_rank=lambda: 0,
            is_tp_mode=dist.is_initialized() and not etp,
            is_expert_tp_mode=etp,
        )
        self._ep_config = SimpleNamespace(expert_tp_group=dist.group.WORLD) if etp else None
        self._tokenizer = None
        self._group_random_effort = False
        self._batch_errors = BatchBuildFence()
        self._routing_injector = object() if routing else None
        self._breaker_tripped_this_step = False
        self._step, self._buffered_inputs = 0, None
        self._loop = SimpleNamespace(run_until_complete=lambda batch: batch)
        self._rollout_manager = SimpleNamespace(collect_rollouts=self._rollouts)
        self.scored = []

    def _get_tp_or_etp_process_group(self):
        return dist.group.WORLD if self.parallelism_config.is_tp_mode else super()._get_tp_or_etp_process_group()

    def _get_tp_rank(self):
        return dist.get_rank()

    def _sync_weights_to_engine_fenced(self, force=False):
        return True

    def _start_prefetch_thread(self):
        pass

    @staticmethod
    def _rollouts(prompts, contexts):
        return [SimpleNamespace(trajectory=None, token=int(prompt) * 2 + i % 2) for i, prompt in enumerate(prompts)]

    def _log_rollout_metrics(self, results, mode, reasoning_tokens):
        pass

    def _build_training_tensors(self, rollout_results, device, mode, num_padding, reasoning_tokens):
        self._breaker_tripped_this_step = False
        tokens = torch.tensor([r.token for r in rollout_results]).view(-1, 1)
        self.scored.append(tokens[0].item())
        version = self.state.global_step + 1
        batch = {
            "completion_ids": tokens,
            "old_per_token_logps": -tokens.float() - version,
            IMPORTANCE_RATIO_KEY: (tokens.float() + 1) / version,
        }
        if self._routing_injector is not None:
            masks = [torch.tensor([[[r.token + version]]], dtype=torch.int16) for r in rollout_results]
            self._rollout_routing = RolloutRouting(masks, [0] * len(masks), 1, 1, 1)
            batch[ROUTING_ROWS_KEY] = torch.arange(len(masks))
        return batch

    def train_slice(self, start, stop, checkpoint=None):
        if checkpoint is not None:
            self.state.global_step = start
            self._restore_trainer_sidecars(str(checkpoint))
        self._start_rollout_generation()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(GRPOTrainer, "_run_epoch", _epoch)
            return self._run_epoch(
                model=self.model,
                epoch=0,
                train_dataloader=range(stop),
                resume_from_checkpoint=checkpoint,
                epochs_trained=0,
                steps_trained_in_current_epoch=0 if self.args.ignore_data_skip else start,
            )


def _epoch(self, model, epoch, train_dataloader, **kwargs):
    """Stub the optimizer loop, leaving Halo's epoch offset, queue, TP broadcasts and TRL buffering intact."""
    trace = []
    for i in train_dataloader[kwargs["steps_trained_in_current_epoch"] :]:
        while not self._prefetch_input_queue.empty():
            prompts, contexts = self._prefetch_input_queue.get_nowait()
            self._prefetch_queue.put_nowait((len(prompts), self._rollouts(prompts, contexts)))
        block = i // (self.args.steps_per_generation * self.num_iterations)
        batch = self._prepare_inputs([{"prompt": str(3 * block + j // 2)} for j in range(6)])
        rows = batch.get(ROUTING_ROWS_KEY)
        routing = None if rows is None else self._rollout_routing.pad_rows(rows.tolist(), self.accelerator.device)
        trace.append(
            (
                batch["completion_ids"].flatten().tolist(),
                batch["old_per_token_logps"].flatten().tolist(),
                batch[IMPORTANCE_RATIO_KEY].flatten().tolist(),
                None if routing is None else routing.flatten().tolist(),
            )
        )
        self._step += 1
        self.state.global_step += 1
    return trace


def _compare_resume(path, depth, stop_at, **options):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(27 + (dist.get_rank() if dist.is_initialized() else 0))
        before = _RoundHost(depth, **options)
        before.train_slice(0, stop_at)
        before._persist_trainer_sidecars(str(path))
        rng = torch.get_rng_state()
        stop = stop_at + 12
        before.scored.clear()
        expected = before.train_slice(stop_at, stop)

        resumed = _RoundHost(depth, **options)
        torch.set_rng_state(rng)
        actual = resumed.train_slice(stop_at, stop, path)
        assert actual == expected
        assert resumed.scored == before.scored
        assert resumed._prefetch_pending == before._prefetch_pending


@pytest.mark.parametrize("depth", [2, 1, 0])
def test_mid_round_resume_trains_the_same_rows_with_their_original_scores(tmp_path, depth):
    _compare_resume(tmp_path, depth, 8)


def test_resume_between_iterations_reuses_the_first_iterations_permutation(tmp_path):
    _compare_resume(tmp_path, 2, 15, iterations=2)


def test_routing_follows_the_saved_rows_after_shuffle(tmp_path):
    _compare_resume(tmp_path, 2, 8, routing=True)


def test_boundary_resume_starts_a_fresh_round(tmp_path):
    _compare_resume(tmp_path, 2, 9)
    checkpoint = torch.load(tmp_path / prefetch_pending_filename(0, 1), weights_only=False)
    assert "active_round" not in checkpoint


def test_tripped_round_still_skips_the_optimizer_after_resume(tmp_path):
    before = _RoundHost(0, breaker=0.5)
    before.train_slice(0, 8)
    before._breaker_tripped_this_step = True
    before._persist_trainer_sidecars(str(tmp_path))
    resumed = _RoundHost(0, breaker=0.5)
    resumed.optimizer = Mock()
    hook = _BreakerOptimizerSkipCallback(resumed)
    resumed.train_slice(8, 9, tmp_path)
    hook.on_pre_optimizer_step(None, None, None)
    resumed.optimizer.zero_grad.assert_called_once_with(set_to_none=True)
    resumed.train_slice(9, 10)
    hook.on_pre_optimizer_step(None, None, None)
    assert resumed.optimizer.zero_grad.call_count == 1


@pytest.mark.parametrize(
    "change",
    ["steps", "iterations", "accumulation", "position", "layout", "beta", "routing_replay", "skip_update_masked_frac"],
)
def test_incompatible_buffer_rescores_at_the_resumed_offset(tmp_path, change, caplog):
    before = _RoundHost(0)
    before.train_slice(0, 7)
    before._persist_trainer_sidecars(str(tmp_path))
    options = {
        "steps": {"steps": 2},
        "iterations": {"iterations": 2},
        "beta": {"beta": 0.1},
        "routing_replay": {"routing": True},
        "skip_update_masked_frac": {"breaker": 0.5},
    }
    resumed = _RoundHost(0, **options.get(change, {}))
    if change == "accumulation":
        resumed.args.gradient_accumulation_steps = 4
    if change == "layout":
        resumed.num_generations = 3
    if change == "position":
        sidecar = tmp_path / prefetch_pending_filename(0, 1)
        payload = torch.load(sidecar, weights_only=False)
        payload["active_round"]["cursor"]["position"] = 2
        torch.save(payload, sidecar)
    resumed.train_slice(7, 8, tmp_path)
    assert resumed.scored == [{"steps": 18, "iterations": 6}.get(change, 12)]
    assert "buffer" in caplog.text.lower()
    if change == "layout":
        assert str(before._prefetch_round_layout()) in caplog.text
        assert str(resumed._prefetch_round_layout()) in caplog.text


def test_layout_change_without_a_buffer_or_pending_prompts_is_silent(tmp_path, caplog):
    before = _RoundHost(0)
    before.train_slice(0, 9)
    before._persist_trainer_sidecars(str(tmp_path))
    resumed = _RoundHost(0)
    resumed.num_generations = 3
    caplog.clear()
    resumed._restore_trainer_sidecars(str(tmp_path))
    assert not caplog.records


@pytest.mark.parametrize("stop_at", [8, 9], ids=["mid_round", "epoch_end"])
def test_ignore_data_skip_drops_only_the_active_round(tmp_path, stop_at, caplog):
    before = _RoundHost(2)
    before.train_slice(0, stop_at)
    before._persist_trainer_sidecars(str(tmp_path))
    resumed = _RoundHost(2, ignore_skip=True)
    resumed.train_slice(stop_at, 9, tmp_path)
    # The two queued rounds precede the first round from the restarted loader.
    assert resumed.scored == [6, 12, 0]
    assert resumed._prefetch_inflight == 2
    assert ("ignore_data_skip" in caplog.text) == (stop_at == 8)


def _tp_resume(rank, path):
    # Only the follower loses state. A local decision would strand it in the rollout broadcast.
    for etp in (False, True):
        _compare_resume(path, 2, 8, etp=etp)
        if rank == 1:
            sidecar = path / prefetch_pending_filename(rank, 2)
            saved = torch.load(sidecar, weights_only=False)
            if etp:
                del saved["active_round"]["cursor"]
            else:
                del saved["active_round"]
            torch.save(saved, sidecar)
        dist.barrier()
        resumed = _RoundHost(2, etp=etp)
        resumed.train_slice(8, 9, path)
        assert resumed.scored == [6]

    # Only the leader has pending prompts, but only the follower's layout changed.
    before = _RoundHost(2)
    before.train_slice(0, 9)
    before._persist_trainer_sidecars(str(path))
    resumed = _RoundHost(2)
    if rank == 1:
        resumed.num_generations = 3
    with patch.object(async_rollouts.logger, "warning") as warn:
        resumed._restore_trainer_sidecars(str(path))
    assert not resumed._resumed_prefetch_rounds
    if rank == 1:
        warn.assert_called_once()
        assert str(before._prefetch_round_layout()) in warn.call_args.args[0]
        assert str(resumed._prefetch_round_layout()) in warn.call_args.args[0]
    else:
        warn.assert_not_called()


def test_tp_and_etp_followers_restore_or_regenerate_with_the_leader(tmp_path):
    run_gloo_ranks(_tp_resume, 2, tmp_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
