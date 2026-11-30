"""The parity probe after a trainer's first push: the engine's log-probs on one fixed row must sit within the
trainer-versus-engine floor of the trainer's own, once per trainer."""

import contextlib
from types import SimpleNamespace
from typing import get_args

import pytest
import torch
import torch.nn.functional as F

from halo.models.fp8_rollout import RolloutWeightPrecision
from halo.trainers.grpo import online
from halo.trainers.grpo.environmental import async_rollouts
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer
from halo.trainers.grpo.rollout.push_parity import PARITY_MAX_MEAN_GAP_NATS, verify_first_push_parity
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.group import WeightSyncGroup
from halo.weight_sync.pool import WeightSyncPool
from tests.common.chunked_logprobs import EmbeddingBackboneHarness

_ROW = 1100


class _Engine:
    def __init__(self, offset: float = 0.0, window: int | None = None):
        self.offset, self.window, self.scored = offset, window, []

    def served_max_model_len(self):
        return self.window

    def score_completion_logprobs(self, prompt_ids, completion_ids):
        self.scored.append((prompt_ids, completion_ids))
        return [-2.0 + self.offset] * len(completion_ids)


class _Member(_Engine):
    BACKEND_NAME = "stub"
    CO_LOADED_PARAM_GROUPS = ()


def _trainer(*, cp: bool = False):
    def logps(_model, ids, _mask, logits_to_keep):
        assert ids.shape == (1, logits_to_keep + 1)
        return torch.full((1, logits_to_keep), -2.0), None, None

    return SimpleNamespace(
        first_push_verified=False,
        temperature=1.0,
        _rollout_weight_precision="bf16",
        parallelism_config=SimpleNamespace(is_cp_mode=cp),
        processing_class=lambda _text: {"input_ids": list(range(_ROW + 40))},
        accelerator=SimpleNamespace(device=torch.device("cpu")),
        model=object(),
        _get_per_token_logps_and_entropies=logps,
    )


def test_an_engine_at_the_trainers_log_probs_passes_once():
    trainer, engine = _trainer(), _Engine(offset=PARITY_MAX_MEAN_GAP_NATS["bf16"] / 2)
    verify_first_push_parity(trainer, engine)
    verify_first_push_parity(trainer, engine)
    assert len(engine.scored) == 1
    assert len(engine.scored[0][1]) == _ROW - 1
    assert trainer.first_push_verified


@pytest.mark.parametrize("offset", [3.0, float("nan")])
def test_an_engine_that_serves_other_weights_is_refused_when_the_probe_raises(offset, monkeypatch):
    monkeypatch.setenv("HALO_WEIGHT_SYNC_PARITY_PROBE", "raise")
    with pytest.raises(ValueError, match="may not have taken the pushed weights"):
        verify_first_push_parity(_trainer(), _Engine(offset=offset))


def test_the_default_probe_warns_and_lets_the_run_go_on(caplog):
    with caplog.at_level("WARNING"):
        verify_first_push_parity(_trainer(), _Engine(offset=3.0))
    assert "may not have taken the pushed weights" in caplog.text


class _BrokenEngine(_Engine):
    def __init__(self, *, fails_at: str):
        super().__init__()
        self.fails_at = fails_at

    def served_max_model_len(self):
        if self.fails_at == "window":
            raise ConnectionError("engine unreachable")
        return None

    def score_completion_logprobs(self, prompt_ids, completion_ids):
        if self.fails_at == "score":
            raise ConnectionError("engine unreachable")
        return [-2.0] * (len(completion_ids) - 1)


@pytest.mark.parametrize("fails_at", ["window", "score"])
def test_an_engine_that_cannot_be_probed_is_a_warning_by_default_and_a_refusal_under_raise(
    fails_at, caplog, monkeypatch
):
    with caplog.at_level("WARNING"):
        verify_first_push_parity(_trainer(), _BrokenEngine(fails_at=fails_at))
    assert "could not run" in caplog.text

    monkeypatch.setenv("HALO_WEIGHT_SYNC_PARITY_PROBE", "raise")
    with pytest.raises(ValueError, match="engine unreachable|zip"):
        verify_first_push_parity(_trainer(), _BrokenEngine(fails_at=fails_at))


def test_an_unknown_probe_mode_is_refused(monkeypatch):
    monkeypatch.setenv("HALO_WEIGHT_SYNC_PARITY_PROBE", "1")
    with pytest.raises(ValueError, match="HALO_WEIGHT_SYNC_PARITY_PROBE"):
        verify_first_push_parity(_trainer(), _Engine())


def test_the_served_window_bounds_the_row():
    engine = _Engine(window=100)
    verify_first_push_parity(_trainer(), engine)
    assert len(engine.scored[0][1]) == 98


def test_the_probe_turns_off(monkeypatch):
    monkeypatch.setenv("HALO_WEIGHT_SYNC_PARITY_PROBE", "off")
    engine = _Engine(offset=9.0)
    verify_first_push_parity(_trainer(), engine)
    assert not engine.scored


def test_context_parallelism_skips_the_probe():
    engine = _Engine(offset=9.0)
    verify_first_push_parity(_trainer(cp=True), engine)
    assert not engine.scored


def test_a_pool_scores_on_its_first_server():
    pool = WeightSyncPool(
        [{"url": "http://a"}, {"url": "http://b"}],
        connection_timeout=1,
        client_cls=VLLMWeightSyncClient,
        base_group_port=0,
    )
    with pytest.raises(RuntimeError, match="no connected client"):
        _ = pool.scoring_client
    first, second = _Engine(), _Engine()
    pool._clients = [first, second]
    verify_first_push_parity(_trainer(), pool)
    assert first.scored and not second.scored


def test_a_single_group_pool_scores_on_its_leader():
    pool = WeightSyncPool(
        [{"url": "http://a"}, {"url": "http://b"}],
        connection_timeout=1,
        client_cls=VLLMWeightSyncClient,
        base_group_port=0,
    )
    leader, follower = _Member(), _Member()
    pool._clients = [WeightSyncGroup([leader, follower], nodes=["a", "b"], group_port=0, group_host=None)]
    verify_first_push_parity(_trainer(), pool)
    assert leader.scored and not follower.scored


def test_the_environmental_trainer_probes_after_each_push_it_makes(monkeypatch):
    probed = []
    monkeypatch.setattr(async_rollouts, "sync_trainer_weights", lambda trainer, client, **_: None)
    monkeypatch.setattr(async_rollouts, "profiling_context", lambda trainer, name: contextlib.nullcontext())
    monkeypatch.setattr(async_rollouts, "verify_first_push_parity", lambda trainer, client: probed.append(client))
    trainer = object.__new__(DistributedAsyncEnvironmentalGRPOTrainer)
    trainer.state = SimpleNamespace(global_step=1)
    trainer.async_config = SimpleNamespace(sync_weights_every_n_steps=4)
    trainer._weight_sync_group_formed = True
    trainer._weight_sync_client = client = object()
    assert trainer._sync_weights_to_engine() is False
    assert probed == []
    assert trainer._sync_weights_to_engine(force=True) is True
    assert probed == [client]


def test_the_online_trainer_probes_after_each_push_it_makes(monkeypatch):
    probed = []
    monkeypatch.setattr(online, "sync_trainer_weights", lambda trainer, client, **_: None)
    monkeypatch.setattr(online, "verify_first_push_parity", lambda trainer, client: probed.append(client))
    trainer = object.__new__(DistributedOnlineGRPOTrainer)
    trainer.accelerator = SimpleNamespace(is_main_process=True)
    trainer.vllm_generation = SimpleNamespace(vllm_client=(client := object()))
    trainer._distributed_sync_weights()
    assert probed == [client]


def test_every_rollout_weight_precision_has_a_parity_bound():
    assert set(PARITY_MAX_MEAN_GAP_NATS) == set(get_args(RolloutWeightPrecision))


class _RealScorerHarness(EmbeddingBackboneHarness):
    """Real ``ChunkedGRPOLogprobsMixin`` scorer wired for ``verify_first_push_parity``, with scaled head weights so
    temperature scaling shifts log-probs well past ``PARITY_MAX_MEAN_GAP_NATS['bf16']``."""

    def __init__(self, temperature: float, vocab: int = 40, hidden: int = 8):
        super().__init__("eager", vocab=vocab, hidden=hidden)
        with torch.no_grad():
            self.model.lm_head.weight.mul_(20.0)
        self.temperature = temperature
        self._use_chunked_grpo_logprobs = True
        self.first_push_verified = False
        self._rollout_weight_precision = "bf16"
        self.parallelism_config = SimpleNamespace(is_cp_mode=False)
        self.processing_class = lambda _text: {"input_ids": [i % vocab for i in range(64)]}
        self.accelerator = SimpleNamespace(device=torch.device("cpu"), is_main_process=True, unwrap_model=lambda m: m)
        self.args = SimpleNamespace(per_device_train_batch_size=1, per_device_eval_batch_size=1)

    def raw_engine_logps(self, prompt_ids: list[int], completion_ids: list[int]) -> list[float]:
        ids = torch.tensor([prompt_ids + completion_ids])
        with torch.no_grad():
            logits = self.model.lm_head(self.embed(ids)[:, :-1])
            logps = F.log_softmax(logits[0].float(), dim=-1)
            return logps[torch.arange(len(completion_ids)), torch.tensor(completion_ids)].tolist()


@pytest.mark.parametrize("temperature", [0.7, 1.5])
def test_non_unit_sampling_temperature_passes_parity_and_restores_temperature(temperature, monkeypatch):
    monkeypatch.setenv("HALO_WEIGHT_SYNC_PARITY_PROBE", "raise")
    trainer = _RealScorerHarness(temperature=temperature)

    class _BitIdenticalEngine:
        def __init__(self):
            self.scored = []

        def served_max_model_len(self):
            return None

        def score_completion_logprobs(self, prompt_ids, completion_ids):
            self.scored.append((prompt_ids, completion_ids))
            return trainer.raw_engine_logps(prompt_ids, completion_ids)

    engine = _BitIdenticalEngine()
    # Guard that the fixture's unadjusted temperature gap would actually exceed the parity bound.
    ids = torch.tensor([trainer.processing_class("")["input_ids"]])
    with torch.no_grad():
        scaled_logps, _, _ = trainer._get_per_token_logps_and_entropies(
            trainer.model, ids, torch.ones_like(ids), ids.size(1) - 1
        )
    raw_logps = trainer.raw_engine_logps(ids[0, :1].tolist(), ids[0, 1:].tolist())
    unadjusted_gap = sum(abs(a - b) for a, b in zip(scaled_logps[0].tolist(), raw_logps, strict=True)) / len(raw_logps)
    assert unadjusted_gap > PARITY_MAX_MEAN_GAP_NATS["bf16"]

    verify_first_push_parity(trainer, engine)

    assert len(engine.scored) == 1
    assert trainer.first_push_verified
    assert trainer.temperature == temperature


def test_trainer_temperature_is_restored_when_scoring_raises():
    seen_temperatures = []

    def failing_logps(_model, _ids, _mask, _logits_to_keep):
        seen_temperatures.append(trainer.temperature)
        raise RuntimeError("scoring forward failed")

    trainer = _trainer()
    trainer.temperature = 0.7
    trainer._get_per_token_logps_and_entropies = failing_logps

    with pytest.raises(RuntimeError, match="scoring forward failed"):
        verify_first_push_parity(trainer, _Engine())

    assert seen_temperatures == [1.0]
    assert trainer.temperature == 0.7


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
