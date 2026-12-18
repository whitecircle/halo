#!/usr/bin/env python
"""An HF-native TP load accumulates gradients as the unsharded model does, the per-head norms of a
``replicated_with_grad_allreduce`` plan included. transformers all-reduces such a norm's gradient on every backward,
which multiplies each earlier micro-batch by ``tp_size`` again; the load finish moves it to the trainer's step-time
SUM."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.tensor import DTensor
from transformers import AutoConfig
from transformers.distributed.parallel_utils import _get_parameter_plan

from halo.distributed.fsdp import apply_fsdp2_for_tp
from halo.distributed.mesh import MeshDim, build_dp_tp_mesh
from halo.distributed.tensor_parallel import hf_plan
from halo.distributed.tensor_parallel.plain_params import per_head_norm_param_names
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.parallel import tp as tp_loading
from halo.model_loading.parallel.model_source import ModelSource
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import (
    TINY_DENSE_ATTENTION_FAMILIES,
    TINY_DENSE_FAMILIES,
    TINY_SLIDING_DENSE_FAMILIES,
    build_tiny_family_checkpoint,
    tiny_family_model,
)

TP_SIZE = 2
DP_SIZE = 2
MICRO_BATCHES = 2
BATCH, SEQ = 2, 16
# fp32 TP sums partials in another order than one rank does, up to 5e-5 on Qwen3.5's linear-attention decay; a
# compounded micro-batch moves a norm's gradient by about its own size, never under 0.4 here.
GRAD_RTOL = 1e-3

DENSE_FAMILIES = {**TINY_SLIDING_DENSE_FAMILIES, **TINY_DENSE_ATTENTION_FAMILIES, **TINY_DENSE_FAMILIES}


def _plan_norm_names(model) -> list[str]:
    """The parameters the model's TP plan puts under transformers' per-backward norm all-reduce."""
    return sorted(
        name
        for name, _ in model.named_parameters()
        if _get_parameter_plan(name, model._tp_plan) == "replicated_with_grad_allreduce"
    )


def _has_plan_norms(family) -> bool:
    with torch.device("meta"):
        return bool(_plan_norm_names(tiny_family_model(family)))


CASES = sorted(model_type for model_type, family in DENSE_FAMILIES.items() if _has_plan_norms(family))


class _StepSync:
    """The trainer's step-time TP sync: the real methods off ``DistributedTrainerMixin``, given the model alone."""

    def __init__(self, model):
        self._model = model
        self._device_mesh = model._device_mesh
        self.parallelism_config = SimpleNamespace(fp32_grad_reduce=False)
        self._param_id_caches = {}
        self.state = SimpleNamespace(global_step=0)

    def _top_level_model(self):
        return self._model

    _memoized_param_ids = DistributedTrainerMixin._memoized_param_ids
    _tp_sharded_plain_param_ids = DistributedTrainerMixin._tp_sharded_plain_param_ids
    _tp_per_head_norm_param_ids = DistributedTrainerMixin._tp_per_head_norm_param_ids
    _sync_tp_replicated_grads = DistributedTrainerMixin._sync_tp_replicated_grads


def _accumulate(model, batches, scale: float = 1.0) -> list[float]:
    """Backward every micro-batch without zeroing, as ``gradient_accumulation_steps`` does."""
    losses = []
    for ids in batches:
        loss = model(input_ids=ids, labels=ids).loss
        (loss * scale).backward()
        losses.append(loss.item())
    return losses


def _relative_error(got: torch.Tensor, want: torch.Tensor) -> float:
    return (got - want).abs().max().item() / max(want.abs().max().item(), 1e-12)


def _rank(rank: int, checkpoint: str, load_class, dp: int, retarget: bool, out_path: str) -> None:
    """Under FSDP2 each DP replica accumulates its own micro-batches and the wrap AVG-reduces them, so the reference
    backpropagates every replica's loss divided by ``dp``."""
    pc = SimpleNamespace(tp_size=TP_SIZE, data_parallel_size=dp, max_concurrent_loading=None, fp32_non_ep_params=False)
    kwargs = {"config": AutoConfig.from_pretrained(checkpoint), "dtype": torch.float32, "attn_implementation": "eager"}
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            tp_loading,
            "build_dp_tp_mesh",
            lambda tp_size, dp_size: build_dp_tp_mesh(tp_size, dp_size, device_type="cpu"),
        )
        if not retarget:
            monkeypatch.setattr(hf_plan, "retarget_hf_replicated_grad_hooks", lambda _model: None)
        model = tp_loading.load_tp_model(
            ModelSource(checkpoint, None, checkpoint), pc, load_class, kwargs, preserve_checkpoint_precision=False
        )
    reference = load_class.from_pretrained(checkpoint, **kwargs)
    finalize_loaded_model(reference, weights_dir=checkpoint)
    apply_fsdp2_for_tp(model, model._device_mesh, compute_dtype=torch.float32, fp32_reduce=False, dp_size=dp)
    dp_rank = model._device_mesh[MeshDim.DP].get_local_rank() if dp > 1 else 0

    generator = torch.Generator().manual_seed(0)
    vocab = reference.config.get_text_config().vocab_size
    batches = [
        [torch.randint(0, vocab, (BATCH, SEQ), generator=generator) for _ in range(MICRO_BATCHES)] for _ in range(dp)
    ]
    model.train()
    reference.train()
    losses = _accumulate(model, batches[dp_rank])
    replica_losses = [_accumulate(reference, replica, scale=1 / dp) for replica in batches]
    _StepSync(model)._sync_tp_replicated_grads(list(model.parameters()))

    live = dict(model.named_parameters())
    errors = {}
    for name, param in reference.named_parameters():
        grad = live[name].grad
        errors[name] = _relative_error(grad.full_tensor() if isinstance(grad, DTensor) else grad, param.grad)
    result = {
        "plan_norms": _plan_norm_names(model),
        "registered": sorted(per_head_norm_param_names(model)),
        "errors": errors,
        "loss_error": max(
            abs(got - want) / abs(want) for got, want in zip(losses, replica_losses[dp_rank], strict=True)
        ),
    }
    if not retarget:
        # The grad-enabled forwards above registered transformers' all-reduce on the norms.
        try:
            hf_plan.retarget_hf_replicated_grad_hooks(model)
            result["late_retarget"] = None
        except RuntimeError as error:
            result["late_retarget"] = str(error)
    with open(f"{out_path}.{rank}", "w") as fh:
        json.dump(result, fh)


def _results(out_path: str, world: int = TP_SIZE) -> list[dict]:
    results = []
    for rank in range(world):
        with open(f"{out_path}.{rank}") as fh:
            results.append(json.load(fh))
    return results


def _assert_matches(results: list[dict]) -> None:
    for rank, result in enumerate(results):
        assert result["plan_norms"], f"rank {rank}: premise: the plan puts norms under the per-backward all-reduce"
        assert result["registered"] == result["plan_norms"], f"rank {rank}: the step-time SUM covers other norms"
        assert result["loss_error"] < GRAD_RTOL, f"rank {rank}: loss off by {result['loss_error']:.3e}"
        off = {name: error for name, error in result["errors"].items() if not error < GRAD_RTOL}
        assert not off, f"rank {rank}: gradients off the unsharded model's: {off}"


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    def build(case: str) -> str:
        path = tmp_path_factory.mktemp(case)
        build_tiny_family_checkpoint(DENSE_FAMILIES[case], str(path))
        return str(path)

    return build


def test_the_roster_carries_plan_norms():
    """Anti-vacuity: the cases come from the plans, and the families shipping the style must be among them."""
    assert {"qwen3", "qwen3_5"} <= set(CASES), CASES


@pytest.mark.parametrize("case", CASES)
def test_accumulated_gradients_match_the_unsharded_model(case, checkpoints, tmp_path):
    out = str(tmp_path / "result")
    run_gloo_ranks(_rank, TP_SIZE, checkpoints(case), DENSE_FAMILIES[case].load_class, 1, True, out)
    _assert_matches(_results(out))


def test_accumulated_gradients_under_fsdp2_match_the_unsharded_model(checkpoints, tmp_path):
    """FSDP2 replaces every parameter object at the wrap, after the retarget registered the norms by name."""
    out = str(tmp_path / "result")
    run_gloo_ranks(
        _rank, DP_SIZE * TP_SIZE, checkpoints("qwen3"), DENSE_FAMILIES["qwen3"].load_class, DP_SIZE, True, out
    )
    _assert_matches(_results(out, DP_SIZE * TP_SIZE))


def test_negative_control_a_live_per_backward_all_reduce_is_caught(checkpoints, tmp_path):
    """Without the retarget the norms carry the first micro-batch twice, which the comparison above must report; a
    retarget after a grad-enabled forward finds the all-reduce registered and raises."""
    out = str(tmp_path / "result")
    run_gloo_ranks(_rank, TP_SIZE, checkpoints("qwen3"), DENSE_FAMILIES["qwen3"].load_class, 1, False, out)
    for rank, result in enumerate(_results(out)):
        norms = set(result["plan_norms"])
        assert norms and not result["registered"], f"rank {rank}: premise: no norm is left to the step-time SUM"
        assert all(result["errors"][name] > GRAD_RTOL for name in norms), f"rank {rank}: {result['errors']}"
        others = {name: error for name, error in result["errors"].items() if name not in norms}
        assert max(others.values()) < GRAD_RTOL, f"rank {rank}: the error leaves the norms: {others}"
        assert "already ran a grad-enabled forward" in (result["late_retarget"] or ""), result["late_retarget"]


def test_a_plan_asking_for_the_all_reduce_with_none_installed_raises():
    """A transformers that installs the reduction some other way would leave it live, compounding silently."""
    model = tiny_family_model(DENSE_FAMILIES["qwen3"])
    assert _plan_norm_names(model), "premise: the plan asks for the per-backward norm all-reduce"
    with pytest.raises(
        RuntimeError, match="requests 'replicated_with_grad_allreduce' but no ReplicatedWithGradAllReduce"
    ):
        hf_plan.retarget_hf_replicated_grad_hooks(model)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
