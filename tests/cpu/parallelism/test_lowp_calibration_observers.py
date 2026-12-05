"""halo/entrypoints/lowp_calibration.py on one process: the observers a pass attaches to an EP layer's grouped
projections and to a low-precision linear, what a rank's statistics look like at their global expert indices, and the
refusals. The EP layers are real ones over stubbed groups, their grouped GEMM a per-group matmul so the grouped path
runs on CPU. The cross-rank reduce itself runs in tests/gpu/kernels/test_lowp_calibration_layouts.py. Last, the
tool's ``main`` over stubbed stages."""

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from torch import nn
from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

from halo.checkpoint.tools.lowp_calibration import DENSE_SITE, EXPERTS_SITE
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.distributed.expert_parallel.families.qwen3 import EPQwen3MoELayer
from halo.entrypoints.lowp_calibration import (
    observed_inputs,
    reject_unsupported_calibration,
    rows_fingerprint,
    select_calibration_rows,
)
from halo.kernels.lowp.linear import LowPrecisionLinear
from halo.kernels.lowp.spec import LowpSpec
from scripts.after_training import calibrate_lowp
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.models import TINY_QWEN3_MOE_CONFIG

EXPERTS = TINY_QWEN3_MOE_CONFIG["num_experts"]
HIDDEN = TINY_QWEN3_MOE_CONFIG["hidden_size"]
# Tokens per global expert; expert 5 receives none.
RECEIVED = (3, 1, 4, 2, 6, 0, 2, 5)
CPU = torch.device("cpu")


def _per_group_matmul(mat_a, mat_b, *, offs=None, lowp=True):
    """``F.grouped_mm`` for a CPU: rows up to each group end times that group's ``[K, N]`` weight."""
    ends = offs.tolist()
    return torch.cat(
        [mat_a[start:end] @ mat_b[group] for group, (start, end) in enumerate(zip([0, *ends], ends, strict=False))]
    )


class _Holder(nn.Module):
    """A model's shape for the roster: an EP layer and a low-precision linear under one root."""

    def __init__(self, layer, dense=None):
        super().__init__()
        self.mlp = layer
        if dense is not None:
            self.dense = dense


def _layer(world_size: int, ep_size: int, rank: int, *, grouped: bool = True) -> EPQwen3MoELayer:
    torch.manual_seed(0)
    block = Qwen3MoeSparseMoeBlock(Qwen3MoeConfig(**TINY_QWEN3_MOE_CONFIG))
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.05)
    layer = stubbed_rank_ep_layer(
        EPQwen3MoELayer, block.to(torch.bfloat16), world_size, ep_size, rank, grouped=grouped
    )
    layer.set_lowp_compute(LowpSpec(precision="fp4"), weight_cacheable=False)
    layer._grouped_mm = _per_group_matmul
    return layer


def _tokens() -> list[torch.Tensor]:
    """Each global expert's tokens, a different scale per expert so their maxima cannot be confused."""
    torch.manual_seed(1)
    return [(expert + 1) * torch.randn(count, HIDDEN, dtype=torch.bfloat16) for expert, count in enumerate(RECEIVED)]


def _run_local(layer: EPQwen3MoELayer, tokens: list[torch.Tensor]) -> None:
    """The grouped FFN over the tokens of ``layer``'s local experts, sorted by expert as a receive is."""
    local = tokens[layer.expert_start : layer.expert_end]
    offs = torch.tensor([len(t) for t in local], dtype=torch.int32).cumsum(0).to(torch.int32)
    expert_ids = torch.cat([torch.full((len(t),), index) for index, t in enumerate(local)])
    with torch.no_grad():
        layer._grouped_expert_ffn(torch.cat(local), offs, expert_ids, torch.bfloat16)


def _sites(holder: _Holder, tokens: list[torch.Tensor]) -> dict[str, tuple[str, torch.Tensor, torch.Tensor]]:
    with observed_inputs(holder) as observed:
        _run_local(holder.mlp, tokens)
        return {name: (kind, amax, count) for name, kind, amax, count in observed._local_sites(CPU)}


def test_each_projection_is_observed_per_expert():
    tokens = _tokens()
    sites = _sites(_Holder(_layer(1, 1, 0)), tokens)
    assert list(sites) == ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    assert {kind for kind, _, _ in sites.values()} == {EXPERTS_SITE}
    want_amax = torch.stack([t.abs().max().float() if len(t) else torch.zeros(()) for t in tokens])
    want_tokens = torch.tensor(RECEIVED)
    for name in ("mlp.gate_proj", "mlp.up_proj"):
        _, amax, count = sites[name]
        assert torch.equal(amax, want_amax), f"{name} reads the layer's input"
        assert torch.equal(count, want_tokens)
    _, down_amax, down_tokens = sites["mlp.down_proj"]
    assert torch.equal(down_tokens, want_tokens)
    assert not torch.equal(down_amax, want_amax), "down_proj reads the GLU combine, not the layer's input"
    assert bool((down_amax[want_tokens > 0] > 0).all()) and down_amax[5] == 0


def test_two_ranks_statistics_combine_to_one_ranks():
    """Each EP2 rank places its four experts at their global indices among zeros, so MAX and SUM across the ranks, the
    reduce's two operations, rebuild what one rank holding every expert observes."""
    tokens = _tokens()
    whole = _sites(_Holder(_layer(1, 1, 0)), tokens)
    halves = [_sites(_Holder(_layer(2, 2, rank)), tokens) for rank in (0, 1)]
    assert list(halves[0]) == list(halves[1]) == list(whole)
    for name, (_, amax, count) in whole.items():
        (_, amax0, count0), (_, amax1, count1) = halves[0][name], halves[1][name]
        assert amax0.shape == amax1.shape == (EXPERTS,)
        assert not amax0[EXPERTS // 2 :].any() and not amax1[: EXPERTS // 2].any(), "a rank holds its own experts"
        assert torch.equal(torch.maximum(amax0, amax1), amax), name
        assert torch.equal(count0 + count1, count), name


def test_reduce_on_one_process_returns_every_site():
    tokens = _tokens()
    dense = LowPrecisionLinear.convert_(nn.Linear(32, 8), "nvfp4")
    holder = _Holder(_layer(1, 1, 0), dense)
    x = torch.randn(2, 5, 32)
    with observed_inputs(holder) as observed:
        _run_local(holder.mlp, tokens)
        dense(x)
        sites = {site.name: site for site in observed.reduce()}
    assert list(sites) == ["dense", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    assert sites["dense"].kind == DENSE_SITE
    assert sites["dense"].amax.tolist() == [x.abs().max().item()] and sites["dense"].tokens.tolist() == [10]
    assert sites["mlp.gate_proj"].tokens.tolist() == list(RECEIVED)
    assert sites["mlp.gate_proj"].describe() == {"kind": EXPERTS_SITE, "groups": EXPERTS, "unreached": 1}


def test_the_kernel_warm_up_is_not_observed():
    """The warm-up runs the grouped FFN over zero rows, one and many per expert: rows no token stands behind."""
    holder = _Holder(_layer(1, 1, 0))
    with observed_inputs(holder) as observed:
        holder.mlp._warm_expert_gemm(CPU, torch.bfloat16, HIDDEN)
        assert all(not count.any() for _, _, _, count in observed._local_sites(CPU))
        _run_local(holder.mlp, _tokens())
        assert all(int(count.sum()) == sum(RECEIVED) for _, _, _, count in observed._local_sites(CPU))


def test_observers_detach_on_exit_and_on_error():
    dense = LowPrecisionLinear.convert_(nn.Linear(32, 8), "nvfp4")
    holder = _Holder(_layer(1, 1, 0), dense)
    with pytest.raises(RuntimeError, match="mid-pass"), observed_inputs(holder):
        assert holder.mlp._expert_input_observer is not None and len(dense._forward_pre_hooks) == 1
        raise RuntimeError("mid-pass")
    assert holder.mlp._expert_input_observer is None
    assert len(dense._forward_pre_hooks) == 0


def test_the_per_expert_loop_refuses_an_observer():
    layer = _layer(1, 1, 0, grouped=False)
    with pytest.raises(ValueError, match="per-expert loop"):
        layer.set_expert_input_observer(lambda *_: None)
    layer.set_expert_input_observer(None)


@dataclass
class _ScriptArgs:
    token_sources: list | None = field(default=None)


def _refusal(*, eval_batch_size=1, padding_free=False, use_peft=False, token_sources=None, **parallelism):
    training_config = type("Config", (), {"padding_free": padding_free, "per_device_eval_batch_size": eval_batch_size})
    reject_unsupported_calibration(
        _ScriptArgs(token_sources=token_sources),
        training_config,
        ModelArguments(model_name_or_path="m", use_peft=use_peft),
        ParallelismArguments(**parallelism),
    )


def test_the_supported_passes_are_not_refused():
    _refusal(lowp_precision="fp4")
    _refusal(lowp_precision="bf16", expert_parallel_size=2)
    _refusal(lowp_precision="fp4", eval_batch_size=8, padding_free=True)
    _refusal(lowp_precision="fp4", lowp_keep_first_blocks=1, lowp_apply_dense_mlp=False)


@pytest.mark.parametrize(
    ("overrides", "message"),
    (
        ({"lowp_precision": "fp8"}, "needs no calibration"),
        ({"lowp_precision": "mxfp4"}, "needs no calibration"),
        ({"lowp_precision": "fp4", "lowp_backend": "native"}, "lowp_backend"),
        ({"lowp_precision": "fp4", "tensor_parallel_size": 2}, "tensor_parallel_size"),
        ({"lowp_precision": "fp4", "context_parallel_size": 2}, "context_parallel_size"),
        ({"lowp_precision": "fp4", "expert_tensor_parallel_size": 2}, "expert_tensor_parallel_size"),
        ({"lowp_precision": "fp4", "pipeline_parallel_size": 2}, "pipeline_parallel_size"),
        ({"lowp_precision": "fp4", "init_from_scratch": True}, "init_from_scratch"),
        ({"lowp_precision": "fp4", "use_peft": True}, "use_peft"),
        ({"lowp_precision": "fp4", "token_sources": [{"path": "x"}]}, "token_sources"),
        ({"lowp_precision": "fp4", "eval_batch_size": 2}, "padded positions"),
    ),
)
def test_unsupported_passes_are_refused_before_a_load(overrides, message):
    with pytest.raises(ValueError, match=message):
        _refusal(**overrides)


def _rows(count: int = 12) -> Dataset:
    return Dataset.from_dict({"input_ids": [list(range(index, index + 3 + index % 4)) for index in range(count)]})


def test_calibration_rows_are_a_seeded_draw():
    dataset = _rows()
    first = select_calibration_rows(dataset, 6, seed=0)
    assert len(first) == 6
    assert first["input_ids"] == select_calibration_rows(dataset, 6, seed=0)["input_ids"]
    assert first["input_ids"] != select_calibration_rows(dataset, 6, seed=1)["input_ids"]
    with pytest.raises(ValueError, match="exceeds the 12 rows"):
        select_calibration_rows(dataset, 13, seed=0)
    with pytest.raises(TypeError, match="sized, indexable"):
        select_calibration_rows(iter(()), 1, seed=0)


def test_the_fingerprint_follows_the_rows_and_their_boundaries():
    dataset = _rows()
    fingerprint, tokens = rows_fingerprint(dataset)
    assert tokens == sum(len(row) for row in dataset["input_ids"])
    assert rows_fingerprint(_rows()) == (fingerprint, tokens)
    assert rows_fingerprint(dataset.select(range(11)))[0] != fingerprint
    # The same tokens split into other rows are other rows.
    moved = Dataset.from_dict({"input_ids": [[0, 1], [2, 3, 4]]})
    joined = Dataset.from_dict({"input_ids": [[0, 1, 2], [3, 4]]})
    assert rows_fingerprint(moved)[0] != rows_fingerprint(joined)[0]


def test_the_script_runs_the_pass_on_an_evaluating_trainer(monkeypatch):
    """The refusals come before the build, the trainer is built for a run that evaluates and opens no tracker, since
    the collator and row rules size for an eval batch on such a run only, and the pass gets the config's values."""
    calls = []
    calibration = calibrate_lowp.CalibrationArguments(
        calibration_rows=8, calibration_seed=3, calibration_baseline="baseline"
    )
    sft_config = SimpleNamespace(eval_strategy="no", report_to=["wandb"], output_dir="out")
    args, model_config, dist_args = object(), object(), object()
    trainer = SimpleNamespace(cleanup_ep=lambda: calls.append(("cleanup",)))

    def build(*built_from):
        calls.append(("build", built_from, sft_config.eval_strategy != "no", list(sft_config.report_to)))
        return trainer, SimpleNamespace(model_source="checkpoint"), False

    monkeypatch.setattr(
        calibrate_lowp, "parse_script_args", lambda *_classes: (calibration, args, sft_config, model_config, dist_args)
    )
    monkeypatch.setattr(
        calibrate_lowp, "reject_unsupported_calibration", lambda *given: calls.append(("refusals", given))
    )
    monkeypatch.setattr(calibrate_lowp, "build_trainer", build)
    monkeypatch.setattr(
        calibrate_lowp, "run_lowp_calibration", lambda ran, **given: calls.append(("pass", ran, given))
    )
    calibrate_lowp.main()
    parsed = (args, sft_config, model_config, dist_args)
    assert calls == [
        ("refusals", parsed),
        ("build", parsed, True, []),
        (
            "pass",
            trainer,
            {"rows": 8, "seed": 3, "output_dir": "out", "model_source": "checkpoint", "baseline_dir": "baseline"},
        ),
        ("cleanup",),
    ]


def test_a_pass_over_no_rows_is_refused():
    with pytest.raises(ValueError, match="calibration_rows"):
        calibrate_lowp.CalibrationArguments(calibration_rows=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
