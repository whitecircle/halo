"""halo/entrypoints/lowp_calibration.py: the observers a pass attaches to an EP layer's grouped projections, for each
way a family stores them, to a low-precision linear and to a tiny model's shared expert, what a rank's statistics look
like at their global expert indices, and the refusals. The EP layers are real ones over stubbed groups, their grouped
GEMM a per-group matmul on CPU. Then the tool's ``main`` over stubbed stages, the cross-rank reduce and a missing
baseline on two gloo ranks, and the pass itself over a stub trainer."""

import logging
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from accelerate.data_loader import prepare_data_loader
from datasets import Dataset
from torch import nn
from torch.utils.data import DataLoader
from transformers import NemotronHConfig
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssMLP
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE
from transformers.models.qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock
from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock
from transformers.trainer_pt_utils import AcceleratorConfig
from trl import SFTConfig

from halo.checkpoint.tools.lowp_calibration import DENSE_SITE, EXPERTS_SITE, CalibrationSite, read_calibration
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.families.qwen3 import EPQwen3MoELayer
from halo.distributed.expert_parallel.families.qwen3_5 import EPQwen3_5MoELayer
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.entrypoints import lowp_calibration
from halo.entrypoints.lowp_calibration import (
    _LABEL_FIELDS,
    ObservedInputs,
    expert_projection_attrs,
    observed_inputs,
    reject_unsupported_calibration,
    rows_fingerprint,
    run_lowp_calibration,
    scored_labels,
    select_calibration_rows,
)
from halo.kernels.lowp.linear import LowPrecisionLinear
from halo.kernels.lowp.spec import LowpSpec
from halo.model_loading.parallel.lowp_compute import apply_lowp_compute
from scripts.after_training import calibrate_lowp
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.gloo import run_gloo_ranks
from tests.common.models import (
    TINY_GPTOSS_CONFIG,
    TINY_NEMOTRON_H_CONFIG,
    TINY_QWEN3_MOE_CONFIG,
    TINY_QWEN35_MOE_CONFIG,
)
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

EXPERTS = TINY_QWEN3_MOE_CONFIG["num_experts"]
HIDDEN = TINY_QWEN3_MOE_CONFIG["hidden_size"]
# Tokens per global expert; expert 5 receives none.
RECEIVED = (3, 1, 4, 2, 6, 0, 2, 5)
CPU = torch.device("cpu")
TEMPLATE = "<|im_start|>assistant\n"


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


def _qwen3_moe_block() -> nn.Module:
    return Qwen3MoeSparseMoeBlock(Qwen3MoeConfig(**TINY_QWEN3_MOE_CONFIG))


def _qwen3_5_moe_block() -> nn.Module:
    return Qwen3_5MoeSparseMoeBlock(Qwen3_5MoeTextConfig(**TINY_QWEN35_MOE_CONFIG))


def _gpt_oss_block() -> nn.Module:
    return GptOssMLP(GptOssConfig(**TINY_GPTOSS_CONFIG))


def _nemotron_h_block() -> nn.Module:
    return NemotronHMoE(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG), layer_idx=1)


# ``(EP layer, block, the projections its grouped path computes)``, one family per way of storing them: GLU halves
# apart, fused ``gate_up_proj``, GptOss's de-interleaved ``*_gmm`` pair, and Nemotron-H's gateless MLP.
FAMILIES = {
    "qwen3_moe": (EPQwen3MoELayer, _qwen3_moe_block, ["gate_proj", "up_proj", "down_proj"]),
    "qwen3_5_moe": (EPQwen3_5MoELayer, _qwen3_5_moe_block, ["gate_up_proj", "down_proj"]),
    "gpt_oss": (EPGptOssMoELayer, _gpt_oss_block, ["down_proj", "gate_proj_gmm", "up_proj_gmm"]),
    "nemotron_h": (EPNemotronHMoELayer, _nemotron_h_block, ["up_proj", "down_proj"]),
}


def _layer(world_size: int, ep_size: int, rank: int, *, grouped: bool = True, family: str = "qwen3_moe"):
    layer_cls, build, _ = FAMILIES[family]
    torch.manual_seed(0)
    block = build()
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.05)
    layer = stubbed_rank_ep_layer(layer_cls, block.to(torch.bfloat16), world_size, ep_size, rank, grouped=grouped)
    layer.set_lowp_compute(LowpSpec(precision="fp4"), weight_cacheable=False)
    layer._grouped_mm = _per_group_matmul
    return layer


def _input_width(layer) -> int:
    """The width of the tokens an EP layer receives: the contraction of its first projection."""
    first = next(attr for attr in expert_projection_attrs(layer) if attr != "down_proj")
    return getattr(layer, first).shape[1]


def _tokens(width: int = HIDDEN) -> list[torch.Tensor]:
    """Each global expert's tokens, a different scale per expert so their maxima cannot be confused."""
    torch.manual_seed(1)
    return [(expert + 1) * torch.randn(count, width, dtype=torch.bfloat16) for expert, count in enumerate(RECEIVED)]


def _run_local(layer, tokens: list[torch.Tensor]) -> None:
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


@pytest.mark.parametrize("family", FAMILIES)
def test_each_projection_is_observed_per_expert(family):
    """The sites are the projections the family's grouped path computes, under the names it stores them by, so no
    family raises mid-forward on a name the observer lacks, nor leaves a projection it lists unobserved."""
    layer = _layer(1, 1, 0, family=family)
    tokens = _tokens(_input_width(layer))
    sites = _sites(_Holder(layer), tokens)
    assert list(sites) == [f"mlp.{attr}" for attr in FAMILIES[family][2]]
    assert {kind for kind, _, _ in sites.values()} == {EXPERTS_SITE}
    want_amax = torch.stack([t.abs().max().float() if len(t) else torch.zeros(()) for t in tokens])
    want_tokens = torch.tensor(RECEIVED)
    for name in sites.keys() - {"mlp.down_proj"}:
        _, amax, count = sites[name]
        assert torch.equal(amax, want_amax), f"{name} reads the layer's input"
        assert torch.equal(count, want_tokens)
    _, down_amax, down_tokens = sites["mlp.down_proj"]
    assert torch.equal(down_tokens, want_tokens)
    assert not torch.equal(down_amax, want_amax), "down_proj reads the activation, not the layer's input"
    assert bool((down_amax[want_tokens > 0] > 0).all()) and down_amax[5] == 0


@pytest.mark.parametrize("family", FAMILIES)
def test_two_ranks_statistics_combine_to_one_ranks(family):
    """Each EP2 rank places its four experts at their global indices among zeros, so MAX and SUM across the ranks, the
    reduce's two operations, rebuild what one rank holding every expert observes."""
    whole_layer = _layer(1, 1, 0, family=family)
    tokens = _tokens(_input_width(whole_layer))
    whole = _sites(_Holder(whole_layer), tokens)
    halves = [_sites(_Holder(_layer(2, 2, rank, family=family)), tokens) for rank in (0, 1)]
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


def test_an_ep_layers_shared_expert_sees_each_token_once():
    """A real model's EP layer runs its shared expert beside the routed dispatch, its projections dense sites: each
    sees every token of the layer's input once, the gate and up projections that input itself. The experts take the
    per-expert loop here, which observes no expert site."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["qwen3_5_moe_text"]).eval()
    apply_ep_layers(model, single_process_ep_config())
    apply_lowp_compute(model, LowpSpec(precision="fp4"), expert_weight_cacheable=False)
    layers = named_ep_layers(model)
    assert layers, "the EP patch wrapped no MoE block"
    layer_inputs = {}
    for path, layer in layers:
        layer.register_forward_pre_hook(lambda _module, args, path=path: layer_inputs.setdefault(path, args[0]))
    input_ids = torch.randint(
        0, TINY_QWEN35_MOE_CONFIG["vocab_size"], (2, 8), generator=torch.Generator().manual_seed(0)
    )
    with observed_inputs(model) as observed, torch.no_grad():
        model(input_ids=input_ids, use_cache=False)
        sites = {name: (kind, amax, count) for name, kind, amax, count in observed._local_sites(CPU)}
    for path, _ in layers:
        for projection in ("gate_proj", "up_proj", "down_proj"):
            kind, _, count = sites[f"{path}.shared_expert.{projection}"]
            assert kind == DENSE_SITE and count.tolist() == [input_ids.numel()], (path, projection)
        layer_amax = layer_inputs[path].abs().max().float().item()
        for projection in ("gate_proj", "up_proj"):
            assert sites[f"{path}.shared_expert.{projection}"][1].tolist() == [layer_amax], (path, projection)


@dataclass
class _ScriptArgs:
    token_sources: list | None = field(default=None)
    dataset: str = "rows"
    generate_eval_examples: bool = False


# What the refusals and the pass read off each parsed config; the stubs above and below stand in for them.
_READ_FROM = {
    SFTScriptArguments: (
        "token_sources",
        "dataset",
        "generate_eval_examples",
        *_LABEL_FIELDS,
        "assistant_message_template",
    ),
    SFTConfig: (
        "padding_free",
        "per_device_eval_batch_size",
        "pad_to_multiple_of",
        "torch_compile",
        "accelerator_config",
    ),
}


@pytest.mark.parametrize("config_class", _READ_FROM, ids=lambda config_class: config_class.__name__)
def test_the_fields_the_pass_reads_live_where_it_reads_them(config_class):
    """The stubs would pass on a field the real config does not hold."""
    names = {f.name for f in fields(config_class)}
    assert set(_READ_FROM[config_class]) <= names


def _refusal(
    *,
    eval_batch_size=1,
    padding_free=False,
    pad_to_multiple_of=None,
    generate_eval_examples=False,
    torch_compile=False,
    use_peft=False,
    token_sources=None,
    rows=8,
    loader=None,
    **parallelism,
):
    training_config = SimpleNamespace(
        padding_free=padding_free,
        per_device_eval_batch_size=eval_batch_size,
        pad_to_multiple_of=pad_to_multiple_of,
        torch_compile=torch_compile,
        accelerator_config=AcceleratorConfig(**(loader or {})),
    )
    reject_unsupported_calibration(
        _ScriptArgs(token_sources=token_sources, generate_eval_examples=generate_eval_examples),
        training_config,
        ModelArguments(model_name_or_path="m", use_peft=use_peft),
        ParallelismArguments(**parallelism),
        rows=rows,
    )


def test_the_supported_passes_are_not_refused():
    _refusal(lowp_precision="fp4")
    _refusal(lowp_precision="bf16", expert_parallel_size=2)
    _refusal(lowp_precision="fp4", eval_batch_size=8, padding_free=True)
    _refusal(lowp_precision="fp4", lowp_keep_first_blocks=1, lowp_apply_dense_mlp=False)
    _refusal(lowp_precision="fp4", loader={"even_batches": False})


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
        ({"lowp_precision": "fp4", "pad_to_multiple_of": 64}, "pad_to_multiple_of=64 pads every row"),
        # The collator refuses this pair after the model load.
        (
            {"lowp_precision": "fp4", "eval_batch_size": 8, "padding_free": True, "pad_to_multiple_of": 64},
            "pad_to_multiple_of=64 pads every row",
        ),
        ({"lowp_precision": "fp4", "generate_eval_examples": True}, "generate_eval_examples"),
        ({"lowp_precision": "fp4", "torch_compile": True}, "Set torch_compile: false"),
        ({"lowp_precision": "bf16", "torch_compile": True}, "Set torch_compile: false"),
    ),
)
def test_unsupported_passes_are_refused_before_a_load(overrides, message):
    with pytest.raises(ValueError, match=message):
        _refusal(**overrides)


@pytest.mark.parametrize(
    ("overrides", "message"),
    (
        ({"lowp_precision": "fp4", "loader": {"split_batches": True}}, "Remove split_batches"),
        ({"lowp_precision": "bf16", "loader": {"dispatch_batches": True}}, "Remove dispatch_batches"),
    ),
)
def test_a_split_or_dispatched_batch_is_refused_on_more_than_one_rank(monkeypatch, overrides, message):
    """One rank's loader is not sharded, so it reads whole batches either way."""
    _refusal(**overrides)
    monkeypatch.setattr(lowp_calibration, "is_presharded_dataset_load_across_ranks", lambda *_: False)
    monkeypatch.setattr(lowp_calibration, "get_global_world_size", lambda: 2)
    with pytest.raises(ValueError, match=message):
        _refusal(**overrides)


def test_a_presharded_dataset_is_refused_before_a_load(monkeypatch):
    """Each rank would draw from its own shard. The probe is asked about the run's dataset at the world size, which
    with TP, CP, expert TP and PP refused is the data-parallel size."""
    asked = []

    def presharded(path, data_parallel_size):
        asked.append((path, data_parallel_size))
        return True

    monkeypatch.setattr(lowp_calibration, "is_presharded_dataset_load_across_ranks", presharded)
    monkeypatch.setattr(lowp_calibration, "get_global_world_size", lambda: 2)
    with pytest.raises(ValueError, match="saved in shards"):
        _refusal(lowp_precision="fp4", expert_parallel_size=2)
    assert asked == [("rows", 2)]


def test_rows_that_leave_a_short_batch_are_refused_before_a_load(monkeypatch):
    """Every rank is a data-parallel rank, so the world size and the eval batch give the whole step before a load."""
    monkeypatch.setattr(lowp_calibration, "is_presharded_dataset_load_across_ranks", lambda *_: False)
    monkeypatch.setattr(lowp_calibration, "get_global_world_size", lambda: 3)
    _refusal(lowp_precision="fp4", rows=6)
    _refusal(lowp_precision="fp4", rows=12, eval_batch_size=2, padding_free=True)
    for rows, eval_batch_size in ((8, 1), (9, 2)):
        with pytest.raises(ValueError, match="does not fill whole evaluation batches on each of the 3"):
            _refusal(lowp_precision="fp4", rows=rows, eval_batch_size=eval_batch_size, padding_free=True)


@pytest.mark.parametrize(("world", "batch"), ((2, 1), (4, 3), (8, 2)))
def test_even_batches_off_changes_no_rank_s_batches_over_whole_rounds(world, batch):
    """The row-count rule leaves no short round, the one place ``even_batches`` decides what a rank reads, so the pass
    lets it off. A row past whole rounds is the control that tells the two settings apart."""

    def batches(rows: int, rank: int, even_batches: bool) -> list[list[int]]:
        loader = prepare_data_loader(
            DataLoader(list(range(rows)), batch_size=batch),
            num_processes=world,
            process_index=rank,
            put_on_device=False,
            even_batches=even_batches,
        )
        return [step.tolist() for step in loader]

    whole = 3 * world * batch
    for rank in range(world):
        assert batches(whole, rank, True) == batches(whole, rank, False)
    assert any(batches(whole + 1, rank, True) != batches(whole + 1, rank, False) for rank in range(world))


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


def test_a_split_without_token_ids_is_refused_where_every_rank_draws():
    """Raw image rows reach the collator untokenized, and the fingerprint rank 0 alone takes reads token ids."""
    raw_images = Dataset.from_dict({"history": ["a", "b"], "tools_json": ["", ""]})
    with pytest.raises(
        ValueError, match=r"holds none \(columns \['history', 'tools_json'\]\).*Calibrate on a text dataset"
    ):
        select_calibration_rows(raw_images, 1, seed=0)


def test_a_split_carrying_images_is_refused_where_every_rank_draws():
    """A pre-processed image split carries its token ids, which two splits of other images with the same text share."""
    baked_images = Dataset.from_dict({"input_ids": [[1, 2], [1, 2]], "pixel_values": [b"\x00", b"\x01"]})
    assert rows_fingerprint(baked_images) == rows_fingerprint(baked_images.select([1, 0]))
    with pytest.raises(ValueError, match=r"carries images \(\['pixel_values'\]\).*Calibrate on a text dataset"):
        select_calibration_rows(baked_images, 1, seed=0)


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


def test_the_fingerprint_follows_the_documents_a_packed_row_holds():
    """The packing collator reads seq_lengths for each document's positions and label mask, so the same tokens split
    into other documents score otherwise."""
    one = Dataset.from_dict({"input_ids": [[0, 1, 2, 3]], "seq_lengths": [[2, 2]]})
    other = Dataset.from_dict({"input_ids": [[0, 1, 2, 3]], "seq_lengths": [[1, 3]]})
    assert rows_fingerprint(one)[1] == rows_fingerprint(other)[1] == 4
    assert rows_fingerprint(one)[0] != rows_fingerprint(other)[0]
    assert rows_fingerprint(one)[0] != rows_fingerprint(one.remove_columns("seq_lengths"))[0]


def test_one_packed_row_does_not_fingerprint_as_two_plain_rows():
    """Each value list is hashed behind its length, so without the row count and the column names one row's
    seq_lengths would hash as a second row's input_ids."""
    packed = Dataset.from_dict({"input_ids": [[10, 11, 12, 13]], "seq_lengths": [[2, 2]]})
    plain = Dataset.from_dict({"input_ids": [[10, 11, 12, 13], [2, 2]]})
    assert rows_fingerprint(packed)[0] != rows_fingerprint(plain)[0]


def test_the_script_runs_the_pass_on_an_evaluating_trainer(monkeypatch):
    """The refusals come before the build, the trainer is built for a run that evaluates and opens no tracker, since
    the collator and row rules size for an eval batch on such a run only, and the pass gets the config's values."""
    calls = []
    calibration = calibrate_lowp.CalibrationArguments(
        calibration_rows=8, calibration_seed=3, calibration_baseline="baseline"
    )
    sft_config = SimpleNamespace(eval_strategy="no", report_to=["wandb"], output_dir="out")
    args = SimpleNamespace(
        train_on_completions_only=True, train_on_last_assistant_only=False, assistant_message_template="<|reply|>"
    )
    model_config, dist_args = object(), object()
    trainer = SimpleNamespace(cleanup_ep=lambda: calls.append(("cleanup",)))

    def build(*built_from):
        calls.append(("build", built_from, sft_config.eval_strategy != "no", list(sft_config.report_to)))
        return trainer, SimpleNamespace(model_source="checkpoint"), False

    monkeypatch.setattr(
        calibrate_lowp, "parse_script_args", lambda *_classes: (calibration, args, sft_config, model_config, dist_args)
    )
    monkeypatch.setattr(
        calibrate_lowp,
        "reject_unsupported_calibration",
        lambda *given, **named: calls.append(("refusals", given, named)),
    )
    monkeypatch.setattr(calibrate_lowp, "build_trainer", build)
    monkeypatch.setattr(
        calibrate_lowp, "run_lowp_calibration", lambda ran, **given: calls.append(("pass", ran, given))
    )
    calibrate_lowp.main()
    parsed = (args, sft_config, model_config, dist_args)
    assert calls == [
        ("refusals", parsed, {"rows": 8}),
        ("build", parsed, True, []),
        (
            "pass",
            trainer,
            {
                "rows": 8,
                "seed": 3,
                "output_dir": "out",
                "model_source": "checkpoint",
                "labels": {
                    "train_on_completions_only": True,
                    "train_on_last_assistant_only": False,
                    "assistant_message_template": "<|reply|>",
                },
                "baseline_dir": "baseline",
            },
        ),
        ("cleanup",),
    ]


def test_the_script_refuses_an_image_run_before_the_pass(monkeypatch):
    """Every rank holds the same is_vlm from the build, so every rank stops, where rank 0 would otherwise fail alone
    fingerprinting rows that hold no input_ids."""
    calibration = calibrate_lowp.CalibrationArguments(calibration_rows=8)
    sft_config = SimpleNamespace(eval_strategy="no", report_to=[], output_dir="out")
    ran = []
    monkeypatch.setattr(
        calibrate_lowp, "parse_script_args", lambda *_classes: (calibration, object(), sft_config, object(), object())
    )
    monkeypatch.setattr(calibrate_lowp, "reject_unsupported_calibration", lambda *given: None)
    monkeypatch.setattr(calibrate_lowp, "build_trainer", lambda *given: (object(), object(), True))
    monkeypatch.setattr(calibrate_lowp, "run_lowp_calibration", lambda *given, **kwargs: ran.append(given))
    with pytest.raises(ValueError, match="does not take image rows"):
        calibrate_lowp.main()
    assert not ran


def test_a_pass_over_no_rows_is_refused():
    with pytest.raises(ValueError, match="calibration_rows"):
        calibrate_lowp.CalibrationArguments(calibration_rows=0)


class _Fixed:
    """Statistics a rank holds, as ``InputStatistics.totals`` returns them."""

    def __init__(self, amax: list[float], tokens: list[int]):
        self.amax, self.tokens = torch.tensor(amax), torch.tensor(tokens, dtype=torch.int64)

    def totals(self, device):
        return self.amax.to(device), self.tokens.to(device)


NAN = float("nan")
# Per rank: a dense site that saw other rows on each rank, an EP layer whose two ranks hold disjoint halves of its 8
# experts, and a site where each rank holds a NaN in another group.
_RANK_SITES = (
    {"dense": ([2.0], [3]), "experts": ([1.0, 2.0, 0.0, 3.0], [1, 2, 0, 4]), "nan": ([NAN, 1.0], [1, 1])},
    {"dense": ([7.0], [5]), "experts": ([5.0, 0.0, 6.0, 7.0], [2, 0, 3, 1]), "nan": ([1.0, NAN], [1, 1])},
)


def _reduce_worker(rank: int, out_dir: str) -> None:
    mine = _RANK_SITES[rank]
    observed = ObservedInputs()
    observed.dense["dense"] = _Fixed(*mine["dense"])
    start = 4 * rank
    observed.experts["mlp"] = (
        SimpleNamespace(num_experts=8, expert_start=start, expert_end=start + 4),
        SimpleNamespace(statistics={"down_proj": _Fixed(*mine["experts"])}),
    )
    observed.experts["nan"] = (
        SimpleNamespace(num_experts=2, expert_start=0, expert_end=2),
        SimpleNamespace(statistics={"up_proj": _Fixed(*mine["nan"])}),
    )
    sites = [(site.name, site.kind, site.amax, site.tokens) for site in observed.reduce()]
    torch.save(sites, f"{out_dir}/rank{rank}.pt")


def test_the_cross_rank_reduce_takes_the_max_and_the_sum(tmp_path):
    """Two gloo ranks: the abs-max by MAX, the token count by SUM, every rank ending with the same result, and a NaN
    on either rank surfacing as inf, which the non-finite refusal reads."""
    run_gloo_ranks(_reduce_worker, 2, str(tmp_path))
    want = [
        ("dense", DENSE_SITE, [7.0], [8]),
        ("mlp.down_proj", EXPERTS_SITE, [1.0, 2.0, 0.0, 3.0, 5.0, 0.0, 6.0, 7.0], [1, 2, 0, 4, 2, 0, 3, 1]),
        ("nan.up_proj", EXPERTS_SITE, [float("inf"), float("inf")], [2, 2]),
    ]
    for rank in (0, 1):
        got = torch.load(tmp_path / f"rank{rank}.pt")
        assert [(name, kind, amax.tolist(), tokens.tolist()) for name, kind, amax, tokens in got] == want, rank


# One row's inputs to the dense site: a row of n tokens is n positions of value (row's first id + 1).
def _row_input(input_ids: list[int]) -> torch.Tensor:
    return torch.full((1, len(input_ids), 32), float(input_ids[0] + 1))


class _StubTrainer:
    """What ``run_lowp_calibration`` reads off an SFT trainer: its layout and lowp, its args, its train split and an
    evaluation that runs one low-precision linear over every row and reports a loss that depends on the precision."""

    def __init__(self, lowp: LowpSpec, *, rows: int = 12, batch: int = 1):
        self.parallelism_config = SimpleNamespace(lowp=lowp, data_parallel_size=1, mode_string=None)
        self.args = SimpleNamespace(per_device_eval_batch_size=batch, max_length=64)
        self.train_dataset = _rows(rows)
        self.model = _Holder(nn.Identity(), LowPrecisionLinear.convert_(nn.Linear(32, 8), "nvfp4"))
        self.evaluated = []

    def evaluate(self, eval_dataset):
        self.evaluated.append(eval_dataset["input_ids"])
        if self.parallelism_config.lowp.enabled:
            for input_ids in eval_dataset["input_ids"]:
                self.model.dense(_row_input(input_ids))
        return {"eval_loss": 2.25 if self.parallelism_config.lowp.enabled else 2.0}


def _labels(completions_only: bool, template: str = TEMPLATE) -> dict:
    return scored_labels(
        SimpleNamespace(
            train_on_completions_only=completions_only,
            train_on_last_assistant_only=False,
            assistant_message_template=template,
        )
    )


def _pass(trainer: _StubTrainer, output_dir, *, completions_only: bool = False, template=TEMPLATE, **given) -> dict:
    labels = _labels(completions_only, template)
    return run_lowp_calibration(
        trainer,
        rows=given.pop("rows", 6),
        seed=0,
        output_dir=str(output_dir),
        model_source="ckpt",
        labels=labels,
        **given,
    )


def test_the_template_is_a_label_setting_only_where_completions_alone_are_scored():
    assert _labels(False, "<|a|>") == _labels(False, "<|b|>")
    assert _labels(True, "<|a|>") != _labels(True, "<|b|>")


def test_a_pass_writes_its_scope_rows_statistics_and_baseline(tmp_path):
    """A bf16 scoring pass, then an fp4 pass against it: the manifest records the scope the export restates, the
    rows, their label settings and the loss increase, and the statistics are those of the rows the pass drew."""
    _pass(_StubTrainer(LowpSpec(precision="bf16")), tmp_path / "bf16")
    lowp = LowpSpec(precision="fp4", keep_first_blocks=1, keep_last_blocks=2, apply_dense_mlp=False)
    trainer = _StubTrainer(lowp)
    _pass(trainer, tmp_path / "fp4", baseline_dir=str(tmp_path / "bf16"))
    manifest, tensors = read_calibration(str(tmp_path / "fp4"))
    assert manifest["scope"] == {
        "apply_dense_mlp": False,
        "apply_moe_experts": True,
        "keep_first_blocks": 1,
        "keep_last_blocks": 2,
    }
    drawn = trainer.evaluated[0]
    assert drawn == select_calibration_rows(_rows(12), 6, seed=0)["input_ids"]
    assert manifest["rows"]["count"] == 6 and manifest["rows"]["seed"] == 0
    assert manifest["rows"]["tokens"] == sum(len(row) for row in drawn)
    assert manifest["rows"]["labels"] == {
        "train_on_completions_only": False,
        "train_on_last_assistant_only": False,
        "assistant_message_template": None,
    }
    assert manifest["baseline"]["eval_loss"] == 2.0 and manifest["baseline"]["loss_increase"] == 0.25
    assert manifest["sites"] == {"dense": {"kind": DENSE_SITE, "groups": 1, "unreached": 0}}
    assert tensors["dense.input_amax"].tolist() == [max(row[0] for row in drawn) + 1.0]
    assert tensors["dense.input_tokens"].tolist() == [manifest["rows"]["tokens"]]


class _NaNTrainer(_StubTrainer):
    """A pass whose dense input holds a NaN."""

    def evaluate(self, eval_dataset):
        self.evaluated.append(eval_dataset["input_ids"])
        self.model.dense(torch.full((1, 3, 32), float("nan")))
        return {"eval_loss": 2.25}


def test_a_rank_other_than_0_refuses_a_non_finite_input_by_itself(tmp_path, monkeypatch):
    """Every rank derives the scales from the same reduced sites, so a non-finite one raises on each, not on rank 0
    alone while the others write nothing and wait."""
    monkeypatch.setattr(lowp_calibration, "is_global_main_process", lambda: False)
    with pytest.raises(ValueError, match="non-finite input"):
        _pass(_NaNTrainer(LowpSpec(precision="fp4")), tmp_path)


def test_the_pass_warns_of_every_expert_input_that_takes_its_layers_scale(tmp_path, monkeypatch, caplog):
    """An expert no row reached and one whose rows were all zero both take the layer's largest scale."""
    sites = [
        CalibrationSite("mlp.down_proj", EXPERTS_SITE, torch.tensor([2.0, 0.0, 0.0, 5.0]), torch.tensor([3, 0, 4, 1]))
    ]

    @contextmanager
    def reduced(_model):
        yield SimpleNamespace(reduce=lambda: sites)

    monkeypatch.setattr(lowp_calibration, "observed_inputs", reduced)
    with caplog.at_level(logging.WARNING, logger=lowp_calibration.__name__):
        _pass(_StubTrainer(LowpSpec(precision="fp4")), tmp_path)
    assert "2 expert inputs received no calibration token, or only zeros" in caplog.text


@pytest.mark.parametrize(
    ("baseline", "scored", "message"),
    (
        ({"rows": 8}, False, "scored other rows"),
        ({"completions_only": True}, False, "scored other tokens of the same rows"),
        # Both score completions only, each marking a reply by its own template.
        ({"completions_only": True, "template": "<|other|>"}, True, "scored other tokens of the same rows"),
        # The same rows: eval_loss averages per batch, so a batch of two pools what batches of one weigh apart.
        ({"batch": 2}, False, "per_device_eval_batch_size=2 and this pass at 1"),
    ),
)
def test_a_baseline_that_scored_otherwise_is_refused(tmp_path, baseline, scored, message):
    """``scored`` is whether the pass scores completions only, under its default template."""
    given = dict(baseline)
    _pass(_StubTrainer(LowpSpec(precision="bf16"), batch=given.pop("batch", 1)), tmp_path / "bf16", **given)
    trainer = _StubTrainer(LowpSpec(precision="fp4"))
    with pytest.raises(ValueError, match=message):
        _pass(trainer, tmp_path / "fp4", completions_only=scored, baseline_dir=str(tmp_path / "bf16"))
    assert not trainer.evaluated, "refused before the forward"


def _missing_baseline_worker(rank: int, out_dir: str) -> None:
    trainer = _StubTrainer(LowpSpec(precision="bf16"))
    try:
        _pass(trainer, f"{out_dir}/pass", baseline_dir=f"{out_dir}/missing")
    except ValueError as error:
        assert not trainer.evaluated, "refused before the forward"
        Path(f"{out_dir}/rank{rank}.txt").write_text(str(error))
        return
    raise AssertionError("the pass ran against a missing baseline")


def test_a_baseline_rank_0_cannot_read_is_refused_on_every_rank(tmp_path):
    """Two gloo ranks: rank 0 alone reads the baseline, and a peer left out of its failure would wait in the next
    collective."""
    run_gloo_ranks(_missing_baseline_worker, 2, str(tmp_path))
    for rank in (0, 1):
        assert "holds no lowp_calibration.json" in (tmp_path / f"rank{rank}.txt").read_text(), rank


@pytest.mark.parametrize(("rows", "batch", "data_parallel"), ((6, 4, 1), (3, 1, 2), (6, 2, 2)))
def test_rows_that_leave_a_short_batch_are_refused(tmp_path, rows, batch, data_parallel):
    """The loader would repeat rows to fill it, and the observers would count them twice."""
    trainer = _StubTrainer(LowpSpec(precision="fp4"), batch=batch)
    trainer.parallelism_config.data_parallel_size = data_parallel
    with pytest.raises(ValueError, match="does not fill whole evaluation batches"):
        _pass(trainer, tmp_path, rows=rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
