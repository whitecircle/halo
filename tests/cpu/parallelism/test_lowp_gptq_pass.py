"""halo/entrypoints/lowp_gptq.py: the weights a GPTQ pass rounds, for each way a family stores its experts, the Hessians
its observers take from the bf16 forward, the codes it writes per rank, and its refusals. The EP layers are real ones
over stubbed groups, their grouped GEMM a per-group matmul so the grouped path runs on CPU; the pass itself runs over a
stub trainer and is read back as an export reads it."""

import json
import re
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from safetensors.torch import load_file
from torch import nn
from transformers import NemotronHConfig
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssMLP
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE
from transformers.models.qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock
from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

from halo.checkpoint.tools.lowp_calibration import CALIBRATION_MANIFEST_FILE, DENSE_SITE, EXPERTS_SITE
from halo.checkpoint.tools.lowp_gptq import read_gptq_weights
from halo.configs.sft import SFTScriptArguments
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.families.qwen3 import EPQwen3MoELayer
from halo.distributed.expert_parallel.families.qwen3_5 import EPQwen3_5MoELayer
from halo.entrypoints import lowp_gptq
from halo.entrypoints.lowp_calibration import run_lowp_calibration
from halo.entrypoints.lowp_gptq import (
    GptqSettings,
    _Group,
    _Output,
    _Roster,
    gptq_roster,
    observed_hessians,
    reject_unsupported_gptq,
    round_and_write,
)
from halo.kernels.lowp.gptq import HessianAccumulator, gptq_round
from halo.kernels.lowp.spec import LowpSpec
from halo.models.moe.expert_layout import ExpertLayoutKind
from halo.models.moe.family_specs import MOE_FAMILY_SPECS
from scripts.after_training import calibrate_lowp
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.gloo import run_gloo_ranks
from tests.common.models import (
    TINY_GPTOSS_CONFIG,
    TINY_NEMOTRON_H_CONFIG,
    TINY_QWEN3_MOE_CONFIG,
    TINY_QWEN35_MOE_CONFIG,
)

EXPERTS = TINY_QWEN3_MOE_CONFIG["num_experts"]
# Tokens per global expert; expert 5 receives none.
RECEIVED = (3, 1, 4, 2, 6, 0, 2, 5)
BF16 = LowpSpec(precision="bf16")


def _per_group_matmul(mat_a, mat_b, *, offs=None, lowp=True):
    """``F.grouped_mm`` for a CPU: rows up to each group end times that group's ``[K, N]`` weight."""
    ends = offs.tolist()
    return torch.cat(
        [mat_a[start:end] @ mat_b[group] for group, (start, end) in enumerate(zip([0, *ends], ends, strict=False))]
    )


FAMILIES = {
    "qwen3_moe": (EPQwen3MoELayer, lambda: Qwen3MoeSparseMoeBlock(Qwen3MoeConfig(**TINY_QWEN3_MOE_CONFIG))),
    "qwen3_5_moe": (
        EPQwen3_5MoELayer,
        lambda: Qwen3_5MoeSparseMoeBlock(Qwen3_5MoeTextConfig(**TINY_QWEN35_MOE_CONFIG)),
    ),
    "nemotron_h": (EPNemotronHMoELayer, lambda: NemotronHMoE(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG), layer_idx=1)),
    "gpt_oss": (EPGptOssMoELayer, lambda: GptOssMLP(GptOssConfig(**TINY_GPTOSS_CONFIG))),
}
# The sites each family's GLU and down are written to; Nemotron-H has no gate.
SITES = {
    "qwen3_moe": [("mlp.gate_proj", "mlp.up_proj"), ("mlp.down_proj",)],
    "qwen3_5_moe": [("mlp.gate_up_proj",), ("mlp.down_proj",)],
    "nemotron_h": [("mlp.up_proj",), ("mlp.down_proj",)],
}
# A shared expert is a dense MLP under the scope, as the training conversion retypes it.
SHARED = {
    "qwen3_moe": [],
    "qwen3_5_moe": [("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"), ("mlp.shared_expert.down_proj",)],
    "nemotron_h": [("mlp.shared_experts.up_proj",), ("mlp.shared_experts.down_proj",)],
}


def _layer(family: str = "qwen3_moe", world_size: int = 1, ep_size: int = 1, rank: int = 0):
    layer_cls, build = FAMILIES[family]
    torch.manual_seed(0)
    block = build()
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.05)
    layer = stubbed_rank_ep_layer(layer_cls, block.to(torch.bfloat16), world_size, ep_size, rank, grouped=True)
    layer._grouped_mm = _per_group_matmul
    return layer


class _DenseMLP(nn.Module):
    def __init__(self, hidden: int, width: int = 64):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, width, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(hidden, width, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(width, hidden, bias=False, dtype=torch.bfloat16)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _Holder(nn.Module):
    """A model's shape for the roster: an EP layer and a dense MLP under one root."""

    def __init__(self, layer):
        super().__init__()
        self.mlp = layer
        self.feed_forward = _DenseMLP(_hidden(layer))


def _hidden(layer) -> int:
    return layer.down_proj.shape[2]


def _tokens(width: int) -> list[torch.Tensor]:
    torch.manual_seed(1)
    return [(expert + 1) * torch.randn(count, width, dtype=torch.bfloat16) for expert, count in enumerate(RECEIVED)]


def _forward(holder: _Holder, tokens: list[torch.Tensor]) -> torch.Tensor:
    """The grouped FFN over the tokens of the layer's local experts, sorted by expert, then the dense MLP over all."""
    layer = holder.mlp
    local = tokens[layer.expert_start : layer.expert_end]
    offs = torch.tensor([len(t) for t in local], dtype=torch.int32).cumsum(0).to(torch.int32)
    expert_ids = torch.cat([torch.full((len(t),), index) for index, t in enumerate(local)])
    dense_input = torch.cat(tokens)[None]
    with torch.no_grad():
        layer._grouped_expert_ffn(torch.cat(local), offs, expert_ids, torch.bfloat16)
        holder.feed_forward(dense_input)
    return dense_input


@pytest.mark.parametrize("family", SITES)
def test_the_roster_groups_each_familys_projections_by_input(family):
    roster = gptq_roster(_Holder(_layer(family)), BF16)
    sites = [tuple(output.site for output in group.outputs) for group in roster.groups]
    dense = [("feed_forward.gate_proj", "feed_forward.up_proj"), ("feed_forward.down_proj",)]
    assert sites == [*SITES[family], *SHARED[family], *dense]
    kinds = [group.kind for group in roster.groups]
    assert kinds == [EXPERTS_SITE, EXPERTS_SITE] + [DENSE_SITE] * (len(SHARED[family]) + 2)
    glu = roster.groups[0]
    assert glu.weights().shape == (EXPERTS, glu.rows, glu.hessian.columns)
    assert len(glu.partitions) == (1 if family == "nemotron_h" else 2)


@pytest.mark.parametrize(
    ("lowp", "kinds"),
    (
        (LowpSpec(precision="bf16", apply_dense_mlp=False), [EXPERTS_SITE, EXPERTS_SITE]),
        (LowpSpec(precision="bf16", apply_moe_experts=False), [DENSE_SITE, DENSE_SITE]),
    ),
)
def test_the_roster_follows_the_scope(lowp, kinds):
    assert [group.kind for group in gptq_roster(_Holder(_layer()), lowp).groups] == kinds


def test_a_family_whose_experts_have_no_per_expert_sites_is_refused():
    with pytest.raises(ValueError, match="no export spells per expert"):
        gptq_roster(_Holder(_layer("gpt_oss")), BF16)


# Families whose checkpoints store experts only as fused banks, which unfuse_moe_experts.py cannot split.
_FUSED_ONLY = [
    spec
    for spec in MOE_FAMILY_SPECS
    if spec.expert_layout.kind is not ExpertLayoutKind.SEPARATE_MLP and spec.expert_layout.per_expert_keys is None
]


@pytest.mark.parametrize("spec", _FUSED_ONLY, ids=lambda spec: spec.model_types[0])
def test_a_family_stored_only_as_fused_banks_is_refused_before_the_forward(spec, monkeypatch):
    """Muse Spark computes its experts through gate_up_proj and down_proj, sites the roster takes, but no export reads
    codes for its fused checkpoint. Each such family's spec stands in for the layer's own."""
    layer = _layer()
    monkeypatch.setattr(layer, "FAMILY", spec)
    with pytest.raises(ValueError, match=rf"{re.escape(spec.model_types[0])}.*only as fused banks"):
        gptq_roster(_Holder(layer), BF16)


def test_the_fused_only_families_are_the_ones_the_docs_name():
    assert {spec.model_types[0] for spec in _FUSED_ONLY} == {
        "gemma4",
        "gpt_oss",
        "inkling_text",
        "inkling2",
        "inkling2_loop",
        "mistral4",
        "muse_spark",
        "step3p7",
        "zaya",
    }


@pytest.mark.parametrize("family", SITES)
def test_the_hessians_are_each_inputs_own(family):
    """Gate and up read one input, which is counted once; down's is the activation, a dense GLU's its gate's input."""
    holder = _Holder(_layer(family))
    tokens = _tokens(_hidden(holder.mlp))
    with observed_hessians(holder, BF16, GptqSettings("nvfp4")) as roster:
        dense_input = _forward(holder, tokens)
    (glu, down), (dense_glu, dense_down) = roster.groups[:2], roster.groups[-2:]
    for expert, rows in enumerate(tokens):
        want = rows.float().T @ rows.float()
        assert torch.allclose(glu.hessian.hessians[expert], want, rtol=1e-5, atol=1e-4), expert
    assert glu.hessian.tokens.tolist() == down.hessian.tokens.tolist() == list(RECEIVED)
    assert not down.hessian.hessians[5].any() and down.hessian.hessians[0].any()
    flat = dense_input[0].float()
    assert torch.allclose(dense_glu.hessian.hessians[0], flat.T @ flat, rtol=1e-5, atol=1e-3)
    assert dense_glu.hessian.tokens.tolist() == dense_down.hessian.tokens.tolist() == [sum(RECEIVED)]


def test_observers_detach_on_exit_and_on_error():
    holder = _Holder(_layer())
    with pytest.raises(RuntimeError, match="mid-pass"), observed_hessians(holder, BF16, GptqSettings("mxfp4")):
        assert holder.mlp._expert_input_observer is not None
        assert len(holder.feed_forward.gate_proj._forward_pre_hooks) == 1
        raise RuntimeError("mid-pass")
    assert holder.mlp._expert_input_observer is None
    assert (
        not holder.feed_forward.gate_proj._forward_pre_hooks and not holder.feed_forward.down_proj._forward_pre_hooks
    )


def test_an_expert_on_several_ranks_is_refused(monkeypatch):
    """At expert_parallel_size 1 on two ranks each expert sees half its tokens on each."""
    monkeypatch.setattr(lowp_gptq, "get_global_world_size", lambda: 2)
    holder = _Holder(_layer(world_size=2, ep_size=1))
    with (
        pytest.raises(ValueError, match="expert_parallel_size 1 on 2 ranks"),
        observed_hessians(holder, BF16, GptqSettings("nvfp4")),
    ):
        pass
    assert holder.mlp._expert_input_observer is None


def test_hessians_past_the_budget_are_refused_before_the_forward():
    holder = _Holder(_layer())
    with (
        pytest.raises(ValueError, match="past calibration_gptq_budget_gib=1e-06"),
        observed_hessians(holder, BF16, GptqSettings("nvfp4", budget_gib=1e-6)),
    ):
        pass
    assert holder.mlp._expert_input_observer is None


def test_a_scope_with_nothing_to_round_is_refused():
    holder = _Holder(_layer())
    del holder.feed_forward
    with (
        pytest.raises(ValueError, match="found no weight in the lowp_\\* scope"),
        observed_hessians(holder, LowpSpec(precision="bf16", apply_moe_experts=False), GptqSettings("nvfp4")),
    ):
        pass


@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
def test_one_rank_writes_the_codes_gptq_rounds(tmp_path, fmt):
    """Each written site holds GPTQ's codes for the experts that received ``min_tokens``, gate's rows then up's for a
    GLU, and an expert that received fewer is left out and counted."""
    holder = _Holder(_layer())
    with observed_hessians(holder, BF16, GptqSettings(fmt, min_tokens=2)) as roster:
        _forward(holder, _tokens(_hidden(holder.mlp)))
    glu = roster.groups[0]
    rounded = [expert for expert, count in enumerate(RECEIVED) if count >= 2]
    index = torch.tensor(rounded)
    want = gptq_round(
        glu.weights().index_select(0, index).to(torch.bfloat16).float(),
        glu.hessian.hessians.index_select(0, index),
        fmt,
        glu.partitions,
    )
    record = round_and_write(roster, GptqSettings(fmt, min_tokens=2), torch.bfloat16, str(tmp_path), "g" * 32)
    saved = load_file(tmp_path / record["files"][0])
    half = glu.partitions[0]
    packed = (want.codes[..., 0::2] | (want.codes[..., 1::2] << 4)).to(torch.uint8)
    assert saved["mlp.gate_proj.experts"].tolist() == rounded
    assert torch.equal(saved["mlp.gate_proj.weight_packed"], packed[:, :half])
    assert torch.equal(saved["mlp.up_proj.weight_packed"], packed[:, half:])
    assert torch.equal(saved["mlp.up_proj.weight_scale"].view(torch.uint8), want.scales[:, half:].view(torch.uint8))
    assert ("mlp.up_proj.weight_global_scale" in saved) == (fmt == "nvfp4")
    assert record["sites"]["mlp.gate_proj"] == {
        "kind": EXPERTS_SITE,
        "groups": EXPERTS,
        "rows": half,
        "columns": glu.hessian.columns,
        "partitions": [half],
        "rounded": len(rounded),
        "starved": EXPERTS - len(rounded),
    }
    assert record["sites"]["feed_forward.down_proj"]["kind"] == DENSE_SITE
    assert record["starved_expert_layers"] == EXPERTS - len(rounded) and record["expert_layers"] == EXPERTS
    assert record["clips"] >= 0 and record["elements"] > 0 and record["format"] == fmt
    assert all(group.hessian.hessians is None for group in roster.groups), "each Hessian is freed once rounded"


class _StubTrainer:
    """What ``run_lowp_calibration`` reads off an SFT trainer, its evaluation running the holder over fixed tokens."""

    def __init__(self, lowp: LowpSpec):
        self.parallelism_config = SimpleNamespace(lowp=lowp, data_parallel_size=1, mode_string=None)
        self.args = SimpleNamespace(per_device_eval_batch_size=1, max_length=64, bf16=True)
        self.train_dataset = Dataset.from_dict({"input_ids": [[i, i + 1, i + 2] for i in range(8)]})
        self.model = _Holder(_layer())
        self.evaluated = 0

    def get_eval_dataloader(self, dataset):
        return [dataset[i : i + 1] for i in range(len(dataset))]

    def evaluate(self, eval_dataset):
        self.evaluated += 1
        _forward(self.model, _tokens(_hidden(self.model.mlp)))
        return {"eval_loss": 2.0}


def _pass(trainer, output_dir, gptq: GptqSettings) -> dict:
    labels = {
        "train_on_completions_only": False,
        "train_on_last_assistant_only": False,
        "assistant_message_template": None,
    }
    return run_lowp_calibration(
        trainer, rows=4, seed=0, output_dir=str(output_dir), model_source="ckpt", labels=labels, gptq=gptq
    )


def test_the_pass_writes_codes_an_export_reads_back(tmp_path):
    trainer = _StubTrainer(BF16)
    _pass(trainer, tmp_path, GptqSettings("nvfp4", min_tokens=2))
    manifest = json.loads((tmp_path / CALIBRATION_MANIFEST_FILE).read_text())
    assert manifest["lowp_precision"] == "bf16" and "sites" not in manifest
    assert manifest["gptq"]["compute_dtype"] == "bfloat16" and manifest["gptq"]["forward_seconds"] >= 0
    modules = [f"feed_forward.{proj}" for proj in ("gate_proj", "up_proj", "down_proj")] + [
        f"mlp.experts.{expert}.{proj}" for expert in range(EXPERTS) for proj in ("gate_proj", "up_proj", "down_proj")
    ]
    scope = {name: manifest["scope"][name] for name in manifest["scope"]}
    weights = read_gptq_weights(str(tmp_path), modules, fmt="nvfp4", scope=scope, compute_dtype=torch.bfloat16)
    starved = {
        f"mlp.experts.{e}.{proj}"
        for e, count in enumerate(RECEIVED)
        if count < 2
        for proj in ("gate_proj", "up_proj", "down_proj")
    }
    assert weights.starved == starved and set(weights.entries) == set(modules) - starved
    gate = trainer.model.mlp.gate_proj[0].T
    weights.verify("mlp.experts.0.gate_proj", gate)
    assert weights.tensor("mlp.experts.0.gate_proj").data.shape == (gate.shape[0], gate.shape[1] // 2)
    with pytest.raises(ValueError, match="its sha256 differs"):
        weights.verify("mlp.experts.0.gate_proj", -gate)


def _reject(fmt: str | None = "nvfp4", **given) -> None:
    """The refusal ahead of the load, over a default SFT config with ``given`` set."""
    settings = GptqSettings(fmt) if fmt is not None else None
    keys = {"mtp_loss_weight": 0.0, "lowp_precision": "bf16", "moe_backend": "deepep", **given}
    script_args = SimpleNamespace(mtp_loss_weight=keys.pop("mtp_loss_weight"))
    reject_unsupported_gptq(settings, script_args, SimpleNamespace(**keys))


@pytest.mark.parametrize(
    ("given", "message"),
    (
        ({"lowp_precision": "mxfp4"}, "takes the Hessians of the bf16 forward"),
        ({"lowp_precision": "fp4"}, "takes the Hessians of the bf16 forward"),
        ({"moe_backend": "mok"}, "MoK's own kernels, which no observer sees"),
        ({"mtp_loss_weight": 0.1}, r"mtp_loss_weight=0\.1 builds the MTP head"),
    ),
)
def test_a_pass_gptq_cannot_round_is_refused_before_the_load(given, message):
    with pytest.raises(ValueError, match=message):
        _reject(**given)
    _reject(None, **given)


def test_the_script_refuses_an_mtp_head_before_the_load(monkeypatch):
    """``mtp_loss_weight`` is an SFT script key, so the script hands that config to the refusal, ahead of the model."""
    parsed = (
        calibrate_lowp.CalibrationArguments(calibration_gptq_format="nvfp4"),
        SFTScriptArguments(dataset="rows", mtp_loss_weight=0.1),
        SimpleNamespace(),
        SimpleNamespace(),
        SimpleNamespace(lowp_precision="bf16", moe_backend="deepep"),
    )
    monkeypatch.setattr(calibrate_lowp, "parse_script_args", lambda *classes: parsed)
    monkeypatch.setattr(calibrate_lowp, "reject_unsupported_calibration", lambda *args, **kwargs: None)
    monkeypatch.setattr(calibrate_lowp, "build_trainer", lambda *args: pytest.fail("the model loaded"))
    with pytest.raises(ValueError, match="builds the MTP head"):
        calibrate_lowp.main()


def test_nodes_writing_to_their_own_filesystems_are_refused(monkeypatch):
    """Each rank writes its codes into output_dir, so rank 0's would miss the other nodes' on a filesystem of its own."""
    monkeypatch.setattr(lowp_gptq, "get_num_nodes", lambda: 2)
    monkeypatch.setattr(lowp_gptq, "is_output_shared_filesystem", lambda: False)
    with pytest.raises(ValueError, match="filesystems of their own"):
        _reject()
    monkeypatch.setattr(lowp_gptq, "is_output_shared_filesystem", lambda: True)
    _reject()
    # One node writes every rank's file to its own filesystem, which is the output.
    monkeypatch.setattr(lowp_gptq, "get_num_nodes", lambda: 1)
    monkeypatch.setattr(lowp_gptq, "is_output_shared_filesystem", lambda: False)
    _reject()


def test_a_pass_no_token_reached_is_stopped_before_rounding(tmp_path):
    """A forward that never reaches the grouped projections (MoK's kernels, say) leaves every Hessian empty; the pass
    stops rather than write an export of round-to-nearest experts under a GPTQ rounding."""
    holder = _Holder(_layer())
    with observed_hessians(holder, BF16, GptqSettings("nvfp4")) as roster:
        pass
    with pytest.raises(RuntimeError, match="No calibration token reached"):
        round_and_write(roster, GptqSettings("nvfp4"), torch.bfloat16, str(tmp_path), "g" * 32)
    assert not (tmp_path / "lowp_gptq").exists()


def _two_rank_worker(rank: int, out_dir: str) -> None:
    """Three dense groups, the same weights on both ranks and a Hessian of each rank's own rows."""
    torch.manual_seed(0)
    weights = [torch.randn(1, 64, 128).bfloat16() for _ in range(3)]
    torch.manual_seed(10 + rank)
    groups = []
    for index, weight in enumerate(weights):
        rows = torch.randn(256, 128) @ (torch.eye(128) + 0.3 * torch.randn(128, 128))
        accumulator = HessianAccumulator(1, 128)
        accumulator.hessians, accumulator.tokens = (rows.T @ rows)[None], torch.tensor([256])
        torch.save(accumulator.hessians, f"{out_dir}/h{rank}_{index}.pt")
        groups.append(
            _Group(
                DENSE_SITE,
                (_Output(f"d{index}.down_proj", slice(0, 64)),),
                (64,),
                lambda w=weight: w,
                accumulator,
                range(1),
                1,
            )
        )
    record = round_and_write(_Roster(groups=groups), GptqSettings("mxfp4"), torch.bfloat16, out_dir, "g" * 32)
    torch.save(record, f"{out_dir}/record{rank}.pt")


def test_two_ranks_round_each_dense_group_once_over_the_summed_hessian(tmp_path):
    """The dense Hessians are summed across the ranks, the ranks take the groups in turn, each writes the codes it
    rounded to its own file, and both return the same merged record."""
    run_gloo_ranks(_two_rank_worker, 2, str(tmp_path))
    records = [torch.load(tmp_path / f"record{rank}.pt") for rank in (0, 1)]
    assert records[0] == records[1]
    assert records[0]["files"] == [
        "lowp_gptq/rank-00000-of-00002.safetensors",
        "lowp_gptq/rank-00001-of-00002.safetensors",
    ]
    files = [load_file(tmp_path / relative) for relative in records[0]["files"]]
    torch.manual_seed(0)
    weights = [torch.randn(1, 64, 128).bfloat16() for _ in range(3)]
    for index, weight in enumerate(weights):
        owner = index % 2
        key = f"d{index}.down_proj.weight_packed"
        assert key in files[owner] and key not in files[1 - owner], index
        own, other = (torch.load(tmp_path / f"h{rank}_{index}.pt") for rank in (owner, 1 - owner))
        summed = gptq_round(weight.float(), own + other, "mxfp4").codes
        alone = gptq_round(weight.float(), own, "mxfp4").codes
        assert torch.equal(files[owner][key][0], (summed[..., 0::2] | (summed[..., 1::2] << 4))[0]), index
        assert not torch.equal(summed, alone), "one rank's Hessian alone rounds otherwise"


def _one_observed_expert_worker(rank: int, out_dir: str) -> None:
    """One EP layer of four experts over two ranks, two each, in which only expert 0, on rank 0, received tokens."""
    torch.manual_seed(0)
    weights = torch.randn(4, 64, 128).bfloat16()
    accumulator = HessianAccumulator(2, 128)
    rows = torch.randn(256, 128)
    hessians = torch.zeros(2, 128, 128)
    tokens = torch.zeros(2, dtype=torch.int64)
    if rank == 0:
        hessians[0], tokens[0] = rows.T @ rows, 256
    accumulator.hessians, accumulator.tokens = hessians, tokens
    experts = range(2 * rank, 2 * rank + 2)
    group = _Group(
        EXPERTS_SITE,
        (_Output("mlp.down_proj", slice(0, 64)),),
        (64,),
        lambda: weights[experts.start : experts.stop],
        accumulator,
        experts,
        4,
        SimpleNamespace(),
    )
    record = round_and_write(_Roster(groups=[group]), GptqSettings("mxfp4"), torch.bfloat16, out_dir, "g" * 32)
    torch.save(record, f"{out_dir}/record{rank}.pt")


def test_an_expert_layer_one_rank_observed_goes_on_on_every_rank(tmp_path):
    """The observed check sums each group's tokens over the ranks: rank 1's experts received none, but its layer's did,
    so both ranks go on, where rank 1 alone would stop and leave rank 0 waiting in its next collective."""
    run_gloo_ranks(_one_observed_expert_worker, 2, str(tmp_path))
    records = [torch.load(tmp_path / f"record{rank}.pt") for rank in (0, 1)]
    assert records[0] == records[1]
    assert records[0]["sites"]["mlp.down_proj"]["rounded"] == 1
    assert records[0]["sites"]["mlp.down_proj"]["starved"] == 3


@pytest.mark.parametrize(
    ("given", "message"),
    (
        ({"calibration_gptq_format": "mxfp8"}, "calibration_gptq_format must be one of mxfp4, nvfp4"),
        ({"calibration_gptq_format": "nvfp4", "calibration_gptq_min_tokens": 0}, "at least 1"),
        ({"calibration_gptq_format": "nvfp4", "calibration_gptq_budget_gib": 0.0}, "must be positive"),
    ),
)
def test_the_gptq_arguments_are_validated(given, message):
    with pytest.raises(ValueError, match=message):
        calibrate_lowp.CalibrationArguments(**given)


def test_the_gptq_arguments_reach_the_pass():
    arguments = calibrate_lowp.CalibrationArguments(calibration_gptq_format="mxfp4", calibration_gptq_min_tokens=64)
    assert arguments.gptq_settings() == GptqSettings("mxfp4", 64, 24.0)
    assert calibrate_lowp.CalibrationArguments().gptq_settings() is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
