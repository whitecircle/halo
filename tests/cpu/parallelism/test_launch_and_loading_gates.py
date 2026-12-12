#!/usr/bin/env python
"""Load-time refusals in ``model_loading.parallel`` and loader default parity.
EP/CP/TP require torchrun, so the gates reject every ``accelerate launch`` distributed_type, DDP included."""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import inspect
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.distributed.tensor import DTensor
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
from transformers.models.bailing_hybrid.configuration_bailing_hybrid import BailingHybridConfig
from transformers.models.mixtral import MixtralConfig
from transformers.models.qwen3 import Qwen3Config
from transformers.models.qwen3_moe import Qwen3MoeConfig
from transformers.models.qwen3_vl import Qwen3VLConfig

from halo.configs.script_arguments import ModelLoadArguments
from halo.distributed.expert_parallel import mok
from halo.distributed.mesh import MeshDim
from halo.distributed.parallelism_config import ParallelismConfig
from halo.distributed.parallelism_rules import reject_custom_parallelism_under_accelerate
from halo.distributed.tensor_parallel.hf_plan import plan_shards_param
from halo.kernels.lowp.spec import LowpSpec
from halo.model_loading.dtype import resolve_load_dtype
from halo.model_loading.lazy_safetensors.meta_shell import instantiate_on_meta
from halo.model_loading.parallel import load_rules, whole_model
from halo.model_loading.parallel import loader as model_loading
from halo.model_loading.parallel import pp as pp_loading
from halo.model_loading.parallel import tp as tp_loading
from halo.model_loading.parallel.ep import load_ep_model_lazy
from halo.model_loading.parallel.frozen_models import load_frozen_auxiliary_model
from halo.model_loading.parallel.load_rules import reject_unsupported_model, reject_unsupported_run
from halo.model_loading.parallel.loader import load_distributed_model
from halo.model_loading.parallel.model_source import ModelSource
from halo.model_loading.parallel.pp import _load_stage_lazy
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.attention.selection import resolve_attn_implementation
from halo.models.moe.family_specs import GEMMA4, MoEFamilySpec, wraps_experts
from halo.trainers.construction.accelerator import accelerate_manages_ddp
from tests.common.distributed import apply_hf_tensor_parallelism, fake_process_group_mesh
from tests.common.models import TINY_MIXTRAL_CONFIG, TINY_QWEN3_MOE_CONFIG
from tests.common.parallelism import make_parallelism_config
from tests.common.quantized_checkpoints import (
    FINEGRAINED_FP8_CONFIG,
    finegrained_fp8,
    requantize_checkpoint,
    write_tiny_qwen3,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_SOURCE = ModelSource("org/x", None, "org/x")
_EP_AXES = {"ep2": {"ep_size": 2}, "etp2": {"expert_tp_size": 2}}

_MULTI_GPU_ENV = {"ACCELERATE_MIXED_PRECISION": "bf16"}
_FSDP_ENV = {"ACCELERATE_MIXED_PRECISION": "bf16", "ACCELERATE_USE_FSDP": "true"}
_ACCELERATE_VARS = ("ACCELERATE_MIXED_PRECISION", "ACCELERATE_USE_FSDP")
# The mesh the fixture shards on is the mesh the load runs on; a width the config does not declare models no rank's
# real load.
_TP_SIZE = 2


def _env(overrides: dict[str, str]) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _ACCELERATE_VARS}
    env.update(overrides)
    return env


def _pc(**kwargs) -> ParallelismConfig:
    return make_parallelism_config(world_size=2, gpus_per_node=2, **kwargs)


@pytest.mark.parametrize("launch_env", [_MULTI_GPU_ENV, _FSDP_ENV])
def test_loader_gate_rejects_ep_under_any_accelerate_launch(launch_env):
    with patch.dict(os.environ, _env(launch_env), clear=True):
        with pytest.raises(ValueError, match="torchrun"):
            reject_unsupported_run(_pc(ep_size=2), torch.bfloat16)


def test_loader_gate_passes_under_torchrun_and_for_plain_dp():
    with patch.dict(os.environ, _env({}), clear=True):
        reject_unsupported_run(_pc(ep_size=2), torch.bfloat16)
    with patch.dict(os.environ, _env(_MULTI_GPU_ENV), clear=True):
        reject_unsupported_run(_pc(), torch.bfloat16)


@pytest.mark.parametrize("launch_env", [_MULTI_GPU_ENV, _FSDP_ENV])
def test_trainer_gate_rejects_ep_under_any_accelerate_launch(launch_env):
    with patch.dict(os.environ, _env(launch_env), clear=True):
        with pytest.raises(ValueError, match="accelerate launch"):
            reject_custom_parallelism_under_accelerate(_pc(ep_size=2))


def test_trainer_gate_passes_under_torchrun():
    with patch.dict(os.environ, _env({}), clear=True):
        reject_custom_parallelism_under_accelerate(_pc(ep_size=2))


@pytest.mark.parametrize("launch_env", [_MULTI_GPU_ENV, _FSDP_ENV])
def test_the_grouped_gemm_wrappers_are_refused_under_any_accelerate_launch(launch_env):
    """Plain DP under accelerate would hand the wrapped experts to accelerate's DDP or FSDP, which they are not
    built for."""
    with patch.dict(os.environ, _env(launch_env), clear=True):
        with pytest.raises(ValueError, match=r"Grouped GEMM for MoE experts .* require 'torchrun'") as refusal:
            reject_unsupported_model(
                _pc(),
                Qwen3MoeConfig(**TINY_QWEN3_MOE_CONFIG),
                sinks_policy=SinksPolicy.NEUTRALIZED,
                wraps_experts=True,
            )
    assert "use_grouped_gemm: false" in str(refusal.value)


def test_the_grouped_gemm_wrappers_pass_under_torchrun_and_unwrapped_experts_under_accelerate():
    with patch.dict(os.environ, _env({}), clear=True):
        reject_unsupported_model(
            _pc(), Qwen3MoeConfig(**TINY_QWEN3_MOE_CONFIG), sinks_policy=SinksPolicy.NEUTRALIZED, wraps_experts=True
        )
    with patch.dict(os.environ, _env(_MULTI_GPU_ENV), clear=True):
        reject_unsupported_model(
            _pc(), Qwen3MoeConfig(**TINY_QWEN3_MOE_CONFIG), sinks_policy=SinksPolicy.NEUTRALIZED, wraps_experts=False
        )


def test_pure_etp_is_not_swept_up_by_the_fp32_refusal():
    """``has_ep_group`` is true at ``ep_size=1``, but that dispatcher short-circuits, so keying on it would
    over-refuse."""
    pc = _pc(ep_size=1, expert_tp_size=2)
    assert pc.has_ep_group, "premise: expert-TP folds into has_ep_group, which is why the guard cannot use it"
    with patch.dict(os.environ, _env({}), clear=True), pytest.raises(Exception) as excinfo:
        load_distributed_model("org/x", parallelism_config=pc, dtype=torch.float32, trust_remote_code=True)
    assert "fp32 training" not in str(excinfo.value)


def test_loader_allows_fp32_without_expert_parallelism():
    """DeepEP's dispatch buffer is built for 2-byte tokens; 4-byte ones trip a raw C++ assert at the first dispatch.
    The refusal keys on EP since the dense fp32 path works (measured 699 tok/s on qwen3-8b)."""
    with patch.dict(os.environ, _env({}), clear=True):
        with pytest.raises(ValueError, match="fp32 training"):
            load_distributed_model(
                "org/x", parallelism_config=_pc(ep_size=2), dtype=torch.float32, trust_remote_code=True
            )
        with pytest.raises(Exception) as excinfo:
            load_distributed_model("org/x", parallelism_config=_pc(), dtype=torch.float32, trust_remote_code=True)
        assert "fp32 training" not in str(excinfo.value)


class _FakeDeviceMesh:
    """``apply_fsdp2_for_tp`` reads the stamped mesh's ``mesh_dim_names`` and indexes it, so a bare string would be
    a mesh no code path consumes."""

    mesh_dim_names = (MeshDim.DP, MeshDim.TP)

    def __getitem__(self, dim_name):
        return f"{dim_name}-submesh"


_DP_TP_MESH = _FakeDeviceMesh()


@contextlib.contextmanager
def _load_collaborators(model):
    """``joined_node_load`` is stubbed to a region the weight load must not run inside: the load is never
    rank-serialized, the restore after it may be."""
    throttled = []

    @contextlib.contextmanager
    def _throttle(*_args, **_kwargs):
        throttled.append(True)
        yield
        throttled.pop()

    def _load(*_args, **_kwargs):
        assert not throttled, "load_tp_model must not rank-serialize its load"
        return model

    with (
        patch.object(tp_loading, "build_dp_tp_mesh", return_value=_DP_TP_MESH),
        patch.object(tp_loading, "tp_submesh", return_value="tp-mesh"),
        patch.object(tp_loading, "joined_node_load", _throttle),
        patch.object(tp_loading, "from_pretrained_verified", _load),
        patch("halo.distributed.tensor_parallel.hf_plan.retarget_hf_replicated_grad_hooks", lambda _model: None),
    ):
        yield


def test_tp_load_never_rank_serializes_its_load(tp_materialized_model):
    """``tie_weights`` compares tied DTensors with a mesh-wide collective, so a throttle deadlocks a tied model
    until the store timeout."""
    with _load_collaborators(tp_materialized_model):
        tp_loading.load_tp_model(
            _SOURCE,
            _pc(tp_size=_TP_SIZE),
            AutoModelForCausalLM,
            {"config": tp_materialized_model.config},
            preserve_checkpoint_precision=False,
        )


def test_the_tp_fp32_master_restore_is_node_batched(tp_materialized_model):
    """The restore stages each full FP32 tensor in host memory and runs no collective, so unlike the load it is
    batched per node."""
    events = []

    @contextlib.contextmanager
    def throttle(what, max_concurrent):
        events.append(("batched", max_concurrent))
        yield
        events.append("released")

    with (
        _load_collaborators(tp_materialized_model),
        patch.object(tp_loading, "joined_node_load", throttle),
        patch.object(tp_loading, "restore_fp32_master_parameters", lambda *a, **k: events.append("restore")),
    ):
        tp_loading.load_tp_model(
            _SOURCE,
            _pc(tp_size=_TP_SIZE, max_concurrent_loading=1),
            AutoModelForCausalLM,
            {"config": tp_materialized_model.config},
            preserve_checkpoint_precision=False,
        )
    assert events == [("batched", 1), "restore", "released"], events


@pytest.fixture
def sharding_model():
    """Function-scoped because :func:`tp_materialized_model` shards it in place."""
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    return AutoModelForCausalLM.from_config(config)


@pytest.fixture
def tp_materialized_model(sharding_model):
    """The post-load guard reads the parameters, so an unsharded stand-in would be the materialization regression it
    exists for. Sharded by transformers' own ``apply_tensor_parallelism`` over a fake process group, which slices
    locally with no collective."""
    with fake_process_group_mesh(rank=0, world_size=_TP_SIZE) as mesh:
        yield apply_hf_tensor_parallelism(sharding_model, mesh)


@pytest.fixture(scope="module")
def planless_model():
    """Qwen3-VL's plan names only the vocabulary ends: the wrapper's head entry and, since transformers 5.24, the text
    backbone's ``embed_tokens``. ``tp_plan="auto"`` shards no decoder layer and transformers only warns."""
    config = Qwen3VLConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 64,
        },
        vision_config={"hidden_size": 32, "intermediate_size": 64, "depth": 2, "num_heads": 4, "out_hidden_size": 32},
    )
    return AutoModelForImageTextToText.from_config(config)


def test_the_plan_is_what_separates_a_sharding_architecture_from_a_planless_one(sharding_model, planless_model):
    """If the two collapsed to one answer, the guard could not tell a working TP run from a wasted one."""
    sharded = [
        name for name, _ in sharding_model.named_parameters() if plan_shards_param(name, sharding_model._tp_plan)
    ]
    assert sharded, "premise: qwen3 ships a base_model_tp_plan covering q/k/v/o and the MLP"
    assert any("q_proj" in name for name in sharded) and any("down_proj" in name for name in sharded)

    vocab_ends = {id(planless_model.get_output_embeddings().weight), id(planless_model.get_input_embeddings().weight)}
    assert not [
        name
        for name, param in planless_model.named_parameters()
        if id(param) not in vocab_ends and plan_shards_param(name, planless_model._tp_plan or {})
    ], "premise: qwen3-vl's plan shards no decoder layer"


def test_tp_load_refuses_an_architecture_whose_plan_shards_nothing(planless_model):
    """Silent otherwise: ``tp_size`` identical replicas at ``1/tp_size`` throughput."""
    with _load_collaborators(planless_model), pytest.raises(ValueError, match="sharded ZERO parameters"):
        tp_loading.load_tp_model(
            _SOURCE,
            _pc(tp_size=_TP_SIZE),
            AutoModelForImageTextToText,
            {"config": planless_model.config},
            preserve_checkpoint_precision=False,
        )


def test_tp_load_accepts_an_architecture_that_does_shard(tp_materialized_model):
    """What transformers stamps on a distributed model is cleared: the toolkit owns the DP wrap, loss scaling and
    checkpoints."""
    tp_materialized_model._is_distributed_loading_by_transformers = True
    tp_materialized_model._tp_size = _TP_SIZE
    with _load_collaborators(tp_materialized_model):
        model = tp_loading.load_tp_model(
            _SOURCE,
            _pc(tp_size=_TP_SIZE),
            AutoModelForCausalLM,
            {"config": tp_materialized_model.config},
            preserve_checkpoint_precision=False,
        )
    assert model is tp_materialized_model
    assert model._device_mesh is _DP_TP_MESH
    assert not model.is_distributed_loading_by_transformers and model.tp_size is None


def test_tp_load_refuses_a_plainly_materialized_load(sharding_model):
    """Every rank would hold a bare slice the trainer averages against its peers' disjoint slices, and a plain
    tensor looks like a genuine replica."""
    assert not any(isinstance(param, DTensor) for param in sharding_model.parameters()), (
        "premise: this fixture is the un-materialized load"
    )
    with _load_collaborators(sharding_model), pytest.raises(ValueError, match="materialized as plain"):
        tp_loading.load_tp_model(
            _SOURCE,
            _pc(tp_size=_TP_SIZE),
            AutoModelForCausalLM,
            {"config": sharding_model.config},
            preserve_checkpoint_precision=False,
        )


def test_tp_load_is_inert_at_tp_size_one(planless_model):
    """Refusing at ``tp_size=1`` would ban the model outright."""
    with _load_collaborators(planless_model):
        loaded = tp_loading.load_tp_model(
            _SOURCE,
            _pc(),
            AutoModelForImageTextToText,
            {"config": planless_model.config},
            preserve_checkpoint_precision=False,
        )
    assert loaded is planless_model


class _ModelConfig:
    """A ``model_type``, plus the composite layout where the family's lives on the text sub-config."""

    def __init__(self, model_type: str, text: _ModelConfig | None = None):
        self.model_type = model_type
        self._text = text

    def get_text_config(self):
        return self._text


def _reject_unsupported_model(pc: ParallelismConfig, model_config) -> None:
    reject_unsupported_model(pc, model_config, sinks_policy=SinksPolicy.NEUTRALIZED, wraps_experts=False)


@pytest.mark.parametrize("model_type", ["gemma4", "gemma4_text"])
def test_fp32_non_ep_params_is_refused_for_a_family_that_declares_it_unsupported(model_type):
    """The alternative is DeepEP's raw C++ assert at the first dispatch, after the whole multi-GPU load."""
    with pytest.raises(ValueError, match="fp32_non_ep_params") as excinfo:
        _reject_unsupported_model(_pc(ep_size=2, fp32_non_ep_params=True), _ModelConfig(model_type))
    assert model_type in str(excinfo.value), "the refusal must name the model_type that triggered it"


def test_the_text_tower_is_consulted_for_a_composite_config():
    """Reading only the wrapper's ``model_type`` would let the refused family through under any VLM checkpoint."""
    composite = _ModelConfig("some_multimodal_wrapper", text=_ModelConfig("gemma4_text"))
    with pytest.raises(ValueError, match="gemma4_text"):
        _reject_unsupported_model(_pc(ep_size=2, fp32_non_ep_params=True), composite)


@pytest.mark.parametrize("model_type", ["qwen3_moe", "qwen3"])
def test_families_that_support_the_upcast_and_dense_models_are_left_alone(model_type):
    """A guard that refused either would ban a validated production shape."""
    _reject_unsupported_model(_pc(ep_size=2, fp32_non_ep_params=True), _ModelConfig(model_type))


@pytest.mark.parametrize("pc_kwargs", [{"ep_size": 1}, {"ep_size": 2, "fp32_non_ep_params": False}])
def test_the_refusal_needs_both_conjuncts(pc_kwargs):
    """No experts distributed means no DeepEP dispatch to break, and without the knob nothing to refuse."""
    kwargs = {"fp32_non_ep_params": True, **pc_kwargs}
    _reject_unsupported_model(_pc(**kwargs), _ModelConfig("gemma4"))


def test_the_class_declaration_is_what_drives_the_refusal(monkeypatch):
    """Anti-vacuity: flip the declaration on the family spec and the same call must pass."""
    assert MoEFamilySpec(model_types=()).supports_fp32_non_ep_params is True, "the default must be permissive"
    with pytest.raises(ValueError):
        _reject_unsupported_model(_pc(ep_size=2, fp32_non_ep_params=True), _ModelConfig("gemma4"))

    permissive = dataclasses.replace(GEMMA4, supports_fp32_non_ep_params=True)
    monkeypatch.setattr(load_rules, "find_moe_family_spec_for_config", lambda _config: permissive)
    _reject_unsupported_model(_pc(ep_size=2, fp32_non_ep_params=True), _ModelConfig("gemma4"))


def _load_refused_before_the_process_groups(config, pc: ParallelismConfig, match: str) -> None:
    def groups_built(_self):
        raise AssertionError("pc.ep_config() built the process groups before the refusal")

    with (
        patch.dict(os.environ, _env({}), clear=True),
        patch.object(
            model_loading, "resolve_model_source", lambda path, revision, **kwargs: ModelSource(path, revision, path)
        ),
        patch.object(model_loading, "resolve_build_config", lambda *a, **k: config),
        patch.object(ParallelismConfig, "ep_config", groups_built),
        pytest.raises(ValueError, match=match),
    ):
        load_distributed_model("org/x", parallelism_config=pc, trust_remote_code=False)


@pytest.mark.parametrize("axes", _EP_AXES.values(), ids=_EP_AXES)
def test_an_ep_group_on_a_moe_with_no_family_is_refused_before_the_process_groups(axes):
    _load_refused_before_the_process_groups(MixtralConfig(**TINY_MIXTRAL_CONFIG), _pc(**axes), "no Halo family spec")


@pytest.mark.parametrize("axes", _EP_AXES.values(), ids=_EP_AXES)
def test_an_ep_group_on_a_dense_model_is_refused_before_the_process_groups(axes):
    _load_refused_before_the_process_groups(Qwen3Config(), _pc(**axes), "dense model")


def test_a_quantization_no_load_decodes_is_refused_before_the_process_groups():
    """The lazy EP loader hands a fine-grained FP8 release to the whole-model load, which every rank reads first."""
    config = Qwen3MoeConfig(**TINY_QWEN3_MOE_CONFIG)
    config.quantization_config = {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]}
    _load_refused_before_the_process_groups(
        config, _pc(ep_size=2), 'fine-grained FP8 unless its quantization_config sets "dequantize": true'
    )


def _ling3_config(module: str) -> BailingHybridConfig:
    """Transformers' config class, or the same fields under a remote-code module's name."""
    cls = type(BailingHybridConfig.__name__, (BailingHybridConfig,), {"__module__": module})
    return cls(num_experts=4)


def test_an_ep_group_on_the_native_ling3_class_names_the_remote_file():
    """Without this, it loads, claims no block and tells the user to add an EP layer for a family that has one."""
    config = _ling3_config(BailingHybridConfig.__module__)
    _load_refused_before_the_process_groups(config, _pc(ep_size=2), "modeling file")


def test_only_the_native_class_at_an_ep_group_is_refused():
    """Ep1 keeps the stock block, and the remote spelling is the class the EP layer claims."""
    native = _ling3_config(BailingHybridConfig.__module__)
    load_rules.reject_ep_without_family(_pc(), native, wraps_experts=True)
    load_rules.reject_ep_without_family(_pc(ep_size=2), _ling3_config("transformers_modules.x"), wraps_experts=True)


@pytest.mark.parametrize("family", TINY_MOE_FAMILIES)
def test_every_tiny_family_passes_the_ep_family_gate(family):
    """A roster family with an EP layer must not be refused for wanting one."""
    config = tiny_family_model(TINY_MOE_FAMILIES[family]).config
    wraps = wraps_experts(config, ep_layers_requested=True)
    assert wraps
    load_rules.reject_ep_without_family(_pc(ep_size=2), config, wraps_experts=wraps)


def test_the_family_gate_is_wired_into_the_loader_right_after_the_config_read():
    """Everything but the download and config read is real, so a dropped call site fails here."""
    config = _ModelConfig("gemma4")
    with (
        patch.dict(os.environ, _env({}), clear=True),
        patch.object(
            model_loading, "resolve_model_source", lambda path, revision, **kwargs: ModelSource(path, revision, path)
        ),
        patch.object(model_loading, "resolve_build_config", lambda *a, **k: config),
        pytest.raises(ValueError, match="fp32_non_ep_params"),
    ):
        load_distributed_model(
            "org/x", parallelism_config=_pc(ep_size=2, fp32_non_ep_params=True), trust_remote_code=True
        )


_FP8 = LowpSpec(precision="fp8")
_QUANTIZED = SimpleNamespace(load_in_4bit=True)
_MOE_CONFIG = Qwen3MoeConfig(**TINY_QWEN3_MOE_CONFIG)
_LOAD_REFUSALS = {
    "qlora_under_ep": ({"ep_size": 2}, {"quantization_config": _QUANTIZED}, ValueError, "Quantized loading"),
    "qlora_under_tp": ({"tp_size": 2}, {"quantization_config": _QUANTIZED}, ValueError, "Quantized loading"),
    "scratch_with_qlora": (
        {},
        {"init_from_scratch": True, "quantization_config": _QUANTIZED},
        ValueError,
        "incompatible with quantization",
    ),
    "lowp_with_qlora": ({"lowp": _FP8}, {"quantization_config": _QUANTIZED}, ValueError, "quantization_config"),
    "lowp_under_fp16": ({"lowp": _FP8}, {"dtype": torch.float16}, ValueError, "dtype=float16"),
}


def _reached(stage: str):
    def fail(*args, **kwargs):
        raise AssertionError(f"{stage} ran before the load refusal")

    return fail


@pytest.mark.parametrize(
    ("pc_fields", "load_kwargs", "error", "fragment"), _LOAD_REFUSALS.values(), ids=_LOAD_REFUSALS
)
def test_every_load_refusal_fires_before_attention_the_tokenizer_and_the_weight_read(
    pc_fields, load_kwargs, error, fragment
):
    """An invalid run costs a config read: no attention resolution, tokenizer download, process groups or full load."""
    config = Qwen3Config(
        num_hidden_layers=1, hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2
    )
    with (
        patch.dict(os.environ, _env({}), clear=True),
        patch.object(
            model_loading, "resolve_model_source", lambda path, revision, **kwargs: ModelSource(path, revision, path)
        ),
        patch.object(model_loading, "resolve_build_config", lambda *a, **k: config),
        patch.object(model_loading, "_resolve_run_attention", _reached("the attention resolution")),
        patch.object(model_loading, "AutoTokenizer", SimpleNamespace(from_pretrained=_reached("the tokenizer load"))),
        patch.object(model_loading, "_dispatch_model_loading", _reached("the weight read")),
        pytest.raises(error, match=fragment),
    ):
        load_distributed_model("org/x", parallelism_config=_pc(**pc_fields), trust_remote_code=True, **load_kwargs)


def test_qlora_passes_plain_data_parallelism_and_is_refused_under_the_expert_wrappers():
    load_rules.reject_unsupported_load(
        _pc(),
        _MOE_CONFIG,
        torch.bfloat16,
        quantization_config=_QUANTIZED,
        init_from_scratch=False,
        wraps_experts=False,
    )
    with pytest.raises(ValueError, match="grouped-GEMM MoE loaders"):
        load_rules.reject_unsupported_load(
            _pc(),
            _MOE_CONFIG,
            torch.bfloat16,
            quantization_config=_QUANTIZED,
            init_from_scratch=False,
            wraps_experts=True,
        )


def _resolve_run_flag(config, pc, *, quantization_config=None) -> bool:
    """``wraps_experts`` as the run config resolves it, every refusal off ``config.json`` raised on the way."""
    assert pc.needs_ep_layers, "premise: the run asks for EP layers"
    with (
        patch.object(
            model_loading, "resolve_model_source", lambda path, revision, **kwargs: ModelSource(path, revision, path)
        ),
        patch.object(AutoConfig, "from_pretrained", lambda *a, **k: config),
    ):
        *_, wraps_experts = model_loading._resolve_run_config(
            "org/x",
            None,
            pc,
            torch.bfloat16,
            trust_remote_code=False,
            model_config_overrides=None,
            sinks_policy=SinksPolicy.NEUTRALIZED,
            quantization_config=quantization_config,
            init_from_scratch=False,
            model_class=None,
            text_only_model=False,
        )
    return wraps_experts


@pytest.mark.parametrize("quantization_config", [None, _QUANTIZED], ids=["full", "qlora"])
@pytest.mark.parametrize(
    "launch_env", [{}, _MULTI_GPU_ENV, _FSDP_ENV], ids=["torchrun", "accelerate", "accelerate-fsdp"]
)
def test_a_moe_with_no_ep_layer_takes_either_launcher_and_qlora(launch_env, quantization_config):
    """Its family has no EP layer to swap in, so the refusals of the expert wrappers do not apply to it."""
    with patch.dict(os.environ, _env(launch_env), clear=True):
        assert not _resolve_run_flag(
            MixtralConfig(**TINY_MIXTRAL_CONFIG), _pc(use_grouped_gemm=True), quantization_config=quantization_config
        )


@pytest.mark.parametrize(
    ("launch_env", "quantization_config", "refusal"),
    [
        (_MULTI_GPU_ENV, None, r"Grouped GEMM for MoE experts .* require 'torchrun'"),
        (_FSDP_ENV, None, r"Grouped GEMM for MoE experts .* require 'torchrun'"),
        ({}, _QUANTIZED, "grouped-GEMM MoE loaders"),
    ],
    ids=["accelerate", "accelerate-fsdp", "qlora"],
)
def test_a_moe_with_an_ep_layer_is_refused_qlora_and_accelerate_through_the_same_path(
    launch_env, quantization_config, refusal
):
    config = Qwen3MoeConfig(**TINY_QWEN3_MOE_CONFIG)
    with patch.dict(os.environ, _env({}), clear=True):
        assert _resolve_run_flag(config, _pc(use_grouped_gemm=True))
    with patch.dict(os.environ, _env(launch_env), clear=True):
        with pytest.raises(ValueError, match=refusal):
            _resolve_run_flag(config, _pc(use_grouped_gemm=True), quantization_config=quantization_config)


def test_the_run_config_refuses_a_mok_launch_with_no_process_group(monkeypatch):
    """The MoK refusals are the loader's own call, so the run config has to reach them before the load."""
    monkeypatch.setattr(mok, "_mok", object)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pc = make_parallelism_config(
        world_size=4, gpus_per_node=4, ep_size=4, moe_backend="mok", ep_rows_per_device=1, ep_declared_max_length=512
    )
    with patch.dict(os.environ, _env({}), clear=True), pytest.raises(ValueError, match="plain python launch"):
        _resolve_run_flag(Qwen3MoeConfig(**TINY_QWEN3_MOE_CONFIG), pc)


@pytest.mark.parametrize("wraps_experts", [True, False])
def test_a_pp_stage_takes_an_ep_config_only_where_ep_layers_wrap(wraps_experts):
    """The stage load is the one rung whose EP layers hang off the config; the load gate has refused an EP group on any
    other model by here."""
    pc = make_parallelism_config(world_size=4, gpus_per_node=2, pp_size=2, ep_size=2)
    stage_kwargs = {}

    def _stage(*args, **kwargs):
        stage_kwargs.update(kwargs)

    with (
        patch.object(pp_loading, "agree_lazy_load", lambda *a, **k: True),
        patch.object(pp_loading, "timed_global_load", lambda _mode, _method, load: load()),
        patch.object(pp_loading, "_load_stage_lazy", _stage),
        patch.object(ParallelismConfig, "ep_config", lambda self: "ep-config"),
    ):
        pp_loading.load_pp_stage_model(
            _SOURCE,
            pc,
            AutoModelForCausalLM,
            {},
            preserve_checkpoint_precision=False,
            wraps_experts=wraps_experts,
        )
    assert stage_kwargs["ep_config"] == ("ep-config" if wraps_experts else None)


@pytest.mark.parametrize(
    ("config", "match"),
    [(MixtralConfig(**TINY_MIXTRAL_CONFIG), "no Halo family spec"), (Qwen3Config(), "dense model")],
    ids=["moe-with-no-ep-layer", "dense"],
)
def test_a_pp_load_refuses_an_ep_group_no_ep_layer_wraps_before_the_process_groups(config, match):
    """Before the groups and the load; the trainer's every-stage MoE check answers only after both."""
    pc = make_parallelism_config(world_size=4, gpus_per_node=2, pp_size=2, ep_size=2)
    _load_refused_before_the_process_groups(config, pc, match)


@pytest.mark.parametrize(
    "pc",
    [
        _pc(),
        _pc(ep_size=2),
        _pc(cp_size=2),
        _pc(tp_size=2),
        make_parallelism_config(world_size=4, gpus_per_node=2, pp_size=2),
        make_parallelism_config(world_size=4, gpus_per_node=2, pp_size=2, ep_size=2),
        make_parallelism_config(world_size=4, gpus_per_node=4, ep_size=2, expert_tp_size=2),
    ],
    ids=["dp", "ep2", "cp2", "tp2", "pp2", "pp2_ep2", "ep2_etp2"],
)
@pytest.mark.parametrize(
    ("config", "wraps_experts"), [(_MOE_CONFIG, True), (Qwen3Config(), False)], ids=["moe", "dense"]
)
def test_a_from_scratch_build_passes_every_layout(pc, config, wraps_experts):
    """Issue #146: every layout draws. The sharded loaders (lazy EP, ETP, a PP stage) draw only their part, and dense
    TP shards the whole draw, so no axis is refused."""
    load_rules.reject_unsupported_load(
        pc, config, torch.bfloat16, quantization_config=None, init_from_scratch=True, wraps_experts=wraps_experts
    )


def test_a_from_scratch_build_over_frozen_quantized_experts_is_refused():
    """The random-init route builds bf16 experts and never reaches the lazy loader that installs the packed banks, so
    an Inkling 2 run, whose family passes the frozen-experts check, would train adapters over random experts."""
    pc = _pc(ep_size=2, frozen_quantized_experts=True)
    with pytest.raises(ValueError, match="incompatible with frozen_quantized_experts"):
        load_rules.reject_unsupported_load(
            pc, _MOE_CONFIG, torch.bfloat16, quantization_config=None, init_from_scratch=True, wraps_experts=True
        )
    load_rules.reject_unsupported_load(
        pc, _MOE_CONFIG, torch.bfloat16, quantization_config=None, init_from_scratch=False, wraps_experts=True
    )


def test_scratch_and_lowp_pass_where_each_is_supported():
    """Anti-vacuity: both are production shapes. Low precision on a MoE's experts runs inside its EP layers."""
    load_rules.reject_unsupported_load(
        _pc(), _MOE_CONFIG, torch.bfloat16, quantization_config=None, init_from_scratch=True, wraps_experts=True
    )
    load_rules.reject_unsupported_load(
        _pc(lowp=_FP8),
        _MOE_CONFIG,
        torch.bfloat16,
        quantization_config=None,
        init_from_scratch=False,
        wraps_experts=True,
    )


def test_accelerate_manages_ddp_semantics():
    config = SimpleNamespace(has_custom_parallelism=False)
    with patch.dict(os.environ, _env(_MULTI_GPU_ENV), clear=True):
        assert accelerate_manages_ddp(config) is True
    with patch.dict(os.environ, _env(_FSDP_ENV), clear=True):
        assert accelerate_manages_ddp(config) is False
    with patch.dict(os.environ, _env({}), clear=True):
        assert accelerate_manages_ddp(config) is False


def test_the_run_dtype_reaches_transformers_under_its_own_key(tp_materialized_model):
    """``from_pretrained`` folds the deprecated ``torch_dtype`` alias, so a re-spelled key would look correct while
    depending on it."""
    common = {"config": tp_materialized_model.config, "dtype": torch.bfloat16, "trust_remote_code": True}
    with (
        _load_collaborators(tp_materialized_model),
        patch.object(tp_loading, "from_pretrained_verified", return_value=tp_materialized_model) as loader,
    ):
        tp_loading.load_tp_model(
            _SOURCE, _pc(tp_size=_TP_SIZE), AutoModelForCausalLM, common, preserve_checkpoint_precision=False
        )

    passed = loader.call_args.kwargs
    assert passed["dtype"] is torch.bfloat16
    assert "torch_dtype" not in passed
    assert common["dtype"] is torch.bfloat16, "the caller's dict is shared with the other loaders"


def test_every_loader_names_the_run_dtype_dtype():
    """A signature drifting back to ``torch_dtype`` is a TypeError only the mode reaching that loader hits."""
    for loader in (
        load_distributed_model,
        load_ep_model_lazy,
        _load_stage_lazy,
        load_frozen_auxiliary_model,
        instantiate_on_meta,
        resolve_load_dtype,
        resolve_attn_implementation,
    ):
        params = inspect.signature(loader).parameters
        assert "dtype" in params, f"{loader.__name__} does not take the run's dtype as `dtype`"
        assert "torch_dtype" not in params, f"{loader.__name__} still spells the run's dtype `torch_dtype`"


def test_no_transformers_call_in_the_loader_passes_the_deprecated_dtype_alias():
    """Covers the two loaders the CPU suite cannot drive (both end in ``.to(cuda)``); the alias's only symptom is a
    log line."""
    boundary = ("from_pretrained_verified", "from_pretrained", "from_config")
    offenders = [
        f"{callee}() at line {node.lineno}"
        for module in (model_loading, tp_loading, whole_model)
        for node in ast.walk(ast.parse(inspect.getsource(module)))
        if isinstance(node, ast.Call)
        for callee in [node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")]
        if callee in boundary
        for keyword in node.keywords
        if keyword.arg == "torch_dtype"
    ]
    assert not offenders, f"pass the run's dtype as `dtype=`: {offenders}"


def test_reset_sinks_defaults_agree_across_loaders():
    entry = next(f.default for f in dataclasses.fields(ModelLoadArguments) if f.name == "reset_sinks")
    direct = inspect.signature(load_distributed_model).parameters["reset_sinks"].default
    # The frozen loader is scored against the policy loaders, so a different default pairs a reset policy with a
    # live-sink reference.
    frozen = inspect.signature(load_frozen_auxiliary_model).parameters["reset_sinks"].default
    assert entry is True and direct is True and frozen is True


def test_pipeline_parallelism_names_a_quantized_checkpoint_as_the_cause(tmp_path):
    """A fine-grained FP8 checkpoint whose config.json asks for dequantization passes the policy load's guard, and only
    a whole-model load decodes it; the refusal blamed a missing safetensors file instead."""
    source = str(tmp_path / "bf16")
    write_tiny_qwen3(source)
    path = requantize_checkpoint(
        source, str(tmp_path / "fp8"), {**FINEGRAINED_FP8_CONFIG, "dequantize": True}, finegrained_fp8
    )
    pc = SimpleNamespace(pp_size=2, pp_rank=0, ep_config=lambda: None)
    with pytest.raises(
        ValueError, match="declares a quantization_config the stage loader does not decode.*drop pipeline parallelism"
    ):
        pp_loading.load_pp_stage_model(
            ModelSource(path, None, path),
            pc,
            AutoModelForCausalLM,
            {"config": AutoConfig.from_pretrained(path), "dtype": torch.bfloat16},
            preserve_checkpoint_precision=False,
            wraps_experts=False,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
