#!/usr/bin/env python
"""The arch and model gates in ``halo/models/attention/selection.py`` that pick the kernel, silent when they break."""

from __future__ import annotations

import sys
import types
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import Glm4MoeLiteConfig, PretrainedConfig, Qwen3_5MoeTextConfig, Qwen3Config
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteAttention
from transformers.models.laguna.configuration_laguna import LagunaConfig
from transformers.models.laguna.modeling_laguna import LagunaForCausalLM
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeAttention

from halo import hardware
from halo.distributed.context_parallel import ulysses_attention as cp_base_layer
from halo.distributed.context_parallel.families import Glm4MoeLiteUlyssesAttention, Qwen3_5MoeUlyssesAttention
from halo.entrypoints.model_setup import default_padded_attn_implementation
from halo.model_loading.parallel import loader as model_loading
from halo.models.attention import selection as attention_mod
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.attention.sdpa_flex_sliding import resolve_flex_sliding_attn_implementation
from tests.common.models import TINY_GLM4_MOE_LITE_CONFIG
from tests.common.parallelism import make_parallelism_config
from tests.common.repo import probe_findings

# Every spelling of the families on FA4's head_dim-256 kernel. Qwen3.6 ships under the 3.5 types, so it adds none.
FA4_HEAD_DIM_256_MODEL_TYPES = (
    "qwen3_5",
    "qwen3_5_moe",
    "qwen3_5_moe_text",
    "qwen3_5_text",
    "qwen3_next",
)


def _blackwell():
    return (
        patch.object(attention_mod.torch.cuda, "is_available", lambda: True),
        patch.object(attention_mod.torch.cuda, "get_device_capability", lambda *a, **k: (10, 0)),
    )


def test_detect_attn_impl_warns_when_present_fa4_is_broken():
    """A broken FA4 install would otherwise train every job on FA2, 2-3x slower attention, with nothing in the log."""
    is_avail, capability = _blackwell()
    with (
        is_avail,
        capability,
        patch.object(attention_mod, "ensure_fa4_kernel_cache_env", side_effect=RuntimeError("cutlass dsl broken")),
        patch.object(attention_mod.logger, "warning") as warn,
    ):
        assert attention_mod._detect_attention_impl() == "flash_attention_2"
    assert warn.call_count == 1, "a broken-but-present FA4 must warn, not degrade silently"
    message = warn.call_args.args[0]
    assert "flash_attn.cute" in message
    assert "RuntimeError" in message


def test_detect_attn_impl_stays_quiet_when_fa4_is_merely_absent():
    is_avail, capability = _blackwell()
    with (
        is_avail,
        capability,
        patch.object(attention_mod, "ensure_fa4_kernel_cache_env", lambda: None),
        patch.dict(sys.modules, {"flash_attn": None, "flash_attn.cute": None}),
        patch.object(attention_mod.logger, "warning") as warn,
    ):
        assert attention_mod._detect_attention_impl() == "flash_attention_2"
    warn.assert_not_called()


@pytest.mark.parametrize(
    ("capability", "probe", "detected", "line"),
    [
        ((7, 5), None, "sdpa", "sdpa is this GPU's attention backend (FlashAttention needs SM80 or newer);"),
        ((8, 0), None, "flash_attention_2", "flash_attention_2 is this GPU's flash backend;"),
        ((8, 9), None, "flash_attention_2", "flash_attention_2 is this GPU's flash backend;"),
        (
            (10, 0),
            None,
            "flash_attention_4",
            "flash_attention_4 is this GPU's flash backend (flash_attn.cute installed)",
        ),
        (
            (10, 0),
            ImportError("absent"),
            "flash_attention_2",
            "flash_attention_2 is this GPU's flash backend (flash_attn.cute not installed)",
        ),
        ((10, 0), RuntimeError("broken"), "flash_attention_2", "flash_attn.cute IS present but unusable"),
    ],
    ids=["pre_ampere", "ampere", "ada", "fa4_installed", "fa4_absent", "fa4_broken"],
)
def test_one_detection_logs_one_line_naming_the_gpu_default(caplog, capability, probe, detected, line):
    """Worded as the GPU's default, because later model checks may move a model off it."""
    with (
        patch.object(attention_mod.torch.cuda, "is_available", lambda: True),
        patch.object(attention_mod.torch.cuda, "get_device_capability", lambda *a, **k: capability),
        patch.object(attention_mod, "flash_kernel", side_effect=probe),
        caplog.at_level("INFO", logger=attention_mod.logger.name),
    ):
        assert attention_mod._detect_attention_impl() == detected
    messages = [record.getMessage() for record in caplog.records if record.name == attention_mod.logger.name]
    assert len(messages) == 1 and messages[0].startswith(line), messages


@pytest.mark.parametrize(
    ("capability", "requested", "resolved"),
    [
        ((7, 5), None, "sdpa"),
        ((8, 6), None, "flash_attention_2"),
        ((7, 5), "flash_attention_2", "flash_attention_2"),
    ],
    ids=["pre_ampere_unpinned", "ampere_unpinned", "pre_ampere_pinned_fa2"],
)
def test_below_sm80_only_an_unpinned_pick_moves_off_fa2(capability, requested, resolved):
    """FA2 raises in its first forward below SM80, after the weights load; a pinned FA2 is left to raise there."""
    config = Qwen3Config(
        num_hidden_layers=1, hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2
    )
    with (
        patch.object(hardware.torch.cuda, "is_available", lambda: True),
        patch.object(hardware.torch.cuda, "get_device_capability", lambda *a, **k: capability),
        patch.object(attention_mod.logger, "info"),
    ):
        selected = attention_mod.resolve_attn_implementation(
            config, requested, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
        )
    assert selected == resolved


@pytest.mark.parametrize(
    ("capability", "is_blackwell", "is_hopper"),
    [((9, 0), False, True), ((10, 0), True, False), ((10, 3), True, False), ((11, 0), True, False)],
)
def test_arch_predicates_classify_the_capability_range(capability, is_blackwell, is_hopper):
    """A test stopping at major 10 makes the attention dispatch pick FA4 while the CP resolver falls back to FA2."""
    with (
        patch.object(hardware.torch.cuda, "is_available", lambda: True),
        patch.object(hardware.torch.cuda, "get_device_capability", lambda *a, **k: capability),
    ):
        assert hardware.is_blackwell_gpu() is is_blackwell
        assert hardware.is_hopper_gpu() is is_hopper


@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (11, 0)])
def test_fa4_dispatch_reaches_every_sm100_plus_capability(capability):
    """Probed through ``ensure_fa4_kernel_cache_env``, which only the FA4 branch calls."""
    with (
        patch.object(attention_mod.torch.cuda, "is_available", lambda: True),
        patch.object(attention_mod.torch.cuda, "get_device_capability", lambda *a, **k: capability),
        patch.object(attention_mod.logger, "info"),
        patch.object(attention_mod.logger, "warning"),
        patch.object(attention_mod, "ensure_fa4_kernel_cache_env", side_effect=RuntimeError("probe")) as probe,
    ):
        attention_mod._detect_attention_impl()
    assert probe.called, f"capability {capability} never reached the FA4 branch"


@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (11, 0)])
def test_context_parallelism_resolves_fa4_over_the_same_capability_range(capability):
    """CP resolves its own ``flash_attn_func`` and must not carry a second SM-major test.
    Only ``ImportError`` is caught there, so a RuntimeError out of the FA4-only cache setup proves the branch ran."""
    cp_base_layer._flash_attn_func.cache_clear()
    try:
        with (
            patch.object(cp_base_layer.torch.cuda, "is_available", lambda: True),
            patch.object(cp_base_layer.torch.cuda, "get_device_capability", lambda *a, **k: capability),
            patch.dict(sys.modules, {"flash_attn": None, "flash_attn_interface": None}),
            patch.object(attention_mod, "ensure_fa4_kernel_cache_env", side_effect=RuntimeError("fa4 probe")),
            pytest.raises(RuntimeError, match="fa4 probe"),
        ):
            cp_base_layer._flash_attn_func()
    finally:
        cp_base_layer._flash_attn_func.cache_clear()


@pytest.mark.parametrize(
    ("capability", "allow_fa4", "preferred"),
    [
        ((9, 0), True, "flash_attention_3"),
        ((10, 0), True, "flash_attention_4"),
        ((11, 0), True, "flash_attention_4"),
        ((10, 0), False, "flash_attention_2"),
        ((8, 0), True, "flash_attention_2"),
    ],
)
def test_the_preferred_flash_backend_follows_the_architecture(capability, allow_fa4, preferred):
    with (
        patch.object(hardware.torch.cuda, "is_available", lambda: True),
        patch.object(hardware.torch.cuda, "get_device_capability", lambda *a, **k: capability),
    ):
        assert attention_mod.preferred_flash_impl(allow_fa4=allow_fa4) == preferred


@pytest.mark.parametrize(
    ("hopper", "fa4_trains", "label"), [(True, True, "flash_attention_3"), (False, False, "flash_attention_2")]
)
def test_the_cp_flex_fallback_labels_the_kernel_ulysses_runs(hopper, fa4_trains, label):
    """The label and ``_flash_attn_func`` read one preference: FA3 on Hopper, FA2 where Ulysses refuses FA4."""
    config = Qwen3Config(
        num_hidden_layers=1, hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2
    )
    pc = make_parallelism_config(world_size=2, gpus_per_node=2, cp_size=2)
    with (
        patch.object(attention_mod, "is_hopper_gpu", lambda: hopper),
        patch.object(attention_mod, "is_blackwell_gpu", lambda: not hopper),
        patch.object(model_loading, "supports_fa4_backward", lambda model_config: fa4_trains),
        patch.object(model_loading, "logger"),
    ):
        resolved = model_loading._resolve_run_attention(
            config,
            pc,
            "flex_attention",
            torch.bfloat16,
            sinks_policy=SinksPolicy.NEUTRALIZED,
            sinks_drawn=False,
        )
    assert resolved == label


def _resolve_on_blackwell(config, requested, dtype=torch.bfloat16, **pc_fields) -> str:
    with (
        patch.object(attention_mod, "_detect_attention_impl", lambda: "flash_attention_4"),
        patch.object(attention_mod, "is_blackwell_gpu", lambda: True),
        patch.object(attention_mod, "is_hopper_gpu", lambda: False),
        patch.object(attention_mod, "logger"),
    ):
        return model_loading._resolve_run_attention(
            config,
            make_parallelism_config(world_size=2, gpus_per_node=2, **pc_fields),
            requested,
            dtype,
            sinks_policy=SinksPolicy.NEUTRALIZED,
            sinks_drawn=False,
        )


# GLM-4.7-Flash's MLA at its release widths: 192 + 64 query/key, 256 value, so FA4 would run its head_dim-256 kernel.
_GLM4_FLASH_MLA = {**TINY_GLM4_MOE_LITE_CONFIG, "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256}
# Qwen3.5/3.6-MoE's attention at its release widths (16 query and 2 KV heads of 256), one layer of it.
_QWEN3_5_MOE_ATTENTION = {"hidden_size": 256, "num_hidden_layers": 1, "layer_types": ["full_attention"]}


def _glm4_flash() -> Glm4MoeLiteConfig:
    return Glm4MoeLiteConfig(**_GLM4_FLASH_MLA)


def _qwen3_5_moe() -> Qwen3_5MoeTextConfig:
    return Qwen3_5MoeTextConfig(**_QWEN3_5_MOE_ATTENTION)


@pytest.mark.parametrize("requested", [None, "flash_attention_4"])
def test_cp_labels_the_flash_kernel_ulysses_runs_where_fa4_cannot_train(requested, monkeypatch):
    """Ulysses runs FA2 here, and it refuses the SDPA the resolver picks without CP only after the whole load."""
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", "1")
    assert _resolve_on_blackwell(_qwen3_5_moe(), requested, cp_size=2) == "flash_attention_2"
    assert _resolve_on_blackwell(_qwen3_5_moe(), requested) == "sdpa"


@pytest.mark.parametrize("cp_size", [1, 2])
@pytest.mark.parametrize("requested", [None, "flash_attention_4"])
def test_a_head_dim_256_family_keeps_fa4_outside_a_deterministic_run(requested, cp_size, monkeypatch):
    monkeypatch.delenv("FLASH_ATTENTION_DETERMINISTIC", raising=False)
    assert _resolve_on_blackwell(_qwen3_5_moe(), requested, cp_size=cp_size) == "flash_attention_4"


@pytest.mark.parametrize("deterministic", ["0", "1"])
@pytest.mark.parametrize("cp_size", [1, 2])
@pytest.mark.parametrize("requested", [None, "flash_attention_4"])
def test_glm_4_7_flash_runs_fa2_with_or_without_cp(requested, cp_size, deterministic, monkeypatch):
    """Its latent attention stays on FA2 as a precaution, never the SDPA a deterministic run falls back to."""
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", deterministic)
    with patch.object(attention_mod, "is_flash_attn_2_available", lambda: True):
        assert _resolve_on_blackwell(_glm4_flash(), requested, cp_size=cp_size) == "flash_attention_2"


@pytest.mark.parametrize(
    ("build", "deterministic", "allow_fa4"),
    [
        ("qwen3_5_moe", "1", False),
        ("qwen3_5_moe", "0", True),
        ("glm4_flash", "1", False),
        ("glm4_flash", "0", False),
    ],
)
def test_the_ulysses_wrapper_refuses_fa4_where_the_loader_does(build, deterministic, allow_fa4, monkeypatch):
    """The wrapper picks its own kernel, so it must read the same verdict as the loader's CP label."""
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", deterministic)
    if build == "glm4_flash":
        wrapper = Glm4MoeLiteUlyssesAttention(Glm4MoeLiteAttention(_glm4_flash(), layer_idx=0), None, 2)
    else:
        wrapper = Qwen3_5MoeUlyssesAttention(Qwen3_5MoeAttention(_qwen3_5_moe(), layer_idx=0), None, 2)
    assert wrapper._allow_fa4 is allow_fa4


def test_cp_keeps_the_half_precision_refusal_where_fa4_cannot_train(monkeypatch):
    """An fp32 run has no flash kernel at all, under CP or not."""
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", "1")
    assert _resolve_on_blackwell(_qwen3_5_moe(), None, torch.float32, cp_size=2) == "sdpa"
    assert _resolve_on_blackwell(_glm4_flash(), None, torch.float32, cp_size=2) == "sdpa"


def test_detect_attn_impl_on_cpu_host_is_silent_fa2():
    with (
        patch.object(attention_mod.torch.cuda, "is_available", lambda: False),
        patch.object(attention_mod.logger, "info"),
        patch.object(attention_mod.logger, "warning") as warn,
    ):
        assert attention_mod._detect_attention_impl() == "flash_attention_2"
    warn.assert_not_called()


def _kernel_module(name: str, *entry_points: str) -> types.ModuleType:
    module = types.ModuleType(name)
    for entry_point in entry_points:

        def kernel(q, k, v):
            raise NotImplementedError

        setattr(module, entry_point, kernel)
    return module


def _hopper():
    return (
        patch.object(attention_mod.torch.cuda, "is_available", lambda: True),
        patch.object(attention_mod.torch.cuda, "get_device_capability", lambda *a, **k: (9, 0)),
        patch.object(attention_mod.logger, "info"),
    )


def test_hopper_detects_fa3_through_the_module_transformers_dispatches():
    interface = _kernel_module("flash_attn_interface", "flash_attn_func", "flash_attn_varlen_func")
    is_avail, capability, quiet_info = _hopper()
    with (
        is_avail,
        capability,
        quiet_info,
        patch.dict(sys.modules, {"flash_attn_interface": interface, "flash_attn_3": None}),
        patch.object(attention_mod.logger, "warning") as warn,
    ):
        assert attention_mod._detect_attention_impl() == "flash_attention_3"
    warn.assert_not_called()


def test_an_fa3_build_without_the_varlen_kernel_reads_as_absent():
    interface = _kernel_module("flash_attn_interface", "flash_attn_func")
    is_avail, capability, quiet_info = _hopper()
    with (
        is_avail,
        capability,
        quiet_info as info,
        patch.dict(sys.modules, {"flash_attn_interface": interface, "flash_attn_3": None}),
        patch.object(attention_mod.logger, "warning") as warn,
    ):
        assert attention_mod._detect_attention_impl() == "flash_attention_2"
        assert attention_mod._attn_impl_handles_sinks("flash_attention_3") is False
    warn.assert_not_called()
    assert any("not installed" in call.args[0] for call in info.call_args_list)


@pytest.mark.parametrize(
    ("attn_impl", "module_name"), [("flash_attention_4", "flash_attn.cute"), ("flash_attention_2", "flash_attn")]
)
def test_flash_kernel_returns_the_builds_own_entry_points(attn_impl, module_name):
    build = _kernel_module(module_name, "flash_attn_func", "flash_attn_varlen_func")
    with (
        patch.dict(sys.modules, {module_name: build}),
        patch.object(attention_mod, "ensure_fa4_kernel_cache_env", lambda: None),
    ):
        assert attention_mod.flash_kernel(attn_impl) is build.flash_attn_varlen_func
        assert attention_mod.flash_kernel(attn_impl, varlen=False) is build.flash_attn_func


def test_unmapped_config_never_opens_the_sdpa_sinks_escape_hatch():
    """An open escape hatch would hand GptOss sdpa, which silently drops the sink column from the softmax."""

    class UnmappedSinksConfig(SimpleNamespace):
        model_type = "gpt_oss"

    config = UnmappedSinksConfig()
    assert attention_mod.AutoModelForCausalLM._model_mapping.get(UnmappedSinksConfig, None) is None
    # sinks_policy=None is the re-validation context, where nothing has recorded a reset.
    with patch.object(attention_mod.logger, "info"), patch.object(attention_mod.logger, "warning"):
        resolved = attention_mod.select_supported_attn_implementation(config, "sdpa", sinks_policy=None)
    assert resolved != "sdpa", "unmapped sinks config must not resolve to the sink-dropping sdpa"


@pytest.mark.parametrize("model_type", FA4_HEAD_DIM_256_MODEL_TYPES)
def test_a_deterministic_run_demotes_fa4_to_sdpa_at_head_dim_256(model_type, monkeypatch):
    """That kernel's deterministic backward is not validated here.
    The warning is asserted because a config can reach sdpa for unrelated reasons (fp32, Gemma4's head_dim)."""
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", "1")
    with patch.object(attention_mod.logger, "warning") as warn, patch.object(attention_mod.logger, "info"):
        resolved = attention_mod.resolve_attn_implementation(
            CONFIG_MAPPING[model_type](), "flash_attention_4", torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
        )
    assert resolved == "sdpa", f"{model_type} kept FA4, whose head_dim-256 deterministic backward is not validated"
    assert any("not validated with a deterministic backward" in call.args[0] for call in warn.call_args_list)


@pytest.mark.parametrize("model_type", FA4_HEAD_DIM_256_MODEL_TYPES)
def test_a_head_dim_256_family_keeps_fa4_in_an_ordinary_run(model_type, monkeypatch):
    monkeypatch.delenv("FLASH_ATTENTION_DETERMINISTIC", raising=False)
    with patch.object(attention_mod.logger, "warning"), patch.object(attention_mod.logger, "info"):
        resolved = attention_mod.resolve_attn_implementation(
            CONFIG_MAPPING[model_type](), "flash_attention_4", torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
        )
    assert resolved == "flash_attention_4"


@pytest.mark.parametrize("value", ["1", "0", "", "true", "True", "yes", "on", "2"])
def test_the_determinism_read_is_the_one_transformers_hands_its_flash_kernels(value, monkeypatch):
    """Only ``"1"`` turns ``deterministic`` on. A looser parse demotes FA4 on runs that never ask for that backward;
    a stricter one keeps FA4 into its assertion."""
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", value)
    flash_kwargs = flash_utils._process_flash_attention_kwargs(
        query_length=4, key_length=4, is_causal=True, supports_mapping=defaultdict(bool, deterministic=True)
    )
    assert attention_mod.flash_attention_deterministic() is flash_kwargs["deterministic"]


@pytest.mark.parametrize("model_type", ["llama", "qwen3", "qwen3_moe", "glm4_moe"])
def test_fa4_survives_a_deterministic_run_at_other_head_widths(model_type, monkeypatch):
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", "1")
    with patch.object(attention_mod.logger, "warning"), patch.object(attention_mod.logger, "info"):
        resolved = attention_mod.resolve_attn_implementation(
            CONFIG_MAPPING[model_type](), "flash_attention_4", torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
        )
    assert resolved == "flash_attention_4"


@pytest.mark.parametrize(
    ("model_type", "overrides"),
    [("gemma4", {}), ("gemma4_text", {}), ("llama", {"head_dim": 512})],
    ids=["gemma4", "gemma4_text", "llama_head_dim_512"],
)
@pytest.mark.parametrize("requested", ["flash_attention_2", "flash_attention_4"])
def test_heads_past_the_flash_cap_fall_back_to_sdpa(model_type, overrides, requested):
    """No flash kernel takes a head wider than 256. Gemma 4's 512-wide heads are read per layer, via the wrapper."""
    config = CONFIG_MAPPING[model_type](**overrides)
    with patch.object(attention_mod.logger, "warning"), patch.object(attention_mod.logger, "info"):
        assert (
            attention_mod.resolve_attn_implementation(
                config, requested, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
            )
            == "sdpa"
        )


@pytest.mark.parametrize("requested", [None, "flash_attention_2", "sdpa"])
def test_an_attention_free_config_resolves_without_a_head_geometry(requested):
    """Mamba declares neither ``head_dim`` nor ``num_attention_heads``; the head-width gate must not raise on that."""
    config = CONFIG_MAPPING["mamba"]()
    assert not attention_mod.has_head_dim_beyond_flash(config)
    with patch.object(attention_mod.logger, "warning"), patch.object(attention_mod.logger, "info"):
        assert (
            attention_mod.resolve_attn_implementation(
                config, requested, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
            )
            == "eager"
        )


def test_a_head_at_the_flash_cap_keeps_flash():
    config = CONFIG_MAPPING["qwen3_next"]()
    assert attention_mod.resolve_head_dim(config) == attention_mod.FLASH_MAX_HEAD_DIM
    assert not attention_mod.has_head_dim_beyond_flash(config)
    with patch.object(attention_mod.logger, "warning"), patch.object(attention_mod.logger, "info"):
        resolved = attention_mod.resolve_attn_implementation(
            config, "flash_attention_2", torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
        )
    assert resolved == "flash_attention_2"


def test_a_config_rejecting_every_candidate_raises():
    """Handing back the value the config just rejected would fail later, inside the model build."""

    class _RejectingConfig:
        model_type = "llama"

        @property
        def _attn_implementation(self):
            return None

        @_attn_implementation.setter
        def _attn_implementation(self, value):
            raise ValueError(f"{value} rejected")

    with pytest.raises(ValueError, match="accepts none of the attention implementations"):
        attention_mod.select_supported_attn_implementation(_RejectingConfig(), "sdpa")


def test_fa4_demote_reads_the_multimodal_text_tower_head_widths(monkeypatch):
    """A VLM wrapper keeps the text stack's head geometry on its text sub-config only."""
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", "1")
    config = SimpleNamespace(
        model_type="some_multimodal_wrapper", get_text_config=lambda: CONFIG_MAPPING["qwen3_5_moe_text"]()
    )
    with patch.object(attention_mod.logger, "warning"), patch.object(attention_mod.logger, "info"):
        resolved = attention_mod.resolve_attn_implementation(
            config, "flash_attention_4", torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
        )
    assert resolved == "sdpa"


def test_a_config_without_a_causal_lm_class_is_judged_by_its_image_text_class(monkeypatch):
    """GLM-5 Next and Mistral4 declare ``_supports_flash_attn`` on the conditional-generation class only.
    The conservative default would keep a flash backend transformers refuses at model build."""

    class ImageTextOnlyConfig(PretrainedConfig):
        model_type = "image_text_only"

    class ImageTextOnlyModel:
        _supports_flash_attn = False

    monkeypatch.setattr(
        attention_mod,
        "AutoModelForImageTextToText",
        SimpleNamespace(_model_mapping={ImageTextOnlyConfig: ImageTextOnlyModel}),
    )
    with patch.object(attention_mod.logger, "warning"):
        assert attention_mod.select_supported_attn_implementation(ImageTextOnlyConfig(), "flash_attention_2") == "sdpa"


class _RemoteLagunaConfig(LagunaConfig):
    """Named as transformers' mapping reads a remote config: by class name alone, so it matches the in-library one."""


_RemoteLagunaConfig.__name__ = "LagunaConfig"
_RemoteLagunaConfig.__module__ = "transformers_modules.poolside.laguna.configuration_laguna"

_SLIDING_LAYERS = {"sliding_window": 8, "layer_types": ["sliding_attention", "full_attention"], "num_hidden_layers": 2}


def _resolve_laguna(config, requested):
    is_avail, capability = _blackwell()
    with is_avail, capability, patch.object(attention_mod, "flash_kernel"), patch.object(attention_mod.logger, "info"):
        return attention_mod.resolve_attn_implementation(
            config, requested, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
        )


def test_a_remote_config_named_like_an_in_library_class_declares_no_class():
    """The ``_supports_*`` flags and ``is_backend_compatible`` of a class the run never builds would answer for it."""
    assert attention_mod.declared_model_class(LagunaConfig()) is LagunaForCausalLM
    assert attention_mod.declared_model_class(_RemoteLagunaConfig()) is None
    assert not attention_mod.declares_attention_backends(_RemoteLagunaConfig())


def test_an_unset_flash_pick_on_remote_sliding_layers_takes_sdpa_and_says_so():
    """Its flash call never receives the window, so 36 of Laguna-S's 48 layers would run as full attention."""
    with patch.object(attention_mod.logger, "warning") as warn:
        assert _resolve_laguna(_RemoteLagunaConfig(**_SLIDING_LAYERS), None) == "sdpa"
    assert any("sliding-window layers" in call.args[0] for call in warn.call_args_list)


@pytest.mark.parametrize("requested", ["flash_attention_2", "flash_attention_3", "flash_attention_4"])
def test_a_pinned_flash_label_on_remote_sliding_layers_raises(requested):
    with pytest.raises(ValueError, match=f"{requested}.*sliding-window.*attn_implementation: sdpa"):
        _resolve_laguna(_RemoteLagunaConfig(**_SLIDING_LAYERS), requested)


def test_the_padded_scripts_default_takes_sdpa_on_remote_laguna():
    model_args = SimpleNamespace(attn_implementation=None)
    is_avail, capability = _blackwell()
    with is_avail, capability:
        remote = default_padded_attn_implementation(
            model_args, sinks_reset=True, checkpoint_config=_RemoteLagunaConfig(**_SLIDING_LAYERS)
        )
        in_library = default_padded_attn_implementation(
            model_args, sinks_reset=True, checkpoint_config=LagunaConfig(**_SLIDING_LAYERS)
        )
    assert (remote, in_library) == ("sdpa", None)


def test_a_pinned_sdpa_on_remote_laguna_builds_plain_sdpa():
    """Flex-sliding registers an implementation a remote file's attention need not dispatch through."""
    with patch.object(torch.cuda, "is_available", lambda: True):
        assert resolve_flex_sliding_attn_implementation(_RemoteLagunaConfig(**_SLIDING_LAYERS), "sdpa") == "sdpa"
        assert resolve_flex_sliding_attn_implementation(LagunaConfig(**_SLIDING_LAYERS), "sdpa") != "sdpa"


@pytest.mark.parametrize(
    "config",
    [LagunaConfig(**_SLIDING_LAYERS), _RemoteLagunaConfig()],
    ids=["in_library_passes_the_window", "remote_without_sliding_layers"],
)
def test_flash_stays_where_no_window_can_be_lost(config):
    with patch.object(attention_mod.logger, "warning"):
        assert _resolve_laguna(config, None) == "flash_attention_4"


def test_a_float32_flash_pin_on_remote_sliding_layers_keeps_the_half_precision_fallback():
    """That fallback already lands on the kernel holding the window, so nothing is left to refuse."""
    config = _RemoteLagunaConfig(**_SLIDING_LAYERS)
    with patch.object(attention_mod.logger, "warning"):
        resolved = attention_mod.resolve_attn_implementation(
            config, "flash_attention_2", torch.float32, sinks_policy=SinksPolicy.NEUTRALIZED
        )
    assert resolved == "sdpa"


@pytest.mark.parametrize("requested", [None, "flash_attention_2", "flash_attention_4"])
def test_a_composite_whose_tower_refuses_flash_takes_sdpa_before_the_build(requested):
    """DeepSeek-VL-Hybrid's wrapper declares flash, while transformers hands its SAM high-resolution tower, which
    declares none, the same label and raises."""
    config = CONFIG_MAPPING["deepseek_vl_hybrid"]()
    assert attention_mod.declared_model_class(config)._supports_flash_attn
    assert not attention_mod.declares_flash_attention(config)
    is_avail, capability = _blackwell()
    with (
        is_avail,
        capability,
        patch.object(attention_mod.logger, "info"),
        patch.object(attention_mod.logger, "warning"),
    ):
        resolved = attention_mod.resolve_attn_implementation(
            config, requested, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
        )
    assert resolved == "sdpa"


def test_a_composite_whose_every_sub_model_takes_flash_keeps_it():
    config = CONFIG_MAPPING["qwen3_5_moe"]()
    assert attention_mod.declares_flash_attention(config)
    is_avail, capability = _blackwell()
    with is_avail, capability, patch.object(attention_mod, "flash_kernel"), patch.object(attention_mod.logger, "info"):
        resolved = attention_mod.resolve_attn_implementation(
            config, None, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
        )
    assert resolved == "flash_attention_4"


# Tiny Qwen3 builds in a fresh interpreter after importing ``module`` (empty: transformers alone), one per flash label,
# none of whose builds transformers finds usable on a CPU host. The flash import is stubbed to record what it would load.
_FLASH_FALLBACK_PROBE = """
import importlib
if {module!r}:
    importlib.import_module({module!r})
import transformers.modeling_utils as modeling_utils
from transformers import Qwen3Config, Qwen3ForCausalLM
loaded = []
modeling_utils.lazy_import_flash_attention = lambda implementation, *args, **kwargs: loaded.append(implementation)
findings = []
for label in ("flash_attention_2", "flash_attention_3", "flash_attention_4"):
    config = Qwen3Config(**{config!r})
    config._attn_implementation = label
    try:
        findings.append(Qwen3ForCausalLM(config).config._attn_implementation)
    except ImportError:
        findings.append("refused")
print("BUILDS:" + "|".join(findings + ["loaded " + name for name in dict.fromkeys(loaded)]))
"""
_TINY_QWEN3 = {
    "num_hidden_layers": 1,
    "hidden_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 128,
}


def _flash_builds(module: str) -> list[str]:
    return probe_findings(_FLASH_FALLBACK_PROBE.format(module=module, config=_TINY_QWEN3), "BUILDS:")


def test_a_flash_label_without_its_package_is_refused_rather_than_fetched_from_the_hub():
    """Importing the toolkit keeps every flash label on its local build, whose absence the build refuses."""
    assert _flash_builds("halo.models.attention.selection") == ["refused"] * 3


def test_transformers_alone_swaps_a_flash_label_without_its_package_for_a_hub_build():
    hub_builds = [f"kernels-community/{repo}" for repo in ("flash-attn2", "vllm-flash-attn3", "flash-attn4")]
    assert _flash_builds("") == [*hub_builds, *(f"loaded {build}" for build in hub_builds)]


@pytest.mark.parametrize(
    "label", ["kernels-community/flash-attn2", "kernels-community/flash-attn4", "kernels-community/sage-attention:fwd"]
)
def test_a_kernel_hub_label_is_refused_before_the_build(label):
    with pytest.raises(ValueError, match="names a kernel-hub build"):
        attention_mod.resolve_attn_implementation(
            Qwen3Config(**_TINY_QWEN3), label, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
