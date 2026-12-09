#!/usr/bin/env python
"""The attention a head_dim-256 or softcapped model resolves to per GPU. FA4's dedicated kernel asserts in its first
backward on a softcap or window; transformers' SDPA silently drops the softcap and trains a different model."""

from __future__ import annotations

import contextlib
import types
from unittest.mock import patch

import pytest
import torch
from transformers import PretrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from halo.entrypoints import model_setup
from halo.entrypoints.model_setup import default_padded_attn_implementation, default_training_rows_attn_implementation
from halo.models.attention import selection as attention_mod
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.attention.layout import has_latent_attention, has_sliding_window_layers

FA2, FA3, FA4, SDPA, EAGER = "flash_attention_2", "flash_attention_3", "flash_attention_4", "sdpa", "eager"
_DETECTED = {"blackwell": FA4, "hopper": FA3, "pre_ampere": SDPA}


class _RemoteCodeConfig(PretrainedConfig):
    """A config no Auto mapping knows, as a remote-code checkpoint's is (Bailing's)."""

    model_type = "halo_test_remote_code"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.hidden_size, self.num_attention_heads, self.num_hidden_layers = 2048, 16, 2


def _config(family: str, **overrides):
    return _RemoteCodeConfig() if family == "remote" else CONFIG_MAPPING[family](**overrides)


@contextlib.contextmanager
def _on(arch: str):
    """A host whose GPU is ``arch`` and whose flash builds all import."""
    with (
        patch.object(attention_mod, "_detect_attention_impl", lambda: _DETECTED[arch]),
        patch.object(attention_mod, "is_blackwell_gpu", lambda: arch == "blackwell"),
        patch.object(attention_mod, "is_hopper_gpu", lambda: arch == "hopper"),
        patch.object(attention_mod, "is_flash_attn_2_available", lambda: True),
        patch.object(attention_mod, "supports_flash_attention", lambda: arch != "pre_ampere"),
        patch.object(attention_mod, "_flash_build_imports", lambda _impl: True),
        patch.object(model_setup, "is_flash_attn_2_available", lambda: True),
        patch.object(attention_mod.logger, "warning"),
        patch.object(attention_mod.logger, "info"),
    ):
        yield


def _resolve(config, request, *, dtype=torch.bfloat16) -> str:
    return attention_mod.resolve_attn_implementation(config, request, dtype, sinks_policy=SinksPolicy.NEUTRALIZED)


def _resolved(family: str, arch: str, collator: str) -> str:
    config = _config(family)
    unset = types.SimpleNamespace(attn_implementation=None)
    with _on(arch):
        if collator == "padded":
            request = default_padded_attn_implementation(unset, sinks_reset=True, checkpoint_config=config)
        else:
            request = default_training_rows_attn_implementation(
                unset,
                packing=True,
                padding_free=False,
                per_device_train_batch_size=1,
                dtype=torch.bfloat16,
                checkpoint_config=config,
            )
        return _resolve(config, request)


# (family, arch) -> (packed, padded). On Blackwell, Gemma 2/3 and GLM-4.7-Flash (MLA) leave FA4 for FA2 by head width,
# PaliGemma's prefix-LM mask and Gemma 4's 512-wide heads reach no flash kernel, Gemma 3's composite class declares no
# flash since transformers 5.24 (its bidirectional mask over image tokens), and head_dim-256 GatedDeltaNet
# families take FA2 on packed rows only. On Hopper a padded script requests SDPA, which a softcap turns into FA3. A
# remote-code config requests SDPA when padded; packed, it keeps the
# loader's pick, which its build may refuse.
_EXPECTED = {
    ("gemma2", "blackwell"): (FA2, FA2),
    ("gemma2", "hopper"): (FA3, FA3),
    ("gemma3_text", "blackwell"): (FA2, FA2),
    ("gemma3_text", "hopper"): (FA3, SDPA),
    ("gemma3", "blackwell"): (SDPA, SDPA),
    ("gemma3", "hopper"): (SDPA, SDPA),
    ("gemma", "blackwell"): (FA4, FA4),
    ("gemma", "hopper"): (FA3, SDPA),
    ("paligemma", "blackwell"): (SDPA, SDPA),
    ("paligemma", "hopper"): (SDPA, SDPA),
    ("qwen3", "blackwell"): (FA4, FA4),
    ("qwen3", "hopper"): (FA3, SDPA),
    ("llama", "blackwell"): (FA4, FA4),
    ("llama", "hopper"): (FA3, SDPA),
    ("gpt_oss", "blackwell"): (FA4, FA4),
    ("gpt_oss", "hopper"): (FA3, SDPA),
    ("qwen3_5", "blackwell"): (FA2, FA4),
    ("qwen3_5", "hopper"): (FA3, SDPA),
    ("qwen3_5_moe", "blackwell"): (FA2, FA4),
    ("qwen3_next", "blackwell"): (FA2, FA4),
    ("glm4_moe_lite", "blackwell"): (FA2, FA2),
    ("glm4_moe_lite", "hopper"): (FA3, SDPA),
    ("gemma4_text", "blackwell"): (SDPA, SDPA),
    ("gemma4_text", "hopper"): (SDPA, SDPA),
    ("remote", "blackwell"): (FA4, SDPA),
    ("remote", "hopper"): (FA3, SDPA),
}


@pytest.mark.parametrize("collator", ["packed", "padded"])
@pytest.mark.parametrize(("family", "arch"), list(_EXPECTED), ids=[f"{f}-{a}" for f, a in _EXPECTED])
def test_the_resolved_backend_per_family_arch_and_collator(family, arch, collator):
    packed, padded = _EXPECTED[(family, arch)]
    assert _resolved(family, arch, collator) == (packed if collator == "packed" else padded)


@pytest.mark.parametrize(
    ("family", "arch", "request_label"),
    [
        pytest.param("gpt_neo", "blackwell", None, id="blackwell-None-gpt_neo"),
        pytest.param("gpt_neo", "blackwell", FA4, id="blackwell-flash_attention_4-gpt_neo"),
        pytest.param("gpt_neo", "hopper", None, id="hopper-None-gpt_neo"),
    ],
)
def test_a_legacy_class_table_refuses_a_flash_label_it_does_not_list(family, arch, request_label):
    """Without it the build fails on a bare ``KeyError``, once the checkpoint is fetched."""
    with _on(arch), pytest.raises(ValueError, match="lists only .* Set attn_implementation: flash_attention_2"):
        _resolve(_config(family), request_label)


def test_a_legacy_class_table_keeps_what_it_lists():
    with _on("blackwell"):
        assert _resolve(_config("gpt_neo"), FA2) == FA2
        assert _resolve(_config("gpt_neo"), EAGER) == EAGER


# Files that build attention through the attention interface hold no per-backend table.
@pytest.mark.parametrize("family", ["gptj", "falcon"])
def test_a_file_on_the_attention_interface_keeps_every_flash_label(family):
    assert attention_mod._attention_class_table(_config(family)) is None
    with _on("hopper"):
        assert _resolve(_config(family), None) == FA3


@pytest.mark.parametrize("label", [FA3, FA4])
def test_a_config_attention_dropout_refuses_a_kernel_that_drops_it(label):
    with _on("blackwell"), pytest.raises(ValueError, match="takes no attention dropout"):
        _resolve(_config("llama", attention_dropout=0.1), label)


@pytest.mark.parametrize("label", [FA3, FA4])
def test_gpt_j_attn_pdrop_refuses_a_kernel_that_drops_it(label):
    """GPT-J keeps its attention dropout as ``attn_pdrop`` and reaches FA3 and FA4 since transformers 5.24."""
    with _on("blackwell"), pytest.raises(ValueError, match="takes no attention dropout.*attn_pdrop=0.1"):
        _resolve(_config("gptj", attn_pdrop=0.1), label)


def test_a_config_attention_dropout_refuses_an_unset_pick_of_such_a_kernel():
    with _on("blackwell"), pytest.raises(ValueError, match="takes no attention dropout"):
        _resolve(_config("llama", attention_dropout=0.1), None)


@pytest.mark.parametrize("label", [FA2, SDPA, EAGER])
def test_a_config_attention_dropout_stands_on_a_backend_applying_it(label):
    with _on("blackwell"):
        assert _resolve(_config("llama", attention_dropout=0.1), label) == label


@pytest.mark.parametrize("label", [FA3, FA4])
def test_a_zero_attention_dropout_is_no_refusal(label):
    with _on("blackwell"):
        assert _resolve(_config("llama", attention_dropout=0.0), label) == label


@pytest.mark.parametrize(
    ("request_", "arch", "dtype"),
    [
        pytest.param(None, "blackwell", torch.bfloat16, id="None-blackwell-bf16"),
        pytest.param(None, "blackwell", torch.float32, id="None-blackwell-fp32"),
        pytest.param(None, "hopper", torch.bfloat16, id="None-hopper-bf16"),
        pytest.param(SDPA, "blackwell", torch.bfloat16, id="sdpa-blackwell-bf16"),
        pytest.param(SDPA, "blackwell", torch.float32, id="sdpa-blackwell-fp32"),
        pytest.param(SDPA, "hopper", torch.bfloat16, id="sdpa-hopper-bf16"),
        pytest.param(SDPA, "hopper", torch.float32, id="sdpa-hopper-fp32"),
        pytest.param(FA2, "blackwell", torch.bfloat16, id="flash_attention_2-blackwell-bf16"),
        pytest.param(FA2, "blackwell", torch.float32, id="flash_attention_2-blackwell-fp32"),
        pytest.param(FA2, "hopper", torch.bfloat16, id="flash_attention_2-hopper-bf16"),
        pytest.param(FA3, "blackwell", torch.bfloat16, id="flash_attention_3-blackwell-bf16"),
        pytest.param(FA3, "blackwell", torch.float32, id="flash_attention_3-blackwell-fp32"),
        pytest.param(FA3, "hopper", torch.bfloat16, id="flash_attention_3-hopper-bf16"),
        pytest.param(FA4, "blackwell", torch.bfloat16, id="flash_attention_4-blackwell-bf16"),
        pytest.param(FA4, "blackwell", torch.float32, id="flash_attention_4-blackwell-fp32"),
        pytest.param(FA4, "hopper", torch.bfloat16, id="flash_attention_4-hopper-bf16"),
        pytest.param("flex_attention", "blackwell", torch.bfloat16, id="flex_attention-blackwell-bf16"),
        pytest.param("flex_attention", "blackwell", torch.float32, id="flex_attention-blackwell-fp32"),
        pytest.param("flex_attention", "hopper", torch.bfloat16, id="flex_attention-hopper-bf16"),
        pytest.param("eager", "blackwell", torch.bfloat16, id="eager-blackwell-bf16"),
        pytest.param("eager", "blackwell", torch.float32, id="eager-blackwell-fp32"),
        pytest.param("eager", "hopper", torch.bfloat16, id="eager-hopper-bf16"),
    ],
)
@pytest.mark.parametrize("family", ["gemma2", "vaultgemma"])
def test_a_softcapped_model_never_resolves_to_sdpa(family, request_, arch, dtype):
    """SDPA would train without the softcap, and nothing downstream says so."""
    with _on(arch):
        resolved = _resolve(_config(family), request_, dtype=dtype)
    assert resolved != SDPA
    if dtype == torch.float32:
        assert resolved in ("flex_attention", "eager"), "FlashAttention is half-precision only"


def test_a_softcapped_sdpa_request_falls_back_to_flash_then_flex():
    """FA3 on Hopper, then FA2, flex, eager. Flex comes late because its compile path is unusable under EP."""
    config = _config("gemma2")
    with _on("hopper"):
        assert _resolve(config, SDPA) == FA3
        with patch.object(attention_mod, "_flash_build_imports", lambda _impl: False):
            assert _resolve(config, SDPA) == FA2
            with patch.object(attention_mod, "is_flash_attn_2_available", lambda: False):
                assert _resolve(config, SDPA) == "flex_attention"
    with _on("blackwell"):
        assert _resolve(config, SDPA) == FA2, "FA3 is a Hopper build: Blackwell falls back to FA2"


def test_a_softcapped_fallback_below_sm80_skips_flash_attention_2():
    """FA2 imports on any CUDA host and raises in its first forward below SM80; flex carries the softcap."""
    with _on("pre_ampere"):
        assert _resolve(_config("gemma2"), SDPA) == "flex_attention"


def test_a_softcapped_fallback_past_the_flash_head_cap_skips_flash_attention_2():
    """FA2 caps at head_dim 256 and would raise at the model build; flex carries the softcap."""
    config = _config("gemma2", head_dim=512)
    with _on("hopper"):
        assert (
            attention_mod.select_supported_attn_implementation(config, SDPA, SinksPolicy.NEUTRALIZED)
            == "flex_attention"
        )
        assert _resolve(config, SDPA) == "flex_attention"


def test_an_fp32_softcapped_flash_request_is_redirected_to_flex_by_name():
    """Naming SDPA would log a backend the run never takes."""
    with _on("hopper"), patch.object(attention_mod.logger, "warning") as warn:
        assert _resolve(_config("gemma2"), FA3, dtype=torch.float32) == "flex_attention"
    fp32_warnings = [call.args[0] for call in warn.call_args_list if "dtype=float32" in call.args[0]]
    assert fp32_warnings and "attn_implementation='flex_attention'" in fp32_warnings[0]


def test_the_softcap_refusal_is_keyed_on_the_softcap_not_the_family():
    """transformers' Gemma 2 class declares no SDPA support at all, so the toolkit's own refusal is read directly."""
    assert attention_mod.has_attention_logit_softcap(_config("gemma2"))
    assert not attention_mod.has_attention_logit_softcap(_config("gemma2", attn_logit_softcapping=None))


@pytest.mark.parametrize("family", ["gemma2", "gemma3_text"])
def test_fa4_survives_at_head_dim_128(family):
    """Gemma 2 and Gemma 3 at 27B have 128-wide heads, whose general kernel takes the softcap and the window."""
    with _on("blackwell"):
        assert _resolve(_config(family, head_dim=128), None) == FA4


def test_the_fa4_demotion_names_the_kernel_limit():
    """The warning is the only record of why a Gemma run lost FA4."""
    with _on("blackwell"), patch.object(attention_mod.logger, "warning") as warn:
        assert _resolve(_config("gemma2"), FA4) == FA2
    assert any("attention logit softcapping" in call.args[0] for call in warn.call_args_list)


@pytest.mark.parametrize("request_", [None, FA4], ids=["unset", "pinned_fa4"])
@pytest.mark.parametrize("family", ["gemma2", "vaultgemma", "gemma3_text"])
def test_a_deterministic_run_lands_a_softcapped_or_windowed_head_dim_256_model_on_fa2(family, request_, monkeypatch):
    """The dedicated-kernel refusal runs ahead of the deterministic-backward fallback, which names SDPA."""
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", "1")
    config = _config(family)
    # Premise: the deterministic-backward fallback's own condition holds.
    assert attention_mod.flash_attention_deterministic() and attention_mod.uses_fa4_dedicated_head_dim(config)
    with _on("blackwell"):
        assert _resolve(config, request_) == FA2


def test_a_window_declared_on_the_config_alone_refuses_the_dedicated_kernel():
    """A window on the config alone (Mistral-style) slides on every layer, so FA4's dedicated kernel refuses it."""
    config = _config("mistral", head_dim=256, sliding_window=32)
    assert getattr(config, "layer_types", None) is None
    with _on("blackwell"):
        assert _resolve(config, None) == FA2
        assert _resolve(_config("mistral", head_dim=256, sliding_window=None), None) == FA4


class _MlaConfig(PretrainedConfig):
    """An MLA config declaring its query/key width only as the nope and RoPE slices over a 64-wide head_dim."""

    model_type = "halo_test_mla"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.hidden_size, self.num_attention_heads, self.num_hidden_layers, self.head_dim = 2048, 16, 2, 64
        self.qk_nope_head_dim, self.qk_rope_head_dim = 192, 64


def test_an_mla_query_key_width_reaches_the_dedicated_kernel_gate():
    config = _MlaConfig()
    config.attn_logit_softcapping = 30.0
    assert attention_mod.fa4_dedicated_kernel_refusal(config) == "it takes no attention logit softcapping"
    config.qk_nope_head_dim = 64
    assert attention_mod.fa4_dedicated_kernel_refusal(config) is None


# MLA at a 256-wide query/key head: GLM-4.7-Flash's release widths (its defaults), DeepSeek-V3's classes at the same.
_LATENT_256 = {
    "glm4_moe_lite": {},
    "deepseek_v3": {"qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256},
}


@pytest.mark.parametrize("deterministic", ["0", "1"])
@pytest.mark.parametrize("request_", [None, FA4], ids=["unset", "pinned_fa4"])
@pytest.mark.parametrize("family", sorted(_LATENT_256))
def test_multi_head_latent_attention_at_head_dim_256_trains_on_fa2(family, request_, deterministic, monkeypatch):
    """FA2 as a precaution, pinned or not, deterministic or not; CP's kernel refuses FA4 on the same verdict."""
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", deterministic)
    config = _config(family, **_LATENT_256[family])
    assert attention_mod.uses_fa4_dedicated_head_dim(config)
    with _on("blackwell"), patch.object(attention_mod.logger, "warning") as warn:
        assert _resolve(config, request_) == FA2
    assert any("multi-head latent attention" in call.args[0] for call in warn.call_args_list)
    assert attention_mod.fa4_dedicated_kernel_refusal(config) == (
        "multi-head latent attention at this width stays on FA2 as a precaution"
    )
    assert not attention_mod.supports_fa4_backward(config)


@pytest.mark.parametrize("family", sorted(_LATENT_256))
def test_multi_head_latent_attention_keeps_fa4_at_other_widths(family):
    """At a 128-wide query/key head (64 + 64, Mistral4's) FA4's general kernel trains it."""
    config = _config(family, **{"qk_nope_head_dim": 64, "qk_rope_head_dim": 64, "v_head_dim": 128})
    with _on("blackwell"):
        assert _resolve(config, None) == FA4


def test_a_head_dim_256_model_without_a_latent_keeps_fa4():
    config = _config("qwen3_5_text")
    assert attention_mod.uses_fa4_dedicated_head_dim(config) and not has_latent_attention(config)
    with _on("blackwell"):
        assert _resolve(config, None) == FA4
    assert attention_mod.supports_fa4_backward(config)


def test_window_layers_are_read_off_layer_types():
    assert has_sliding_window_layers(_config("gemma3_text"))
    assert not has_sliding_window_layers(_config("gemma"))
    assert attention_mod.fa4_dedicated_kernel_refusal(_config("gemma3_text")) == "it takes no sliding-window attention"
    assert attention_mod.fa4_dedicated_kernel_refusal(_config("gemma")) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
