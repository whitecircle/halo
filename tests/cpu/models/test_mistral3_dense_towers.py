#!/usr/bin/env python
"""A dense text tower under the ``mistral3`` composite is no Mistral 4: Ministral 3 and Devstral Small 2 wrap
``ministral3``, Mistral Small 3.1 wraps ``mistral``. The family resolves through the tower, so neither has an EP layer.
A full-weight sync takes ``ministral3``, the tower both engines were measured on; online GRPO refuses the rest before
the load with a remedy that exists, the post-load gate and the adapter export say the same with the remedy that fits
each, and adapter sync refuses both. A llama-4 query scale counts as reading row positions, a vLLM server that skips it
is held to the scale's window, and packing isolation is the tower's own."""

from __future__ import annotations

import re
import types
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    Gemma4TextConfig,
    Ministral3Config,
    Ministral3ForCausalLM,
    Mistral3Config,
    Mistral3ForConditionalGeneration,
)

from halo.checkpoint.tools.adapter_merge import merge_peft_adapter
from halo.distributed.expert_parallel.families.mistral4 import EPMistral4MoELayer
from halo.distributed.expert_parallel.families.roster import ep_layer_classes_for_config
from halo.entrypoints.engine_adapter_export import export_engine_adapter
from halo.models.moe.config_fields import has_routed_experts
from halo.models.moe.family_specs import (
    MISTRAL4,
    attention_reads_row_positions,
    find_moe_family_spec_for_config,
    llama_4_query_scale_start,
    llama_4_scaling_beta,
)
from halo.models.segment_markers import packing_isolation_is_measured
from halo.trainers.grpo.rollout.engine_preflight import ServerRequirements, _llama_4_scale_refusal
from halo.trainers.grpo.rollout.weight_push import (
    dense_tower_refusal,
    reject_unsyncable_config,
    reject_unsyncable_model,
)
from halo.weight_sync.clients.base import ServerFlags
from halo.weight_sync.registry import resolve_weight_sync_client, rollout_backends
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG, TINY_MISTRAL4_CONFIG, TINY_PIXTRAL_VISION_CONFIG
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import word_level_tokenizer

# Where the llama-4 query scale starts: Ministral 3's original window, shrunk.
_WINDOW = 16
_DIMS = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
}
_DOC_LINK = re.compile(r"(agent-docs/[\w./-]+\.md)(?:#([\w-]+))?")


def _ministral3(beta: float = 0.1) -> Ministral3Config:
    config = Ministral3Config(**_DIMS, max_position_embeddings=16 * _WINDOW)
    config.rope_parameters = {
        **config.rope_parameters,
        "original_max_position_embeddings": _WINDOW,
        "llama_4_scaling_beta": beta,
    }
    return config


def _composite(text: dict) -> Mistral3Config:
    return Mistral3Config(text_config=text, vision_config=dict(TINY_PIXTRAL_VISION_CONFIG), spatial_merge_size=2)


def _ministral3_composite() -> Mistral3Config:
    return _composite({**_ministral3().to_dict(), "model_type": "ministral3"})


def _mistral_composite() -> Mistral3Config:
    return _composite({**_DIMS, "model_type": "mistral"})


def _mistral4_composite() -> Mistral3Config:
    return _composite({**TINY_MISTRAL4_CONFIG, "model_type": "mistral4"})


_DENSE_COMPOSITES = {"ministral3": _ministral3_composite, "mistral": _mistral_composite}


def _links_resolve(message: str) -> None:
    links = _DOC_LINK.findall(message)
    assert links, "the refusal names no page"
    for path, anchor in links:
        page = Path(REPO_ROOT, path).read_text(encoding="utf-8")
        if anchor:
            headings = {
                line.lstrip("#").strip().lower().replace(" ", "-")
                for line in page.splitlines()
                if line.startswith("#")
            }
            assert anchor in headings, f"{path} has no section #{anchor}"


@pytest.mark.parametrize("backend", rollout_backends())
def test_a_full_weight_sync_takes_the_measured_ministral3_tower(backend):
    reject_unsyncable_config(_ministral3_composite(), backend)
    assert dense_tower_refusal(_ministral3_composite()) is None


@pytest.mark.parametrize("backend", rollout_backends())
def test_an_unmeasured_dense_tower_under_the_mistral3_spelling_is_refused_before_the_load(backend):
    """Mistral Small 3.x: no engine row has run a sync into its ``mistral`` tower under the composite."""
    with pytest.raises(
        ValueError, match="no routed experts: its mistral text tower is dense, and no weight sync"
    ) as e:
        reject_unsyncable_config(_mistral_composite(), backend)
    message = str(e.value)
    assert "Train it offline" in message and "dense text checkpoint" not in message, (
        "the remedy must be one that exists"
    )
    _links_resolve(message)


@pytest.mark.parametrize("backend", rollout_backends())
@pytest.mark.parametrize("tower", sorted(_DENSE_COMPOSITES))
def test_adapter_sync_refuses_a_dense_tower_under_the_mistral3_spelling(tower, backend):
    """No engine row has served an adapter on either tower; the measured one names the full-weight sync instead."""
    with pytest.raises(ValueError, match=f"no routed experts: its {tower} text tower is dense") as refusal:
        reject_unsyncable_config(_DENSE_COMPOSITES[tower](), backend, adapter_sync=True)
    message = str(refusal.value)
    if tower == "ministral3":
        assert "no rollout_adapter_sync into" in message and "Set rollout_adapter_sync: false" in message, message
        assert "Train it offline" not in message, message
    else:
        assert "no weight sync into" in message and "Train it offline" in message, message
    _links_resolve(message)


def test_a_bare_dense_tower_under_a_family_spelling_is_not_called_wrapped():
    """Dense Gemma 4 ships a bare ``gemma4_text``, a spelling the Gemma 4 family claims."""
    config = Gemma4TextConfig(**TINY_GEMMA4_WIDE_HEAD_CONFIG, layer_types=["sliding_attention", "full_attention"])
    assert not has_routed_experts(config), "premise: the tower is dense"
    reason = dense_tower_refusal(config)
    assert reason is not None and "no routed experts: it is dense," in reason, reason
    assert "text tower" not in reason and "composite" not in reason, reason


@pytest.mark.parametrize("backend", rollout_backends())
@pytest.mark.parametrize("tower", sorted(_DENSE_COMPOSITES))
def test_the_loaded_model_is_gated_as_its_config_was(tower, backend):
    """The gate at the trainer's construction, for a caller that never ran the config gate."""
    torch.manual_seed(0)
    model = Mistral3ForConditionalGeneration(_DENSE_COMPOSITES[tower]())
    for adapter_sync in (False, True):
        try:
            reject_unsyncable_config(model.config, backend, adapter_sync=adapter_sync)
        except ValueError as config_refusal:
            with pytest.raises(ValueError) as refusal:
                reject_unsyncable_model(model, backend, adapter_sync=adapter_sync)
            assert str(refusal.value) == str(config_refusal), (adapter_sync, str(refusal.value))
            _links_resolve(str(refusal.value))
        else:
            reject_unsyncable_model(model, backend, adapter_sync=adapter_sync)


_TOWER_Q = r".*language_model\.layers\.\d+\.self_attn\.q_proj"


def _saved_adapter(tmp_path: Path):
    """A LoRA on the tower's q_proj of a tiny dense ``mistral3``, drawn away from its zero init and saved."""
    torch.manual_seed(0)
    model = Mistral3ForConditionalGeneration(_ministral3_composite())
    model.save_pretrained(tmp_path / "base")
    word_level_tokenizer().save_pretrained(tmp_path / "base")
    model.name_or_path = str(tmp_path / "base")
    peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=_TOWER_Q)).eval()
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_" in name:
                param.normal_(std=0.05)
    peft_model.save_pretrained(tmp_path / "saved")
    return peft_model


@pytest.mark.parametrize("backend", rollout_backends())
def test_the_export_of_an_adapter_on_a_dense_tower_is_refused_with_a_merge(tmp_path, backend):
    _saved_adapter(tmp_path)
    with pytest.raises(ValueError, match="no routed experts: its ministral3 text tower is dense") as refusal:
        export_engine_adapter(str(tmp_path / "saved"), str(tmp_path / "exported"), rollout_backend=backend)
    message = str(refusal.value)
    assert "merge_peft_adapters.py folds it into its base" in message and "Train it offline" not in message, message
    assert not (tmp_path / "exported").exists()


def test_the_merge_the_export_names_folds_the_adapter_into_the_dense_tower(tmp_path):
    peft_model = _saved_adapter(tmp_path)
    merge_peft_adapter(str(tmp_path / "saved"), str(tmp_path / "merged"), dtype=torch.float32, verbose=False)
    ids = torch.arange(3, 11).unsqueeze(0)
    with torch.no_grad():
        want = peft_model(input_ids=ids).logits
        merged = Mistral3ForConditionalGeneration.from_pretrained(tmp_path / "merged", dtype=torch.float32).eval()
        got = merged(input_ids=ids).logits
        base = Mistral3ForConditionalGeneration.from_pretrained(tmp_path / "base", dtype=torch.float32).eval()
        unmerged = base(input_ids=ids).logits
    assert not torch.allclose(unmerged, want, atol=1e-4), "premise: the adapter moves the logits"
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("backend", rollout_backends())
def test_the_plain_ministral3_tower_passes_and_the_mistral4_composite_is_not_called_dense(backend):
    """Devstral 2 123B ships a bare ``ministral3``. Mistral Small 4 is refused for its own reason where it is."""
    reject_unsyncable_config(_ministral3(), backend)
    try:
        reject_unsyncable_config(_mistral4_composite(), backend)
    except ValueError as refusal:
        assert "no routed experts" not in str(refusal)


@pytest.mark.parametrize(
    ("config", "family"),
    [
        (_ministral3_composite, None),
        (_mistral_composite, None),
        (_ministral3, None),
        (_mistral4_composite, MISTRAL4),
    ],
    ids=["ministral3-composite", "mistral-composite", "ministral3", "mistral4-composite"],
)
def test_the_tower_names_the_family_and_its_ep_layer(config, family):
    assert find_moe_family_spec_for_config(config()) is family
    assert ep_layer_classes_for_config(config()) == ([EPMistral4MoELayer] if family else [])


@pytest.mark.parametrize(
    ("config", "reads"),
    [
        (lambda: _ministral3(0.1), True),
        (lambda: _ministral3(0.0), False),
        (_ministral3_composite, True),
        (_mistral_composite, False),
        (_mistral4_composite, True),
        (lambda: None, False),
        (lambda: types.SimpleNamespace(model_type="qwen3"), False),
    ],
    ids=[
        "ministral3",
        "ministral3-beta-0",
        "ministral3-composite",
        "mistral-composite",
        "mistral4",
        "none",
        "no-rope",
    ],
)
def test_a_llama_4_query_scale_reads_row_positions(config, reads):
    """Devstral 2 123B's beta is 0, so its tower scales no query; Ministral 3's and Mistral 4's are 0.1."""
    assert attention_reads_row_positions(config()) is reads


def _logits(model, positions: torch.Tensor) -> torch.Tensor:
    ids = torch.arange(3, 11).unsqueeze(0)
    with torch.no_grad():
        return model(input_ids=ids, position_ids=positions.unsqueeze(0)).logits


# Fifteen windows on, the scale is 1 + beta * ln(16): 1.277 at beta 0.1.
_SHIFT = 15 * _WINDOW


@pytest.mark.parametrize(("beta", "moves"), [(0.1, True), (0.0, False)], ids=["beta-0.1", "beta-0"])
def test_a_document_shifted_past_the_window_scores_differently_under_the_scale(beta, moves):
    """The premise of the predicate: RoPE alone sees only relative distance, so a shifted row scores the same unless
    the tower scales queries by absolute position. Weights drawn wide, so attention is sharp enough to show it."""
    torch.manual_seed(0)
    model = Ministral3ForCausalLM(_ministral3(beta)).eval()
    model.config._attn_implementation = "eager"
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=0.5)
    assert llama_4_scaling_beta(model.config) == beta
    base = torch.arange(8)
    reference = _logits(model, base)
    gap = ((_logits(model, base + _SHIFT) - reference).abs().max() / reference.abs().max()).item()
    assert (gap > 1e-2) is moves and (gap < 1e-4 or moves), f"relative logit gap {gap:.3g}"


@pytest.mark.parametrize(
    ("config", "start"),
    [
        (_ministral3, _WINDOW),
        (lambda: _ministral3(0.0), None),
        (_ministral3_composite, _WINDOW),
        (_mistral_composite, None),
    ],
    ids=["ministral3", "ministral3-beta-0", "ministral3-composite", "mistral-composite"],
)
def test_the_scale_starts_at_the_original_window(config, start):
    assert llama_4_query_scale_start(config()) == start


def _flags(**served) -> ServerFlags:
    return ServerFlags(toolkit_image=True, engine_build="0.32.0", **served)


@pytest.mark.parametrize(
    ("scaled", "window", "refused"),
    [
        (False, 262144, True),
        (False, None, True),
        (False, _WINDOW, False),
        (False, _WINDOW + 1, True),
        (True, 262144, False),
        (None, 262144, False),
    ],
    ids=[
        "unscaled-past-the-window",
        "unscaled-unread-window",
        "unscaled-capped",
        "unscaled-one-past",
        "scaled",
        "unread",
    ],
)
def test_a_server_that_skips_the_scale_is_held_to_its_window(scaled, window, refused):
    """vLLM on a Ministral 3 config.json applies no llama-4 query scale, so the trainer and it part from the window on."""
    client_cls = resolve_weight_sync_client("vllm")
    flags = _flags(scales_llama_4_queries=scaled)
    found = _llama_4_scale_refusal(
        client_cls, flags, ServerRequirements(is_moe=False, llama_4_scale_start=_WINDOW), window
    )
    assert (found is not None) is refused, found
    if refused:
        assert f"--max-model-len {_WINDOW}" in found and "--config-format mistral" in found, found
    assert _llama_4_scale_refusal(client_cls, flags, ServerRequirements(is_moe=False), window) is None


def test_a_scale_with_no_start_in_the_rope_parameters_is_refused_by_name():
    """The tower's attention reads the start from ``rope_parameters`` alone, so nothing else may stand in for it."""
    config = _ministral3()
    del config.rope_parameters["original_max_position_embeddings"]
    with pytest.raises(ValueError, match="no original_max_position_embeddings in rope_parameters"):
        llama_4_query_scale_start(config)


@pytest.mark.parametrize(
    ("config", "measured"),
    [(_ministral3_composite, True), (_ministral3, True), (_mistral_composite, True), (_mistral4_composite, True)],
    ids=["ministral3-composite", "ministral3", "mistral-composite", "mistral4-composite"],
)
def test_packing_isolation_counts_a_measured_tower(config, measured):
    """``ministral3`` counts once its own row ran (tests/gpu/data/test_family_packing_isolation.py), wrapped or bare."""
    assert packing_isolation_is_measured(config()) is measured


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
