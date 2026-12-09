#!/usr/bin/env python
"""A composite whose tower refuses the run's attention label builds that tower on its class's default and the rest on
the label. Gemma 4 E2B and E4B carry an audio tower that takes eager alone, so one label for every sub-model would fail
their build on SDPA, the label every Gemma 4 run resolves to."""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from transformers import Gemma4Config, Gemma4ForConditionalGeneration
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

from halo.model_loading.checkpoint_coverage import from_pretrained_verified
from halo.model_loading.lazy_safetensors.meta_shell import build_config_meta_shell, instantiate_on_meta
from halo.model_loading.parallel import loader
from halo.models.attention import selection
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING, register_flex_sliding_attention
from tests.common.models import TINY_GEMMA4_AUDIO_CONFIG, TINY_GEMMA4_MOE_CONFIG, TINY_GEMMA4_VISION_CONFIG
from tests.common.parallelism import make_parallelism_config

META_FALLBACK = "from_pretrained(device_map='meta') failed"


def _config(*, audio: bool = True) -> Gemma4Config:
    """E2B's layout at tiny size: a dense text tower with per-layer inputs, a vision and an audio tower."""
    text = {**TINY_GEMMA4_MOE_CONFIG, "enable_moe_block": False}
    text["vocab_size_per_layer_input"] = text["vocab_size"]
    return Gemma4Config(
        text_config=text,
        vision_config=dict(TINY_GEMMA4_VISION_CONFIG),
        audio_config=dict(TINY_GEMMA4_AUDIO_CONFIG) if audio else None,
    )


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> str:
    directory = tmp_path_factory.mktemp("gemma4_audio")
    torch.manual_seed(0)
    Gemma4ForConditionalGeneration(_config()).save_pretrained(directory)
    return str(directory)


def _labels(model) -> dict:
    config = model.config
    return {"": config._attn_implementation} | {
        name: getattr(config, name)._attn_implementation
        for name in config.sub_configs
        if getattr(config, name) is not None
    }


def _tower_on_eager(label: str) -> dict:
    return {"": label, "text_config": label, "vision_config": label, "audio_config": "eager"}


@pytest.mark.parametrize("requested", ["sdpa", None], ids=["pinned_sdpa", "unpinned"])
def test_the_policy_load_builds_the_audio_tower_on_eager(checkpoint, requested, caplog):
    """The whole-model path a single GPU or plain FSDP2 takes, placed on CPU in place of the local GPU."""
    with (
        caplog.at_level(logging.INFO, logger=selection.__name__),
        patch.object(loader, "get_local_rank", lambda: "cpu"),
        patch.object(loader, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: MagicMock())),
    ):
        model, _ = loader.load_distributed_model(
            checkpoint,
            make_parallelism_config(world_size=1, gpus_per_node=1),
            torch.bfloat16,
            trust_remote_code=False,
            attn_implementation=requested,
        )

    assert _labels(model) == _tower_on_eager("sdpa")
    assert model.model.audio_tower.config._attn_implementation == "eager"
    assert "The audio_config tower of Gemma4Config takes no attn_implementation='sdpa'" in caplog.text
    with torch.no_grad():
        logits = model(input_ids=torch.randint(0, TINY_GEMMA4_MOE_CONFIG["vocab_size"], (1, 9))).logits
    assert torch.isfinite(logits).all()


def _from_pretrained(checkpoint, config, label):
    return from_pretrained_verified(
        Gemma4ForConditionalGeneration, checkpoint, config=config, dtype=torch.bfloat16, attn_implementation=label
    )


def _meta(checkpoint, config, label):
    return instantiate_on_meta(
        checkpoint,
        Gemma4ForConditionalGeneration,
        config,
        torch.bfloat16,
        trust_remote_code=False,
        attn_implementation=label,
    )


def _config_shell(checkpoint, config, label):
    return build_config_meta_shell(
        Gemma4ForConditionalGeneration, config, torch.bfloat16, trust_remote_code=False, attn_implementation=label
    )


# The label a CUDA load builds Gemma 4 with in place of sdpa; transformers checks SDPA support for it as for sdpa.
@pytest.mark.parametrize("label", ["sdpa", SDPA_FLEX_SLIDING])
@pytest.mark.parametrize("build", [_from_pretrained, _meta, _config_shell], ids=lambda build: build.__name__)
def test_every_build_seam_builds_the_tower_on_its_default(checkpoint, build, label, caplog):
    """The policy, frozen and trainer-path loads build through these, as do the EP, PP and keyed-init shells."""
    register_flex_sliding_attention()
    with caplog.at_level(logging.WARNING):
        model = build(checkpoint, _config(), label)

    assert _labels(model) == _tower_on_eager(label)
    assert META_FALLBACK not in caplog.text, "the meta shell must come from from_pretrained, not its config fallback"


def test_a_model_without_the_tower_keeps_one_label(checkpoint):
    """26B-A4B's layout: nothing refuses SDPA, so every sub-model takes the run's label."""
    model = _config_shell(checkpoint, _config(audio=False), "sdpa")

    assert _labels(model) == {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa"}


def test_a_decoder_refusing_the_label_still_fails_the_build(checkpoint, monkeypatch):
    """Only a tower moves; a decoder silently built on eager would train every token on the slower kernel."""
    monkeypatch.setattr(Gemma4TextModel, "_supports_sdpa", False)

    with pytest.raises(ValueError, match="Gemma4TextModel does not support"):
        _from_pretrained(checkpoint, _config(), "sdpa")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
