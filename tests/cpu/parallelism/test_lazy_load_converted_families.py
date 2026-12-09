#!/usr/bin/env python
"""The lazy loaders reproduce ``from_pretrained`` bitwise on every hub-converted family, with EP patching stubbed.
At ep2 a fan-in slices every source, or the second half reads garbage."""

import pytest
import torch
from transformers import AutoConfig
from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4ForCausalLM
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextForConditionalGeneration
from transformers.models.inkling2.modeling_inkling2 import Inkling2ForConditionalGeneration
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration
from transformers.models.step3p7.configuration_step3p7 import Step3p7Config
from transformers.models.step3p7.modeling_step3p7 import Step3p7ForConditionalGeneration

import halo.model_loading.parallel.ep as ep_lazy_loader
import halo.model_loading.parallel.lazy_plan as lazy_plan
from halo.checkpoint.reading import resolve_checkpoint_weights
from halo.distributed.expert_parallel.config import EPConfig
from halo.model_loading.parallel.ep import load_ep_model_lazy
from halo.model_loading.parallel.lazy_plan import is_lazy_loadable
from halo.models.moe.family_specs import expert_weight_roots
from tests.common.inkling2 import tiny_inkling2_config, tiny_inkling2_loop_config
from tests.common.models import (
    TINY_DSV4_CONFIG,
    TINY_GLM5_CONFIG,
    TINY_GLM5_VISION_CONFIG,
    TINY_STEP3P7_CONFIG,
    TINY_STEP3P7_VISION_CONFIG,
)
from tests.common.rosters import ep_layer_class_by_model_type

RUN_DTYPE = torch.bfloat16


def _glm5_next():
    config = Glm5NextConfig(text_config=dict(TINY_GLM5_CONFIG), vision_config=dict(TINY_GLM5_VISION_CONFIG))
    return Glm5NextForConditionalGeneration, Glm5NextForConditionalGeneration(config)


def _step3p7():
    config = Step3p7Config(text_config=dict(TINY_STEP3P7_CONFIG), vision_config=dict(TINY_STEP3P7_VISION_CONFIG))
    return Step3p7ForConditionalGeneration, Step3p7ForConditionalGeneration(config)


def _deepseek_v4():
    return DeepseekV4ForCausalLM, DeepseekV4ForCausalLM(DeepseekV4Config(**TINY_DSV4_CONFIG))


def _inkling2():
    return Inkling2ForConditionalGeneration, Inkling2ForConditionalGeneration(tiny_inkling2_config())


def _inkling2_loop():
    model = Inkling2LoopForConditionalGeneration(tiny_inkling2_loop_config())
    # Zero at init; the merged message queries are read back, so they hold distinct values.
    with torch.no_grad():
        model.model.language_model.message_input.query.normal_()
    return Inkling2LoopForConditionalGeneration, model


# model_type → (model class, tiny random-init instance) for the families with a tiny config.
_BUILDERS = {
    "glm5_next": _glm5_next,
    "step3p7": _step3p7,
    "deepseek_v4": _deepseek_v4,
    "inkling2": _inkling2,
    "inkling2_loop": _inkling2_loop,
}


def _lazy_converted_families() -> list[str]:
    registry = ep_layer_class_by_model_type()
    return sorted(
        mt
        for mt in _BUILDERS
        if (cls := registry.get(mt)) is not None
        and cls.FAMILY.hub_conversion_keys
        and cls.FAMILY.supports_lazy_loading
    )


# Their own hub-layout checkpoint is written by ``tests/gpu/parallelism/ep/test_lazy_load_inkling.py``.
_GPU_PINNED_MODEL_TYPES = frozenset({"inkling_mm_model"})


def test_every_lazy_converted_family_is_pinned_here_or_on_gpu():
    """A family declaring ``hub_conversion_keys`` without a builder would silently drop out of the oracle."""
    registry = ep_layer_class_by_model_type()
    declaring = {
        cls for cls in registry.values() if cls.FAMILY.hub_conversion_keys and cls.FAMILY.supports_lazy_loading
    }
    pinned = {registry[mt] for mt in (*_BUILDERS, *_GPU_PINNED_MODEL_TYPES)}
    assert declaring <= pinned, sorted(cls.__name__ for cls in declaring - pinned)


@pytest.fixture(scope="module", params=_lazy_converted_families())
def family(request, tmp_path_factory):
    torch.manual_seed(0)
    model_class, model = _BUILDERS[request.param]()
    path = tmp_path_factory.mktemp(f"{request.param}_hub_ckpt")
    model.to(RUN_DTYPE).save_pretrained(path)
    return request.param, model_class, str(path)


@pytest.fixture(autouse=True)
def _stub_ep_patching(monkeypatch):
    """EP patching needs DeepEP + process groups; the load itself does not."""
    monkeypatch.setattr(ep_lazy_loader, "apply_ep_layers", lambda model, *a, **k: model)


def _lazy(model_class, path: str, ep_size: int):
    ep_config = EPConfig(
        ep_size=ep_size, stage_world_size=ep_size, nvlink_domain_size=ep_size, experts_fsdp_managed=ep_size == 1
    )
    return load_ep_model_lazy(
        path,
        ep_config,
        AutoConfig.from_pretrained(path, trust_remote_code=False),
        dtype=RUN_DTYPE,
        trust_remote_code=False,
        model_class=model_class,
    )


@pytest.fixture(scope="module")
def reference(family):
    _, model_class, path = family
    model = model_class.from_pretrained(path, dtype=RUN_DTYPE)
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def _is_expert_key(key: str) -> bool:
    """No layer exists here to ask."""
    return key.rpartition(".")[2] in expert_weight_roots()


def _mismatches(lazy_sd: dict, reference: dict, expert_slice: slice | None = None) -> list[str]:
    """At the narrower dtype: the lazy loader casts float parameters and keeps buffers, ``from_pretrained`` the
    reverse, rounding one stored value."""
    bad = []
    for key, lazy in lazy_sd.items():
        expected = reference[key]
        if expert_slice is not None and _is_expert_key(key) and expected.dim() == 3:
            expected = expected[expert_slice]
        if lazy.is_floating_point() and lazy.dtype != expected.dtype:
            narrow = min(lazy.dtype, expected.dtype, key=lambda dt: torch.finfo(dt).bits)
            lazy, expected = lazy.to(narrow), expected.to(narrow)
        if lazy.shape != expected.shape or not torch.equal(lazy, expected):
            bad.append(key)
    return bad


def test_ep1_lazy_load_equals_from_pretrained(family, reference):
    model_type, model_class, path = family
    assert is_lazy_loadable(path)

    model = _lazy(model_class, path, ep_size=1)
    lazy_sd = model.state_dict()
    assert set(lazy_sd) == set(reference)
    assert not _mismatches(lazy_sd, reference)
    # FSDP2 refuses a mixed shard group; buffers stay untouched.
    off_dtype = [name for name, p in model.named_parameters() if p.is_floating_point() and p.dtype != RUN_DTYPE]
    assert not off_dtype, off_dtype
    assert not any(t.is_meta for t in lazy_sd.values())


def test_ep1_load_consumes_every_disk_key(family, caplog):
    """An unexpected-key warning means a tensor the reference loads and the lazy model leaves at its shell init."""
    _, model_class, path = family
    with caplog.at_level("WARNING", logger=lazy_plan.logger.name):
        _lazy(model_class, path, ep_size=1)
    unexpected = [
        record.getMessage() for record in caplog.records if "align to no model tensor" in record.getMessage()
    ]
    assert not unexpected, unexpected


def test_ep2_rank0_loads_the_first_expert_half_of_every_source(family, reference):
    _, model_class, path = family
    model = _lazy(model_class, path, ep_size=2)
    lazy_sd = model.state_dict()
    num_experts = next(v.shape[0] for k, v in reference.items() if _is_expert_key(k) and v.dim() == 3)
    sliced = [k for k, v in lazy_sd.items() if _is_expert_key(k) and v.dim() == 3]
    assert sliced and all(lazy_sd[k].shape[0] == num_experts // 2 for k in sliced)
    assert not _mismatches(lazy_sd, reference, expert_slice=slice(0, num_experts // 2))


def test_the_hub_layout_is_not_the_canonical_one(family):
    """Anti-vacuity: the equality went through the conversion rather than a plain key-for-key read."""
    _, model_class, path = family
    weight_map = resolve_checkpoint_weights(path).weight_map
    with torch.device("meta"):
        live = set(model_class.from_pretrained(path, device_map="meta", use_kernels=False).state_dict())
    assert set(weight_map) - live, "every disk key is a live key — nothing to convert"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
