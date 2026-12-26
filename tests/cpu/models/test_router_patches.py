#!/usr/bin/env python
"""Each patched router routes as the one transformers ships does in fp32, whatever the weight's dtype and under
autocast; LFM-2's and Mistral 4's, whose matmul the engines run in bf16, score those logits in fp32. A load patches a
router once and refuses one whose upstream signature moved."""

import copy
import functools
import inspect
import sys
from collections.abc import Callable
from dataclasses import dataclass, field

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.bailing_hybrid.configuration_bailing_hybrid import BailingHybridConfig
from transformers.models.bailing_hybrid.modeling_bailing_hybrid import BailingHybridTopkRouter
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4HashRouter, DeepseekV4TopKRouter
from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteTopkRouter
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextTopkRouter
from transformers.models.inkling2.modeling_inkling2 import Inkling2TopKRouter
from transformers.models.lfm2_moe.modeling_lfm2_moe import Lfm2MoePreTrainedModel, Lfm2MoeTopKRouter
from transformers.models.mistral4.modeling_mistral4 import Mistral4TopkRouter
from transformers.models.muse_spark.modeling_muse_spark import MuseSparkTopkRouter
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHTopkRouter
from transformers.models.step3p7.modeling_step3p7 import Step3p7PreTrainedModel, Step3p7TopKRouter

from halo.distributed.expert_parallel.parallelize import ep_claimed_blocks
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.families import lfm2, step3p7
from halo.models.families.bailing import patch_remote_bailing_router
from halo.models.moe.family_specs import LFM2, STEP3P7, MoEFamilySpec
from halo.models.router_precision import ensure_selection_bias_pinned
from tests.common.tiny_models import (
    TINY_BAILING_LING3_MLA_FAMILY,
    TINY_MOE_FAMILIES,
    TINY_MOE_VLM_FAMILIES,
    TinyFamily,
    config_only_module,
    tiny_family_model,
)
from tests.common.upstream_forwards import execute_module_again, upstream_forward

TOKENS = 1024
# Every score of a sigmoid router at this logit is under the floor (1e-20, or LFM-2's 1e-6) its renormalization adds.
_FLOORED_LOGIT = -85.0


@dataclass(frozen=True, eq=False)
class Case:
    """A router under one config, at the config level a release loads through. ``bf16_logits``: the matmul runs at the
    weight's dtype."""

    router: type
    family: TinyFamily
    overrides: dict = field(default_factory=dict)
    bf16_logits: bool = False

    @functools.cached_property
    def config(self):
        return tiny_family_model(self.family, overrides=self.overrides).config


# transformers' own Ling 3.0 class, which no EP layer claims.
_NATIVE_LING3 = TinyFamily(
    lambda overrides: config_only_module(
        BailingHybridConfig(num_experts=8, num_experts_per_tok=2, n_group=2, topk_group=1)
    )
)
_LFM2 = {"router": Lfm2MoeTopKRouter, "family": TINY_MOE_VLM_FAMILIES["lfm2_vl"], "bf16_logits": True}
_MISTRAL4 = {"router": Mistral4TopkRouter, "family": TINY_MOE_VLM_FAMILIES["mistral3"], "bf16_logits": True}
CASES = {
    "bailing_hybrid": Case(BailingHybridTopkRouter, _NATIVE_LING3),
    "deepseek_v4": Case(DeepseekV4TopKRouter, TINY_MOE_FAMILIES["deepseek_v4"]),
    "deepseek_v4_hash": Case(DeepseekV4HashRouter, TINY_MOE_FAMILIES["deepseek_v4"]),
    "glm4_moe_lite": Case(Glm4MoeLiteTopkRouter, TINY_MOE_FAMILIES["glm4_moe_lite"]),
    "glm5_next": Case(Glm5NextTextTopkRouter, TINY_MOE_FAMILIES["glm5_next"]),
    "inkling2": Case(Inkling2TopKRouter, TINY_MOE_FAMILIES["inkling2_text"]),
    "lfm2": Case(**_LFM2),
    "lfm2_no_bias": Case(**_LFM2, overrides={"use_expert_bias": False}),
    "lfm2_scaled": Case(**_LFM2, overrides={"norm_topk_prob": False, "routed_scaling_factor": 2.5}),
    "mistral4": Case(**_MISTRAL4),
    "mistral4_grouped": Case(**_MISTRAL4, overrides={"n_group": 4, "topk_group": 2, "routed_scaling_factor": 2.5}),
    "mistral4_unnormalized": Case(**_MISTRAL4, overrides={"norm_topk_prob": False}),
    "muse_spark": Case(MuseSparkTopkRouter, TINY_MOE_FAMILIES["muse_spark"]),
    "nemotron_h": Case(NemotronHTopkRouter, TINY_MOE_FAMILIES["nemotron_h"]),
    "step3p7": Case(Step3p7TopKRouter, TINY_MOE_FAMILIES["step3p7"]),
}


@pytest.fixture(params=sorted(CASES))
def case(request, monkeypatch) -> Case:
    # Off the patch an earlier test installed, and back on teardown.
    case = CASES[request.param]
    monkeypatch.setattr(case.router, "forward", upstream_forward(case.router))
    return case


def _router(case: Case, dtype: torch.dtype) -> nn.Module:
    """A router whose weight holds bf16 values, stored at ``dtype``."""
    config = case.config.get_text_config()
    torch.manual_seed(0)
    router = case.router(config)
    nn.init.normal_(router.weight, std=0.2)
    router.weight.data = router.weight.data.to(torch.bfloat16).to(dtype)
    if hasattr(router, "e_score_correction_bias"):
        nn.init.normal_(router.e_score_correction_bias, std=0.3)
    if hasattr(router, "tid2eid"):
        router.tid2eid.copy_(torch.rand(len(router.tid2eid), router.num_experts).argsort(-1)[:, : router.top_k])
    return router


def _hidden(router: nn.Module) -> torch.Tensor:
    return torch.randn((TOKENS, router.weight.shape[1]), generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)


def _route(forward: Callable, router: nn.Module, hidden: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """``(logits, weights, experts)``, with what the block passes its router beside the hidden states."""
    generator = torch.Generator().manual_seed(2)
    beside = {
        "expert_bias": 0.3 * torch.randn(router.num_experts, generator=generator),
        "input_ids": torch.randint(0, 32, hidden.shape[:1], generator=generator),
    }
    names = tuple(inspect.signature(forward).parameters)[2:]
    return forward(router, hidden, *(beside[name] for name in names))


def _upstream_scoring(case: Case, router: nn.Module, logits: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The upstream forward on ``logits`` upcast to fp32, handed to it through an identity weight."""
    scorer = copy.deepcopy(router)
    scorer.weight = nn.Parameter(torch.eye(router.num_experts))
    scorer.hidden_dim = router.num_experts
    return _route(upstream_forward(case.router), scorer, logits.float())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32_weight", "bf16_weight"])
@pytest.mark.parametrize("autocast", [False, True], ids=["plain", "autocast"])
@torch.no_grad()
def test_a_patched_router_routes_as_upstream_does_in_fp32(case, dtype, autocast):
    reference = _router(case, torch.float32)
    hidden = _hidden(reference)
    floored = torch.full((reference.num_experts,), _FLOORED_LOGIT)
    hidden[-1] = torch.linalg.pinv(reference.weight) @ floored
    router = _router(case, dtype)
    if case.bf16_logits:
        hidden = hidden.to(dtype)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            logits = F.linear(hidden, router.weight)
        expected = (logits, *_upstream_scoring(case, reference, logits)[1:])
    else:
        expected = _route(case.router.forward, reference, hidden.float())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        rounded = _route(case.router.forward, reference, hidden.float())
    assert not torch.equal(rounded[1].float(), expected[1]), "premise: upstream weighs otherwise under autocast"

    apply_family_patches(case.config, None)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        actual = _route(case.router.forward, router, hidden)
    assert actual[1].dtype == torch.float32
    for got, want in zip(actual, expected, strict=True):
        assert got.dtype == want.dtype and torch.equal(got, want)


def test_a_bf16_weight_takes_its_gradient_in_bf16(case):
    """The fp32 one rounded once, where the logits are fp32."""

    def gradient(dtype: torch.dtype) -> torch.Tensor:
        router = _router(case, dtype)
        _route(case.router.forward, router, _hidden(router).to(dtype))[1].square().sum().backward()
        return router.weight.grad

    expected = gradient(torch.float32)
    apply_family_patches(case.config, None)
    actual = gradient(torch.bfloat16)
    assert actual.dtype == torch.bfloat16 and actual.isfinite().all() and actual.abs().sum() > 0
    assert case.bf16_logits or torch.equal(actual, expected.to(torch.bfloat16))


@pytest.mark.parametrize("name", ["deepseek_v4", "lfm2", "mistral4", "step3p7"])
def test_a_bf16_model_runs_on_the_fp32_weights_its_routers_return(name):
    model = tiny_family_model(CASES[name].family).to(torch.bfloat16)
    apply_family_patches(model.config, None)
    logits = model(input_ids=torch.arange(3, 27)[None]).logits
    assert logits.dtype == torch.bfloat16 and logits.isfinite().all()


@pytest.mark.parametrize("level", ["root", "text"])
def test_a_load_of_either_config_level_installs_the_patch(case, level):
    apply_family_patches(case.config if level == "root" else case.config.get_text_config(), None)
    assert case.router.forward is not upstream_forward(case.router)


def _by_family_patches(case: Case) -> tuple[type, Callable[[], object]]:
    return case.router, lambda: apply_family_patches(case.config, None)


def _by_remote_hook(family: TinyFamily) -> tuple[type, Callable[[], object]]:
    """A release's own gate, patched as its module is imported and again on each later fetch of the class."""
    model = tiny_family_model(family)
    module = sys.modules[type(model).__module__]
    return type(ep_claimed_blocks(model)[0][1].gate), lambda: patch_remote_bailing_router(module)


PATCHED = {
    **{name: functools.partial(_by_family_patches, case) for name, case in CASES.items() if not case.overrides},
    "ling2_remote": functools.partial(_by_remote_hook, TINY_MOE_FAMILIES["bailing_moe"]),
    "ling3_remote": functools.partial(_by_remote_hook, TINY_BAILING_LING3_MLA_FAMILY),
}


@pytest.mark.parametrize("name", sorted(PATCHED))
def test_a_second_load_patches_nothing_and_a_moved_signature_is_refused(name, monkeypatch):
    router, install = PATCHED[name]()
    install()
    patched = router.forward
    install()
    assert router.forward is patched
    monkeypatch.setattr(router, "forward", lambda self, hidden_states, moved: None)
    with pytest.raises(RuntimeError, match="re-derive it on this release's code"):
        install()


@pytest.mark.parametrize(
    ("module", "base", "family"),
    [(lfm2, Lfm2MoePreTrainedModel, LFM2), (step3p7, Step3p7PreTrainedModel, STEP3P7)],
    ids=["lfm2", "step3p7"],
)
def test_importing_a_family_pins_its_bias(module, base: type, family: MoEFamilySpec, monkeypatch):
    """The offline tools load a model without its family patches."""
    monkeypatch.setattr(base, "_keep_in_fp32_modules_strict", None)
    execute_module_again(module.__name__)
    assert base._keep_in_fp32_modules_strict == list(family.balancing_slot.attrs)


def test_a_pinned_bias_joins_the_pins_a_class_declares():
    base = type("Base", (), {"_keep_in_fp32_modules_strict": ["norm"]})
    ensure_selection_bias_pinned(base, STEP3P7)
    ensure_selection_bias_pinned(base, STEP3P7)
    assert base._keep_in_fp32_modules_strict == ["norm", *STEP3P7.balancing_slot.attrs]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
