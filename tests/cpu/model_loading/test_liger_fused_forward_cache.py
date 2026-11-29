#!/usr/bin/env python
"""The fused-loss forward hands its backbone the cache under the name the backbone's forward takes: ``cache`` on a family
transformers ships, which then warns of no deprecated name, and ``past_key_values`` on remote code, whose forward would
take a ``cache=`` into ``**kwargs`` and run the continuation uncached."""

import copy
import warnings
from types import MethodType

import pytest
import torch

from halo.model_loading.liger.cross_entropy import build_lce_forward
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from tests.common.tiny_models import TINY_BAILING_LING3_MLA_FAMILY, TINY_MOE_FAMILIES, tiny_family_model

_FUSED_SPECS = {model_type: spec for spec in LIGER_FAMILY_SPECS if spec.causal_lm for model_type in spec.model_types}
_NATIVE_FUSED = sorted(
    model_type
    for model_type, family in TINY_MOE_FAMILIES.items()
    if model_type in _FUSED_SPECS and not family.trust_remote_code
)
# A continuation past a cached prefix: the cache changes what every continuation position attends to.
_PREFIX, _LENGTH = 8, 12


def _tiny(family) -> torch.nn.Module:
    torch.manual_seed(0)
    model = tiny_family_model(family)
    model.config._attn_implementation = "eager"
    return model


def _ids(model) -> torch.Tensor:
    vocab = model.config.get_text_config().vocab_size
    return torch.randint(3, vocab, (1, _LENGTH), generator=torch.Generator().manual_seed(1))


def test_the_native_roster_is_not_empty():
    assert _NATIVE_FUSED


@pytest.mark.parametrize("model_type", _NATIVE_FUSED)
def test_a_native_backbone_takes_the_cache_without_a_deprecated_name(model_type):
    spec = _FUSED_SPECS[model_type]
    model = _tiny(TINY_MOE_FAMILIES[model_type])
    model.forward = MethodType(build_lce_forward(spec.router_aux_loss_in_head, spec.fp32_logits), model)
    ids = _ids(model)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Unfused scoring: Liger's kernel needs a GPU, and the backbone call is the same.
        model.train()(input_ids=ids, labels=ids, skip_logits=False)
        with torch.no_grad():
            cache = model.eval()(input_ids=ids[:, :_PREFIX], use_cache=True).cache
            continued = model(input_ids=ids[:, _PREFIX:], cache=cache, use_cache=True).cache
    deprecated = [
        str(w.message) for w in caught if issubclass(w.category, FutureWarning) and "past_key_values" in str(w.message)
    ]
    assert not deprecated, deprecated
    assert continued.get_seq_length() == _LENGTH, "the continuation did not extend the prefix's cache"


@pytest.mark.parametrize("name", ["cache", "past_key_values"])
@pytest.mark.parametrize(
    "family", [TINY_MOE_FAMILIES["bailing_moe"], TINY_BAILING_LING3_MLA_FAMILY], ids=["ling_2", "ling_3"]
)
def test_a_remote_code_backbone_continues_the_cache_it_is_handed(family, name):
    """``cache`` is the name transformers' ``generate`` hands a model's forward."""
    model = _tiny(family).eval()
    stock = type(model).forward
    ids = _ids(model)
    continuation = ids[:, _PREFIX:]
    with torch.no_grad():
        cache = model.model(input_ids=ids[:, :_PREFIX], use_cache=True).cache
        expected = stock(model, input_ids=continuation, past_key_values=copy.deepcopy(cache), use_cache=True).logits
        uncached = stock(model, input_ids=continuation, use_cache=True).logits
        model.forward = MethodType(build_lce_forward(), model)
        fused = model(input_ids=continuation, use_cache=True, **{name: copy.deepcopy(cache)})
    assert not torch.equal(expected, uncached), "premise: the prefix's cache moves the continuation"
    # Ling's own head casts its logits to fp32.
    torch.testing.assert_close(fused.logits.float(), expected, rtol=0, atol=0)
    assert fused.cache.get_seq_length() == _LENGTH, "the forward returned no cache continuing the prefix"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
