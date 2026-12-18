"""The low-precision weight caches follow the weight across every step of each optimizer build that runs on CPU. A step
that writes a parameter without advancing its ``_version`` (torch's fused kernels, a raw-pointer store) would leave the
forward on the first forward's quantization while the masters move."""

import ctypes
import gc
import weakref
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch
import torch.optim.optimizer as torch_optimizer
from torch import nn
from transformers import Trainer, TrainingArguments

from halo.kernels.lowp import deepgemm, quantization
from halo.kernels.lowp.quantization import WeightVersionCache, cached_fake_quant, fake_quant
from halo.kernels.lowp.spec import LowpSpec
from halo.optimizers import muon
from halo.trainers.construction.optimizer_selection import build_optimizer
from tests.common.grouped_gemm_layers import gemm_layer, routed_receive

BLOCK_AXIS = 1  # the contraction axis of an [E, K, N] expert bank
# nvfp4 round-trips eagerly on CPU, where mxfp8 would wait on an inductor compile.
QUANT_FORMAT = "nvfp4"
BANKS = ("gate_up_proj", "down_proj")
STEPS = 3


@pytest.fixture(autouse=True)
def step_post_hooks(monkeypatch):
    """An empty registry of global step post-hooks and caches that have registered none, so no case passes on a hook
    an earlier one registered."""
    hooks = OrderedDict()
    monkeypatch.setattr(torch_optimizer, "_global_optimizer_post_hooks", hooks)
    monkeypatch.setattr(quantization, "_steps_advance_cached_weight_versions", False, raising=False)
    return hooks


def _model(bank_dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    """An fp32 embedding registered first, as a model's is, then the two expert banks an EP layer holds outside FSDP2,
    then an fp32 norm. The grouped build splits by weight decay and dtype in registration order, so bf16 banks form a
    middle group between the embedding's and the no-decay norm's, as in a real model."""
    torch.manual_seed(0)
    model = nn.Module()
    model.embed_tokens = nn.Parameter(torch.randn(32, 64) * 0.05)
    model.gate_up_proj = nn.Parameter((torch.randn(4, 64, 128) * 0.05).to(bank_dtype))
    model.down_proj = nn.Parameter((torch.randn(4, 64, 64) * 0.05).to(bank_dtype))
    model.norm = nn.Parameter(torch.ones(64))
    return model


def _args(output_dir, optim: str) -> TrainingArguments:
    return TrainingArguments(
        output_dir=str(output_dir), use_cpu=True, optim=optim, learning_rate=1e-2, weight_decay=0.1, report_to="none"
    )


def _build(
    model,
    args,
    *,
    fp32_non_ep_params: bool = False,
    bf16_optimizer: bool = False,
    get_optimizer_cls_and_kwargs=Trainer.get_optimizer_cls_and_kwargs,
):
    return build_optimizer(
        model,
        args,
        [name for name, _ in model.named_parameters() if name != "norm"],
        bf16_optimizer=bf16_optimizer,
        config=SimpleNamespace(fp32_non_ep_params=fp32_non_ep_params),
        has_ep_layers=True,
        get_optimizer_cls_and_kwargs=get_optimizer_cls_and_kwargs,
    )


def _toolkit(optim: str, **knobs):
    def build(model, output_dir, monkeypatch):
        optimizer = _build(model, _args(output_dir, optim), **knobs)
        assert optimizer is not None, f"test premise: build_optimizer builds optim={optim!r} {knobs} itself"
        return optimizer

    return build


def _stock(model, output_dir, monkeypatch):
    """The base Trainer's own build, where ``build_optimizer`` returns None. Torch's fused AdamW stands in for any
    optimizer it builds whose kernel writes without advancing the counter, bitsandbytes' on CUDA among them."""
    args = _args(output_dir, "adamw_torch_fused")
    assert _build(model, args) is None, "test premise: build_optimizer leaves this optim to the base Trainer"
    optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(args, model)
    return optimizer_cls(list(model.parameters()), **optimizer_kwargs)


class _RawPointerSGD(torch.optim.Optimizer):
    """Writes each parameter through its data pointer, as bitsandbytes' CUDA kernels do, so a step leaves ``_version``
    where it was. It keeps no state."""

    def __init__(self, params, lr: float):
        super().__init__(params, {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is not None:
                    stepped = (param - group["lr"] * param.grad).contiguous()
                    ctypes.memmove(param.data_ptr(), stepped.data_ptr(), param.numel() * param.element_size())


def _bitsandbytes_stand_in(args, model):
    """``Trainer.get_optimizer_cls_and_kwargs`` for a bitsandbytes ``optim``, whose kernels run on CUDA only."""
    return _RawPointerSGD, {"lr": args.learning_rate}


class _TritonLaunch:
    """A ``kernel[grid](...)`` launch of one of Muon's Triton kernels, run in torch."""

    def __init__(self, store):
        self._store = store

    def __getitem__(self, grid):
        return self._store


def _momentum_store(m, g, u, momentum, n, skip, **constexprs):
    m_new = momentum * m.float() + g.float()
    m.copy_(m_new.to(m.dtype))
    u.copy_((momentum * m_new + g.float() if constexprs["NESTEROV"] else m_new).to(u.dtype))


def _decay_store(p, u, decay, n, seed, skip, **constexprs):
    # Through ``.data``: the Triton store leaves the parameter's version counter alone.
    p.data.copy_((p.float() * decay - u.float()).to(p.dtype))


def _muon(model, output_dir, monkeypatch):
    """Muon's Triton kernels run on CUDA only, so torch stores stand in for them."""
    monkeypatch.setattr(muon, "_momentum_nesterov_kernel", _TritonLaunch(_momentum_store))
    monkeypatch.setattr(muon, "_weight_decay_update_kernel", _TritonLaunch(_decay_store))
    return _toolkit("muon")(model, output_dir, monkeypatch)


# FlashAdamW builds on CUDA only; the GPU test_adamw_bf16 steps it through its builder.
BUILDS = {
    "grouped_adamw_torch_fused": _toolkit("adamw_torch_fused", fp32_non_ep_params=True),
    "grouped_adamw_torch": _toolkit("adamw_torch", fp32_non_ep_params=True),
    "grouped_raw_pointer": _toolkit(
        "adamw_8bit", fp32_non_ep_params=True, get_optimizer_cls_and_kwargs=_bitsandbytes_stand_in
    ),
    "grouped_sgd": _toolkit("sgd"),
    "adamw_bf16": _toolkit("adamw_torch_fused", bf16_optimizer=True),
    "muon": _muon,
    "stock_adamw_torch_fused": _stock,
}
BUILD_CASES = [
    *(pytest.param(build, torch.bfloat16, id=name) for name, build in BUILDS.items()),
    # A bf16: false run caches fp32 banks, which the grouped build's fused AdamW steps.
    pytest.param(BUILDS["grouped_adamw_torch_fused"], torch.float32, id="grouped_adamw_torch_fused-fp32_banks"),
]


def _step(model: nn.Module, optimizer) -> None:
    for param in model.parameters():
        param.grad = torch.randn_like(param)
    optimizer.step()


def _steps_served(model, optimizer, quantize, fresh_quantize, same):
    """Fill the caches as the first forward does, then step: after each step every bank's cache must serve the
    quantization of the stepped bank, under a version the step advanced."""
    name = type(optimizer).__name__
    for bank in BANKS:
        quantize(getattr(model, bank))
    for step in range(1, STEPS + 1):
        before = {bank: (fresh_quantize(getattr(model, bank)), getattr(model, bank)._version) for bank in BANKS}
        _step(model, optimizer)
        for bank, (quantized, version) in before.items():
            weight = getattr(model, bank)
            stepped = fresh_quantize(weight)
            assert not same(quantized, stepped), f"test premise: step {step} did not change {bank}'s quantization"
            assert same(quantize(weight), stepped), (
                f"{name}: after step {step} the cache served {bank} quantized from an older weight, so the "
                "low-precision forward trains on stale weights while the masters move"
            )
            assert weight._version > version, (
                f"{name}: step {step} left {bank}'s _version at {weight._version}, the key both weight caches read"
            )


@pytest.mark.parametrize(("build", "bank_dtype"), BUILD_CASES)
def test_cached_fake_quant_serves_the_stepped_weight(build, bank_dtype, tmp_path, monkeypatch):
    model = _model(bank_dtype)
    optimizer = build(model, tmp_path, monkeypatch)
    with torch.no_grad():
        _steps_served(
            model,
            optimizer,
            lambda w: cached_fake_quant(w, QUANT_FORMAT, BLOCK_AXIS),
            lambda w: fake_quant(w.detach().clone(), QUANT_FORMAT, BLOCK_AXIS),
            torch.equal,
        )


@pytest.mark.parametrize("fmt", deepgemm.DEEPGEMM_FORMATS)
@pytest.mark.parametrize(("build", "bank_dtype"), BUILD_CASES)
def test_deepgemm_weight_cast_serves_the_stepped_weight(build, bank_dtype, fmt, tmp_path, monkeypatch):
    """DeepGEMM's own Python casts run on CPU; its wheel ships in the Blackwell image only."""
    pytest.importorskip("deep_gemm.utils")
    model = _model(bank_dtype)
    optimizer = build(model, tmp_path, monkeypatch)
    _steps_served(
        model,
        optimizer,
        lambda w: deepgemm._quant_weight(w, fmt),
        lambda w: deepgemm._quant_weight(w, fmt, cacheable=False),
        lambda a, b: all(torch.equal(x, y) for x, y in zip(a, b, strict=True)),
    )


def test_one_hook_advances_each_cached_bank_once_a_fused_step(tmp_path, monkeypatch, step_post_hooks):
    """Fills and fused steps register one hook, which advances each cached bank's ``_version`` by one a step and leaves
    the uncached embedding's where torch's fused step left it. A cache built and never filled registers nothing, so a
    run without low precision steps unhooked."""
    WeightVersionCache()
    assert not step_post_hooks, "a cache holding no weight registered a step hook"
    model = _model()
    optimizer = BUILDS["grouped_adamw_torch_fused"](model, tmp_path, monkeypatch)
    groups = [
        {name for name, param in model.named_parameters() if any(param is held for held in group["params"])}
        for group in optimizer.param_groups
    ]
    assert groups == [{"embed_tokens"}, set(BANKS), {"norm"}], f"test premise: the grouped build made groups {groups}"
    for step in range(1, STEPS + 1):
        with torch.no_grad():
            for bank in BANKS:
                cached_fake_quant(getattr(model, bank), QUANT_FORMAT, BLOCK_AXIS)
        embedding = model.embed_tokens.detach().clone()
        versions = {name: param._version for name, param in model.named_parameters()}
        _step(model, optimizer)
        assert not torch.equal(embedding, model.embed_tokens.detach()), "test premise: the step left the embedding"
        advanced = {name: param._version - versions[name] for name, param in model.named_parameters()}
        assert advanced == {"embed_tokens": 0, "gate_up_proj": 1, "down_proj": 1, "norm": 0}, (
            f"fused step {step} advanced the versions by {advanced}"
        )
    assert len(step_post_hooks) == 1, f"{STEPS} fills and steps left {len(step_post_hooks)} step hooks registered"


def test_the_ep_layer_caches_the_parameter_the_optimizer_steps(tmp_path, monkeypatch):
    """The layer hands each bank to the cache through ``.to(compute dtype)``, the Parameter itself at the bank's dtype,
    so the entry is on the optimizer's own Parameter object and a fused step leaves the layer computing as it does with
    the cache off."""
    layer = gemm_layer("qwen3_moe", "ep2", "defaults")
    layer.set_lowp_compute(LowpSpec(precision="fp4"), weight_cacheable=True)
    optimizer = BUILDS["grouped_adamw_torch_fused"](layer, tmp_path, monkeypatch)
    banks = {id(param) for _, param in layer.expert_named_params()}
    tokens, experts, weights, counts = routed_receive(layer, 4)
    tokens = torch.randn_like(tokens)

    def compute(cache: str) -> torch.Tensor:
        monkeypatch.setenv("HALO_LOWP_WEIGHT_CACHE", cache)
        with torch.no_grad():
            return layer._compute_experts(tokens, experts, weights, torch.bfloat16, recv_counts=counts)

    compute("1")  # the first forward fills the cache
    previous = compute("0")
    for step in range(1, STEPS + 1):
        _step(layer, optimizer)
        uncached = compute("0")
        assert not torch.equal(previous, uncached), f"test premise: step {step} left the layer's output"
        assert torch.equal(compute("1"), uncached), f"after fused step {step} the layer computed on a stale bank"
        previous = uncached
    stepped = {id(param) for group in optimizer.param_groups for param in group["params"]}
    held = {id(weight) for weight in quantization._weight_dequant_cache.weights()} & stepped
    assert held == banks, f"the cache holds {len(held)} of the optimizer's {len(banks)} expert banks"


def test_a_step_advances_its_cached_weights_once_whichever_cache_holds_them(step_post_hooks):
    """``verify_finite_mxfp4_weights`` replaces the MXFP4 cache when a cast flagged a non-finite weight, which can be
    after the hook registered, so a later cache's weights advance too. A weight two caches hold, as DeepGEMM's MXFP4
    forward and FP8 dgrad casts hold a bank, advances once a step, and a cached weight the stepped optimizer does not
    hold keeps its version. A second optimizer's weights, and a group added after the first step, advance too."""
    weights = nn.ParameterDict(
        {
            name: nn.Parameter(torch.randn(4, 64, 64, dtype=torch.bfloat16))
            for name in ("late", "both", "other", "added")
        }
    )
    early = WeightVersionCache()
    for name in ("both", "other"):
        early.put(weights[name], weights[name]._version, "cast")
    assert len(step_post_hooks) == 1, "the early cache's first entry registered no step hook"
    late = WeightVersionCache()
    for name in ("late", "both", "added"):
        late.put(weights[name], weights[name]._version, "cast")
    first = torch.optim.AdamW([weights["late"], weights["both"]], lr=1e-2, fused=True)
    second = torch.optim.AdamW([weights["other"]], lr=1e-2, fused=True)

    def advanced(optimizer) -> dict[str, int]:
        versions = {name: weight._version for name, weight in weights.items()}
        _step(weights, optimizer)
        return {name: weight._version - versions[name] for name, weight in weights.items()}

    for step in range(1, STEPS + 1):
        by = advanced(first)
        assert by == {"late": 1, "both": 1, "other": 0, "added": 0}, f"fused step {step} advanced the versions by {by}"
    by = advanced(second)
    assert by == {"late": 0, "both": 0, "other": 1, "added": 0}, f"a second optimizer's step advanced them by {by}"
    first.add_param_group({"params": [weights["added"]]})
    by = advanced(first)
    assert by == {"late": 1, "both": 1, "other": 0, "added": 1}, f"a step after add_param_group advanced them by {by}"


def test_a_dropped_cache_frees_its_casts():
    """``verify_finite_mxfp4_weights`` drops the MXFP4 casts by dropping their cache, so the registry the step hook
    reads must keep neither a cache nor what it holds alive."""
    weight = nn.Parameter(torch.randn(4, 64, 64))
    cache, cast = WeightVersionCache(), torch.zeros(4, 64, 64)
    cache.put(weight, weight._version, cast)
    dropped = (weakref.ref(cache), weakref.ref(cast))
    del cache, cast
    gc.collect()
    assert all(ref() is None for ref in dropped), "a dropped cache or its cast outlived the last reference to it"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
