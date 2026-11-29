#!/usr/bin/env python
"""After the FA4 warm-up a first step compiles no kernel, whichever variant of the warmed calls it reaches.

FA4 keys a forward on whether it writes the log-sum-exp (only for inputs that need a gradient) and on the sink, and its
SM100 backward on whether it packs the query heads of a KV head, a per-call choice from the batch shape and SM count,
and on whether the longest row fits one tile.
Each case runs rows that reach one variant and diffs FA4's JIT caches across them.
"""

import time
from collections.abc import Callable
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM

from halo.hardware import is_blackwell_gpu
from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env
from halo.models.attention.backend_setup import patch_transformers_flash_varlen_int_seqlen, warm_fa4_kernels
from halo.models.attention.gpt_oss_sinks import SinksPolicy, apply_sinks_policy
from tests.common.flex_sliding import train_row
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

FA4 = "flash_attention_4"
WINDOW = 256
# Each document stays above FA4's 128-row tile and, times the head ratio, its query tile.
ROWS = ([600], [200], [300, 160, 200], [200, 140])
# The longest row fits one 128-row tile, which keys FA4's single-block backward.
SHORT_ROWS = ([100], [100, 60])
# At 16 query and 8 KV heads FA4's backward packs these on a B300 and leaves the rows above unpacked.
PACKED_ROWS = ([4096], [2048, 2048])
GQA = {
    "vocab_size": 1024,
    "hidden_size": 256,
    "intermediate_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
}
GPT_OSS = {
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 64,
    "sliding_window": 128,
    "num_hidden_layers": 2,
    "layer_types": ["sliding_attention", "full_attention"],
}
CACHES = ("_flash_attn_fwd", "_flash_attn_bwd", "_bwd_preprocess", "_bwd_postprocess_convert")


def _train(rows) -> Callable[[torch.nn.Module], None]:
    def run(model: torch.nn.Module) -> None:
        for lengths in rows:
            train_row(model, lengths)

    return run


def _no_grad(model: torch.nn.Module) -> None:
    for lengths in ROWS:
        train_row(model, lengths, train=False)


def _reentrant_checkpointing(model: torch.nn.Module) -> None:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    try:
        _train(ROWS)(model)
    finally:
        model.gradient_checkpointing_disable()


def _frozen_first_layer(model: torch.nn.Module) -> None:
    """A frozen base training a later layer alone, as LoRA on a subset does: the first attention takes no gradient."""
    trainable = {name: p.requires_grad for name, p in model.named_parameters()}
    model.requires_grad_(False)
    model.model.layers[-1].self_attn.q_proj.requires_grad_(True)
    try:
        _train(ROWS)(model)
    finally:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(trainable[name])


STEPS = {
    "train": _train(ROWS),
    "no_grad": _no_grad,
    "reentrant_checkpointing": _reentrant_checkpointing,
    "frozen_first_layer": _frozen_first_layer,
    "packed_backward": _train(PACKED_ROWS),
    "short_rows": _train(SHORT_ROWS),
}


def _gpt_oss_trainable_sinks() -> torch.nn.Module:
    """A trainable sink reaches FA4 through the sink-less kernel and its rescale, a frozen one with the sink."""
    model = tiny_family_model(TINY_MOE_FAMILIES["gpt_oss"], overrides=GPT_OSS)
    apply_sinks_policy(model, model.config, policy=SinksPolicy.TRAINABLE, attn_implementation=FA4)
    return model


MODELS: dict[str, tuple[Callable[[], torch.nn.Module], tuple[str, ...]]] = {
    "gqa": (lambda: LlamaForCausalLM(LlamaConfig(**GQA)), tuple(STEPS)),
    "gqa_window": (lambda: MistralForCausalLM(MistralConfig(**GQA, sliding_window=WINDOW)), tuple(STEPS)),
    "gpt_oss_trainable_sinks": (_gpt_oss_trainable_sinks, ("train", "no_grad", "short_rows")),
}


def _jit_keys(interface) -> dict[str, set]:
    """In-memory key set of each FA4 JIT cache (persistent hits populate it too)."""
    return {name: set(getattr(interface, name).compile_cache.cache) for name in CACHES}


def _added(after: dict[str, set], before: dict[str, set]) -> dict[str, set]:
    return {cache: after[cache] - before[cache] for cache in CACHES if after[cache] - before[cache]}


def check_fa4_compiles_nothing_after_the_warmup(name: str) -> None:
    import flash_attn.cute as cute  # noqa: PLC0415 - optional Blackwell-only dependency

    build, steps = MODELS[name]
    torch.manual_seed(0)
    model = build().cuda().to(torch.bfloat16).train()
    model.config._attn_implementation = FA4
    before = _jit_keys(cute.interface)
    start = time.perf_counter()
    warm_fa4_kernels(model, dtype=torch.bfloat16)
    seconds = time.perf_counter() - start
    warmed = _jit_keys(cute.interface)
    log(f"  [{name}] warm-up {seconds:.1f}s, {sum(len(keys) for keys in _added(warmed, before).values())} keys")
    heuristic = cute.interface._bwd_pack_gqa_heuristic
    packs: list[bool] = []

    def recorded_heuristic(*args, **kwargs) -> bool:
        packs.append(heuristic(*args, **kwargs))
        return packs[-1]

    compiled = {}
    with patch.object(cute.interface, "_bwd_pack_gqa_heuristic", recorded_heuristic):
        for step in steps:
            keys = _jit_keys(cute.interface)
            packs.clear()
            STEPS[step](model)
            torch.cuda.synchronize()
            if step == "packed_backward":
                assert any(packs), f"no backward packed on {torch.cuda.get_device_name()}: {packs}"  # Premise.
            added = _added(_jit_keys(cute.interface), keys)
            if added:
                compiled[step] = {cache: len(new) for cache, new in added.items()}
                log(f"  [{name}] {step} compiled after the warm-up: {added}")
    assert not compiled, f"compiled after the warm-up: {compiled}"


@gpu_test_main(exact_world_size=1, prefix="fa4_warmup_variants")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    if not is_blackwell_gpu():
        log("  skipped: FlashAttention 4 needs a Blackwell GPU")
        return {"checks": checks}
    ensure_fa4_kernel_cache_env()
    patch_transformers_flash_varlen_int_seqlen()
    for name in MODELS:
        record_check(
            checks,
            f"{name}_fa4_compiles_nothing_after_the_warmup",
            lambda name=name: check_fa4_compiles_nothing_after_the_warmup(name),
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
