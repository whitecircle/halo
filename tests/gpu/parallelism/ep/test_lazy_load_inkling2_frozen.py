#!/usr/bin/env python
"""Lazy EP loading of a release-layout checkpoint with frozen_quantized_experts: Inkling 2 or Inkling-2-Mini
(``--family inkling2_loop``, NVFP4 + MXFP8 experts) or Muse Spark's NVFP4 release (``--family muse_spark``: ModelOpt's
sidecars, a global scale per expert and gate/up half, bf16 experts on the first and last layers, fp32 router).
Each rank's banks hold its expert slice of the packed release tensors and dequantize to the reference weights, a float
layer holds its slice as parameters, every other tensor loads as from_pretrained loads it, the loss is the reference
model's, and a backward step trains what it should while the banks stay untouched: Inkling's expert adapters, and on
Spark (whose expert adapters are refused at config time) the parameters of its bf16 layers.

The reference is the same checkpoint with its experts dequantized to bf16, through from_pretrained."""

import argparse
from functools import partial
from typing import NamedTuple

import torch
from transformers import AutoConfig, MuseSparkForConditionalGeneration
from transformers.models.inkling2.modeling_inkling2 import Inkling2ForConditionalGeneration
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer, EPInkling2MoELayer
from halo.distributed.expert_parallel.families.muse_spark import EPMuseSparkMoELayer
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.ep import load_ep_model_lazy
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.muse_spark import apply_muse_spark_patches
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from halo.models.moe.family_specs import INKLING2, MUSE_SPARK
from tests.common.distributed import cleanup_dirs, shared_scratch_dir
from tests.common.harness import gpu_test_main
from tests.common.inkling2 import (
    TINY_INKLING2_LOOP_MXFP8_LAYERS,
    TINY_INKLING2_LOOP_TEXT,
    TINY_INKLING2_MXFP8_LAYERS,
    TINY_INKLING2_TEXT,
    write_tiny_inkling2_release,
)
from tests.common.memory import cleanup_memory
from tests.common.models import TINY_MUSE_SPARK_TEXT_CONFIG
from tests.common.muse_spark_release import TINY_MUSE_SPARK_FLOAT_LAYERS, write_tiny_muse_spark_release
from tests.common.rank_log import log
from tests.common.tolerances import TOL


class Family(NamedTuple):
    model_class: type
    ep_layer: type
    write: object
    apply_patches: object
    slots: tuple
    num_layers: int
    vocab: int
    # Each layer's expert format: "nvfp4", "mxfp8" or "bf16".
    formats: dict[int, str]
    # Inkling's expert adapters train over the banks; Spark refuses them over its banks at config time.
    expert_lora: bool
    fp32_router: bool


def _formats(num_layers: int, layers: frozenset[int], other: str, default: str) -> dict[int, str]:
    return {layer: other if layer in layers else default for layer in range(num_layers)}


FAMILIES = {
    "inkling2": Family(
        Inkling2ForConditionalGeneration,
        EPInkling2MoELayer,
        write_tiny_inkling2_release,
        apply_inkling2_patches,
        INKLING2.frozen_expert_slots,
        TINY_INKLING2_TEXT["num_hidden_layers"],
        TINY_INKLING2_TEXT["unpadded_vocab_size"],
        _formats(TINY_INKLING2_TEXT["num_hidden_layers"], TINY_INKLING2_MXFP8_LAYERS, "mxfp8", "nvfp4"),
        expert_lora=True,
        fp32_router=False,
    ),
    "inkling2_loop": Family(
        Inkling2LoopForConditionalGeneration,
        EPInkling2LoopMoELayer,
        partial(write_tiny_inkling2_release, loop=True),
        apply_inkling2_patches,
        INKLING2.frozen_expert_slots,
        TINY_INKLING2_LOOP_TEXT["num_hidden_layers"],
        TINY_INKLING2_LOOP_TEXT["unpadded_vocab_size"],
        _formats(TINY_INKLING2_LOOP_TEXT["num_hidden_layers"], TINY_INKLING2_LOOP_MXFP8_LAYERS, "mxfp8", "nvfp4"),
        expert_lora=True,
        fp32_router=False,
    ),
    "muse_spark": Family(
        MuseSparkForConditionalGeneration,
        EPMuseSparkMoELayer,
        write_tiny_muse_spark_release,
        apply_muse_spark_patches,
        MUSE_SPARK.frozen_expert_slots,
        TINY_MUSE_SPARK_TEXT_CONFIG["num_hidden_layers"],
        TINY_MUSE_SPARK_TEXT_CONFIG["vocab_size"],
        _formats(TINY_MUSE_SPARK_TEXT_CONFIG["num_hidden_layers"], TINY_MUSE_SPARK_FLOAT_LAYERS, "bf16", "nvfp4"),
        expert_lora=False,
        fp32_router=True,
    ),
}
parser = argparse.ArgumentParser()
parser.add_argument("--family", choices=sorted(FAMILIES), default="inkling2")
ARGS = parser.parse_args()
FAMILY = FAMILIES[ARGS.family]

SEED = 42
BATCH, SEQ = 2, 48
_EXPERTS_KEY = "model.language_model.layers.{layer}.mlp.experts.{weight}"


def _layer_index(name: str) -> int:
    return int(name.split(".layers.")[1].split(".")[0])


def run(ctx):
    # As every Halo load does (apply_family_patches); the lazy loader alone applies none.
    FAMILY.apply_patches()
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    device = ctx.device
    torch.cuda.set_device(device)
    release_dir = shared_scratch_dir(f"{ARGS.family}_frozen_release")
    reference_dir = shared_scratch_dir(f"{ARGS.family}_frozen_reference")
    if ctx.rank == 0:
        ctx.on_teardown(lambda: cleanup_dirs(release_dir, reference_dir))
        FAMILY.write(release_dir, reference_dir, seed=SEED)
    ctx.barrier()

    torch.manual_seed(SEED)
    input_ids = torch.randint(0, FAMILY.vocab, (BATCH, SEQ), device=device)

    reference = FAMILY.model_class.from_pretrained(reference_dir, dtype=torch.bfloat16).to(device)
    reference.train()
    ref_loss = reference(input_ids=input_ids, labels=input_ids).loss.item()
    reference_sd = {key: value.cpu() for key, value in reference.state_dict().items()}
    del reference
    cleanup_memory()
    metrics["ref_loss"] = ref_loss
    log(f"reference loss: {ref_loss:.6f}")

    pc = ParallelismConfig(
        ep_size=ctx.world_size,
        frozen_quantized_experts=True,
        ep_fp32_router=FAMILY.fp32_router,
        expert_lora=ExpertLoraSpec(r=8, alpha=16) if FAMILY.expert_lora else None,
    )
    model = load_ep_model_lazy(
        release_dir,
        pc.ep_config(),
        AutoConfig.from_pretrained(release_dir),
        dtype=torch.bfloat16,
        model_class=FAMILY.model_class,
        frozen_quantized_experts=True,
    )
    layers = {name: m for name, m in model.named_modules() if type(m) is FAMILY.ep_layer}
    checks["every_moe_layer_patched"] = len(layers) == FAMILY.num_layers
    checks["bank_kinds_follow_the_release"] = all(
        m.has_frozen_banks == (FAMILY.formats[_layer_index(name)] != "bf16") for name, m in layers.items()
    )

    formats_ok, banks_match = True, True
    for name, layer in layers.items():
        index = _layer_index(name)
        expected_format = FAMILY.formats[index]
        for slot in FAMILY.slots:
            want = reference_sd[_EXPERTS_KEY.format(layer=index, weight=slot.weight)][
                layer.expert_start : layer.expert_end
            ]
            if expected_format == "bf16":
                # Matmul convention [E, K, N] in the layer; the hub's [E, N, K].
                got = getattr(layer, slot.weight).detach().transpose(1, 2).cpu()
            else:
                bank = layer.build_frozen_bank(slot.weight)
                formats_ok &= bank.quant_format == expected_format
                got = bank.dequantize_linear().cpu()
            if not torch.equal(got, want):
                banks_match = False
                log(f"expert mismatch: layer {index} {slot.weight} experts {layer.expert_start}:{layer.expert_end}")
    checks["bank_formats_follow_the_release"] = formats_ok
    checks["experts_equal_the_reference_slice"] = banks_match

    expert_keys = {_EXPERTS_KEY.format(layer=i, weight=s.weight) for i in range(len(layers)) for s in FAMILY.slots}
    loaded = model.state_dict()
    others_match = True
    for key, value in reference_sd.items():
        if key in expert_keys:
            continue
        live = loaded.get(key)
        if live is None or not torch.equal(live.cpu().to(value.dtype), value):
            others_match = False
            log(f"non-expert mismatch or missing: {key}")
    checks["non_expert_tensors_match_reference"] = others_match
    packed_layers = {f".layers.{i}." for i, quant_format in FAMILY.formats.items() if quant_format != "bf16"}
    checks["no_bf16_expert_parameters_in_packed_layers"] = not any(
        name.endswith((".gate_up_proj", ".down_proj")) and any(layer in name for layer in packed_layers)
        for name, _ in model.named_parameters()
    )

    banks_before = {
        name: buffer.clone() for name, buffer in model.named_buffers() if "_frozen_" in name and buffer is not None
    }
    model.train()
    loss = model(input_ids=input_ids, labels=input_ids).loss
    metrics["frozen_loss"] = loss.item()
    checks["loss_matches_reference"] = abs(loss.item() - ref_loss) < TOL.parallel_vs_baseline_loss_abs
    log(f"frozen lazy loss: {loss.item():.6f}  |Δref| = {abs(loss.item() - ref_loss):.2e}")

    loss.backward()
    if FAMILY.expert_lora:
        trained = [getattr(layer, f"{slot.weight}_lora_B").grad for layer in layers.values() for slot in FAMILY.slots]
    else:
        trained = [
            getattr(layer, slot.weight).grad
            for name, layer in layers.items()
            if FAMILY.formats[_layer_index(name)] == "bf16"
            for slot in FAMILY.slots
        ]
    checks["trained_experts_receive_gradients"] = bool(trained) and all(
        grad is not None and grad.abs().max() > 0 for grad in trained
    )
    checks["banks_take_no_gradient"] = all(
        buffer.grad is None
        for layer in layers.values()
        for buffer in layer.buffers()
        if not buffer.is_floating_point()
    )
    with torch.no_grad():
        for param in model.parameters():
            if param.grad is not None:
                param.sub_(param.grad.to(param.dtype), alpha=1e-3)
    checks["a_step_leaves_the_banks_bit_identical"] = all(
        torch.equal(buffer.view(torch.uint8), banks_before[name].view(torch.uint8))
        for name, buffer in model.named_buffers()
        if name in banks_before
    ) and bool(banks_before)
    return {"checks": checks, "metrics": metrics}


main = gpu_test_main(min_world_size=2, prefix=f"lazy_load_{ARGS.family}_frozen")(run)

if __name__ == "__main__":
    main()
