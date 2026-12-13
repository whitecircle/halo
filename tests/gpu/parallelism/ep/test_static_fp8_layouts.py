#!/usr/bin/env python
"""The static-FP8 Mistral Small 4 release layout (``tests/common/static_fp8.py``) under the layouts the cookbook lists
beside plain EP, which the EP=2 round trip (``test_static_fp8_roundtrip.py``) does not reach: EP x CP, EP x TP, pure
expert TP and EP x ETP.

Each layout loads the release and the bf16 converter's output of it (``convert_mistral4_bf16.py``) the same way. The
release must pass the lazy gate. A save of each taken before the first step must match the other bit for bit, and
neither may claim the release's ``quantization_config``. Both then train the same steps on the same rows, and the step
losses must agree.

    torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_static_fp8_layouts.py --layout ep2_cp2
    torchrun --nproc_per_node=4 tests/gpu/parallelism/ep/test_static_fp8_layouts.py --layout ep2_tp2
    torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_static_fp8_layouts.py --layout etp2
    torchrun --nproc_per_node=4 tests/gpu/parallelism/ep/test_static_fp8_layouts.py --layout ep2_etp2
"""

import argparse
import json
import math
import os
import shutil

import torch
from transformers import AutoTokenizer
from trl import SFTConfig

from halo.checkpoint.tools.fp8_dequant import run_dequant_conversion, static_fp8_rules
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.lazy_plan import is_lazy_loadable
from halo.model_loading.parallel.loader import load_distributed_model
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.checkpoint_io import safetensors_state_dict
from tests.common.datasets import create_sft_dataset
from tests.common.distributed import ensure_model_downloaded, shared_output_dir, world_all
from tests.common.harness import gpu_test_main
from tests.common.memory import cleanup_memory
from tests.common.models import QWEN3_0_6B
from tests.common.rank_log import log
from tests.common.static_fp8 import write_static_fp8
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, build_tiny_family_checkpoint
from tests.common.tolerances import TOL
from tests.common.training_checks import step_losses

# World size and the layout's ParallelismConfig fields. EP x CP shares its two ranks, as the merged-resume rows run it.
LAYOUTS = {
    "ep2_cp2": (2, {"ep_size": 2, "cp_size": 2}),
    "ep2_tp2": (4, {"ep_size": 2, "tp_size": 2}),
    "etp2": (2, {"ep_size": 1, "expert_tp_size": 2}),
    "ep2_etp2": (4, {"ep_size": 2, "expert_tp_size": 2}),
}
SEED = 42
STEPS = 2
BATCH_SIZE = 2
MAX_SEQ_LENGTH = 256

parser = argparse.ArgumentParser()
parser.add_argument("--layout", choices=sorted(LAYOUTS), required=True)
ARGS = parser.parse_args()
WORLD_SIZE, FIELDS = LAYOUTS[ARGS.layout]
CP = FIELDS.get("cp_size", 1) > 1


def _sft_config(output_dir: str) -> SFTConfig:
    return SFTConfig(
        output_dir=output_dir,
        max_steps=STEPS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=1e-5,
        lr_scheduler_type="constant",
        max_length=MAX_SEQ_LENGTH,
        bf16=True,
        gradient_checkpointing=False,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        logging_nan_inf_filter=False,
        dataloader_num_workers=0,
        dataloader_drop_last=True,
        seed=SEED,
    )


def _claims_quantization(directory: str) -> bool:
    with open(os.path.join(directory, "config.json")) as f:
        return "quantization_config" in json.load(f)


def _run(ctx, model_path: str, tokenizer, dataset, out_dir: str, save_dir: str) -> list[float]:
    """Load ``model_path`` under the layout, save it before any step, train ``STEPS`` steps; returns the step losses.
    A fresh ParallelismConfig per load, as it caches the expert groups it builds."""
    pc = ParallelismConfig(**FIELDS)
    model, _ = load_distributed_model(
        model_name_or_path=model_path,
        parallelism_config=pc,
        dtype=torch.bfloat16,
        # Ulysses CP runs the auto-selected flash attention, the rest eager.
        attn_implementation=None if CP else "eager",
        use_liger_kernel=False,
        trust_remote_code=True,
    )
    trainer = DistributedSFTTrainer(
        model=model,
        args=_sft_config(out_dir),
        train_dataset=dataset,
        processing_class=tokenizer,
        parallelism_config=pc,
    )
    ctx.on_teardown(trainer.cleanup_ep)
    trainer.save_model(save_dir)
    trainer.train()
    losses = step_losses(trainer)
    trainer.cleanup_ep()
    del trainer, model
    cleanup_memory()
    ctx.barrier()
    return losses


def _rank0_saves_match(release_save: str, converted_save: str) -> dict[str, bool]:
    release, converted = safetensors_state_dict(release_save), safetensors_state_dict(converted_save)
    differing = sorted(key for key in set(release) & set(converted) if not torch.equal(release[key], converted[key]))
    banks = [key for key in release if key.endswith(("experts.gate_up_proj", "experts.down_proj"))]
    log(f"saves: {len(release)} tensors, {len(banks)} expert banks, {len(differing)} differ {differing[:4]}")
    return {
        "saves_have_the_same_keys": set(release) == set(converted),
        "saves_hold_the_expert_banks": bool(banks),
        "release_save_equals_converted_save": not differing,
        "release_save_does_not_claim_fp8": not _claims_quantization(release_save),
    }


@gpu_test_main(exact_world_size=WORLD_SIZE, prefix=f"static_fp8_layouts_{ARGS.layout}")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    root = shared_output_dir(ctx)
    release = os.path.join(root, "mistral4_static_fp8")
    converted = os.path.join(root, "mistral4_bf16")

    ensure_model_downloaded(QWEN3_0_6B, ctx.rank)
    tokenizer = AutoTokenizer.from_pretrained(QWEN3_0_6B)
    if ctx.rank == 0:
        build_tiny_family_checkpoint(TINY_MOE_VLM_FAMILIES["mistral3"], release, tokenizer, SEED)
        write_static_fp8(release)
        shutil.rmtree(converted, ignore_errors=True)
        run_dequant_conversion(release, converted, tool="convert_mistral4_bf16", rules=static_fp8_rules)
    ctx.barrier()
    checks["lazy_gate_admits_the_release"] = is_lazy_loadable(release)
    dataset = create_sft_dataset(32, tokenizer, seed=SEED)

    log(f"--- {ARGS.layout}: the release ---")
    release_losses = _run(
        ctx, release, tokenizer, dataset, os.path.join(root, "out_release"), os.path.join(root, "save_release")
    )
    log(f"--- {ARGS.layout}: the converter's bf16 copy ---")
    converted_losses = _run(
        ctx, converted, tokenizer, dataset, os.path.join(root, "out_converted"), os.path.join(root, "save_converted")
    )
    log(f"step losses: release {release_losses}, converted {converted_losses}")
    checks["losses_finite"] = len(release_losses) == STEPS and all(math.isfinite(x) for x in release_losses)
    checks["release_losses_match_converted"] = len(release_losses) == len(converted_losses) and all(
        abs(a - b) <= TOL.parallel_vs_baseline_loss_abs for a, b in zip(release_losses, converted_losses, strict=True)
    )
    metrics["first_loss_release"] = release_losses[0] if release_losses else float("nan")
    metrics["first_loss_converted"] = converted_losses[0] if converted_losses else float("nan")

    verdict = [None]
    if ctx.rank == 0:
        verdict[0] = _rank0_saves_match(os.path.join(root, "save_release"), os.path.join(root, "save_converted"))
    torch.distributed.broadcast_object_list(verdict, src=0)
    checks |= verdict[0]
    checks = {name: world_all(ok, ctx.device) for name, ok in checks.items()}
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
