#!/usr/bin/env python
"""A static-FP8 Mistral Small 4 release (the ``mistralai/Mistral-Small-4-119B-2603`` layout) through the whole EP=2
life of a run: lazy load decoded to bf16, train with a checkpoint, resume from it, gathered save, then a stock
``from_pretrained``. A sharded EP save is left out: the composite's hub-namespace renames refuse it whatever the source
(``reject_unmergeable_ep_sharded_save``). Then the same release with one expert scale dropped, which
the lazy gate refuses and the run must refuse too: its ``from_pretrained`` route must not train on fp8 expert values.

No save may carry the release's ``quantization_config``: the resume would refuse its own checkpoint, and a stock load
would build an FP8 quantizer for a bf16 file. Each save's ``config.json`` is checked, and the stock reload's loss must
match the EP model's.

    torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_static_fp8_roundtrip.py
"""

import json
import math
import os
import shutil

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText, AutoTokenizer
from trl import SFTConfig

from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.lazy_plan import is_lazy_loadable
from halo.model_loading.parallel.loader import load_distributed_model
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.checkpoint_io import fixed_batch_loss
from tests.common.datasets import create_sft_dataset
from tests.common.distributed import ensure_model_downloaded, shared_output_dir, world_all
from tests.common.ep_reference import random_token_batch
from tests.common.harness import gpu_test_main
from tests.common.memory import cleanup_memory
from tests.common.models import QWEN3_0_6B
from tests.common.rank_log import log
from tests.common.static_fp8 import write_static_fp8
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, build_tiny_family_checkpoint
from tests.common.tolerances import TOL
from tests.common.training_checks import step_losses

SEED = 42
SAVE_AT_STEP = 2
TOTAL_STEPS = 4
MAX_SEQ_LENGTH = 256


def _sft_config(output_dir: str, max_steps: int, save_at: int | None) -> SFTConfig:
    return SFTConfig(
        output_dir=output_dir,
        max_steps=max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        learning_rate=1e-5,
        lr_scheduler_type="constant",
        max_length=MAX_SEQ_LENGTH,
        bf16=True,
        gradient_checkpointing=False,
        logging_steps=1,
        eval_strategy="no",
        save_strategy="steps" if save_at else "no",
        save_steps=save_at or 0,
        report_to=[],
        logging_nan_inf_filter=False,
        dataloader_num_workers=0,
        dataloader_drop_last=True,
        remove_unused_columns=False,
        seed=SEED,
    )


# The quantization guard's refusal of a static-FP8 release outside the lazy EP loader
# (halo/model_loading/quantization_routes.py).
UNDECODED_FP8_REFUSAL = "which only the lazy EP loader decodes, and this load does not go through it"


def _load(model_path: str, pc, *, preserve_checkpoint_precision: bool = False):
    model, _ = load_distributed_model(
        model_name_or_path=model_path,
        parallelism_config=pc,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        use_liger_kernel=False,
        trust_remote_code=True,
        preserve_checkpoint_precision=preserve_checkpoint_precision,
    )
    return model


def _trainer(model_path: str, pc, tokenizer, dataset, config, *, preserve_checkpoint_precision: bool = False):
    model = _load(model_path, pc, preserve_checkpoint_precision=preserve_checkpoint_precision)
    return DistributedSFTTrainer(
        model=model, args=config, train_dataset=dataset, processing_class=tokenizer, parallelism_config=pc
    )


def _claims_quantization(directory: str) -> bool:
    with open(os.path.join(directory, "config.json")) as f:
        return "quantization_config" in json.load(f)


def _without_one_expert_scale(source: str, broken: str) -> str:
    """The release with one bank's ``_scale_inv`` gone, which the lazy gate refuses."""
    shutil.copytree(source, broken)
    index = os.path.join(broken, "model.safetensors.index.json")
    for name in sorted(os.listdir(broken)):
        if not name.endswith(".safetensors"):
            continue
        state = load_file(os.path.join(broken, name))
        dropped = [key for key in state if key.endswith("experts.down_proj_scale_inv")][:1]
        for key in dropped:
            del state[key]
        save_file(state, os.path.join(broken, name), metadata={"format": "pt"})
        if dropped and os.path.exists(index):
            with open(index) as f:
                weight_map = json.load(f)
            weight_map["weight_map"].pop(dropped[0])
            with open(index, "w") as f:
                json.dump(weight_map, f)
    return broken


def _rank0_reload(gathered_dir: str, ids, labels, ep_loss: float) -> dict:
    """Rank 0 alone; the verdict travels as data, since a rank-local raise would leave the peer in a collective."""
    reloaded = AutoModelForImageTextToText.from_pretrained(
        gathered_dir, dtype=torch.bfloat16, attn_implementation="eager"
    )
    reloaded = reloaded.to(ids.device).eval()
    reload_loss = fixed_batch_loss(reloaded, ids, labels)
    log(f"EP loss {ep_loss:.6f} vs stock reload of the save {reload_loss:.6f} (|Δ|={abs(reload_loss - ep_loss):.2e})")
    return {
        "checks": {
            "stock_reload_builds_no_quantizer": getattr(reloaded, "hf_quantizer", None) is None,
            "stock_reload_loss_matches_ep": abs(reload_loss - ep_loss) < TOL.parallel_vs_baseline_loss_abs,
        },
        "reload_loss": reload_loss,
    }


@gpu_test_main(exact_world_size=2, prefix="static_fp8_roundtrip")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    root = shared_output_dir(ctx)
    source = os.path.join(root, "mistral4_static_fp8")
    broken = os.path.join(root, "mistral4_static_fp8_missing_scale")
    train_out = os.path.join(root, "train_out")
    ckpt_dir = os.path.join(train_out, f"checkpoint-{SAVE_AT_STEP}")
    gathered_dir = os.path.join(root, "gathered")

    ensure_model_downloaded(QWEN3_0_6B, ctx.rank)
    tokenizer = AutoTokenizer.from_pretrained(QWEN3_0_6B)
    if ctx.rank == 0:
        build_tiny_family_checkpoint(TINY_MOE_VLM_FAMILIES["mistral3"], source, tokenizer, SEED)
        write_static_fp8(source)
        _without_one_expert_scale(source, broken)
    ctx.barrier()
    checks["source_claims_fp8"] = _claims_quantization(source)
    checks["lazy_gate_admits_source"] = is_lazy_loadable(source)

    pc = ParallelismConfig(ep_size=ctx.world_size)
    dataset = create_sft_dataset(32, tokenizer, seed=SEED)

    log(f"--- train {SAVE_AT_STEP} steps from the static-FP8 source, checkpoint at step {SAVE_AT_STEP} ---")
    trainer = _trainer(source, pc, tokenizer, dataset, _sft_config(train_out, SAVE_AT_STEP, SAVE_AT_STEP))
    ctx.on_teardown(trainer.cleanup_ep)
    checks["loaded_config_does_not_claim_fp8"] = getattr(trainer.model.config, "quantization_config", None) is None
    trainer.train()
    first = step_losses(trainer)
    checks["first_phase_losses_finite"] = len(first) == SAVE_AT_STEP and all(math.isfinite(x) for x in first)
    del trainer
    cleanup_memory()
    ctx.barrier()
    checks["checkpoint_config_does_not_claim_fp8"] = not _claims_quantization(ckpt_dir)

    log(f"--- resume from checkpoint-{SAVE_AT_STEP} to step {TOTAL_STEPS} ---")
    trainer = _trainer(
        ckpt_dir,
        pc,
        tokenizer,
        dataset,
        _sft_config(train_out, TOTAL_STEPS, None),
        preserve_checkpoint_precision=True,
    )
    ctx.on_teardown(trainer.cleanup_ep)
    trainer.train(resume_from_checkpoint=ckpt_dir)
    resumed = step_losses(trainer)
    checks["resumed_to_the_last_step"] = trainer.state.global_step == TOTAL_STEPS
    checks["resumed_losses_finite"] = bool(resumed) and all(math.isfinite(x) for x in resumed)

    vocab_size = trainer.model.config.get_text_config().vocab_size  # The tokenizer's, as the build sizes it.
    ids, labels = random_token_batch(vocab_size, batch=2, seq=64, device=ctx.device, seed=SEED)
    ep_loss = fixed_batch_loss(trainer.model, ids, labels)
    metrics["ep_loss"] = ep_loss
    checks["ep_loss_finite"] = math.isfinite(ep_loss)

    log("--- gathered save, stock reload ---")
    trainer.save_model(gathered_dir)
    ctx.barrier()
    checks["gathered_config_does_not_claim_fp8"] = not _claims_quantization(gathered_dir)
    verdict = [_rank0_reload(gathered_dir, ids, labels, ep_loss) if ctx.rank == 0 else None]
    dist.broadcast_object_list(verdict, src=0)
    checks |= verdict[0]["checks"]
    metrics["reload_loss"] = verdict[0]["reload_loss"]
    trainer.cleanup_ep()
    del trainer
    cleanup_memory()
    ctx.barrier()

    log("--- the release with one expert scale dropped: refused lazily, and never EP-patched as fp8 ---")
    checks["lazy_gate_refuses_the_broken_release"] = not is_lazy_loadable(broken)
    outcome, refusal = "loaded", ""
    try:
        model = _load(broken, pc)
        fp8 = [n for n, p in model.named_parameters() if p.is_floating_point() and p.element_size() == 1]
        outcome = f"loaded with {len(fp8)} fp8 parameter(s)"
        del model
    except Exception as e:  # noqa: BLE001 - the verdict is which refusal fired
        refusal = str(e)
        outcome = f"{type(e).__name__}: {refusal[:300]}"
    log(f"broken release under EP2: {outcome}")
    # The config-time check admits the release under EP2, the lazy gate turns it away, and the whole-model load's
    # quantization guard in from_pretrained_verified refuses it. Only that refusal passes: an unrelated crash does not,
    # nor does a load that ends with no fp8 tensor, which transformers' own dequantize leaves with every bank unscaled.
    checks["broken_release_is_refused"] = UNDECODED_FP8_REFUSAL in refusal
    checks = {name: world_all(ok, ctx.device) for name, ok in checks.items()}
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
