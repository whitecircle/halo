#!/usr/bin/env python
"""A resume under another layout keeps the optimizer state, through the real trainer (2 GPUs).

FSDP2 trains and saves, ``--through`` (native TP2, or CP2 under its wrapper) resumes that checkpoint and saves its own,
and FSDP2 resumes that one. At every ``on_train_begin`` the full moments torch gathers from the live optimizer must equal
the ones gathered at the save, bit for bit, step counts included. ``--optim`` picks AdamWBF16 or Muon, whose nested
scalar optimizer shares its shard and whose param groups change in number with CP on or off.

Usage:
    torchrun --nproc_per_node=2 tests/gpu/parallelism/test_optimizer_remap_resume.py --through cp --optim muon
"""

import argparse
import os

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_optimizer_state_dict
from transformers import AutoTokenizer
from transformers.trainer_callback import TrainerCallback
from trl import SFTConfig

import halo.checkpoint.parallel.optimizer as optimizer_store_mod
from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.loader import load_distributed_model
from halo.models.introspection.unwrapping import plain_adapter_key, unwrap_toolkit_wrappers
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.datasets import create_sft_dataset
from tests.common.distributed import world_all
from tests.common.harness import gpu_test_main
from tests.common.memory import cleanup_memory
from tests.common.models import QWEN3_0_6B
from tests.common.optimizer_state import optimizer_state_matches
from tests.common.rank_log import log, logged_messages
from tests.common.tiny_models import build_tied_qwen3_checkpoint

SEED = 42
STEPS_PER_PHASE = 3
GLOBAL_BATCH = 4


def _full_state(trainer) -> dict:
    """COLLECTIVE. The whole optimizer state as torch gathers it, on rank 0, without the names' CP level; empty
    elsewhere."""
    reshard_fsdp2_modules(trainer.model)
    options = StateDictOptions(full_state_dict=True, cpu_offload=True)
    osd = get_optimizer_state_dict(unwrap_toolkit_wrappers(trainer.model), trainer.optimizer, options=options)
    return {"state": {plain_adapter_key(name): state for name, state in osd.get("state", {}).items()}}


class _FullStateAt(TrainerCallback):
    """The full state after the resume hooks and after the last step."""

    def __init__(self, trainer):
        self.trainer = trainer
        self.restored: dict | None = None
        self.saved: dict | None = None

    def on_train_begin(self, args, state, control, **kwargs):
        if state.global_step:
            self.restored = _full_state(self.trainer)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        self.saved = _full_state(self.trainer)
        return control


def _trainer(model_path: str, layout: str, world_size: int, optim: str, output_dir: str, phase: int, tokenizer):
    config = ParallelismConfig(**{f"{layout}_size": world_size} if layout != "fsdp" else {})
    model, _ = load_distributed_model(
        model_name_or_path=model_path,
        parallelism_config=config,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation=None if config.is_cp_mode else "sdpa",
        use_liger_kernel=False,
    )
    args = SFTConfig(
        output_dir=output_dir,
        max_steps=STEPS_PER_PHASE * (phase + 1),
        per_device_train_batch_size=GLOBAL_BATCH // config.data_parallel_size,
        learning_rate=1e-4,
        lr_scheduler_type="constant",
        bf16=True,
        logging_steps=1,
        save_strategy="steps",
        save_steps=STEPS_PER_PHASE,
        report_to="none",
        max_length=256,
        dataloader_drop_last=True,
        seed=SEED,
        **({"optim": optim} if optim == "muon" else {}),
    )
    return DistributedSFTTrainer(
        model=model,
        args=args,
        train_dataset=create_sft_dataset(64, tokenizer, seed=SEED),
        processing_class=tokenizer,
        parallelism_config=config,
    )


@gpu_test_main(exact_world_size=2, prefix="optimizer_remap_resume")
def run(ctx):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optim", choices=["adamw", "muon"], default="adamw")
    parser.add_argument("--through", choices=["tp", "cp"], default="tp")
    args = parser.parse_args()
    optim, layouts = args.optim, ("fsdp", args.through, "fsdp")
    dirs = [ctx.output_dir]
    dist.broadcast_object_list(dirs, src=0)
    tiny_dir, output_dir = (os.path.join(dirs[0], name) for name in ("tiny_model", "train_out"))
    if ctx.rank == 0:
        build_tied_qwen3_checkpoint(tiny_dir, AutoTokenizer.from_pretrained(QWEN3_0_6B), moe=False, seed=SEED)
    ctx.barrier()
    tokenizer = AutoTokenizer.from_pretrained(tiny_dir)

    checks: dict[str, bool] = {}
    checkpoint, saved = None, None
    for phase, layout in enumerate(layouts):
        trainer = _trainer(checkpoint or tiny_dir, layout, ctx.world_size, optim, output_dir, phase, tokenizer)
        states = _FullStateAt(trainer)
        trainer.add_callback(states)
        with logged_messages(optimizer_store_mod.logger) as store_log:
            trainer.train(resume_from_checkpoint=checkpoint)
        if checkpoint is not None:
            equal, why = optimizer_state_matches(saved, states.restored) if ctx.rank == 0 else (True, "")
            name = f"{layouts[phase - 1]}_to_{layout}"
            if not equal:
                log(f"{name}: {why}")
            checks[f"{name}_restored_exactly"] = world_all(equal, ctx.device)
            if ctx.rank == 0:
                checks[f"{name}_logged"] = any("Remapping the optimizer state" in message for message in store_log)
        saved = states.saved
        checkpoint = os.path.join(output_dir, f"checkpoint-{STEPS_PER_PHASE * (phase + 1)}")
        del trainer, states
        cleanup_memory()
        ctx.barrier()
    return {"checks": checks}


if __name__ == "__main__":
    raise SystemExit(run())
