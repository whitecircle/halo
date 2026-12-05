#!/usr/bin/env python
"""PEFT's ``ensure_weight_tying`` gives a tied embedding pair one ``modules_to_save`` copy. Under FSDP2 the run saves it
under both halves' names, resumes it as one tensor and merges it tied. Beside native expert LoRA on two EP ranks the
``merge_expert_lora_on_save`` checkpoint writes the pair tied, the resume rebuilds the copy from its resume adapter and
the final export stays tied."""

import argparse
import json
import os
from types import SimpleNamespace

import torch
from peft import LoraConfig, PeftModel
from safetensors.torch import load_file
from transformers import AutoTokenizer, TrainerCallback
from trl import SFTConfig

from halo.checkpoint.format import ADAPTER_SAFETENSORS_FILE, RESUME_ADAPTER_DIR
from halo.checkpoint.parallel.resume_source import resolve_resume_weights_source
from halo.checkpoint.tools.adapter_merge import merge_peft_adapter
from halo.distributed.expert_parallel.moe_layer.expert_lora import EXPERT_LORA_RANK_MULTIPLE
from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.loader import load_distributed_model
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from halo.runtime.dtensor import materialize_dtensor
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.adapters import unwrap
from tests.common.checkpoint_io import loading_problems, safetensors_state_dict
from tests.common.datasets import create_sft_dataset
from tests.common.distributed import shared_output_dir, world_all
from tests.common.harness import gpu_test_main
from tests.common.memory import finish_phase
from tests.common.models import QWEN3_0_6B
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_DENSE_FAMILY, TINY_MOE_FAMILIES, shared_tiny_family_checkpoint

WORLD_SIZE = 2
SEED = 42
SAVE_STEP = 2
TOTAL_STEPS = 4
MAX_LENGTH = 256
# High enough that two bf16 steps move the copy off the base embedding.
LEARNING_RATE = 2e-3
EMBED_KEY = "base_model.model.model.embed_tokens.weight"
HEAD_KEY = "base_model.model.lm_head.weight"
MERGED_EMBED_KEY = "model.embed_tokens.weight"
# mode: (tiny family, ParallelismConfig fields, native expert LoRA)
MODES = {
    "fsdp": (TINY_DENSE_FAMILY, {}, False),
    "ep2": (TINY_MOE_FAMILIES["gemma4_text"], {"ep_size": 2, "merge_expert_lora_on_save": True}, True),
}

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=sorted(MODES), required=True)
ARGS = parser.parse_args()
FAMILY, FIELDS, EXPERT_LORA = MODES[ARGS.mode]


class _LiveCopy(TrainerCallback):
    """COLLECTIVE (every rank materializes the copy). At train begin and end: the copy both halves compute with, whole
    on the host, and whether the two still hold one tensor."""

    def __init__(self, trainer):
        self.trainer = trainer
        self.read: dict[str, tuple[torch.Tensor, bool]] = {}

    def on_train_begin(self, args, state, control, **kwargs):
        self._read("begin")

    def on_train_end(self, args, state, control, **kwargs):
        self._read("end")

    def _read(self, event: str) -> None:
        model = unwrap(self.trainer.model)
        reshard_fsdp2_modules(model)
        copy = model.get_input_embeddings().modules_to_save["default"].weight
        shared = copy is model.get_output_embeddings().modules_to_save["default"].weight
        self.read[event] = (materialize_dtensor(copy).detach().cpu(), shared)


def _parallelism_config() -> ParallelismConfig:
    """Fresh per phase: ``ep_config`` caches its ``EPConfig``."""
    config = ParallelismConfig(**FIELDS)
    if EXPERT_LORA:
        config.expert_lora = ExpertLoraSpec(r=EXPERT_LORA_RANK_MULTIPLE, alpha=2 * EXPERT_LORA_RANK_MULTIPLE)
    return config


def _trainer(ctx, model_source: str, output_dir: str, *, max_steps: int, save: bool) -> DistributedSFTTrainer:
    config = _parallelism_config()
    model, tokenizer = load_distributed_model(
        model_name_or_path=model_source,
        parallelism_config=config,
        dtype=torch.bfloat16,
        trust_remote_code=False,
        attn_implementation="eager",
        use_liger_kernel=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    trainer = DistributedSFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=output_dir,
            max_steps=max_steps,
            per_device_train_batch_size=2,
            learning_rate=LEARNING_RATE,
            lr_scheduler_type="constant",
            bf16=True,
            gradient_checkpointing=False,
            logging_steps=1,
            save_strategy="steps" if save else "no",
            save_steps=SAVE_STEP,
            report_to="none",
            logging_nan_inf_filter=False,
            max_length=MAX_LENGTH,
            dataloader_drop_last=True,
            dataloader_num_workers=0,
            use_liger_kernel=False,
            seed=SEED,
        ),
        train_dataset=create_sft_dataset(64, tokenizer, seed=SEED),
        processing_class=tokenizer,
        parallelism_config=config,
        # Only a LoraConfig handed to the trainer sets ensure_weight_tying; the lora_* fields never do.
        peft_config=LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj"],
            modules_to_save=["embed_tokens"],
            ensure_weight_tying=True,
            task_type="CAUSAL_LM",
        ),
    )
    ctx.on_teardown(trainer.cleanup_ep)
    return trainer


def _export_checks(served: str, final_copy: torch.Tensor) -> dict[str, bool]:
    """A merged export serves the pair tied, holding the copy the run ended on once."""
    checks = {}
    with open(os.path.join(served, "config.json")) as handle:
        checks["export_config_ties_the_pair"] = bool(json.load(handle).get("tie_word_embeddings"))
    written = safetensors_state_dict(served)
    checks["export_writes_the_pair_once"] = MERGED_EMBED_KEY in written and "lm_head.weight" not in written
    checks["export_holds_the_final_copy"] = MERGED_EMBED_KEY in written and torch.equal(
        written[MERGED_EMBED_KEY], final_copy.to(written[MERGED_EMBED_KEY].dtype)
    )
    export, info = FAMILY.load_class.from_pretrained(served, dtype=torch.bfloat16, output_loading_info=True)
    problems = loading_problems(info)
    checks["export_loads_every_weight"] = not problems
    checks["export_ties_the_pair"] = export.get_input_embeddings().weight is export.get_output_embeddings().weight
    log(f"  export {served}: {problems or 'complete'}")
    return checks


@gpu_test_main(exact_world_size=WORLD_SIZE, prefix=f"lora_shared_tied_copy_{ARGS.mode}")
def run(ctx):
    root = shared_output_dir(ctx)
    run_dir, export_dir = os.path.join(root, "run"), os.path.join(root, "export")
    checkpoint = os.path.join(run_dir, f"checkpoint-{SAVE_STEP}")
    tokenizer = AutoTokenizer.from_pretrained(QWEN3_0_6B)
    base_dir = shared_tiny_family_checkpoint(
        ctx, FAMILY, f"shared_tied_copy_{ARGS.mode}_base", tokenizer, SEED, overrides={"tie_word_embeddings": True}
    )
    checks: dict[str, bool] = {}

    log(f"\n[1/3] {SAVE_STEP} steps to {checkpoint}...")
    trainer = _trainer(ctx, base_dir, run_dir, max_steps=SAVE_STEP, save=True)
    at_save = _LiveCopy(trainer)
    trainer.add_callback(at_save)
    trainer.train()
    checks["halves_share_one_copy_through_training"] = world_all(
        len(at_save.read) == 2 and all(shared for _, shared in at_save.read.values()), ctx.device
    )
    trained_copy = at_save.read["end"][0]
    finish_phase(trainer)
    del trainer
    ctx.barrier()
    adapter_dir = os.path.join(checkpoint, RESUME_ADAPTER_DIR) if EXPERT_LORA else checkpoint
    if ctx.rank == 0:
        saved = load_file(os.path.join(adapter_dir, ADAPTER_SAFETENSORS_FILE))
        checks["adapter_names_the_copy_under_both_halves"] = (
            EMBED_KEY in saved and HEAD_KEY in saved and torch.equal(saved[EMBED_KEY], saved[HEAD_KEY])
        )
        checks["adapter_holds_the_trained_copy"] = EMBED_KEY in saved and torch.equal(saved[EMBED_KEY], trained_copy)
        base_embedding = safetensors_state_dict(base_dir)[MERGED_EMBED_KEY]
        checks["copy_trained_off_the_base"] = not torch.equal(trained_copy, base_embedding.to(trained_copy.dtype))
        if EXPERT_LORA:
            checks.update({f"checkpoint_{name}": ok for name, ok in _export_checks(checkpoint, trained_copy).items()})

    log(f"\n[2/3] Resuming from {checkpoint} to step {TOTAL_STEPS}...")
    source = resolve_resume_weights_source(
        checkpoint, SimpleNamespace(model_name_or_path=base_dir), _parallelism_config()
    )
    checks["policy_source_is_the_base"] = source == base_dir
    resumed = _trainer(ctx, source, os.path.join(root, "resumed"), max_steps=TOTAL_STEPS, save=False)
    live = _LiveCopy(resumed)
    resumed.add_callback(live)
    resumed.train(resume_from_checkpoint=checkpoint)
    checks["resumed_to_the_last_step"] = resumed.state.global_step == TOTAL_STEPS
    checks["resume_keeps_the_halves_on_one_copy"] = world_all(
        len(live.read) == 2 and all(shared for _, shared in live.read.values()), ctx.device
    )
    if ctx.rank == 0:
        checks["resume_restores_the_saved_copy"] = "begin" in live.read and torch.equal(
            live.read["begin"][0], trained_copy
        )
    resumed.save_model(export_dir)
    final_copy = live.read["end"][0]
    finish_phase(resumed)
    ctx.barrier()

    if ctx.rank == 0:
        log("\n[3/3] The final save as a server loads it...")
        served = export_dir
        if not EXPERT_LORA:
            loaded = PeftModel.from_pretrained(
                FAMILY.load_class.from_pretrained(base_dir, dtype=torch.bfloat16), export_dir
            )
            copy = loaded.get_input_embeddings().modules_to_save["default"].weight
            checks["peft_load_keeps_one_copy"] = (
                copy is loaded.get_output_embeddings().modules_to_save["default"].weight
            )
            checks["peft_load_reads_the_final_copy"] = torch.equal(copy, final_copy.to(copy.dtype))
            served = os.path.join(root, "merged")
            merge_peft_adapter(export_dir, served, dtype=torch.bfloat16, verbose=False)
        checks.update(_export_checks(served, final_copy))
    return {"checks": ctx.broadcast_checks(checks)}


if __name__ == "__main__":
    run()
