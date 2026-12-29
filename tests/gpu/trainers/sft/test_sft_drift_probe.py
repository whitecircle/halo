#!/usr/bin/env python
"""The SFT script's drift probe in each 2-GPU parallelism mode: the metrics it logs match plain transformers forwards of
the starting and the saved model, every rank logs the same ones, and a resume keeps the starting model's reference."""

import argparse
import json
import math
import os
import sys
from unittest.mock import patch

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig

from halo.callbacks.drift_probe import FIRST_TOKEN_FLIP, FIRST_TOKEN_KL, TASK_OPEN_RATE, DriftProbeCallback
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.runtime.collectives import gather_on_rank0
from tests.common.distributed import ensure_model_downloaded, shared_output_dir
from tests.common.harness import gpu_test_main
from tests.common.memory import cleanup_memory
from tests.common.models import QWEN3_0_6B
from tests.common.rank_log import log
from tests.common.repo import load_script_module
from tests.common.tiny_models import TINY_DENSE_FAMILY, TINY_MOE_FAMILIES, shared_tiny_family_checkpoint

SEED = 0
STEPS = 4
SAVE_STEP = 2
METRICS = (FIRST_TOKEN_KL, FIRST_TOKEN_FLIP, TASK_OPEN_RATE)
# The trained model runs other kernels than the plain reload, in bf16.
KL_RTOL = 0.05
# Logits this close can swap places between those kernels.
TIE_LOGITS = 0.25

MODES = {
    "fsdp": (TINY_DENSE_FAMILY, {}),
    "tp": (TINY_DENSE_FAMILY, {"tensor_parallel_size": 2}),
    "ep": (TINY_MOE_FAMILIES["qwen3_moe"], {"expert_parallel_size": 2}),
    "etp": (TINY_MOE_FAMILIES["qwen3_moe"], {"expert_tensor_parallel_size": 2}),
}


class _EvaluationLogs(TrainerCallback):
    def __init__(self):
        self.readings: dict[int, dict[str, float]] = {}

    def on_log(self, args, state, control, logs=None, **kwargs):
        if FIRST_TOKEN_KL in logs:
            self.readings[state.global_step] = {name: logs[name] for name in METRICS}


def _sharpen(model) -> None:
    """A random init is near uniform, where a step's drift is lost in the rounding."""
    model.get_output_embeddings().weight.data.mul_(20)


def _write_rows(path: str, rows: list[tuple[str, str]]) -> str:
    with open(path, "w", encoding="utf-8") as handle:
        for question, answer in rows:
            messages = [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
            handle.write(json.dumps({"messages": messages}) + "\n")
    return path


def _config(root: str, base: str, parallelism: dict) -> dict:
    return {
        "model_name_or_path": base,
        "dataset": os.path.join(root, "task.jsonl"),
        "test_size": 0.25,
        "conversation_field": "messages",
        "assistant_message_template": "<|im_start|>assistant\n",
        "drift_probe_dataset": os.path.join(root, "probe.jsonl"),
        "drift_probe_rows": 20,
        "moe_balancing": "none",
        "max_length": 256,
        "max_steps": STEPS,
        "per_device_train_batch_size": 2,
        "learning_rate": 3e-5,
        "lr_scheduler_type": "constant",
        "bf16": True,
        "gradient_checkpointing": True,
        "eval_strategy": "steps",
        "eval_steps": SAVE_STEP,
        "eval_on_start": True,
        "save_strategy": "steps",
        "save_steps": SAVE_STEP,
        "logging_steps": 1,
        "report_to": "none",
        "dataloader_num_workers": 0,
        "dataloader_drop_last": True,
        "seed": SEED,
        **parallelism,
    }


def _run_script(ctx, script, config: dict, name: str) -> tuple[dict[int, dict[str, float]], DriftProbeCallback]:
    """COLLECTIVE: one run of the SFT script's own trainer; its probe readings by step."""
    path = os.path.join(ctx.output_dir, f"{name}.yaml")
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle)
    with patch.object(sys, "argv", ["sft.py", path]):
        arguments = script.parse_script_args(SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)
    trainer, context, _ = script.build_trainer(*arguments)
    logs = _EvaluationLogs()
    trainer.add_callback(logs)
    trainer.train(resume_from_checkpoint=context.resume_checkpoint)
    probe = next(
        callback for callback in trainer.callback_handler.callbacks if isinstance(callback, DriftProbeCallback)
    )
    trainer.cleanup_ep()
    ctx.barrier()
    return logs.readings, probe


def _plain_first_logprobs(path: str, prompts: list[list[int]], device) -> torch.Tensor:
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa").to(device)
    with torch.no_grad():
        rows = [model(input_ids=torch.tensor([prompt], device=device)).logits[0, -1] for prompt in prompts]
    return torch.stack(rows).float().log_softmax(-1)


def _plain_kl(start: torch.Tensor, now: torch.Tensor) -> float:
    top = start.topk(64, dim=-1).indices
    others = torch.ones_like(start, dtype=torch.bool).scatter(-1, top, False)
    p, q = (
        torch.cat([lp.gather(-1, top), lp.where(others, float("-inf")).logsumexp(-1, keepdim=True)], dim=-1)
        for lp in (start, now)
    )
    return (p.exp() * (p - q)).sum(-1).mean().item()


def _plain_flips(start: torch.Tensor, now: torch.Tensor) -> tuple[int, int]:
    """Prompts whose first token clearly changed, and those a near-tie leaves open."""
    best = start.topk(2, dim=-1)
    started_clear = best.values[:, 0] - best.values[:, 1] > TIE_LOGITS
    old = best.indices[:, :1]
    lead = now.scatter(-1, old, float("-inf")).amax(-1) - now.gather(-1, old)[:, 0]
    clear = started_clear & (lead.abs() > TIE_LOGITS)
    return int((clear & (lead > 0)).sum()), int((~clear).sum())


def run(ctx) -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=list(MODES))
    mode = parser.parse_args().mode
    family, parallelism = MODES[mode]
    ensure_model_downloaded(QWEN3_0_6B, ctx.rank)
    tokenizer = AutoTokenizer.from_pretrained(QWEN3_0_6B)
    base = shared_tiny_family_checkpoint(ctx, family, f"drift_probe_{mode}", tokenizer, SEED, edit=_sharpen)
    root = shared_output_dir(ctx)
    if ctx.rank == 0:
        _write_rows(os.path.join(root, "task.jsonl"), [(f"Book flight {i}", f"[IN:BOOK {i} ]") for i in range(64)])
        _write_rows(os.path.join(root, "probe.jsonl"), [("Tell me " + "more " * i, "Sure.") for i in range(24)])
    ctx.barrier()

    script = load_script_module("scripts/training/sft.py", "halo_test_sft_drift_probe", register=True)
    config = _config(root, base, parallelism)
    unbroken, probe = _run_script(ctx, script, config | {"output_dir": os.path.join(root, "unbroken")}, "unbroken")
    cleanup_memory()
    resumed, _ = _run_script(
        ctx,
        script,
        config
        | {
            "output_dir": os.path.join(root, "resumed"),
            "resume_from_checkpoint": os.path.join(root, "unbroken", f"checkpoint-{SAVE_STEP}"),
        },
        "resumed",
    )
    cleanup_memory()

    checks, metrics = {}, {}
    per_rank = gather_on_rank0((unbroken, resumed))
    if ctx.rank == 0:
        start = _plain_first_logprobs(base, probe.prompts, ctx.device)
        for step in (SAVE_STEP, STEPS):
            saved = os.path.join(root, "unbroken", f"checkpoint-{step}")
            now = _plain_first_logprobs(saved, probe.prompts, ctx.device)
            plain_kl, (flips, ties) = _plain_kl(start, now), _plain_flips(start, now)
            logged = unbroken[step]
            log(f"  step {step}: logged {logged}, plain KL {plain_kl}, {flips} clear flips and {ties} near-ties")
            checks[f"step{step}_kl_matches_plain"] = math.isclose(logged[FIRST_TOKEN_KL], plain_kl, rel_tol=KL_RTOL)
            logged_flips = round(logged[FIRST_TOKEN_FLIP] * len(probe.prompts))
            checks[f"step{step}_flips_match_plain"] = flips <= logged_flips <= flips + ties
            checks[f"step{step}_most_prompts_are_clear"] = ties <= len(probe.prompts) // 2
        log(f"  resumed: {resumed}")
        checks |= {
            "starts_at_zero": abs(unbroken[0][FIRST_TOKEN_KL]) < 1e-6 and unbroken[0][FIRST_TOKEN_FLIP] == 0,
            "drift_seen": unbroken[SAVE_STEP][FIRST_TOKEN_KL] > 0.01,
            "ranks_agree": all(readings == per_rank[0] for readings in per_rank),
            "resume_keeps_reference": sorted(resumed) == [SAVE_STEP, STEPS]
            and all(
                math.isclose(resumed[s][FIRST_TOKEN_KL], unbroken[s][FIRST_TOKEN_KL], rel_tol=KL_RTOL) for s in resumed
            ),
            # Qwen3's template opens every trained reply with an empty think block.
            "task_tokens_read": probe.task_tokens == tokenizer("<think>", add_special_tokens=False)["input_ids"],
        }
        metrics = {"final_kl": unbroken[STEPS][FIRST_TOKEN_KL]}
    return {"checks": ctx.broadcast_checks(checks), "metrics": metrics}


main = gpu_test_main(min_world_size=2, prefix="sft_drift_probe")(run)

if __name__ == "__main__":
    main()
