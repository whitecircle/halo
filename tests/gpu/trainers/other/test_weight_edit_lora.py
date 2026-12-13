"""One process, Qwen3-0.6B in bf16 with LoRA, 20 steps at sigma 0.01.

A kept score has to rise, the final score has to be the score of the final weights, an undone step has to
leave the B matrices equal to the clone taken before the noise, and the saved adapter has to reload.
"""

from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.trainers.weight_edit.trainer import ADAPTER_FILENAME, STATE_FILENAME, WeightEditTrainer
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import QWEN3_0_6B

_STEPS = 20
_SIGMA = 0.01
_CONVERSATIONS = [
    {"prompt": "What is 2 + 2?", "completion": "4"},
    {"prompt": "Name a primary color.", "completion": "Red is a primary color."},
    {"prompt": "Say hello in one word.", "completion": "Hello"},
]


class _Snapshotted(WeightEditTrainer):
    """Records the B matrices at the start of each step, before the noise is added."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.before_noise = []

    def build_perturbation(self, step):
        self.before_noise.append({name: param.detach().clone() for name, param in self.lora_b.items()})
        return super().build_perturbation(step)


def _b_matrices(model):
    return {name: param.detach().cpu() for name, param in model.named_parameters() if "lora_B" in name}


def _check(ctx) -> None:
    tokenizer = AutoTokenizer.from_pretrained(QWEN3_0_6B)
    model = get_peft_model(
        AutoModelForCausalLM.from_pretrained(QWEN3_0_6B, dtype=torch.bfloat16),
        LoraConfig(target_modules=["q_proj", "v_proj"], r=8, lora_dropout=0.0),
    )
    model.to(ctx.device)
    trainer = _Snapshotted(
        model=model,
        processing_class=tokenizer,
        conversations=_CONVERSATIONS,
        steps=_STEPS,
        sigma=_SIGMA,
        output_dir=ctx.output_dir,
    )
    result = trainer.train()
    kept = [entry for entry in result["history"] if entry["kept"]]
    undone = [entry for entry in result["history"] if not entry["kept"]]
    assert kept, "no step was kept, so the rise check never ran"
    assert undone, "no step was undone, so the restore check never ran"
    assert all(entry["after"] > entry["before"] for entry in kept)
    assert result["final_score"] == trainer.resolve_reward()
    final = {name: param.detach().clone() for name, param in trainer.lora_b.items()}
    for index, entry in enumerate(result["history"]):
        if entry["kept"]:
            continue
        landed = trainer.before_noise[index + 1] if index + 1 < len(trainer.before_noise) else final
        assert all(torch.equal(trainer.before_noise[index][name], landed[name]) for name in landed), (
            f"step {entry['step']} was undone but the B matrices differ from the clone taken before the noise"
        )
    directory = Path(ctx.output_dir)
    assert (directory / STATE_FILENAME).is_file() and (directory / ADAPTER_FILENAME).is_file()
    reloaded = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(QWEN3_0_6B, dtype=torch.bfloat16),
        ctx.output_dir,
    )
    current = _b_matrices(trainer.model)
    loaded = _b_matrices(reloaded)
    assert current.keys() == loaded.keys()
    assert all(torch.equal(current[name], loaded[name]) for name in current)


@gpu_test_main(exact_world_size=1, prefix="weight_edit_lora", process_group=False, partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "kept_rises_undo_restores_and_adapter_reloads", lambda: _check(ctx))
    return {"checks": checks}


if __name__ == "__main__":
    run()
