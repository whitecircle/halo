# Weight-Edit Trainer

`WeightEditTrainer` (`halo/trainers/weight_edit/trainer.py`) trains a PEFT LoRA model without a backward pass or an
optimizer step. Each step adds seeded Gaussian noise to every LoRA B matrix, scores the model, and keeps the noise
only if the score rose. In this version the score is a fixed constant, so every edit is undone and the weights end
bit for bit where they started. The trainer's place among the others, and the `SKIPS_GRADIENT_UPDATE` flag that
keeps it out of the shared loop, are on [Trainer Architecture](trainer-architecture.md#training-loop-integration).

## Inputs

The constructor takes keywords only and refuses a positional argument or an unknown keyword:

- `model`: a PEFT LoRA model, such as `peft.get_peft_model` on `Qwen/Qwen3-0.6B` with
  `LoraConfig(target_modules=["q_proj", "v_proj"], r=8, lora_dropout=0)`. Every parameter whose name contains
  `lora_B` is edited, and a model with none raises.
- `conversations`: a list kept for scoring. It is counted in the start line and not read otherwise.
- `steps` (20), `sigma` (1e-3) and `seed` (0): the number of steps, the noise's standard deviation and the run seed.

## One step

1. `build_perturbation(step)` draws one tensor of standard deviation `sigma` per B matrix from a CPU
   `torch.Generator` seeded with `(seed << 32) + step`, so a step replays exactly from its seed.
2. `train()` clones the B matrices, and `apply_edit` adds the noise to them in place under `torch.no_grad()`.
3. `resolve_reward()` scores the current weights. It returns the module constant `FIXED_REWARD` and runs no
   forward pass.
4. The noise stays if the score after is strictly higher than the score before. Otherwise the saved clones are
   copied back. Copying restores the start bit for bit, while subtracting the noise rounds away from it. The
   keep-if-not-worse rule, `after >= before`, would keep every edit under the fixed score.

## Output

`train()` logs three kinds of INFO line, through a logger pinned at INFO so they print under an unconfigured root:

- a start line with the model name, the LoRA adapters' rank and target modules, the conversation count, `steps`,
  `sigma`, `seed` and the starting score;
- one line per step with the step, its seed, the score before and after, kept or undone, and the step's seconds;
- a final line with the start and final score, the kept count over the steps tried, and the total seconds.

It returns `{start_score, final_score, kept, steps, history}`, where each `history` entry holds `step`, `seed`,
`before`, `after`, `kept` and `seconds`.

## Refusals

`train()` raises on a `resume_from_checkpoint` or any other argument, on a process group of more than one rank,
and on a non-finite score. It never calls the stock training loop.

## Tests

`tests/cpu/trainers/test_weight_edit_trainer.py` builds a two-layer random Qwen3 from a config, wraps it with
LoRA and sets the B matrices to nonzero values. It checks that under the fixed score every B matrix ends equal to
its start with `torch.equal` and nothing is kept, that each score after the first sees moved weights, that a step's
noise replays from its seed and differs between steps, that subtracting the noise would not restore these weights,
that a rising score keeps every edit, and that each refusal raises.

## Out of scope

- A real score: `resolve_reward` does not read the conversations.
- Saving the edited adapters, a held-out set, resume, a config class, a launch script and an example YAML.
- Distributed runs: no `torchrun`, no FSDP2, EP, TP, CP or PP, and no collective.
- The stock `Trainer` constructor and training arguments.
