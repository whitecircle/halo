# Weight-Edit Trainer

`WeightEditTrainer` (`halo/trainers/weight_edit/trainer.py`) trains a PEFT LoRA model without a backward pass or an
optimizer step. Each step adds seeded Gaussian noise to every LoRA B matrix, scores how likely the model finds the
reference completions, and keeps the noise only if that score rose. An undone edit leaves the weights bit for bit
where they were. The trainer's place among the others, and the `SKIPS_GRADIENT_UPDATE` flag that
keeps it out of the shared loop, are on [Trainer Architecture](trainer-architecture.md#training-loop-integration).

## Inputs

The constructor takes keywords only and refuses a positional argument or an unknown keyword:

- `model`: a PEFT LoRA model, such as `peft.get_peft_model` on `Qwen/Qwen3-0.6B` with
  `LoraConfig(target_modules=["q_proj", "v_proj"], r=8, lora_dropout=0)`. Every parameter whose name contains
  `lora_B` is edited, and a model with none raises.
- `processing_class`: the model's tokenizer.
- `conversations`: a non-empty list of rows. Without `rewards`, each is `{"prompt": str, "completion": str}` and
  the constructor tokenizes it once, on the device the model's parameters already occupy: the prompt with the
  tokenizer's special tokens, the completion without, joined in that order. A prompt or completion with no tokens
  raises. With `rewards`, the prompt is a string or a conversation list and the completion is the string the reward
  scores; an `answer` is forwarded when the row has one. These rows decide the keep.
- `held_out`: the same shape of row, tokenized on that same device and scored with the same mean. The keep does not
  read it. Omitted, the run records no held-out score.
- `dataset`: the source string or list the rows were loaded from, stored in the state file. Omitted, the file records none.
- `model_revision`: the Hub revision recorded in the state file. Omitted, the file records none.
- `rewards`: the GRPO `rewards` list, or omitted. Set, it is parsed with `parse_reward_terms` over the online GRPO
  sources and built with `build_trl_reward_functions` (`prompt_column="conversation"`, `reference_column="answer"`).
  The keep calls those functions, including `source: judge`, and uses their weighted mean. A veto judge (one listing
  `checks`) is refused. Each row then needs a prompt and a completion string; an `answer` is forwarded when the row
  has one, and a missing answer is an empty string. Omitted, the keep uses the completion log-probability.
- `rollout_score_fn`: a zero-argument callable, or omitted. Set, `resolve_reward` returns its value and refuses
  `rewards=`. The callable is expected to score the current weights (for example a live environment rollout). Omitted,
  scoring stays on `rewards` or the completion log-probability.
- `steps`, `sigma` and `seed`: the number of steps, the noise's standard deviation and the run seed.
  A seed outside `[0, 2**32)` raises, since it fills the high half of each step's 64-bit generator seed.
  The YAML defaults are on [WeightEditConfig](configuration-reference.md#weighteditconfig).
- `output_dir`: where the adapter and `weight_edit_state.json` are written. Omitted, a run writes nothing.

## One step

1. `build_perturbation(step)` draws one tensor of standard deviation `sigma` per B matrix from a CPU
   `torch.Generator` seeded with `(seed << 32) + step`, so a step replays exactly from its seed.
2. `train()` clones the B matrices, and `apply_edit` adds the noise to them in place under `torch.no_grad()`.
3. `resolve_reward()` scores the current weights. With `rewards`, it calls each built function on the training
   rows the way TRL calls a reward function (`prompts`, `completions`, and the `conversation` and `answer` columns)
   and returns the mean over rows of the weighted sum. A `None` score contributes nothing for that row. A judge's
   coroutine is run to completion. Without `rewards`, it is one no-grad forward. Rows are padded to the longest.
   Pad positions are 0 in the attention mask and are left out of the mean. The mean is the token-weighted
   mean of every completion token's log-probability, not the mean of the per-row means. `train()` puts the
   model in eval mode first, so dropout cannot score the same weights two ways.
4. The noise stays if the training score after is strictly higher than the training score before. Otherwise the
   saved clones are copied back. The held-out mean is recorded on the weights that remain and is not compared.
   Copying restores the weights bit for bit, while subtracting the noise rounds away from them. The
   keep-if-not-worse rule, `after >= before`, would also keep an edit the score cannot see.

## Output

`train()` logs three kinds of INFO line, through a logger pinned at INFO so they print under an unconfigured root:

- a start line with the model name, the LoRA adapters' rank and target modules, the conversation count, `steps`,
  `sigma`, `seed` and the starting score;
- one line per step with the step, its seed, the score before and after, kept or undone, and the step's seconds;
- a final line with the start and final score, the kept count over the steps this call ran, and the total seconds.

It returns `{start_score, final_score, kept, steps, history}`. `steps` is how many this call ran, and `kept` counts
only those. Each `history` entry holds `step`, `seed`, `before`, `after`, `kept` and `seconds`.

When `output_dir` is set and the model has `save_pretrained`, a kept step and the end of `train()` call that
method, then write `weight_edit_state.json` in the same directory. The JSON is written last and holds the next
step, the seed, sigma, the score, the step history, the held-out score of the saved weights, the parameter
device, the GPU name the parameters sit on (`cpu` when they do not sit on a GPU), the dataset source, the model
revision (the commit the load stamped, otherwise the configured `model_revision`), a SHA-256 of the training and
held-out rows, and the image tag from `HALO_IMAGE` when that variable is set. A resume appends the steps this
call ran to the history already in the file, and refuses a saved row hash or model revision that does not match.
A module without `save_pretrained` writes nothing. The trainer does not call `save_model`.

## Resume

`train(resume_from_checkpoint=directory)` reads `weight_edit_state.json`, leaves the loaded B matrices in place
and draws the next step from that file's next step on the same seed. There is no optimizer state. The saved
seed and sigma have to match the trainer. `resume_from_checkpoint=True` stays refused. A directory without the
JSON raises, and so does a JSON whose `adapter_model.safetensors` is missing.

## Refusals

`train()` raises on `resume_from_checkpoint=True`, on any other argument, on a process group of more than one
rank, and on a non-finite score. It never calls the stock training loop.

## Tests

`tests/cpu/trainers/test_weight_edit_trainer.py` builds a two-layer random Qwen3 from a config, wraps it with
LoRA, gives it a word-level tokenizer and sets the B matrices to nonzero values. It checks that the score equals
the completions' mean log-probability from the model's own masked loss, that it changes when the weights do, that a
real run's kept scores only climb and its final score is that of its final weights, that a batched score matches
the token-weighted mean of one row at a time, that a saved adapter reloads with `torch.equal` on every B matrix,
that a resume continues the same seed stream and matches one uninterrupted run, that under a score that never
rises every B matrix ends equal to its start with `torch.equal`, that an undo restores the last kept edit rather
than the start, that each score after the first sees moved weights, that a step's noise replays from its seed, that
subtracting the noise would not restore these weights, that a rising score keeps every edit, and that each refusal
raises. `tests/cpu/trainers/test_weight_edit_rollout_hook.py` checks that `rollout_score_fn` refuses `rewards=`, keeps when the
callable's score rises, undoes when it does not, and reads the weights after each edit. `tests/cpu/trainers/test_weight_edit_rewards.py` checks that a `rewards` list parses with `parse_reward_terms`,
that the keep uses the weighted mean of the functions `build_trl_reward_functions` builds, and that a rising judge
score is kept while a falling one is undone. `tests/cpu/trainers/test_weight_edit_launch.py` checks that an axis
size fails parsing and that world size
2 raises before a process group exists.

The launch is [`scripts/training/weight_edit.py`](scripts-reference.md#training-scripts). It loads rows with
`load_script_datasets`, the loader online GRPO uses, and passes `placeholder_test=False`. The launch moves the
model onto this process's device before the trainer tokenizes, so the training rows and the held-out rows sit on
that device. A train-only source stays train-only, including after `dataset_ratio`. A row with `split: held_out` is
scored and left out of the keep. Without that marker, a test or validation split the source ships, or the split
`test_size` cuts, is the held-out set.

The pairs example is under
`examples/weight_edit/qwen3/`. Its `rewards` entry is the accuracy reward, and that score decides the keep.
`examples/weight_edit/textworld/tiny-quest.yaml` is the same launch on
one text quest: the GRPO `rewards` list, the GRPO loader, and a state file that records the revision, the row
hash and the GPU name. The quest return of the written command is the accuracy reward, and that number decides
the keep.
The one-process GPU run is `tests/gpu/trainers/other/test_weight_edit_lora.py`.

## HoverAviary

`HoverReturnTrainer` (`halo/trainers/weight_edit/hover.py`) is the same keep on one `1×12` row named `lora_B_tied`.
That row is added to every rotor. The score is the mean `HoverAviary` episode return of the seeds passed to the
constructor, default one episode at seed 0, not the completion log-probability.
`python scripts/environments/inference/eval_hover_aviary.py` prints `mean_return` for the unedited row over seeds
0, 1 and 2.

## Out of scope

- Distributed runs: no `torchrun`, no FSDP2, EP, TP, CP or PP, and no collective.
- The stock `Trainer` constructor and training arguments.

The closed choices for the rows, the B matrices and the constructor are in
[Weight-edit scope](weight-edit-v3-scope.md#decisions).
