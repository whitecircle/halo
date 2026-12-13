# Weight-edit V3 scope

V3 of `WeightEditTrainer` (`halo/trainers/weight_edit/trainer.py`) is the same hill climb the trainer runs now, brought to a path a person can test quickly, run, resume and load. Each step adds seeded Gaussian noise to every LoRA B matrix (the small up-projection LoRA trains), keeps that noise when the mean log-probability of the completion tokens rises, and copies the saved matrices back when it does not. The current behavior is on [Weight-Edit Trainer](weight-edit-design.md). The flag that keeps this trainer out of the shared gradient loop is on [Trainer Architecture](trainer-architecture.md#training-loop-integration).

Three choices are closed:

- V3 is this trainer, in this repository. No other project writes the edit.
- Each step applies one edit and keeps it only when the score rises. Averaging a population of edits is outside V3.
- The first tests use a scripted score and stand-in B tensors, with no model and no tokenizer. A real model on one GPU, in bf16, comes after those tests pass. The trainer follows the device of the parameters.

Any edit under `halo/trainers/` needs explicit approval before the code lands. `.github/sensitive-paths` lists that tree. Each work item names any other listed path it would touch.

## Work

### Stand-in loop

The constructor accepts a module whose parameter names contain `lora_B`, and it skips tokenization when no tokenizer and no conversations are passed. `train()` still clones, adds, scores and copies back. A test subclass overrides `resolve_reward` and returns the next scripted value. The base method still scores token rows, and it raises when a model path calls it with none. There is no scorer object, and the method does not forward to a callable.

The keep, undo, replay and refusal tests that replace the score move onto this fixture, so they build no Qwen model. The tests that read a real score stay on the tiny Qwen3 fixture until the batched score lands.

Files: `halo/trainers/weight_edit/trainer.py`, `tests/cpu/trainers/test_weight_edit_trainer.py`.

The new test returns a higher score on step 1 and a lower score on step 2. It fails unless the step-1 weights remain, the step-2 weights match the kept clone with `torch.equal`, and the history records kept then undone. A bf16 case on the same CPU tensors fails if noise that rounds to nothing is kept. `__init__` still takes `**kwargs` and raises on an unknown keyword: `tests/cpu/trainers/test_distributed_trainer_kwargs.py` binds the shared trainer bundle to every signature, and dropping `**kwargs` fails that test even though this trainer rejects the bundle at runtime.

Sensitive: `halo/trainers/`.

### Batched score

`resolve_reward` scores every conversation in one forward. Rows pad to the longest, pad positions stay out of the attention mask, and the mean runs over completion tokens only, matching the token-weighted mean the one-row score returns. A mean of per-row means disagrees as soon as the completions differ in length.

Files: `halo/trainers/weight_edit/trainer.py`, `tests/cpu/trainers/test_weight_edit_trainer.py`.

The test uses two conversations of different lengths on the tiny Qwen3 fixture. It fails if the batched score disagrees with the token-weighted mean taken one row at a time, or if a pad token enters the mean.

Sensitive: `halo/trainers/`.

### Saved adapter

At the end of `train()`, and after each kept step, the trainer writes the adapter with the PEFT model's own `save_pretrained`, then a small JSON file in the same directory: the next step, the seed, sigma and the score. The JSON is written last. Resume refuses a directory that lacks it. `save_model` on `halo/trainers/loop/checkpointing.py` stays unused. It reads `self.args`, calls `reshard_fsdp2_modules`, and writes through `halo/checkpoint/parallel/adapters.py`, the sharded adapter path. This trainer holds whole B matrices on one process. PEFT loads `adapter_config.json` and `adapter_model.safetensors`.

Files: `halo/trainers/weight_edit/trainer.py`, `tests/cpu/trainers/test_weight_edit_trainer.py`.

The test saves into a temporary directory, loads the adapter back, and fails unless every B matrix matches with `torch.equal`. It also fails if the JSON is present while the adapter file is missing.

Sensitive: `halo/trainers/`. It does not touch `halo/checkpoint/parallel/adapters.py`.

### Resume

`train(resume_from_checkpoint=directory)` reads that JSON, leaves the loaded B matrices in place, and draws the next step from the same seed stream. There is no optimizer state to restore. `resume_from_checkpoint=True`, which would search an output directory for the newest checkpoint, stays refused.

Files: `halo/trainers/weight_edit/trainer.py`, `tests/cpu/trainers/test_weight_edit_trainer.py`.

The test runs two scripted steps, saves, and resumes in a second trainer. It fails unless the next draw matches `build_perturbation` of the following step, and the B matrices match one uninterrupted run of the same scores.

Sensitive: `halo/trainers/`.

### Launch path

A config class, a training script and an example YAML, plus the human-docs row that names the script. `halo launch` indexes `scripts/training` by path, and a one-process launch runs Python. The script parses through `parse_script_args` (`halo/entrypoints/script.py`), which starts a process group. A group of one rank is allowed. The script refuses a world size above 1 before the model loads, and it does not call `distributed_trainer_kwargs` or `init_training_script`. Those helpers build a parallelism config, and no trainer class refuses expert or tensor parallelism, so calling them would admit axes this trainer cannot run. Axis sizes are not fields of this config, so an unknown key fails parsing.

The config's field types and defaults are tabled only in `agent-docs/reference/configuration-reference.md`. This page does not table them. `tests/cpu/conventions/test_docs_restate_no_config_fields.py` fails if another page tables those fields with a type or a default.

Files that exist today and change with this item: `human-docs/supported-matrix.md`, `agent-docs/reference/configuration-reference.md`, `agent-docs/reference/scripts-reference.md`, `agent-docs/reference/trainer-architecture.md`, `agent-docs/reference/weight-edit-design.md`.

Files this item adds: `halo/configs/<weight_edit.py>`, `scripts/training/<weight_edit.py>`, `examples/<weight_edit>/`.

The human-docs row points at the new script, with CP and PP both No, matching `SUPPORTS_CP` and `PP_REFUSAL` on [Trainer compatibility](trainer-architecture.md#trainer-compatibility). `tests/cpu/parallelism/test_docs_limitation_tables.py` (`test_human_trainer_table_matches_the_support_flags`) fails today because no row's script constructs `WeightEditTrainer`. It fails again if that script path does not name the class, or if a CP or PP cell says Yes. The same edit amends the sentence that every trainer runs expert, tensor and expert-tensor parallelism, in `human-docs/supported-matrix.md` and in `agent-docs/reference/trainer-architecture.md`: this trainer runs on one process.

A CPU test parses a config that sets an axis size and fails unless parsing raises. A second test calls the script's world-size check at size 2 and fails unless it raises. Neither test starts a process group.

Sensitive: none of these paths are listed. The script imports the trainer. Writing the script does not approve an edit under `halo/trainers/`.

### One GPU run

One process, bf16, a real LoRA model, the batched score, launched by the new script. The row goes in `tests/gpu/manifest.py` with the Python launcher and one process. Qwen3-0.6B, a handful of conversations and 20 steps match the CPU run that kept 12 of 20 and moved the score from -0.722 to -0.583 at sigma 0.01, in fp32, on 4 vCPUs, about 2.2 seconds a step. Which GPU runs the row is the open hardware choice.

Files: `tests/gpu/manifest.py`, `tests/gpu/<weight_edit_lora.py>`.

The test fails if a kept score does not rise, if the final score is not the score of the final weights, or if an undone step's B matrices fail `torch.equal` against the clone taken before the noise. It writes the adapter from the save item and fails if that directory does not reload.

Sensitive: none. The trainer edits are the earlier items.

## Verdicts

Held-out evaluation, distributed runs and the stock Trainer constructor stay deferred. [Weight-Edit Trainer](weight-edit-design.md) lists them under out of scope. Saving, resume and the launch path are in. A run that changes weights and writes nothing leaves nothing to load.

| Item | Verdict | Reason |
| --- | --- | --- |
| Saving the edited adapter | IN V3 | The kept B matrices are the artifact. A later load reads PEFT's adapter directory. |
| Held-out set | DEFERRED | Train, resume and load do not need a second set, and a stop rule would change the loop the fast tests pin. |
| Resume | IN V3 | An interrupted run continues from the last kept adapter and the next step of the same seed. There is no optimizer state. |
| Config class | IN V3 | Steps, sigma and seed are per-run settings, so they belong on the config the script parses. |
| Launch script and example YAML | IN V3 | The human-docs trainer table requires a script that constructs this trainer, and `halo launch` runs that script. |
| Distributed runs (`torchrun`, FSDP2, EP, TP, CP, PP) | DEFERRED | The edit clones whole B matrices on one process. `train()` already raises above one rank, and pipeline parallelism is already refused. Sharded matrices are a different trainer. |
| Stock `Trainer` constructor and training arguments | DEFERRED | `SKIPS_GRADIENT_UPDATE` already refuses the shared loop. The stock constructor would build an optimizer and aim the save at the sharded writer. |

## Decisions

### Score rows

The choices are the current pairs, `prompt` and `completion`, with every completion token in the mean, or chat messages scored only on the assistant tokens after the chat template.

Keep the pairs. The score, the CPU tests and the Qwen3-0.6B run are defined on them. A chat template can be rendered into the same rows later. Assistant-only masking is a second label rule, and the batched-score test would then pin that rule. The example YAML points at a JSONL file of those pairs.

### Held-out role

The choices are to leave the second set out of V3, to report its mean and keep climbing, or to stop when that mean falls.

Leave it out. If it is pulled into V3, report the second mean at the end and keep the climb on the training score. A stop rule needs a threshold this run has not set, and the fast tests would have to pin an early exit.

### Which matrices move

The choices are B only, as the trainer does now, or A and B together.

Stay on B. The clone, the noise and the bit-exact restore are defined on those matrices. Adding A widens the search and the saved file before the B path has a directory a loader accepts.

### Stock constructor

The choices are the keyword constructor, which skips `Trainer.__init__`, or calling `Trainer.__init__` with training arguments.

Keep the keyword constructor. The launch script builds it from the config. The stock constructor pulls in `halo/trainers/loop/checkpointing.py` and the shared mixin, both under `halo/trainers/`, and sets up an optimizer this trainer exists to avoid.

### Where the scripted score comes from

The choices are a test subclass that overrides `resolve_reward`, or a callable passed to the constructor for that method to call.

Use the override. A callable the method only calls is a wrapper with one job, which the style rules refuse. The tests already replace `resolve_reward`. The addition is a constructor that runs without a tokenizer.

### GPU for the real-model run

The choices are to name a machine in this scope, or to mark the manifest row as a one-process Python GPU test and run it on one GPU the Blackwell or Hopper image already uses.

Use one GPU, bf16, Qwen3-0.6B, with sigma 0.01 as in the CPU run. Do not start a multi-GPU job for this phase. The row runs on whichever single GPU already runs the Python-launcher tests in `tests/gpu/manifest.py`.

## Risks

bf16 stores a coarser step than fp32. Noise is drawn in fp32 on a CPU generator and then cast to the parameter dtype. Around magnitude 1 the bf16 step is about 0.008, so sigma 1e-3 added to a B matrix of that size rounds to zero. PEFT starts B at zero, where 1e-3 still changes bits, and the step grows as the values grow. Noise that rounds away leaves the score unchanged.

The keep rule is strict, so an equal score is undone and the clone is copied back. The stand-in tests cover that case on CPU bf16 tensors. The GPU run uses sigma 0.01 so the noise still changes stored bits at the start of the run.

`copy_` of the clone is bit-exact in bf16. Subtracting the noise is not. The undo test keeps using `torch.equal` against the clone, in fp32 and in bf16.

The batched mean is weighted by completion-token count. Pad tokens stay out of the attention mask and out of the mean. The CPU test with unequal lengths fails if a pad token is attended or enters the mean. In bf16 a batched matmul and a one-row matmul can score the same weights differently, because the accumulation order changes. The keep rule uses the batched score. The GPU test does not require that score to equal the fp32 CPU score.

Each step draws from a CPU generator seeded with `(seed << 32) + step`, then casts onto the parameter device and dtype. The same seed and step replay the draw on any device. CUDA's generator is not used. The JSON file records the next step, so resume continues that stream. A resume that started again at step 1 would repeat the first draw.

The edit assumes whole parameters, eval mode and dropout off. FSDP2 would shard the B matrices the clone treats as one tensor. Expert, tensor, context and pipeline parallelism split the model the edit applies to at once, so they stay outside V3. `train()` raises when the launcher world size is above 1.
