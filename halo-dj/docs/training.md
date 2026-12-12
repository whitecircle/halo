# Halo training and evaluation

Training and evaluation commands. No language-model weights, GPU inference or training have been run. Independent dataset validation and a filtered local export are documented in [Jamendo validation](jamendo_validation.md). Tokenizer and frozen CPU sentence-encoder checks are complete; Halo runtime compatibility and competition licensing remain blockers.

Run Python module commands from the repository root on Windows or Linux. Bash launchers require Linux/Halo or WSL. Training requires the official Halo checkout/image and CUDA; this repository contains DJ code, not the Halo framework. Keep training dependencies separate from the Phase 1 environment.

Files: configs in `configs/training/`, evaluation scripts in `evaluation/`, checkpoint selection in `training/`, and builders in `scripts/generation/`. Data lives in `data/processed/jamendo/`, `data/synthetic/jamendo/` and `data/evaluation/jamendo/`.

## Prepare training data

Complete the reproducible audit/export commands in `docs/jamendo_validation.md` first. The SFT and DPO configs require `data/processed/jamendo/training_prepared/sft` and `dpo`, each containing a saved train/test DatasetDict. Its `test` split is the dedicated development validation set, never final test. Do not add `test_size`, which would re-split these rows. The prepared training variant has 2,326 rows; originals remain unchanged.

General replay is not enabled in the SFT config because the file is absent. If adding it later, review its license and pin its revision first:

```text
python -m scripts.generation.make_general_replay --rows 600 --seed 42 --out data/synthetic/jamendo/sft_general.jsonl
```

The original `data/evaluation/jamendo/eval_train.jsonl` is stale and must not be used. The validated export supplies `data/processed/jamendo/training_prepared/eval_train.jsonl` for exactly the retained SFT prompts. To recreate missing original train metadata, use the pinned original generator recipe in [the full audit](jamendo_validation.md#reproduce). The current generator uses a different artist partition and cannot reconstruct metadata for the original splits merely by keeping seed 42. Do not rebuild held-out sets as part of this correction.

Use the [corrected validation and export commands](validation/issue3_summary.md) to check the actual prepared training files. Auditing does not create a DatasetDict: `scripts.preprocessing.prepare_jamendo` performs the separate export.

## Evaluate later

GPU smoke test in the configured Halo environment:

```bash
bash evaluation/run_eval.sh --limit 20 --seeds 1
```

Python equivalent on Windows/Linux with CUDA configured:

```text
python -m evaluation.generate_dj --data data/evaluation/jamendo/eval_val.jsonl --out reports/dj/val_seed1.jsonl --seed 1
python -m evaluation.score_seeds --data data/evaluation/jamendo/eval_val.jsonl --out reports/dj/val_result.json reports/dj/val_seed1.jsonl
```

The Bash wrapper defaults to test data and seeds 1, 2 and 3. Use validation for development/checkpoint selection; reserve test for the final protocol. Default results go under `/tmp/dj_eval`. Use `--adapter <path>` or `--model <merged-path>` for a tuned model.

## Training recipes

These commands are future training recipes, not authorization to run training. First clear licensing, finish official competition setup in its own checkout, and verify parser, loader, collator and GPU memory in the matching image. The source review is pinned to Halo competition commit `f46dfdbb0bd1217101ed308fd449485d0602d01e` (1.3.1). Project folders and prepared data must be integrated into that checkout: `halo launch` resolves relative paths from its root.

```bash
halo launch sft configs/training/sft-qwen3-4b-dj-lora.yaml -n 1 --report_to=none
bash training/select_checkpoint.sh checkpoints/sft-qwen3-4b-dj-lora
```

Merge the selected adapter with the official Halo utility (not included here), then optionally run DPO:

```bash
python scripts/after_training/merge_peft_adapters.py --adapter_dir checkpoints/sft-qwen3-4b-dj-lora/checkpoint-<best> --output_dir checkpoints/sft-qwen3-4b-dj-merged
halo launch preference/dpo configs/training/dpo-qwen3-4b-dj-lora.yaml -n 1 --report_to=none
```

Offline GRPO, only after matching train rows are rebuilt and checked:

```bash
python -m scripts.generation.build_offline_grpo --model checkpoints/sft-qwen3-4b-dj-merged --data data/processed/jamendo/training_prepared/eval_train.jsonl --training-data data/processed/jamendo/training_prepared/sft_train.jsonl --out data/synthetic/jamendo/grpo/offline_grpo.jsonl --k 8
halo launch grpo/offline configs/training/offline-grpo-qwen3-4b-dj-lora.yaml -n 1 --report_to=none
bash training/select_checkpoint.sh checkpoints/offline-grpo-qwen3-4b-dj-lora checkpoints/sft-qwen3-4b-dj-merged
```

The GRPO builder checks input prompts against the current SFT training split before loading a model.

Preferred-genre reward (off by default): `--genre_weight 0.2` on the builder sets the reward of rows that name a genre to `0.8 * base + 0.2 * preferred_genre_precision`. `--rescore <earlier offline_grpo.jsonl>` recomputes rewards for completions already sampled, without a GPU. On Modal: `rescore_grpo --checkpoint checkpoint-125 --genre-weight 0.2`, then `train_grpo --checkpoint checkpoint-125 --genre-weight 0.2` (run name `grpo-genre0.2`, so earlier GRPO checkpoints are kept; score it with `select --run grpo-genre0.2`). General-performance evaluation, fresh held-out generation, source license clearance and GPU validation remain future work.
