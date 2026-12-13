# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: none
- Team lead: @gorovuha
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained Qwen3-4B-Instruct-2507 with Halo to act as a DJ: given a mood or situation request and about 30 real MTG-Jamendo candidate songs, it returns a JSON playlist chosen only from the candidates, with the exact count, no duplicates, the avoided genre never and at most 2 songs per artist. Training is LoRA SFT on 6,000 examples (requests from JAMSessions plus template requests), then offline GRPO whose reward is the evaluation code itself (rules, mood fit, overlap with the reference playlist). Checkpoints were chosen on a validation split; train, validation and test use different artists and songs. Everything is in `halo-dj/`: data building, Halo configs, the evaluation, and a Modal runner for every GPU step.

## Result

Playlists that follow every rule, % of 300 test requests: **54.9 → 92.4** (base model → ours). One H100, bf16, eval seeds 1, 2, 3 (3 repeats), temperature 0.7, top-p 0.8, top-k 20, max 1200 new tokens, batch 16; training seed 42.

| Point | Base | Ours |
| --- | --- | --- |
| follows every rule | 54.9 | 92.4 |
| at most 2 songs per artist | 60.7 | 92.4 |
| avoids the unwanted genre | 94.6 | 100.0 |
| no made-up songs | 98.6 | 100.0 |
| valid JSON | 100.0 | 100.0 |
| exact count | 100.0 | 100.0 |
| no duplicates | 100.0 | 100.0 |
| right mood (precision) | 83.4 | 99.0 |
| matches reference playlist | 62.3 | 96.0 |
| preferred genre (precision) | 70.9 | 70.4 |

## How to reproduce

```bash
bash halo-dj/evaluation/run_eval.sh --model gorovuha/halo-dj-qwen3-4b --data_repo gorovuha/halo-dj-jamendo-6k
```

One H100, about 20 minutes for 3 seeds, including downloading the model and data from the Hub. For the base model: `--model Qwen/Qwen3-4B-Instruct-2507`.

## What it builds on

- [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (Apache-2.0)
- [MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset) metadata (CC BY-NC-SA 4.0)
- [JAMSessions](https://zenodo.org/records/15968495) requests (CC BY-SA 4.0)

## Limits

Most of the gain comes from SFT; GRPO adds nothing measurable on top of it (92.4 vs 92.6 for SFT alone on test, within noise; GRPO was chosen on validation, 95.8 vs 95.4). Preferred-genre precision does not improve (70.9 to 70.4), and a genre reward did not help. Gold playlists come from tag rules, not human taste; the model sees metadata, not audio. English requests only. The dataset is CC BY-NC-SA 4.0 (non-commercial) because of MTG-Jamendo.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @gorovuha, 2026-12-10
