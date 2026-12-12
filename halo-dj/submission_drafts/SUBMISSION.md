# Submission

<!-- DRAFT for competition/SUBMISSION.md. Keep every number in step with submission.yaml. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: modal
- Team lead: TODO @github-handle
- Branch of the public fork that holds the final code: TODO

## What changed and why

We post-trained Qwen3-4B-Instruct-2507 with Halo to build playlists from a real catalogue: given a mood or situation request and about 30 candidate tracks, the model returns an n-track playlist as JSON that uses only the candidates, skips the genre the listener wants to avoid and has at most 2 tracks per artist. LoRA SFT on rule-following playlists comes first, then offline GRPO (DAPO loss) on 8 sampled playlists per training prompt, scored by the evaluation code itself. The base model gets all rules right in about half the requests; the trained model in three out of four, with better mood fit.

## Result

Share of the 300 eval_test requests whose playlist follows every rule: 53.3% for the base model, 74.9% for ours (3 seeds, temperature 0.7, top-p 0.8, one H100, transformers + peft, bf16, training seed 42).

- follows every rule: 53.3 → 74.9
- max 2 tracks per artist: 56.7 → 75.7
- avoids the unwanted genre: 95.2 → 98.9
- no made-up tracks: 98.7 → 100.0
- right mood: 82.8 → 98.1
- matches reference playlist: 60.4 → 88.0
- preferred genre: 67.3 → 62.5 (a drop)

## How to reproduce

```bash
bash dj/evaluation/run_eval.sh --model TODO_HF_MERGED_MODEL_REPO
```

One H100; about TODO minutes for 3 seeds. Without `--model` the same command scores the base model.

## What it builds on

Qwen/Qwen3-4B-Instruct-2507 (Apache-2.0); MTG-Jamendo metadata (CC BY-NC-SA 4.0); JAMSessions requests, https://zenodo.org/records/15968495 (CC BY-SA 4.0).

## Limits

Preferred-genre precision drops after training (67.3 → 62.5). The reference playlists are rule-based, not human-rated, so "matches reference" measures agreement with the rules, not musical quality. Only English requests and the Jamendo catalogue were tested.

## Acknowledgment

- Rules read and accepted by: TODO @handle, 2026-12-DD
