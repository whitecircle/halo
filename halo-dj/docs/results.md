# Results

Checkpoints are chosen on eval_val (`results/select_*/ranking.txt`, 1 seed, greedy); the chosen one is run on
eval_test once: mean ± std over 3 seeds, temperature 0.7, top-p 0.8, `bash evaluation/run_eval.sh`.
Raw files: `results/6k/` (6,000-example build) and `results/` (3,000-example build).

The two builds split artists differently: each build's training set shares most songs and artists with the
other build's validation and test splits (the 6k train set holds 2,005 of the 2,976 songs and 209 of the 299
artists of the 3k eval_test). So every model is selected and scored only on the splits of its own build.

## 6,000-example build (submitted)

| metric | untrained | 6k SFT-300 | 6k SFT+DPO-50 | 6k GRPO-50 (submitted) |
|---|---|---|---|---|
| Follows every rule | 54.9 ± 1.9 | 92.6 ± 0.2 | 92.4 ± 0.6 | 92.4 ± 0.2 |
| Max 2 tracks per artist | 60.7 ± 1.2 | 92.6 ± 0.2 | 92.4 ± 0.6 | 92.4 ± 0.2 |
| Avoids the unwanted genre | 94.6 ± 0.5 | 100 | 100 | 100 |
| No made-up tracks | 98.6 ± 0.2 | 100 | 100 | 100 |
| Valid JSON, exact count | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| Right mood | 83.4 ± 0.2 | 99.0 ± 0.1 | 98.8 ± 0.1 | 99.0 ± 0.1 |
| Matches reference playlist | 62.3 ± 0.2 | 96.0 ± 0.1 | 96.0 ± 0.1 | 96.0 ± 0.1 |
| Preferred genre | 70.9 ± 0.3 | 70.5 ± 0.5 | 70.6 ± 0.1 | 70.4 ± 0.6 |

## 3,000-example build (first runs)

| metric | untrained | 3k SFT-125 | 3k SFT+DPO-150 | 3k GRPO-225 |
|---|---|---|---|---|
| Follows every rule | 53.3 ± 1.0 | 69.0 ± 1.2 | 70.6 ± 0.8 | 74.9 ± 1.6 |
| Max 2 tracks per artist | 56.7 ± 1.2 | 69.9 ± 1.2 | 71.2 ± 0.8 | 75.7 ± 1.1 |
| Avoids the unwanted genre | 95.2 ± 0.2 | 98.7 ± 0.3 | 99.2 ± 0.2 | 98.9 ± 0.3 |
| No made-up tracks | 98.7 ± 0.3 | 100 | 100 | 100 |
| Valid JSON, exact count | 99.9 / 99.6 | 100 / 99.9 | 100 / 100 | 100 / 100 |
| Right mood | 82.8 ± 0.5 | 98.7 ± 0.1 | 98.8 ± 0.1 | 98.1 ± 0.3 |
| Matches reference playlist | 60.4 ± 0.2 | 88.5 ± 0.5 | 88.7 ± 0.1 | 88.0 ± 0.4 |
| Preferred genre | 67.3 ± 0.2 | 63.3 ± 0.2 | 62.3 ± 0.2 | 62.5 ± 1.1 |

Compare the gains over each untrained row; the untrained model scores about the same on both test splits.

## Checkpoint selection (eval_val score)

| run | starts from | best step | eval_val score | its SFT model |
|---|---|---|---|---|
| 3k DPO | SFT-125 | 150 | 87.7 | 87.5 |
| 3k GRPO, partial build (312 groups) | SFT-125 | 225 | 88.9 | 87.5 |
| 3k GRPO, full build (1,148 groups) | SFT-125 | 875 | 87.0 | 87.5 |
| 3k GRPO, genre reward w=0.2 | SFT-125 | 250 | 88.0 | 87.5 |
| 6k DPO | SFT-300 | 50 | 95.8 | 95.4 |
| 6k GRPO (414 groups), submitted | SFT-300 | 50 | 95.8 | 95.4 |
| 6k GRPO, genre reward w=0.2 (416 groups) | SFT-300 | 50 | 95.5 | 95.4 |

The 3k runs are scored on the 3k validation split, the 6k runs on the 6k one. The submitted model is 6k GRPO-50:
tied with 6k DPO-50 on the eval_val score and ahead of it on reference overlap (96.0 vs 95.8). The 6k GRPO
build sampled 1,500 eval_train prompts with k=8; in 1,086 of them all 8 rewards tied, so 414 groups were kept
(mean reward 0.985).

Preferred genre is the weak metric. On the 6k eval_test the reference playlists themselves score 71.1%, so the
model (70.4) already matches them; using every wished-genre candidate while keeping the rules would allow 80.4%,
but only by ignoring mood. Only 68 of the 300 test requests name a genre. The genre reward (w=0.2, 3k build) raised preferred-genre precision on eval_val from 59.5 to at most
65.0, at a cost in the other metrics, so it was not used.
On the 6k model (groups resampled with the genre term, 416 kept) its best checkpoint scores 70.7 ± 0.5 on
preferred genre on eval_test against 70.4 ± 0.6 for the submitted model, and 91.9 ± 0.4 against 92.4 ± 0.2 on
following every rule: no gain beyond noise, so it was not used either (`results/6k/final_test_grpo-genre0.2_checkpoint-50/`).
