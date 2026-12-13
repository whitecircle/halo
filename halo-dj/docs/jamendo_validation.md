# Jamendo validation for issue #3

> **Scope:** this audit is of the first dataset build (2026-12-09). Its findings (one artist identity shared across splits, near-duplicate requests) were fixed in the builder, and the 3,000- and 6,000-example builds used for training were rebuilt with stable artist IDs: 0 shared requests, songs or artists between splits. The 2,326-row filtered variant described here was not used for training. The licensing blockers below are resolved: the organisers confirmed the non-commercial data licence is fine for the competition.

Reviewed 2026-12-09. Data checks pass with the qualifications below. Competition training and release remain blocked by licensing clearance and a Halo runtime check. No LLM inference, model training, additional playlist collection or dataset publication was performed. The frozen sentence encoder ran on CPU solely to detect similar requests.

Machine-readable evidence: [original audit](validation/jamendo_audit.json) and [prepared-data audit](validation/jamendo_prepared.json). They contain hashes, counts and row references, not source dataset examples. Full request-pair review stays local in `reports/jamendo_validation.semantic.jsonl`. Row numbers are one-based.

## Structure and response validation

The catalogue has 18,486 tracks. Each original SFT and DPO split has 3,000 train, 300 validation and 300 test rows. All 3,600 pairs pass:

- SFT roles are system/user/assistant. DPO has system/user prompts and separate assistant-only chosen/rejected lists.
- SFT equals DPO prompt plus chosen; evaluation metadata has the identical prompt.
- Each prompt contains exactly 30 unique catalogue tracks with distinct recording groups, correct displayed metadata and matching evaluation metadata.
- Chosen answers are strict playlist JSON with correct titles/artists, candidate IDs, count, artist limit, genre and mood constraints. They equal the evaluation gold IDs.
- Rejected answers have the same JSON schema, differ from chosen, and violate at least one checked constraint or mood rule. Counts in the JSON report overlap because one rejection can break several rules.

These are rule-generated preference pairs. Passing the checks does not establish human preference or musical quality. A human review of playlists remains outstanding.

## Exact and semantic split overlap

Original splits share no candidate track IDs, recording groups, exact artist strings or normalized request strings. Case-folded artist checks find one shared identity between train and test: `RoeAudionews` / `roeaudionews`. The official `raw.meta.tsv` confirms both map to `artist_438910`. Punctuation folding also flags `DK` / `[dK]`, but their IDs are `artist_432148` and `artist_004227`; they are distinct and are not merged. Stable artist IDs reveal no other cross-split identity overlap.

The original builder partitions by display name, allowing case variants of one artist to cross splits. The preparation step excludes every training row containing the held-out artist, including distractor candidates. It leaves the original artist partition, validation and final test files unchanged. Future new dataset builds should partition by artist ID; this PR does not rebuild or move the held-out sets.

Semantic audit: pinned `sentence-transformers/all-MiniLM-L6-v2`, snapshot `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, normalized embeddings and cosine similarity on request text only. Song lists and responses are excluded. All requests fit the encoder's 256-token limit. The threshold 0.95 is a conservative filtering policy, not a calibrated probability or proof of duplicate full examples.

| Pair | Cosine >= 0.90 | Cosine >= 0.95 | Cosine >= 0.98 |
|---|---:|---:|---:|
| Train–validation | 165 | 7 | 1 |
| Train–test | 78 | 9 | 3 |
| Validation–test | 17 | 0 | 0 |

All 16 pairs at 0.95 were inspected as request paraphrases or closely overlapping intent and conservatively excluded from training. Scores below 0.95 can still hide paraphrases. Semantic similarity of a short request does not mean the full task is identical: candidate lists are disjoint. Lower-score flags and human playlist quality remain review limitations, rather than a claim of zero semantic overlap.

The derivative removes 660 artist-overlap rows and 16 semantic-overlap rows, with two rows in both groups: 674 removed, **2,326 retained training examples** for both SFT and DPO. Dedicated validation remains 300 examples; final test remains 300. Removing whole rows avoids changing candidate lists or rule targets. Original train contains 15 extra repeated request texts and test contains one; these have different candidate lists and are reported, not silently deleted.

Held-out requests were used only for dataset contamination checks and filtering. No model outputs, final-test performance scores or test-driven hyperparameter selection were used. This is a new training-data variant; future results must identify it and cannot be compared as if it were the original 3,000-row run.

## Qwen token lengths

Tokenizer: `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`. Only tokenizer/config files were downloaded. Counts use its chat template without truncation; full DPO sequences include the prompt and each response separately. Tokenizer-file hashes and full statistics are in the audit.

| Split | SFT/chosen p50 | p95 | p99 | Maximum | DPO rejected maximum | Prompt maximum |
|---|---:|---:|---:|---:|---:|---:|
| Train | 1,497 | 1,629 | 1,699 | 1,781 | 1,782 | 1,347 |
| Validation | 1,496 | 1,633 | 1,691 | 1,762 | 1,746 | 1,335 |
| Test | 1,498 | 1,613 | 1,649 | 1,679 | 1,693 | 1,264 |

No original SFT row or DPO side exceeds `max_length: 4096`; the derivative is a subset and also fits. Maximum chosen/rejected completion lengths are 478/477 tokens. This rules out length-driven drops/cuts for these rows under that limit, subject to confirming the actual image's preprocessing. It does not establish GPU memory fit.

## Fresh train evaluation and Halo paths

The stale `data/evaluation/jamendo/eval_train.jsonl` was not loaded. A seed-42 train-only rebuild into `data/synthetic/jamendo/validation_rebuild/` reproduced all 3,000 original SFT and DPO rows exactly as JSON values. Its fresh evaluation metadata matches every current prompt and includes `avoid_tags`. The filtered export contains evaluation rows for exactly the retained training examples.

Prepared local artifacts:

| Path | Content |
|---|---|
| `data/processed/jamendo/training_prepared/sft/` | Hugging Face DatasetDict: train 2,326; test 300 from development validation |
| `data/processed/jamendo/training_prepared/dpo/` | Same split assignment for DPO |
| `data/processed/jamendo/training_prepared/sft_train.jsonl` | Retained SFT rows for training-boundary checks |
| `data/processed/jamendo/training_prepared/dpo_train.jsonl` | Retained DPO rows |
| `data/processed/jamendo/training_prepared/eval_train.jsonl` | Fresh evaluation metadata for retained train prompts |
| `data/processed/jamendo/training_prepared/selection.json` | Original row numbers excluded by the recorded policy |

Both DatasetDicts are saved and reloaded with row-for-row equality checks. Halo calls its development evaluation split `test`; these files contain **no final-test examples**. All source files are SHA-256 checked before and after preparation.

SFT/DPO YAML now points to those saved DatasetDict directories and omits `test_size`. In the reviewed Halo loader, setting `test_size` on an existing train/test DatasetDict concatenates and re-splits it. SFT's missing `sft_general.jsonl` dependency and its replay ratio were removed; no additional replay data was downloaded. DPO's merged-model path is intentionally absent until an SFT model is trained and merged. The offline-GRPO input is also a future generated artifact, not an available dataset.

Official Halo review is pinned to competition commit `f46dfdbb0bd1217101ed308fd449485d0602d01e`, version 1.3.1. Static source review confirms the message contracts, continuation-only DPO format, local `save_to_disk` loading and split behavior. The launcher inside the image is `halo launch`. Source-file hashes are recorded. The independent audit used Python 3.14 and CPU libraries; Arrow export used Python 3.12. Halo itself requires Python >=3.12,<3.13 and its matching Linux image. No full Halo parser, loader pipeline, collator or GPU run was executed; **runtime compatibility remains unverified**. This Windows host has neither WSL nor Docker installed.

The project is a data-preparation repository, not a valid competition submission checkout. Before future competition jobs, complete the organizer's setup and acknowledgment in the separate private Halo checkout, select the appropriate track (`ft-hf` for this Qwen model), and integrate these project files there. Do not treat this PR as a competition submission.

## Licensing and competition blockers

The [MTG-Jamendo license notice](https://github.com/MTG/mtg-jamendo-dataset#license) assigns metadata CC BY-NC-SA 4.0, code Apache 2.0 and audio individual licenses. It limits use to noncommercial research/academic work and requires Jamendo authorization for other uses. The metadata license requires attribution and preserves its noncommercial and share-alike terms. No audio is used here. These facts do not establish that a prize-based post-training competition is permitted.

[JAMSessions v1 on Zenodo](https://zenodo.org/records/15968495) lists CC BY-SA 4.0. Preserve its attribution and share-alike obligations. Do not assume that putting the mixed dataset under the more restrictive Jamendo license resolves the two sources' terms.

The [Halo Competition Terms](https://whitecircle.com/halo/competition/terms), sections 4.2 and 6, require compatible source rights and attribution. They preserve third-party licenses but also specify publication and rights granted to White Circle. The competition's [submission manifest](https://github.com/whitecircle/halo/blob/f46dfdbb0bd1217101ed308fd449485d0602d01e/competition/submission.yaml) requires the full training dataset and model on Hugging Face, public for final submission. A source being public does not supply these rights.

Before competition training or publication, obtain written clarification from Jamendo and the organizers covering prize participation, model distribution, dataset redistribution and the organizer's reuse rights. No clearance or outreach was performed. Base-model track eligibility, exact submission setup and final runtime compatibility also need confirmation in the official checkout. Dataset cards must disclose rule-generated targets, source versions, filtering, and generation-model attribution.

## Reproduce

Run all module commands from this repository's root. Keep original input files in place. Use a new output directory for each export; existing output directories are refused. The audit needs the local encoder snapshot and Qwen tokenizer, but never downloads them implicitly. Install `requirements-validation.txt` in a separate CPU environment; for a CPU-only torch wheel use the official PyTorch CPU index. Export uses Python 3.12 and `requirements-data-export.txt`. These environments do not replace the Halo image. Corrected commands for auditing the existing prepared variant are in [the issue summary](validation/issue3_summary.md).

The existing fresh train metadata can be reused after its prompt/hash checks. If it is missing, reconstruct it with the original generator revision below, into an absent output directory. PR #5 changed artist partitioning; the current generator with seed 42 does not reproduce the original files. The archived original generator is repository code, not downloaded code, and does not change the working source tree. Do not rebuild validation or test.

```text
python -m unittest discover -s tests -v
python -c "from pathlib import Path; import subprocess; p=Path('reports/build_dataset_original.py'); p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(subprocess.check_output(['git','show','3df103c779e582ebbbf294ea55cc3bd925112d8e:scripts/generation/build_dataset.py']))"
python reports/build_dataset_original.py --catalogue data/processed/jamendo/jamendo_catalogue.jsonl --jam_train data/processed/jamendo/jam_mapped_balanced.jsonl --jam_test data/processed/jamendo/jam_mapped_balanced.jsonl --splits train --seed 42 --out data/synthetic/jamendo/validation_rebuild --test_dir data/evaluation/jamendo --write_train_eval
python -m scripts.preprocessing.validate_jamendo --train-eval data/synthetic/jamendo/validation_rebuild/eval_train.jsonl --artist-metadata data/raw/jamendo-validation/raw.meta.tsv --tokenizer data/raw/qwen3-tokenizer --embedding-model <local-all-MiniLM-L6-v2-snapshot> --halo-source data/raw/halo-reference --report reports/jamendo_validation.json
python -m scripts.preprocessing.prepare_jamendo --report reports/jamendo_validation.json --out data/processed/jamendo/training_prepared --result reports/jamendo_prepared.json
```

For fresh machines, fetch the official metadata from `https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data/raw.meta.tsv` and verify hash `bb1efa2876536cbe1a8b67db5dda15249ca144f0cff69e481b638803cbdc9aca`. Check out the Halo commit above into the ignored reference folder. Download Qwen's `tokenizer.json`, `tokenizer_config.json`, and `config.json` at the pinned revision into the tokenizer folder and write that revision to `revision.txt`. Fetch the pinned MiniLM snapshot into an encoder cache. All model/tokenizer file hashes are checked into the audit for comparison. No source dataset or model weight is committed in this PR.

The JSON report lists the measured versions, hashes, threshold and selections. Python 3.14 export initially failed in Arrow serialization; the successful export uses the separate Python 3.12 stack. Final acceptance must include the matching Halo image's CPU data/parser/collator check and a separately authorized GPU smoke test. Training and publication remain stopped until the unresolved blockers above are cleared.
