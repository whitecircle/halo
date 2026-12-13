# Issue #3: dataset validation and preparation

> **Scope:** this summary is of the first dataset build (2026-12-09). The builds used for training were rebuilt with stable artist IDs and have 0 shared requests, songs or artists between splits; the 2,326-row variant below was not used for training.

PR #5's readiness claims were superseded after review found incorrect token counting, skipped DPO checks, false artist merges and a broken export command. The corrected [report](validation_report.md) and [JSON evidence](validation_report.json) validate the files used by the existing prepared training variant.

## Corrections

- Count actual token IDs after rendering the chat template, covering SFT and both full DPO sequences. A tokenizer load failure is a blocking result, not a successful character-based estimate.
- Require nonempty, equal-size SFT/DPO/evaluation files for train, validation and test. Validate every pair, prompt alignment, chosen/rejected response, catalogue metadata and rule constraint.
- Prefer stable source artist IDs. The name fallback folds case and spacing but preserves punctuation and accents. `RoeAudionews` and `roeaudionews` share `artist_438910`; `DK` and `[dK]` have different source IDs and remain separate. Generation and evaluation use the same identity function, including for older metadata carrying a stale `artist_key`.
- Declare scikit-learn in the builder, audit and export requirements.
- Separate auditing (`validate_jamendo`) from exporting (`prepare_jamendo`), and pass the actual source directories explicitly.

## Current dataset variant

Original 3,000/300/300 datasets remain unchanged. The separate prepared variant contains 2,326 train rows and the dedicated 300-row development validation split for both SFT and DPO. The final 300-row test set is excluded from the saved training DatasetDicts. This correction does not rebuild or overwrite held-out datasets.

All 2,926 pairs used in the prepared-train/original-held-out audit are checked, including the 2,326 training pairs. The report gives exact Qwen tokenizer statistics and input fingerprints. Character TF-IDF similarity is reported as a lexical screening tool; it does not prove semantic separation. The earlier pinned sentence-encoder analysis remains in [the full audit](../jamendo_validation.md).

## Audit the files that training uses

From the repository root, use the CPU audit environment with `requirements-validation.txt` installed:

```text
python -m scripts.preprocessing.validate_dataset --data-dir data/synthetic/jamendo --train-data-dir data/processed/jamendo/training_prepared --eval-dir data/evaluation/jamendo --train-eval data/processed/jamendo/training_prepared/eval_train.jsonl --catalogue data/processed/jamendo/jamendo_catalogue.jsonl --artist-metadata data/raw/jamendo-validation/raw.meta.tsv --tokenizer data/raw/qwen3-tokenizer --out reports/dataset_validation_fixed.md
```

This explicitly reads prepared train JSONLs and the matching fresh train evaluation metadata, alongside the original validation/test files. It never loads `data/evaluation/jamendo/eval_train.jsonl`. Verify that the prepared train JSONLs match the saved DatasetDicts before training; the export performs this round-trip check.

## Prepare a new local export, if needed

Do not rerun export into an existing output directory. For a new machine with the preserved source files and fresh matching train metadata, run the audit first and then the export in Python 3.12 with `requirements-data-export.txt` installed:

```text
python -m scripts.preprocessing.validate_jamendo --data-dir data/synthetic/jamendo --eval-dir data/evaluation/jamendo --train-eval data/synthetic/jamendo/validation_rebuild/eval_train.jsonl --catalogue data/processed/jamendo/jamendo_catalogue.jsonl --artist-metadata data/raw/jamendo-validation/raw.meta.tsv --tokenizer data/raw/qwen3-tokenizer --embedding-model <local-all-MiniLM-L6-v2-snapshot> --halo-source data/raw/halo-reference --report reports/jamendo_validation.json
python -m scripts.preprocessing.prepare_jamendo --report reports/jamendo_validation.json --out data/processed/jamendo/training_prepared --result reports/jamendo_prepared.json
```

If fresh train metadata is missing, reproduce the original generator revision as described in [the full audit](../jamendo_validation.md#reproduce). The current generator changes artist partitioning and must not be used to reconstruct metadata for the old splits. New builds need a separate directory and matching metadata from that same build. Check rare-mood coverage before selecting a new partition; a stable-ID partition can legitimately fail the builder's minimum-coverage check.

## Remaining scope

Automated dataset checks do not verify the official Halo parser, collator, GPU memory fit, musical quality or competition licensing. Those concerns remain separate from this code correction; see [the existing blockers](../jamendo_validation.md#licensing-and-competition-blockers). Targets and preferences are rule-generated. No training, dataset publication or original-data replacement was performed.
