# General-capability check

The Halo rules disqualify a model that loses a lot of instruction following, knowledge, math or tool use
compared to its base. `evaluation/general_check.py` measures exactly that on small fixed samples and prints
base vs trained side by side, with deltas.

| skill | benchmark sample | items | metric |
|---|---|---|---|
| instruction following | IFEval | 200 | prompt-level strict accuracy (+ instruction-level) |
| knowledge | MMLU, 5 per subject | 285 | accuracy, answer letter parsed from the reply |
| math | GSM8K test | 250 | exact match of the `####` answer (last number as fallback) |
| tool use | BFCL simple_python | 200 | one correct call: name, required args, allowed values |

Greedy decoding with the model's own chat template (tools passed through `tools=` for BFCL). Plain
transformers + peft, nothing to install, nothing downloaded except the model: the samples are in
`evaluation/general_data/` (sources and licenses in `SOURCES.md` there). They are evaluation-only: never add
them to training data.

The scorers are compact re-implementations (no langdetect/nltk), so absolute numbers can differ a little
from the official harnesses. Both models go through the same code, so the **delta** is the number to read.

## Time

About 15-25 min per model on one H100 (most of it IFEval's long answers), so 30-60 min for the pair.
The base run is cached: run it once now, then only the trained model later.

## Run on Modal (how the team runs everything else)

```bash
# now, before the checkpoint is here: base only (saved under /mnt/halo/dj/reports/general/base)
modal run dj_modal/run_dj.py::general_check --only base

# the submitted model (GRPO partial run, step 225); its adapter_config points at the merged SFT model
modal run dj_modal/run_dj.py::general_check --adapter grpo-312/checkpoint-225 --name grpo-225

# adapter whose base path is not on this volume: say which model it sits on
modal run dj_modal/run_dj.py::general_check --adapter grpo-312/checkpoint-225 --model sft-merged-checkpoint-125 --name grpo-225

# a fully merged checkpoint
modal run dj_modal/run_dj.py::general_check --model final-grpo-312-checkpoint-225 --name final

# get the table
modal volume get halo-runs /dj/reports/general ./general-reports
```

If the checkpoint comes as a folder from someone else, upload it first:
`modal volume put halo-runs <local adapter dir> /dj/checkpoints/grpo/checkpoint-50`.
A GRPO/DPO adapter needs the model it was trained on (the merged SFT model). If that is not on the volume,
upload the SFT adapter too and apply both in order with the local command below (`--adapter sft --adapter grpo`).

## Run on any CUDA machine (Halo image or similar)

From the repository root:

```bash
bash evaluation/run_general_check.sh --limit 10 --out /tmp/gc_smoke        # smoke test, a few minutes
bash evaluation/run_general_check.sh --only base                           # base now, cached
bash evaluation/run_general_check.sh --model <merged-sft> --adapter <grpo-adapter> --name grpo
bash evaluation/run_general_check.sh --adapter <sft-adapter> --adapter <grpo-adapter> --name grpo
bash evaluation/run_general_check.sh --model <fully-merged-checkpoint> --name grpo-merged
```

Results go to `/tmp/dj_general` (`--out` to change): one folder per model with the raw outputs,
`comparison_<name>.txt` with the table, and `summary_<name>.json`.

## Reading the table

```
task                        n    base   trained   delta   ±2se  lost  won
IFEval (prompt strict)    200    ...
```

- `delta` is trained minus base, in points. A task that drops by more than 3 points is flagged `<-- DROP`
  (change with `--warn_drop`).
- `±2se` is the sample noise of the delta (paired). A drop smaller than that may be chance; a drop clearly
  larger is real.
- `lost` / `won` count items the base got right and the trained model got wrong, and the reverse.
- If something drops, open the raw outputs in the trained model's folder. The usual cause after DJ training
  is the model answering every prompt with a JSON playlist or dropping the format the prompt asked for.
  The fix is general replay data in SFT (see `scripts/generation/make_general_replay.py`) or a lower LoRA
  rank / learning rate / earlier checkpoint.
