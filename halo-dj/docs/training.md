# Training and evaluation

How the submitted model (`gorovuha/halo-dj-qwen3-4b`) was trained and scored. Every GPU step ran on Modal, one H100, on
the Halo 1.3.0 image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`), driven by `dj_modal/run_dj.py`. Results are in
[results.md](results.md).

## Data

The 6,000-example build: [gorovuha/halo-dj-jamendo-6k](https://huggingface.co/datasets/gorovuha/halo-dj-jamendo-6k)
(SFT 6,000 / 300 / 300, DPO pairs, `eval_*` rows with candidates and gold playlists). Train, validation and test use
different artists and share no song or request. The first runs used a 3,000-example build of the same pipeline; its
splits divide artists differently, so each model is selected and scored only on its own build ([data.md](data.md)).

```bash
modal volume put halo-runs <path to the 6k data folder> /dj6k/data
DJ_DATASET=dj6k modal run dj_modal/run_dj.py::prepare
```

## Steps (6k build, as run)

```bash
export DJ_DATASET=dj6k
modal run dj_modal/run_dj.py::baseline                                  # untrained model on eval_test, 3 seeds
modal run dj_modal/run_dj.py::train_sft                                 # SFT, configs/training/sft-qwen3-4b-dj-lora.yaml
modal run dj_modal/run_dj.py::select --run sft                          # every checkpoint on eval_val: best 300 of 344
modal run dj_modal/run_dj.py::train_dpo --checkpoint checkpoint-300     # DPO on the merged SFT model (not submitted)
modal run dj_modal/run_dj.py::build_grpo --checkpoint checkpoint-300    # 1,500 prompts x 8 samples -> 414 groups
modal run dj_modal/run_dj.py::train_grpo --checkpoint checkpoint-300    # offline GRPO, configs/training/offline-grpo-qwen3-4b-dj-lora.yaml
modal run dj_modal/run_dj.py::select --run grpo                         # best 50 on eval_val (95.8)
modal run dj_modal/run_dj.py::final_test --run grpo --checkpoint checkpoint-50
modal run dj_modal/run_dj.py::general_check --adapter grpo/checkpoint-50 --name grpo6k-50
modal run dj_modal/run_dj.py::merge_final --run grpo --checkpoint checkpoint-50 --sft-checkpoint checkpoint-300
```

Checkpoints are chosen on validation only (mean of "follows every rule", mood precision and reference overlap; greedy,
1 seed); the chosen one is run on test once, 3 seeds, temperature 0.7, top-p 0.8. Training seed 42.

Without Modal, the same steps run in the Halo image:

```bash
halo launch sft configs/training/sft-qwen3-4b-dj-lora.yaml -n 1 --report_to=none
python -m scripts.generation.build_offline_grpo --model <merged SFT> --data <eval_train> --training-data <eval_train> --out offline_grpo.jsonl --k 8
halo launch grpo/offline configs/training/offline-grpo-qwen3-4b-dj-lora.yaml -n 1 --report_to=none
```

## Score a model

One command, run on the base model and on ours (3 seeds, about 20 minutes on one H100):

```bash
bash evaluation/run_eval.sh --model gorovuha/halo-dj-qwen3-4b --data_repo gorovuha/halo-dj-jamendo-6k
bash evaluation/run_eval.sh --model Qwen/Qwen3-4B-Instruct-2507 --data_repo gorovuha/halo-dj-jamendo-6k
```

General skills (IFEval, MMLU, GSM8K, BFCL): [general_check.md](general_check.md).
