# Halo personalization starter

Train a Bevel-style, synthetic workout scheduling policy. Compare a shared LoRA and a LoRA per user on whether the model respects preference and today's calendar. This initial task measures scheduling, not clinical advice or realistic health-coaching performance.

## Tonight, December 1

1. In the competition checkout, follow White Circle's participant setup and use the GPU environment supplied for your track. Keep the organizer's Halo version. Copy this folder into the checkout as `halo-personalization`.
2. From inside the Halo GPU environment, confirm the GPU and CLI with `nvidia-smi` and `halo launch --list`. Generate the data and configs:

```bash
python halo-personalization/prepare.py --template examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml
halo launch sft halo-personalization/configs/smoke.yaml
find halo-personalization/runs/smoke -name adapter_config.json
```

The smoke run uses rank 8, three optimizer steps, and a single user. Confirm an adapter checkpoint exists. If there is no supported GPU session yet, `python halo-personalization/prepare.py` still generates the data locally with no extra dependencies. The recipe's `model_name_or_path` is the base checkpoint to use for every arm. Use the same model and revision as the recipe.

## Tomorrow, December 2

Run the baseline and one adaptation experiment first. Run the shared adapter if those work and you can inspect the development predictions. In the competition GPU environment:

```bash
MODEL=$(python -c 'import yaml; print(yaml.safe_load(open("halo-personalization/configs/u1.yaml"))["model_name_or_path"])')
python halo-personalization/evaluate.py --cases halo-personalization/data/dev.jsonl --model "$MODEL" --predictions base.jsonl
python halo-personalization/evaluate.py --cases halo-personalization/data/dev.jsonl --model "$MODEL" --profile-card --predictions profile.jsonl

halo launch sft halo-personalization/configs/u1.yaml
halo launch sft halo-personalization/configs/u2.yaml
find halo-personalization/runs -name adapter_config.json
```

Use the final checkpoint directories printed by `find` for the commands below.

```bash
python halo-personalization/evaluate.py --cases halo-personalization/data/dev.jsonl --model "$MODEL" \
  --adapter u1 halo-personalization/runs/u1/checkpoint-128 --adapter u2 halo-personalization/runs/u2/checkpoint-128 \
  --predictions per-user.jsonl

halo launch sft halo-personalization/configs/shared.yaml
python halo-personalization/evaluate.py --cases halo-personalization/data/dev.jsonl --model "$MODEL" \
  --adapter shared halo-personalization/runs/shared/checkpoint-256 --predictions shared.jsonl
```

The checkpoint suffixes above assume every row is used in a single-GPU run and no change to the upstream recipe's split settings. Use the actual paths. Run the same commands with `data/test.jsonl` and distinct prediction filenames after freezing the setup. Share the recipe, generator, scorer, and per-case predictions so the comparison is rerunnable.

## What the numbers mean

- `feasible` counts choices that respect the calendar, including abstaining when both slots are busy.
- `preferred` counts the best feasible choice for the synthetic profile. Read `both_free` to see preference learning, and `preference_blocked` to see whether the model adapts.
- `invalid` counts outputs outside A, B, and C. The scorer counts these as misses.
- The prompted profile baseline gets the explicit preference as an explicit-information reference. The shared adapter gets an opaque user ID and the two individual adapters see only their own user's training examples. These are comparisons of different ways to supply the preference. If the adapters appear useful, add `--profile-card` to the model-with-adapter runs to test whether they add anything beyond the same explicit preference.
- The data controls calendar constraints and option order. The dev and test sets use different time combinations and prompts. This is a two-user synthetic smoke benchmark. It cannot establish real-user generalization.
