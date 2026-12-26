# Ministral 3 Cookbook

[Ministral 3](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16) is Mistral's family of dense
vision-language models in 3B, 8B and 14B. Each pairs a Pixtral vision tower with a text tower that rescales its
attention queries from position 16,384 on. Halo loads the model whole, and text rows never reach the vision
tower.

## Support

See the Ministral 3 row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes, and
[Rollout engines](../supported-matrix.md#rollout-engines) for online RL with vLLM and SGLang.

- **Checkpoints:** `mistralai/Ministral-3-8B-Instruct-2512-BF16` for the full fine-tune, preference and offline
  GRPO recipes, and `mistralai/Ministral-3-14B-Instruct-2512-BF16` for LoRA.
- **GPUs:** eight, at 4,096 tokens. The SFT and preference recipes used at most 70 GiB per GPU on H200s.
- **What ran:** both SFT recipes ran 20 steps on the releases on 8× H200 and on 8× B300, and DPO and SMPO ran 20
  steps on 8× H200. The offline GRPO recipe has not run on a release. For online RL, a weight push passed on both
  engines with the 3B, and nothing longer is recorded.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  halo launch sft examples/sft/ministral3/ministral3-8b-ultrachat-full.yaml -n 8 \
  --output_dir=/data/checkpoints/ministral-3-8b-sft
```

It trained 7,850 tokens per second per GPU on eight B300s, with 58 to 62 GiB in use on each.

### Other layouts

Add one of these to the full fine-tune command; a flag it already sets takes the new value.

- Packed rows, when your conversations are much shorter than `max_length`: `--packing=true --per_device_train_batch_size=1`
- TP2, which has not run on a release: `--tensor_parallel_size=2 --gradient_accumulation_steps=4`

### LoRA

The 14B on eight GPUs:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  halo launch sft examples/sft/ministral3/ministral3-14b-ultrachat-lora.yaml -n 8 \
  --output_dir=/data/checkpoints/ministral-3-14b-lora
```

The recipe picks its targets with a pattern that starts at `language_model`. Keep it: a plain list such as
`q_proj,v_proj` also matches the vision tower, and `all-linear` adapts the tower and the projector too.

### Images

Copy the full recipe:

```bash
cp examples/sft/ministral3/ministral3-8b-ultrachat-full.yaml ministral3-images.yaml
```

Point `dataset` at conversations whose messages hold image parts, then launch with room for the image tokens:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  halo launch sft ministral3-images.yaml -n 8 \
  --max_length=16384 --per_device_train_batch_size=1 --gradient_accumulation_steps=8 \
  --freeze_vision_tower=true --output_dir=/data/checkpoints/ministral-3-8b-images
```

Image training has not run on a Ministral 3 release, so check the loss on a few steps first. A row whose
image tokens push it past `max_length` stops the run, so filter such rows first. Image rows can't be packed. Drop
`--freeze_vision_tower=true` to train the tower as well. If your images sit in their own column, name it with
`--images_field=<column>`.

### Other methods

The preference recipes read the Tulu-3 mixture as published:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
halo launch smpo examples/preference/ministral3/smpo-ministral3-8b-tulu3-prefmix.yaml -n 8 \
  --output_dir=/data/checkpoints/ministral-3-8b-smpo
halo launch dpo examples/preference/ministral3/dpo-ministral3-8b-tulu3-prefmix.yaml -n 8 \
  --output_dir=/data/checkpoints/ministral-3-8b-dpo
```

DPO holds a frozen copy of the model on every GPU; SMPO holds none and needs about a third less memory.

For offline GRPO, copy the recipe:

```bash
cp examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-gsm8k.yaml ministral3-offline-grpo.yaml
```

Its `dataset` is a placeholder. Point it at your scored completions, then launch:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  halo launch grpo/offline ministral3-offline-grpo.yaml -n 8 \
  --output_dir=/data/checkpoints/ministral-3-8b-offline-grpo
```

Pick prompts the model sometimes fails. On 1,400 GSM8K prompts with four completions each, 1,304 groups scored a
tie, and a tied group trains nothing.

Method pages: [Preference](../training-methods/preference.md), [Offline GRPO](../training-methods/offline-grpo.md).

### GRPO

No recipe ships for Ministral 3, so this one starts from the template. Read
[Before a GRPO run](README.md#before-a-grpo-run) first. On the host, serve the SFT checkpoint with vLLM on GPU 4:

```bash
VLLM_MODEL=/data/checkpoints/ministral-3-8b-sft/checkpoint-<step> VLLM_CUDA_DEVICES=4 \
VLLM_TOOL_CALLING_FLAGS= VLLM_EXTRA_ARGS="--max-model-len 16384" \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

In the training container, copy the template:

```bash
cp examples/grpo/environmental/environmental-grpo-template.yaml ministral3-grpo.yaml
```

Set `dataset`, `environment_type` and `rewards`, then launch on GPUs 0–3:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  halo launch grpo/environmental ministral3-grpo.yaml -n 4 \
  --model_name_or_path=/data/checkpoints/ministral-3-8b-sft/checkpoint-<step> \
  --use_liger_kernel=false --rollout_adapter_sync=false \
  --output_dir=/data/checkpoints/ministral-3-8b-grpo
```

The empty `VLLM_TOOL_CALLING_FLAGS=` suits the template's `react_math`, which sends no tool schema. An
environment with native tools needs a tool parser, and Halo has not validated one for this model.

To use SGLang instead, stop the vLLM server, take the image from Halo 1.3.0 or later, serve the same checkpoint
and add `--rollout_backend=sglang --rollout_server_url=http://localhost:30000` to the trainer command:

```bash
SGLANG_MODEL="$HALO_SCRATCH/checkpoints/ministral-3-8b-sft/checkpoint-<step>" SGLANG_CUDA_DEVICES=4 \
  docker compose -f docker-compose.sglang.yml up -d sglang-server
```

## Settings that matter

- **vLLM's context window.** Cap a Halo checkpoint at `--max-model-len 16384`. vLLM does not apply the model's
  query scaling to it, so tokens past that position would be scored off-policy, and the trainer refuses a longer
  window. A Hub release has no such cap when you serve it with `--config-format mistral`. SGLang applies the
  scaling to both.
- **Weight sync.** Keep `rollout_adapter_sync: false`. Both engines take the full weights, and adapter sync is
  refused for this model.
- **Packing.** The recipes run unpacked, as they were measured. Packed documents stay apart on this text tower,
  so a text run can turn packing on.
- **System prompt and date.** The hub template adds a default system prompt, which states the day's date, to
  every conversation without one. Give your rows a system message if they must render the same on every day.
- **Liger.** Keep `use_liger_kernel: false`. Liger has no kernels for this class, so turning it on only warns.

## Limits

- There is no CP or pipeline parallelism, since neither has an implementation for this text tower.
- `text_only_model: true` is refused, so every run loads the vision tower.
- Reward modeling and classification have no recipe. transformers ships that head for the text tower alone,
  not for the composite the releases load as.
- The chat template refuses an empty assistant turn. The preference trainers drop a pair with an empty
  reply; remove such rows from SFT data yourself.

## Export and serve

A full fine-tune saves the whole model, with the vision tower exactly as it shipped if you trained on text.
Smoke-test it with `AutoModelForImageTextToText` ([snippet](README.md#smoke-test-a-checkpoint)). Merge the LoRA
adapter first:

```bash
halo run merge-peft-adapters --adapter_dir /data/checkpoints/ministral-3-14b-lora/checkpoint-<step> \
  --output_dir /data/models/ministral-3-14b-merged
```

To serve from the [host](README.md#serve-from-the-host), run SGLang on port 30000, which applies the query scaling
at any length:

```bash
SGLANG_MODEL="$HALO_SCRATCH/checkpoints/ministral-3-8b-sft/checkpoint-<step>" \
  docker compose -f docker-compose.sglang.yml up -d
```

## Reference

- [Ministral 3 model notes](../../agent-docs/models/ministral3.md) ↗: the measured runs on H200 and B300, the
  template's behavior, the LoRA pattern
- [Dense mistral3 towers](../../agent-docs/infrastructure/rollout-servers.md#dense-mistral3-towers) ↗: how each
  engine reads the query scaling
- [SFT](../training-methods/sft.md),
  [Async GRPO with Environments](../training-methods/async-grpo-environments.md)
- Model cards: [8B](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16),
  [14B](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16)
