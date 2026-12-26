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

This run trained 7,850 tokens per second per GPU on eight B300s, using 58 to 62 GiB on each GPU.

### Other layouts

Add one of these to the full fine-tune command. If the command already sets a flag, the new value
replaces it.

- If your conversations are much shorter than `max_length`, you can pack the rows:
  `--packing=true --per_device_train_batch_size=1`
- You can also try TP2, but it has not run on a release:
  `--tensor_parallel_size=2 --gradient_accumulation_steps=4`

### LoRA

The 14B on eight GPUs:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  halo launch sft examples/sft/ministral3/ministral3-14b-ultrachat-lora.yaml -n 8 \
  --output_dir=/data/checkpoints/ministral-3-14b-lora
```

Keep the pattern that the recipe uses to select the target modules, which starts at `language_model`. If
you use a plain list like `q_proj,v_proj`, it also matches the vision tower. `all-linear` adapts both the
vision tower and the vision projector, as well as the language model.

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

Image training has not been run on any of the Ministral 3 releases, so if you want to train on images, check
the loss on a few steps first.

If a row's image tokens push it past `max_length`, the run stops. If you have such rows, filter them out
before training. Image rows cannot be packed.

The vision tower is frozen here. If you want to train it too, remove `--freeze_vision_tower=true`. If your
images are in their own column, name it with `--images_field=<column>`.

### Other methods

The preference recipes read the Tulu-3 mixture as published:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
halo launch smpo examples/preference/ministral3/smpo-ministral3-8b-tulu3-prefmix.yaml -n 8 \
  --output_dir=/data/checkpoints/ministral-3-8b-smpo
halo launch dpo examples/preference/ministral3/dpo-ministral3-8b-tulu3-prefmix.yaml -n 8 \
  --output_dir=/data/checkpoints/ministral-3-8b-dpo
```

DPO keeps a frozen copy of the model on every GPU. SMPO does not, and needs about a third less memory.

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

Choose prompts that the model sometimes gets wrong. On 1,400 GSM8K prompts, with four completions per prompt,
1,304 groups were ties, and a tied group doesn't train anything.

See the [Preference](../training-methods/preference.md) and
[Offline GRPO](../training-methods/offline-grpo.md) pages for more information.

### GRPO

Because there is no Ministral 3 recipe for online or environment GRPO, this run starts from the template. Read
[Before a GRPO run](README.md#before-a-grpo-run) first.

On the host, start vLLM on GPU 4 to serve the SFT checkpoint:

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

With the template's `react_math`, which doesn't send a tool schema, the empty `VLLM_TOOL_CALLING_FLAGS=`
works. If you use an environment with native tools, you need a tool parser, and Halo has not validated one for
this model.

To use SGLang instead of vLLM, stop the vLLM server, use the image from Halo 1.3.0 or newer, serve the same
checkpoint and add `--rollout_backend=sglang --rollout_server_url=http://localhost:30000` to the trainer
command:

```bash
SGLANG_MODEL="$HALO_SCRATCH/checkpoints/ministral-3-8b-sft/checkpoint-<step>" SGLANG_CUDA_DEVICES=4 \
  docker compose -f docker-compose.sglang.yml up -d sglang-server
```

## Settings that matter

- **vLLM's context window.** Cap a Halo checkpoint at `--max-model-len 16384`. vLLM doesn't apply the model's
  query scaling to such a checkpoint, so it would score tokens past that position off-policy, and the trainer
  refuses to use a larger window. A Hub release can be served without this cap when you use
  `--config-format mistral`. SGLang applies the query scaling to both.
- **Weight sync.** Keep `rollout_adapter_sync: false`. Both engines use the full weights, and adapter sync is
  refused for this model.
- **Packing.** The recipes are run without packing, as they were measured. Packed documents are not allowed to
  attend to each other in the text tower, so you may enable packing for a text run.
- **System prompt and date.** The template in the model repo adds a default system prompt to a conversation
  that doesn't have one. That prompt includes the day's date. If your conversations must be identical every
  day, give them a system message.
- **Liger.** Keep `use_liger_kernel: false`. Liger does not have kernels for this model class, so setting it
  to true only results in a warning.

## Limits

- There is no support for CP or pipeline parallelism, as there is no implementation of either for this text
  tower.
- `text_only_model: true` is refused, so every run loads the vision tower.
- There is no recipe for reward modeling or classification. transformers has that head for the text tower
  only, not for the composite that the releases load as.
- The chat template raises an exception if it is given an empty assistant turn. The preference trainers
  drop a pair with an empty reply, but you have to remove such rows from your SFT data yourself.

## Export and serve

With a full fine-tune, the save contains the entire model. If you trained on text, the vision tower in it is
exactly as it shipped. You can smoke-test the save with `AutoModelForImageTextToText`
([snippet](README.md#smoke-test-a-checkpoint)). If you trained a LoRA adapter, merge it first:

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
