# Mistral 4 MoE Cookbook

[Mistral Small 4 119B](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603) has 128 routed experts
plus a shared expert and picks four per token. It uses MLA attention and ships with a Pixtral vision
encoder. The recipe trains on text and keeps the multimodal wrapper intact. The public checkpoint stores its
language-model weights in FP8, which expert-parallel runs decode to BF16 while loading.

## Support

Modes: the Mistral4 MoE row of the [Supported Matrix](../supported-matrix.md#model-families); online RL:
[Rollout engines](../supported-matrix.md#rollout-engines).

- **Checkpoint:** `mistralai/Mistral-Small-4-119B-2603` as published, its Hugging Face shards only (113 GiB in
  FP8). The repository also holds a Mistral-format copy (`consolidated-*`) that no loader here reads.
- **GPUs:** eight at EP8, 16 experts per GPU, at 32,000 tokens.
- **Disk:** the FP8 download. A BF16 copy, for a run without expert parallelism, adds 222 GiB.
- **What ran:** the FP8 release loads at EP8 on eight H200s with the same fixed-batch loss as a BF16 copy. A
  25-step benchmark on four B300s, at EP2 + ETP2 and 2,048 tokens on synthetic data, ran 7,587 tok/s in total and
  peaked at 207.1 GiB per GPU, on Halo 1.1.0 or earlier. The recipe's own shape has not run on the full-size
  model, and its fit is computed, so try a short run first.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Download the checkpoint

```bash
hf download mistralai/Mistral-Small-4-119B-2603 --exclude 'consolidated*' --exclude 'images/*' \
  --local-dir /data/models/mistral-small-4-119b
```

Point `--model_name_or_path` at that directory. The hub id would make the loader fetch the Mistral-format copy
too.

### Convert the checkpoint

Skip this for the commands below, which all use expert parallelism. A run on CP or TP alone, on plain FSDP2, or
with `--ep_lazy_loading=false` is refused on the FP8 release, so give it a BF16 copy:

```bash
halo run convert-mistral4-bf16 --model_id /data/models/mistral-small-4-119b \
  --output_dir /data/models/mistral-small-4-119b-bf16
```

The converter streams one shard at a time and writes a standard BF16 Hugging Face checkpoint.

### Full fine-tune

```bash
HALO_EP_SHARED_OVERLAP=1 halo launch sft examples/sft/mistral4/mistral-small-4-119b-ultrachat-ep.yaml -n 8 \
  --model_name_or_path=/data/models/mistral-small-4-119b \
  --output_dir=/data/checkpoints/mistral-small-4-sft
```

If it runs out of memory, add `--fp32_experts=false` first. The recipe keeps FP32 master weights for the
experts, which cost 16 bytes per parameter with the gradient and optimizer state, against 8 in BF16.

### Other layouts

Add one of these to the full fine-tune command; a flag it already sets takes the new value.

- EP2 + ETP2 on four B300s, the benchmark's layout:
  `-n 4 --expert_parallel_size=2 --expert_tensor_parallel_size=2 --max_length=2048 --fp32_experts=false`
- EP8 + CP2, for long sequences: `--context_parallel_size=2 --packing=false`
- EP8 + TP2, when attention memory is the limit: `--tensor_parallel_size=2`
- Pure ETP8, to shard every expert instead of placing whole experts:
  `--expert_parallel_size=1 --expert_tensor_parallel_size=8`
- EP2 + ETP4, for a group that mixes both: `--expert_parallel_size=2 --expert_tensor_parallel_size=4`

The last four pass GPU tests on a tiny model only. On that model the FP8 release loads bit for bit as the converted
copy does, under EP + CP, EP + TP, pure ETP and EP + ETP.

### LoRA

```bash
HALO_EP_SHARED_OVERLAP=1 halo launch sft examples/sft/mistral4/mistral-small-4-119b-ultrachat-ep.yaml -n 8 \
  --model_name_or_path=/data/models/mistral-small-4-119b \
  --use_peft=true --learning_rate=1e-4 \
  --lora_target_modules=q_a_proj,q_b_proj,kv_a_proj_with_mqa,kv_b_proj,o_proj \
  --output_dir=/data/checkpoints/mistral-small-4-lora
```

LoRA on this family passes tiny-model tests only. The `o_proj` name also matches the vision tower's `o_proj`,
whose adapters get no gradient from text rows and stay at zero.

Merge the adapter into the FP8 release. The merge decodes the release as the converter does and writes a BF16
checkpoint:

```bash
halo run merge-peft-adapters --adapter_dir /data/checkpoints/mistral-small-4-lora/checkpoint-<step> \
  --output_dir /data/checkpoints/mistral-small-4-lora-merged --streaming
```

To adapt the experts too, add `gate_proj,up_proj,down_proj` to the targets and set
`--merge_expert_lora_on_save=true`. The merge tool refuses expert adapters of this checkpoint, so a run without
that flag can't be exported.

### Images

SFT takes image rows on this checkpoint, but no run has trained them on this family. Copy the recipe and point
`dataset` at conversations with images ([SFT](../training-methods/sft.md#data)). Delete its `chat_template` and
`force_chat_template` lines, because that template renders text content only. Then launch without packing, which
image runs refuse:

```bash
cp examples/sft/mistral4/mistral-small-4-119b-ultrachat-ep.yaml mistral-images.yaml
HALO_EP_SHARED_OVERLAP=1 halo launch sft mistral-images.yaml -n 8 --packing=false \
  --model_name_or_path=/data/models/mistral-small-4-119b \
  --output_dir=/data/checkpoints/mistral-small-4-images
```

### GRPO

Online and async GRPO are not available for this family (see [Limits](#limits)). Offline GRPO trains on
pre-generated, scored completions and needs no server: see [Offline GRPO](../training-methods/offline-grpo.md).

## Settings that matter

- **Router balancing.** The recipe sets `moe_balancing: bias_update_transient`. The router has no bias slot, so
  plain `bias_update` raises, and it has no auxiliary loss either. The transient bias balances training only.
  Exported checkpoints serve without it, so near-tied expert picks can differ between training and serving.
- **Chat template.** The recipe forces `jinja-templates/mistral4/mistral4-multiturn.jinja`, because
  `mistral4-instruct.jinja` accepts only single-turn rows and UltraChat is multi-turn. It marks completions with
  `assistant_message_template: "[/INST]"`.
- **Shared expert.** The commands above set `HALO_EP_SHARED_OVERLAP=1`. It runs the shared expert on a side
  stream while the tokens travel to their experts. Whether that shortens the step depends on the shape, so time
  a few steps both ways ([DeepEP](../../agent-docs/infrastructure/deepep.md#dispatch-cost) ↗).
- **Attention.** Leave `attn_implementation` unset. Halo picks FA4 on Blackwell and FA3 on Hopper.

## Limits

- No online RL. Neither vLLM 0.32.0 nor SGLang 0.5.22 has a `mistral4` model class, so the online and async GRPO
  scripts stop before they load the model.
- Neither pinned engine serves a Halo export. vLLM serves the public repo only through its Mistral-native
  `params.json` layout, which an export does not have. vLLM's generic transformers backend
  (`--model-impl transformers`) is untested here.
- LoRA does not run under TP, expert adapters do not run under ETP, and attention TP can't combine with ETP.
- No pipeline parallelism: Mistral 4 is not a registered pipeline family.
- `text_only_model: true` is refused, so every run loads the multimodal class.

## Export and serve

The gathered save is a standard Hugging Face checkpoint with the vision tower intact. Load it with
`AutoModelForImageTextToText` and `AutoProcessor`, which take images too
([snippet](README.md#smoke-test-a-checkpoint)). Use transformers for inference on it. To serve the base model,
point vLLM at the public hub repo.

## Reference

- [Mistral 4 model notes](../../agent-docs/models/mistral4.md) ↗: routing, the FP8 load, the CP and TP plans for
  MLA, the serving gap
- [SFT](../training-methods/sft.md), [Offline GRPO](../training-methods/offline-grpo.md)
- [Model card](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603)
