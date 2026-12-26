# Mistral 4 MoE Cookbook

[Mistral Small 4 119B](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603) has 128 routed experts
plus a shared expert, and four of the routed experts are activated per token. It uses MLA attention and
includes a Pixtral vision encoder. The recipe trains on text, but keeps the model in its multimodal wrapper.
The public checkpoint has its language-model weights in FP8, and they are decoded to BF16 when loaded in
expert-parallel runs.

## Support

The supported modes are in the Mistral4 MoE row of the
[Supported Matrix](../supported-matrix.md#model-families). Online RL is not supported
([Rollout engines](../supported-matrix.md#rollout-engines)).

- **Checkpoint:** `mistralai/Mistral-Small-4-119B-2603`, as published. You only need the Hugging Face shards,
  which are 113 GiB in FP8. The repository also contains a Mistral-format copy (`consolidated-*`), which none
  of the loaders here read.
- **GPUs:** eight GPUs at EP8, with 16 experts per GPU, at 32,000 tokens.
- **Disk:** the FP8 download. If you want to run without expert parallelism, you will also need a BF16 copy,
  which adds 222 GiB.
- **What ran:** the FP8 release has been loaded at EP8 on eight H200s and produced the same fixed-batch loss
  as a BF16 copy. A 25-step benchmark has been run on four B300s at EP2 + ETP2 and 2,048 tokens on synthetic
  data, which achieved 7,587 tok/s in total and used a peak of 207.1 GiB per GPU, on Halo 1.1.0 or earlier.
  The full-size model has not been run at the recipe's own shape, and the fit is computed, so try a short run
  first.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Download the checkpoint

```bash
hf download mistralai/Mistral-Small-4-119B-2603 --exclude 'consolidated*' --exclude 'images/*' \
  --local-dir /data/models/mistral-small-4-119b
```

Point `--model_name_or_path` at that directory. If you use the hub id, the loader also fetches the
Mistral-format copy.

### Convert the checkpoint

For the commands below, which all use expert parallelism, you can skip this. If you have a run on CP or TP
alone, on plain FSDP2, or with `--ep_lazy_loading=false`, it is refused on the FP8 release. In that case, you
need a BF16 copy:

```bash
halo run convert-mistral4-bf16 --model_id /data/models/mistral-small-4-119b \
  --output_dir /data/models/mistral-small-4-119b-bf16
```

The converter streams the checkpoint one shard at a time, and the output is a standard Hugging Face
checkpoint in BF16.

### Full fine-tune

```bash
HALO_EP_SHARED_OVERLAP=1 halo launch sft examples/sft/mistral4/mistral-small-4-119b-ultrachat-ep.yaml -n 8 \
  --model_name_or_path=/data/models/mistral-small-4-119b \
  --output_dir=/data/checkpoints/mistral-small-4-sft
```

If you run out of memory, try `--fp32_experts=false` first. The recipe keeps FP32 master weights for the
experts, and that costs 16 bytes per parameter (with gradient and optimizer state), versus 8 bytes in
BF16.

### Other layouts

To use one of these, append it to your full fine-tune command. A flag that the command already sets
takes the new value.

- EP2 + ETP2 on four B300s is how the benchmark was run:
  `-n 4 --expert_parallel_size=2 --expert_tensor_parallel_size=2 --max_length=2048 --fp32_experts=false`
- EP8 + CP2 is useful for long sequences: `--context_parallel_size=2 --packing=false`
- EP8 + TP2 helps when attention memory is the limit: `--tensor_parallel_size=2`
- Pure ETP8, to shard every expert rather than placing them whole:
  `--expert_parallel_size=1 --expert_tensor_parallel_size=8`
- EP2 + ETP4, to combine both in one group: `--expert_parallel_size=2 --expert_tensor_parallel_size=4`

The last four have only passed GPU tests on a tiny model. For that model, the FP8 release loads bit for bit
the same weights as the converted copy. This holds under EP + CP, EP + TP, pure ETP and EP + ETP.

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

Merge the adapter into the FP8 release. The merge decodes the release the way the converter does, folds in the
adapter and writes a BF16 checkpoint:

```bash
halo run merge-peft-adapters --adapter_dir /data/checkpoints/mistral-small-4-lora/checkpoint-<step> \
  --output_dir /data/checkpoints/mistral-small-4-lora-merged --streaming
```

If you also want to adapt the experts, add `gate_proj,up_proj,down_proj` to the targets and set
`--merge_expert_lora_on_save=true`. The merge tool refuses expert adapters of this checkpoint, so you can't
export a run that was trained without that flag.

### Images

This checkpoint can take image rows for SFT, but no run has trained on images with this model family.
Copy the recipe:

```bash
cp examples/sft/mistral4/mistral-small-4-119b-ultrachat-ep.yaml mistral-images.yaml
```

Point `dataset` at conversations with images ([SFT](../training-methods/sft.md#data)). Delete the `chat_template`
and `force_chat_template` lines, because that template renders text content only. Then launch without packing,
which image runs refuse:

```bash
HALO_EP_SHARED_OVERLAP=1 halo launch sft mistral-images.yaml -n 8 --packing=false \
  --model_name_or_path=/data/models/mistral-small-4-119b \
  --output_dir=/data/checkpoints/mistral-small-4-images
```

### GRPO

If you train Mistral 4 with GRPO, you can only use [Offline GRPO](../training-methods/offline-grpo.md). It
trains on completions that you generated and scored in advance, so you don't need a server. The online and
async scripts refuse the model, and [Limits](#limits) explains why.

## Settings that matter

- **Router balancing.** The recipe sets `moe_balancing: bias_update_transient`. Plain `bias_update` raises,
  because the router doesn't have a bias slot, and there is no auxiliary loss either. The transient bias is
  only used for balancing during training, so exported checkpoints are served without it. When two experts are
  very close in score, the one picked in training may not be the one picked in serving.
- **Chat template.** The recipe forces `jinja-templates/mistral4/mistral4-multiturn.jinja`, because UltraChat
  is multi-turn and `mistral4-instruct.jinja` only supports single-turn rows. It also sets
  `assistant_message_template: "[/INST]"` to mark the completions.
- **Shared expert.** The commands above set `HALO_EP_SHARED_OVERLAP=1`, which runs the shared expert on a side
  stream while the tokens are sent to their experts. Whether this shortens the step depends on the shape. Time
  a few steps with and without it ([DeepEP](../../agent-docs/infrastructure/deepep.md#dispatch-cost) ↗).
- **Attention.** Leave `attn_implementation` unset. Halo then uses FA4 on Blackwell and FA3 on Hopper.

## Limits

- Online RL is not supported. Neither vLLM 0.32.0 nor SGLang 0.5.22 has a `mistral4` model class, so
  Halo refuses online and async GRPO at startup, before loading the model.
- Neither pinned engine can serve a Halo export. vLLM only serves the public repo through its
  Mistral-native `params.json` layout, which a Halo export does not have, and its generic
  transformers backend (`--model-impl transformers`) is untested here.
- LoRA does not run under TP, expert adapters do not run under ETP, and attention TP can't combine with ETP.
- There is no pipeline parallelism because Mistral 4 is not a registered pipeline family.
- `text_only_model: true` is refused, so every run loads the multimodal class.

## Export and serve

The gathered save is a standard Hugging Face checkpoint with the vision tower intact, so you can run
inference with transformers by loading it with `AutoModelForImageTextToText` and `AutoProcessor`,
which take images too ([snippet](README.md#smoke-test-a-checkpoint)). To serve the base model, point
vLLM at the public hub repo.

## Reference

- [Mistral 4 model notes](../../agent-docs/models/mistral4.md) ↗: routing, the FP8 load, the CP and TP plans for
  MLA, the serving gap
- [SFT](../training-methods/sft.md), [Offline GRPO](../training-methods/offline-grpo.md)
- [Model card](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603)
