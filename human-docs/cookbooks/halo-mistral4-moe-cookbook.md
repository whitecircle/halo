# Mistral 4 MoE Cookbook

[Mistral Small 4 119B](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603) has 128 routed experts
plus a shared expert and picks four per token. It uses MLA attention and ships with a Pixtral vision
encoder; the recipe trains on text and keeps the multimodal wrapper intact. The public checkpoint stores
its language-model weights in FP8. Expert-parallel runs with lazy loading on (`ep_lazy_loading: true`, the
default) and no pipeline parallelism read it as published and decode it to BF16 while loading. Convert it to
BF16 for any other run.

## Support

Modes: the Mistral4 MoE row of the [Supported Matrix](../supported-matrix.md#model-families); online RL:
[Rollout engines](../supported-matrix.md#rollout-engines).

- **Checkpoint:** `mistralai/Mistral-Small-4-119B-2603` as published, its Hugging Face shards only (113 GiB in
  FP8). The repository also holds a Mistral-format copy (`consolidated-*`) that no loader here reads.
- **GPUs:** eight at EP8, 16 experts per GPU, at 32,000 tokens. This shape has not run on the full-size
  model, and its fit is computed, not measured.
- **Disk:** the FP8 download. A BF16 copy, for a run without expert parallelism, adds 222 GiB.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Download the checkpoint

```bash
hf download mistralai/Mistral-Small-4-119B-2603 --exclude 'consolidated*' --exclude 'images/*' \
  --local-dir /data/models/mistral-small-4-119b
```

Point `--model_name_or_path` at that directory. The hub id would make the loader fetch the
Mistral-format copy too.

### Convert the checkpoint (runs without expert parallelism)

Skip this for the layouts below, which all use expert parallelism.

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

### Other layouts

Add one of these to the full fine-tune command:

- EP8 + CP2, for long sequences, which passes a tiny-model LoRA test only:
  `--context_parallel_size=2 --packing=false`
- EP8 + TP2, when attention memory is the limit: `--tensor_parallel_size=2`. TP shards the MLA
  expansion and output projections and keeps the compression projections whole.
- Pure ETP8, to shard every expert instead of placing whole experts: `--expert_parallel_size=1 --expert_tensor_parallel_size=8`
- EP2 + ETP4, experimental: `--expert_parallel_size=2 --expert_tensor_parallel_size=4`

Each of these loads the FP8 release as it loads the converted copy, bit for bit, on a tiny model at EP2 + CP2,
EP2 + TP2, pure ETP2 and EP2 + ETP2 (`tests/gpu/parallelism/ep/test_static_fp8_layouts.py`).

### LoRA

```bash
HALO_EP_SHARED_OVERLAP=1 halo launch sft examples/sft/mistral4/mistral-small-4-119b-ultrachat-ep.yaml -n 8 \
  --model_name_or_path=/data/models/mistral-small-4-119b \
  --use_peft=true --learning_rate=1e-4 \
  --lora_target_modules=q_a_proj,q_b_proj,kv_a_proj_with_mqa,kv_b_proj,o_proj \
  --output_dir=/data/checkpoints/mistral-small-4-lora
```

The adapter's base is the FP8 release. `merge_peft_adapters.py --streaming` merges it: the merge decodes the
release as the converter does, then folds the adapter in, and writes a BF16 checkpoint equal to a merge over the
converted copy.

### GRPO

Online and async GRPO are not available for this family (see [Limits](#limits)). Offline GRPO trains on
pre-generated, scored completions and needs no server: see [Offline GRPO](../training-methods/offline-grpo.md).

## Settings that matter

- **Router balancing.** The recipe sets `moe_balancing: bias_update_transient`. The router has no bias
  slot, so plain `bias_update` raises, and it has no auxiliary loss either. The transient bias balances
  training only: exported checkpoints serve without it, so near-tied expert picks can differ between
  training and serving.
- **Chat template.** The recipe forces `jinja-templates/mistral4/mistral4-multiturn.jinja`, because
  `mistral4-instruct.jinja` accepts only single-turn rows and UltraChat is multi-turn. It marks
  completions with `assistant_message_template: "[/INST]"`.
- **Shared expert.** Launch with `HALO_EP_SHARED_OVERLAP=1`, as the commands above do. The shared expert is
  as wide as a routed one, and the setting runs it on a side stream while the tokens travel to their
  experts, instead of after they return.
- **Attention.** The recipe leaves `attn_implementation` unset, so Halo picks FA4 on Blackwell and FA3
  on Hopper. MLA's query/key and value widths are both 128 here, so FA4's general kernel runs it; the
  head_dim-256 kernel limits do not apply.

## Limits

- No online RL. Neither vLLM 0.32.0 nor SGLang 0.5.22 has a `mistral4` model class, so Halo refuses
  online and async GRPO at startup, before it loads the model.
- Neither pinned engine serves a Halo export. vLLM serves the public repo only through its
  Mistral-native `params.json` layout, which a Halo export does not have. vLLM's generic transformers
  backend (`--model-impl transformers`) is untested here.
- LoRA is refused under TP, and attention TP can't combine with ETP.
- No pipeline parallelism: Mistral 4 is not a registered pipeline family.

## Export and serve

The gathered save is a standard Hugging Face checkpoint with the vision tower intact. Run inference
with transformers: load it with `AutoModelForImageTextToText` and `AutoProcessor`, which take images
too ([snippet](README.md#smoke-test-a-checkpoint)). To serve the base model, point vLLM at the public
hub repo.

## Reference

- [Mistral 4 model notes](../../agent-docs/models/mistral4.md) ↗: routing, the CP and TP plans for MLA,
  the serving gap
- [Offline GRPO](../training-methods/offline-grpo.md)
- [Model card](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603)
