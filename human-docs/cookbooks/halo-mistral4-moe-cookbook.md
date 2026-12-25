# Mistral 4 MoE Cookbook

[Mistral Small 4 119B](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603) has 128 routed experts,
of which it activates four per token, plus a shared expert. It uses MLA attention and comes with a Pixtral
vision encoder. The recipe trains on text but keeps the multimodal wrapper. The public checkpoint stores its
language-model weights in FP8. Expert-parallel runs with lazy loading on (`ep_lazy_loading: true`, the
default) and no pipeline parallelism read it as published and decode it to BF16 while loading. For any other
run, convert the checkpoint to BF16.

## Support

See the Mistral4 MoE row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes.
The model does not support online RL ([Rollout engines](../supported-matrix.md#rollout-engines)).

- **Checkpoint:** `mistralai/Mistral-Small-4-119B-2603` as published, Hugging Face shards only (113 GiB in
  FP8). The repository also holds a Mistral-format copy (`consolidated-*`), which no loader here reads.
- **GPUs:** eight at EP8, 16 experts per GPU, at 32,000 tokens. This shape has not run on the full-size
  model, and its fit is computed, not measured.
- **Disk:** the FP8 download. If you want to run without expert parallelism, you'll also need a BF16
  copy, which adds 222 GiB.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Download the checkpoint

```bash
hf download mistralai/Mistral-Small-4-119B-2603 --exclude 'consolidated*' --exclude 'images/*' \
  --local-dir /data/models/mistral-small-4-119b
```

Point `--model_name_or_path` at that directory, because the hub id would make the loader fetch the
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

Each of these loads the same weights from the FP8 release as from the converted copy, bit for bit, on a tiny
model at EP2 + CP2, EP2 + TP2, pure ETP2 and EP2 + ETP2
(`tests/gpu/parallelism/ep/test_static_fp8_layouts.py`).

### LoRA

```bash
HALO_EP_SHARED_OVERLAP=1 halo launch sft examples/sft/mistral4/mistral-small-4-119b-ultrachat-ep.yaml -n 8 \
  --model_name_or_path=/data/models/mistral-small-4-119b \
  --use_peft=true --learning_rate=1e-4 \
  --lora_target_modules=q_a_proj,q_b_proj,kv_a_proj_with_mqa,kv_b_proj,o_proj \
  --output_dir=/data/checkpoints/mistral-small-4-lora
```

The adapter's base is the FP8 release. `merge_peft_adapters.py --streaming` merges it by decoding the release
the way the converter does and folding in the adapter, and writes a BF16 checkpoint equal to a merge over the
converted copy.

### GRPO

Of the GRPO methods, only [Offline GRPO](../training-methods/offline-grpo.md) supports Mistral 4. It trains on
completions you generated and scored beforehand, so it does not need a server. [Limits](#limits) explains why the
online and async scripts refuse the model.

## Settings that matter

- **Router balancing.** The recipe sets `moe_balancing: bias_update_transient`. Plain `bias_update`
  raises because the router has no bias slot, and there is no auxiliary loss either. The transient bias
  only balances training, so exported checkpoints serve without it, and near-tied expert picks can
  differ between training and serving.
- **Chat template.** The recipe forces `jinja-templates/mistral4/mistral4-multiturn.jinja`, since
  `mistral4-instruct.jinja` only handles single-turn rows and UltraChat is multi-turn. It also sets
  `assistant_message_template: "[/INST]"` to mark the completions.
- **Shared expert.** Set `HALO_EP_SHARED_OVERLAP=1` (as the commands above do) before launching. This runs
  the shared expert, which is as wide as a routed one, on a side stream while the tokens travel to their
  experts, instead of after they come back.
- **Attention.** The recipe leaves `attn_implementation` unset, so Halo uses FA4 on Blackwell and FA3
  on Hopper. MLA's query/key and value widths are both 128 here, so FA4's general kernel runs it and
  the head_dim-256 kernel limits do not apply.

## Limits

- Online RL is not supported. Neither vLLM 0.32.0 nor SGLang 0.5.22 has a `mistral4` model class, so
  Halo refuses online and async GRPO at startup, before loading the model.
- Neither pinned engine can serve a Halo export. vLLM only serves the public repo through its
  Mistral-native `params.json` layout, which a Halo export does not have, and its generic
  transformers backend (`--model-impl transformers`) is untested here.
- LoRA is refused under TP, and attention TP can't combine with ETP.
- There is no pipeline parallelism because Mistral 4 is not a registered pipeline family.

## Export and serve

The gathered save is a standard Hugging Face checkpoint with the vision tower intact, so you can run
inference with transformers by loading it with `AutoModelForImageTextToText` and `AutoProcessor`,
which take images too ([snippet](README.md#smoke-test-a-checkpoint)). To serve the base model, point
vLLM at the public hub repo.

## Reference

- [Mistral 4 model notes](../../agent-docs/models/mistral4.md) ↗: routing, the CP and TP plans for MLA,
  the serving gap
- [Offline GRPO](../training-methods/offline-grpo.md)
- [Model card](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603)
