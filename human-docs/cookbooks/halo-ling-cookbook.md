# Ling and Ring Cookbook

[Ling-mini-2.0](https://huggingface.co/inclusionAI/Ling-mini-2.0) is Ant Group's text-only Bailing MoE. It has 256
routed experts plus a shared expert, and activates eight per token. Two relatives train through the same expert
layer: Ring-mini-linear-2.0, with linear attention in most layers, and Ling 3.0, which mixes linear attention with MLA.

## Support

See the Bailing MoE / Ling row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes, and
[Rollout engines](../supported-matrix.md#rollout-engines) for the online RL runs.

- **Checkpoints:** `inclusionAI/Ling-mini-2.0`, `inclusionAI/Ring-mini-linear-2.0`, `inclusionAI/Ling-3.0-tiny` and
  `inclusionAI/Ling-3.0-flash`. All ship their own modeling code, so every run needs `trust_remote_code: true`.
- **GPUs:** eight at EP8, 32 experts per GPU, at 24,000 tokens.
- **What ran:** a short run of the EP8 recipe on Ling-mini-2.0, on Halo 1.2.0, and three steps of its EP2 and EP4
  layouts on B300s. Async GRPO ran on the same checkpoint on B300, on vLLM at EP1 and EP2, and with routing replay at
  EP2 on both engines. LoRA ran on Ring-mini-linear-2.0, not on a Ling release, and Ring's full fine-tune has no
  recorded run. EP+CP is tested on a tiny LoRA model only, and Ling 3.0 on tiny models only.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

```bash
halo launch sft examples/sft/bailing/ling-mini-2-ultrachat-ep.yaml -n 8 \
  --output_dir=/data/checkpoints/ling-mini-2-sft
```

### Other layouts

Add one of these to the full fine-tune command. If the command already sets a flag, the new value
replaces it.

- `-n 2 --expert_parallel_size=2`: EP2, two B300s, 128 experts per GPU
- `-n 4 --expert_parallel_size=4`: EP4, four B300s, 64 experts per GPU
- `--context_parallel_size=2 --packing=false --max_length=32768`: EP8 with CP2, for rows that come close to
  the model's 32,768-token limit. CP can go up to 4, because its size has to divide the model's 4 key-value
  heads.
- `--expert_parallel_size=1 --expert_tensor_parallel_size=8`: pure ETP8, which shards every expert across all
  of the GPUs
- `--expert_parallel_size=4 --expert_tensor_parallel_size=2`: 4-way expert split across eight GPUs

### LoRA

```bash
halo launch sft examples/sft/bailing/ling-mini-2-ultrachat-ep.yaml -n 8 \
  --use_peft=true --lora_r=32 --lora_alpha=64 --learning_rate=1e-4 \
  --lora_target_modules=query_key_value,dense,gate_proj,up_proj,down_proj \
  --output_dir=/data/checkpoints/ling-mini-2-lora
```

Ling's attention projections are named `query_key_value` and `dense`, so the usual `q_proj,v_proj` list
matches nothing. The other three targets go to Halo's grouped expert LoRA. You can drop them if you only want
to adapt the attention.

PEFT can't load an adapter with expert LoRA, so you have to merge it into the base model:

```bash
halo run merge-peft-adapters --adapter_dir /data/checkpoints/ling-mini-2-lora/checkpoint-<step> \
  --output_dir /data/models/ling-mini-2-lora-merged --trust_remote_code
```

### GRPO

Before you start, read [Before a GRPO run](README.md#before-a-grpo-run). The following example starts a vLLM
server on GPU 0 that serves the SFT checkpoint, and trains at EP2 on GPUs 1 and 2. On the host:

```bash
VLLM_MODEL=/data/checkpoints/ling-mini-2-sft/checkpoint-<step> VLLM_CUDA_DEVICES=0 VLLM_TP=1 \
VLLM_TRUST_REMOTE_CODE=1 VLLM_TOOL_PARSER=hermes VLLM_ENABLE_R3=1 \
VLLM_CHAT_TEMPLATE=/jinja-templates/ling/ling-reasoning-effort.jinja \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

In the training container, copy the template:

```bash
cp examples/grpo/environmental/environmental-grpo-template.yaml ling-grpo.yaml
```

Set `dataset`, `environment_type` and `rewards`, then launch:

```bash
CUDA_VISIBLE_DEVICES=1,2 halo launch grpo/environmental ling-grpo.yaml -n 2 \
  --model_name_or_path=/data/checkpoints/ling-mini-2-sft/checkpoint-<step> --trust_remote_code=true \
  --expert_parallel_size=2 --attn_implementation=sdpa \
  --chat_template=jinja-templates/ling/ling-reasoning-effort.jinja --force_chat_template=true \
  --routing_replay=rollout --beta=0.0 \
  --output_dir=/data/checkpoints/ling-mini-2-grpo
```

With `--routing_replay=rollout`, the run trains through the expert choices made by the server itself. The
feature is experimental. To train without it, drop the flag and also `VLLM_ENABLE_R3=1` or
`SGLANG_ENABLE_R3=1`.

For SGLang, start the server like this instead, and add
`--rollout_backend=sglang --rollout_server_url=http://localhost:30000` to the trainer:

```bash
SGLANG_MODEL="$HALO_SCRATCH/checkpoints/ling-mini-2-sft/checkpoint-<step>" SGLANG_CUDA_DEVICES=0 SGLANG_ENABLE_R3=1 \
SGLANG_TRUST_REMOTE_CODE=1 SGLANG_TOOL_PARSER=hermes \
SGLANG_CHAT_TEMPLATE=/jinja-templates/ling/ling-reasoning-effort.jinja \
  docker compose -f docker-compose.sglang.yml up -d sglang-server
```

### Ring-mini-linear-2.0

```bash
halo launch sft examples/sft/bailing/ling-mini-2-ultrachat-ep.yaml -n 8 \
  --model_name_or_path=inclusionAI/Ring-mini-linear-2.0 --packing=false \
  --output_dir=/data/checkpoints/ring-mini-linear-2-sft
```

The command turns `packing` off, because Ring's linear attention carries its state from one document to the
next when you pack. If you want to pack anyway, and accept that it mixes documents, replace that flag with
`--allow_cross_document_linear_attention=true`.

Ring is the reasoning model, but the recipe uses Ling 2.0's chat template, which says `detailed thinking off`.
If you want Ring to keep reasoning, you should train on data that has reasoning and use a template that
renders it.

### Ling 3.0

Halo doesn't include a recipe for Ling 3.0, so create a file called `ling3.yaml` in the root of the
repo with this content, and set `dataset`:

```yaml
model_name_or_path: inclusionAI/Ling-3.0-tiny
model_revision: 9a98e35fe1c9ee255f78dd64771c7ae15a799481   # the settings below depend on this code
trust_remote_code: true               # transformers' own class has no expert parallelism here
attn_implementation: sdpa             # the modeling file has no flash attention class
model_init_kwargs: {rope_scaling: {rope_type: default, factor: 1.0, mscale_all_dim: 0}}
dataset: [path/to/dataset]            # one user and one assistant message per row
conversation_field: messages
chat_template: jinja-templates/ling/ling3-instruct.jinja
force_chat_template: true
assistant_message_template: "<role>ASSISTANT</role>\n<think></think>"
pad_token: <|endoftext|>
eos_token: <|role_end|>
expert_parallel_size: 8
packing: false                        # its layers can't keep packed documents apart
max_length: 8192
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 5.0e-06
save_only_model: true
save_total_limit: 1
remove_unused_columns: false
```

```bash
halo launch sft ling3.yaml -n 8 --output_dir=/data/checkpoints/ling-3-tiny-sft
```

- This config has not been run, because Ling 3.0 has only been tested on tiny models. Start with
  `--max_steps=5 --save_strategy=no`.
- Copy the `rope_scaling` exactly as it is here. It is null in the release, and with a null value the MLA
  layers fail with a `KeyError`. If you add a `rope_theta` or `partial_rotary_factor`, you will halve the
  rotary dimension.
- Ling-3.0-flash (about 122B, 512 experts) also builds an MTP tail as a live layer. It is run on every forward
  pass, receives no gradients and is exported untrained in every save. You can leave it out with
  `num_nextn_predict_layers: 0` in `model_init_kwargs`, or train it, at batch size 1 only, by giving
  `mtp_loss_scaling_factor` a weight there ([MTP tail](../../agent-docs/models/bailing.md#mtp-tail) ↗). A
  gathered save is about 245 GB.

## Settings that matter

- **Attention.** Leave `attn_implementation` unset for Ling 2.0 SFT. The model only keeps packed documents
  separated on the flash kernel that Halo picks for it, so `packing` fails at startup on SDPA and eager. GRPO
  trains on unpacked rows, and sets `sdpa`.
- **Router balancing.** The recipe sets `moe_balancing: bias_update`, and `auto` picks the same thing. It
  updates the router's own `expert_bias`, so the trained bias is saved in every checkpoint and the served
  model routes on it. The family has no auxiliary loss to use instead. GRPO turns balancing off, because a
  weight push doesn't carry a bias that moves.
- **Chat template.** SFT pins `ling-multiturn.jinja`, which renders no tools. GRPO needs
  `ling-reasoning-effort.jinja` on both the server and the trainer. Otherwise the server uses the SFT template
  saved in the checkpoint.
- **Parsers.** Ling writes hermes tool calls. SGLang's `auto` can't read this template, so it turns the parser
  off. If you are using tools, the run then stops at startup. Ling 2.0 doesn't reason, so don't set a
  reasoning parser and leave `rollout_thinking` at its default.

## Limits

- Only Ling 2.0 supports CP. Ring and Ling 3.0 are refused, because their linear attention scans the full
  sequence, and with CP that would mean each rank scanning only a shard of the sequence.
- There is no TP or pipeline parallelism, because Halo has no plan for how to split this family either way.
- Ling 3.0 does not support `packing` or `padding_free`, because it does not have flash attention to keep
  documents apart.
- Online RL is not supported on Ring, because its architecture name is not registered with any engine, or on
  Ling 3.0, because no weight update has been validated. [Offline GRPO](../training-methods/offline-grpo.md)
  doesn't need a server.
- LoRA on the expert projections is refused under ETP.

## Export and serve

A gathered save is written in the hub's per-expert layout, with the modeling files included. Both engines can
load a Ling 2.0 save. Neither can load a Ring save, and serving Ling 3.0 is not verified.

You can smoke-test a save with `AutoModelForCausalLM`. In the [snippet](README.md#smoke-test-a-checkpoint),
pass `trust_remote_code=True` to both `from_pretrained` calls and add these two. The modeling file imports a
function transformers 5 removed, and the load leaves the rotary frequencies as uninitialized memory:

```python
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.remote_code import apply_remote_code_compat_shims

apply_remote_code_compat_shims()   # before the tokenizer and the model load
finalize_loaded_model(model)       # after the model loads
```

To serve Ling 2.0 from the [host](README.md#serve-from-the-host), run SGLang on port 30000:

```bash
SGLANG_MODEL="$HALO_SCRATCH/checkpoints/ling-mini-2-sft/checkpoint-<step>" SGLANG_TRUST_REMOTE_CODE=1 \
  docker compose -f docker-compose.sglang.yml up -d
```

## Reference

- [Bailing model notes](../../agent-docs/models/bailing.md) ↗: attention, Ling 3.0's settings, remote-code repairs
- [Supervised Fine-Tuning](../training-methods/sft.md),
  [Async GRPO with Environments](../training-methods/async-grpo-environments.md)
- Model cards: [Ling-mini-2.0](https://huggingface.co/inclusionAI/Ling-mini-2.0) and the rest of the
  [inclusionAI page](https://huggingface.co/inclusionAI)
