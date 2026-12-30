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

Add one of these to the full fine-tune command; a flag it already sets takes the new value.

- EP2 on two B300s, 128 experts per GPU: `-n 2 --expert_parallel_size=2`
- EP4 on four B300s, 64 experts per GPU: `-n 4 --expert_parallel_size=4`
- EP8 + CP2, for rows near the model's 32,768-token limit:
  `--context_parallel_size=2 --packing=false --max_length=32768`.
  CP goes up to 4, because its size must divide the model's 4 key-value heads.
- Pure ETP8, to shard every expert across all GPUs: `--expert_parallel_size=1 --expert_tensor_parallel_size=8`
- A 4-way expert split on eight GPUs: `--expert_parallel_size=4 --expert_tensor_parallel_size=2`

### LoRA

```bash
halo launch sft examples/sft/bailing/ling-mini-2-ultrachat-ep.yaml -n 8 \
  --use_peft=true --lora_r=32 --lora_alpha=64 --learning_rate=1e-4 \
  --lora_target_modules=query_key_value,dense,gate_proj,up_proj,down_proj \
  --output_dir=/data/checkpoints/ling-mini-2-lora
```

Ling names its attention projections `query_key_value` and `dense`, so the usual `q_proj,v_proj` list matches nothing.
The other three targets go to Halo's grouped expert LoRA. Drop them to adapt attention only.

PEFT can't load an adapter that holds expert LoRA, so merge it into the base:

```bash
halo run merge-peft-adapters --adapter_dir /data/checkpoints/ling-mini-2-lora/checkpoint-<step> \
  --output_dir /data/models/ling-mini-2-lora-merged --trust_remote_code
```

### GRPO

Read [Before a GRPO run](README.md#before-a-grpo-run) first. This setup serves the SFT checkpoint from vLLM on GPU 0
and trains at EP2 on GPUs 1 and 2. On the host:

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

`--routing_replay=rollout` trains through the server's own expert choices. It is experimental: to train without it,
drop that flag and `VLLM_ENABLE_R3=1`, or `SGLANG_ENABLE_R3=1`.

For SGLang, start this server instead and add `--rollout_backend=sglang --rollout_server_url=http://localhost:30000`
to the trainer:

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

Ring's linear attention carries its state from one packed document into the next, so the command turns `packing` off.
To pack anyway and accept the mixing, replace that flag with `--allow_cross_document_linear_attention=true`.
The recipe's chat template is Ling 2.0's and states `detailed thinking off`, while Ring is the reasoning model. To keep
it reasoning, train on data that holds reasoning, with a template that renders it.

### Ling 3.0

No recipe ships for Ling 3.0. Save this as `ling3.yaml` in the repo root and set `dataset`:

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

- Ling 3.0 is tested on tiny models only, so this config has not run. Start with `--max_steps=5 --save_strategy=no`.
- Copy `rope_scaling` exactly. The release ships it as null and its MLA layers then fail with a `KeyError`. An added
  `rope_theta` or `partial_rotary_factor` halves the rotary dimension.
- Ling-3.0-flash (about 122B, 512 experts) also builds an MTP tail as a live layer. Every forward runs it, no gradient
  reaches it, and every save exports it untrained. Add `num_nextn_predict_layers: 0` to `model_init_kwargs` to leave it
  out, or `mtp_loss_scaling_factor` with a weight to train it at batch size 1
  ([MTP tail](../../agent-docs/models/bailing.md#mtp-tail) ↗). A gathered save is about 245 GB.

## Settings that matter

- **Attention.** Leave `attn_implementation` unset for Ling 2.0 SFT. Packed documents stay apart only on the flash
  kernel Halo picks, so `packing` fails at startup on SDPA and eager. GRPO trains on unpacked rows and sets `sdpa`.
- **Router balancing.** The recipe sets `moe_balancing: bias_update`, which `auto` also selects. It updates the router's
  own `expert_bias`, so the trained bias is saved in every checkpoint and the served model routes on it. The family has no
  auxiliary loss to use instead. GRPO turns balancing off, because a weight push carries no bias that moves.
- **Chat template.** SFT pins `ling-multiturn.jinja`, which renders no tools. GRPO needs `ling-reasoning-effort.jinja`
  on both sides; without the override, the server uses the SFT template saved in the checkpoint.
- **Parsers.** Ling writes hermes tool calls. SGLang's `auto` can't read this template and turns the parser off, and a
  tool-using run then stops at startup. Ling 2.0 never reasons, so set no reasoning parser and leave
  `rollout_thinking` at its default.

## Limits

- CP covers Ling 2.0 only. Ring and Ling 3.0 are refused, because their linear attention scans the whole sequence and
  each rank would scan only its shard.
- There is no TP or pipeline parallelism, because Halo has no plan for splitting this family either way.
- No `packing` or `padding_free` on Ling 3.0, which has no flash attention to keep documents apart.
- Online RL is not supported on Ring, whose architecture name no engine registers, or on Ling 3.0, where no weight
  update is validated. [Offline GRPO](../training-methods/offline-grpo.md) doesn't need a server.
- LoRA on expert projections is refused under ETP.

## Export and serve

Gathered saves write the hub's per-expert layout and carry the modeling files. Both engines load a Ling 2.0 save.
Neither can load a Ring one, and serving Ling 3.0 is not verified.

You can smoke-test with `AutoModelForCausalLM`. In the [snippet](README.md#smoke-test-a-checkpoint), pass
`trust_remote_code=True` to both `from_pretrained` calls and add these two. The modeling file imports a function
transformers 5 removed, and the load leaves the rotary frequencies as uninitialized memory:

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
