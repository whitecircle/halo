# Inkling 2 Cookbook

Inkling 2 is Thinking Machines' multimodal MoE in two sizes.
[Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) has 48 layers and routes each token to
eight of 384 experts. [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) has 24 layers and
picks eight of 128, and it runs layers 6 to 17 three times per forward. Both ship with their experts packed to 4
and 8 bits, and Halo trains LoRA on them.

## Support

See the Inkling-2-Small and Inkling-2-Mini rows of the
[Supported Matrix](../supported-matrix.md#model-families) for the modes, and
[Rollout engines](../supported-matrix.md#rollout-engines) for online RL. Both models run environment GRPO on vLLM only.

- **Checkpoints:** `thinkingmachines/Inkling-2-Small` and `thinkingmachines/Inkling-2-Mini`.
- **GPUs:** Mini's SFT recipe targets one 96 GB card, with rows of up to 8,192 tokens. For GRPO, Mini uses one GPU
  to train and one to serve by default. Small takes four B300s for SFT, 96 experts per GPU, or four for GRPO:
  two train with 192 experts each and two serve.
- **Disk:** 394 GB for Small, 20 GB for Mini.
- **What ran:** Mini SFT ran for 4 steps on one B300 and peaked at 70.75 GiB. No 96 GB card has run it, but
  rows of up to 12,800 tokens fit on a B300 capped at 94 GiB. Attention and expert LoRA on Small
  trained for 150 SFT steps at EP4 on four B300s. Both Small GRPO recipes ran 16 rounds on four B300s, and five
  rounds of each carried a gradient. Mini also ran three SFT steps on two B300s at EP2 with the experts kept packed.
  The memory of the SFT command for Small below is computed.

## Recipes

Run these in the [training container](README.md#start-the-training-container). The GRPO commands and the server run
on the host.

### Download the checkpoint

Mini downloads itself on the first launch. Fetch Small once, into the directory the GRPO server also reads:

```bash
hf download thinkingmachines/Inkling-2-Small --local-dir /data/models/Inkling-2-Small
```

### Other layouts

Add one of these to the LoRA command for Mini; a flag it already sets takes the new value.

- Two GPUs, with the experts kept packed:
  `-n 2 --expert_parallel_size=2 --frozen_quantized_experts=true`
- Eight GPUs, each on its own rows, for throughput. This has not run on the release:
  `-n 8 --gradient_accumulation_steps=2`

### LoRA

Mini, on one GPU:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  halo launch sft examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml \
  --output_dir=/data/checkpoints/inkling-2-mini-lora
```

The load unpacks the experts to bf16, 49 GiB of weights, and the run trains adapters on the text tower's attention.

Small, on four B300s. No SFT recipe ships for it, so this reuses Mini's:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  halo launch sft examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml -n 4 \
  --model_name_or_path=/data/models/Inkling-2-Small \
  --expert_parallel_size=4 --frozen_quantized_experts=true \
  --output_dir=/data/checkpoints/inkling-2-small-lora
```

`frozen_quantized_experts` keeps the experts in their shipped 4-bit and 8-bit form and unpacks each layer as it
runs. The packed rows of 8,192 tokens need about 158 GiB per GPU by calculation. On a whole eight-GPU node use
`-n 8 --expert_parallel_size=8`, because EP4 across eight GPUs is refused.

To adapt the experts as well, add `--lora_target_modules=o_proj.linear,gate_up_proj,down_proj`.

### GRPO

Environment GRPO trains LoRA on Small and Mini. The server loads the release once, and after each step the trainer
writes an adapter that the server picks up from disk. Both models use `halo:vllm-0.34.0rc1.dev1133`. The make
targets start the containers themselves, so run them on the host from the repo root with `HALO_SCRATCH` exported
and your `.env` in place.

```bash
make build-vllm-inkling2   # build the shared server image
```

Choose the pair for your model. Wait for the server to answer at `/health` before you start training.
Small took about eight minutes to load. Both targets also use the training image, `halo:blackwell` by default.
On a Hopper host, or if you pulled the image under its full name, pass `IMAGE=<your training image>`.

```bash
make up-vllm-inkling2-mini   # serve Mini on GPU 1
make train-inkling2-mini EXTRA="--output_dir=$HALO_SCRATCH/checkpoints/inkling-2-mini-grpo"   # train on GPU 0
```

```bash
make up-vllm-inkling2      # serve Small on GPUs 2,3
make train-inkling2 EXTRA="--output_dir=$HALO_SCRATCH/checkpoints/inkling-2-small-grpo"   # train on GPUs 0,1
```

The recipes in `examples/grpo/environmental/inkling2/vllm/` use closed-book exam questions from WebInstruct-verified
with up to two turns per episode.

- `inkling2-mini-exam-qa-attention-lora.yaml` trains attention LoRA at EP1 with frozen bf16 experts.
- `inkling2-small-exam-qa-attention-lora-ep2.yaml`, the default for Small, adapts the attention at rank 16. The
  trainer peaked at 234.4 GiB on a B300.
- `inkling2-small-exam-qa-expert-lora-ep2.yaml` adapts the attention output and the experts at rank 8, and peaked at
  250.4 GiB. Pass `INKLING2_LORA=expert` to both `up-vllm-inkling2` and `train-inkling2`. The server's expert LoRA
  kernels need a Blackwell GPU.

To train on your own task, copy a recipe and edit its `dataset`, `environment_type` and `rewards`. Pass
`INKLING2_CONFIG=<your copy>` to `make train-inkling2-mini` for Mini or `make train-inkling2` for Small.
For a second server on the same host, see
[Rollouts](../../agent-docs/models/inkling2.md#rollouts) ↗.

## Settings that matter

- **LoRA targets.** Keep the recipes' `lora_target_modules` pattern, which holds the adapters to the text tower. A
  plain `q_proj` also matches the vision tower. To train the experts, give a list instead, since a pattern drops the
  expert names.
- **Expert LoRA needs attention LoRA.** Over packed experts, a list with only `gate_up_proj` and `down_proj` is
  refused. Keep `o_proj.linear` in it.
- **Balancing.** Keep `moe_balancing: none`, since the experts are frozen.
- **Packing.** `packing: true` works with no extra flag, as Halo keeps each document's attention and convolutions
  apart. `padding_free` is refused.
- **GRPO row length on Small.** Keep `max_train_row_tokens` at half of `packed_microbatch_tokens`, or lower. A
  trainer GPU holds 181.8 GiB before the first step at EP2, and the caps keep every micro-batch inside the rest.
- **Thinking caps.** If you cap thinking tokens, keep `rollout_reasoning_end_token: "<|end_message|>"`. The default
  marker means nothing to this tokenizer, and the run stops at startup.
- **Adapter directory.** Never point two running trainers at one adapter directory, because a run's first sync
  deletes the adapters it finds there. The default is one directory per server port.

## Limits

- Small has no full fine-tune, because it ships only with packed experts, which take no gradient.
- Small doesn't run on one GPU, because the packed experts load only at `expert_parallel_size` 2 or more.
- Packed experts can't be used with ETP, because each GPU holds whole experts.
- There is no CP, because the short convolutions run along the sequence and a CP shard would cut them.
- There is no TP, because the attention heads differ by layer type and the sharding planner can't split them.
- There is no pipeline parallelism, because each layer reads the outputs of all earlier blocks, which a stage
  boundary doesn't carry.
- There is no MTP head training. transformers doesn't build the release's draft layers, so `mtp_loss_weight` is
  refused.
- Only adapter sync on vLLM has been validated, so online GRPO, full weight pushes and SGLang are refused.
- Mini's vLLM server accepts attention adapters only.

## Export and serve

Every recipe here saves an adapter.

For Mini, merge the one-GPU adapter into a bf16 checkpoint, then smoke-test it with `AutoModelForImageTextToText`
([snippet](README.md#smoke-test-a-checkpoint)):

```bash
halo run merge-peft-adapters \
  --adapter_dir /data/checkpoints/inkling-2-mini-lora/checkpoint-<step> \
  --output_dir /data/models/inkling-2-mini-merged
```

During GRPO, vLLM loads Mini's attention adapters from the trainer. Loading a saved Mini adapter into vLLM after
converting it with `export-engine-adapter` has not been tested.

For Small, the server loads the adapter beside the release. Convert it to the names vLLM reads:

```bash
halo run export-engine-adapter \
  --adapter_dir /data/checkpoints/inkling-2-small-lora/checkpoint-<step> \
  --output_dir /data/adapters/inkling-2-small-sft
```

Then start the server on the host and load the adapter by its host path:

```bash
make up-vllm-inkling2
curl -X POST http://localhost:8000/v1/load_lora_adapter -H 'Content-Type: application/json' \
  -d "{\"lora_name\": \"inkling-2-small-sft\", \"lora_path\": \"$HALO_SCRATCH/adapters/inkling-2-small-sft\"}"
```

Requests then name `inkling-2-small-sft` as their `model`. For an adapter that covers the experts, start the server
with `INKLING2_LORA=expert`. That mode takes ranks up to 8, so train the adapter with `--lora_r=8`.

- An adapter saved by a run is refused until you convert it. After a refused load, restart the server before you try
  again.
- A GRPO adapter records the host path of the release. To export one, start the training container with a second
  mount, `-v "$HALO_SCRATCH":"$HALO_SCRATCH"`.
- Expert adapters can't be merged into Small, because a change can't be folded into packed weights. An attention
  adapter can: run `merge-peft-adapters` with `--streaming`.

## Reference

- [Inkling 2 model notes](../../agent-docs/models/inkling2.md) ↗: the packed layout, memory on two B300s, the
  measured GRPO runs, a second server on one host, Mini's looped layers
- [SFT](../training-methods/sft.md), [Async GRPO with Environments](../training-methods/async-grpo-environments.md),
  [Rollout Servers](../rollout-servers.md)
- Model cards: [Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small),
  [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
