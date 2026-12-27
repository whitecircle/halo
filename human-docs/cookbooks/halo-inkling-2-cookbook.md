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

This is an environment GRPO run, which trains a LoRA on Small or Mini. The server loads the release once and, after
each step, the trainer writes an adapter to disk that the server picks up.

The server image is separate from the trainer image. Both models use `halo:vllm-0.34.0rc1.dev1133`. The make
targets start the containers themselves, so you run them from the root of the repo, on the host, with
`HALO_SCRATCH` exported and your `.env` in place:

```bash
make build-vllm-inkling2   # build the shared server image
```

Then use the two commands for your model. Wait for the server to answer at `/health` before you start
training. Small took about eight minutes to load.

Both commands also use the training image, `halo:blackwell` by default. If you're on a Hopper host, or you
pulled the image under its full name, pass `IMAGE=<your training image>`.

```bash
make up-vllm-inkling2-mini   # serve Mini on GPU 1
make train-inkling2-mini EXTRA="--output_dir=$HALO_SCRATCH/checkpoints/inkling-2-mini-grpo"   # train on GPU 0
```

```bash
make up-vllm-inkling2      # serve Small on GPUs 2,3
make train-inkling2 EXTRA="--output_dir=$HALO_SCRATCH/checkpoints/inkling-2-small-grpo"   # train on GPUs 0,1
```

The recipes are in `examples/grpo/environmental/inkling2/vllm/`. They use closed-book exam questions from
WebInstruct-verified, with up to two turns per episode:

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

- **LoRA targets.** Keep the recipes' `lora_target_modules` pattern. It keeps the adapters on the text tower.
  A plain `q_proj` would also match the vision tower. If you want to train the experts, you need to give a
  list instead, because a pattern drops the expert names.
- **Expert LoRA needs attention LoRA.** If you use packed experts, a list with only `gate_up_proj` and
  `down_proj` is refused. You need to keep `o_proj.linear` in the list.
- **Balancing.** Keep `moe_balancing: none`, because the experts are frozen.
- **Packing.** You don't need any extra flag for `packing: true`, because Halo keeps each document's attention
  and convolutions separate from the others'. `padding_free` is refused.
- **GRPO row length on Small.** Keep `max_train_row_tokens` at half of `packed_microbatch_tokens`, or lower. A trainer
  GPU holds 181.8 GiB before the first step at EP2. The caps ensure that all micro-batches fit in the
  remaining memory.
- **Thinking caps.** If you cap thinking tokens, keep `rollout_reasoning_end_token: "<|end_message|>"`.
  Otherwise the run stops at startup, because the default marker is not one that this tokenizer knows.
- **Adapter directory.** Never point two running trainers at the same adapter directory, because the first
  sync of a run deletes the adapters it finds in that directory. The default is one directory per server port.

## Limits

- There is no full fine-tune for Small, because it only ships with packed experts, and packed experts take no
  gradient.
- Small does not run on a single GPU, because the packed experts only load at an `expert_parallel_size` of 2
  or more.
- Packed experts can't be used with ETP, because each GPU holds whole experts.
- There is no CP (context parallelism), because the short convolutions run along the sequence and a CP shard
  would cut them.
- There is no TP (tensor parallelism), because the attention heads differ by layer type, and the sharding
  planner can't split them.
- There is no pipeline parallelism, because each layer has to read the outputs of all the earlier blocks, and
  a stage boundary does not carry these.
- There is no training of the MTP head. transformers does not build the draft layers of the release, so
  `mtp_loss_weight` is refused.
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
