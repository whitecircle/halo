# Nemotron 3.5 Cookbook

NVIDIA's Nemotron 3.5 models interleave Mamba-2, MoE and attention layers.
[Super VL](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) has 120B text parameters, a
C-RADIO vision tower and 512 experts, of which it activates 22 per token.
[Lightning](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) is the same text class at 31.6B
without a vision tower, and activates 6 of its 128 experts per token.

## Support

See the Nemotron-H row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes and
what ran in each. Online RL is not supported for this family
([Rollout engines](../supported-matrix.md#rollout-engines)).

- **Checkpoints:** `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` and
  `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, both plain BF16 with no conversion step.
- **GPUs:** eight at EP8, 64 experts per GPU on Super VL and 16 on Lightning. Super VL's full fine-tune needs B300s.
  Lightning's LoRA, SMPO, DPO and offline GRPO recipes also ran on H200s.
- **Disk:** each save of the full model takes 241 GB on Super VL and 59 GiB on Lightning. A Super VL resume checkpoint
  comes to about 725 GB by arithmetic.
- **What ran:** every recipe file named on this page, on the full releases, for 5 to 20 steps. No run has trained to
  a quality metric. Both engines have served an untrained export of each model and answered a prompt.

Measured at EP8 on eight B300s:

| Recipe | Super VL, tok/s per GPU | Super VL, reserved by GPU | Lightning, tok/s per GPU |
| --- | ---: | ---: | ---: |
| Full fine-tune, 8,192 tokens | 3,054 | 185–202 GB | 9,986 |
| LoRA, 16,384 tokens | 3,000 | 118–165 GB | 10,100 |
| Images, about 6,790 tokens | 3,198 | 184–188 GB | no vision tower |
| SMPO, full 2 × 4,096 pairs on Super VL | not recorded | 178–184 GB | 2,234 |
| DPO | no recipe | no recipe | 3,004 |
| Offline GRPO | not recorded | 169–179 GB | 1,004 on H200 |

Lightning's full fine-tune reserves 55–60 GB. Its DPO run used the most memory of its recipes, up to 89 GiB on one GPU.
More measurements: [Super VL](../../agent-docs/models/nemotron-h.md#memory) ↗,
[Lightning](../../agent-docs/models/nemotron-h.md#lightning) ↗.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

```bash
# Super VL: the recipe loads its text model alone
halo launch sft examples/sft/nemotron_h/nemotron-3.5-super-vl-ep8-full.yaml -n 8 \
  --output_dir=/data/checkpoints/nemotron-super-sft

# Lightning
halo launch sft examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-full.yaml -n 8 \
  --output_dir=/data/checkpoints/nemotron-lightning-sft

# Super VL with its experts frozen, for longer rows
halo launch sft examples/sft/nemotron_h/nemotron-3.5-super-vl-ep8-full.yaml -n 8 --max_length=50000 \
  --freeze_layers_patterns='*.mixer.up_proj,*.mixer.down_proj' \
  --output_dir=/data/checkpoints/nemotron-super-frozen-experts
```

The run with frozen experts reserved 283 GB on its top GPU, and so did a full fine-tune at `--max_length=32000`. The
driver reports 287.4 GB on a B300, so treat those lengths as the limit.

### Other layouts

Add one of these to the full fine-tune command; a flag it already sets takes the new value.

- Pure ETP8, to shard every expert instead of placing whole experts:
  `--expert_parallel_size=1 --expert_tensor_parallel_size=8`
- EP4 + ETP2, a 4-way expert split: `--expert_parallel_size=4 --expert_tensor_parallel_size=2`

Both modes pass GPU tests on tiny models only. EP4 alone on eight GPUs is rejected at startup.

On two 8-GPU machines, pipeline parallelism puts half of Super VL's text model on each. Run this on both, changing
only `NODE_RANK` ([Clusters](../clusters.md#the-launch-pattern)):

```bash
torchrun --nnodes=2 --node_rank=$NODE_RANK --nproc_per_node=8 \
  --master_addr=$MASTER_ADDR --master_port=29500 \
  scripts/training/sft.py examples/sft/nemotron_h/nemotron-3.5-super-vl-ep8-full.yaml \
  --pipeline_parallel_size=2 --pipeline_microbatches=8 \
  --per_device_train_batch_size=8 --per_device_eval_batch_size=8 --gradient_accumulation_steps=1 \
  --output_dir=/data/checkpoints/nemotron-super-pp2
```

This layout ran 13 steps at 2,394 tok/s per GPU and peaked at 100.9 GiB, with gradient checkpointing on. With it off,
the first step runs out of memory. If each machine writes to its own disk, merge the two directories before loading
the save ([Checkpoints](../checkpoints.md#per-node-pp-saves)).

### LoRA

```bash
halo launch sft examples/sft/nemotron_h/nemotron-3.5-super-vl-ep8-lora.yaml -n 8 \
  --output_dir=/data/checkpoints/nemotron-super-lora
halo launch sft examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml -n 8 \
  --output_dir=/data/checkpoints/nemotron-lightning-lora
```

The recipes' `lora_target_modules` cover attention, the Mamba projections and the experts. Every save is a full
checkpoint with the adapters folded in, 251 GB on Super VL and about 59 GiB on Lightning, so raise `save_steps` if disk
is tight. Keep `merge_expert_lora_on_save: true`. `merge-peft-adapters` refuses expert adapters on this family, so
without the flag the run can't be exported.

### MTP head

Both releases carry a multi-token-prediction head that a server can draft with. The recipe fits Lightning's head over
a frozen trunk. A fine-tune drops the head from its saves, so the second command fits the release's head to your own
checkpoint:

```bash
halo launch sft examples/sft/nemotron_h/nemotron-3.5-lightning-mtp-head-only.yaml -n 8 \
  --output_dir=/data/checkpoints/nemotron-lightning-mtp

halo launch sft examples/sft/nemotron_h/nemotron-3.5-lightning-mtp-head-only.yaml -n 8 \
  --model_name_or_path=/data/checkpoints/nemotron-lightning-sft/checkpoint-<step> \
  --mtp_head_source=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --output_dir=/data/checkpoints/nemotron-lightning-sft-mtp
```

The run scores held-out rows before its first step and at its last, and exits non-zero if acceptance fell. Its last
checkpoint then holds the rejected head, so don't serve that one. On the release's own head, a separate fit at this
learning rate held acceptance at 0.8126 from 0.8124, and one at 1e-5 lost some and was stopped. No fit has shown a
served gain ([MTP heads](../../agent-docs/optimization/mtp-heads.md) ↗).

### Images

Super VL trains on images when it loads whole. Copy the full fine-tune recipe:

```bash
cp examples/sft/nemotron_h/nemotron-3.5-super-vl-ep8-full.yaml nemotron-images.yaml
```

Point `dataset` at conversations with images ([SFT](../training-methods/sft.md#data)), then launch without packing,
which image runs refuse:

```bash
halo launch sft nemotron-images.yaml -n 8 --text_only_model=false --packing=false \
  --output_dir=/data/checkpoints/nemotron-super-images
```

You can mix image and text rows under `torchrun`: half-image rows ran at EP8 on the release without hanging.
Training the vision tower on mixed rows is only tested on tiny models. Video and audio rows are not supported and
raise.

### Other methods

```bash
halo launch smpo examples/preference/nemotron_h/smpo-nemotron-3.5-super-vl-tulu3-prefmix-ep8.yaml -n 8 \
  --output_dir=/data/checkpoints/nemotron-super-smpo
halo launch smpo examples/preference/nemotron_h/smpo-nemotron-3.5-lightning-tulu3-prefmix-ep8.yaml -n 8 \
  --output_dir=/data/checkpoints/nemotron-lightning-smpo
halo launch dpo examples/preference/nemotron_h/dpo-nemotron-3.5-lightning-tulu3-prefmix-ep8.yaml -n 8 \
  --output_dir=/data/checkpoints/nemotron-lightning-dpo
```

DPO and KTO take text rows and need `precompute_ref_log_probs: true`, which the DPO recipe sets. Without it, every GPU
would hold a whole frozen reference model. See [Preference](../training-methods/preference.md) for the methods.

### GRPO

Nemotron 3.5 can't train with online or async GRPO ([Limits](#limits)), so use
[Offline GRPO](../training-methods/offline-grpo.md) instead, which trains on pre-generated, scored
completions and doesn't need a server. Copy the recipe for your model:

```bash
cp examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-super-vl-gsm8k-ep8.yaml nemotron-super-grpo.yaml
cp examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-lightning-gsm8k-ep8.yaml nemotron-lightning-grpo.yaml
```

Both name a placeholder dataset. Point `dataset` at your scored completions, then launch Super VL:

```bash
halo launch grpo/offline nemotron-super-grpo.yaml -n 8 --output_dir=/data/checkpoints/nemotron-super-grpo
```

Or launch Lightning:

```bash
halo launch grpo/offline nemotron-lightning-grpo.yaml -n 8 --output_dir=/data/checkpoints/nemotron-lightning-grpo
```

Pick prompts the model gets wrong some of the time. Lightning answered most GSM8K prompts the same way four times, so
1,201 of 1,400 groups tied and trained nothing.

## Settings that matter

- **Gradient checkpointing.** Leave it on for Super VL. Without it, a token takes about 66 MB by arithmetic, so a GPU
  holds about 1,650 tokens.
- **Speed.** The Mamba scan is the bottleneck. Mamba layers account for 64.8% of Super VL's forward and backward and
  58.0% of Lightning's. Throughput doesn't change with length, but rows of many short documents are slower to scan.
- **Attention.** Leave `attn_implementation` unset. FA4 runs the text model and the vision tower on B300. On H200, SFT
  takes FA3, and the preference and offline GRPO scripts take SDPA.
- **Pad token.** The tokenizer's own pad is its EOS, so the recipes set `pad_token: <unk>` to keep the export's
  config equal to the release's.
- **Chat template.** The hub template renders an assistant turn with no reasoning as `<think></think>` and then
  its text, so the empty block is part of the completion you train on.
- **Router balancing.** `auto` selects `bias_update`, which trains the bias on the router itself and
  saves it in every checkpoint.
- **LoRA.** `lora_r` must be a multiple of 8 for the expert adapters. Leave `conv1d` out of the
  targets, since the mixer reads its weight directly.

## Limits

- There is no CP, TP or HSDP, since the Mamba scan runs along the sequence axis and attention is 0.24% of
  Super VL's parameters.
- Online RL is not supported. Both engines serve the releases, but no update into either is validated, so Halo
  refuses weight sync at startup.
- Pipeline parallelism takes the text model only, without adapters. ETP refuses expert adapters.
- DPO and KTO refuse image rows. SMPO takes them, on tiny-model tests only.
- On Super VL, `trust_remote_code: true` is refused at load, because the hub's modeling file ignores document
  boundaries. Leave it unset.
- `save_sharded_ep` and `merge-ep-shards` are refused. Gathered saves stream one layer at a time.

## Export and serve

Lightning serves as saved. To serve Super VL's text-only export, put its vision tower back first:

```bash
halo run reattach-vision-tower --input_dir /data/checkpoints/nemotron-super-sft/checkpoint-<step> \
  --model_id nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 \
  --output_dir /data/checkpoints/nemotron-super-sft-vl
```

The command also copies the release's MTP head, unless the run trained one. An image run's save already holds the
tower, so skip this step for it. You can smoke-test the text-only and Lightning saves with `AutoModelForCausalLM`
([snippet](README.md#smoke-test-a-checkpoint)).

Serve from the [host](README.md#serve-from-the-host) with vLLM on port 8000. For Lightning, set `VLLM_MODEL` to
`/data/checkpoints/nemotron-lightning-sft/checkpoint-<step>`:

```bash
VLLM_MODEL=/data/checkpoints/nemotron-super-sft-vl VLLM_CUDA_DEVICES=0,1 VLLM_TP=2 VLLM_TRUST_REMOTE_CODE=1 \
VLLM_TOOL_PARSER=qwen3_coder VLLM_REASONING_PARSER=nemotron_v3 VLLM_EXTRA_ARGS="--mamba-ssm-cache-dtype float32" \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

Or with SGLang on port 30000:

```bash
SGLANG_MODEL="$HALO_SCRATCH/checkpoints/nemotron-super-sft-vl" SGLANG_CUDA_DEVICES=0,1 SGLANG_TP=2 \
SGLANG_TRUST_REMOTE_CODE=1 SGLANG_TOOL_PARSER=qwen3_coder SGLANG_REASONING_PARSER=nemotron_3 \
  docker compose -f docker-compose.sglang.yml up -d sglang-server
```

To draft with the MTP head on vLLM, set `VLLM_SPECULATIVE_CONFIG='{"method":"mtp","num_speculative_tokens":1}'`
and `VLLM_PREFIX_CACHING_FLAG=--no-enable-prefix-caching` in its command. The checkpoint must hold a head, or vLLM
exits at load. A Lightning save holds one only if its run trained it.

Don't copy the model card's `--mamba-ssm-dtype` flags onto these images, because they are for the card's dedicated
image.

## Reference

- [Nemotron-H model notes](../../agent-docs/models/nemotron-h.md) ↗: the Mamba scan, the memory model, both releases'
  measurements, the export layouts
- [SFT](../training-methods/sft.md), [Preference](../training-methods/preference.md),
  [Offline GRPO](../training-methods/offline-grpo.md)
- Model cards: [Super VL](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16),
  [Lightning](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16)
