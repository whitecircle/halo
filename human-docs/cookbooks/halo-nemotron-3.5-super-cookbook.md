# Nemotron 3.5 Super VL Cookbook

NVIDIA's [Nemotron 3.5 Super VL](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16)
interleaves 40 Mamba-2 layers, 40 MoE layers and 8 attention layers, for 120B parameters in total. It has a
C-RADIO vision tower, and each MoE layer routes 512 experts at top-22 on a 1024-wide latent.

## Support

See the Nemotron-H row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes and
what ran in each. Online RL is not supported for this family
([Rollout engines](../supported-matrix.md#rollout-engines)).

- **Checkpoint:** `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`, called "the release" on this page, loaded
  through transformers' own classes with no conversion step.
- **GPUs:** EP8 on eight B300s, 64 experts per GPU.
- **Lightning:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` is the same text class without a vision tower.
  Its full-SFT recipe, `examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-full.yaml`, ran 20 steps at EP8 with 8,192
  tokens, at 9,986 tok/s per GPU with 55–60 GB reserved. A full-depth export serves as saved
  ([Lightning](../../agent-docs/models/nemotron-h.md#lightning) ↗). The rest of this page covers Super VL.
- **What ran.** All four recipes and the image recipe ran on the release on eight B300s, 5 to 20 steps each. A model cut
  to 9 layers resumed exactly, and exports at full depth matched the release byte for byte. No run has trained
  to a quality metric. Both
  engines have served an untrained reattached export, on one image prompt and one text prompt each.

| Recipe | Length | tok/s per GPU | Reserved by GPU |
| --- | ---: | ---: | ---: |
| Full fine-tune | 8,192 | 3,054 | 185–202 GB |
| Full fine-tune | 32,000 | 3,221 | 268–283 GB |
| Full, experts frozen | 50,000 | 3,246 | 241–283 GB |
| LoRA | 16,384 | 3,000 | 118–165 GB |
| SMPO, a full pair | 2 × 4,096 | — | 178–184 GB |
| SMPO, the recipe's Tulu rows | — | — | 165–170 GB |
| Offline GRPO, the recipe's rows | — | — | 169–179 GB |
| Images | about 6,790 | 3,198 | 184–188 GB |
| Half image rows, half text | — | 3,166 | 183–186 GB |

The driver reports 287.4 GB on a B300 (NVIDIA lists 288 GB), and the top GPU reserved 283 GB at 32,000 and at
50,000, so treat those lengths as the limit. Each `max_length` is a starting point, so check the first steps'
peak ([Memory](../../agent-docs/models/nemotron-h.md#memory) ↗).

## Recipes

Run these in the [training container](README.md#start-the-training-container). All four load the text tower
with `text_only_model: true`.

### Full fine-tune

```bash
halo launch sft examples/sft/nemotron_h/nemotron-3.5-super-vl-ep8-full.yaml -n 8 \
  --output_dir=/data/checkpoints/nemotron-sft
```

`--max_length=32000` also ran, and freezing the experts with `freeze_layers_patterns` set to `*.mixer.up_proj` and
`*.mixer.down_proj` allowed a run at `--max_length=50000`. Each save writes about 241 GB, and a full resume
checkpoint is about 725 GB by arithmetic.

### LoRA

```bash
halo launch sft examples/sft/nemotron_h/nemotron-3.5-super-vl-ep8-lora.yaml -n 8 \
  --output_dir=/data/checkpoints/nemotron-lora
```

The recipe's `lora_target_modules` covers attention, the Mamba projections and the experts. Every save is a
full checkpoint with the adapters folded in, 251 GB including its adapter state, so raise `save_steps` if disk
is tight.

### SMPO

```bash
halo launch smpo examples/preference/nemotron_h/smpo-nemotron-3.5-super-vl-tulu3-prefmix-ep8.yaml -n 8 \
  --output_dir=/data/checkpoints/nemotron-smpo
```

### Offline GRPO

Copy the recipe and point `dataset` at your scored completions
([Offline GRPO](../training-methods/offline-grpo.md)):

```bash
cp examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-super-vl-gsm8k-ep8.yaml nemotron-grpo.yaml
halo launch grpo/offline nemotron-grpo.yaml -n 8 --output_dir=/data/checkpoints/nemotron-grpo
```

### Images

Start from a copy of the full fine-tune recipe, remove `text_only_model` and `packing`, and point `dataset` at
rows with images ([SFT](../training-methods/sft.md#data)). The composite then computes its loss on the plain
head, which holds more memory per token.

You can mix image and text rows under `torchrun`: half-image rows ran at EP8 on the release without hanging.
Training the vision tower on mixed rows is only tested on tiny models.

## Settings that matter

- **Gradient checkpointing stays on.** Without it, a token takes about 66 MB by arithmetic, so a GPU holds
  about 1,650 tokens per rank. Checkpointing costs 37% on a Mamba layer.
- **Speed.** Mamba layers account for 64.8% of the tower's forward and backward at EP8 and 8,192 tokens per rank,
  and their scan is the bottleneck. Throughput doesn't change with length, but rows of many short documents are
  slower to scan. On a Mamba layer, 64 documents of 128 tokens take 1.9× as long as one document of 8,192 tokens.
- **Attention.** Leave `attn_implementation` unset: FA4 runs both towers on B300, with FA2 as the fallback.
- **Pad token.** The tokenizer's own pad is its eos, so the recipes set `pad_token: <unk>` to keep the export's
  config equal to the release's.
- **Chat template.** The hub template renders an assistant turn with no reasoning as `<think></think>` and then
  its text, so the empty block is part of the completion you train on.
- **Router balancing.** `auto` selects `bias_update`, which trains the bias on the router itself and
  saves it in every checkpoint. The bias is kept in fp32 and used for routing even when balancing is
  turned off.
- **LoRA.** `lora_r` must be a multiple of 8 for the expert adapters, and an adapter on `conv1d` is
  refused.

## Limits

- There is no CP, TP or HSDP, since the Mamba scan runs along the sequence axis and attention is 0.24% of
  the parameters.
- No tree packing.
- Online RL isn't supported. Both engines serve the release, but no update into either is validated, so Halo
  refuses weight sync at startup. For offline GRPO, no server is needed: score completions from a served export
  and train on them with the recipe above.
- DPO and KTO take text rows as a full fine-tune with `precompute_ref_log_probs: true`, and refuse
  images.
- Video and audio rows are not supported and raise.
- On the composite, `trust_remote_code: true` is refused at load, because the hub's modeling file doesn't give
  the text tower document markers. Leave it unset. `text_only_model: true` builds transformers' class either
  way.
- Pipeline parallelism takes the text tower only. Beyond tiny-model GPU tests, it ran the release's text tower for
  13 steps at `pp2 × ep8` on two 8-GPU machines, with gradient checkpointing on.
- `save_sharded_ep` and `merge-ep-shards` are refused. Gathered saves stream one layer at a time.
- `merge-peft-adapters` merges attention and Mamba adapters, but refuses expert adapters because the release
  stores the experts under a different layer path. If you want them merged, use
  `merge_expert_lora_on_save: true` at training time.

## Export and serve

The text-only export is the run's last `checkpoint-<step>` under `output_dir`. You can smoke-test it with
`AutoModelForCausalLM` ([snippet](README.md#smoke-test-a-checkpoint)), but stock transformers clamps Mamba's time steps
at a floor that neither the run nor the engines use, so its loss on real text reads 0.05–0.09 nats higher than under the
run's limit. To serve the export, rebuild the composite. That also streams back the vision tower and, unless the run
trained one with `mtp_loss_weight`, the `mtp.*` head at the release's weights:

```bash
halo run reattach-vision-tower --input_dir /data/checkpoints/nemotron-sft/checkpoint-<step> \
  --model_id nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 \
  --output_dir /data/checkpoints/nemotron-sft-vl
```

Serve from the [host](README.md#serve-from-the-host). vLLM requires `--trust-remote-code` and
`--mamba-ssm-cache-dtype float32`. This command starts the image directly, while `docker-compose.vllm.yml` takes the
two flags as `VLLM_TRUST_REMOTE_CODE=1` and `VLLM_EXTRA_ARGS`:

```bash
docker run -d --rm --name nemotron-vllm --gpus '"device=0,1"' --ipc=host --network host \
  -v "$HF_HOME":/root/.cache/huggingface -v "$HALO_SCRATCH":/data:ro "$VLLM_IMAGE" \
  /data/checkpoints/nemotron-sft-vl --port 8000 --trust-remote-code --tensor-parallel-size 2 \
  --mamba-ssm-cache-dtype float32 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser nemotron_v3
```

SGLang's compose file on port 30000 takes:

```bash
SGLANG_MODEL="$HALO_SCRATCH/checkpoints/nemotron-sft-vl" SGLANG_CUDA_DEVICES=0,1 SGLANG_TP=2 \
SGLANG_TRUST_REMOTE_CODE=1 SGLANG_TOOL_PARSER=qwen3_coder SGLANG_REASONING_PARSER=nemotron_3 \
  docker compose -f docker-compose.sglang.yml up -d sglang-server
```

Don't copy the model card's `--mamba-ssm-dtype` flags onto this image, because they are for the card's dedicated image.

## Reference

- [Nemotron-H model notes](../../agent-docs/models/nemotron-h.md) ↗: the Mamba scan, the memory model, the
  export layouts
- [Offline GRPO](../training-methods/offline-grpo.md), [Preference](../training-methods/preference.md)
- [Model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16)
