# Muse Spark Open Cookbook

[Muse Spark Open](https://huggingface.co/unsloth/Muse-Spark-Open-816B-A42B) is Meta's 822B-parameter MoE. Each
of its 62 layers has 256 routed experts and activates eight per token, and the experts hold 799B of the parameters.
Vision and audio towers sit beside the text tower. Halo trains LoRA on the text tower's attention and keeps the
experts and both towers frozen.

## Support

See the Muse Spark Open row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes.
Online RL is not supported ([Rollout engines](../supported-matrix.md#rollout-engines)).

- **Checkpoints:** `unsloth/Muse-Spark-Open-816B-A42B` is the public bf16 mirror of the gated
  `meta-models/Muse-Spark-Open-816B-A42B`. `unsloth/Muse-Spark-Open-816B-A42B-NVFP4` is the same model with
  the experts in layers 1 to 60 packed to 4 bits. The model ships under the Muse Model License.
- **GPUs:** eight B300s at EP8 for bf16, which puts 32 experts on each GPU, or four B300s at EP4 for NVFP4,
  which puts 64 experts on each GPU. Both train rows of up to 4,096 tokens.
- **Disk:** 1.6 TB for bf16, 533 GB for NVFP4. You need the same again for a merged checkpoint.
- **What ran:** on the releases, the bf16 SFT and offline GRPO recipes each ran twice, for 5 to 10 steps, on a
  single 8× B300 node. The NVFP4 recipe ran once, for 10 steps on four B300s, with a save and a resume. No run
  has trained to a quality metric.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Download the checkpoint

Fetch the release you will train before the first launch, at the revision its recipe pins:

```bash
hf download unsloth/Muse-Spark-Open-816B-A42B --revision 49cade7b0c6ed297f0434229ac67eea5f9ae1220
hf download unsloth/Muse-Spark-Open-816B-A42B-NVFP4 --revision fc6908f53c6882d4ec48fca5ba144e41d21e1f92
```

Both land in `HF_HOME`, where the recipes look for them. Keep that on a local disk, since at EP8 the eight ranks
together read 1,835 GiB of the bf16 release at every load.

### LoRA

On four B300s, over the packed NVFP4 experts:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  halo launch sft examples/sft/muse_spark/muse-spark-open-nvfp4-ep4-lora.yaml -n 4 \
  --output_dir=/data/checkpoints/muse-spark-nvfp4-lora
```

`frozen_quantized_experts: true` keeps the experts in their shipped 4-bit form and unpacks each layer to bf16
as it runs. The run peaked at 193.5 to 196.6 GiB per GPU at `max_length` 4096. Launch it as a four-GPU job: EP4 on
all eight GPUs of a node is refused.

On eight B300s, over the bf16 experts:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  halo launch sft examples/sft/muse_spark/muse-spark-open-ep8-lora.yaml -n 8 \
  --output_dir=/data/checkpoints/muse-spark-lora
```

This one nearly fills the card, so keep the allocator setting: with it the run peaked at 270,173 of 275,040 MiB per
GPU at `max_length` 4096.

### Other methods

Offline GRPO trains the same attention adapters at EP8. Copy the recipe:

```bash
cp examples/grpo/offline/muse_spark/offline-grpo-muse-spark-open-ep8.yaml muse-spark-offline-grpo.yaml
```

Its `dataset` is a placeholder. Point it at your scored completions, then launch:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  halo launch grpo/offline muse-spark-offline-grpo.yaml -n 8 \
  --output_dir=/data/checkpoints/muse-spark-offline-grpo
```

Neither of Halo's pinned engines serves Spark, so sample the completions from another endpoint. Rows
hold `prompt`, `completions` and `rewards` ([Offline GRPO](../training-methods/offline-grpo.md#data)).

### GRPO

Muse Spark can't train with online or async GRPO ([Limits](#limits)), so use the offline GRPO recipe above instead,
which trains on pre-generated, scored completions and doesn't need a server.

### Merge the adapter

`--streaming` folds the adapter into the base one tensor at a time, so the model never has to fit in host
memory:

```bash
halo run merge-peft-adapters --streaming \
  --adapter_dir /data/checkpoints/muse-spark-nvfp4-lora/checkpoint-<step> \
  --output_dir /data/models/muse-spark-nvfp4-merged
```

The merge reads the base model that the adapter was trained on, so this adapter is merged into the NVFP4
release. It rewrites the attention weights, stored in bf16 in the release, and copies the packed experts,
their scales and the quantization config without changing them. To merge an adapter trained with the bf16
recipes, pass the adapter's directory instead.

A full merge has been run on a tiny checkpoint in the NVFP4 layout. On the release, the merge plan and three
of the 310 tensors it folds were checked, but the merged checkpoint was not written. No merge into the bf16
release has been run.

## Settings that matter

- **LoRA targets.** Don't change the `lora_target_modules` pattern in the recipe. With a plain list of names,
  the vision tower's `q_proj`, `k_proj` and `v_proj` would also be adapted, and `gate_proj` alone names the
  expert gate.
- **Router precision.** Keep `fp32_router: true`. The router is stored in fp32 in the release. If this flag is
  not set, the load rounds it to bf16, and tokens can go to different experts.
- **Balancing.** Keep `moe_balancing: none`. The release ships with a router bias, and an attention adapter
  can't carry a trained one.
- **Row length.** On the bf16 recipe with `packing: true`, rows of 4,096 tokens fit with 950 to 2,330 MiB to
  spare, while rows of 8,192 run out of memory. The UltraChat rows average about 1,360 tokens, so an unpacked
  run that fits on this data can still fail on longer rows.
- **Chat template.** The recipes pin `muse-spark-fixed-date.jinja`. The template on the hub writes the current
  date into the system block, so the same row would not be rendered the same way on another day.
- **Resume.** The recipes save adapters only. To save the optimizer, scheduler and random state that an exact
  resume reads, set `--save_only_model=false`.

## Limits

- There is no full fine-tune on one node. Halo doesn't refuse it: at EP8, the bf16 run loads the model, builds
  the optimizer and then runs out of memory in the first backward pass.
- There is no EP4 on the bf16 release, because its experts would take 372 GiB per GPU, and no EP2 on NVFP4,
  because Halo refuses its share of 269.9 GiB per GPU before the load.
- You can't use LoRA on the NVFP4 experts, because no merge can fold a change into packed weights. The release
  also loads only with `frozen_quantized_experts: true`.
- There is no ETP, because each expert's output is normalized before its routing weight, and the partial
  output of a shard can't be. There is no CP, TP or pipeline parallelism either, because Halo doesn't have an
  implementation of them for this model.
- You can only train on text rows. Halo refuses image and audio rows, and it also refuses
  `text_only_model: true`.
- Online RL is not supported. Neither pinned engine registers the model, so Halo refuses online and async GRPO
  before loading the model.

## Export and serve

Every recipe above saves an adapter, not a full checkpoint. There are two forms of merged model, and they
differ in what can read them:

- A bf16 merge gives you a standard checkpoint that you can smoke-test with `AutoModelForImageTextToText` and
  `device_map="auto"` on eight B300s ([snippet](README.md#smoke-test-a-checkpoint)).
- An NVFP4 merge can be loaded back into Halo with `frozen_quantized_experts: true`. You can't smoke-test it
  that way, because stock transformers can't unpack the experts.

Neither of Halo's pinned engines serves Muse Spark, so there is no server command on this page
([Serving](../../agent-docs/models/muse-spark.md#serving) ↗).

## Reference

- [Muse Spark model notes](../../agent-docs/models/muse-spark.md) ↗: the memory tables, the NVFP4 layout, the
  comparison with stock transformers, every refusal
- [SFT](../training-methods/sft.md), [Offline GRPO](../training-methods/offline-grpo.md)
- Model cards: [bf16](https://huggingface.co/unsloth/Muse-Spark-Open-816B-A42B),
  [NVFP4](https://huggingface.co/unsloth/Muse-Spark-Open-816B-A42B-NVFP4),
  [the gated original](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B)
