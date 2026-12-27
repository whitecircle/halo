# Muse Glimmer Cookbook

[Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B) is Meta's dense vision-language
model: a 52-layer text decoder beside a vision tower, with no routed experts. Three of every four decoder
layers attend in a 2,048-token window, and every fourth attends to the whole sequence with no position
encoding. Halo loads the model whole, and text rows never reach the tower.

## Support

See the Muse Glimmer row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes, and
[Rollout engines](../supported-matrix.md#rollout-engines) for online RL with vLLM and SGLang.

- **Checkpoint:** `meta-models/Muse-Glimmer-30B`, Apache-2.0 and not gated. The recipes pin its revision.
- **GPUs:** eight for the full fine-tune at 4,096 tokens, one for LoRA. Every run here was on B300s.
- **What ran:** on the release, the four single-node SFT recipes at the GPU counts below, and the preference,
  reward, classification and offline GRPO recipes on four GPUs, each ran once for 20 steps. Classification read a
  stand-in dataset. Pipeline parallelism ran 10 steps on one host and online GRPO 6 steps against one vLLM
  server. Environment GRPO is not validated on either engine ([GRPO](#grpo)).

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  halo launch sft examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-full.yaml -n 8 \
  --output_dir=/data/checkpoints/muse-glimmer-30b-sft
```

It peaked at 126.2 GiB per GPU on eight B300s, with two rows of up to 4,096 tokens per micro-batch.

### Other layouts

Add one of these to the full fine-tune command; a flag it already sets takes the new value.

- CP2, for long rows (shipped as `muse-glimmer-30b-ultrachat-cp2.yaml`): `--context_parallel_size=2 --max_length=32768 --per_device_train_batch_size=1 --per_device_eval_batch_size=1 --gradient_accumulation_steps=16`
- TP2, when weight memory is the limit (shipped as `muse-glimmer-30b-ultrachat-tp2.yaml`): `--tensor_parallel_size=2 --gradient_accumulation_steps=8`

Pipeline parallelism needs two `torchrun` agents, one per stage. A single agent of eight GPUs is refused at
startup, because a stage must fill a whole node. On one machine, give each agent half of the GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  torchrun --nnodes=2 --node_rank=0 --nproc_per_node=4 --master_addr=127.0.0.1 --master_port=29500 \
  scripts/training/sft.py examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-multinode-pp2.yaml \
  --output_dir=/data/checkpoints/muse-glimmer-30b-pp2 &
CUDA_VISIBLE_DEVICES=4,5,6,7 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  torchrun --nnodes=2 --node_rank=1 --nproc_per_node=4 --master_addr=127.0.0.1 --master_port=29500 \
  scripts/training/sft.py examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-multinode-pp2.yaml \
  --output_dir=/data/checkpoints/muse-glimmer-30b-pp2
```

The release ran this way with two GPUs per agent. On two nodes, start one eight-GPU agent on each as in
[Clusters](../clusters.md#the-launch-pattern); no run has used two real nodes.

### LoRA

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  halo launch sft examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml \
  --output_dir=/data/checkpoints/muse-glimmer-30b-lora
```

One GPU is enough. Keep the recipe's `lora_target_modules` pattern, which adapts the language model alone. A
plain name list also adapts part of the vision tower and the gate on each attention output, and PEFT has no
default targets for this model. The same pattern works under CP2.

### Images

The LoRA recipe trains image rows with only its dataset changed. Copy it:

```bash
cp examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml muse-glimmer-images.yaml
```

Point `dataset` at conversations whose messages hold image parts, then launch:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  halo launch sft muse-glimmer-images.yaml --output_dir=/data/checkpoints/muse-glimmer-30b-images
```

An image row longer than `max_length` raises, since a cut would separate the image from its tokens. The full
recipe trains the tower too, unless you add `--freeze_vision_tower=true`. Video parts are refused.

### Other methods

The preference, reward and classification recipes launch as shipped:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
halo launch smpo examples/preference/muse_glimmer/smpo-muse-glimmer-30b-tulu3-prefmix.yaml -n 8 \
  --output_dir=/data/checkpoints/muse-glimmer-30b-smpo
halo launch dpo examples/preference/muse_glimmer/dpo-muse-glimmer-30b-tulu3-prefmix.yaml -n 8 \
  --output_dir=/data/checkpoints/muse-glimmer-30b-dpo
halo launch kto examples/preference/muse_glimmer/kto-muse-glimmer-30b-kto-mix-14k.yaml -n 8 \
  --output_dir=/data/checkpoints/muse-glimmer-30b-kto
halo launch reward/reward-model examples/reward/muse_glimmer/rm-muse-glimmer-30b-skywork-pref80k.yaml -n 8 \
  --output_dir=/data/checkpoints/muse-glimmer-30b-reward
halo launch classification examples/classification/muse_glimmer/clf-muse-glimmer-30b-mage.yaml -n 8 \
  --output_dir=/data/checkpoints/muse-glimmer-30b-clf
```

DPO and KTO hold a frozen copy of the model on every GPU. DPO peaked at 197.0 GiB on each of four B300s.

The reward run collapsed, and the cause is not known. After one update the loss fell to 2e-6 and the accuracy
reached 1.0, while the mean reward drifted from 6.6 to -63.7 over the run. A second run collapsed the same way.
Do not use the model this recipe trains as a reward until you have found out why.

For offline GRPO, copy the recipe:

```bash
cp examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-gsm8k.yaml muse-glimmer-offline-grpo.yaml
```

Its `dataset` is a placeholder. Point it at your scored completions, then launch:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  halo launch grpo/offline muse-glimmer-offline-grpo.yaml -n 8 \
  --output_dir=/data/checkpoints/muse-glimmer-30b-offline-grpo
```

### GRPO

Read [Before a GRPO run](README.md#before-a-grpo-run) first. The online recipe is a three-step smoke test on
GSM8K that saves no checkpoint. On the host, serve the SFT checkpoint on GPU 0 with the command under
[Export and serve](#export-and-serve). In the training container, launch on GPUs 1–4:

```bash
CUDA_VISIBLE_DEVICES=1,2,3,4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  halo launch grpo/online examples/grpo/online/muse_glimmer/online-grpo-muse-glimmer-30b-gsm8k-smoke.yaml -n 4 \
  --model_name_or_path=/data/checkpoints/muse-glimmer-30b-sft/checkpoint-<step> \
  --output_dir=/data/checkpoints/muse-glimmer-30b-online-grpo
```

It tests the weight sync and little else. On the release, 43 of 48 answers were correct and only the first of
six steps had a policy gradient, so pick harder problems for a real run.

The environment recipes train on closed-book exam questions with two servers. In the host shell that holds the
exports from [Export and serve](#export-and-serve), stop the smoke server and start two on GPUs 4 and 5:

```bash
docker compose -f docker-compose.vllm.yml down
VLLM_CUDA_DEVICES=4 VLLM_PORT=8000 docker compose -p glimmer-rollout-0 -f docker-compose.vllm.yml up -d vllm-server
VLLM_CUDA_DEVICES=5 VLLM_PORT=8001 docker compose -p glimmer-rollout-1 -f docker-compose.vllm.yml up -d vllm-server
```

```bash
# in the training container, on GPUs 0-3
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  halo launch grpo/environmental examples/grpo/environmental/muse_glimmer/vllm/muse-glimmer-30b-exam-qa-full.yaml \
  -n 4 --model_name_or_path=/data/checkpoints/muse-glimmer-30b-sft/checkpoint-<step> \
  --output_dir=/data/checkpoints/muse-glimmer-30b-env-grpo
```

This recipe has never trained on a gradient. In its one run, two steps on the release, the exam grader scored
all 48 prose answers 0, and the reason is not established. Read the printed completions and their rewards
before you spend a long run on it.

The recipe in `examples/grpo/environmental/muse_glimmer/sglang/` is the same task on SGLang and has not run,
though a weight push into SGLang passed. Serve it on ports 30000 and 30001 with `SGLANG_TOOL_PARSER=muse`,
`SGLANG_REASONING_PARSER=muse` and `SGLANG_CHAT_TEMPLATE` set to the same file.

## Settings that matter

- **Chat template.** The recipes pin `muse-glimmer-reasoning-effort.jinja`. The hub template writes the
  current date into the system block, so the same row would render differently on another day, and it reads no
  `reasoning_effort`. Serve the same file.
- **Reasoning data.** Put reasoning in a message's `reasoning_content`. A `<think>` block left inside
  `content` trains as part of the answer, with no warning.
- **Reasoning parser.** Without `VLLM_REASONING_PARSER=muse_glimmer` the reasoning header lands in the reply,
  and short turns end before an answer.
- **CP and TP size.** Neither goes above 2, because it must divide the model's two KV heads.
- **Packing.** The recipes run unpacked. Packed documents stay apart on FA4 and FA2, so text runs can pack.

## Limits

- In bf16 the gradient of a single row is unstable on every attention backend, so expect spikes in the
  gradient norm ([Known limits](../../agent-docs/models/muse-glimmer.md#known-limits) ↗).
- `text_only_model: true` raises, as transformers has no text-only class for this model.
- Under TP, adapters train only in SFT, with all GPUs in one TP group (`-n 2` with
  `tensor_parallel_size: 2`) and `lora_dropout: 0.0` in the config. No run has trained Glimmer that way.
- Pipeline parallelism refuses adapters. CP and pipeline parallelism refuse image rows.
- `rollout_thinking: false` is refused, because the reasoning strength is the model's only reasoning switch.
- `rollout_adapter_sync` is refused on vLLM. SGLang admits it, and no run has served Glimmer's adapters there.

## Export and serve

A full fine-tune saves the whole model under the release's own keys, tower included. Smoke-test it with
`AutoModelForImageTextToText` ([snippet](README.md#smoke-test-a-checkpoint)). A reward or classification
checkpoint loads only after `import halo.models.upstream.seq_cls_heads`, since transformers ships no such head
for this model. Merge a pipeline run saved on per-node storage first
([Per-node PP saves](../checkpoints.md#per-node-pp-saves)).

To serve from the [host](README.md#serve-from-the-host), run vLLM on port 8000:

```bash
export VLLM_MODEL=/data/checkpoints/muse-glimmer-30b-sft/checkpoint-<step>
export VLLM_CHAT_TEMPLATE=/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja
export VLLM_TOOL_PARSER=muse_glimmer VLLM_REASONING_PARSER=muse_glimmer
VLLM_CUDA_DEVICES=0 docker compose -f docker-compose.vllm.yml up -d vllm-server
```

For the LoRA adapter, see [A LoRA adapter on vLLM](../checkpoints.md#a-lora-adapter-on-vllm).

## Reference

- [Muse Glimmer model notes](../../agent-docs/models/muse-glimmer.md) ↗: the architecture, every measured run,
  the CP, TP and pipeline checks, the engines' parsers
- [Preference](../training-methods/preference.md),
  [Reward and classification](../training-methods/reward-and-classification.md),
  [Offline GRPO](../training-methods/offline-grpo.md), [Online GRPO](../training-methods/online-grpo.md),
  [Async GRPO with Environments](../training-methods/async-grpo-environments.md)
- [Model card](https://huggingface.co/meta-models/Muse-Glimmer-30B)
