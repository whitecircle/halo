# Qwen4 Cookbook

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) is a multimodal MoE with 256 routed experts plus a shared
expert, and it activates eight per token. Of its 40 layers, 30 use GatedDeltaNet linear attention and 10 use sparse
attention. One layer looks embeddings up in a 38 GiB n-gram table, which Halo keeps in host memory. Support for this
family is experimental. The recipes train its 35.0B-parameter text tower, and image rows train the whole model.

## Support

See the Qwen4-35B-A3B row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes, and
[Rollout engines](../supported-matrix.md#rollout-engines) for the online RL runs.

- **Checkpoint:** `Qwen/Qwen4-35B-A3B`. The FP8 release is refused, because the n-gram table would load without its
  scales.
- **GPUs:** one for LoRA at 8,192 tokens, or eight at EP8 with 32 experts per GPU. EP8 runs full fine-tuning at
  8,192 tokens and LoRA at 16,384. GRPO takes one GPU for the trainer and one for the server.
- **Host RAM:** 38 GiB free on each node for the n-gram table, beside what the ranks use. All ranks of a node
  share one copy, and a rollout server holds its own.
- **Disk:** 114 GB for the download and about 111 GB for a full save. Later saves of the same run hard-link the
  table, 41 GB, instead of writing it again.
- **What ran:** on the release, with B300s: both EP8 recipes for 30 steps with a resume, the one-GPU LoRA recipe
  for 10 steps, and image LoRA for 20 steps. Environment GRPO with LoRA ran for 24 steps on vLLM and 4 on SGLang, and
  online GRPO for 4 steps on vLLM. A full DPO fine-tune at EP8 ran for 5 steps with a resume. ETP and pipeline
  parallelism ran on tiny models only.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

```bash
halo launch sft examples/sft/qwen4/qwen4-35b-a3b-ep8-full.yaml -n 8 \
  --output_dir=/data/checkpoints/qwen4-35b-a3b-sft
```

The n-gram table stays frozen. Everything else in the text tower trains.

### Other layouts

Add one of these to the full fine-tune command; a flag it already sets takes the new value.

- Pure ETP8, to shard every expert instead of placing whole experts: `--expert_parallel_size=1 --expert_tensor_parallel_size=8`
- EP4 + ETP2, a 4-way expert split: `--expert_parallel_size=4 --expert_tensor_parallel_size=2`

### LoRA

One GPU holds the whole text tower in bf16. This recipe adapts attention and the GatedDeltaNet projections, and it
leaves the experts frozen:

```bash
CUDA_VISIBLE_DEVICES=0 halo launch sft examples/sft/qwen4/qwen4-35b-a3b-1gpu-lora.yaml \
  --output_dir=/data/checkpoints/qwen4-35b-a3b-lora
```

To adapt the routed experts too, use eight GPUs. This recipe writes a merged checkpoint at every save:

```bash
halo launch sft examples/sft/qwen4/qwen4-35b-a3b-ep8-lora.yaml -n 8 \
  --output_dir=/data/checkpoints/qwen4-35b-a3b-ep8-lora
```

Keep its `merge_expert_lora_on_save: true`. Without it the run saves expert adapters that no tool can fold into this
multimodal base.

### Images

No image recipe ships, so start from the one-GPU LoRA. Copy it:

```bash
cp examples/sft/qwen4/qwen4-35b-a3b-1gpu-lora.yaml qwen4-images.yaml
```

Set `dataset` to rows that hold images, and add `images_field` if the images sit in a column of their own
([SFT](../../agent-docs/training-methods/sft.md#vision-language-models) ↗). Then launch it on the whole model:

```bash
CUDA_VISIBLE_DEVICES=0 halo launch sft qwen4-images.yaml \
  --text_only_model=false --packing=false --max_pixels=1003520 \
  --output_dir=/data/checkpoints/qwen4-35b-a3b-images
```

`max_pixels` caps an image at about 1,000 tokens; the release allows up to 16,384. A row longer than `max_length`
stops the run, because image tokens can't be cut. The fused loss does not apply here, so a 4,096-token row takes
about 10 GB for its logits. These LoRA targets adapt nothing in the vision tower. The 20-step run used rows of about
90 tokens at most and peaked at 76 GiB. EP8 and full fine-tuning have not run on image rows.

### GRPO

The GRPO recipes train LoRA on the text tower with one trainer GPU, against a server that holds the whole release on
another GPU of the same host. Read [Before a GRPO run](README.md#before-a-grpo-run) first. The trainer and the server
load one local copy, so download it in the training container:

```bash
hf download Qwen/Qwen4-35B-A3B --local-dir /data/models/Qwen4-35B-A3B
```

On the host, start vLLM on GPU 1. This server serves both the environment recipe and the online one:

```bash
export VLLM_MODEL=/data/models/Qwen4-35B-A3B
export VLLM_TOOL_PARSER=qwen3_xml VLLM_REASONING_PARSER=qwen3
export VLLM_EXTRA_ARGS="--tokenizer /data/models/Qwen4-35B-A3B/tokenizer-compat --max-model-len 8192 \
  --limit-mm-per-prompt '{\"image\":0,\"video\":0}'"
VLLM_CUDA_DEVICES=1 VLLM_TP=1 VLLM_GPU_MEM=0.5 VLLM_PORT=8000 \
  docker compose -p qwen4-rollout -f docker-compose.vllm.yml up -d vllm-server
```

Environment GRPO trains on exam questions. In the training container, once `curl localhost:8000/health` answers:

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 scripts/training/grpo/environmental.py \
  examples/grpo/environmental/qwen4/vllm/qwen4-35b-a3b-exam-qa-lora-ep1.yaml \
  --model_name_or_path=/data/models/Qwen4-35B-A3B \
  --output_dir=/data/checkpoints/qwen4-35b-a3b-exam-grpo
```

Use `torchrun` even for one GPU, as the runs behind these recipes did; `halo launch` starts plain Python there. In
the 24-step run, 15 steps carried a gradient, and a step took about 50 seconds. Whether the reward rises over a long
run is not measured.

Online GRPO trains on GSM8K against the same server:

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 scripts/training/grpo/online.py \
  examples/grpo/online/qwen4/qwen4-35b-a3b-gsm8k-lora-ep1.yaml \
  --model_name_or_path=/data/models/Qwen4-35B-A3B \
  --output_dir=/data/checkpoints/qwen4-35b-a3b-gsm8k-grpo
```

The release already scores 0.97 to 1 on GSM8K, so only 2 of the 4 steps in its run carried a gradient. Use this
recipe to check your setup, then point `dataset` at harder problems.

On vLLM, you can add these to the environment command:

- `--routing_replay=recompute` scores the update under the expert picks of the trainer's own scoring pass. The server
  needs no extra flag.
- `--routing_replay=rollout` scores it under the server's picks. Start the server with `VLLM_ENABLE_R3=1` too; the
  run that tested it also had `--max-logprobs 64` in `VLLM_EXTRA_ARGS`.
- `--rollout_max_answer_tokens=1024` caps the thinking at 3,072 of the 4,096 tokens, which leaves room to answer.
  The run that tested it also set `rollout_stop_tokens: ["<|im_start|>"]` in the recipe.

For environment GRPO on SGLang, stop the vLLM server to free GPU 1 and build the image from your checkout. The SGLang
image published with Halo 1.3.1 can reuse a wrong recurrent state from its prefix cache on this family, with no
error. On the host:

```bash
make build-sglang
export SGLANG_IMAGE=halo:sglang-0.5.22 SGLANG_MODEL="$HALO_SCRATCH/models/Qwen4-35B-A3B"
export SGLANG_TOOL_PARSER=qwen3_coder SGLANG_REASONING_PARSER=qwen3
export SGLANG_EXTRA_ARGS="--tokenizer-path $SGLANG_MODEL/tokenizer-compat --context-length 8192 \
  --json-model-override-args '{\"language_model_only\": true}'"
SGLANG_CUDA_DEVICES=1 SGLANG_TP=1 SGLANG_GPU_MEM=0.5 SGLANG_PORT=30000 \
  docker compose -p qwen4-sglang -f docker-compose.sglang.yml up -d sglang-server
```

Then, in the training container:

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 scripts/training/grpo/environmental.py \
  examples/grpo/environmental/qwen4/sglang/qwen4-35b-a3b-exam-qa-lora-ep1.yaml \
  --model_name_or_path=/data/models/Qwen4-35B-A3B \
  --output_dir=/data/checkpoints/qwen4-35b-a3b-exam-grpo-sglang
```

## Settings that matter

- **`tokenizer_subfolder: tokenizer-compat`.** The release's root tokenizer is remote code and has no chat template.
  This folder holds the one transformers can load. A save writes it at the checkpoint root.
- **`text_only_model: true`.** Text SFT needs it for Liger's fused loss, and GRPO does not start without it.
- **`eos_token`.** Leave it unset. The n-gram history restarts after the checkpoint's own `eos_token_id`, and Halo
  refuses a run that would change that id.
- **Chat template.** The compat template adds a "Reasoning effort is set to high." system turn and a think block
  before every reply. In GRPO the model therefore thinks at length: with a 768-token cap, 14 of 16 episodes ran out
  of tokens. The recipes allow 4,096.
- **Exam answers.** Keep the recipe's system prompt, which asks for the final answer alone in `\boxed{}`. Under the
  environment's own prompt Qwen4 writes out its working, and every reward was 0.
- **Router balancing.** Set `moe_balancing` yourself. Under the fused loss, `auto` falls back to `none` with a
  warning. The full recipe uses `bias_update_transient`, which only balances training. The LoRA recipes use `none`.
- **LoRA targets.** List them, as the recipes do. An adapter on `index_qk_proj` never gets a gradient.

## Limits

- There is no CP or TP, because the linear-attention layers can't split the sequence across ranks and the attention
  class has no TP support.
- `padding_free`, tree packing, `mtp_loss_weight`, `save_sharded_ep` and `init_from_scratch` are refused. Text rows
  pack with `packing`.
- Pipeline parallelism takes full fine-tunes of the text tower with `moe_balancing: none`.
- A DPO or KTO reference, a distillation teacher, or a KL term (`beta` above 0) on a GRPO run without LoRA loads the
  whole model again on every GPU, 71 GB each. A Qwen4 teacher also needs
  `teacher_tokenizer_subfolder: tokenizer-compat`.
- A rollout server must hold the model on one GPU (`VLLM_TP=1`), and `rollout_adapter_sync` is refused. SGLang also
  refuses routing replay and `rollout_max_answer_tokens`, and online GRPO runs on vLLM alone.

## Export and serve

A full fine-tune and the EP8 LoRA save the text tower with its n-gram table. The one-GPU and GRPO runs save
adapters, so merge those first. The merge holds the base in host RAM, about 111 GB:

```bash
halo run merge-peft-adapters --adapter_dir /data/checkpoints/qwen4-35b-a3b-lora/checkpoint-<step> \
  --output_dir /data/checkpoints/qwen4-35b-a3b-lora-merged
```

You can smoke-test either result with `AutoModelForCausalLM` ([snippet](README.md#smoke-test-a-checkpoint)). Both engines
serve only the whole model, so put the vision tower back before you serve:

```bash
halo run reattach-vision-tower --model_id Qwen/Qwen4-35B-A3B \
  --input_dir /data/checkpoints/qwen4-35b-a3b-sft/checkpoint-<step> \
  --output_dir /data/checkpoints/qwen4-35b-a3b-sft-vl
```

Then serve it from the [host](README.md#serve-from-the-host), on this repo's image. Stop a GRPO server first, since
this one takes the same GPU and port 8000. The rebuilt checkpoint has the compat tokenizer at its root, so it needs
no `--tokenizer`:

```bash
export VLLM_EXTRA_ARGS="--max-model-len 8192 --limit-mm-per-prompt '{\"image\":0,\"video\":0}'"
VLLM_MODEL=/data/checkpoints/qwen4-35b-a3b-sft-vl VLLM_CUDA_DEVICES=1 VLLM_TP=1 \
VLLM_TOOL_PARSER=qwen3_xml VLLM_REASONING_PARSER=qwen3 \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

This serves text only. No server has answered image requests from a trained Qwen4 checkpoint. An image run saves the
whole model's adapter, so its merge needs no reattach.

## Reference

- [Qwen4 model notes](../../agent-docs/models/qwen4_exp.md#qwen4-35b-a3b) ↗: image rows, frozen references, both
  GRPO routes and what ran on each
- [Online GRPO](../training-methods/online-grpo.md) and
  [Async GRPO with Environments](../training-methods/async-grpo-environments.md)
- [Model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)
