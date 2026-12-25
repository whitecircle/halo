# Model Cookbooks

Each cookbook takes one model family from an empty host to a trained, served checkpoint. The
[Supported Matrix](../supported-matrix.md) is the authority: where a cookbook disagrees, the matrix wins.

| Cookbook | Recipe model | GPUs | RL engines |
| --- | --- | --- | --- |
| [GPT-OSS](halo-gpt-oss-cookbook.md) | `openai/gpt-oss-20b` for SFT, `unsloth/gpt-oss-20b-BF16` for the other recipes | 8 | vLLM, SGLang |
| [Qwen3 MoE](halo-qwen3-moe-cookbook.md) | `Qwen/Qwen3-30B-A3B-Instruct-2507` | 4 | vLLM, SGLang |
| [Qwen3.5 / Qwen3.6 MoE](halo-qwen3.5-qwen3.6-moe-cookbook.md) | `Qwen/Qwen3.5-35B-A3B`, `Qwen/Qwen3.6-35B-A3B` | 8 | vLLM, SGLang |
| [Qwen3-Next](halo-qwen3-next-cookbook.md) | `Qwen/Qwen3-Next-80B-A3B-Instruct` | 8 | No |
| [Qwen3.8-Flash-Next](halo-qwen3.8-flash-next-cookbook.md) | `Qwen/Qwen3.8-Flash-Next` | 8 | vLLM, experimental |
| [Qwen4](halo-qwen4-cookbook.md) | `Qwen/Qwen4-35B-A3B` | 1 for LoRA, or 8 | vLLM, SGLang, experimental |
| [GLM-4.7-Flash](halo-glm-4.7-flash-cookbook.md) | `zai-org/GLM-4.7-Flash` | 8 | vLLM, SGLang |
| [GLM-5.3-Flash](halo-glm-5.3-flash-cookbook.md) | `zai-org/GLM-5.3-Flash` | 8 for LoRA, or 16 | vLLM, SGLang, not run |
| [Gemma 4 MoE](halo-gemma4-moe-cookbook.md) | `google/gemma-4-26B-A4B-it` | 8 | vLLM, SGLang |
| [Ministral 3](halo-ministral-3-cookbook.md) | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | 8 | vLLM, SGLang |
| [Mistral 4 MoE](halo-mistral4-moe-cookbook.md) | `mistralai/Mistral-Small-4-119B-2603` | 8 | No |
| [Muse Glimmer](halo-muse-glimmer-cookbook.md) | `meta-models/Muse-Glimmer-30B` | 1 for LoRA, or 8 | vLLM, SGLang |
| [Muse Spark Open](halo-muse-spark-cookbook.md) | `unsloth/Muse-Spark-Open-816B-A42B` | 8, or 4 for NVFP4 | No |
| [Laguna 2.1](halo-laguna-2.1-cookbook.md) | `poolside/Laguna-S-2.1`, `poolside/Laguna-XS-2.1` | 8, or 1 for XS | vLLM |
| [LFM-2 MoE](halo-lfm2-moe-cookbook.md) | `LiquidAI/LFM2.5-8B-A1B`, `LiquidAI/LFM2-24B-A2B` | 2, or 4 for 24B | vLLM, SGLang |
| [Ling and Ring](halo-ling-cookbook.md) | `inclusionAI/Ling-mini-2.0` | 8 | vLLM, SGLang |
| [ZAYA1](halo-zaya1-cookbook.md) | `Zyphra/ZAYA1-8B` | 1 or 8 | No |
| [Command A+](halo-command-a-plus-cookbook.md) | `CohereLabs/command-a-plus-05-2026-bf16` | 8 | No |
| [Nemotron 3.5](halo-nemotron-3.5-super-cookbook.md) | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`, `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | 8 | No |
| [DeepSeek-V4](halo-deepseek-v4-cookbook.md) | `deepseek-ai/DeepSeek-V4-Flash` | 8 for LoRA, or 16 | No |
| [Inkling](halo-inkling-cookbook.md) | `thinkingmachines/Inkling-Small` | 16 | No |
| [Inkling 2](halo-inkling-2-cookbook.md) | `thinkingmachines/Inkling-2-Small`, `thinkingmachines/Inkling-2-Mini` | 4, or 1 for Mini | vLLM, for Small |
| [Step-3.7 Flash](halo-step-3.7-flash-cookbook.md) | `stepfun-ai/Step-3.7-Flash` | 8 for LoRA, or 16 | vLLM |

The dense Qwen recipes have no cookbook. Their model pages table them, and
[SFT](../training-methods/sft.md#run) shows a launch: [Qwen3](../../agent-docs/models/qwen3.md#configs) ↗
(`examples/sft/qwen3/`, `examples/embedding/qwen3/`, `examples/grpo/online/qwen3/`) and
[Qwen3.5](../../agent-docs/models/qwen3_5.md#configs) ↗ (`examples/sft/qwen3_5/`, `examples/preference/qwen3_5/`,
`examples/reward/qwen3_5/`, `examples/classification/qwen3_5/`, `examples/embedding/qwen3_5/`,
`examples/distillation/qwen3_5/`).

Rewards: [White Circle policy rewards](halo-whitecircle-cookbook.md) trains `Qwen/Qwen3-4B-Instruct-2507` (two
GPUs) and `google/gemma-4-26B-A4B-it` (three GPUs) with online GRPO to write BaxBench backend apps, rewarded by
three terms of your own White Circle policies.

Every model cookbook has the same sections: Support, Recipes, Settings that matter, Limits, Export and serve,
and Reference. "What ran" under Support says what was run on the released checkpoint and what is only computed.
The GPU counts are the ones the recipes are written for, B300s unless a page says otherwise. On H100 or H200,
use the Hopper image. An H100 holds 80 GB and an H200 141 GB against a B300's 288 GB, so a recipe may need more
GPUs or a shorter `max_length` there.

## Find a feature

Each link is a worked command you can carry over to another family its
[matrix row](../supported-matrix.md#model-families) allows it on.

| To do this | Start from |
| --- | --- |
| Shard a MoE's experts over one node (EP8) | [Gemma 4](halo-gemma4-moe-cookbook.md#full-fine-tune) |
| Train across two nodes (EP16) | [Step-3.7 Flash](halo-step-3.7-flash-cookbook.md#full-fine-tune) |
| Split the layers across two nodes (PP with EP) | [GLM-5.3-Flash](halo-glm-5.3-flash-cookbook.md#full-fine-tune) |
| Add context, tensor or expert tensor parallelism | [Mistral 4](halo-mistral4-moe-cookbook.md#other-layouts) |
| Fine-tune on one GPU | [ZAYA1](halo-zaya1-cookbook.md#full-fine-tune), [Laguna XS](halo-laguna-2.1-cookbook.md#full-fine-tune) |
| Train LoRA on one GPU | [Inkling-2-Mini](halo-inkling-2-cookbook.md#lora), [Qwen4](halo-qwen4-cookbook.md#lora) |
| Train expert LoRA and merge it at save | [Nemotron 3.5](halo-nemotron-3.5-super-cookbook.md#lora) |
| Train LoRA over quantized experts | [Muse Spark Open](halo-muse-spark-cookbook.md#lora) |
| Merge an adapter without loading the model | [Mistral 4](halo-mistral4-moe-cookbook.md#lora) |
| Convert an FP8 release to BF16 | [DeepSeek-V4](halo-deepseek-v4-cookbook.md#convert-the-checkpoint) |
| Train the MTP head and draft with it | [GLM-4.7-Flash](halo-glm-4.7-flash-cookbook.md#mtp-head) |
| Train on images | [Muse Glimmer](halo-muse-glimmer-cookbook.md#images), [Gemma 4](halo-gemma4-moe-cookbook.md#images) |
| Share one long prefix between rows | [GLM-5.3-Flash](halo-glm-5.3-flash-cookbook.md#tree-packing) |
| Train in low precision (QAT) | [GPT-OSS](halo-gpt-oss-cookbook.md#low-precision-training) |
| Run DPO, SMPO, reward, embedding or self-distillation | [Gemma 4](halo-gemma4-moe-cookbook.md#other-methods) |
| Run KTO or classification | [Muse Glimmer](halo-muse-glimmer-cookbook.md#other-methods) |
| Distill from a teacher with another tokenizer | [LFM-2](halo-lfm2-moe-cookbook.md#other-methods) |
| Run online GRPO | [Gemma 4](halo-gemma4-moe-cookbook.md#grpo) |
| Run environment GRPO on vLLM or SGLang | [Qwen4](halo-qwen4-cookbook.md#grpo) |
| Replay the server's expert choices | [Ling](halo-ling-cookbook.md#grpo) |
| Serve rollouts in FP8 | [Qwen3.6](halo-qwen3.5-qwen3.6-moe-cookbook.md#fp8-rollouts) |
| Put a vision tower back on a text export | [Qwen3.8-Flash-Next](halo-qwen3.8-flash-next-cookbook.md#export-and-serve) |

## Start the training container

Every training, inference and conversion command runs inside the training container: start it as in
[Installation → Start a container](../installation.md#5-start-a-container), with two changes. Set
`HALO_SCRATCH` to the large volume that step calls `D`, and mount it at `/data` in place of `-v "$D:$D"`
(`-v "$HALO_SCRATCH":/data`, with `HF_HOME=/data/hf`, `HF_DATASETS_CACHE=/data/hf/datasets`,
`TMPDIR=/data/tmp` and `HALO_DATA_ROOT=/data`). Then add `--network host` so the trainer reaches the
rollout servers. `/mnt` is not always large, so check with `df -h` first. Load-bearing flags: [Docker](../../agent-docs/infrastructure/docker.md#standard-training-launch) ↗.

Inside the container, `/data` is `$HALO_SCRATCH`. A run that writes `/data/checkpoints/<run>` leaves its
output in `$HALO_SCRATCH/checkpoints/<run>` on the host. A run saves its model in step directories under
`output_dir`, so a checkpoint path ends in `checkpoint-<step>`.

The recipes override config fields on the command line, so the shipped YAML files stay untouched. Write
each override as `--field=value`, and separate list items with commas
(`--lora_target_modules=q_proj,v_proj`). Fields such as `dataset` and `rewards` can't be set this way:
copy the YAML and edit them there. Edit the existing line rather than adding a second one, because a
repeated key fails to parse.

Every layout in these cookbooks passes Halo's startup checks at the GPU count shown. The rule people hit
most often, EP on one eight-GPU node, is in [Parallelism](../parallelism.md#rules-that-save-you-a-wasted-run).

## Smoke-test a checkpoint

A gathered save (`save_sharded_ep: false`, the default) is a standard Hugging Face checkpoint. Each
cookbook names the model class to load it with. The rest is the same for every family:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "/data/checkpoints/<run>/checkpoint-<step>"
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "Explain expert parallelism in three sentences."}]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_dict=True, return_tensors="pt"
).to(model.device)
output = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```

A LoRA run saves an adapter, not a full checkpoint. Merge it into its base with
`halo run merge-peft-adapters` (a GPT-OSS expert adapter needs a BF16 base), or load it with
`PeftModel.from_pretrained(base, path)`. Merge these three instead of loading them
([PEFT](../../agent-docs/optimization/peft.md#checkpoint-saving) ↗):

- a directory holding expert adapters, which PEFT refuses;
- a Nemotron-H adapter on `out_proj`, which PEFT refuses too;
- an adapter on Laguna's shared experts or on Inkling 2's `weight_proj`: PEFT loads it without those tensors
  and only warns.

`AutoModelForCausalLM.from_pretrained` loads an adapter directory through the same PEFT code. A run with
`merge_expert_lora_on_save: true` saves the merged checkpoint instead.

## Serve from the host

Start rollout and serving containers on the host from the repo root, not inside the training container,
and give them GPUs the trainer does not use. Run this setup once in each host shell that starts a
server:

```bash
cd halo
export HALO_SCRATCH=/path/to/large/volume   # the volume the training container mounts
docker pull public.ecr.aws/whitecircle/halo:sglang-0.5.22
docker pull public.ecr.aws/whitecircle/halo:vllm-0.32.0
export SGLANG_IMAGE=public.ecr.aws/whitecircle/halo:sglang-0.5.22
export VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0
export SGLANG_MODEL_DIR="$HALO_SCRATCH"   # SGLang mounts it read-only at the same path
export HF_HOME="$HALO_SCRATCH/hf"         # both servers share the training container's hub cache
```

Both servers mount `jinja-templates/` at `/jinja-templates`, the path a chat template takes. SGLang takes
host paths for checkpoints (`$HALO_SCRATCH/checkpoints/<run>/checkpoint-<step>`). The vLLM service mounts `$HALO_SCRATCH`
at its host path too, but the trainer names a checkpoint by its `/data` path. Add
`- ${HALO_SCRATCH}:/data:ro` under the `vllm-server` service's `volumes:` in `docker-compose.vllm.yml`,
then give vLLM the same `/data` paths the trainer uses. vLLM answers a request for any other model name
with a 404, so the served path must match the trainer's `model_name`, which defaults to its
`model_name_or_path`.

The compose files already pass the MoE backend that weight sync needs (`--moe-backend triton` and
`--moe-runner-backend triton`), so leave it alone. A run with `routing_replay: rollout` (experimental) also needs
`VLLM_ENABLE_R3=1` or `SGLANG_ENABLE_R3=1` set where you run compose. Plain serving works on the upstream
SGLang 0.5.22 image, but weight sync needs this repo's server images. Parsers, ports and the other variables
are in [Rollout Servers](../rollout-servers.md).

## Before a GRPO run

Most GRPO recipes here are async GRPO with environments: Ray actors run episodes against a rollout server.
[Online GRPO](../training-methods/online-grpo.md) scores single answers from one vLLM server and uses no Ray.
Both push new weights into the server as they train. Start the server from a host
shell set up as in [Serve from the host](#serve-from-the-host); the cookbooks' vLLM commands name `/data`
paths, which need that section's mount.

- **Split the GPUs.** The server and the trainer can't share a GPU. Fence the trainer with
  `CUDA_VISIBLE_DEVICES` and give the server the rest.
- **Match the NCCL transport.** Both ends must use the same transport, or the weight sync hangs at its
  first collective. On a host with no RDMA fabric, add
  `-e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e NCCL_SOCKET_IFNAME=^docker,veth` to the training container,
  which matches the compose defaults. On an EFA host, put both ends on the EFA overlay instead: a trainer
  left at `Socket` sends every collective over TCP and breaks DeepEP
  ([Servers on other nodes](../../agent-docs/infrastructure/rollout-servers.md#servers-on-other-nodes-efa) ↗).
- **Code-contests recipes.** Their `dataset` is a placeholder under `your-org/`. Build the problem pool
  first ([Building a pool](../../agent-docs/training-methods/async-grpo/environments/tasks/code-contests/datasets.md#building-a-pool) ↗).
  Their `audit` judge vetoes or prices hacks and tool misuse
  ([Rewards](../training-methods/async-grpo-environments.md#rewards)). It calls OpenRouter with
  `OPENROUTER_API_KEY` from `.env`, and a judge outage trains nothing. Remove that reward term to train
  without a judge.
- **Sandbox.** Code environments run programs the policy writes. The default `local` sandbox lets them
  read the container's environment, `.env` secrets included. Set `sandbox_backend` under
  `environment_kwargs` to `remote`, which also needs a server URL in `sandbox_url` or `HALO_SANDBOX_URL`,
  or to `bubblewrap`, which needs extra container rights
  ([Async GRPO with Environments](../training-methods/async-grpo-environments.md)).

Families without a shipped GRPO recipe start from
`examples/grpo/environmental/environmental-grpo-template.yaml`. Copy it, set `dataset`,
`environment_type` and `rewards` for your task, and pass the rest as overrides. Each cookbook gives the
exact server and trainer commands.
