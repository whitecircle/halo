# Model Cookbooks

Each cookbook covers one model family, from an empty host to a trained and served checkpoint. Where a
cookbook disagrees with the [Supported Matrix](../supported-matrix.md), the matrix is authoritative.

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
| [Inkling 2](halo-inkling-2-cookbook.md) | `thinkingmachines/Inkling-2-Small`, `thinkingmachines/Inkling-2-Mini` | 4 for Small, 1 for Mini SFT or 2 for Mini GRPO | vLLM for both (attention adapters only for Mini) |
| [Step-3.7 Flash](halo-step-3.7-flash-cookbook.md) | `stepfun-ai/Step-3.7-Flash` | 8 for LoRA, or 16 | vLLM |

The dense Qwen recipes have no cookbook. Their model pages table them, and
[SFT](../training-methods/sft.md#run) shows a launch: [Qwen3](../../agent-docs/models/qwen3.md#configs) ↗
(`examples/sft/qwen3/`, `examples/embedding/qwen3/`, `examples/grpo/online/qwen3/`) and
[Qwen3.5](../../agent-docs/models/qwen3_5.md#configs) ↗ (`examples/sft/qwen3_5/`, `examples/preference/qwen3_5/`,
`examples/reward/qwen3_5/`, `examples/classification/qwen3_5/`, `examples/embedding/qwen3_5/`,
`examples/distillation/qwen3_5/`).

For rewards, the [White Circle policy rewards](halo-whitecircle-cookbook.md) cookbook uses online GRPO to
train `Qwen/Qwen3-4B-Instruct-2507` (two GPUs) and `google/gemma-4-26B-A4B-it` (three GPUs) to write
BaxBench backend apps, rewarded by three terms of your own White Circle policies.

Every model cookbook has the same sections: Support, Recipes, Settings that matter, Limits, Export and serve,
and Reference. "What ran" under Support says what was run on the released checkpoint and what is only computed.
The GPU counts are the ones the recipes are written for, B300s unless a page says otherwise. Use the Hopper
image for H100 or H200. An H100 has 80 GB and an H200 141 GB, against a B300's 288 GB, so a recipe may need
more GPUs or a shorter `max_length` there.

## Find a feature

Every link below shows a worked command that you can adapt to any other family with a
[matrix row](../supported-matrix.md#model-families) that allows the feature.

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

All training, inference and conversion commands run inside the training container. Start one the same
way as in [Installation → Start a container](../installation.md#5-start-a-container), but with two
changes.

First, set `HALO_SCRATCH` to the large volume that step calls `D`, and mount it at `/data` instead of
`-v "$D:$D"`. So use `-v "$HALO_SCRATCH":/data`, and set `HF_HOME=/data/hf`,
`HF_DATASETS_CACHE=/data/hf/datasets`, `TMPDIR=/data/tmp` and `HALO_DATA_ROOT=/data`. `/mnt` is not
always large, so check with `df -h` first. Second, add `--network host`, so the trainer can reach the
rollout servers. [Docker](../../agent-docs/infrastructure/docker.md#standard-training-launch) ↗
explains each of the flags.

Inside the container, `/data` is `$HALO_SCRATCH`, so if you run something that writes
`/data/checkpoints/<run>`, the output is at `$HALO_SCRATCH/checkpoints/<run>` on the host. A run saves
its model in step directories under `output_dir`, so the path to a checkpoint ends in
`checkpoint-<step>`.

The recipes override config fields with command line arguments, so you don't have to modify the YAML files
that Halo ships. You pass each one as a `--field=value` argument. If a field takes a list of items, you pass
them comma-separated, as in `--lora_target_modules=q_proj,v_proj`.

There are some fields that you can't set in this way, like `dataset` and `rewards`. For those, you'll have to
copy the YAML file and edit it.

When you do edit a YAML file, modify the line that's already there and don't add another one, because having
the same key twice in the YAML causes a parse error.

All of the layouts in these cookbooks pass Halo's startup checks for the number of GPUs given. The rule that
trips people up most often is EP on a single node with eight GPUs, which is covered in
[Parallelism](../parallelism.md#rules-that-save-you-a-wasted-run).

## Smoke-test a checkpoint

A gathered save (`save_sharded_ep: false`, the default) is a normal Hugging Face checkpoint. Each
cookbook tells you which model class to load it with, and the rest is the same for every model
family:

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

An adapter saved by a LoRA run is not a full checkpoint. You can either merge it into its base with
`halo run merge-peft-adapters` (a GPT-OSS expert adapter needs a BF16 base), or load it with
`PeftModel.from_pretrained(base, path)`. There are three cases where you should merge the adapter instead of
loading it ([PEFT](../../agent-docs/optimization/peft.md#checkpoint-saving) ↗):

- A directory that holds expert adapters, which PEFT refuses to load.
- A Nemotron-H adapter on `out_proj`, which PEFT also refuses to load.
- An adapter on Laguna's shared experts, or on Inkling 2's `weight_proj`. PEFT loads it without those
  tensors and only warns.

You can also use `AutoModelForCausalLM.from_pretrained` to load an adapter directory. It goes through
the same PEFT code. If a run has `merge_expert_lora_on_save: true`, it saves the merged checkpoint
instead.

## Serve from the host

The rollout and serving containers run on the host, not in the training container, and you start
them from the repo root. Give them GPUs that the trainer is not using. Run this setup once in each
host shell that will start a server:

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

Both servers mount `jinja-templates/` at `/jinja-templates`, which is the path you give for a chat template.
SGLang takes host paths for checkpoints (`$HALO_SCRATCH/checkpoints/<run>/checkpoint-<step>`).

The vLLM service also mounts `$HALO_SCRATCH` at its host path, but the trainer names a checkpoint by its
`/data` path. The served path must match the trainer's `model_name`, which defaults to its
`model_name_or_path`, because vLLM returns a 404 for requests to any other model name. So you need to add
`- ${HALO_SCRATCH}:/data:ro` under the `vllm-server` service's `volumes:` in `docker-compose.vllm.yml`, and
give vLLM the same `/data` paths the trainer uses.

The compose files already set `--moe-backend triton` and `--moe-runner-backend triton`, which is the MoE
backend that weight sync needs, so don't change it. If you are using `routing_replay: rollout` (experimental),
you also need to set `VLLM_ENABLE_R3=1` or `SGLANG_ENABLE_R3=1` where you run compose. The upstream
SGLang 0.5.22 image works for plain serving, but for weight sync you need to use the server images from this
repo. See [Rollout Servers](../rollout-servers.md) for parsers, ports and the other variables.

## Before a GRPO run

In these cookbooks, most GRPO recipes use async GRPO with environments, which runs episodes in Ray actors
against a rollout server. [Online GRPO](../training-methods/online-grpo.md) is different. It scores single
answers from one vLLM server, and it does not use Ray.

In both cases, the trainer pushes new weights to the server as it trains.

The vLLM commands in these cookbooks use `/data` paths, so you need to set up the mount from
[Serve from the host](#serve-from-the-host). Start the server from a host shell that you have set up as in
that section.

- **Split the GPUs.** The server and the trainer can't share a GPU. Use `CUDA_VISIBLE_DEVICES` to restrict the trainer to its GPUs, and give the server the remaining ones.
- **Match the NCCL transport.** The server and the trainer must use the same transport, otherwise the weight sync hangs on its first collective. If your host does not have an RDMA fabric, add `-e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e NCCL_SOCKET_IFNAME=^docker,veth` to the training container, to match the compose defaults. If you are on an EFA host, put both ends on the EFA overlay instead. Leaving the trainer on `Socket` sends every collective over TCP, which breaks DeepEP ([Servers on other nodes](../../agent-docs/infrastructure/rollout-servers.md#servers-on-other-nodes-efa) ↗).
- **Code-contests recipes.** The `dataset` is a placeholder under `your-org/`, so you need to build the problem pool first ([Building a pool](../../agent-docs/training-methods/async-grpo/environments/tasks/code-contests/datasets.md#building-a-pool) ↗). The `audit` reward term uses a judge to veto or price hacks and tool misuse ([Rewards](../training-methods/async-grpo-environments.md#rewards)). The judge calls OpenRouter using `OPENROUTER_API_KEY` from `.env`, and if the judge is down, nothing trains. You can remove this reward term to train without a judge.
- **Sandbox.** Code environments execute programs that the policy generates. The default `local` sandbox
  lets them read the container's environment, including `.env` secrets. Set `sandbox_backend` under
  `environment_kwargs` to `remote` (which also requires a server URL in `sandbox_url` or
  `HALO_SANDBOX_URL`) or to `bubblewrap` (which requires additional container privileges). See
  [Async GRPO with Environments](../training-methods/async-grpo-environments.md).

If your model family does not ship with a GRPO recipe, copy
`examples/grpo/environmental/environmental-grpo-template.yaml`, set `dataset`, `environment_type` and
`rewards` for your task, and pass the rest as overrides. Each cookbook has the exact commands for the
server and the trainer.
