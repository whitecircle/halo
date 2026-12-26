# Quickstart

This page takes you from a running container to a finished run. If you don't
have a container yet, start with [Installation](installation.md).

## 1. Pick a recipe

The configs below are good first runs, but check the hardware column before you launch. The
`examples/` directory has a config for each method and model family.

| Recipe | Config | Hardware |
| --- | --- | --- |
| Qwen3 LoRA SFT | `examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml` | 1 GPU (25.4 GiB peak; a 24 GB card needs the batch-1 override in the config header) |
| Qwen3 QLoRA SFT | `examples/sft/qwen3/qwen3-4b-ultrachat-qlora.yaml` | 1 GPU (7.9 GiB peak; fits 24 GB) |
| Qwen3 full SFT | `examples/sft/qwen3/qwen3-4b-ultrachat.yaml` | 1–8 GPUs |
| GPT-OSS EP SFT | `examples/sft/gptoss/gptoss-20b-multinode-ep.yaml` | 2 × 8 GPUs as written (MoE, expert parallel) |
| SMPO | `examples/preference/qwen3_5/smpo-qwen3.5-9b-tulu3-prefmix.yaml` | 8 GPUs |
| DPO | `examples/preference/qwen3_5/dpo-qwen3.5-9b-tulu3-prefmix.yaml` | 8 GPUs |
| Offline GRPO | `examples/grpo/offline/qwen3_5/offline-grpo-qwen3.6-35b-a3b-gsm8k.yaml` | 8 GPUs |
| Online GRPO (RLVR) | `examples/grpo/online/qwen3/online-grpo-qwen3-4b-smoke.yaml` | trainer + vLLM server |
| Async GRPO with environments | `examples/grpo/environmental/environmental-grpo-template.yaml` | trainer + vLLM + Ray |

If you pick an offline GRPO or async GRPO config, point its `dataset` at your own data first. It
ships with a placeholder.

If you're not sure which method to use, [Choosing a method](choosing-a-method.md) helps you find the
right trainer for your data. Each [training method](training-methods/README.md) page lists its data
format and keys.

The online RL recipes also require a separate [rollout server](rollout-servers.md), but you can
start with SFT and set it up later.

## 2. Launch it

Inside the container:

```bash
# 1 GPU (LoRA). Without -n the run uses one GPU, however many the container sees.
halo launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml

# 8 GPUs, full fine-tune
halo launch sft examples/sft/qwen3/qwen3-4b-ultrachat.yaml -n 8

# 8 GPUs, MoE with expert parallelism
halo launch sft examples/sft/qwen3_5/qwen3.5-35b-a3b-ultrachat-ep.yaml -n 8
```

If you want to change a field without editing the file, add it after the path to the config, for
example `--learning_rate=1e-5 --max_length=32000`.

A few container fields, such as `dataset` and `rewards`, can only be set in the YAML. See
[The `halo` CLI](cli.md) and [Writing a config](configuration.md) for more details. You can also see
all the methods with `halo launch --list`.

All three of the recipes above set `report_to: wandb`. If you don't have a `WANDB_API_KEY` in your
`.env`, add `--report_to=none` to the command. If you want to test one of these quickly with
`--max_steps`, also add `--eval_strategy=no`, or else your run ends by doing a pass over the whole
eval split.

If you plan to run this for a long time, detach the container. Change `-it` to `-d --name myrun` in
the `docker run` command, and pass `bash -lc "halo launch ..."` as the command.

## 3. Watch it

The run copies rank 0's console output to `<output_dir>/log/run.log`. For the
full fine-tune above:

```bash
tail -f checkpoints/sft-qwen3-4b-ultrachat/log/run.log
```

Most examples set `report_to: wandb`. If you have `WANDB_API_KEY` in your `.env`, your run shows up
in Weights & Biases with loss and learning rate. Most MoE runs also report `moe/*` expert-load keys,
and throughput metrics are opt-in ([what gets logged](monitoring.md#what-gets-logged)).

## 4. Use the result

Checkpoints are saved to `output_dir` as standard HuggingFace models, so you can load them with
`from_pretrained` or upload a checkpoint directory to the Hub without its training state
([Uploading to the HuggingFace Hub](checkpoints.md#uploading-to-the-huggingface-hub)). Most families
can be served on vLLM directly, but a few need a conversion first or have no serving path.

A few kinds of run need one more step:

- A LoRA run saves an adapter. Load it with `PeftModel.from_pretrained`, or merge
  it into the base.
- The opt-in sharded EP save (`save_sharded_ep: true`) needs
  `halo run merge-ep-shards` first.
- A pipeline-parallel run on per-node storage needs `halo run merge-pp-stages`
  first.

[Checkpoints](checkpoints.md) covers saving, resuming, export and serving.
