# The `halo` CLI

The image ships a `halo` command with two verbs:

- `halo launch` starts a training method.
- `halo run` starts any other tool: checkpoint post-processing, data prep,
  inference, diagnostics.

Each maps a name to a script under `scripts/` and runs it with the right launcher, but you can also
run the scripts directly with `python` or `torchrun`. To launch the same commands from the host
without writing `docker run` flags by hand, or from Python, see [`whitehalo`](whitehalo.md), which
does not depend on `torch`.

## `halo launch`

```bash
halo launch <method> <config.yaml> [launcher flags] [field overrides]
```

| Flag | Short | Meaning |
| --- | --- | --- |
| `--nproc N` | `-n` | number of processes (GPUs); `N > 1` launches with `torchrun` |
| `--accelerate <yaml>` | `-a` | launch with `accelerate launch` and this config (plain FSDP), such as `launcher-configs/accelerate/fsdp2_gradop_config.yaml` |
| `--port P` | `-p` | rendezvous port for a multi-process launch; set it when two jobs share a host |
| `--numa-binding <mode>` | | `torchrun`'s NUMA binding: `node`, `socket`, `exclusive` or `core-complex` (`node` runs each rank on its GPU's NUMA node); `torchrun` launches only, refused with `--accelerate` or one process ([NUMA binding](../agent-docs/optimization/throughput-benchmarks.md#numa-binding) ↗) |
| `--halo-rollout-backend <name>` | | run the RL environments' code execution on a hosted sandbox (`modal`, `baseten`, `daytona`). With `baseten` and `daytona` the Python REPL tools still run on the training host, in the environment's process, unless `HALO_SANDBOX_REPL=1` is set ([Modal](../agent-docs/training-methods/async-grpo/environments/sandbox.md#modal) ↗, [Baseten](../agent-docs/training-methods/async-grpo/environments/sandbox.md#baseten-sandboxes) ↗, [Daytona](../agent-docs/training-methods/async-grpo/environments/sandbox.md#daytona-sandboxes) ↗) |
| `--list` | | print every method and its script |
| `--dry_run` | | print the command instead of running it |
| `--root <dir>` | | repository root (defaults to the checkout the CLI lives in); the script imports `halo` and `scripts` from it |

The CLI picks the launcher:

- one process: plain `python`
- `--nproc` above 1: `torchrun` (required for EP, CP, TP, ETP and PP)
- `--accelerate`: `accelerate launch`

Any other flags after the config are passed to the trainer as is, so you can add config overrides
there:

```bash
halo launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml
halo launch sft examples/sft/qwen3/qwen3-4b-ultrachat.yaml -n 8
halo launch sft examples/sft/gptoss/gptoss-20b-multinode-ep.yaml -n 8 \
    --expert_parallel_size=8 --use_grouped_gemm=true --learning_rate=1e-5
```

A method name is the path of the script relative to `scripts/training/`, with underscores replaced
by hyphens, and it follows the same grouping as `examples/`: `sft`, `classification`,
`preference/smpo`, `grpo/offline`, `grpo/online`, `grpo/environmental` (async GRPO with
environments), `reward/reward-model`, `distillation/self-distill`. If the file stem is unique across
the methods, you can use that on its own (`smpo`, `dpo`, `reward-model`).

The config path can be absolute, relative to the repo root, or relative to your current directory.
The run is executed from the repo root, so any relative paths in the config, like `output_dir`, are
relative to the repo root.

The CLI is only for single-node runs, and it rejects the torchrun flags for multi-node. For a
multi-node job, run one `torchrun` per node ([Clusters and multi-node](clusters.md)).

## `halo run`

```bash
halo run <tool> [launcher flags] [tool flags]
```

`halo run` runs the tool as a single process from your current directory. It takes `--list`,
`--dry_run`, `--root` and `--halo-rollout-backend`, and passes every other flag through to the tool,
including a Gradio app's own `--port`. All tools are single-process except `calibrate_lowp.py` and
`score_teacher_targets.py`, which take multiple ranks under `torchrun` directly.

If a tool flag has the same name as a launcher flag (`--help`, `--dry_run`, `--root`, `--list`,
`--halo-rollout-backend`), put `--` before the tool flag. `halo run <tool> -- --help` prints the tool's
help, not the launcher's.

`halo run --list` prints the catalog:

| Tool | Purpose |
| --- | --- |
| `merge-ep-shards` / `merge-pp-stages` | merge a per-rank EP save or the per-node directories of a pipeline-parallel save into one loadable checkpoint; see [Checkpoints](checkpoints.md) |
| `merge-peft-adapters` / `merge-models` | fold an adapter into its base, or merge several checkpoints in weight space |
| `convert-to-bf16` / `quantize-to-lowp` / `unfuse-moe-experts` / `reset-sinks` / `reattach-vision-tower` | checkpoint post-processing: bf16 export, low-precision export, per-expert layout, GPT-OSS sink reset, the vision tower back on a text-only export |
| `calibrate-lowp` | run fixed rows of an SFT config's dataset through a checkpoint and record the loss, and under `lowp_precision: fp4` the static input scales an engine serving nvfp4 with 4-bit activations loads (`quantize-to-lowp --calibration` writes them into a compressed-tensors nvfp4 export); see [Calibrating nvfp4 input scales](../agent-docs/optimization/low-precision-moe-kernels.md#calibrating-nvfp4-input-scales) ↗ |
| `score-teacher-targets` | score a teacher-distillation config's text or image rows with its teacher once and write the sampled targets the run then trains from; see [Cached teacher targets](../agent-docs/training-methods/distillation/teacher-distillation.md#cached-teacher-targets) ↗ |
| `patch-vocab` | add tokens to a model's vocabulary before training |
| `export-block-fp8` | write the block-FP8 checkpoint a rollout server boots from under `rollout_weight_precision: fp8_block`; see [Rollout Servers](rollout-servers.md) |
| `export-engine-adapter` | write a saved LoRA adapter as the directory a rollout server loads by path; see [Checkpoints](checkpoints.md) |
| `convert-glm5-bf16` / `convert-mistral4-bf16` / `convert-deepseek-v4-bf16` | convert that family's low-precision Hub release to bf16, required before training it (Mistral 4 under expert parallelism with `ep_lazy_loading: true` and no pipeline parallelism loads its release as published) |
| `prepare-dataset` / `s3` | tokenize SFT or pretraining data offline, optionally packed and sharded; move datasets to and from S3 |
| `compact-code-tests` / `prepare-code-dataset` | build a code-contests pool: cap the test corpus, then build prompts, pack tests and checker, and publish rating bands |
| `deduplicate-dataset` | deduplicate generated or collected data |
| `score-offline-grpo` / `create-whitecircle-policies` / `prepare-baxbench-prompts` | write an offline-GRPO dataset's `rewards` with a training YAML's reward terms; create a policy file's sets in a White Circle environment and print the matching `rewards:` block; write BaxBench's backend tasks as GRPO prompts; see the [White Circle cookbook](cookbooks/halo-whitecircle-cookbook.md) |
| `openai-batched-generation` | batched generation against a vLLM or OpenAI-compatible endpoint |
| `inference/reward-model/score` | generate one response per prompt against an endpoint and score it with a reward model |
| `inference/reward-model/rejection-sample` | generate N responses per prompt, score them, and keep the best and worst as preference pairs or offline GRPO data |
| `eval-env` / `eval-code-contests` / `regrade-trajectories` | evaluate a model on an RL environment through an OpenAI-compatible endpoint; re-grade recorded code-contest trajectories |
| `gradio-openai-chatbot` / `gradio-environment-playground` | chat with a served model, or play an environment against it, in the browser |
| `nvlink-health` / `py-spy-diag` / `trace-report` | preflight and debugging; see [Troubleshooting](troubleshooting.md) |
| `benchmark-dsa-attention` | time GLM-5 Next's DSA attention kernel against SDPA on one GPU |
| `weight-sync-transport` | check which transport the trainer-to-rollout-server weight sync uses |
| `check-links` | check every link, anchor and code reference in the docs |

```bash
halo run merge-ep-shards --input_dir <ep-checkpoint-dir> --output_dir <merged-dir>
halo run quantize-to-lowp --input_dir <bf16-model-dir> --output_dir <nvfp4-out-dir> --format nvfp4
halo run quantize-to-lowp --input_dir <bf16-model-dir> --output_dir <vllm-out-dir> --format mxfp4 --export_format compressed-tensors
```

By default, `quantize-to-lowp` writes Halo's own `block_scaled` manifest. Use
`--export_format compressed-tensors` to write the layout vLLM loads.

See [Writing a config](configuration.md) for the config file, and the
[Scripts reference](../agent-docs/reference/scripts-reference.md) ↗ for every script and flag.
