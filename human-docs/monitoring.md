# Monitoring

## Console and log file

The logging rank (global rank 0, or the first rank on each node for per-node disks) copies its
console output, including tqdm and NCCL messages, to `<output_dir>/log/run.log`. Output from other
ranks is not included. For a detached run this file is your console:

```bash
tail -f checkpoints/sft-qwen3-4b-ultrachat/log/run.log
```

The startup banner shows the parallelism mode and EP/CP/TP/ETP/PP/DP sizes, the attention backend
the model was built with, and a breakdown of parameters. Use it to confirm the run is configured as
expected.

## Weights & Biases and ClearML

Tracking uses the standard HuggingFace integration:

```yaml
report_to: wandb          # or clearml, tensorboard, none
project_name: my-project  # the W&B or ClearML project
run_name: qwen3-sft-lr1e5 # optional; defaults to <method>-<mode>-<output dir name>
```

You can set the credentials in your `.env` file: `WANDB_API_KEY` for W&B and the usual
`clearml.conf` or `CLEARML_API_*` setup for ClearML. Halo doesn't load `.env` itself, so you need to
pass it to the container with `--env-file .env`. Halo sets `WANDB_PROJECT` and `CLEARML_PROJECT`
based on `project_name`, and `CLEARML_TASK` based on the run name, so you don't need to set them
yourself.

When you resume a run, it creates a new run on W&B. If you want to continue the same curves, export
`WANDB_RUN_ID=<id>` and `WANDB_RESUME=allow` before relaunching.

## What gets logged

The base trainer logs its loss, learning rate and grad norm every `logging_steps` (most examples use
`1`). Halo adds these metric groups:

| Config field | Adds |
| --- | --- |
| `enable_efficiency_metrics` | step time, tokens/s per GPU and cluster-wide, allocated and peak GPU memory |
| `report_mfu_diagnostics` | model FLOPs utilization (MFU) and achieved TFLOPS; needs `enable_efficiency_metrics`. MoE runs also get the S-MFU variants, since plain MFU misreads sparse models ([MFU](../agent-docs/reference/gpu-training-theory.md#mfu) ↗) |
| `enable_moe_metrics` | expert load balance averaged over MoE layers (`moe/load_max`, `moe/load_cv`, `moe/dead_frac`, …); under `bias_update` or `bias_update_transient` the balancing callback logs the `moe/*` keys instead |
| `generate_eval_examples` (SFT, DPO, SMPO, offline GRPO) | a table of sample generations at each evaluation; skipped under TP, CP and PP |
| `save_completions` (online and async GRPO) | each logged step's rollouts as parquet under `<output_dir>/completions/`, and a W&B `completions` table when `report_to` includes `wandb` |
| `log_completions` (online and async GRPO) | also prints the per-sample table to the console |

Each field's default is in the
[Configuration Reference](../agent-docs/reference/configuration-reference.md) ↗.

## RL health

For async GRPO with environments, keep an eye on `sampling/logratio_mean` in a dashboard panel. If
it drifts steadily negative, there are two possibilities:

- The weight sync to the rollout server is broken.
- A KL-free run is drifting. This is the case if `advantage/net_token_mass` stays negative and
  `entropy` climbs after it. The
  [early stop](../agent-docs/training-methods/async-grpo/monitoring.md#early-stop) ↗ guards against
  this. `balance_token_mass` cancels the net push, which has a small measured effect on entropy.

Online GRPO logs TRL's unsigned gap `sampling/sampling_logp_difference/mean`
instead, with the importance-sampling correction on.
[Callbacks](../agent-docs/training-methods/callbacks.md) ↗ lists every callback
and metric.

## Profiling

Set `enable_torch_profiler: true` to find out where the time goes. This captures a Chrome trace on
rank 0 with the EP phases (dispatch, expert compute and combine) labeled. Use
`profiler_ranks: "all"` to capture every rank. You can then run `halo run trace-report` to get a
breakdown of compute, communication and idle time.

[Debugging](../agent-docs/reference/debugging.md) ↗ covers hangs, memory snapshots
and the rest of the toolbox.
