# Writing a config

A run is one flat YAML file holding the HuggingFace `TrainingArguments` fields you're already
familiar with plus Halo's own. The
[Configuration Reference](../agent-docs/reference/configuration-reference.md) ↗ has the type and
default for every field; this page is about how the file works.

## Start from the nearest example

Don't write a config from scratch. `examples/` is organized by method, then by model family
(`examples/sft/qwen3/`, `examples/preference/qwen3_5/`), and the closest example is usually two
edits from what you want:

```bash
ls examples/sft/                          # families with an SFT recipe
cp examples/sft/qwen3/qwen3-4b-ultrachat.yaml my-run.yaml
```

Edit the copy, then launch it:

```bash
halo launch sft my-run.yaml -n 8
```

- The async GRPO recipes have an extra level for the rollout backend below the family
  (`examples/grpo/environmental/<family>/{vllm,sglang}/`).
- The annotated GRPO templates are at the top of their method folder.
- The `qwen3_5/` folder also has the Qwen3.6 configs, which ship under the Qwen3.5 model types.

When you copy a file, keep the comments. They explain the constraints of the family: why it uses
`sdpa` and not Flash Attention, `packing` and not `padding_free`, and which router-balancing mode
exports.

## The keys that matter

| Block | Keys |
| --- | --- |
| Model | `model_name_or_path`, `model_revision`, `attn_implementation`, `trust_remote_code`, `max_concurrent_loading` |
| Data | `dataset`, `dataset_ratio`, `test_size`, `max_length`, `packing`, `train_on_completions_only` |
| Training | `per_device_train_batch_size`, `gradient_accumulation_steps`, `learning_rate`, `num_train_epochs`, `lr_scheduler_type`, `gradient_checkpointing` |
| Precision and optimizer | `bf16`, `optim`, `bf16_optimizer`, `fp32_grad_reduce`, `fp32_non_ep_params` |
| Parallelism | `expert_parallel_size`, `context_parallel_size`, `tensor_parallel_size`, `expert_tensor_parallel_size`, `pipeline_parallel_size`, `pipeline_microbatches`, `ep_scope` |
| PEFT | `use_peft`, `lora_r`, `lora_alpha`, `lora_target_modules` |
| MTP head (SFT, [MTP heads](../agent-docs/optimization/mtp-heads.md) ↗) | `mtp_loss_weight`, `mtp_loss_type`, `mtp_train_scope`, `mtp_head_source`, `mtp_min_acceptance_gain` |
| Checkpoint and eval | `output_dir`, `save_strategy`, `save_steps`, `save_only_model`, `eval_strategy`, `eval_steps` |
| Logging | `report_to`, `project_name`, `run_name`, `logging_steps` |
| Online RL (both trainers) | `num_generations`, `rewards` |
| Online GRPO | `vllm_server_host`, `vllm_server_port` |
| Async GRPO with environments | `rollout_server_url`, `environment_type`, `rollout_actor_budget` |

A few notes on the keys that cause problems:

- **`attn_implementation`**: Most examples pin this, so if you copy an example, keep the pin. If you
  don't set it, SFT and self-distillation pick the backend for your GPU and model (FA4 on Blackwell
  and FA3 on Hopper). The scripts that pad batches (preference, reward, classification, teacher
  distillation and GRPO) also use the GPU pick on Blackwell, and default to SDPA on other GPUs.
  Embedding also uses the GPU pick if you have EP, ETP or TP. Without any of them, it only does so
  for a MoE that Halo has EP layers for, and only while `use_grouped_gemm` is on. Otherwise it uses
  the transformers default. You can find the per-family exceptions in the
  [Supported matrix](supported-matrix.md#attention-backends).
- **`model_revision`**: Set this to pin a commit from the Hub.
- **`lora_target_modules`**: A list of one or more module names, or a bare string which is either
  `all-linear` or a regex matched against the full module path. `[o_proj]` adapts every `o_proj`. If
  you need a regex, you must write it in the YAML, since the command line always provides a list.
- **`max_concurrent_loading`**: The maximum number of ranks per node that load weights at the same
  time. Set this to `1` if your host is short on CPU RAM.
- **`vllm_*` fields** parse on both online RL trainers, since they share TRL's GRPO config. The
  async rollout block is only for async GRPO: `rollout_server_url` fails to parse in an online GRPO
  config.
- **Sequence length.** `max_length` is the only sequence-length setting, and `null` means the model's context window.
  `max_prompt_length` and `max_completion_length` mean different things in each trainer
  ([Sequence length](../agent-docs/reference/configuration-reference.md#sequence-length-caps-vs-generation-budgets) ↗).
  Online, offline and async GRPO do not take a `max_length` key, so it fails to parse there.

## Overriding on the command line

Override fields at launch to sweep without copying files:

```bash
halo launch sft my-run.yaml -n 8 --learning_rate=1e-5 --max_length=32000
```

- Any flag that the launcher doesn't own is passed through to the trainer. That includes parallelism
  flags like `--expert_parallel_size=8`, so you can use the same config for multiple setups.
- The format of overrides is `--key=value`, including for booleans like
  `--gradient_checkpointing=true`.
- If a field is a plain list, you can give it a comma-separated value.
- If a field is a dict, a list of dicts or lists, or either a string or a list, it raises when you
  set it on the command line, so you need to set it in the YAML file. This applies to `dataset`,
  `rewards`, `gradient_checkpointing_kwargs`, and `report_to` (except `--report_to=none`).

## Defaults Halo changes

The parser applies four defaults that differ from the upstream defaults. They only apply if you
don't set the field in your YAML or on the command line:

- `bf16: true`. This also switches to the memory-saving `AdamWBF16` optimizer wherever `optim` is a
  stock AdamW, except under replicated DDP. Setting `fp16: true` turns this off. You can't set both.
- `use_liger_kernel: true`.
- `logging_nan_inf_filter: false`, because the upstream filter logs the running average in place of
  a NaN, which hides the step where the run diverged.
- `accelerator_config: {non_blocking: true}` when batches are pinned, so a batch can be copied to
  the GPU without waiting for the queued kernels.

The trainers also never take an optimizer step whose gradient norm is NaN or inf. Instead they skip it with a
warning and continue, but if this happens more than
[`max_consecutive_nonfinite_steps`](../agent-docs/reference/configuration-reference.md#commonscriptarguments) ↗
times in a row, or if the weights are already NaN, training is stopped.

`strftime` codes in `output_dir` expand at launch (`runs/sft-%m%d-%H%M`). No
other field expands them.

## What a launch refuses

Halo refuses to start training if you:

- Use a key it doesn't know about. The message names the key. This includes ecosystem spellings, for
  example TRL's `max_seq_length`, which is `max_length` in Halo.
- Write a YAML 1.1 boolean on a boolean field, like `packing: no` or `bf16: off`. YAML 1.2 reads
  these as truthy strings, which would do the opposite of what you wrote. Use `true` or `false`.
- Write a value that isn't an allowed choice for the field, like `advantage_method: banana`.
- Set `ddp_timeout` to something other than its default. The process group is started before the
  config is parsed, so its watchdog is `DIST_NCCL_TIMEOUT_MINUTES`
  ([Environment variables](environment-variables.md#when-to-set-the-others)).
- Write an invalid parallelism shape. This is rejected by `ParallelismConfig` after parsing and
  before any weights are loaded ([Parallelism](parallelism.md)).

## Batch size and memory

Batch size is per device, so the global batch is
`per_device_train_batch_size × gradient_accumulation_steps × data_parallel_size`. The same file will
train a different global batch on 1 GPU and on 8.

`gradient_checkpointing: true` adds 22 to 32% to step time on Halo's GPT-OSS 20B benchmark rows on 8 B300s, but it saves
activation memory
([Throughput Benchmarks](../agent-docs/optimization/throughput-benchmarks.md#maximizing-throughput-with-sequence-length-and-batch)
↗). It's usually the first thing to turn on if a run doesn't fit.

Each [training method](training-methods/README.md) page lists its own keys, and
[Environment variables](environment-variables.md) covers what the YAML does not.
