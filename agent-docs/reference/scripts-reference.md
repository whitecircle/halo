# Scripts Reference

Halo's scripts are listed here by category. For the config fields, see [Configuration](configuration-reference.md), and for the parallelism flags, see [ParallelismConfig](configuration-reference.md#parallelismconfig).

Every entry script supports `python <script> --help`, which prints its full list of flags, including the CLI overrides for any YAML field.

The `halo` CLI (`halo/cli.py`) runs these scripts by name. For `scripts/training/`, use `halo launch <method> <config>`. For every other subtree of `scripts/` except `benchmarks/`, use `halo run <tool>`. The harnesses in `benchmarks/`, including those for other frameworks, are run by their own launch scripts, each in its framework's image. Pass `--list` to either command to see what it can run.

`halo launch` picks the launcher from its flags, never from the config. `--accelerate <cfg>` selects `accelerate launch`, `--nproc/-n > 1` selects `torchrun`, and otherwise it runs plain `python`. So `halo launch sft <ep-config>.yaml` without `-n` runs single-process.

`--numa-binding <mode>` takes the same modes as torchrun and is placed on the `torchrun` line, before the script. An `accelerate launch` or `python` launch has no NUMA binding, so the flag is refused there.

`halo launch` is single-node and rejects torchrun's multi-node flags (`--nnodes`, `--node_rank`, `--master_addr`, `--rdzv_*`). So for multi-node, launch one `torchrun` per node directly ([Launch recipes](../parallelism/launch-recipes.md)). `halo launch` also refuses `--port` when it launches a single process.

`halo run` always runs a single `python` process. Every tool is single-process except `calibrate_lowp.py` and `score_teacher_targets.py`, which take multiple ranks when run directly under `torchrun`. The only flags `halo run` owns are `--list`, `--dry_run`, `--root` and `--halo-rollout-backend`, so it passes `-n`, `-p` and a tool's own `--port` through to the tool.

Both commands exec the script with `--root` first on `PYTHONPATH`, so if you run a second checkout of the repo, it uses its own `halo` and `scripts`. `halo launch` runs from `--root`, so relative paths in a config resolve there. `halo run` stays in the caller's working directory, and a tool's path flags are relative to that.

`--halo-rollout-backend` takes `modal`, `baseten` or `daytona` and sets `HALO_SANDBOX_BACKEND` for the launched process. `modal` also sets `HALO_SANDBOX_REPL=1`, so the Python REPL tools run on Modal too.

Run scripts from the repo root, with the repo root importable. The wheel only installs `halo` (`packages = ["halo"]`), and `python scripts/<subtree>/<tool>.py` puts the script's directory on `sys.path`, not the repo root. So every CLI that imports a `scripts.*` helper needs both `scripts` and `halo` importable.

Both training images set `PYTHONPATH=/workspace`, and the Makefile passes it into every container it starts. On the host, set `PYTHONPATH=.` from the repo root.

The logic of a tool lives in its driver in `halo/`, and the script parses its flags and calls that driver. Tests run the driver, and reach the script only through its parser or `main()`. Checkpoint tools have their drivers in `halo/checkpoint/tools/`, where the GLM-5 and Mistral 3/4 converters share `fp8_dequant.py`. The drivers of the dataset tools live in `halo/data/`. Those of the generation, scoring, low-precision calibration and environment tools live in `halo/entrypoints/`, and the code-contests test compaction is `halo/environments/tasks/coding/suite_compaction.py`.

A few scripts have their own logic in them. `create_whitecircle_policies.py` and `prepare_baxbench_prompts.py` define it in the script, and the two Gradio playgrounds are the apps themselves. A training script builds its run around the trainer, which is its driver. `trace_report.py` hands its traces to TraceLens's report generators. `benchmark_dsa_attention.py` has its own timing harness around the kernel it measures (`halo/models/attention/masked_matmul.py`). `nvlink_health.py` and the checks in `scripts/docs/` import no `halo` module, so they run on the bare host.

Importing `halo` sets the root logger to WARNING and adds a stdout handler if the root logger has none (`halo/log.py`). A script's own logging setup runs when the script runs, not when it is imported. In a tool, `main()` calls `configure_cli_logging`, and the three async CLIs do this through `run_async_cli`. A training script calls `configure_training_logging` when it parses its arguments, and so does `calibrate_lowp.py`. In `regrade_trajectories.py`, `benchmark_dsa_attention.py`, `create_whitecircle_policies.py` and the two Gradio apps, the root logger is left at WARNING.

The `scripts.*` flag helpers define the flags that several scripts share:

| Helper | Flags |
|---|---|
| `scripts/cli_arguments.py` | The shard cap, the Hub source block, `--dtype`, `--device_map`, `--task` (`convert_to_bf16.py` and `merge_peft_adapters.py`), `--base_revision` (`merge_peft_adapters.py` and `export_engine_adapter.py`) and `--trust_remote_code`, each taken by the `before_training/` and `after_training/` tools that need it. `calibrate_lowp.py`, `merge_pp_stages.py`, `s3.py`, `score_offline_grpo.py`, `create_whitecircle_policies.py` and `prepare_baxbench_prompts.py` take none of these, and `prepare_dataset.py` takes only `--trust_remote_code`. `before_training/deduplicate_dataset.py` takes the Hub source block (`--model_id` without `--revision`) and `--trust_remote_code`. The reward-model scorers `score.py` and `rejection_sample.py` take `--trust_remote_code` and the dtype flag, spelled `--rm_dtype`, while their device flag is their own `--rm_device`. The OpenAI-compatible endpoint block (`--base_url`, `--api_key`) is taken by every CLI that drives a served model (`openai_batched_generation.py`, the two reward-model scorers, `eval_env.py`, `eval_code_contests.py` and the two Gradio playgrounds). It comes with a required `--model` on all but the playgrounds (the chatbot declares its own optional `--model`, and the environment playground takes the name in its UI) |
| `scripts/inference/inference_arguments.py` | The generation block (`--max_workers`, `--temperature`, `--max_tokens`) and the prompt-row fields (`--id_field`, `--prompt_field`, `--local_system_prompt_field`, `--global_system_prompt`, `--follow_up_prompt_field`) are shared by the S3 generation CLI and the reward-model scorers. The S3 dataset block (`--dataset`, `--output_path`, `--subfolder`) and `--checkpoint_interval` belong to the S3 generation CLI. The Gradio server block (`--host`, `--port`, `--share`) belongs to the two playgrounds |
| `scripts/inference/reward_model/reward_model_arguments.py` | The reward-model scoring block, on top of the previous two |
| `scripts/environments/eval_arguments.py` | The env-eval dataset/endpoint/training-contract/sampling/trajectory flags; their readers, the output writer and `TrainingContract` (the `--training_config` YAML read with the training script's config classes) live in `halo/entrypoints/eval_contract.py` |

The runs of the generation CLIs live in `halo/entrypoints/`. `resumable_generation.py` has the S3 prompt dataset and its resume, the merged push, the refusal of an empty run, the batched generation run and `run_async_cli`. `reward_scoring.py` has the load of the reward model, the batched scorer and the `score.py` run, and `rejection_sampling.py` has the `rejection_sample.py` run. On a CUDA device, the reward-model load goes through `apply_family_patches`, like a training load does. On CPU it takes the backend as given. The load is refused when the backend drops the live sinks a GptOss checkpoint holds.

Flags with multiple words use underscores (`--base_url`), matching the names of the YAML fields that a training flag overrides. A training script also accepts the dashed spelling of an override ([CLI overrides](configuration-reference.md#cli-overrides)). A tool's on/off flag is negated with argparse's `--no-` prefix (`--no-trust_remote_code`), while a tool flag that is itself a negative keeps underscores (`trace_report.py --no_collective`). When you give a training script flags only, it also accepts transformers' `--no_<field>` for a field that defaults to true (`--no_gradient_checkpointing`). With a YAML, override the field as `--<field>=false`. The only short options besides argparse's `-h` are on `s3.py` (`-b`, `-s`, `-v`, `-q`, `-r`, `-n`, `-y`), `gradio_openai_chatbot.py` (`-m`) and `halo launch` (`-n`, `-a`, `-p`).

Each of these flags is spelled the same way across all the tools:

- `--output_dir` is an output directory and `--output_path` an output file.
- `--dataset`, `--split` and `--config` name a dataset source.
- `--model_id` is a model that may be a Hub repo.
- `--max_tokens` is a generation cap.
- `--max_workers` is a tool's concurrency, counted in requests, episodes, gradings or threads.

The model flag has two exceptions. The reward-model scorers use `--rm_model_id`, beside the served `--model`, and `prepare_dataset.py`, which has its config's fields as flags, uses `--model_name_or_path`. Only a few flags are spelled with dashes: `--environment-id` and `--dry-run` in `create_whitecircle_policies.py`, `--output-dir` and `--heldout-scenarios` in `prepare_baxbench_prompts.py`, and two of the `halo` CLI's own, `--numa-binding` (also spelled `--numa_binding`) and `--halo-rollout-backend`.

The checkpoint tools in `after_training/` and `before_training/` take one source and write to `--output_dir`. A local checkpoint directory is passed as `--input_dir`. Where the source may also be a Hub repo, the flag is `--model_id` (`patch_vocab.py`, `convert_deepseek_v4_bf16.py`, `convert_mistral4_bf16.py`, `convert_glm5_bf16.py`, `reset_sinks.py`). `reattach_vision_tower.py` takes both: `--input_dir` for the text-only export and `--model_id` for the multimodal base. A Hub `--model_id` is fetched without its vendor weight dumps (`original/`, `consolidated/`, `metal/`), which no tool reads or carries into its output.

Four tools take another kind of source, so their flags differ:

- `merge_models.py --models` takes N inputs.
- `merge_peft_adapters.py --adapter_dir` takes an adapter, not a checkpoint.
- `prepare_dataset.py --input`/`--output` take a dataset URI: `s3://`, `hf://` or a local path.
- `score_offline_grpo.py --input`/`--output` take JSONL files, beside the training YAML as its positional argument.

`merge_peft_adapters.py` and `convert_to_bf16.py` select the head with one `--task` (`add_task_arg`): `causal_lm`, `classification`, and `base` on the conversion alone, since an adapter has no bare-backbone task.

[Two launchers](../parallelism/data-parallelism.md#two-launchers) covers the choice of launcher.

## Training scripts

Every training entry script runs the shared skeleton in `halo/entrypoints/`, in this order:

1. `parse_script_args`: distributed init, the YAML/CLI parse, the `output_dir` expansion, the `run.log` tee and the `full_determinism` attention switch.
2. `init_training_script`: parallelism config, run setup and resume resolution; it returns the run's `ScriptContext`.
3. DP-shard-aware dataset loading and the modality verdict (`data_setup.py`).
4. The policy load and window pins (`model_setup.py`).
5. `configure_balancing_and_build_callbacks`.
6. `run_trainer`, which emits the canonical start log (mode, EP/CP/TP/ETP/PP/DP sizes and the attention backend the policy was built with) and reorders integration callbacks last so `moe/*` and efficiency keys reach W&B. Under pipeline parallelism, on a composite whose forward replaces media placeholder ids, `run_trainer` first refuses a train or eval row holding one ([Rejected combinations](../parallelism/pipeline-parallelism.md#rejected-combinations)).

`with_distributed_teardown(main)()` tears down the process group after a run that finished or stopped early.

[Trainer compatibility](trainer-architecture.md#trainer-compatibility) lists the parallelism axes that each trainer takes, and the launch commands are on each method's page.

| Script | Method |
|--------|--------|
| `scripts/training/sft.py` | [SFT](../training-methods/sft.md), text or VLM (auto-detected); `init_from_scratch` for [pre-training](../training-methods/pretraining.md) |
| `scripts/training/preference/dpo.py` | [DPO](../training-methods/preference/dpo.md), text or VLM; TRL `loss_type` variants |
| `scripts/training/preference/kto.py` | [KTO](../training-methods/preference/kto.md), text or VLM; unpaired binary feedback |
| `scripts/training/preference/smpo.py` | [SMPO](../training-methods/preference/smpo.md), text or VLM; reference-free |
| `scripts/training/reward/reward_model.py` | [Bradley-Terry reward model](../training-methods/reward-modeling.md) |
| `scripts/training/grpo/online.py` | [Online GRPO](../training-methods/grpo/online.md) scored by the config's reward terms; [online SDPG](../training-methods/distillation/online-sdpg.md) with `--use_sdpg=true` |
| `scripts/training/grpo/offline.py` | [Offline GRPO](../training-methods/grpo/offline.md) on pre-scored completions |
| `scripts/training/grpo/environmental.py` | [Async GRPO with Environments](../training-methods/async-grpo/README.md); `environment_type` picks the [environment](../training-methods/async-grpo/environments/README.md#registry) |
| `scripts/training/classification.py` | [Sequence classification](../training-methods/classification.md), multi-class or multi-label |
| `scripts/training/embedding.py` | [Embedding fine-tuning](../training-methods/embedding.md) with SBERT losses |
| `scripts/training/distillation/teacher_distill.py` | [Teacher distillation](../training-methods/distillation/teacher-distillation.md), off-policy, text or VLM |
| `scripts/training/distillation/self_distill.py` | [Self-distillation](../training-methods/distillation/self-distillation.md): offline privileged-context SDPG, text or VLM |

## Inference & generation scripts

| Script | Description |
|--------|-------------|
| `scripts/inference/generation/openai_batched_generation.py` | Sends batches of requests to an OpenAI-compatible API asynchronously. Every request is sent as plain text, so the script refuses rows that have a structured `response_format` (any `type` other than `text`) before it generates anything. The reward-model scripts do honor one |
| `scripts/inference/reward_model/rejection_sample.py` | Generates a rejection-sampled preference dataset (`--output_format preference`, the default) or an offline-GRPO one (`offline_grpo`). It samples hypotheses from any OpenAI-compatible endpoint and scores them with a local reward model. If the endpoint cut a hypothesis off at `--max_tokens`, it is dropped rather than scored as if it had finished, and a row that is left with fewer than two usable hypotheses is skipped. Both counts are in the run summary. Each generated turn is saved as `{role, content}` plus any non-null extras in the reply (an engine's `reasoning_content`). Null reply fields are dropped |
| `scripts/inference/reward_model/score.py` | Scores datasets using reward models. A response cut at `--max_tokens` is dropped and counted (`truncated=`) rather than scored as if it had finished. The scored turn is `{role, content}` plus the reply's non-null extras (an engine's `reasoning_content`) |
| `scripts/inference/playground/gradio_openai_chatbot.py` | Chatbot UI (Gradio + OpenAI API) |
| `scripts/inference/playground/gradio_environment_playground.py` | A Gradio playground for testing GRPO environments against a rollout server. Episodes run through the shared eval driver (`run_episode` in `halo/environments/rollouts/eval_runner.py`), so a turn the engine cut off at its token cap, or one the model ended on nothing, is recovered here as it is in training. `--base_url` prefills the rollout server base URL and `--api_key` stays server-side. `--host` binds loopback (`127.0.0.1`), so publishing the UI, and with it the spend of that key, takes an explicit `--host 0.0.0.0`. |
| `scripts/environments/inference/eval_code_contests.py` | Evaluate a served model on competitive programming, success@k per rating, difficulty or contest: [Code Contests → Evaluation](../training-methods/async-grpo/environments/tasks/code-contests/evaluation.md) |
| `scripts/environments/inference/eval_env.py` | Evaluate a served model on any other environment (`qa_search`, `exam_qa`, `swe`, `mcp`, …): [Evaluation](../training-methods/async-grpo/evaluation.md#running-an-evaluation) |
| `scripts/environments/inference/regrade_trajectories.py` | Re-grade saved `eval_code_contests.py` trajectories in one bounded process, apart from generation: [Re-grading](../training-methods/async-grpo/evaluation.md#re-grading-recorded-trajectories) |

In `openai_batched_generation.py`, `--dataset` and `--output_path` name S3 datasets. If you give a full
`s3://<bucket>/<key>` URI, it is used as given. If you give a bare key, `build_s3_uri` puts it under
`--subfolder` (default `datasets`, `None` to skip) in `HALO_S3_DEFAULT_BUCKET`, and it raises and names the
flag if that variable is not set. `--tools_field` (default `tools`) is the name of the row field that holds
the OpenAI-format tool definitions.

`score.py` and `rejection_sample.py` take `--dataset` as a local JSONL file and append to `--output_dir`.
`--follow_up_prompt_field` is the name of the field that holds the follow-up turns that are sent after the
first answer. `--correct_answer_field` is the name of the field that holds the ground truth that is passed to
the reward model.

The reward model is loaded from `--rm_model_id` with `--rm_attn_implementation` (default `sdpa`). Any
conversation longer than `--rm_max_seq_len` tokens (default `16000`) is dropped and counted.
`rejection_sample.py` generates `--n_hypos` hypotheses per prompt (default `5`, at least 2) and scores
`--rm_max_batch_size` per forward (default `8`).

`gradio_openai_chatbot.py --stop_token_ids` takes a comma-separated list that is passed to vLLM.

All three async CLIs (`openai_batched_generation.py`, `rejection_sample.py`, `score.py`) run under the same
SIGINT/SIGTERM handler, `run_async_cli`. On a signal they exit with `128 + signo`, the same convention the
shell uses for a signalled process. Because the exit is non-zero, a wrapper script or a command chained with
`&&` won't mistake a partial output dataset for a finished one.

Progress is stored, so you can re-run the command and it resumes. Generation stores its progress in a JSONL
file under `$HALO_DATA_ROOT/inference/resume` (`parallel_openai_requests`), and the two reward-model CLIs
resume from their own JSONL output. The generation store replays every reply the run returned, including
replies without content (a tool-call turn, or a reasoning model cut at `max_tokens` before its answer). Only a
failed request is left out and sent again.

Before either resume file is read, an unfinished last line, which is what a killed or out-of-space write
leaves, is cut from it (`truncate_unfinished_line`), so that row is run again. A zero-byte output resumes from
nothing.

When an append fails, `score.py` and `rejection_sample.py` stop with an error that names the file. This is not
counted as one dropped row, because if the disk is full or the mount is read-only, every later row fails too.

A run that produces no usable row raises (`reject_empty_results`) rather than writing an empty result.
Otherwise a dead endpoint or a wrong `--model` could republish the resumed rows as a finished job. The summary
line of each CLI shows its per-reason drop counts (first-response failures and degenerate skips).

Every endpoint that a served-model CLI talks to, including the playgrounds, is OpenAI-compatible (`--base_url`
/ `--api_key`). They all use the same client, `build_openai_client` in `halo/inference/openai_client.py`,
which applies Halo's retry policy.

`--base_url` defaults to `http://localhost:8000/v1`, and `--api_key` defaults to `VLLM_API_KEY`, then
`OPENAI_API_KEY`, then the `EMPTY` placeholder (`halo/inference/endpoints.py`). For Azure, point `--base_url`
at the OpenAI-compatible route of your deployment, like you would for any other endpoint.

```bash
python scripts/inference/generation/openai_batched_generation.py \
    --model my-model --dataset s3://your-bucket/datasets/prompts --output_path s3://your-bucket/datasets/responses

python scripts/inference/reward_model/score.py \
    --model my-model --dataset data/prompts.jsonl --rm_model_id path/to/reward-model
```

## Post-training scripts

| Script | Description |
|--------|-------------|
| `scripts/after_training/merge_peft_adapters.py` | Merges LoRA/PEFT adapters into the base model, which is loaded through the class the adapter's keys address. After a `text_only_model` run that is the text-only class. The merged checkpoint then keeps the text-only `model.*` keys its `*_text` config declares, and ships with the run's tokenizer and no processor files. A native EP expert-LoRA directory, and any adapter under `--streaming`, is folded shard by shard, without loading a model ([Streaming merge](../optimization/peft.md#streaming-merge)). The tool refuses a per-rank-sharded adapter or base. It also refuses an adapter whose keys name no module of the base, since PEFT would merge nothing there and the tool would write the bare base. It loads all the tensors that PEFT's key renames drop, but refuses an adapter holding a tensor that the PEFT wrap builds nothing for. An Inkling 2 adapter saved on Halo 1.3.0rc2 is refused by name, because its keys name the attention linears that sit inside projection modules since transformers 5.24 ([Inkling 2 → LoRA](../models/inkling2.md#lora)). The base path comes from `adapter_config.json`. If the base is on the Hub, it is read at the commit that file records or at `--base_revision` ([PEFT → Merging adapters](../optimization/peft.md#merging-adapters)). `--task classification` (with `--num_labels`, default 1, refused under any other task) merges a reward/classification head. `--dtype` (default `bfloat16`) is the load dtype. Without `--device_map`, the base loads in host RAM. The processing class is the adapter directory's if it saved a full processor, and otherwise the base's (a tokenizer-only save would leave an unloadable VLM). A text-only merge ships the run's tokenizer. If the base has fewer embedding rows than the adapter's tokenizer has ids, and the base's own tokenizer fits its rows, the base first grows to the adapter's tokenizer, as it did in the run. Added rows that the adapter does not hold are rebuilt, with a warning, as the mean of the checkpoint's rows, which is the frozen init the run gave them. An adapter on one half of a tied embedding pair is written untied ([PEFT → Tied embedding pairs](../optimization/peft.md#tied-embedding-pairs)). The training sidecars are re-applied (`apply_training_sidecars`). Norms stay at `--dtype`, except for the modules that a family pins through transformers' `_keep_in_fp32_modules_strict` (GPT-OSS's non-strict `_keep_in_fp32_modules` holds only under `--dtype float16`). `--fp32_norms` writes every normalization leaf in fp32 (`convert_to_bf16.py`'s layout) |
| `scripts/after_training/export_engine_adapter.py` | Writes a saved LoRA adapter (`--adapter_dir`, attention or attention + native expert) as the directory that a rollout engine loads by path (`--output_dir`, which must not exist). Adapter sync publishes the same directory for a live trainer, through the same `build_engine_adapter`. That function respells each module to the base checkpoint's name, writes native expert adapters in the engine's `w13_weight` / `w2_weight` layout, folds the LoRA scaling into B at bf16 and writes the `adapter_config.json` with `lora_alpha` equal to the rank. The base named in `adapter_config.json` is built on the meta device from its config, using the class that the adapter's keys address, so no weight is read. If it is a Hub base, it is read at the commit the adapter records or at `--base_revision`. `--rollout_backend` (default `vllm`) names the engine. The tool runs the same checks that a run under `rollout_adapter_sync` passes (`reject_unsyncable_config`, `engine_adapter_refusal`, `unservable_adapter_reasons`), and refuses what that engine cannot serve before any write, with the reason. This covers a family the engine takes no adapter sync for or serves no adapter of, expert adapters at another rank or scaling than the attention ones, any LoRA variant PEFT tags (DoRA among them), `lora_bias`, `modules_to_save`, per-module ranks or alphas, `target_parameters`, and a module that the engine does not serve or that the hub layout fuses or splits. A dense model under a MoE family's spelling (a `mistral3` over a dense `ministral3` or `mistral` tower) is refused for both engines, as no adapter sync into it has run (a full-weight sync takes the `ministral3` tower, [Dense mistral3 towers](../infrastructure/rollout-servers.md#dense-mistral3-towers)). Its remedy is a merge with `merge_peft_adapters.py`. The tool itself refuses an Inkling 2 adapter saved on Halo 1.3.0rc2, by name ([Inkling 2 → LoRA](../models/inkling2.md#lora)), an expert-only adapter, whole tensors saved beside the adapters (a grown vocabulary) and an existing `--output_dir`, the adapter directory included. It then refuses an adapted module if the base checkpoint stores no tensor under its hub name. For this it reads the base's index or safetensors headers, without downloading any weights. A base stored without safetensors, or a Hub base that this host cannot reach, skips that last check with a warning. A refusal lists every reason and ends with the path that remains. For expert adapters alone, that is an attention target beside them where the engine serves expert adapters for the base (Inkling 2 on vLLM). Otherwise it is the other `--rollout_backend` where its engine serves the adapter, and a merge (`merge_peft_adapters.py`, or `merge_expert_lora_on_save: true` for expert adapters that its streaming merge refuses). [Inkling 2 → Serving a saved adapter](../models/inkling2.md#serving-a-saved-adapter) has the serving recipe for Inkling 2 |
| `scripts/after_training/merge_models.py` | Merges checkpoints of the same architecture in weight space (linear / slerp / task_arithmetic / ties). It streams one tensor at a time across the inputs, loading each key from every model, merging it and writing it out, so peak host memory scales with the largest tensor, never the merged model ([Model Merging](model-merging.md#memory-and-output)) |
| `scripts/after_training/merge_ep_shards.py` | Merges EP sharded checkpoints into a single model. The tool writes each family's `ExpertLayout` through the same `to_hub_expert_tensors` that the gathered save uses, and re-interleaves GptOss gate/up. It does not cast anything, since the sharded writer already applied the save dtype. `--max_shard_size` caps the output shards (default `5GB`), and `--quiet` suppresses the progress output. A gathered or already-merged directory is declined, because the tool needs `ep_size` in the per-rank index metadata. The merged directory resumes exactly on the save's topology, since the tool carries over the resume state, every rank's optimizer shard and `optimizer_meta.pt` included. If that meta names a rank that has no shard, the tool refuses it. The per-rank files and the meta are hard-linked if `--output_dir` is on the input's filesystem, and copied with their mode if it is not ([Checkpoints](checkpoints.md#expert-parallelism-ep-eptp-epcp)). With `--delete_input_shards`, the per-rank weight shards are freed once the merged checkpoint is complete, and the input's resume state stays in place. Until then the disk holds both copies. The tool also refuses an input that has a PEFT adapter, or only its `adapter_config.json`, next to the shards, because the aux copy would carry the config but no adapter weights. [Checkpoints](checkpoints.md#expert-parallelism-ep-eptp-epcp) says which runs may save sharded |
| `scripts/after_training/merge_pp_stages.py` | Merges the per-node directories of a pipeline-parallel save (`--input_dir` one directory per node, `--output_dir`) into one `from_pretrained`-loadable checkpoint that resumes exactly on the save's topology. The inputs must carry one index naming stage parts and, where they carry them, one `optimizer_meta.pt` and one `global_step` in `trainer_state.json` (a weights-only save merges with no resume state). Each part the index names is copied from the first input holding it. Every input's optimizer shards and RNG states are hard-linked when `--output_dir` is on their filesystem and copied with their mode otherwise. A part or a rank's shard no input holds is refused ([Per-node export](../parallelism/pipeline-parallelism.md#per-node-export)) |
| `scripts/after_training/convert_to_bf16.py` | Converts model weights to BF16, with every normalization leaf (a torch norm base, or a class named `*Norm*`) forced back to fp32. Before it saves a full model, it re-applies the source's training sidecars (neutralized GptOss sinks, balancing tensors re-read from the source shards at their trained fp32). It carries `router_balancing_biases.pt` / `training_provenance.json` into the output for a full model and an adapter alike, so an adapter conversion still hands them to the later merge (`merge_peft_adapters.py`, the one merge tool). `--peft` rewrites every floating tensor of `adapter_model.safetensors` at bf16, except the selection bias of a `modules_to_save` router, without loading the base (a bf16 adapter keeps its weights bit for bit). It also carries over the other files in the adapter directory, so that the later merge can resolve the processing class from the same directory. `--task` (`causal_lm` by default, `classification`, `base`; the same flag as the merge's) picks the class that a full checkpoint, or an adapter under `--check_inference`, loads with. `--peft` refuses `--task base`, which no adapter is trained for, and `--device_map`, because it loads no model. Both are refused before any write. `--verify` asserts the stored dtypes read from the saved safetensors headers, weighted by parameter count, not tensor count. With `--peft`, the adapter file is verified the same way. A stored [MTP head](../optimization/mtp-heads.md#checkpoints) of a family with one is written back at bf16. Any other family's tail is dropped, with a warning. `--check_inference` is a separate diagnostic. It reloads the saved checkpoint and prints what it generates. If an adapter has no tokenizer, its base's is used, at the commit the adapter records, and if there is none at all, the check is skipped. It does not return a verdict. `--verify` is the check that raises. `--task base` refuses `--check_inference`, as there is no head to run |
| `scripts/after_training/quantize_to_lowp.py` | Quantizes a bf16/fp32 checkpoint to block-scaled mxfp8/mxfp4/nvfp4. It pairs with QAT (see [Mixed-Precision Training](../optimization/low-precision-moe-kernels.md)). `--format {mxfp8,mxfp4,nvfp4}` is required. Four more flags restate the training run's lowp scope under the names and defaults of `ParallelismConfig`, and you can copy a training config's values over verbatim. `--lowp_apply_dense_mlp` and `--lowp_apply_moe_experts` are both on by default. Use the `--no-` prefix to disable them. `--lowp_keep_first_blocks` and `--lowp_keep_last_blocks` are both `0` by default. If any of these four disagrees with the `lowp_training.json` that a low-precision run saved beside its weights, the script refuses the export before any write. A merge or a vocabulary patch drops that file. The training run's precision is restated with the training config's flag names, `--bf16` or `--no-bf16`. These flags set the compute dtype that the forward quantized the fp32 masters from. `--fp16` is refused, as it is in low-precision training. If neither flag is given, the script reads the precision from the checkpoint's `training_args.bin`, if the save wrote one. If it cannot be unpickled, the script refuses it. If the selected weights are stored in fp32 and there is no record of the precision, the script refuses that too ([precision](../optimization/low-precision-moe-kernels.md#qat--low-precision-inference)). The script builds the model from the checkpoint's config without weights to read the live name of each stored weight and the depth the model was trained at, so `--trust_remote_code` (on by default) applies to a remote-code family. The script quantizes the dense MLP projections (by live name) and the declared expert weights, including fused 3-D banks (`experts.gate_up_proj` / `down_proj`), that match `--include` and not `--exclude` (regexes). A 2-D `*.weight` matrix is blocked along its last axis, as the QAT forward does. A fused 3-D bank is blocked along the `fused_contraction_axis` its family spec declares. The script checks this against the layer's gate_up/down widths, and an unresolvable family raises. If the input is sharded, the script rebuilds the index and copies every non-weight file. It refuses a source that is already quantized, a weight stored narrower than the compute dtype and a scope that selects no block-divisible weight, all before the output exists. `--verify` reports the largest round-trip dequantization error, and fails if it is past the format's own error. The default output is not a checkpoint that `from_pretrained` can load. vLLM and SGLang refuse its `quant_method: block_scaled`. Plain transformers only warns, and random-initializes every quantized weight. `--export_format compressed-tensors` instead writes the layout and `quantization_config` that vLLM's compressed-tensors method loads. It refuses gateless experts, and it refuses fused 3-D expert banks, which you un-fuse first where the family stores one tensor per expert ([Serving the export with vLLM](../optimization/low-precision-moe-kernels.md#serving-the-export-with-vllm)). `--dequantized` writes a plain checkpoint instead, for `calibrate_lowp.py` to score. Each quantized weight is read back at the source's dtype under its own name, with no manifest, so the checkpoint holds the weights that the export serves. `--calibration <dir>`, a directory that `calibrate_lowp.py` wrote, gives an nvfp4 compressed-tensors export each quantized module's static `input_global_scale`, and declares its activations quantized (W4A4). A pass over another format, scope or module set is refused before any write ([Exporting the scales](../optimization/low-precision-moe-kernels.md#exporting-the-scales)). `--rounding gptq --gptq_calibration <dir>` writes mxfp4 or nvfp4 weights from the codes that a GPTQ pass of `calibrate_lowp.py` rounded, instead of rounding the weights to nearest. An expert that the pass saw too few tokens for and a stored MTP head are still rounded to nearest. Two kinds of codes are refused before any write: nvfp4 codes of either half of a gate and up pair outside compressed-tensors, and codes of another format, scope, compute dtype or module set ([GPTQ rounding](../optimization/low-precision-moe-kernels.md#gptq-rounding)) |
| `scripts/after_training/calibrate_lowp.py` | Runs `calibration_rows` rows through a checkpoint, forward only, and writes what nvfp4's quantized GEMMs received to `output_dir`. The rows are drawn from the tokenized train split under `calibration_seed` (see [CalibrationArguments](configuration-reference.md#calibrationarguments) for the fields). `lowp_calibration.json` holds the rows and their fingerprint, the `lowp_*` scope, the layout and `eval_loss`. Under `lowp_precision: fp4`, `lowp_calibration.safetensors` holds, for each quantized input, its abs-max, its token count and its static `input_global_scale`. An EP layer's projection has one value per expert. `quantize_to_lowp.py --calibration` writes the scales into a W4A4 export (see [Calibrating nvfp4 input scales](../optimization/low-precision-moe-kernels.md#calibrating-nvfp4-input-scales)). The positional argument is an SFT config, loaded the same way `sft.py` loads it. The tool calls that script's `build_trainer` and runs the trainer's evaluation loop, so it takes the training scripts' flags and none of the tool helpers. More than one rank is launched with `torchrun --nproc_per_node=<N>` directly, since `halo run` starts a single process. Under `lowp_precision: bf16`, the tool scores, and `calibration_baseline` names an earlier pass over the same rows to record the loss increase against. With `calibration_gptq_format` (bf16 only), it also takes each in-scope weight's Hessian from that forward and writes GPTQ's codes for `quantize_to_lowp.py --rounding gptq`. Each rank writes the codes of the weights it holds, under `lowp_gptq/` and the manifest's `gptq` section. `calibration_gptq_min_tokens` leaves rarer experts to nearest, and `calibration_gptq_budget_gib` refuses a rank whose Hessians would not fit. The GPTQ part refuses an expert held by several ranks, `moe_backend: mok`, `mtp_loss_weight`, nodes without a shared filesystem and a family stored only as fused expert banks. [Calibrating nvfp4 input scales](../optimization/low-precision-moe-kernels.md#calibrating-nvfp4-input-scales) lists what the pass refuses, before and after the load, and [GPTQ rounding](../optimization/low-precision-moe-kernels.md#gptq-rounding) lists what the GPTQ part adds. |
| `scripts/after_training/reset_sinks.py` | Resets the attention sink tokens in `--model_id` (a local checkpoint directory or a Hub repo id). `--dry_run` prints every sink tensor without writing anything. `--output_dir` is required for a write unless you pass `--in_place`. The two are mutually exclusive, and `--in_place` only takes a local directory. A `--dry_run` only reads, so it needs neither. The script works shard by shard and loads no model code (there is no `--trust_remote_code`). Only the shards that hold a sink are rewritten, with one resident at a time. The rest are hard-linked (or copied) across, so the output has the same shard layout and index as the source. Every rewritten shard is first staged as a sibling and verified at its dtype min. Only after all of them have been verified are the shards renamed over their targets, so a write that kept live sinks raises and leaves the target untouched. If a rename fails, the error names the verified shards that are still to be placed. `--revision` pins a Hub source. If a GPT-OSS checkpoint has no key named like a sink, the script raises rather than copying it through, while a family without sinks is copied through unchanged. The script does not write a `training_provenance.json`. The source's record is carried over verbatim, so a checkpoint whose sinks it just neutralized can still claim `live` to the merge tools that trust that record. Only `save_peft_adapters` writes the file |
| `scripts/after_training/unfuse_moe_experts.py` | Unfuses the contiguous fused-GLU MoE experts (`experts.gate_up_proj [E,2I,H]`/`down_proj`) of the checkpoint in `--input_dir` and writes them to `--output_dir` in the per-expert layout that the checkpoint's own family declares (`MoEFamilySpec.expert_layout.per_expert_keys`). `--max_shard_size` caps the output shards (default `5GB`). For GLM-4 MoE Lite, Laguna, Qwen3 MoE, Qwen3-Next, Qwen3.5-3.6, Qwen3.8-Flash-Next, Bailing-Ling, Cohere2 MoE and GLM-5 Next it writes `experts.{i}.{gate,up,down}_proj.weight`, which is what vLLM's `glm4_moe_lite` loader expects. For LFM-2 and DeepSeek-V4 it writes `experts.{i}.w{1,3,2}.weight`. For Qwen3.5/3.6 and Qwen3.8-Flash-Next, the spelling it writes is the one transformers' converter fuses on load, not the one the Hub uses: the language-model experts of their Hub checkpoints are stored fused, and only Qwen3.5's MTP layer is stored per expert. The tool refuses a `model_type` whose family spec declares no `per_expert_keys`, and lists the convertible ones in the error. Weights are unchanged, and a checkpoint with no fused expert keys is copied through |
| `scripts/after_training/reattach_vision_tower.py` | Rebuilds the multimodal wrapper layout from a `text_only_model` export. `--input_dir` is the export, and `--model_id` is the multimodal base, either a hub id or a local directory. The trained text weights are re-prefixed to `model.language_model.*`, or to the family's declared `text_only_layout`. The base's untrained vision tower and MTP tail are streamed back in, except that a head the export trained replaces the base's. The composite config is regrafted with the trained text config. Both pinned engines serve a Qwen3.5/3.6 text-only export as-is, and vLLM a Qwen3.8-Flash-Next one. SGLang only registers Flash-Next's multimodal class, so for SGLang that export needs this tool first ([Qwen3.8-Flash-Next](../models/qwen4_exp.md#checkpoints-and-serving)). For Qwen4-35B-A3B, both engines serve only the composite, so its export needs this tool for either one ([Qwen4](../models/qwen4_exp.md#environment-grpo-on-vllm)). The tool restores the vision tower, the base's untrained MTP head and the processor files. It warns with the number of tensors in the head, since a stale head lowers acceptance. It refuses a wrapper-layout input, and an export whose keys are not the text-only layout its config declares (text keys that are already under `model.language_model.*`, or a module the base's text tower lacks). It also refuses an export that doesn't provide a tensor for a text-tower or head weight whose base copy it supersedes, since that weight would be randomly initialized. Both key sets are planned onto the composite's weights, so expert banks that are stored in another layout pass. A tied head passes only if every config level ties it. A base of a different size in the same family is refused too, which is detected off the tensor headers, but a grown vocabulary passes. |

```bash
python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir /models/sft-llama-lora --output_dir /models/sft-llama-merged

python scripts/after_training/merge_ep_shards.py \
    --input_dir /models/ep-checkpoint --output_dir /models/merged-model
```

### Input guards

Each tool here refuses to process an input that it cannot express, so that it never writes a wrong result
that looks plausible:

- **Per-rank EP-sharded input** (`metadata.format` is `ep_sharded`) is rejected by every one of them except
  `merge_ep_shards.py`, which is there to merge that format. Merge the checkpoint first, or re-save it
  gathered.

    A save like this reuses the regular index filename, but each expert tensor is only the partial slice
    of one rank, and it is stored under a `.shard_N` key. Any tool that loads with `from_pretrained` would
    see the real expert keys as missing, transformers would initialize them randomly with only a warning,
    and the tool would save that over the source.

    The index is not needed to make this refusal. Looking at only the headers also catches a directory
    that has shards with `.shard_N` keys but no index, which is what you get if a save is interrupted
    before it writes the index. The bf16 converters in `scripts/before_training/` refuse this the same
    way, since they also accept a local directory.

- **In-place conversion** (`--output_dir` equal to any input directory) is rejected by every tool that streams
  from its source while writing, because the write deletes the weight files it does not overwrite and so
  destroys the source in the middle of the read. A refused conversion creates no output directory.

    The tools with this guard are `merge_ep_shards.py`, `merge_pp_stages.py` (on every node directory),
    `unfuse_moe_experts.py`, `quantize_to_lowp.py`, `merge_models.py`, `merge_peft_adapters.py`,
    `convert_to_bf16.py`, `reattach_vision_tower.py` (on both of its sources), `convert_deepseek_v4_bf16.py`,
    `convert_mistral4_bf16.py`, `convert_glm5_bf16.py`, `export_block_fp8.py` and `patch_vocab.py`. In place,
    the last one would overwrite the source's shards, which cannot be undone, and then its post-save sweep
    would delete every source shard that the save did not rewrite.

    `prepare_dataset.py` is not one of them. Its `--output` is guarded by `--overwrite`, not by this refusal.
    It bakes into a staging sibling of its `--output`, or into a directory under `HF_DATASETS_CACHE` for S3 or
    the Hub, and swaps that in once the bake is done.

    `reset_sinks.py` is the one exception. Rewriting in place is safe with it, because it stages and verifies
    every shard it rewrites before any of them replaces its target. You have to ask for it explicitly with
    `--in_place`, though, and an `--output_dir` that points at the input is refused, as with the rest.

    It is an error to write with neither flag, so the tool never silently overwrites the only copy. A
    `--dry_run` only reads. A run into a fresh directory sweeps leftovers, like the others.

- **Remote code.** The `--trust_remote_code` flag is the same in every checkpoint tool that loads the
  modeling, config or tokenizer code from the checkpoint itself. It is defined once, by
  `add_trust_remote_code_arg` in `scripts/cli_arguments.py`. The tools are `merge_peft_adapters.py`,
  `merge_models.py`, `convert_to_bf16.py`, `export_engine_adapter.py`, `reattach_vision_tower.py`,
  `patch_vocab.py`, `prepare_dataset.py`, `convert_deepseek_v4_bf16.py`, `deduplicate_dataset.py` and the
  reward-model scoring CLIs (`score.py` and `rejection_sample.py`, via
  `scripts/inference/reward_model/reward_model_arguments.py`).

    **The default follows the input source.** For local checkpoint and merge inputs, the default is on, since
    the operator already produced that artifact and the remote-code families in the roster (Bailing/Ling,
    Laguna) cannot be loaded without the flag. This applies to `--input_dir` and to `merge_models.py`'s
    `--models`, `--base_model` and `--tokenizer_source`, which are all local directories and refuse a Hub id.

    For inputs that may be a Hub repo, the default is off, since pointing a tool at a freshly downloaded
    third-party repo must not be enough to execute the repo's own code. This applies to the `--model_id` of
    `patch_vocab.py`, `convert_deepseek_v4_bf16.py`, `reattach_vision_tower.py` and `deduplicate_dataset.py`,
    the scorers' `--rm_model_id` and `prepare_dataset.py`'s `--model_name_or_path`.

    For an adapter, the default follows the base model it names in `base_model_name_or_path`. That is on for a
    local directory and off for a Hub id. So if your adapter is on a Hub base from a remote-code family, you
    need to pass `--trust_remote_code`. This applies to the `--adapter_dir` of `merge_peft_adapters.py` and
    `export_engine_adapter.py`, and to `convert_to_bf16.py --peft`. You can override every default with
    `--trust_remote_code` or `--no-trust_remote_code`.

    Remote code is never enabled by `merge_ep_shards.py`, `merge_pp_stages.py` (which copies files),
    `unfuse_moe_experts.py`, `quantize_to_lowp.py`, `reset_sinks.py`, `convert_mistral4_bf16.py` and
    `convert_glm5_bf16.py`, so they do not have such a flag. They stream safetensors and rewrite `config.json`
    as JSON, so no checkpoint code is ever imported. `export_block_fp8.py` also streams safetensors, and reads
    the config with remote code off.

- **Uninitialized buffers.** If a tool hands the model it loaded to a forward (reward scoring, the
  dedup embeddings, `convert_to_bf16.py --check_inference`), it calls `finalize_loaded_model` after
  placing the model, because transformers 5 re-materializes non-persistent buffers as uninitialized
  memory ([buffers](../models/adding-a-model.md)).

    The load-only conversion tools do not call it. `state_dict` does not include these buffers, so an
    unrepaired one does not affect a number or end up in the written checkpoint.
    `tests/cpu/model_loading/test_load_finalization.py` pins each new tool loader, whether it is in a
    script or in its `halo/` driver, into one of the two groups.

- **Shard cap and Hub source.** Two more flags are defined once each, next to `add_trust_remote_code_arg`.
  Every tool that re-shards its safetensors output gets `--max_shard_size` (default
  `DEFAULT_MAX_SHARD_SIZE`, `5GB`) from `add_max_shard_size_arg`. `quantize_to_lowp.py` and
  `reset_sinks.py` take no cap because they keep the input's shard layout, and `merge_pp_stages.py` takes
  none because it copies the stage parts whole.

    `add_hub_source_args` adds `--model_id` and the `--revision` pin to every tool whose source may be a Hub
    repo. `patch_vocab.py` and `deduplicate_dataset.py` are an exception. They take `--model_id` but not
    `--revision`, because they don't pass a revision on. If they did accept a pin and ignored it, they would
    silently convert whatever is on the default branch of the Hub repo that day. If you need to pin such a
    source, download it first and point `--model_id` at the directory.

- **Wrong model family.** `unfuse_moe_experts.py` reads the family from the checkpoint's `model_type`
  and uses the projection names that family declares (LFM-2 uses `w1`/`w3`/`w2`, not GLM-4's
  `gate_proj`/`up_proj`/`down_proj`). If a family's checkpoint is not per-expert at all, the script
  refuses to run on it, because it would have to guess the three names.

    It also refuses a fused `gate_up_proj` whose layout is not the contiguous `[E, 2I, H]` one, i.e. an
    interleaved or unrecognized layout. The sharded-input refusal and the already-per-expert copy-through both
    come before these two checks, so those cases keep their own diagnosis.

- **`merge_models.py` inputs.** Before any output exists, the tool refuses asymmetric key sets (except for a Hub base's keys that the shipped model never reads), a key stored at different shapes and a quantized input or base. At the same point it also refuses a `--tokenizer_source` that is not a local directory or that has no `config.json`, and one that comes without a tokenizer unless you pass `--allow_missing_tokenizer` ([Model Merging](model-merging.md#memory-and-output)).

- **Quantized inputs.** The tools that build a model (`convert_to_bf16.py`, `merge_peft_adapters.py`, `patch_vocab.py`, the reward scorers, `deduplicate_dataset.py`) all go through `from_pretrained_verified`. It refuses a quantized checkpoint that no route decodes, before it reads a weight ([Checkpoints → Quantized checkpoints](checkpoints.md#quantized-checkpoints)).

## Preparation scripts

| Script | Description |
|--------|-------------|
| `scripts/before_training/prepare_dataset.py` | Pre-processes SFT or raw-text datasets: tokenizes, packs and shards them. `--mode chat` (the default) applies the chat template. `--mode text` tokenizes `--text_field` directly and appends EOS to each document, which is the (continued) pre-training path. The output holds `train` and `test`. If the input has no `test` split, its `validation` split is baked as `test`. Any other input split is left out, with a warning. A `--conversation_field` / `--text_field` / `--tools_field` / `--reasoning_effort_field` / `--images_field` that the run reads but a baked split does not carry is refused before tokenization |
| `scripts/before_training/score_teacher_targets.py` | Scores a teacher-distillation YAML's text or image rows with its `teacher_model` once and writes the cached sampled targets into `output_dir`. More than one rank launches under `torchrun` directly ([Cached teacher targets](../training-methods/distillation/teacher-distillation.md#cached-teacher-targets)) |
| `scripts/before_training/score_offline_grpo.py` | Writes the `rewards` of an offline-GRPO JSONL, using a training YAML's `rewards` list and the online arm's reward functions. A completion that a term left unscored is dropped and counted ([White Circle → Offline GRPO](../training-methods/grpo/rewards/whitecircle.md#offline-grpo)) |
| `scripts/before_training/create_whitecircle_policies.py` | Creates the policy sets of a JSON file in a White Circle environment, selects them with the `halo-grpo` condition, and prints the matching `rewards:` block. Policies judge only the assistant output, including tool calls, because the scorer marks tool calls as assistant output. If a policy of the same name is active in `prod` mode and matches the file's rules and that targeting, it is reused. If it is active, selected only by `halo-grpo`, and matches the file's rules but differs in targeting or mode, it is updated in place, keeping its id. If it is selected only by `halo-grpo` and its rules changed or it is inactive, it is deleted and recreated with a new id, which breaks any running job using the old id, so copy the printed block again. Any other differing policy of the same name stops the run before a write. Policies the file no longer names are detached and kept. `--dry-run` prints the condition action, affected environments, and policies to reuse, update, replace, create or drop ([White Circle](../training-methods/grpo/rewards/whitecircle.md)) |
| `scripts/before_training/prepare_baxbench_prompts.py` | Writes BaxBench's single-file backend tasks as GRPO prompts into `--output-dir`, as `train.jsonl` and `heldout.jsonl`. The split is by scenario, so the held-out apps are ones training never saw. `--heldout-scenarios` is how many to hold out (default 8 of 28), and `--seed` is the seed of the split (default 0) |
| `scripts/before_training/s3.py` | CLI over the S3 transport. `push`, `download`, `list`, `exists` and `delete` take a folder, either at a bare key under `--bucket` (default `HALO_S3_DEFAULT_BUCKET`) or at a full `s3://bucket/key` URI. `delete` removes one object, and `--recursive/-r` is opt-in for a whole prefix. `push` and `download` refuse an existing destination unless you pass `--overwrite`. See [S3 Utilities](../data/s3-utilities.md) |
| `scripts/before_training/deduplicate_dataset.py` | FAISS-based semantic deduplication. It keys on `--text_field` alone, so two rows with the same text collapse to one no matter how they differ elsewhere, including an images column. Deduplicate a VLM dataset before pairing its images, or on a field that carries the difference. `--dataset` accepts a Hub dataset id, an `s3://` URI, a local data file or a `save_to_disk` directory, read at `--config`/`--split` like the eval CLIs' (`load_dataset_split`). `--output_path` is a local path. |
| `scripts/before_training/patch_vocab.py` | Adds `--patterns` (a JSON list, inline or in a file) to the vocabulary of `--model_id`, resizes its embeddings, with the new rows filled with the mean of the existing ones, and writes the result into a fresh `--output_dir`. It only supports growth. A pattern that is already one token is skipped, and a DeepSeek-V4 whose tokens outgrow the embedding is refused, as its `gate.tid2eid` has no row for them. `--chat_template` sets the tokenizer's template. `--reset_sinks` resets the attention sinks to their minimum before the save, and refuses a family with no sinks. A stored [MTP head](../optimization/mtp-heads.md#checkpoints) of a family with one is written back, with GLM-4's trunk copies taken off the grown embeddings. Any other family's tail is dropped, with a warning. A source with no tokenizer file is refused |
| `scripts/before_training/convert_deepseek_v4_bf16.py` | Dequantizes the DeepSeek-V4 release (`--model_id`, default `deepseek-ai/DeepSeek-V4-Flash`, with fine-grained FP8 dense weights and FP4-packed experts) to bf16 parameters for training, keeping the routers' selection bias in fp32 ([Checkpoint conversion](../models/deepseek-v4.md#checkpoint-conversion)). The whole model is materialized in host RAM. A source that stores no fp8 tensor is refused, and `--max_shard_size` (default `5GB`) sizes the output shards |
| `scripts/before_training/convert_mistral4_bf16.py` | Dequantizes a public FP8 Mistral 3 or Mistral Small 4 checkpoint to bf16. It streams the model shard by shard, so it does not hold the full model in RAM. A source that stores no fp8 tensor is refused. `--max_shard_size` caps the size of the output shards (default `5GB`, see [Mistral4](../models/mistral4.md)). An EP run of Mistral Small 4 reads the FP8 release directly and does not need a converted copy |
| `scripts/before_training/export_block_fp8.py` | Writes the block-FP8 checkpoint that a rollout server boots from for `rollout_weight_precision: fp8_block`: `--input_dir` (bf16) → `--output_dir` (`--max_shard_size`, default `5GB`). Attention and MLP projections (experts split per expert) become float8_e4m3fn + fp32 `weight_scale_inv` per 128x128 block with the quantizer the weight push uses; every other linear stays bf16 and is listed by exact path in `quantization_config.modules_to_not_convert`. Refuses an unvalidated family or an already quantized source ([FP8 rollouts](../infrastructure/rollout-servers.md#fp8-rollouts)) |
| `scripts/before_training/convert_glm5_bf16.py` | Dequantizes the fp8 block-quantized GLM-5.3-Flash release to bf16 (block-wise `weight * scale_inv`, unquantized tensors keep their stored dtype), streaming shard-by-shard. `--model_id` (default `zai-org/GLM-5.3-Flash`) may be a Hub repo. `--max_shard_size` (default `5GB`) caps the output shards. See [GLM-5 Next](../models/glm5-next.md) |
| `scripts/environments/preparation/compact_code_tests.py` | Reduces a bulky test corpus to one capped row per problem for `prepare_code_dataset.py --tests_table`. It takes `--source hardtests` (base64-zlib-pickled suites) or `codeforces_generated` (open-r1's one-row-per-test parquet), reads the shards in `--input_dir` and writes parquet parts (`key`/`tests`/`checker`) to `--output_dir`, one per source shard. Each part is stamped with the caps that built it. A part with the same caps is kept, so an interrupted run resumes, and other caps rebuild it. Each problem keeps at most `--max_tests` 40 tests, each within `--max_test_bytes` 262144 bytes, of which `--max_large_tests` 2 may reach `--max_large_bytes` 4000000. The source order is preserved. `--num_proc` is the number of shard workers (default: Halo's dataset-processing default). The final log line counts the undecodable and emptied suites |
| `scripts/environments/preparation/prepare_code_dataset.py` | Prepares a competitive-programming dataset (`--adapter codeforces`/`deepcoder`/`hardtests`) for the coding RL env. The script composes the prompts and packs in the tests, checker and time limit. `--tests_table <dir>` joins a compacted suite onto the rows by problem id, and exits if the table matches no row of any split. `--exclude_keys <file>` drops the problem ids it lists (a trailing `*` excludes a prefix). To carve a deterministic `test` split out of a source that ships only `train`, pass `--holdout_per_band N`. This takes N rows per rating band plus N below the first band. To push the `full` config plus one per rating band over the shared `test` split, pass `--push_bands`. To push a single config, pass `--config_name`. Both require `--push_to_hub`, and they are mutually exclusive. By default (`--verify_checkers`, turned off with `--no-verify_checkers`), the script runs each special judge in a `SandboxExecutor` and drops a problem whose judge rejects its own reference output or accepts garbage on the first test. `--min_rating`/`--max_rating` also drop unrated problems, and a source whose staged rows have no `rating` column (`deepcoder`) refuses them. A problem whose only tests are the examples in its statement is dropped and counted per split, unless you pass `--include_examples_only`. An adapter that marks no such problem refuses that flag. `--num_proc` defaults to Halo's own dataset-processing default. A `--push_to_hub` repo is created private unless you pass `--no-private`. See [Code Contests](../training-methods/async-grpo/environments/tasks/code-contests/datasets.md) |

```bash
python scripts/before_training/prepare_dataset.py \
    --input "s3://bucket/raw/dataset" --output "s3://bucket/preprocessed/dataset" \
    --model_name_or_path "Qwen/Qwen3-8B" --max_length 8192 --test_size 0.01 --num_shards 64 \
    --pack_sequences --assistant_message_template $'<|im_start|>assistant\n'

python scripts/before_training/patch_vocab.py \
    --model_id Zyphra/ZAYA1-8B --output_dir <large-volume>/models/ZAYA1-8B-patched \
    --patterns '["<tool_call>", "<tool_result>"]'
# GptOss sink reset: --reset_sinks
# remote-code family (Bailing/Ling, Laguna): add --trust_remote_code — a Hub source is opt-in here
```

`patch_vocab.py` only ever grows the embedding and never shrinks it. It reuses existing padding rows for added tokens.

Models like GPT-OSS come with a vocabulary that is padded past `len(tokenizer)`. Shrinking it would drop the high special tokens (harmony `<|return|>`/EOS, etc.), and that would break generation. So a patched checkpoint serves like its base, except for a GPT-OSS checkpoint patched with `--reset_sinks`, because the pretrained model degenerates when served sinks-off ([GPT-OSS](../models/gpt-oss.md#serving-for-grpo-vllm)).

The added tokens start out at the mean embedding, so they do not mean anything until you train them.

`deduplicate_dataset.py` embeds `--text_field` with `--model_id` (default `sentence-transformers/all-MiniLM-L6-v2`), capped at `--model_max_length` tokens. It runs `--batch_size` rows per forward pass on `--device`. With `--load_embeddings <file.npy>` it loads the embeddings from that file instead and scales each nonzero row to unit length. `--save_embeddings [PATH]` keeps the embeddings it computed (default `<output_path>.embeddings.npy`) and is refused together with `--load_embeddings`.

A row is dropped if its cosine similarity to an earlier row in the same search block is above
`--similarity_threshold` (default `0.95`). The search makes `--dedup_steps` (default `3`) passes over the
rows, reshuffling them each time, in blocks of `--dedup_batch_size` (default `100000`) rows. It uses
`--max_workers` OpenMP threads (default: the CPUs the process may use).

Text that comes after `--model_max_length` (default `512`) is dropped before embedding, so two rows that
differ only after that point compare as duplicates. The run warns with the number of rows it cut, and on a
slow tokenizer that number includes rows of exactly the cap. The cap does not follow the model, so if you use
a `--model_id` with a longer context, set `--model_max_length` to match. If you set the cap past a learned
position table (512 positions in the default model), the run fails at the first row that is longer than the
table. A rotary model runs past its trained length without an error.

Rows in different blocks are never compared, so a given duplicate pair is compared with probability about
`1 - (1 - batch/N)^steps`, where `N` is the number of rows, and the run logs this. At the default settings,
that is about 27% of the pairs in a million rows.

`--sample_size N` runs on a seeded sample, `--keep_fields` whitelists the columns in the output,
`--output_format` selects the writer (default `jsonl`) and `--dry_run` writes nothing. The output is written
next to `--output_path` and then renamed into place, so a run that is killed leaves no truncated file.

## Profiling & benchmarks

| Script | Description |
|--------|-------------|
| `scripts/profiling/trace_report.py` | Generates TraceLens analysis workbooks from torch.profiler traces: a per-rank perf report and a multi-rank NCCL collective/skew report (see [Debugging](debugging.md#1b-tracelens--automated-trace-analysis)). Trace sets are independent, so if one capture cannot be reported, the others still get their workbooks, but any failure exits non-zero. `--keep_going` accepts a partial run |
| `scripts/profiling/py_spy_diag.py` | Attaches py-spy to a running job. Takes a subcommand: `dump` (instantaneous all-rank stack dump, hang triage) or `record` (per-rank CPU flame graphs over `--duration` seconds). Both default to this node's torchrun ranks, attach to every one at once, and exit 1 naming each pid they could not attach to; `--pid` (repeatable) targets others |
| `scripts/profiling/nvlink_health.py` | Torch-free NVLink preflight from `nvidia-smi` that checks per-link hard errors, FEC correction depth, and active bandwidth. Exits non-zero if it finds no links, if a link has hard errors, is down (inactive, or no speed reported), or if a GPU has fewer active links than its peers. An unwired link that nvidia-smi lists counts as down, so this is for fully wired NVLink nodes. Correctable FEC churn, the benign `Xid 145` source, passes. Links with corrections reaching the deepest FEC bins or a high correction rate are marked marginal, but still pass. `--per_link` prints every link, `--json` the raw report (see [Debugging](debugging.md)). |
| `scripts/profiling/benchmark_dsa_attention.py` | Runs GLM-5.3-Flash DSA attention on one GPU. It compares stock SDPA (on the backend it selects, and pinned to mem-efficient) against the masked matmul kernel on the same bf16 inputs. It reports fwd and bwd ms, peak memory, and the relative error of each output and gradient against an fp32 reference on neither kernel. Arguments: `--seq`, `--heads` (64), `--head_dim` (256), `--mask` (a saved boolean `[1, 1, T, T]`, which sets the length; without it a synthetic pool-shaped mask is used), `--iters` (5), `--seed`, `--out` (append JSON records) |
| `scripts/profiling/weight_sync_transport.py` | Weight-sync transport preflight against a live rollout server (driver `halo/weight_sync/transport_check.py`): forms the group with Halo's own client, pushes one parameter of the served checkpoint unchanged and names the transport NCCL formed on. `--server_url` (required), `--backend vllm\|sglang`, `--group_port` (`0` = ephemeral), `--group_host` (auto), `--device` (`cuda:0`), `--param` (the input embedding), `--model_id` / `--revision` (the checkpoint the server loaded; default the id it advertises), `--rounds` (3), `--connection_timeout` (120 s), `--expect efa\|ib\|socket\|p2p\|shm` (exit 1 on a mismatch or an altered served model), `--json`. Procedure and transport legend: [Rollout Servers](../infrastructure/rollout-servers.md#servers-on-other-nodes-efa) |

Throughput benchmarks live under `tests/gpu/profiling/`, grouped by what they measure:

| Group | Scripts |
|---|---|
| Trainer × parallelism throughput | `benchmark_sft_dense`, `benchmark_sft_ep` and `benchmark_smpo_ep`. Each takes `--model` from the shared roster (`tests/common/models.py`) and its parallel layout as flags (`--ep`, `--cp`, `--tp`, ...), so you need no new script for a per-model or per-layout number |
| Kernel / mechanism A/B | `benchmark_attention_implementations` (FA4/FA2, and FA3 on request, vs flex/sdpa/eager, fwd + bwd), `benchmark_gemma4_attention` (Gemma 4 attention backends per layer type), `benchmark_grouped_mm` (loop vs `grouped_mm`), `benchmark_hyper_connection` (upstream's hyper-connection and mix vs the [kernels](../optimization/hyper-connection-kernels.md), no model), `benchmark_gated_residual` (upstream's Qwen3.8-Flash-Next gated residual and block injection vs the [kernels](../optimization/hyper-connection-kernels.md#flash-next-gated-residual), no model), `benchmark_lowp_kernels` (one GEMM per low-precision arm against bf16, at expert widths against `F.grouped_mm` and at dense and large square shapes against a plain matmul, no model), `benchmark_moe_block` (the Gemma 4 26B-A4B routed-expert block: transformers eager / `grouped_mm` vs Halo's grouped path), `benchmark_torch_compile` (Liger × compile 2×2 on EP), `benchmark_collators` (standard vs packing vs padding-free), `bench_ep_buffer_backends` (DeepEP V1 Buffer vs V2 ElasticBuffer), `bench_ep_arena_headroom` (V2 dispatch + combine at an exact vs a headroomed arena), `benchmark_head_logprobs` (the chunked log-prob head on one GPU: scoring, forward+backward, peak memory) |
| Stock-TRL reference | `benchmark_trl_baseline` (same `EfficiencyCallback` metrics), `benchmark_convergence` (loss curves, same seed + data order) |
| No trainer: the measurements behind [GPU Training Theory](gpu-training-theory.md#reproduce-the-numbers) | `benchmark_roofline` measures GEMM peaks (sustained by default, or from a cool start with `--cooldown 1.0 --repeat_seconds 0.01`), `M` sweeps with the kernel and launch grid at each point, the multiple-of-8 forms, the launch floor, the fusion of `silu(a) * b`, two streams, a Triton GEMM and elementwise kernels placed on the roofline. `--sections` chooses the sections to run, and `--sustain` runs one workload steadily so that power can be read beside it. `benchmark_memory_hierarchy` measures HBM bandwidth by access pattern and buffer size, load latency per level, pinned and pageable host copies, and, with `--sections peer_copy` and a second GPU visible, a one-way copy between two GPUs. `benchmark_attention_scaling` runs a naive chain, SDPA and the installed FlashAttention builds by sequence length, recording time and peak memory. `benchmark_loss_head` compares logits plus cross-entropy against Liger's fused linear cross-entropy at a real head shape. `benchmark_training_step` measures one step of a real dense causal LM by phase: activations with gradient checkpointing off and on, full against LoRA against two layers, padded against packed rows. `benchmark_matmul_precision` measures bf16 accumulation error, and square-GEMM error at each matmul precision, against fp64. `benchmark_first_call` times the first call against the second for cuBLAS, a Triton kernel, `torch.compile` and FA4. `benchmark_collectives` runs under `torchrun` and measures NCCL collectives by message size: seconds per call and bus bandwidth. Its `--wait_probe` instead holds every rank but the last inside one all-reduce. Each benchmark writes its records to the JSON file `--output` names |

`run_baseline_benchmarks.sh` in the same directory runs the rows `make bench` holds to `tests/baselines/bench/`
([Golden performance baselines](../contributing/README.md#golden-performance-baselines)).

```bash
make bench BAND=1
torchrun --nproc_per_node=8 tests/gpu/profiling/benchmark_smpo_ep.py --ep 8 --cp 2
```

## Docs scripts

| Script | Description |
|--------|-------------|
| `scripts/docs/check_links.py` | The docs link gate (`scripts/docs/check_links.sh`, `make docs`). It checks that every relative link, heading anchor and code reference in the markdown files or directories you pass (default: `agent-docs`, `human-docs`, `skills` and the root markdown) resolves, that no heading has a `{#id}` attribute and that no page under `agent-docs/` or `human-docs/` contains a raw HTML tag. If something fails, it exits 1 and names each failure |
| `scripts/docs/figure_manifest.sh` | The stale-figure gate. `write` (run by `make diagrams`) records the SHA-256 of every figure under `agent-docs/assets/`, and of what it is rendered from, in `agent-docs/assets/figures.sha256`. `check` (run by `make docs` and the docs workflow) exits 1, naming each file changed since, or a page never rendered |

## Related pages

- [Checkpoints & Resume](checkpoints.md)
- [SFT Dataset Pre-Processing](../data/dataset-preparation.md) is the guide to `prepare_dataset.py`.
- [Configuration Reference](configuration-reference.md) lists the YAML options of the training scripts.
