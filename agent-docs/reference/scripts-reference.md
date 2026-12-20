# Scripts Reference

Catalog of Halo's scripts by category. For config fields see [Configuration](configuration-reference.md); for parallelism flags see [ParallelismConfig](configuration-reference.md#parallelismconfig).

Every entry script answers `python <script> --help` with its full flag list, including the CLI overrides for any YAML field.

The `halo` CLI (`halo/cli.py`) runs them by name: `halo launch <method> <config>` for `scripts/training/`, `halo run <tool>` for every other `scripts/` subtree except `benchmarks/`, whose harnesses (Halo's and other frameworks') are run by their own launch scripts, each in its framework's image (`--list` on either enumerates them). `halo launch` follows its flags, never the config: `accelerate launch` with `--accelerate <cfg>`, `torchrun` when `--nproc/-n > 1`, plain `python` otherwise, so `halo launch sft <ep-config>.yaml` without `-n` runs single-process. `--numa-binding <mode>` (torchrun's modes) goes on the `torchrun` line ahead of the script and is refused for an `accelerate launch` or `python` launch, which have no NUMA binding. `halo run` always runs one `python` process (every tool is single-process but `calibrate_lowp.py`, which takes more than one rank under `torchrun` directly) and owns only `--list`, `--dry_run`, `--root` and `--halo-rollout-backend`, so `-n`, `-p` and a tool's own `--port` reach the tool. Both exec the script with `--root` first on `PYTHONPATH`, so a second checkout runs on its own `halo` and `scripts`. `halo launch` runs from `--root`, so a config's relative paths resolve there, while `halo run` keeps the caller's working directory for a tool's path flags. `halo launch` is single-node: torchrun's multi-node flags (`--nnodes`, `--node_rank`, `--master_addr`, `--rdzv_*`) are refused, so launch one `torchrun` per node directly ([Launch recipes](../parallelism/launch-recipes.md)), and its `--port` is refused on a single-process launch. `--halo-rollout-backend` takes `modal`, `baseten` or `daytona` and sets `HALO_SANDBOX_BACKEND` for the launched process; `modal` also sets `HALO_SANDBOX_REPL=1`, so the Python REPL tools run there too.

Run scripts from the repo root with the repo root importable. The wheel installs `halo` only (`packages = ["halo"]`), and `python scripts/<subtree>/<tool>.py` puts the *script's* directory on `sys.path`, not the repo root. So every CLI that imports a `scripts.*` helper needs `scripts` importable as well as `halo`.

Both training images set `PYTHONPATH=/workspace` and the Makefile passes it into every container it starts. A host run needs `PYTHONPATH=.` from the repo root.

A tool script parses its flags and calls its driver in `halo/`, which holds the logic; the tests exercise the driver and reach a script only through its parser or `main()`. The checkpoint tools' drivers are in `halo/checkpoint/tools/` (`fp8_dequant.py` serves both the GLM-5 and the Mistral 3/4 converters), the dataset tools' in `halo/data/`, the generation, scoring and environment tools' in `halo/entrypoints/`, and the code-contests test compaction is `halo/environments/tasks/coding/suite_compaction.py`.

Six kinds of script keep their logic. A training script assembles its run around the trainer, its driver. The two Gradio playgrounds are the app. `nvlink_health.py` and the `scripts/docs/` checks import no `halo` module, so they run on the bare host. `trace_report.py` hands its traces to TraceLens's report generators. `benchmark_dsa_attention.py` holds its own timing harness around the kernel it measures (`halo/models/attention/masked_matmul.py`). `create_whitecircle_policies.py` and `prepare_baxbench_prompts.py` define their logic in the script.

Importing `halo` sets the root logger to WARNING and adds a stdout handler when the root has none (`halo/log.py`). A script's own logging setup runs when the script runs, not at import: a tool's `main()` calls `configure_cli_logging`, the three async CLIs through `run_async_cli`, and a training script calls `configure_training_logging` as it parses its arguments; `regrade_trajectories.py` and the two Gradio apps leave the WARNING root.

The `scripts.*` flag helpers are the shared flag surfaces:

| Helper | Flags |
|---|---|
| `scripts/cli_arguments.py` | The shard cap, the Hub source block, `--dtype`, `--device_map`, `--task` (`convert_to_bf16.py` and `merge_peft_adapters.py`), `--base_revision` (`merge_peft_adapters.py` and `export_engine_adapter.py`) and `--trust_remote_code`, each taken by the `before_training/` and `after_training/` tools that need it (`calibrate_lowp.py`, `merge_pp_stages.py`, `s3.py`, `score_offline_grpo.py`, `create_whitecircle_policies.py` and `prepare_baxbench_prompts.py` take none, `prepare_dataset.py` only `--trust_remote_code`); `--trust_remote_code` and the dtype flag, spelled `--rm_dtype`, by the reward-model scorers `score.py` and `rejection_sample.py` (their device flag is their own `--rm_device`); the Hub source block (`--model_id` without `--revision`) and `--trust_remote_code` by `before_training/deduplicate_dataset.py`; the OpenAI-compatible endpoint block (`--base_url`, `--api_key`), taken by every CLI that drives a served model — `openai_batched_generation.py`, the two reward-model scorers, `eval_env.py`, `eval_code_contests.py` and the two Gradio playgrounds — with a required `--model` on all but the playgrounds (the chatbot declares its own optional `--model`; the environment playground takes the name in its UI) |
| `scripts/inference/inference_arguments.py` | The generation block (`--max_workers`, `--temperature`, `--max_tokens`) and the prompt-row fields (`--id_field`, `--prompt_field`, `--local_system_prompt_field`, `--global_system_prompt`, `--follow_up_prompt_field`), shared by the S3 generation CLI and the reward-model scorers; the S3 dataset block (`--dataset`, `--output_path`, `--subfolder`) and `--checkpoint_interval` of the S3 generation CLI; the Gradio server block (`--host`, `--port`, `--share`) of the two playgrounds |
| `scripts/inference/reward_model/reward_model_arguments.py` | The reward-model scoring block, on top of the previous two |
| `scripts/environments/eval_arguments.py` | The env-eval dataset/endpoint/training-contract/sampling/trajectory flags; their readers, the output writer and `TrainingContract` (the `--training_config` YAML read with the training script's config classes) live in `halo/entrypoints/eval_contract.py` |

The generation CLIs' runs live in `halo/entrypoints/`: `resumable_generation.py` (the S3 prompt dataset and its resume, the merged push, the empty-run refusal, the batched generation run and `run_async_cli`), `reward_scoring.py` (the reward-model load, built on a CUDA device through `apply_family_patches` as a training load is and on CPU with the backend as given, and refused when the backend drops the live sinks a GptOss checkpoint holds, plus the batched scorer and the `score.py` run) and `rejection_sampling.py` (the `rejection_sample.py` run).

Multi-word flags use underscores (`--base_url`), matching the YAML field names a training flag overrides; a training script also takes the dashed spelling of an override ([CLI overrides](configuration-reference.md#cli-overrides)). A tool's on/off flag is negated by argparse's `--no-` prefix (`--no-trust_remote_code`), and a tool flag that is itself a negative keeps underscores (`trace_report.py --no_collective`). A training script's flags-only command line also takes transformers' `--no_<field>` for a field that defaults to true (`--no_gradient_checkpointing`); with a YAML, override it as `--<field>=false`. Beyond argparse's `-h`, short options exist only on `s3.py` (`-b`, `-s`, `-v`, `-q`, `-r`, `-n`, `-y`), `gradio_openai_chatbot.py` (`-m`) and `halo launch` (`-n`, `-a`, `-p`). One concept has one spelling across the tools: `--output_dir` for an output directory, `--output_path` for an output file, `--dataset` / `--split` / `--config` for a dataset source, `--model_id` for a model that may be a Hub repo (the reward-model scorers prefix it, `--rm_model_id`, beside the served `--model`; `prepare_dataset.py`'s flags are its config's fields, so it spells `--model_name_or_path`), `--max_tokens` for a generation cap and `--max_workers` for a tool's concurrency (requests, episodes, gradings or threads). Dashes are the exception: `create_whitecircle_policies.py` (`--environment-id`, `--dry-run`), `prepare_baxbench_prompts.py` (`--output-dir`, `--heldout-scenarios`) and two of the `halo` CLI's own flags, `--numa-binding` (also spelled `--numa_binding`) and `--halo-rollout-backend`.

The checkpoint tools under `after_training/` and `before_training/` take one source/destination pair: `--input_dir` → `--output_dir` for a local checkpoint directory, `--model_id` → `--output_dir` where the source may also be a Hub repo (`patch_vocab.py`, `convert_deepseek_v4_bf16.py`, `convert_mistral4_bf16.py`, `convert_glm5_bf16.py`, `reset_sinks.py`). `reattach_vision_tower.py` takes both: `--input_dir` for the text-only export, `--model_id` for the multimodal base. A Hub `--model_id` is fetched without its vendor weight dumps (`original/`, `consolidated/`, `metal/`), which no tool reads or carries into its output.

Four tools keep a differently-shaped source because it is a different thing: `merge_models.py --models` (N inputs), `merge_peft_adapters.py --adapter_dir` (an adapter, not a checkpoint), `prepare_dataset.py --input`/`--output` (a dataset URI: `s3://`, `hf://` or a local path), and `score_offline_grpo.py --input`/`--output` (JSONL files, beside the training YAML as its positional argument).

`merge_peft_adapters.py` and `convert_to_bf16.py` select the head with one `--task` (`add_task_arg`): `causal_lm`, `classification`, and `base` on the conversion alone, since an adapter has no bare-backbone task.

Launcher choice: [Two launchers](../parallelism/data-parallelism.md#two-launchers).

## Training scripts

Every training entry script but `scripts/training/weight_edit.py` runs the shared skeleton in `halo/entrypoints/`, in this order:

1. `parse_script_args`: distributed init, the YAML/CLI parse, the `output_dir` expansion, the `run.log` tee and the `full_determinism` attention switch.
2. `init_training_script`: parallelism config, run setup and resume resolution; it returns the run's `ScriptContext`.
3. DP-shard-aware dataset loading and the modality verdict (`data_setup.py`).
4. The policy load and window pins (`model_setup.py`).
5. `configure_balancing_and_build_callbacks`.
6. `run_trainer`, which emits the canonical start log (mode, EP/CP/TP/ETP/PP/DP sizes and the attention backend the policy was built with) and reorders integration callbacks last so `moe/*` and efficiency keys reach W&B. Under pipeline parallelism, on a composite whose forward replaces media placeholder ids, `run_trainer` first refuses a train or eval row holding one ([Rejected combinations](../parallelism/pipeline-parallelism.md#rejected-combinations)).

`with_distributed_teardown(main)()` tears the process group down after a finished or early-stopped run. Weight edit calls `parse_script_args` and then loads on one process. It does not call `init_training_script`, and an axis size is an unknown key.

Which parallelism axes each trainer takes: [Trainer compatibility](trainer-architecture.md#trainer-compatibility). Launch commands are on each method's page.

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
| `scripts/training/weight_edit.py` | [Weight edit](weight-edit-design.md): one process, LoRA B matrices, the GRPO dataset loader |
| `scripts/training/continue_lora_sft.py` | Continue a saved LoRA with `train_gd_leaf` in `halo/trainers/lora_edit.py` |
| `scripts/training/latent_edit.py` | Theta latent edit or round-trip from a seed LoRA. A conditioned round-trip needs `--description`. |
| `scripts/training/reddit_dpo.py` | [Reddit DPO](#reddit-dpo) compares a factor edit with the unchanged seed. |
| `scripts/training/lora_hypernetwork.py` | Train or run a LoRA hypernetwork with `--description`. For multiple `--leaf-patch-target` directories, pass one description per target in order. The first selects the adapter to export. |
| `scripts/training/distillation/teacher_distill.py` | [Teacher distillation](../training-methods/distillation/teacher-distillation.md), off-policy, text or VLM |
| `scripts/training/distillation/self_distill.py` | [Self-distillation](../training-methods/distillation/self-distillation.md): offline privileged-context SDPG, text or VLM |

### Reddit DPO

Run `python scripts/training/reddit_dpo.py` with `--data-dir` (the private splits, manifest and ID lists), `--merged-shared`, `--seed-adapter`, `--skywork-url` (the server root) and a new `--work-dir`. The script runs only on CPU. It trains the factor arm from the seed and leaves the latent decoder unused.

The factor arm takes one Adam step per human pair in `train_row_ids.txt` order, 1,000 steps total. Repeated prompts keep separate picks. Reddit refuses sequences over 768 tokens instead of truncating them. The work directory holds the factor PEFT adapter, ordered step logs, post scores and `report.json`.

On fresh and contrarian-dev the seed and the factor edit write from the first target prompt per post. Skywork scores those summaries only. The denominator counts posts with both scores. On RMwr and ZzGC each model ranks the worker's pair by summed completion log probability. The post score averages the worker's strict wins before comparing the factor edit with the seed.

## Inference & generation scripts

| Script | Description |
|--------|-------------|
| `scripts/inference/generation/openai_batched_generation.py` | Async batched generation with OpenAI-compatible API. Every request goes out as plain text, so rows carrying a structured `response_format` (any `type` but `text`) are refused before generation; the reward-model scripts honor one |
| `scripts/inference/reward_model/rejection_sample.py` | Rejection-sampled preference (`--output_format preference`, the default) or offline-GRPO (`offline_grpo`) dataset generation: hypotheses from any OpenAI-compatible endpoint, scored by a local reward model. A hypothesis the endpoint cut at `--max_tokens` is dropped rather than scored as if it had finished, and a row left with fewer than two usable hypotheses is skipped; both counts are in the run summary. Each generated turn is written as `{role, content}` plus the reply's non-null extras (an engine's `reasoning_content`); null reply fields are dropped |
| `scripts/inference/reward_model/score.py` | Score datasets using reward models. A response cut at `--max_tokens` is dropped and counted (`truncated=`) rather than scored as if it had finished. The scored turn is `{role, content}` plus the reply's non-null extras (an engine's `reasoning_content`) |
| `scripts/inference/playground/gradio_openai_chatbot.py` | Chatbot UI (Gradio + OpenAI API) |
| `scripts/inference/playground/gradio_environment_playground.py` | Environment playground (Gradio) for testing GRPO environments against a rollout server. Episodes run through the shared eval driver (`run_episode` in `halo/environments/rollouts/eval_runner.py`), so a turn the engine cut off at its token cap, or one the model ended on nothing, is recovered here exactly as in training. `--base_url` prefills the rollout server base URL; `--api_key` stays server-side; `--host` binds loopback (`127.0.0.1`), so publishing the UI — and that key's spend — takes an explicit `--host 0.0.0.0` |
| `scripts/environments/inference/eval_code_contests.py` | Evaluate a served model on competitive programming, success@k per rating, difficulty or contest: [Code Contests → Evaluation](../training-methods/async-grpo/environments/tasks/code-contests/evaluation.md) |
| `scripts/environments/inference/eval_env.py` | Evaluate a served model on any other environment (`qa_search`, `exam_qa`, `swe`, `mcp`, …): [Evaluation](../training-methods/async-grpo/evaluation.md#running-an-evaluation) |
| `scripts/environments/inference/eval_hover_aviary.py` | Print `mean_return` for the unedited tied hover policy over seeds 0, 1 and 2: [Weight-Edit Trainer](weight-edit-design.md#hoveraviary) |
| `scripts/environments/inference/regrade_trajectories.py` | Re-grade saved `eval_code_contests.py` trajectories in one bounded process, apart from generation: [Re-grading](../training-methods/async-grpo/evaluation.md#re-grading-recorded-trajectories) |

In `openai_batched_generation.py`, `--dataset` / `--output_path` name S3 datasets. A full
`s3://<bucket>/<key>` URI is used as given; a bare key is placed by `build_s3_uri` under `--subfolder`
(default `datasets`, `None` to skip) in `HALO_S3_DEFAULT_BUCKET`, and raises naming its flag while that
variable is unset. `--tools_field` (default `tools`) names the row field holding OpenAI-format tool definitions.

`score.py` and `rejection_sample.py` read `--dataset` (a local JSONL) and append to `--output_dir`. `--follow_up_prompt_field`
names follow-up turns sent after the first answer, and `--correct_answer_field` the ground truth shown to the reward
model. That model loads from `--rm_model_id` with `--rm_attn_implementation` (default `sdpa`) and drops, counted, a
conversation over `--rm_max_seq_len` tokens (`16000`). `rejection_sample.py` adds `--n_hypos` hypotheses per prompt (`5`,
at least 2) scored `--rm_max_batch_size` per forward (`8`). `gradio_openai_chatbot.py --stop_token_ids` takes a
comma-separated list passed to vLLM.

The three async CLIs, `openai_batched_generation.py`, `rejection_sample.py` and `score.py`, run under a shared
SIGINT/SIGTERM handler (`run_async_cli`) that exits `128 + signo`, the shell's own convention for a signalled
process. Progress is stored for resume, so re-running resumes: generation keeps a JSONL resume store under
`$HALO_DATA_ROOT/inference/resume` (`parallel_openai_requests`), and the two reward-model CLIs resume from their own
JSONL output. The generation store replays every reply the run returned, one with no content included (a tool-call
turn, or a reasoning model cut at `max_tokens` before its answer); only a failed request is left out and sent again.
The non-zero exit stops a wrapper script or `&&` chain from consuming a partial output dataset as a finished one.

A last line that a killed or out-of-space write left unfinished is cut from either resume file before it is read
(`truncate_unfinished_line`), so that row runs again, and a zero-byte output resumes from nothing. A failed append
stops `score.py` and `rejection_sample.py` with an error naming the file rather than counting as one dropped row: a
full disk or a read-only mount fails every later row too.

A run that produced no usable row raises rather than writing an empty result (`reject_empty_results`), so a dead endpoint or a
wrong `--model` cannot republish the resumed rows as a finished job. Each CLI's summary line
names its per-reason drop counts (first-response failures, degenerate skips).

Every endpoint a served-model CLI talks to, the playgrounds included, is OpenAI-compatible (`--base_url` / `--api_key`),
reached through the one shared client (`build_openai_client`, `halo/inference/openai_client.py`) with Halo's retry policy;
`--base_url` defaults to `http://localhost:8000/v1` and `--api_key` to `VLLM_API_KEY`, then `OPENAI_API_KEY`, then the
`EMPTY` placeholder (`halo/inference/endpoints.py`). For Azure, point `--base_url` at the deployment's
OpenAI-compatible route like any other endpoint.

```bash
python scripts/inference/generation/openai_batched_generation.py \
    --model my-model --dataset s3://your-bucket/datasets/prompts --output_path s3://your-bucket/datasets/responses

python scripts/inference/reward_model/score.py \
    --model my-model --dataset data/prompts.jsonl --rm_model_id path/to/reward-model
```

## Post-training scripts

For `--cases`, supply a JSONL row such as `{"post":"Question","written_text":"Answer","score_source":"rating","rating":0.8}`. `score_source` takes a number or a field name and defaults to `score`. The scripts record the supplied score once per post. Supply separate files for different responses to the same post.

For a DPO edit, `train_data` and `train_meta` each hold one response set covering the same posts. The higher score selects the chosen text. Ties produce no pair.

| Script | Description |
|--------|-------------|
| `scripts/after_training/delta_lora.py` | Write a truncated-SVD LoRA of a weight difference through the external WSP-Lang checkout (`WSP_WEIGHTS_ROOT`) |
| `scripts/after_training/residual_lora.py` | Export the residual of two PEFT adapters and optionally record scored responses |
| `scripts/after_training/score_posts.py` | `--cases responses.jsonl` records one score per post in `--store` and prints the post count and mean |
| `scripts/after_training/merge_peft_adapters.py` | Merge LoRA/PEFT adapters into the base model, loaded through the class the adapter's keys address (the text-only class after a `text_only_model` run, whose merged checkpoint keeps the text-only `model.*` keys its `*_text` config declares and ships the run's tokenizer with no processor files); folds a native EP expert-LoRA directory, and any adapter under `--streaming`, shard by shard with no model loaded ([Streaming merge](../optimization/peft.md#streaming-merge)); refuses a per-rank-sharded adapter or base, an adapter whose keys name no module of the base — PEFT would merge nothing there and the tool would write the bare base — one holding a tensor the PEFT wrap builds nothing for, while it loads every tensor PEFT's key renames drop, and, by name, an Inkling 2 adapter saved on Halo 1.3.0rc2, whose keys name the attention linears that sit inside projection modules since transformers 5.24 ([Inkling 2 → LoRA](../models/inkling2.md#lora)). The base path comes from `adapter_config.json`, and a Hub base is read at the commit it records or at `--base_revision` ([PEFT → Merging adapters](../optimization/peft.md#merging-adapters)); `--task classification` (with `--num_labels`, default 1, refused under any other task) merges a reward/classification head, `--dtype` (default `bfloat16`) is the load dtype, and with no `--device_map` the base loads in host RAM. The processing class is the adapter directory's when it saved a full processor, else the base's (a tokenizer-only save would leave an unloadable VLM); a text-only merge ships the run's tokenizer. A base with fewer embedding rows than the adapter's tokenizer has ids, whose own tokenizer fits its rows, grows to it first (the run's own grow); added rows an adapter does not hold are rebuilt, with a warning, as the mean of the checkpoint's rows, the frozen init the run gave them. An adapter on one half of a tied embedding pair is written untied ([PEFT → Tied embedding pairs](../optimization/peft.md#tied-embedding-pairs)). Re-applies the training sidecars (`apply_training_sidecars`). Norms stay at `--dtype` except modules a family pins through transformers' `_keep_in_fp32_modules_strict` (GPT-OSS's non-strict `_keep_in_fp32_modules` holds only under `--dtype float16`); `--fp32_norms` writes every normalization leaf in fp32 (`convert_to_bf16.py`'s layout) |
| `scripts/after_training/export_engine_adapter.py` | Write a saved LoRA adapter (`--adapter_dir`, attention or attention + native expert) as the directory a rollout engine loads by path (`--output_dir`, which must not exist), the one adapter sync publishes for a live trainer: the same `build_engine_adapter` respells each module to the base checkpoint's name, writes native expert adapters in the engine's `w13_weight` / `w2_weight` layout, folds the LoRA scaling into B at bf16 and writes the `adapter_config.json` with `lora_alpha` equal to the rank. The base named in `adapter_config.json` is built on the meta device from its config, through the class the adapter's keys address, so no weight is read; a Hub base is read at the commit the adapter records or at `--base_revision`. `--rollout_backend` (default `vllm`) names the engine, and the checks a run under `rollout_adapter_sync` passes (`reject_unsyncable_config`, `engine_adapter_refusal`, `unservable_adapter_reasons`) refuse what that engine cannot serve before any write, with the reason: a family the engine takes no adapter sync for or serves no adapter of, expert adapters at another rank or scaling than the attention ones, any LoRA variant PEFT tags (DoRA among them), `lora_bias`, `modules_to_save`, per-module ranks or alphas, `target_parameters`, and a module the engine does not serve or the hub layout fuses or splits. A dense model under a MoE family's spelling (a `mistral3` over a dense `ministral3` or `mistral` tower) is refused for both engines, as no adapter sync into it has run (a full-weight sync takes the `ministral3` tower, [Dense mistral3 towers](../infrastructure/rollout-servers.md#dense-mistral3-towers)), and its remedy is a merge with `merge_peft_adapters.py`. The tool itself refuses an Inkling 2 adapter saved on Halo 1.3.0rc2 by name ([Inkling 2 → LoRA](../models/inkling2.md#lora)), an expert-only adapter, whole tensors beside the adapters (a grown vocabulary) and an existing `--output_dir`, the adapter directory included, and after those, an adapted module whose hub name the base checkpoint stores no tensor under, read off its index or safetensors headers with no weight downloaded (a base stored with no safetensors, or a Hub base this host cannot reach, skips it, with a warning). A refusal lists every reason and ends with the path that remains: for expert adapters alone, an attention target beside them where the engine serves expert adapters for the base (Inkling 2 on vLLM); otherwise the other `--rollout_backend` where its engine serves the adapter, and a merge (`merge_peft_adapters.py`, or `merge_expert_lora_on_save: true` for expert adapters its streaming merge refuses). The serving recipe for Inkling 2: [Inkling 2 → Serving a saved adapter](../models/inkling2.md#serving-a-saved-adapter) |
| `scripts/after_training/merge_models.py` | Merge same-architecture checkpoints in weight space (linear / slerp / task_arithmetic / ties). Streams one tensor at a time across the inputs (each key loaded from every model, merged, written), so peak host memory scales with the largest tensor, never the merged model ([Model Merging](model-merging.md#memory-and-output)) |
| `scripts/after_training/merge_ep_shards.py` | Merge EP sharded checkpoints into a single model, writing each family's `ExpertLayout` through the same `to_hub_expert_tensors` the gathered save applies (GptOss gate/up re-interleaved) (`--max_shard_size` caps the output shards, default `5GB`; `--quiet` suppresses the progress output). It casts nothing — the sharded writer already applied the save dtype — and needs `ep_size` in the per-rank index metadata, so a gathered or already-merged directory is declined. It carries the resume state, every rank's optimizer shard and `optimizer_meta.pt` included, so the merged directory resumes exactly on the save's topology; a meta naming a rank with no shard is refused. The per-rank files and the meta are hard-linked when `--output_dir` is on the input's filesystem and copied with their mode otherwise ([Checkpoints](checkpoints.md#expert-parallelism-ep-eptp-epcp)). `--delete_input_shards` frees the per-rank weight shards once the merged checkpoint is complete — until then peak disk holds both — and leaves the input's resume state in place. Refuses an input holding a PEFT adapter, or only its `adapter_config.json`, beside the shards: the aux copy would carry the config but no adapter weights. Which runs may save sharded: [Checkpoints](checkpoints.md#expert-parallelism-ep-eptp-epcp) |
| `scripts/after_training/merge_pp_stages.py` | Merge the per-node directories of a pipeline-parallel save (`--input_dir` one directory per node, `--output_dir`) into one `from_pretrained`-loadable checkpoint that resumes exactly on the save's topology: the inputs must carry one index naming stage parts and, where they carry them, one `optimizer_meta.pt` and one `global_step` in `trainer_state.json` (a weights-only save merges with no resume state); each part the index names is copied from the first input holding it, every input's optimizer shards and RNG states are hard-linked when `--output_dir` is on their filesystem (copied with their mode otherwise), and a part or a rank's shard no input holds is refused ([Per-node export](../parallelism/pipeline-parallelism.md#per-node-export)) |
| `scripts/after_training/convert_to_bf16.py` | Convert model weights to BF16, every normalization leaf (a torch norm base, or a class named `*Norm*`) forced back to fp32. Re-applies the source's training sidecars to a full model before saving (neutralized GptOss sinks, balancing tensors re-read from the source shards at their trained fp32) and carries `router_balancing_biases.pt` / `training_provenance.json` into the output either way, so an adapter conversion still hands them to the later merge (`merge_peft_adapters.py`, the one merge tool). `--peft` rewrites every floating tensor of `adapter_model.safetensors` at bf16 without loading the base (a bf16 adapter keeps its weights bit for bit) and carries the adapter directory's other files across, so the later merge resolves the processing class off the same directory. `--task` (`causal_lm` default, `classification`, `base`; the same flag as the merge's) picks the class a full checkpoint, or `--check_inference` on an adapter, loads with. `--peft` refuses `--task base`, which no adapter is trained for, and `--device_map`, since it loads no model, both before any write. `--verify` asserts the stored dtypes read from the saved safetensors headers, weighted by parameter count, not tensor count. A `--peft` save verifies its adapter file the same way. A stored [MTP head](../optimization/mtp-heads.md#checkpoints) of a family with one is written back at bf16; any other family's tail drops, with a warning. `--check_inference` is the separate diagnostic: it reloads the saved checkpoint and prints what it generates (an adapter with no tokenizer takes its base's, at the commit the adapter records; with none at all it skips), returning no verdict — `--verify` is the gate that raises — and `--task base`, with no head to run, refuses it |
| `scripts/after_training/quantize_to_lowp.py` | Quantize a bf16/fp32 checkpoint to block-scaled mxfp8/mxfp4/nvfp4 (pairs with QAT — see [Mixed-Precision Training](../optimization/low-precision-moe-kernels.md)). `--format {mxfp8,mxfp4,nvfp4}` is required — the checkpoint names no target. The training run's lowp **scope** is not recorded in the checkpoint either, so four more flags restate it under the `ParallelismConfig` names and defaults — a config's values transfer verbatim: `--lowp_apply_dense_mlp` / `--lowp_apply_moe_experts` (both on; `--no-` prefix to disable) and `--lowp_keep_first_blocks` / `--lowp_keep_last_blocks` (both `0`), and the run's precision under the training config's names, `--bf16` or `--no-bf16`, which set the compute dtype the forward quantized fp32 masters from (`--fp16` is refused, as low-precision training refuses it); unset, the checkpoint's `training_args.bin` gives it where the save wrote one (one that does not unpickle is refused), and an fp32-stored selection with no record is refused ([precision](../optimization/low-precision-moe-kernels.md#qat--low-precision-inference)). The model is built from the checkpoint's config without weights to read each stored weight's live name and the trained depth, so `--trust_remote_code` (default on) applies to a remote-code family. It quantizes the dense MLP projections (by live name) and the declared expert weights, fused 3-D banks included (`experts.gate_up_proj` / `down_proj`), that match `--include` and not `--exclude` (regexes). A 2-D `*.weight` matrix blocks along its last axis, as the QAT forward does; a fused 3-D bank uses the `fused_contraction_axis` its family spec declares, checked against the layer's gate_up/down widths, and an unresolvable family raises. A sharded input gets a rebuilt index and every non-weight file copied. A quantized source, a weight stored narrower than the compute dtype and a scope that selects no block-divisible weight are refused before the output exists. `--verify` reports the largest round-trip dequantization error and fails past the format's own error. The default output is no `from_pretrained` checkpoint: its `quant_method: block_scaled` is refused by vLLM and SGLang, while plain transformers only warns and random-initializes every quantized weight. `--export_format compressed-tensors` writes the layout and `quantization_config` vLLM's compressed-tensors method loads instead, and refuses fused 3-D expert banks (un-fuse them first where the family stores one tensor per expert) and gateless experts: [Serving the export with vLLM](../optimization/low-precision-moe-kernels.md#serving-the-export-with-vllm). `--dequantized` writes a plain checkpoint instead, each quantized weight read back at the source's dtype under its own name with no manifest, the weights that export serves, for `calibrate_lowp.py` to score |
| `scripts/after_training/calibrate_lowp.py` | Run `calibration_rows` rows (512 unless set, drawn from the tokenized train split under `calibration_seed`) through a checkpoint, forward only, and write what nvfp4's quantized GEMMs received to `output_dir`: `lowp_calibration.json` (the rows and their fingerprint, the `lowp_*` scope, the layout, `eval_loss`) and, under `lowp_precision: fp4`, `lowp_calibration.safetensors` with each quantized input's abs-max, token count and static `input_global_scale`, one value per expert for an EP layer's projection ([Calibrating nvfp4 input scales](../optimization/low-precision-moe-kernels.md#calibrating-nvfp4-input-scales)). Its positional argument is an SFT config, loaded as `sft.py` loads it: the tool calls that script's `build_trainer` and runs the trainer's evaluation loop, so it takes the training scripts' flags and none of the tool helpers. More than one rank launches under `torchrun --nproc_per_node=<N>` directly, since `halo run` starts one process. Under `lowp_precision: bf16` it only scores, and `calibration_baseline` names an earlier pass over the same rows to record the loss increase against. The same section lists what the pass refuses, before and after the load. |
| `scripts/after_training/reset_sinks.py` | Reset attention sink tokens in `--model_id` (a local checkpoint directory or a Hub repo id). `--dry_run` prints every sink tensor without writing. `--output_dir` is required for a write unless `--in_place` is given (the two are mutually exclusive; `--in_place` takes a local directory only); a `--dry_run` only reads and needs neither. It works shard by shard and loads no model code (no `--trust_remote_code`): only the shards holding a sink are rewritten, one resident at a time, and the rest are hard-linked (or copied) across, so the output keeps the source's shard layout and index. Every rewritten shard is staged as a sibling, verified at its dtype min, and only once all of them verified renamed over its target, so a write that kept live sinks raises with the target untouched; a failed rename names the verified shards still to place. `--revision` pins a Hub source. A GPT-OSS checkpoint with no key named like a sink raises rather than copying through, and a family without sinks is copied through unchanged. It writes no `training_provenance.json` — the source's record is carried over verbatim, so a checkpoint whose sinks it just neutralized can still claim `live` to the merge tools that trust that record. Only `save_peft_adapters` writes the file |
| `scripts/after_training/unfuse_moe_experts.py` | Unfuse contiguous fused-GLU MoE experts (`experts.gate_up_proj [E,2I,H]`/`down_proj`), `--input_dir` → `--output_dir` (`--max_shard_size` caps the output shards, default `5GB`), into the per-expert layout the checkpoint's own family declares (`MoEFamilySpec.expert_layout.per_expert_keys`): GLM-4 MoE Lite / Laguna / Qwen3 MoE / Qwen3-Next / Qwen3.5-3.6 / Qwen3.8-Flash-Next / Bailing-Ling / Cohere2 MoE / GLM-5 Next `experts.{i}.{gate,up,down}_proj.weight` — what vLLM's `glm4_moe_lite` loader expects — and LFM-2 / DeepSeek-V4 `experts.{i}.w{1,3,2}.weight`. For Qwen3.5/3.6 and Qwen3.8-Flash-Next that is the spelling transformers' converter fuses on load, not the Hub's: their Hub checkpoints store the language-model experts fused, and only Qwen3.5's MTP layer per expert. A `model_type` whose family spec declares no `per_expert_keys` is refused, and the error lists the convertible ones. Weights are unchanged, and a checkpoint with no fused expert keys is copied through |
| `scripts/after_training/reattach_vision_tower.py` | Rebuild the multimodal wrapper layout from a `text_only_model` export: the trained text weights re-prefix to `model.language_model.*` (or the family's declared `text_only_layout`), the base's untrained vision tower and MTP tail stream back in, a head the export trained superseding the base's (`--input_dir` = the export, `--model_id` = the multimodal base, hub or local), and the composite config is regrafted with the trained text config. Both pinned engines serve a Qwen3.5/3.6 text-only export as-is, and vLLM a Qwen3.8-Flash-Next one; SGLang registers only Flash-Next's multimodal class, so that export runs through this tool first ([Qwen3.8-Flash-Next](../models/qwen4_exp.md#checkpoints-and-serving)), and both engines serve Qwen4-35B-A3B's composite alone, so its export does too ([Qwen4](../models/qwen4_exp.md#environment-grpo-on-vllm)). It restores the vision tower, the base's untrained MTP head and the processor files, and warns with the head's tensor count, since a stale head lowers acceptance. A wrapper-layout input is refused, and so is an export whose keys are not the text-only layout its config declares (text keys already under `model.language_model.*`, or a module the base's text tower lacks), an export supplying no tensor for a text-tower or head weight whose base copy it supersedes, which would load random-initialized (both key sets are planned onto the composite's weights, so expert banks stored in another layout pass, and a tied head passes only where every config level ties it), or a base of another size in the same family, read off the tensor headers (a grown vocabulary passes) |

```bash
python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir /models/sft-llama-lora --output_dir /models/sft-llama-merged

python scripts/after_training/merge_ep_shards.py \
    --input_dir /models/ep-checkpoint --output_dir /models/merged-model
```

### Input guards

Every tool here refuses an input it cannot express, rather than writing a plausible-looking result:

- **Per-rank EP-sharded input** (`metadata.format` = `ep_sharded`) is rejected by all of them except
  `merge_ep_shards.py`, which exists to consume it. Merge first, or re-save gathered.

    Such a save reuses the ordinary index filename while each expert tensor is one rank's partial
    slice under a `.shard_N` key. A `from_pretrained`-based tool would see the real expert keys as
    **missing**, which transformers resolves by randomly initializing them (warning only), and then
    save that over the source.

    The refusal does not need the index: a directory whose shards carry `.shard_N` keys with no
    index (a save killed before the index write) is caught by a header-only peek. The
    `scripts/before_training/` bf16 converters refuse it on the same terms, since all of them also
    accept a local directory.

- **In-place conversion** (`--output_dir` equal to any input directory) is rejected by every tool
  that streams from the source while writing: the write deletes the weight files it does not
  overwrite and so destroys the source mid-read. A refused conversion creates no output directory.

    That is `merge_ep_shards.py`, `merge_pp_stages.py` (on every node directory), `unfuse_moe_experts.py`,
    `quantize_to_lowp.py`, `merge_models.py`,
    `merge_peft_adapters.py`, `convert_to_bf16.py`, `reattach_vision_tower.py` (on both of its
    sources), `convert_deepseek_v4_bf16.py`, `convert_mistral4_bf16.py`, `convert_glm5_bf16.py`,
    `export_block_fp8.py`, and `patch_vocab.py`, whose save would overwrite the source's shards in place with no undo, and
    whose post-save sweep then deletes every source shard the save did not rewrite.

    `prepare_dataset.py` is not one of them: it bakes into a staging sibling of its `--output` (a
    directory under `HF_DATASETS_CACHE` for S3 or the Hub) and publishes with a swap once the bake is done, so
    its `--output` is guarded by `--overwrite`, not by this refusal.

    `reset_sinks.py` is the exception: it stages and verifies every shard it rewrites before any
    replaces its target, so in-place is safe there, but never implicit. It takes `--in_place`; an `--output_dir` aimed at
    the input is refused like the rest.

    Omitting both is an error on a write (a `--dry_run` only reads) rather than a silent rewrite of
    the only copy. A fresh-dir run sweeps leftovers like the others.

- **Remote code.** Every checkpoint tool that loads a checkpoint's own modeling/config/tokenizer code
  takes one `--trust_remote_code`, spelled once (`add_trust_remote_code_arg` in
  `scripts/cli_arguments.py`): `merge_peft_adapters.py`, `merge_models.py`,
  `convert_to_bf16.py`, `export_engine_adapter.py`, `reattach_vision_tower.py`, `patch_vocab.py`,
  `prepare_dataset.py`, `convert_deepseek_v4_bf16.py`, the reward-model scoring CLIs
  (`score.py`, `rejection_sample.py`) through `scripts/inference/reward_model/reward_model_arguments.py`,
  and `deduplicate_dataset.py`.

    **The default follows the input source.** A local checkpoint or merge input (`--input_dir`,
    `merge_models.py`'s `--models`, `--base_model` and `--tokenizer_source`, all local directories, a Hub
    id refused) defaults **on**: the remote-code families in the roster (Bailing/Ling, Laguna) do not load
    without it, and the operator already produced that artifact.

    A source that may be a Hub repo (the `--model_id` of `patch_vocab.py`, `convert_deepseek_v4_bf16.py`,
    `reattach_vision_tower.py` and `deduplicate_dataset.py`, the scorers' `--rm_model_id`, and
    `prepare_dataset.py`'s `--model_name_or_path`) defaults **off**: a freshly downloaded
    third-party repo must not execute its own code merely because a tool was pointed at it.

    An adapter (the `--adapter_dir` of `merge_peft_adapters.py` and `export_engine_adapter.py`, `convert_to_bf16.py --peft`) follows the base its
    `base_model_name_or_path` names: **on** for a local directory, **off** for a Hub id, so an adapter on a
    Hub base of a remote-code family needs `--trust_remote_code`. Everywhere the opposite is one flag away
    (`--trust_remote_code` / `--no-trust_remote_code`).

    The tools that never enable remote code expose no such flag. `merge_ep_shards.py`,
    `merge_pp_stages.py` (which copies files), `unfuse_moe_experts.py`, `quantize_to_lowp.py`, `reset_sinks.py`,
    `convert_mistral4_bf16.py` and `convert_glm5_bf16.py` stream safetensors and rewrite `config.json` as
    JSON, so no checkpoint code is ever imported. `export_block_fp8.py` streams safetensors too and reads the
    config with remote code off.

- **Uninitialized buffers.** A tool whose loaded model is handed to a forward (reward scoring, the
  dedup embeddings, `convert_to_bf16.py --check_inference`) calls `finalize_loaded_model` after
  placement, since transformers 5 re-materializes non-persistent buffers as uninitialized memory
  ([buffers](../models/adding-a-model.md)).

    The load-only conversion tools do not: `state_dict` omits those buffers, so an unrepaired one
    reaches neither a number nor the written checkpoint.
    `tests/cpu/model_loading/test_load_finalization.py` pins each new tool loader, in a script or its
    `halo/` driver, into one of the two groups.

- **Shard cap and Hub source.** Two more flags are spelled once each, beside
  `add_trust_remote_code_arg`. `add_max_shard_size_arg` writes `--max_shard_size` (default
  `DEFAULT_MAX_SHARD_SIZE`, `5GB`) for every tool that re-shards its safetensors output;
  `quantize_to_lowp.py` and `reset_sinks.py` mirror the input's shard layout one-for-one and take no cap, and
  `merge_pp_stages.py` copies the stage parts whole.

    `add_hub_source_args` writes `--model_id` plus the `--revision` pin for every tool whose source
    may be a Hub repo. `patch_vocab.py` and `deduplicate_dataset.py` take `--model_id` without `--revision`:
    they thread none, and an advertised pin a tool ignores would silently convert whatever the Hub's
    default branch holds that day. Pin such a source by downloading it first and pointing
    `--model_id` at the directory.

- **Wrong model family.** `unfuse_moe_experts.py` resolves the family from the checkpoint's
  `model_type` and emits the projection names it declares
  (LFM-2 reads `w1`/`w3`/`w2`, not GLM-4's `gate_proj`/`up_proj`/`down_proj`). A family whose checkpoint
  is not per-expert at all is refused rather than written under a guessed triple.

    It also refuses a fused `gate_up_proj` that is not the contiguous `[E, 2I, H]` layout (interleaved or
    unrecognized). Both checks run after the sharded-input refusal and after the already-per-expert copy-through,
    so those keep their own diagnosis.

- **`merge_models.py` inputs.** Asymmetric key sets (past a Hub base's keys the shipped model never
  reads), a key stored at different shapes, a quantized input or base, a `--tokenizer_source` that is not a local directory or holds no `config.json` and, unless `--allow_missing_tokenizer`, a tokenizer-less one are refused before any output exists
  ([Model Merging](model-merging.md#memory-and-output)).

- **Quantized inputs.** A tool that builds a model (`convert_to_bf16.py`, `merge_peft_adapters.py`, `patch_vocab.py`,
  the reward scorers, `deduplicate_dataset.py`) loads through `from_pretrained_verified`, which refuses a quantized
  checkpoint no route decodes before reading a weight ([Checkpoints → Quantized checkpoints](checkpoints.md#quantized-checkpoints)).

## Preparation scripts

| Script | Description |
|--------|-------------|
| `scripts/before_training/prepare_dataset.py` | Pre-process SFT or raw-text datasets: tokenization, packing, sharding. `--mode chat` (default) applies the chat template; `--mode text` tokenizes `--text_field` directly and appends EOS per document — the (continued) pre-training path. The output holds `train` and `test` (an input with no `test` bakes its `validation` split as `test`); any other input split is left out with a warning. A `--conversation_field` / `--text_field` / `--tools_field` / `--reasoning_effort_field` / `--images_field` the run reads but a baked split does not carry is refused before tokenization |
| `scripts/before_training/score_offline_grpo.py` | Write an offline-GRPO JSONL's `rewards` with a training YAML's `rewards` list, through the online arm's reward functions; a completion a term left unscored is dropped and counted ([White Circle → Offline GRPO](../training-methods/grpo/rewards/whitecircle.md#offline-grpo)) |
| `scripts/before_training/create_whitecircle_policies.py` | Create the policy sets of a JSON file in a White Circle environment, select them with the `halo-grpo` condition, and print the matching `rewards:` block. Policies judge assistant output only, including tool calls, because the scorer marks tool calls as assistant output. A same-named policy is reused when it is active in `prod` mode and matches the file's rules and that targeting. An active policy that only `halo-grpo` selects whose rules match but whose targeting or mode differs is updated in place, keeping its id. A same-named policy that only `halo-grpo` selects whose rules changed or that is inactive is deleted and recreated with a new id, breaking any running job using the old id, so copy the printed block again; any other differing same-named policy stops the run before a write, and policies the file no longer names are detached and kept. `--dry-run` prints the condition action, affected environments, and policies to reuse, update, replace, create or drop ([White Circle](../training-methods/grpo/rewards/whitecircle.md)) |
| `scripts/before_training/prepare_baxbench_prompts.py` | Write BaxBench's single-file backend tasks as GRPO prompts into `--output-dir`: `train.jsonl` and `heldout.jsonl`, split by scenario so the held-out apps are ones training never saw (`--heldout-scenarios`, default 8 of 28; `--seed` of the split, default 0) |
| `scripts/before_training/s3.py` | CLI over the S3 transport: `push`, `download`, `list`, `exists`, `delete` a folder at a bare key under `--bucket` (default `HALO_S3_DEFAULT_BUCKET`) or at a full `s3://bucket/key` URI. `delete` removes ONE object; `--recursive/-r` is opt-in for a whole prefix. `push` and `download` refuse an existing destination unless `--overwrite`. See [S3 Utilities](../data/s3-utilities.md) |
| `scripts/before_training/deduplicate_dataset.py` | FAISS-based semantic deduplication. Keyed on `--text_field` alone: two rows with the same text collapse to one however they differ elsewhere, so an images column does **not** make them distinct — deduplicate a VLM dataset before pairing its images, or on a field that carries the difference. `--dataset` is a Hub dataset id, an `s3://` URI, a local data file or a `save_to_disk` directory, read at `--config`/`--split` like the eval CLIs' (`load_dataset_split`), and `--output_path` a local path |
| `scripts/before_training/patch_vocab.py` | Add `--patterns` (a JSON list, inline or in a file) to `--model_id`'s vocabulary and resize its embeddings, new rows the mean of the existing ones, into a fresh `--output_dir`. Growth only; a pattern already one token is skipped, and a DeepSeek-V4 whose tokens outgrow the embedding is refused, as its `gate.tid2eid` has no row for them. `--chat_template` sets the tokenizer's template, `--reset_sinks` resets attention sinks to their minimum before the save and refuses a family with no sinks. A stored [MTP head](../optimization/mtp-heads.md#checkpoints) of a family with one is written back, GLM-4's trunk copies off the grown embeddings; any other family's tail drops, with a warning. A source with no tokenizer file is refused |
| `scripts/before_training/convert_deepseek_v4_bf16.py` | Dequantize the DeepSeek-V4 release (`--model_id`, default `deepseek-ai/DeepSeek-V4-Flash`: fine-grained FP8 dense weights, FP4-packed experts) to uniform bf16 for training, the whole model materialized in host RAM; a source storing no fp8 tensor is refused; `--max_shard_size` sizes the output shards (default `5GB`; see [DeepSeek-V4](../models/deepseek-v4.md)) |
| `scripts/before_training/convert_mistral4_bf16.py` | Dequantize a public FP8 Mistral 3 or Mistral Small 4 checkpoint to bf16, streaming shard-by-shard (no full-model RAM footprint); a source storing no fp8 tensor is refused; `--max_shard_size` caps the output shards (default `5GB`; see [Mistral4](../models/mistral4.md)). An EP run of Mistral Small 4 reads the FP8 release directly and needs no copy |
| `scripts/before_training/export_block_fp8.py` | Write the block-FP8 checkpoint a rollout server boots from for `rollout_weight_precision: fp8_block`: `--input_dir` (bf16) → `--output_dir` (`--max_shard_size`, default `5GB`). Attention and MLP projections (experts split per expert) become float8_e4m3fn + fp32 `weight_scale_inv` per 128x128 block with the quantizer the weight push uses; every other linear stays bf16 and is listed by exact path in `quantization_config.modules_to_not_convert`. Refuses an unvalidated family or an already quantized source ([FP8 rollouts](../infrastructure/rollout-servers.md#fp8-rollouts)) |
| `scripts/before_training/convert_glm5_bf16.py` | Dequantize the fp8 block-quantized GLM-5.3-Flash release to bf16 (block-wise `weight * scale_inv`, unquantized tensors keep their stored dtype), streaming shard-by-shard; `--model_id` (default `zai-org/GLM-5.3-Flash`) may be a Hub repo; `--max_shard_size` caps the output shards (default `5GB`; see [GLM-5 Next](../models/glm5-next.md)) |
| `scripts/environments/preparation/compact_code_tests.py` | Reduce a bulky test corpus to one capped row per problem for `prepare_code_dataset.py --tests_table`: `--source hardtests` (base64-zlib-pickled suites) or `codeforces_generated` (open-r1's one-row-per-test parquet), `--input_dir` shards → `--output_dir` parquet parts (`key`/`tests`/`checker`), one per source shard, stamped with the caps that built it (a part with the same caps is kept, so an interrupted run resumes; other caps rebuild it). At most `--max_tests` 40 tests within `--max_test_bytes` 262144 bytes each, of which `--max_large_tests` 2 may reach `--max_large_bytes` 4000000; source order preserved; `--num_proc` shard workers (default: Halo's dataset-processing default); undecodable and emptied suites counted in the final log line |
| `scripts/environments/preparation/prepare_code_dataset.py` | Prepare a competitive-programming dataset (`--adapter codeforces`/`deepcoder`/`hardtests`) for the coding RL env — composes prompts, packs tests/checker/time-limit. `--tests_table <dir>` joins a compacted suite onto the rows by problem id (a table matching no row of any split exits); `--exclude_keys <file>` drops listed problem ids (a trailing `*` excludes a prefix); `--holdout_per_band N` carves a deterministic `test` split (N rows per rating band plus N below the first band) from a source that ships only `train`; `--push_bands` pushes the `full` config plus one per rating band over the shared `test` split, `--config_name` a single config (each needs `--push_to_hub`, and the two exclude each other); `--verify_checkers` (default on, `--no-verify_checkers` off) drops a problem whose special judge rejects its own reference output or accepts garbage on the first test, running the judge in a `SandboxExecutor`. `--min_rating`/`--max_rating` also drop unrated problems, and a source whose staged rows have no `rating` column (`deepcoder`) refuses them. A problem whose only tests are its statement's examples is dropped and counted per split unless `--include_examples_only`, which an adapter marking no such problem refuses. `--num_proc` defaults to Halo's own dataset-processing default; a `--push_to_hub` repo is created private unless `--no-private`. See [Code Contests](../training-methods/async-grpo/environments/tasks/code-contests/datasets.md) |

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

`patch_vocab.py` only **grows** the embedding (added tokens reuse existing padding rows), never shrinks it: models like GPT-OSS ship a vocab padded past `len(tokenizer)`, and shrinking would drop the high special tokens (harmony `<|return|>`/EOS, …) and break generation. A patched checkpoint therefore serves like its base, except a GPT-OSS patched with `--reset_sinks`: served sinks-off, the pretrained model degenerates ([GPT-OSS](../models/gpt-oss.md#serving-for-grpo-vllm)). The added tokens start at the mean embedding and mean nothing until trained.

`deduplicate_dataset.py` embeds `--text_field` with `--model_id` (default `sentence-transformers/all-MiniLM-L6-v2`,
capped at `--model_max_length` tokens, `--batch_size` per forward on `--device`), or reads `--load_embeddings <file.npy>`
instead; `--save_embeddings [PATH]` keeps what it computed (default `<output_path>.embeddings.npy`) and is refused
beside `--load_embeddings`. A row whose cosine similarity to an earlier row of its search block exceeds
`--similarity_threshold` (`0.95`) is dropped, over `--dedup_steps` reshuffled passes (`3`) of `--dedup_batch_size` rows
per block (`100000`) on `--max_workers` OpenMP threads (default: the CPUs the process may use).

Rows in different blocks are never compared, so a duplicate pair meets with probability about `1 - (1 - batch/N)^steps` over `N` rows,
which the run logs: at the defaults, about 27% of the pairs in a million rows. `--sample_size N` runs on a seeded
sample, `--keep_fields` whitelists the output columns, `--output_format` picks the writer (default `jsonl`) and
`--dry_run` writes nothing. The output is written beside `--output_path` and renamed
into place, so a killed run leaves no truncated file.

## Profiling & benchmarks

| Script | Description |
|--------|-------------|
| `scripts/profiling/trace_report.py` | TraceLens analysis workbooks from torch.profiler traces — per-rank perf report + multi-rank NCCL collective/skew report (see [Debugging](debugging.md#1b-tracelens--automated-trace-analysis)). Trace sets are independent, so one unreportable capture does not cost the others' workbooks, but any failure exits non-zero; `--keep_going` accepts a partial run |
| `scripts/profiling/py_spy_diag.py` | Attach py-spy to a running job. Takes a subcommand: `dump` (instantaneous all-rank stack dump, hang triage) or `record` (per-rank CPU flame graphs over `--duration` seconds). Both default to this node's torchrun ranks, attach to every one at once, and exit 1 naming each pid they could not attach to; `--pid` (repeatable) targets others |
| `scripts/profiling/nvlink_health.py` | Torch-free NVLink preflight from `nvidia-smi`: per-link hard errors, FEC correction depth, active bandwidth. Exits non-zero when a link is unhealthy (hard errors) or down (inactive, or no speed reported — an unwired link nvidia-smi lists included, so the check is for fully wired NVLink nodes), or when a GPU has fewer active links than its peers; correctable FEC churn, the benign `Xid 145` source, passes, and corrections reaching the deepest FEC bins or a high correction rate mark the link marginal, which passes too. `--per_link` prints every link, `--json` the raw report (see [Debugging](debugging.md)) |
| `scripts/profiling/benchmark_dsa_attention.py` | GLM-5.3-Flash DSA attention on one GPU: stock SDPA (on the backend it selects, and pinned to mem-efficient) against the masked matmul kernel on the same bf16 inputs, fwd and bwd ms, peak memory, and each output and gradient's relative error against an fp32 reference on neither kernel. `--seq`, `--heads` (64), `--head_dim` (256), `--mask` (a saved boolean `[1, 1, T, T]`, which sets the length; without it a synthetic pool-shaped mask), `--iters` (5), `--seed`, `--out` (append JSON records) |
| `scripts/profiling/weight_sync_transport.py` | Weight-sync transport preflight against a live rollout server (driver `halo/weight_sync/transport_check.py`): forms the group with Halo's own client, pushes one parameter of the served checkpoint unchanged and names the transport NCCL formed on. `--server_url` (required), `--backend vllm\|sglang`, `--group_port` (`0` = ephemeral), `--group_host` (auto), `--device` (`cuda:0`), `--param` (the input embedding), `--model_id` / `--revision` (the checkpoint the server loaded; default the id it advertises), `--rounds` (3), `--connection_timeout` (120 s), `--expect efa\|ib\|socket\|p2p\|shm` (exit 1 on a mismatch or an altered served model), `--json`. Procedure and transport legend: [Rollout Servers](../infrastructure/rollout-servers.md#servers-on-other-nodes-efa) |

Throughput benchmarks live under `tests/gpu/profiling/`, grouped by what they measure:

| Group | Scripts |
|---|---|
| Trainer × parallelism throughput | `benchmark_sft_dense`, `benchmark_sft_ep`, `benchmark_smpo_ep` — each takes `--model` from the shared roster (`tests/common/models.py`) and its parallel layout as flags (`--ep`, `--cp`, `--tp`, …), so a per-model or per-layout number is a flag, not a script |
| Kernel / mechanism A/B | `benchmark_attention_implementations` (FA4/FA2, and FA3 on request, vs flex/sdpa/eager, fwd + bwd), `benchmark_gemma4_attention` (Gemma 4 attention backends per layer type), `benchmark_grouped_mm` (loop vs `grouped_mm`), `benchmark_hyper_connection` (upstream's hyper-connection and mix vs the [kernels](../optimization/hyper-connection-kernels.md), no model), `benchmark_gated_residual` (upstream's Qwen3.8-Flash-Next gated residual and block injection vs the [kernels](../optimization/hyper-connection-kernels.md#flash-next-gated-residual), no model), `benchmark_lowp_kernels` (one GEMM per low-precision arm against bf16, at expert widths against `F.grouped_mm` and at dense and large square shapes against a plain matmul, no model), `benchmark_moe_block` (the Gemma 4 26B-A4B routed-expert block: transformers eager / `grouped_mm` vs Halo's grouped path), `benchmark_torch_compile` (Liger × compile 2×2 on EP), `benchmark_collators` (standard vs packing vs padding-free), `bench_ep_buffer_backends` (DeepEP V1 Buffer vs V2 ElasticBuffer), `bench_ep_arena_headroom` (V2 dispatch + combine at an exact vs a headroomed arena), `benchmark_head_logprobs` (the chunked log-prob head on one GPU: scoring, forward+backward, peak memory) |
| Stock-TRL reference | `benchmark_trl_baseline` (same `EfficiencyCallback` metrics), `benchmark_convergence` (loss curves, same seed + data order) |
| No trainer: the measurements behind [GPU Training Theory](gpu-training-theory.md#reproduce-the-numbers) | `benchmark_roofline` (GEMM peaks, sustained by default and from a cool start with `--cooldown 1.0 --repeat_seconds 0.01`, `M` sweeps with the kernel and launch grid at each point, the multiple-of-8 forms, the launch floor, fusion of `silu(a) * b`, two streams, a Triton GEMM, elementwise kernels placed on the roofline; sections chosen with `--sections`, and `--sustain` runs one workload steadily so power can be read beside it), `benchmark_memory_hierarchy` (HBM bandwidth by access pattern and buffer size, load latency per level, pinned and pageable host copies, and, with `--sections peer_copy` and a second GPU visible, a one-way copy between two GPUs), `benchmark_attention_scaling` (a naive chain, SDPA and the installed FlashAttention builds by sequence length: time and peak memory), `benchmark_loss_head` (logits plus cross-entropy against Liger's fused linear cross-entropy at a real head shape), `benchmark_training_step` (one step of a real dense causal LM by phase: activations with gradient checkpointing off and on, full against LoRA against two layers, padded against packed rows), `benchmark_matmul_precision` (bf16 accumulation error, and square-GEMM error at each matmul precision, against fp64), `benchmark_first_call` (first call against second for cuBLAS, a Triton kernel, `torch.compile` and FA4), and under `torchrun`, `benchmark_collectives` (NCCL collectives by message size: seconds per call and bus bandwidth; `--wait_probe` instead holds every rank but the last inside one all-reduce). Each writes its records to the JSON file `--output` names |

`run_baseline_benchmarks.sh` in the same directory runs the rows `make bench` holds to `tests/baselines/bench/`
([Golden performance baselines](../contributing/README.md#golden-performance-baselines)).

```bash
make bench BAND=1
torchrun --nproc_per_node=8 tests/gpu/profiling/benchmark_smpo_ep.py --ep 8 --cp 2
```

## Docs scripts

| Script | Description |
|--------|-------------|
| `scripts/docs/check_links.py` | The docs link gate (`scripts/docs/check_links.sh`, `make docs`): every relative link, heading anchor and code reference in the given markdown files or directories (default: `agent-docs`, `human-docs`, `skills` and the root markdown) must resolve, no heading carries a `{#id}` attribute, and a page under `agent-docs/` or `human-docs/` holds no raw HTML tag; exits 1 naming each one that fails |
| `scripts/docs/figure_manifest.sh` | The stale-figure gate: `write` (run by `make diagrams`) records the SHA-256 of every figure under `agent-docs/assets/` and of what it is rendered from in `agent-docs/assets/figures.sha256`; `check` (`make docs`, the docs workflow) exits 1 naming each file changed since, or a page never rendered |

## Related pages

- [Checkpoints & Resume](checkpoints.md)
- [SFT Dataset Pre-Processing](../data/dataset-preparation.md) — guide to `prepare_dataset.py`
- [Configuration Reference](configuration-reference.md) — YAML options for training scripts
