# Checkpoints

A run saves standard HuggingFace checkpoints to `output_dir` on the cadence you set with
`save_strategy` and `save_steps`. Every mode (FSDP2, EP, TP, CP, PP and their combinations) saves a
checkpoint that `from_pretrained` can load, except for the opt-in sharded EP save, a PP save on
per-node storage, and LoRA adapters.

Every save uses the tensor names of the checkpoint the run loaded, vision towers included, and an EP
save writes the family's own expert layout
([details](../agent-docs/reference/checkpoints.md#serving-on-vllm--sglang) ↗). A save holds an MTP
head only when the run [trained one](../agent-docs/optimization/mtp-heads.md#checkpoints) ↗, saved
under the release's keys, or when the family's remote class builds its own (Ling-3.0-flash). To
draft with `method=mtp`, vLLM needs a head in the checkpoint and refuses a checkpoint without one.

| Training mode | Output | Load directly? |
| --- | --- | --- |
| FSDP2, CP, TP | gathered HF checkpoint | yes |
| EP (default) | gathered HF checkpoint, experts at global indices | yes |
| EP with `save_sharded_ep: true` | one expert shard per rank | merge first |
| PP | one part set per stage plus the full index | yes; on per-node storage, merge the nodes' directories first |
| LoRA / QLoRA | adapter only (`adapter_model.safetensors`) | serve as an adapter, or merge into the base |

`halo run merge-peft-adapters` also merges EP expert LoRA, streaming it into the base model's shards. For GPT-OSS,
the merge requires a BF16 base model. If the run neutralized the attention sinks (the SFT default), the merged
checkpoint keeps them neutralized. You can also set `merge_expert_lora_on_save: true` to save the merged model at
each save instead.

## Sharded EP saves

`save_sharded_ep: true` skips the gather, which speeds up checkpointing very large models. You can't
use the checkpoint until you run `halo run merge-ep-shards`. The merged directory holds every rank's
optimizer shard, so it also resumes exactly on the topology that wrote it. A sharded save requires
one EP group spanning all ranks, no CP, ETP or expert LoRA, a filesystem shared across nodes and a
supported family. All of these are checked at startup
([full list](../agent-docs/reference/checkpoints.md#expert-parallelism-ep-eptp-epcp) ↗).

## Resume

Set `resume_from_checkpoint` to a checkpoint directory, or to `true` for the newest complete one in
`output_dir`, then relaunch the same training script. The script restores the weights, so resume
through it, not through a hand-built model.

| Situation | What happens |
| --- | --- |
| Same topology fingerprint: world size, every parallel size, the layout knobs, the optimizer class | exact resume: weights, optimizer state, LR schedule and step |
| Another world size, HSDP, TP or CP layout, without EP, ETP or PP in either run | the optimizer state is remapped: weights, optimizer state, LR schedule and step |
| The same change from a checkpoint of an earlier release | warm restart, since that save did not record what each shard holds. A save too old to carry a topology fingerprint raises unless the world size changed |
| A sharded checkpoint on one GPU without FSDP2, or under DDP | raises: that run cannot read per-rank optimizer shards |
| Any other difference in the fingerprint, or a save with `save_only_model: true` | warm restart: weights and LR schedule, fresh optimizer moments |
| The optimizer restore fails (a truncated shard, a CUDA OOM, the optimizer half of an interrupted save) | every rank stops, naming the cause; `allow_optimizer_warm_restart: true` accepts fresh moments |
| `resume_from_checkpoint: true` and a step directory lacks `trainer_state.json` (written last) | that save never completed: it moves to `output_dir/_incomplete_checkpoints/` and the newest complete one resumes |
| An explicit path to an incomplete directory, or an `output_dir` whose step directories are all incomplete | raises |
| `resume_from_checkpoint: true` with `full_state_save_steps` set | the newest complete full state resumes exactly; the log names the newer weights-only checkpoints it passed over. With no complete full state yet (stopped before the first one), the newest complete weights-only checkpoint resumes with fresh optimizer moments, and the log says so |

With `save_only_model: true` a crash costs you the optimizer moments. Set
`full_state_save_steps` to a multiple of `save_steps` to save the optimizer, LR
scheduler and RNG state on those steps too, so that a resume loses at most that
many steps and no moments. A run stopped before its first full state resumes from
the newest weights-only checkpoint with fresh moments, so the guarantee holds once
a full state exists. `save_total_limit` has to be at least
`full_state_save_steps / save_steps`, and one more when `metric_for_best_model` is
set; a smaller limit would rotate the only full state away, so the run refuses it
at startup.

Under PP, a checkpoint with optimizer shards can only be resumed on the same topology and layer
split that wrote it. If the fingerprint does not match or the restore fails, it raises, even with
`allow_optimizer_warm_restart: true`. To start with fresh moments, delete every
`optimizer_shard_*.pt` and `optimizer_meta.pt`.

You can interrupt a save safely, since `save_total_limit` never deletes a checkpoint before its
successor is complete. LoRA runs restore the adapters onto the base, and MoE router-balancing state
is restored automatically. Checkpoints from Halo 1.1.0 and later can be resumed on this release, but
you need to merge a sharded EP save first. A PP checkpoint saved by Halo 1.3.0 or earlier at a
`pipeline_parallel_size` of 3 or more can have a layer split that differs from the current default.
Resume it with the `pipeline_split` the error message prints. `load_best_model_at_end` is refused
for a full fine-tune under CP, for an MoE with EP layers, and for TP with several replicas
([full mechanics](../agent-docs/reference/checkpoints.md#resuming-training) ↗).

## Per-node PP saves

On per-node storage (`DIST_OUTPUT_SHARED_FILESYSTEM=0`), a PP save leaves each node with only its
own stages' parts and its own ranks' optimizer state. As long as the topology and node ranks stay
the same, each node can resume from its own directory. To load, serve or upload the result, copy
every node's directory onto one host and merge them:

```bash
halo run merge-pp-stages --input_dir /copies/node0/checkpoint-500 \
    /copies/node1/checkpoint-500 --output_dir /models/merged
```

The merge refuses to run if a part or optimizer shard is missing, and the merged directory can also
be resumed on the same topology
([Per-node export](../agent-docs/parallelism/pipeline-parallelism.md#per-node-export) ↗).

## Post-processing tools

Run each one as `halo run <tool> <flags>`. `halo run <tool> -- --help` lists its
flags.

| Tool | Use it to |
| --- | --- |
| `merge-ep-shards` | make a sharded EP save loadable |
| `merge-pp-stages` | merge the per-node directories of a PP save into one checkpoint |
| `merge-peft-adapters` | merge a LoRA adapter into its base as one checkpoint |
| `export-engine-adapter` | write a saved LoRA adapter as the directory a vLLM or SGLang server loads by path, as adapter sync publishes it |
| `merge-models` | combine models in weight space (linear, SLERP, task arithmetic, TIES) |
| `convert-to-bf16` | cast an fp32 or mixed checkpoint to bf16 for serving |
| `quantize-to-lowp` | write block-scaled mxfp8 / mxfp4 / nvfp4 weights under Halo's manifest, which serving engines do not load, or with `--export_format compressed-tensors` in the layout vLLM loads, for dense models and MoE checkpoints that store one tensor per gated expert |
| `unfuse-moe-experts` | rewrite fused expert weights to the family's per-expert layout, for a serving loader that reads only that layout |
| `reset-sinks` | disable the attention sinks in a GPT-OSS checkpoint |
| `reattach-vision-tower` | restore the vision tower, the base's untrained MTP head (or keep the one the export trained) and processor files to a `text_only_model` export; SGLang needs it for a Qwen3.8-Flash-Next export, and both engines for a Qwen4-35B-A3B export |

The tools write to a new directory (only `reset-sinks` takes `--in_place`). They also reject a
sharded EP save until you run `merge-ep-shards`. Only `merge-ep-shards` and `merge-pp-stages` carry
the optimizer shards. See the
[Scripts reference](../agent-docs/reference/scripts-reference.md#post-training-scripts) ↗ for the
flags and input guards.

## Serving the result

A gathered checkpoint loads with `from_pretrained`, but vLLM and SGLang can only serve it where the
pinned engine reads that family's layout:

- **No serving path.** Neither engine can serve Mistral4, Ring or Muse Spark, because neither
  registers their architecture. SGLang can't serve Zaya either, as its Zaya loader reads a layout
  that the export doesn't have.
- **Qwen4-35B-A3B** is only served from this repo's images. Each image serves the composite release,
  so you need to run `reattach-vision-tower` on a text export first
  ([Qwen4](../agent-docs/models/qwen4_exp.md#environment-grpo-on-vllm) ↗). `merge-peft-adapters`
  merges a LoRA adapter at a higher precision than the push to the rollout server, so on Qwen4 the
  merged export's served log-probs are about 0.06 nats per token off from that server's
  ([details](../agent-docs/optimization/peft.md#weight-sync-to-the-rollout-server-in-online-rl) ↗).
- **Adapters only.** An Inkling 2 run over the packed release saves adapters and has no gathered
  export, so use `export-engine-adapter` to write the saved adapter (attention, or attention and
  experts) as the directory vLLM's Inkling 2 image loads by path over the release
  ([Inkling 2 → Serving a saved adapter](../agent-docs/models/inkling2.md#serving-a-saved-adapter) ↗).
- **Untested.** No engine has served an export of Ling 3.0, Inkling, GLM-5 Next or,
  after `unfuse-moe-experts`, DeepSeek-V4, and vLLM's generic transformers backend
  has not served one of Zaya. The exports use the hub's names.
- **Every other family** serves its normal save as is, except for a Cohere2 MoE (Command A+) EP save
  on SGLang, which needs `unfuse-moe-experts` first. A `text_only_model` export of Nemotron 3.5
  Super VL serves after `reattach-vision-tower`.
- **What has served.** On 1.2.0, these served on short prompts: one-step RL exports of
  Qwen3.6-35B-A3B and Gemma 4, an MTP head fit of Qwen3.6-35B-A3B, and untrained exports of Nemotron
  3.5 Super VL (reattached) and Lightning on both engines, plus an MTP head fit of GLM-4.7-Flash on
  vLLM. On 1.3.0rc2, vLLM's Inkling 2 image served the converted adapter of a 30-step
  Inkling-2-Small SFT run.
- **Fused experts on a per-expert-only loader** are refused or dropped without an error, so rewrite
  such a checkpoint with `unfuse-moe-experts` first, which produces the hub's own layout
  ([per-engine loaders](../agent-docs/reference/checkpoints.md#serving-on-vllm--sglang) ↗).
- **Sharded EP saves** need `merge-ep-shards` first, and per-node PP saves
  `merge-pp-stages`.
- **LoRA runs** serve as base plus adapter, or merged
  ([A LoRA adapter on vLLM](#a-lora-adapter-on-vllm)).

For serving during training with the RL methods, see [Rollout Servers](rollout-servers.md).

### A LoRA adapter on vLLM

vLLM can serve a LoRA adapter alongside the base model it was trained on, so you can serve both from
the same server. Start it from the [vLLM image](rollout-servers.md#start-a-vllm-server) for your
Halo release, here for a Qwen3-VL adapter trained with `lora_r: 64`:

```bash
vllm serve Qwen/Qwen3-VL-4B-Instruct \
    --enable-lora --max-lora-rank 64 --lora-modules my-adapter=/path/to/checkpoint-500 \
    --enable-auto-tool-choice --tool-call-parser hermes
```

- Send `"model": "my-adapter"` to run the adapter, and the base's name to run
  the base.
- vLLM loads the base model from the Hub at its default revision, ignoring the `revision` recorded
  in your adapter's `adapter_config.json`. Pass that commit to vLLM with `--revision` to serve the
  base you trained on.
- If you set `chat_template` on the run, pass
  `--chat-template /path/to/checkpoint-500/chat_template.jinja`, because otherwise vLLM renders with
  the base's template and never reads the one next to your adapter. The file renders requests for
  the base's name as well, so if you want to serve the base with its own template, do that on a
  separate server.
- `--max-lora-rank` defaults to 16 and only accepts some values, so set it to your `lora_r` or the
  next one up. For example, `lora_r: 24` needs 32
  ([values](../agent-docs/reference/checkpoints.md#lora-adapters-on-vllm) ↗).
- The tool parser depends on the family
  ([Tool parsers](rollout-servers.md#tool-parsers)). Qwen3-VL writes its calls
  in the `<tool_call>` form that `hermes` reads.

If vLLM cannot load your adapter, the server stops at startup. On a vision model,
`lora_target_modules: all-linear` also adapts the vision tower, and vLLM only applies the tower's
adapters under its experimental `--enable-tower-connector-lora` flag. Without it, the tower runs its
base weights and nothing fails. Likewise, a GPT-OSS adapter trained with `reset_sinks: true` runs
over the base's live attention sinks. In each case, merge the adapter with `merge-peft-adapters` and
serve the merged directory
([what vLLM refuses or skips](../agent-docs/reference/checkpoints.md#lora-adapters-on-vllm) ↗). The
Ministral 3 LoRA recipe sets `lora_target_modules` on the language model alone, so its adapter stays
off the tower.

To score a vision model on training rows, convert their image parts first, because the server
answers HTTP 400 to the image part a training row holds
([conversion](../agent-docs/data/dataset-formats.md#training-rows-on-a-chat-server) ↗).

## Uploading to the HuggingFace Hub

Upload the final model yourself. A gathered checkpoint is a plain HF model directory, so you can use
the standard Hub CLI:

```bash
hf auth login          # once, or set HF_TOKEN
hf upload my-org/my-model checkpoints/sft-qwen3-4b-ultrachat/checkpoint-1000
```

Upload the checkpoint directory (or a converted copy), not the whole `output_dir`, and leave out its
training state, because it would be public with the weights:

- `trainer_state.json` and `scheduler.pt`;
- `training_args.bin` (a full fine-tune on one GPU, or a run under `accelerate launch`): the pickled
  training arguments, with your paths and any `hub_token` you set;
- `optimizer*` and `rng_state*`, unless the run set `save_only_model: true`;
- `router_balancing_biases.pt` (bias balancing);
- `moe_expert_token_counts.json` (MoE runs that log expert load or balance
  with a bias);
- `reference_logps.pt` (DPO/KTO `precompute_ref_log_probs`, or offline GRPO full
  fine-tuning at `kl_beta > 0`);
- `prefetch_pending-*.pt` (async GRPO, on every rank): a mid-round save includes the scored prompts
  and completions even with prefetch off. With prefetch on, the file also holds pending prompts and
  their answers;
- `resume_adapter/` and `resume_adapter.json` (`merge_expert_lora_on_save` or
  embedding LoRA).

For a LoRA run, upload the adapter directory, or merge it with `merge-peft-adapters` if you want a
standalone model. The adapter records the Hub commit of its base, and the merge reads the base at
that commit. If the adapter doesn't record one, you can name it with `--base_revision`. An uploaded
adapter can be loaded with `PeftModel.from_pretrained`.

The inherited `push_to_hub` / `hub_strategy` upload is not tested end to end. It pushes
`log/run.log` and, for online or async GRPO, the `completions/` prompts along with the model files.
With `hub_strategy: checkpoint` or `all_checkpoints`, it also pushes the training state
([details](../agent-docs/reference/checkpoints.md#interrupted-saves) ↗).

### Model card

Every checkpoint Halo writes comes with a `README.md` model card tagged `halo`, so it shows up under
that Hub tag on upload. Before you publish, fill in the body and replace a local-path `base_model`
with its Hub id.

[Checkpoints](../agent-docs/reference/checkpoints.md) ↗ and
[Model Merging](../agent-docs/reference/model-merging.md) ↗ cover shard layouts,
merge flags and the full resume mechanics.
