# Checkpoints

A run writes standard HuggingFace checkpoints to `output_dir` on the cadence set
by `save_strategy` / `save_steps`. Every mode (FSDP2, EP, TP, CP, PP and their
combinations) writes a checkpoint that `from_pretrained` loads. The exceptions
are the opt-in sharded EP save, a PP save on per-node storage, and LoRA
adapters.

Every save uses the tensor names of the checkpoint the run loaded, vision towers
included, and an EP save writes the family's own expert layout
([details](../agent-docs/reference/checkpoints.md#serving-on-vllm--sglang) ↗). A
save holds an MTP head only if the run
[trained one](../agent-docs/optimization/mtp-heads.md#checkpoints) ↗, under the
release's keys, or the family's remote class builds its tail (Ling-3.0-flash).
Drafting with `method=mtp` needs one: vLLM refuses a checkpoint without it.

| Training mode | Output | Load directly? |
| --- | --- | --- |
| FSDP2, CP, TP | gathered HF checkpoint | yes |
| EP (default) | gathered HF checkpoint, experts at global indices | yes |
| EP with `save_sharded_ep: true` | one expert shard per rank | merge first |
| PP | one part set per stage plus the full index | yes; on per-node storage, merge the nodes' directories first |
| LoRA / QLoRA | adapter only (`adapter_model.safetensors`) | serve as an adapter, or merge into the base |

EP expert LoRA merges with `halo run merge-peft-adapters` too, which streams it into the base's shards. On GPT-OSS
that takes a BF16 base, and a run with neutralized sinks, the SFT default, keeps them neutralized in
the merged checkpoint. `merge_expert_lora_on_save: true` saves the merged model at each save instead.

## Sharded EP saves

`save_sharded_ep: true` skips the gather, which makes checkpointing a very large
model faster. Run `halo run merge-ep-shards` before the checkpoint can be used;
the merged directory carries every rank's optimizer shard, so it also resumes
exactly on the topology that wrote it.
It needs one EP group spanning all ranks, no CP, ETP or expert LoRA, a shared
filesystem across nodes and a supported family, all checked at startup
([full list](../agent-docs/reference/checkpoints.md#expert-parallelism-ep-eptp-epcp) ↗).

## Resume

Set `resume_from_checkpoint` to a checkpoint directory, or to `true` for the
newest complete one in `output_dir`, and launch the same training script again.
The training script restores the weights, so resume through it, not through a
hand-built model.

| Situation | What happens |
| --- | --- |
| Same topology fingerprint: world size, every parallel size, the layout knobs, the optimizer class | exact resume: weights, optimizer state, LR schedule and step |
| Another world size, HSDP, TP or CP layout, in a run without EP, ETP or PP | the optimizer state is remapped: weights, optimizer state, LR schedule and step |
| Any other difference in the fingerprint, or a save with `save_only_model: true` | warm restart: weights and LR schedule, fresh optimizer moments |
| The optimizer restore fails (a truncated shard, a CUDA OOM, the optimizer half of an interrupted save) | every rank stops, naming the cause; `allow_optimizer_warm_restart: true` accepts fresh moments |
| `resume_from_checkpoint: true` and a step directory lacks `trainer_state.json` (written last) | that save never completed: it moves to `output_dir/_incomplete_checkpoints/` and the newest complete one resumes |
| An explicit path to an incomplete directory, or an `output_dir` whose step directories are all incomplete | raises |

Under PP a checkpoint with optimizer shards resumes only on the topology and layer
split that wrote it: a changed fingerprint or a failed restore raises, even with
`allow_optimizer_warm_restart: true`. To start fresh moments there, delete every
`optimizer_shard_*.pt` and `optimizer_meta.pt`.

A save is safe to interrupt: `save_total_limit` never deletes a checkpoint
before its successor is complete. LoRA runs restore the adapters onto the base,
and MoE router-balancing state is restored automatically. Checkpoints from Halo
1.1.0 and later resume on this release; merge a sharded EP save first. A PP
checkpoint that Halo 1.3.0 or earlier saved at a `pipeline_parallel_size` of 3
or more can hold a layer split other than the default's: resume it with the
`pipeline_split` the error prints.
`load_best_model_at_end` is refused on a full fine-tune under CP, on an MoE with
EP layers, and under TP with several replicas
([full mechanics](../agent-docs/reference/checkpoints.md#resuming-training) ↗).

## Per-node PP saves

On per-node storage (`DIST_OUTPUT_SHARED_FILESYSTEM=0`) a PP save leaves each
node only its own stages' parts and its own ranks' optimizer state. Each node
resumes from its own directory while the topology and node ranks stay the same.
To load, serve or upload the result, copy every node's directory onto one host
and merge them:

```bash
halo run merge-pp-stages --input_dir /copies/node0/checkpoint-500 \
    /copies/node1/checkpoint-500 --output_dir /models/merged
```

The merge refuses a missing part or optimizer shard, and the merged directory
also resumes on the same topology
([Per-node export](../agent-docs/parallelism/pipeline-parallelism.md#per-node-export) ↗).

## Post-processing tools

All run as `halo run <tool> <flags>`; `halo run <tool> -- --help` lists the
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

The tools write to a new directory (only `reset-sinks` takes `--in_place`) and
reject a sharded EP save until `merge-ep-shards` has run. Only `merge-ep-shards`
and `merge-pp-stages` carry the optimizer shards. Flags and input guards:
[Scripts reference](../agent-docs/reference/scripts-reference.md#post-training-scripts) ↗.

## Serving the result

A gathered checkpoint loads with `from_pretrained`. vLLM and SGLang serve it
only where the pinned engine reads that family's layout:

- **No serving path:** Mistral4, Ring and Muse Spark on either engine (neither
  registers their architecture), and on SGLang Zaya, whose loader reads a layout
  the export does not carry.
- **This repo's images only:** Qwen4-35B-A3B. Each image serves the composite
  release, so run `reattach-vision-tower` on a text export first
  ([Qwen4](../agent-docs/models/qwen4_exp.md#environment-grpo-on-vllm) ↗).
  `merge-peft-adapters` folds a LoRA adapter at a higher precision than the
  push to the rollout server did, so on Qwen4 the merged export's served
  log-probs sit about 0.06 nats per token from that server's
  ([details](../agent-docs/optimization/peft.md#online-rl--rollout-server-weight-sync) ↗).
- **Adapters only:** an Inkling 2 run over the packed release saves adapters and
  has no gathered export. `export-engine-adapter` writes a saved adapter
  (attention, or attention and experts) as the directory vLLM's Inkling 2 image
  loads by path over the release
  ([Inkling 2 → Serving a saved adapter](../agent-docs/models/inkling2.md#serving-a-saved-adapter) ↗).
- **Untested:** Zaya on vLLM's generic transformers backend, Ling 3.0, Inkling,
  GLM-5 Next and, after `unfuse-moe-experts`, DeepSeek-V4. The
  exports use the hub's names, but no engine has served one.
- **Every other family** serves its normal save as is, except a Cohere2 MoE
  (Command A+) EP save on SGLang: rewrite it with `unfuse-moe-experts` first. A
  `text_only_model` export of Nemotron 3.5 Super VL serves after
  `reattach-vision-tower`.
- **What has served:** on 1.2.0, one-step RL exports of Qwen3.6-35B-A3B and Gemma 4,
  an MTP head fit of Qwen3.6-35B-A3B and untrained exports of Nemotron 3.5 Super VL
  (reattached) and Lightning on both engines, and an MTP head fit of GLM-4.7-Flash
  on vLLM, each on short prompts. On 1.3.0rc2, vLLM's Inkling 2 image served the
  converted adapter of a 30-step Inkling-2-Small SFT run.
- **Fused experts on a per-expert-only loader** are refused or dropped without
  an error. Rewrite such a checkpoint with `unfuse-moe-experts` first; the result
  is the hub's own layout
  ([per-engine loaders](../agent-docs/reference/checkpoints.md#serving-on-vllm--sglang) ↗).
- **Sharded EP saves** need `merge-ep-shards` first, and per-node PP saves
  `merge-pp-stages`.
- **LoRA runs** serve as base plus adapter, or merged
  ([A LoRA adapter on vLLM](#a-lora-adapter-on-vllm)).

Serving during training, for the RL methods, is
[Rollout Servers](rollout-servers.md).

### A LoRA adapter on vLLM

vLLM serves a LoRA adapter beside the base it was trained on, so one server
answers for both. Start it from the
[vLLM image](rollout-servers.md#start-a-vllm-server) of your Halo release, here
for a Qwen3-VL adapter trained with `lora_r: 64`:

```bash
vllm serve Qwen/Qwen3-VL-4B-Instruct \
    --enable-lora --max-lora-rank 64 --lora-modules my-adapter=/path/to/checkpoint-500 \
    --enable-auto-tool-choice --tool-call-parser hermes
```

- Send `"model": "my-adapter"` to run the adapter, and the base's name to run
  the base.
- vLLM loads the base at the Hub's default revision and ignores the `revision`
  your adapter records in `adapter_config.json`. Pass that commit with
  `--revision` to serve the base you trained on.
- If your run set `chat_template`, add
  `--chat-template /path/to/checkpoint-500/chat_template.jinja`. vLLM renders
  with the base's template otherwise and never reads the one beside your
  adapter. The file renders requests for the base's name too, so serve the
  base from a second server if it needs its own template.
- `--max-lora-rank` defaults to 16 and takes only some values, so set it to
  your `lora_r` or the next one up: `lora_r: 24` needs 32
  ([values](../agent-docs/reference/checkpoints.md#lora-adapters-on-vllm) ↗).
- The tool parser depends on the family
  ([Tool parsers](rollout-servers.md#tool-parsers)). Qwen3-VL writes its calls
  in the `<tool_call>` form that `hermes` reads.

If vLLM cannot load your adapter, the server stops at startup. On a vision
model, `lora_target_modules: all-linear` adapts the vision tower too, and vLLM
applies the tower's adapters only under its experimental
`--enable-tower-connector-lora`. Without it the tower runs its base weights
and nothing fails. A GPT-OSS adapter trained with `reset_sinks: true` runs
over the base's live attention sinks. In each case, merge the adapter with
`merge-peft-adapters` and serve the merged directory
([what vLLM refuses or skips](../agent-docs/reference/checkpoints.md#lora-adapters-on-vllm) ↗).
The Ministral 3 LoRA recipe sets `lora_target_modules` on the language model
alone, so its adapter stays off the tower.

To score a vision model on training rows, convert their image parts first.
The server answers HTTP 400 to the image part a training row holds
([conversion](../agent-docs/data/dataset-formats.md#training-rows-on-a-chat-server) ↗).

## Uploading to the HuggingFace Hub

Upload a final model yourself. A gathered checkpoint is a plain HF model
directory, so the standard Hub CLI works:

```bash
hf auth login          # once, or set HF_TOKEN
hf upload my-org/my-model checkpoints/sft-qwen3-4b-ultrachat/checkpoint-1000
```

Upload the checkpoint directory (or a converted copy), not the whole
`output_dir`, and leave out its training state, or it goes public with the
weights:

- `trainer_state.json` and `scheduler.pt`;
- `optimizer*` and `rng_state*`, unless the run set `save_only_model: true`;
- `router_balancing_biases.pt` (bias balancing);
- `moe_expert_token_counts.json` (MoE runs that log expert load or balance
  with a bias);
- `reference_logps.pt` (DPO/KTO `precompute_ref_log_probs`, or offline GRPO full
  fine-tuning at `kl_beta > 0`);
- `prefetch_pending-*.pt` (async GRPO, on every rank): with prefetch on, the
  drawn but untrained prompts, answers included;
- `resume_adapter/` and `resume_adapter.json` (`merge_expert_lora_on_save` or
  embedding LoRA).

For a LoRA run, upload the adapter directory, or merge it with
`merge-peft-adapters` for a standalone model. The adapter records the Hub commit
of its base, and the merge reads the base at that commit; `--base_revision`
names it for an adapter that records none. Load an uploaded adapter with
`PeftModel.from_pretrained`.

The inherited `push_to_hub` / `hub_strategy` upload is not tested end to end. It
pushes `log/run.log` and, for online or async GRPO, the `completions/` prompts
along with the model files, and `hub_strategy: checkpoint` or `all_checkpoints`
also uploads training state
([details](../agent-docs/reference/checkpoints.md#interrupted-saves) ↗).

### Model card

Every checkpoint Halo writes holds a `README.md` model card tagged `halo`, so the
upload lists under that Hub tag. Before you publish, fill in its body and replace
a local-path `base_model` with the Hub id.

Shard layouts, merge flags and the full resume mechanics:
[Checkpoints](../agent-docs/reference/checkpoints.md) ↗ ·
[Model Merging](../agent-docs/reference/model-merging.md) ↗.
