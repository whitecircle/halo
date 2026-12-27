# Checkpoints and Training Resume

Saving and resuming live in `halo/checkpoint/parallel/`.

The trainer's `save_model()` builds a `CheckpointContext` from explicit trainer fields, through
`CheckpointingMixin._checkpoint_context`, and passes it to `save_checkpoint()`. That function writes the
tokenizer and then runs the first saver that its `select_checkpoint_saver()` ladder matches. Every saver
takes `(ctx, output_dir)`.

On resume, `load_resume_weights()` restores the weights, or leaves them to the base Trainer's own load.
`OptimizerShardStore` restores the per-rank optimizer shards, and `sidecars.py` restores the LR scheduler
and the router balancing biases.

The **save rank** follows the output side of the filesystem declaration, which is
`DIST_OUTPUT_SHARED_FILESYSTEM`, falling back to the `DIST_SHARED_FILESYSTEM` umbrella (default shared).
If the output FS is shared, only global rank 0 writes. If it is not, each node's local rank 0 writes its
own copy.

| Mode | Saver | Which rank saves | Collective |
|------|-------|------------------|------------|
| **PEFT adapters** | `save_peft_adapters` — adapter weights only ([PEFT saving](#peft-lora-saving)) | Save rank | `full_tensor()` of DTensor adapters |
| **[PP / PP+EP](../parallelism/pipeline-parallelism.md)** | `save_pp_checkpoint` — each stage writes its own complete tensors | one writer per stage (`stage_local_rank == 0`; per node on a non-shared FS) | world-wide index exchange |
| **Expert LoRA** (adapter-only) | `save_expert_lora_adapters` — the gathered grouped adapters | Save rank | EP all-gather |
| **EP** (incl. ETP, EP+CP, EP+TP) | `save_ep_gathered_checkpoint` | Save rank, plus each node's first rank on a shared FS (striped, see below the table) | EP all-gather (+ `full_tensor()` under TP) |
| **EP sharded** | `save_ep_sharded_checkpoint` — each rank writes its expert shard | All ranks | `combine_across_ranks` (gather to rank 0, broadcast back) |
| **CP** | `save_cp_checkpoint` — remap Ulysses wrapper keys to HF paths | Save rank | `full_tensor()` |
| **TP** (HF-native or selective) | `save_tp_checkpoint` rebuilds the DTensors, then all-gathers the hand-sliced GptOss `sinks`, which the parameter walk skips because it would write this rank's slice under the same key | Save rank | `DTensor.full_tensor()` |
| **FSDP2** (plain torchrun DP) | `save_fsdp2_checkpoint` — stream the gathered chunks | Save rank | `full_tensor()` |
| **Single-GPU / DDP holding an [external table](#external-tables) or an MTP head's trunk copy** | `save_unsharded_checkpoint` — stream the whole model, tables included | Save rank | None |
| **Single-GPU / accelerate** (no EP layers) | no saver (the ladder returns `None`) → HF Trainer default | Main process | None |

The rung is chosen based on the built model, not on the configured sizes, so a model with EP layers takes the
EP rung even when `ep_size == 1`, where the experts are replicated and FSDP2-sharded. This is true for all
trainers.

`EmbeddingTrainer` runs the same ladder. It re-points the checkpoint context from the `SentenceTransformer`
`nn.Sequential` to the `auto_model` backbone, and then the ST pipeline config is written next to the
checkpoint.

Its LoRA is injected in place and is not a `PeftModel`, so the PEFT rung never sees it. Saving a LoRA
therefore skips the ladder. It writes the tokenizer through the same `save_tokenizer`, folds the adapter into
each tensor as it is gathered and streams the result through `stream_gathered_checkpoint`.
[Embedding — Saving](../training-methods/embedding.md#saving) explains how a LoRA run and a full fine-tune
resume.

Every gather is a collective, so all ranks run it, but only a writer copies the result to host memory. The
writer is the save rank, or the writer that owns the chunk under an EP stripe. The other ranks only run
`materialize_dtensor`. Under EP, the same `retain` flag also skips the layout assembly in
`EPGatherMixin.gather_layer_state_dict` for them, so a node holds one writer's copy instead of `gpus_per_node`
× model.

Every gathered save streams through `stream_gathered_checkpoint`. FSDP2, CP and TP stream one
conversion-closed chunk (a decoder layer) at a time. EP streams its non-expert tensors, then each MoE layer as
it is gathered. The writer holds at most one chunk, the shard it is filling and one shard per background write
thread (`HALO_CHECKPOINT_WRITE_THREADS`), so host memory stays well under 1× model
([computed peaks](../parallelism/expert-parallelism.md#checkpointing)).

By default each part is written in line. If you set a positive thread count, the finished parts are written on
that many threads while the next chunk is gathered and converted. The bytes on disk are the same at any thread
count.

A failed part write is raised on every rank, through the stream's deferred guard or the finalize's, and no
write outlives the save that started it. If a write fails while the save is already raising another error, the
write failure is logged beside that error.

**Striped writers.** Striping the write adds no collective. Every rank in the EP group already has the whole
layer after an EP layer's all-gather, and `retain` only decides which rank copies it to the host.

On a shared output filesystem, `WriterStripe` (in `halo/checkpoint/parallel/writing.py`) makes the first rank
of each node that node's writer. You can set `HALO_CHECKPOINT_WRITERS_PER_NODE` to use more writers per node.
Chunk 0 goes to the save rank and contains the non-expert tensors, the tied embeddings, the MTP trunk copies
and the external tables. The later layers are assigned to the writers in a round robin. Each writer writes to
its own part prefix (`stripe_writer_part_prefix`) and closes its parts. The save rank then joins the fragments
(`merge_streamed_parts`, which refuses a key that two writers claim), renames all of the parts to HF's names
and writes the index last, so `trainer_state.json` still commits after every part.

A striped checkpoint has the same tensors and loads the same as a single-writer checkpoint. Only the part
boundaries are different (one short trailing part per writer). Striping assumes that all the EP groups hold
equal copies, which is what training maintains.

With per-node storage (`DIST_OUTPUT_SHARED_FILESYSTEM=0`) there is still one writer per node, and with
`HALO_CHECKPOINT_WRITERS_PER_NODE=0` the save rank is the only writer. The FSDP2, CP, TP and PP savers do not
stripe and keep their single writer. The PP saver already writes one shard per stage.

The tokenizer is written once per save, before the weights are (`save_tokenizer`). So if a save is stopped
after it has written the index that names the weight files, you can already load the checkpoint along with its
tokenizer. If the tokenizer write fails, it raises on every rank.

When the count is known and all parts have been written to disk, the streamed parts are renamed to HF's own
`model-{i}-of-{n}`. You can then load the checkpoint with `from_pretrained`, and it is read exactly the same
as a checkpoint saved by `save_pretrained`. The streaming writer flushes a block before it writes an oversized
tensor, so its part boundaries, file count and key-to-file mapping can differ from those of HF's splitter, but
both load the same.

## The four on-disk layouts

You can tell them apart by looking at `model.safetensors.index.json`, not the filename. The per-rank
layout has a `metadata.format` marker, which `is_ep_sharded_checkpoint` reads. Each safetensors file
header also has a `format: "pt"`, but that only names the container format.

| On-disk layout | Files | Produced by | Index marker | Loadable? |
|---|---|---|---|---|
| **Single file** | `model.safetensors` | any gathered save under the shard threshold | *(no index)* | Yes |
| **Gathered HF-sharded** | `model-00001-of-000NN.safetensors` + index | any gathered save over the threshold, which is the default for production-size models | none | Yes |
| **PP per-stage** | `model-pp00000-of-00004-00001.safetensors` — one or more parts per stage + merged index | `pp_size > 1` | none | Yes on a shared output FS; per-node directories `merge_pp_stages.py` first |
| **EP per-rank sharded** | `model-00000-of-000NN.safetensors` (`.shard_{rank}` keys) + index | `save_sharded_ep: true` | `format: "ep_sharded"` | No — `merge_ep_shards.py` first |

`save_max_shard_size` ([default](configuration-reference.md#model-checkpoint-and-from-scratch-flags)) bounds
the parts of the **gathered** writers. A per-rank EP save writes one file per rank regardless of it, and logs
that it does. The after-training tools have their own `--max_shard_size` flag to control the size of their
output ([Scripts](scripts-reference.md#post-training-scripts)).

The per-rank EP layout contains partial tensors, so every loader detects the marker and refuses the directory,
telling you which script to merge it with. Every after-training tool also refuses a per-rank directory that
never got its index, which it detects by the `.shard_N` keys in the file headers
([input guards](scripts-reference.md#input-guards)).

The PP layout has no marker, because it is not a per-rank format. Each stage writes complete tensors under the
hub names. To get those names, it takes the names of the unsplit model (`stage.global_parameter_name`, with EP
experts re-exported through their family gather) and reverts them with the load conversions that it
snapshotted at its build, the same way the EP-gathered save works ([Serving](#serving-on-vllm--sglang)).

To let the writers stream concurrently into one directory, each stage owns a filename prefix derived from its
`pp_rank`. The index exchange then gathers the weight-map fragments to rank 0 and broadcasts back the merged
map and the collision verdict. If two stages claim the same key, it raises on every rank.

On a per-node output filesystem, each node has a directory with the full index, but only the parts of its own
stages. Every tool refuses to work with such a directory and tells you which parts are missing, until you
merge the directories from the nodes with `merge_pp_stages.py`
([Per-node export](../parallelism/pipeline-parallelism.md#per-node-export)).

## What gets saved

| File | `save_only_model=false` | `save_only_model=true` | Purpose |
|------|:-:|:-:|---------|
| `model.safetensors` (or sharded + index) | Yes | Yes | Weights, a trained [MTP head](../optimization/mtp-heads.md#checkpoints) under its release keys included |
| `config.json`, `tokenizer.*` (full processor for VLMs and for RL runs on a multimodal checkpoint, whose `processing_class` stays the tokenizer) | Yes | Yes | Architecture config + `processing_class` |
| `generation_config.json` | Yes | Yes | Sampling defaults, stop strings and the custom `eos_token_id` set, for a generative model only. `save_model_config` pairs it with `config.json`. `PretrainedConfig` does not carry it, so a save that writes only `config.json` serves with defaults. |
| `trainer_state.json` | Yes | Yes | Step count, epoch, loss history, a `token_sources` run's mix fingerprint ([Pre-training](../training-methods/pretraining.md#training-from-datatrove-token-folders)) and the pin of a cached-target distillation run's cache ([Teacher distillation](../training-methods/distillation/teacher-distillation.md#cached-teacher-targets)). This file is published last ([Interrupted saves](#interrupted-saves)) |
| `optimizer_shard_XXXXX.pt` | Yes | No | Per-rank optimizer shard, for every torchrun sharded mode. Under multi-group EP, only the lowest rank in the replica group holds the replicated (FSDP-ignored) expert state, and the rest of the replica group read it from that shard. |
| `optimizer_meta.pt` | Yes | No | Topology fingerprint gating exact resume, and the table of what each shard holds that a [remap](#resuming-under-another-layout) reads |
| `scheduler.pt` | Yes | Yes | LR scheduler state, saved in every mode so that resuming the run continues the schedule |
| `router_balancing_biases.pt` | Yes | Yes | Router balancing biases of a bias-update run, written only when the model holds some, restored on resume ([The balancing sidecar](../training-methods/callbacks.md#the-balancing-sidecar)) |
| `moe_expert_token_counts.json` | Yes | Yes | Per-layer, per-expert routed token slots since the run's first step, continued on resume ([Callbacks](../training-methods/callbacks.md#expert-token-counts-over-the-run)) |
| `reference_logps.pt` | Yes | Yes | Frozen per-split reference scores: DPO/KTO `precompute_ref_log_probs` columns and offline GRPO raw completion-token log-probs. Resume validates token digests, row counts and reference settings before attaching them ([DPO](../training-methods/preference/dpo.md#resuming-a-precompute-run), [Offline GRPO](../training-methods/grpo/offline.md#reference-model)) |
| `rng_state_<rank>.pth` | Yes | No | Per-rank RNG state (`rng_state.pth` single-process) |
| `prefetch_pending-<rank>-of-<world>.pt` | Yes | Yes | Written by every environmental GRPO rank. It holds the rank's layout, its pending prompts, the halting counters and, inside a round, the [scored batch and its position](../training-methods/async-grpo/setup.md#prefetch-across-a-resume) |
| `resume_adapter/`, `resume_adapter.json` | Yes | Yes | `merge_expert_lora_on_save` and embedding LoRA only: the unmerged adapter the merged checkpoint resumes from, and the marker that says so ([Merge-on-save checkpoints](#merge-on-save-checkpoints)) |
| `training_provenance.json` | Yes | Yes | GptOss adapter saves only: whether the attention sinks were live or neutralized ([PEFT saving](#peft-lora-saving)) |
| `lowp_training.json` | Yes | Yes | A low-precision run only: every `lowp_*` setting and `moe_backend`, removed by a later bf16 save into the same directory. A resume under other values is refused before the model loads. `quantize_to_lowp.py` refuses an export off its scope and names its activation mode and backends in the manifest, and a model merge, adapter merge or vocabulary patch drops it ([Activation precision](../optimization/low-precision-moe-kernels.md#activation-precision)) |

`optimizer.pt` is never written by a torchrun sharded mode (FSDP2, pure TP). The optimizer state is sharded
per rank there, so the base Trainer's copy would be the save rank's own state a second time. In these modes
the mixin writes `scheduler.pt` itself. It does not intercept plain `accelerate launch` DDP, where the base HF
Trainer writes `optimizer.pt` and keeps it.

A dropped residual scalar would corrupt its layer on reload, so every gathered save writes the persistent
buffers along with the parameters. That includes Gemma4's `layer_scalar` and the vision `std_scale` and
`std_bias`. The save also reconstructs the neutralized GptOss attention `sinks`, which FA2 fine-tuning removes
from `named_parameters()`. Non-persistent buffers (rotary caches, attention masks) are recomputed on load.

The EP, TP and FSDP2 gathers all use one `persistent_buffers()` helper, while CP gets the set through the
wrapper's `state_dict()`. Since the buffer leg is collective too, the FSDP2, TP and CP gathers share one
preamble that runs it on every rank.

A training checkpoint (`checkpoint-N`, `CheckpointContext.training_checkpoint`) saves every tensor in its
live dtype, while the `save_model` export casts everything to bf16 except normalization parameters, the live
router-balancing tensors and the family's fp32 pins.

If you have fp32 masters (`fp32_router`, `fp32_experts`, `fp32_non_ep_params`) or fp32 adapters, they
therefore take 4 bytes per element in a checkpoint. With `fp32_experts`, the experts in an MoE checkpoint
take twice the bytes. Every checkpoint start restores these tensors at FP32, regardless of the parallelism
mode ([Load precision](../models/README.md#load-precision)). A BF16 export cannot recover the precision it
discarded.

The DPO/KTO and offline GRPO scores are written by `ReferenceLogpsMixin` on the filesystem-aware save rank,
and that save is only complete once the file and its parent directory have been synced. An unchanged
checkpoint hardlinks the immutable file, or copies it where links are unavailable. If a write fails, the
ranks rendezvous on the failure before rotation can remove the previous complete checkpoint. See the
[reference contract](../training-methods/grpo/offline.md#reference-model) for offline GRPO's ragged payload
and how it is recovered.

Every file that Halo's writers create gets `0o666` under the process umask, and a file copied from a source
keeps the source's mode. `link_or_copy_file` carries an unchanged file into another directory, hard-linking it
where the filesystem allows and otherwise copying it, preserving the mode and mtime. It replaces an existing
destination and never writes through it. It also refuses a destination that is the source's own entry, reached
by another path.

safetensors creates its files `0600`, so every safetensors writer goes through `save_safetensors_file`. A
`save_pretrained` writer is followed by `apply_umask_mode` on its weight file, or on the directory it owns,
including each sentence-transformers module folder (`2_Dense/`, `2_Router/query_0_Dense/`). `apply_umask_mode`
reads the mode off a probe file, so a default ACL applies too.

Staging and durable publication are in `halo/checkpoint/atomic.py` (`staged_file` for one file). An export
copy leaves out every unpublished file from an interrupted save. That means a staged write's stage, the
withheld `.trainer_state.json.uncommitted`, and the `.<name>.<uuid hex>.tmp` spelling.

If a write fails, every rank raises. There is no fallback to `pytorch_model.bin` for gathered saves.

The only thing that is gated on the model having a config is writing the config itself. A model
without a config still gets its normalized weights saved in safetensors.

### External tables

An external table is a frozen table that a module keeps outside of its state, for example the
[n-gram table](../models/qwen4_exp.md#n-gram-table) in Qwen3.8-Flash-Next (`ExternalTable`, in
`halo/models/external_tables.py`). Because it is neither a parameter nor a buffer, the gathered writer writes
it separately, after the streamed weights and before the index (`halo/checkpoint/external_tables.py`). With
background part writes, it is written while the last parts are still being written, and the index waits for
all parts.

The parts of a table are written to files that only contain tables, named `model-tableNN-*.safetensors`. The
keys in these files are named `<module path>.<part key>`, and transformers concatenates those keys when
loading. A save that includes a table always has an index. Its streamed part is never named
`model.safetensors`, because `from_pretrained` would read that file in preference to an index.

Under pipeline parallelism, each stage's tables are written by that stage's writer, but the keys are the same
ones the unsplit model would use (`checkpoint_name=global_parameter_name`). The files have the stage's part
prefix in their names (`model-ppSSSSS-of-PPPPP-tableNN-*`), so no two stages' table files share a name. On
load, the stage-aware loader attaches a stage's table by the same unsplit keys, so a stage that starts past
layer 0 reads the table for its own layer.

On its first save, a process writes the table from the views it was attached as. If the table was attached
from the table-only files of a checkpoint, the first save links those files instead. For every save after
that, the process hard-links the table files from the previous save, or copies them if the filesystems are
different (`link_or_copy_file`).

The base Trainer's `save_pretrained` state dict does not contain the table, so a model that the gathered
writer would not otherwise save (one process, or DDP without EP layers) goes through
`save_unsharded_checkpoint`. The family patch refuses a direct `save_pretrained` (`reject_state_dict_save`),
and the sharded EP save refuses a model that holds a table too. Under accelerate-managed FSDP, the base
Trainer owns every save, so at construction the trainer refuses a model that holds a table, unless it is
training adapters (`reject_unsaveable_external_tables`).

The table is attached from the directory the loader read the weights from. For a Hub id, that is the snapshot
of the agreed source. The model's config only records the Hub id, and no revision, so the policy loaders, the
trainer-path load, and a frozen reference or teacher load that agreed its source all pass the directory to
`finalize_loaded_model`.

A model loaded from a Hub id outside those paths is refused. A model built with random weights
(`init_from_scratch`) is refused before it is built (`reject_random_init_tables`), because only a checkpoint
has the frozen table.

### Exported `config.json`

Every config write goes through `finalize_exported_config` at the end. That function (in `halo/checkpoint/config_export.py`) owns the whole contract, and a path that only does part of it produces a directory that trains and reloads, but that the merge tools or the pinned server refuse. It rewrites the written `config.json`, and then it tags the model card ([Hub model card](#hub-model-card)):

- **The `model_type` restore** (`restore_model_type`) writes the live `model_type` back into the config for a vendor config class (Bailing/Ling) that does not declare one. Without this, no reader that is keyed by model type can tell which family the model is, including the shard merge and the hub renames. Every Halo writer runs it, but transformers' own `save_pretrained` of such a model does not. If you start a run from such a save, it finds no family spec, and you have to write the release's `model_type` into its `config.json` by hand, as the low-precision expert refusal tells you to do.
- **The source checkpoint's own schema** is kept for a family that an engine can only read in the source's spellings, not in the ones transformers writes (`exports_source_config_schema`, Step-3.7 Flash and Nemotron-H). The source is the checkpoint the model was loaded from, so a resume, or the output of `patch_vocab.py`, carries the schema on. If the source is on the Hub, it is read at the commit the weights were read at. `export_source_config_schema` takes the values that the run changed and writes them under the spelling the source already used, whether that is the key itself, its `attribute_map` alias or its `_legacy_field_names` alias. It also copies in the `auto_map` modules, transitively. After that, it re-parses the rewritten config and compares it with the live one. If the source schema swallowed a change, it raises, but a field that the class does not hold, such as the Trainer's `use_cache` on Nemotron-H's composite, does not count as a change. A source of the same `model_type` in transformers' causal mapping (Nemotron 3.5 Lightning) does not need an `auto_map`, because stock `from_pretrained` and vLLM both read it through transformers' class, and SGLang reads it through its own. Its schema is carried over with no modules to copy. Any other source with no `auto_map` causes a warning, and the export keeps transformers' own schema. If the source has a different `model_type` (a text-only load of a composite), the export keeps transformers' schema as well, but without a warning.
- **The `auto_map` trim** drops any entry that points to a module that isn't in the directory. These
  entries come from an in-library load, which serializes the `auto_map` from the hub without copying the
  code, as Laguna's does without `trust_remote_code`. Entries that point to modules in other repos in the
  format `repo--module.Class` are left alone.
- **The aux `auto_map` carry** (`carry_aux_auto_map_modules`) copies the remote-code modules that the
  directory's processor and tokenizer configs name, from the source checkpoint at its read commit. If a
  module is not present in the source, it only warns.

The rest of `config.json` is how the config is serialized by transformers. For example, the full-attention
geometry of [Gemma 4](../models/gemma4.md#export) is written as `per_layer_config`.

The parallel saves (`save_model_config`) and the trainer's base-save fallback both serialize the config inside
`config_export_ready`. Just before the write, it restores some values that configure the run and not the
artifact: the balancing strategy's zeroed `router_aux_loss_coef`, forced `output_router_logits` and toolkit
stamp. Writing them as they are would destroy the hub's aux coefficient for later stages. In addition, it
lifts out every key that starts with `_halo_` (`TOOLKIT_STAMP_PREFIX`), whether or not the key was recorded.
These are the applied Liger config, the CP fused-loss flag, the resolved sinks reset and the router-logits
forced-off mark. Some of these are not recorded, because the loader stamps the config before
`from_pretrained`, which hands the model a deep copy of it.

A `config.json` that was serialized by some other writer can still contain stamps, and transformers reads them
back as live attributes. So every load removes them (`drop_toolkit_stamps`) before the run stamps its own. The
policy and frozen-model loaders do this from the config they read first, `from_pretrained_verified` does it
from a config the load reads from the checkpoint itself, and the default embedding path does it from the
backbone that sentence-transformers loads.

If you add a writer that serializes the config of a training run, it also needs to use `config_export_ready`,
because `finalize_exported_config` does not apply it.

The gathered save also reconciles `tie_word_embeddings`. In distributed training, the two halves of a tied
pair can diverge, because they are sharded independently by FSDP2, and FLCE trains `lm_head` directly. A
merged save also keeps a `modules_to_save` copy of one of the halves, and the other half then has its own key,
since the original is dropped.

A single copy that is used for both halves is written once, and they stay tied. But if `lm_head` and
`embed_tokens` differ in the save, matched by key suffix, the config is written with
`tie_word_embeddings: false` on every level where it is declared (`untie_word_embeddings`), and the trained
`lm_head` is used on reload.

## Hub model card

Every checkpoint Halo writes, including tool conversions, gets a `README.md` card tagged `halo` (`HUB_TAGS` in
`halo/checkpoint/model_card.py`). The tag is added in `finalize_exported_config` (full-model writes),
`copy_checkpoint_aux_files` (exports that are built from a source directory), `save_peft_adapters`,
`save_expert_lora_adapters`, the checkpointing mixin's `create_model_card` (the card TRL writes per
checkpoint) and the SentenceTransformer's `model_card_data`. A new writer has to end in one of the first two,
or call a tagger itself.

`tag_model_card` changes only the `tags` value of a card that already exists. It re-dumps the metadata block,
so any YAML comments and flow style are lost. If the metadata is malformed, it raises, which causes the save
that called it to fail. The export finalizers and `reset_sinks` call `tag_exported_model_card` instead, which
leaves a malformed card untagged with a warning.

A fresh card in an adapter directory that stock PEFT can load also gets `library_name: peft` and a Hub
`base_model`. If a card already exists, its `base_model` is left alone. PEFT's own card, which is what the
single-GPU and DDP adapter saves write, can name a local path. The Hub refuses that, so you have to replace it
with the Hub id before uploading.

The four trainers that directly extend `transformers.Trainer` are SMPO, offline GRPO, classification
and teacher distillation. Under `push_to_hub: true`, they do not push a card to the root of the repo,
because `Trainer._push_from_checkpoint` copies only the model files into `output_dir`. If
`hub_strategy` is `checkpoint` or `all_checkpoints`, the checkpoint directory is also pushed, but its
card is only in that subfolder.

## Serving on vLLM / SGLang

You can load a gathered checkpoint as-is with stock `from_pretrained`, because it is a standard HF checkpoint.
Live RL weight sync covers fewer families
([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

Both engines build the composite's processor at startup and raise if there are only tokenizer files. The
export of a multimodal checkpoint therefore carries its processor. The RL trainers have a tokenizer as
`processing_class` (TRL's would take a processor for an image run), so their saves write the checkpoint's
processor next to the tokenizer (`load_export_processor`).

Every writer saves with the names that transformers' own `save_pretrained` would write, which is the reverse
of what the load converted.

transformers reads several hubs through renames that its module tree drops: the `vision_model` level on a
SigLIP tower (Command A+, LFM2-VL), the legacy llava prefixes on Mistral 3, and the vendor namespaces
(Inkling's `model.llm.*`, GLM-5 Next's `hc_attn_*`, Step-3.7's `moe.*` and DeepSeek-V4's `attn` and `ffn`
names). The load records the conversions that it makes, and each writer reverts them (`conversions_to_revert`
in `halo/checkpoint/hub_layout.py`). If the model was built from its config, or by the lazy loader, there is
no such record, so the model reverts the mapping that is registered for its family. The same happens if the
load dequantized fp8 or MXFP4 weights. That mapping does not include the decode that the lazy loaders do for a
native MXFP4 gpt-oss release, which is never reverted.

For that release, a save writes each expert projection as a single bf16 `<proj>` tensor instead of
`<proj>_blocks` and `<proj>_scales`, because the load drops the `quantization_config`. Stock `from_pretrained`
reads this with no quantizer ([GPT-OSS](../models/gpt-oss.md#configs)). A static-FP8 Mistral Small 4 release
loads the same way. A save writes each of its weights as a single tensor, with no `_scale_inv` next to it, in
the dtype of the run: bf16, or fp32 for the masters that `fp32_non_ep_params` keeps
([Mistral4](../models/mistral4.md)).

The gather owns the layout of the experts, so the EP-gathered save and the RL weight sync leave only the
per-expert merges out of the revert (`export_conversions`). If a revert fails, the save fails on every rank.
Otherwise, a chunk that was written under module names would leave two layouts in the same checkpoint.
vLLM 0.32.0 raises on a SigLIP tower key that is missing its `vision_model` level.

**Un-fuse experts.** Most hub checkpoints are stored per-expert, but transformers keeps MoE experts fused in
memory (`experts.gate_up_proj` / `experts.down_proj`), so `from_pretrained` fuses them on load. Qwen3.5/3.6,
Qwen3.8-Flash-Next and Zaya already ship the fused pair.

A writer without an EP layer, or the base-Trainer save, writes the layout the model was loaded from. If the
model has no record of that, it reverts through the mapping of its family, which is per-expert for
Qwen3.5/3.6.

For an EP-gathered save, the layout is the one the family spec declares (`MoEFamilySpec.expert_layout`,
`halo/models/moe/family_specs.py`). The default is `FUSED`, the fused pair. DeepSeek-V4 and Cohere2 MoE keep
that default, even though their hub checkpoints are per-expert. If the spec declares a per-expert layout
(`FUSED_SPLIT_PER_EXPERT` or `SEPARATE_GLU`), the save writes the same per-expert names as the hub. So the
family's gathered saves, its sharded saves after they are merged with `merge_ep_shards.py`, and its weight
sync need no rewrite. A fused checkpoint of the family still loads as is, and `unfuse_moe_experts.py` can
un-fuse it. A reload into a built model maps any of these layouts back
([Resuming training](#resuming-training)).

The only case where you have to rewrite a fused checkpoint is a per-expert-only serving loader. Use
`scripts/after_training/unfuse_moe_experts.py` for that. Step-3.7 Flash does not need it, because its
EP-gathered save lands in the per-layer-stacked `moe.*` namespace that the hub uses
([Step-3.7](../models/step3p7.md#checkpoint)).

| Serving loader | Families | Fused `gate_up_proj` / `down_proj` |
|---|---|---|
| vLLM 0.32.0 `RoutedExperts` | Qwen3.5/3.6, Gemma 4, Cohere2 MoE ([Command A+](../models/cohere2-moe.md#loading-and-serving)), Laguna, Bailing/Ling 2.0 | loaded directly |
| vLLM 0.32.0 `Qwen4ExpForCausalLM` | Qwen3.8-Flash-Next, and Qwen4-35B-A3B's composite, which the image's source edit reads as Flash-Next's (a text export after `reattach_vision_tower.py`) | loaded directly, the n-gram table included ([Qwen3.8-Flash-Next](../models/qwen4_exp.md#checkpoints-and-serving), [Qwen4](../models/qwen4_exp.md#environment-grpo-on-vllm)) |
| vLLM 0.32.0 `step3p5` | Step-3.7 Flash | not needed — the EP-gathered save writes the hub `moe.*` tensors |
| vLLM 0.32.0 per-expert-only | GLM-4 MoE Lite (raises), LFM-2 (drops it silently), GLM-5 Next (raises on a fused export), DeepSeek-V4 (the release's `w1/w2/w3` names) | un-fuse a fused checkpoint first (the gathered saves of GLM-4 MoE Lite, LFM-2 and GLM-5 Next are per-expert already); DeepSeek-V4 unverified end to end ([DeepSeek-V4](../models/deepseek-v4.md)) |
| vLLM 0.32.0 `bailing_moe_v3` | Ling 3.0 (`bailing_hybrid`) | per-expert loader; no export served end to end ([Bailing](../models/bailing.md)) |
| vLLM 0.32.0 — no model class | Mistral4, Ring (its `BailingMoeLinearV2ForCausalLM` matches no registered architecture), Muse Spark ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)) | not servable at all ([Mistral4](../models/mistral4.md#serving), [Bailing](../models/bailing.md), [Muse Spark](../models/muse-spark.md#serving)) |
| vLLM 0.32.0 — no native class | Zaya | resolves through vLLM's generic transformers backend; unvalidated ([Zaya](../models/zaya.md)) |
| vLLM 0.32.0 `inkling` | Inkling | the export writes the hub's fused `w13_weight` under `model.llm.*`; unverified end to end |

SGLang 0.5.22 also reads the hub layout of each family through a loader specific to that family, so the same
un-fuse rule applies there, and that includes Cohere2 MoE and DeepSeek-V4. The loaders for these two families
drop the fused pair without an error. A DeepSeek-V4 export is unverified on SGLang, even after the rewrite.

The SGLang loader for LFM-2 also takes the fused pair. SGLang does not have a registered class for Mistral4,
Ring's architecture or Muse Spark. Its Zaya loader reads a per-expert layout that the gathered export does not
have. The SGLang image that Halo builds reads Qwen4-35B-A3B's composite as Flash-Next's, like the vLLM image
does ([Qwen4 on SGLang](../models/qwen4_exp.md#environment-grpo-on-sglang)).

If you are running with `frozen_quantized_experts`, you do not get a full-model export from the run. The frozen EP layers refuse every gather, merged save and weight sync, so instead the run saves adapters ([Frozen expert banks](../optimization/low-precision-moe-kernels.md#frozen-expert-banks)). To get the directory that vLLM loads for Inkling 2, run `scripts/after_training/export_engine_adapter.py` on the adapters ([Inkling 2 → Frozen quantized experts](../models/inkling2.md#frozen-quantized-experts)). For Muse Spark, merge the attention adapters into the NVFP4 release with the streaming merge ([NVFP4 release](../models/muse-spark.md#nvfp4-release)).

**MLA backend on Blackwell.** flashinfer's MLA kernel rejects the head config of GLM-4 MoE Lite on SM100+, so you need to serve it with vLLM's `--attention-backend CUTLASS_MLA` or SGLang's `--attention-backend triton`.

**Text-only exports of a multimodal checkpoint.** If you load a multimodal checkpoint with `text_only_model`, or merge the adapter of such a run, it is read through its `*ForCausalLM` sibling, and that rewrites `model.language_model.` to `model.`. Every writer undoes the load's conversions except for that one strip (`save_pretrained_layout`). The writers are the gathered and EP saves, the base-Trainer save, the weight sync, and `save_full_checkpoint` in the tools. So the export stores `model.*` under its `*_text` config, and you can restore the multimodal layout with `reattach_vision_tower.py` ([Qwen3.5/3.6](../models/qwen3_5.md)).

If the text tower is served only as part of the composite by its engine, as both engines do for Qwen4, then it is pushed under the composite's names ([Construction gates](../infrastructure/rollout-servers.md#construction-gates)). A family whose composite keeps its text tower elsewhere declares where with `text_only_layout` ([Adding a model](../models/adding-a-model.md#text-only-load-of-a-composite)).

### LoRA adapters on vLLM

vLLM 0.32.0 can serve the directory that [PEFT saving](#peft-lora-saving) writes, next to the base model that
the run trained. Use `vllm serve <base> --enable-lora --max-lora-rank <R> --lora-modules <name>=<dir>`.

Requests with `model` equal to `<name>` use the adapter, and requests with `model` equal to the base model's
name use the base model. If the loader refuses an adapter, the server stops at startup.

The loader does not read `base_model_name_or_path` or `revision` in `adapter_config.json`. So vLLM loads the
base model at the default revision on the Hub, unless you pass `--revision` to name the commit recorded in the
adapter's config. The tokenizer also follows `--revision`.

For all the model names it serves, vLLM uses the chat template of `<base>`, or the file you pass to
`--chat-template`. It does not look at a chat template or tokenizer in the adapter directory.

If you set `chat_template` in the run, the template that the run was trained with is saved next to the adapter
in `chat_template.jinja`. Pass `--chat-template <dir>/chat_template.jinja` to serve that template. If you
didn't set `chat_template`, the file contains the chat template of the base model.

- `--max-lora-rank` accepts only 1, 8, 16, 32, 64, 128, 256, 320 or 512. If you give it anything else,
  argument parsing fails. The default is 16. The loader also refuses to load an adapter with an `r` greater
  than this limit, or with a `rank_pattern` that has an entry greater than this limit
  (`LoRA rank 24 is greater than max_lora_rank 16.`), so round `lora_r` up to the next allowed value.
  `lora_r: 24` serves with a max rank of 32.
- The loader refuses to load any adapter with `use_dora: true` (`vLLM does not yet support DoRA.`). It also
  refuses any `lora_modules_to_save` entry other than a classification head's `classifier` or `score`
  (`vLLM only supports modules_to_save being either None or ["classifier", "score"] for classification models.`).
  It loads those two only into the classification head of a model it serves for classification. It also
  refuses the adapter of any run that grew its vocabulary, because that adapter contains the grown embedding
  and head (on Qwen3-VL, `base_model.model.language_model.lm_head.weight is unsupported LoRA weight`).
  `merge-peft-adapters` can fold each of these adapters into a full checkpoint (see
  [PEFT → Merging adapters](../optimization/peft.md#merging-adapters)), which you can serve in place of the
  base model with no LoRA flags.
- vLLM does not read `training_provenance.json`, so a GptOss adapter trained with `reset_sinks: true` runs
  over the base model's live attention sinks. Merge the adapter to serve the neutralized sinks it was trained
  with ([GPT-OSS → Attention sinks](../models/gpt-oss.md#attention-sinks)).
- On a vision-language model, `lora_target_modules: all-linear` also adapts the vision tower and its mergers.
  On Qwen3-VL, these are the `qkv`, `attn.proj`, `linear_fc1` and `linear_fc2` modules under `model.visual.`.
  The loader accepts their keys, because it expects every linear module name the model has. But it applies
  them only when you pass `--enable-tower-connector-lora`, which vLLM marks experimental. Without that flag,
  the tower runs with its base weights and there is no error. The startup log then prints one INFO line naming
  `enable_tower_connector_lora` and a `no matching PunicaWrapper is found; <module> will be ignored` warning
  for each tower and merger module, regardless of what the adapter contains. To see what the adapter contains,
  look at its own keys: its tower tensors are the ones in `adapter_model.safetensors` whose names contain
  `model.visual.`. A regex on the language model, as the
  [Ministral 3 LoRA recipe](../../examples/sft/ministral3/ministral3-14b-ultrachat-lora.yaml) sets it, keeps
  the adapter off the tower, and a merged checkpoint carries the trained tower weights.

## Saving by parallelism mode

### Expert parallelism (EP, EP+TP, EP+CP)

`save_ep_gathered_checkpoint()`, in `halo/checkpoint/parallel/ep.py`, handles all three modes and three
parameter classes.

For EP expert weights, each layer's `gather_layer_state_dict()` gathers them into the full runtime tensors,
and they are written in the family's `ExpertLayout` through `to_hub_expert_tensors` in
`halo/models/moe/expert_layout.py`. `full_tensor()` resolves the DTensor parameters: EP+TP attention,
embeddings, `lm_head`, and FSDP2-sharded parameters like the router under ep1 sharding. The hand-sliced GptOss
`sinks` are all-gathered by `gather_hand_sliced_params`.

Under EP+CP, any rank has the complete set of experts, because they are replicated per CP rank. The iteration
runs on the unwrapped model there, with an explicit CP-prefix strip.

Key names are written in the hub's spelling. The save uses transformers' own revert of the conversions
performed during loading, except that it does not revert the per-expert merges, and it does this to each chunk
as it is streamed. This way, if a vendor or wrapper namespace is used, it is reverted to its hub spelling. No
reverse entry merges tensors from two different chunks, and
`tests/cpu/checkpoint/test_ep_hub_namespace_export.py` pins this for each family.

If a family's live names inside an EP layer are different from those in its hub checkpoints, the family
declares the key pairs in the `export_key_renames` field of its spec, as Laguna does. The gather and
`merge_ep_shards.py` both apply the renames. The lazy loader reads the hub key names through transformers' own
Laguna key renames.

Every lazy build plans its key names with the full transformers conversion mapping for the family, including
the `vision_model` level of a SigLIP tower, as `from_pretrained` does
(`halo/model_loading/checkpoint_keys.py`). A family that has hub checkpoints that require a conversion mapping
declares that in `hub_conversion_keys`, and each key declared there must resolve in the installed
transformers. A text-only class that does not have its own mapping (Inkling's text artifact) is planned with
those entries.

A key is left unconverted if its rename target is not in the live names but the key itself is. transformers'
own loader makes the same retry. This way, a canonical checkpoint, for example the Halo save that an EP resume
reads, can be loaded as is.

**Sharded (`save_sharded_ep: true`)** writes each rank's expert shard, keyed by global rank, with global
rank 0 also writing the non-expert parameters and the index. `merge_ep_shards.py` needs all the shards in the
same place, and it needs the full set. So `reject_unmergeable_ep_sharded_save()` raises when the trainer is
constructed, and again at the save, on any of the following:

- **Multiple EP groups / DP replicas** (`ep_group_size != world_size`). The replicas have the same `ep_rank`,
  and they hold the same slice of experts.
- **`expert_tp_size > 1`** or **context parallelism**. The merge cannot reconstruct these layouts.
- **Multi-node on a non-shared filesystem**. There is no single directory that holds all the shards.
- **A `model_type` no family spec claims**. `find_moe_family_spec` does not find an `ExpertLayout` for it.
- **A load that converted names the merge cannot respell**. The verdict is per model, based on the record from
  the load. It applies to Step-3.7 Flash, Inkling, DeepSeek-V4, GLM-5 Next, a SigLIP tower and a legacy
  Mistral 3 checkpoint.
- **Native expert LoRA**. The merge would copy the `_lora_A`/`_lora_B` keys through without folding them.
- **`merge_expert_lora_on_save: true`**, because the folding needs the gathered save.
- **A model holding an [external table](#external-tables)**. The merge has no model to read it from.
- **A run with no EP layers at all**. Its saves are ordinary gathered checkpoints.

Pipeline parallelism refuses `save_sharded_ep` at its split, because the per-rank keys don't have the stage
layer offset.

Use gathered saves for deployment. Use them on a non-shared multi-node filesystem too, because there they
write a complete checkpoint per node. Sharded saves are only for fast intermediate checkpoints of a large MoE
on a shared filesystem, or on a single node. Every rank writes its own shard in parallel, so the time a save
pauses the training is bounded by one rank's shard. Write bandwidth is the only reason to shard, since the
gathered path also streams and bounds the host memory. You have to merge a sharded save before you load it
([tool and guards](scripts-reference.md#post-training-scripts)):

```bash
python scripts/after_training/merge_ep_shards.py \
    --input_dir /path/to/sharded_checkpoint --output_dir /path/to/merged_checkpoint
```

The merge carries the resume state along with the weights: the step counters, the scheduler, the balancing
biases, the reference log-probs, the active and pending rollout rounds with their halting counters, the RNG
states, and every rank's optimizer shard plus the `optimizer_meta.pt` that vouches for them. So the merged
directory can be resumed exactly on the topology that wrote it, and under any other topology it runs into the
same [fingerprint gates](#warm-restart-vs-exact-resume-torchrun) as the save.

The merge refuses a meta that names a rank whose shard is not in the directory. If you try to resume from the
unmerged directory, the resume raises the merge-first error.

The per-rank files and the meta are hard-linked into the merged directory if it is on the same filesystem as
the input. This way, the optimizer state is not stored twice. Otherwise, the files are copied, with their
mode.

The disk preflight counts the bytes of any of these files that are on a filesystem other than the output's.
The count is an estimate, since the output's filesystem may still refuse to create a link. In that case, the
file is copied without being counted. A link fails when the two paths are on different bind mounts of the same
volume, when there is a project-quota boundary between them, or when it is a protected hard link to a file
that the user running the merge does not own.

A linked file is the same file under two different names. Deleting the input, even with
`--delete_input_shards` (which only deletes the input's weight shards), does not harm the merged directory.

A training run that gets to the same step again in the same `output_dir` rewrites one of the two directories
in place. But when it saves, it unlinks the per-rank files and `optimizer_meta.pt` before writing them
([Interrupted saves](#interrupted-saves)), so the other directory still has its own copy.

A writer that is not a training save and that truncates one of these files in place changes it in both
directories.

`merge_pp_stages.py` carries a pipeline-parallel save's per-rank files the same way
([Per-node export](../parallelism/pipeline-parallelism.md#per-node-export)).

### Tensor parallelism (TP)

HF-native TP (`tp_plan="auto"`) is the dense path. Selective TP (`apply_tp_to_attention_only()`) is how MoE
models run attention-only TP, including EP+TP. Both place their sharded parameters as DTensors, so
`save_tp_checkpoint()` can reconstruct either one with a single `full_tensor()` walk, plus the plain-tensor
all-gather of GptOss `sinks`.

There is one writer per filesystem scope (`is_fs_save_rank`, never `tp_rank == 0`), because a node can hold
multiple TP groups, and their writes would race. There is no per-rank TP save.

A tied embedding/head pair is a single vocabulary-sharded DTensor under HF-native TP
([Load paths](../parallelism/tensor-parallelism.md#load-paths)). The checkpoint therefore contains a single
`embed_tokens.weight` and `tie_word_embeddings: true`, the same as a single-GPU save.

### Context parallelism (CP)

`UlyssesModel.state_dict()` (`halo/distributed/context_parallel/ulysses_model.py`) removes the
`.original_attention.` segment that the patcher inserts. It also removes the stale duplicate dense
`.mlp.{gate,up,down}_proj` keys that are in each layer, but only for layers that have routed experts. A
hybrid model's dense layers (GLM-4 MoE Lite, Mistral4 `first_k_dense_replace`) therefore keep their MLP
weights.

`save_cp_checkpoint` finds the wrapper using the trainer's `_find_cp_wrapper()`, which works on both the
plain and PEFT-nested layouts. A tied weight pair is saved only once, under `embed_tokens.weight`, the
same key set that the FSDP2 and TP savers write.

## PEFT (LoRA) saving

The first rung of the ladder is `save_peft_adapters`, which lives in `halo/checkpoint/parallel/adapters.py`.
There are two exceptions. Under accelerate-managed FSDP, the base Trainer's save owns the flat-parameter
layout. And if you set `merge_expert_lora_on_save`, the mode's saver is used for a merged base.

The adapter save contains only the adapter weights. It writes `adapter_config.json`,
`adapter_model.safetensors` (or `adapter_model.bin` if the safetensors write fails) and `tokenizer.*`.

`adapter_config.json` records the base as the run read it, with `base_model_name_or_path` and, if the base is
on the Hub, `revision`. The revision is the commit that all the ranks agreed on at load time. `revision` is a
field that PEFT itself knows about, so `AutoPeftModel` also reads the base at the recorded commit. An
expert-only save writes the same two keys. If the base is local, it doesn't get a revision. Every tool that
loads the base of an adapter reads it at the commit recorded in `adapter_config.json`
([PEFT → Merging adapters](../optimization/peft.md#merging-adapters)).

| Mode | LoRA params | Saving rank | Collective |
|------|-------------|-------------|:----------:|
| **EP** | Attention adapters + native grouped expert adapters | Save rank | Yes (expert gather) |
| **ETP** | Only attention adapters. Expert LoRA is rejected at config time when `expert_tp_size > 1` | Save rank | Yes |
| **FSDP2** | DTensors (sharded across DP mesh) | Global rank 0 (shared FS) / local rank 0 | Yes |
| **Dense SFT + pure TP** | Native PEFT TP factors, gathered into portable adapter weights | Save rank | Yes |
| **QLoRA + CP** | Regular tensors (no DTensor adapters) | Save rank | No |

LoRA is rejected at construction under EP+TP, and under pure TP except for dense SFT with DP=1. If
`load_distributed_model` drew the weights at random, LoRA over them is rejected as well, and both adapter
savers refuse it too
([Pre-training → Random initialization](../training-methods/pretraining.md#random-initialization)).

The saver checks for DTensor adapters before taking the CP branch, so LoRA+CP uses the FSDP2 path. A CP run is
wrapped over the whole rank block, so it has FSDP2-sharded DTensor adapters, regardless of the data-parallel
size. The only one that uses the collective-free CP branch is QLoRA+CP.

Under EP, the native grouped expert adapters are gathered and saved to the same `adapter_model.safetensors`. A
directory containing them is marked with a `peft_type` that stock PEFT does not recognize. Loading such a
directory with external code raises an error rather than loading the attention half alone
([PEFT](../optimization/peft.md#checkpoint-saving)).

When a run's `added_special_tokens` outgrow the embedding in the checkpoint, `configure_run_tokenizer` grows
the embedding, and the head too if it is not tied, to the length of the tokenizer, and marks the model to say
so. Then the run saves the grown embedding and head along with its adapters on every branch.

Every selection, including the resume's, passes `save_embedding_layers=True` once `vocabulary_grown` is set,
because PEFT's `"auto"` only detects a grown vocabulary by reading the base config again. It skips that when
it is offline or without access to the Hub, and it also misses the growth on a composite config, where the
`vocab_size` is on the text config alone.

The resume's selection matches, so it restores the added rows. If an adapter file is missing the frozen
embedding and head tensors, you get a warning, and the resume keeps this run's added rows. They differ from
the saving run's added rows only by the random draw, because the saving run kept its own added rows at the
same mean-resize init. The resume still refuses any other tensor that the file is missing.

A tied pair is written under one name in the gathered file. The other files write it under both names, but
with their own copies (`write_adapter_file`), because safetensors won't let two keys point at the same
storage. When you resume, the value of a tied tensor is taken from whichever name is in the file.

The one exception is a `modules_to_save` copy that two wrappers share (`ensure_weight_tying`). Every file
writes it under each wrapper's key, because PEFT's load reads the key of every wrapper, but the gather still
resolves it once.

There are two kinds of PEFT runs that would still drop added rows when you save, so they are refused at
construction (`reject_unsaved_grown_vocabulary`). If you use accelerate-managed FSDP, the base Trainer saves
using PEFT's own check. The other case is LoRA on one layer of an untied embedding pair, where PEFT only saves
the base weights of adapted layers.

Every save reshards the FSDP2 modules first (`save_model`). Mid-training, they may still hold the transient
unsharded parameters that a forward registered, which have never been stepped by the optimizer. Without the
reshard, all the writers would read tensors that are one step stale, and the PEFT path's DTensor probe would
mis-route to the rank-0 `save_pretrained` branch. On resume, each rank reads the adapter file that is present
on every rank (safetensors or `.bin`). If two ranks read different files, they would order the per-key DTensor
loads differently.

GptOss runs also write `training_provenance.json` (`write_training_provenance`,
`halo/checkpoint/sidecars.py`), next to a PEFT adapter and next to an expert-only one. It records whether
attention sinks were live or neutralized. A merge rebuilds the base from the hub, where the sinks are always
live, so the export tools re-apply the record through `apply_training_sidecars`. The streaming merge does so
by writing the sinks at the minimum of their dtype. The record is a standalone file, so stock PEFT can
continue to load the adapter without any changes.

### Merge-on-save checkpoints

You can serve a `merge_expert_lora_on_save` checkpoint from its merged weights, but you can't resume from
them. The bf16 fold loses part of the delta, and the optimizer moments belong to the adapters. To make the
checkpoint resumable, `_save_checkpoint` adds the unmerged adapter to every training checkpoint, in a
subdirectory called `resume_adapter/`. It uses `save_peft_adapters` for a mixed run and
`save_expert_lora_adapters` for an expert-only run. Once every save rank's copy is complete, it writes the
root marker `resume_adapter.json`. Each save starts by clearing the markers of any earlier save from its step
directory ([Interrupted saves](#interrupted-saves)).

The adapter is in a subdirectory because if the root had an `adapter_config.json`, `from_pretrained` would
apply it on top of weights that already hold its delta. vLLM, SGLang and `from_pretrained` only read the root.
The final `save_model()` export doesn't include the adapter or the marker. The attention adapters are folded
out of place as each tensor is written, the same way the weight sync folds them
([PEFT](../optimization/peft.md#weight-sync-to-the-rollout-server-in-online-rl)), so the run stays
bit-identical.

When you resume from a marked checkpoint, the loader restores `resume_adapter/` onto the model built from
the base, at the adapters' live dtype (exact for fp32 adapters). For that, `resolve_resume_weights_source`
keeps `model_name_or_path`. `tests/common/merged_resume_e2e.py` tests this resume.

The loader refuses a model built from the merged weights, since the adapter delta would be applied twice,
and it refuses a marked checkpoint that is missing its adapter. Resuming an unmarked merged checkpoint with
an adapter run also raises. In that case, start a new run from those weights by pointing
`model_name_or_path` at the checkpoint.

`copy_checkpoint_aux_files` treats the adapter and its marker as resume sidecars. The tools that write a
new base, which are `merge_models`, `patch_vocab.py` and `merge_peft_adapters.py`, drop them together with
every other resume sidecar. The tools that write the same run's weights keep them: `convert_to_bf16`,
`merge_ep_shards`, `unfuse_moe_experts`, `reset_sinks`, `quantize_to_lowp` and `reattach_vision_tower`. An
embedding LoRA checkpoint uses the same marker and directory, and is written and restored by
`EmbeddingTrainer` ([Embedding — Saving](../training-methods/embedding.md#saving)).

## Accelerate / FSDP checkpoints

Without EP, CP or TP (`accelerate launch`), saving uses the default HF Trainer behavior, which without FSDP is a
single-process save. With FSDP, `fsdp_state_dict_type: FULL_STATE_DICT` gathers to rank 0 and `SHARDED_STATE_DICT`
saves per-rank shards. Under `torchrun`, HF's built-in FSDP is disabled (`config.fsdp = ""`) and the mixin applies
FSDP2 (`fully_shard`) itself.

> [!WARNING]
> **FSDP v1 corruption bug**
>
> FSDP v1 (both SHARD_GRAD_OP and FULL_SHARD) corrupts internal parameter views after gathering, which silently corrupts the checkpoints. Prefer FSDP v2 (`launcher-configs/accelerate/fsdp2_gradop_config.yaml`) or standard DDP (`launcher-configs/accelerate/multigpu_dp_config.yaml`). The `torchrun` path uses FSDP2 exclusively and is unaffected.

## Load coverage gate

`from_pretrained` re-initializes any key that is not in the checkpoint. It only reports this through the
transformers logger, which the non-logging ranks silence, so a truncated or wrong-architecture directory would
train from random weights with no output.

To catch that, every Halo load path (the per-mode loaders, the lazy EP loader and the reference and teacher
loads) passes its set of absent keys through `verify_checkpoint_coverage`
(`halo/model_loading/checkpoint_coverage.py`), which raises. A new loader should use
`from_pretrained_verified`, which loads with `use_kernels=False`, as do the lazy loaders' meta shell and the
embedding script's sentence-transformers load. By default, transformers kernelizes the loaded model, which
replaces the layer forwards with kernel-hub builds fetched at load time, and its kernelize step refuses a meta
device.

The gate reads from the model itself which absences are legitimate. It allows a task head that is not under
`base_model_prefix` (`score`, `classifier`, an untied `lm_head`), so you can start reward or classification
training from a base checkpoint. It allows tensors that are in the checkpoint but under a different name,
which it finds through object identity over `state_dict(keep_vars=True)`. Finally, it allows whatever the
instance has in `_keys_to_ignore_on_load_missing`. `post_init` unions this over the nested models, so a
composite model honors whatever its tower declares.

A class that is itself the model backbone does not excuse anything. The gate also only looks at
`missing_keys`.

A caller that only uses the head, like reward-model inference, passes `excuse_task_head=False` to the gate. In
that case, a normal causal-LM directory raises an error, instead of scoring with a random `score` head. You
can set `HALO_ALLOW_MISSING_CHECKPOINT_KEYS=1` to downgrade the error to a warning.

A local directory that contains `adapter_config.json` is refused before the load (`reject_adapter_directory`),
whether or not a model's `config.json` is also present. Otherwise transformers would apply the adapter to the
weights next to it, or else to the base model it names, and the gate would only get back the adapter load's
report, letting through a base tensor that is not in the directory.

### Quantized checkpoints

`from_pretrained_verified` refuses a quantized checkpoint that no route decodes, before it reads any weights.
The check is `reject_undecodable_quantization`, in `halo/model_loading/quantization_routes.py`.

It runs on every whole-model load: the single-GPU, FSDP2, CP, eager-EP and TP loaders, the trainer-path load,
a frozen reference or teacher, the reward scorer, the dedup embeddings, and the checkpoint tools that build a
model. It also runs in the embedding script, before sentence-transformers loads the backbone itself.

Whether a checkpoint is quantized is read from the passed config, else the checkpoint's `config.json`, else
its safetensors headers. In the headers, a quantized checkpoint shows up as float codes narrower than 16 bits
(`F8_*`, `F6_*`, `F4`) with no `quantization_config`, or as packed `U8`/`I8` tensors next to an
`hf_quant_config.json`, the manifest of an older ModelOpt export.

If the checkpoint is a Hub repo that this host has not cached, only the passed config is used.
`merge_models.py` uses the same rule, and refuses a quantized input or base before it reads a tensor.

| Scheme | Route |
|---|---|
| `bitsandbytes` | loads packed (`Params4bit`), as QLoRA does |
| `mxfp4` on gpt-oss (`lazy_decodes_mxfp4`) | the lazy loaders decode the experts to bf16, and so does a whole-model load under `dequantize: true`, which `from_pretrained_verified` passes when the call names no `quantization_config` |
| `modelopt` where a transformers conversion dequantizes the experts (Inkling-2-Mini) | loads as bf16 |
| static `fp8` on Mistral Small 4 (`lazy_decodes_static_fp8`) | the lazy EP loader decodes it to bf16 under an EP group outside PP with `ep_lazy_loading: true`, which `reject_unsupported_model` allows; any other load is refused, including with `dequantize: true`, as no whole-model load decodes it ([Mistral 4](../models/mistral4.md)) |
| `fp8` (fine-grained) under `dequantize: true`, the caller's (the DeepSeek-V4 converter) or else its `config.json`'s | loads as bf16 if every fp8 tensor is a matrix stored beside a scale that transformers pairs with it, in any shard, on a block grid that tiles it. transformers reads the scale of an fp8 `…weight` from `…weight_scale_inv`, or from the DeepSeek-V4 and Mistral Large 4 spellings `.scale` and `.qscale_weight`, which it renames to that. It casts by value any fp8 tensor it cannot pair, with no error, so such a tensor is refused. Every fp8 expert bank is refused too. transformers decodes a bank only where a conversion collects it with its scale under a name ending in `weight`, which the headers do not show. It casts Step-3.7-Flash-FP8's `down_proj` banks by value, because the family's conversion renames them to a name that does not end in `weight`. The check reads key names and replays no conversion, so a matrix that a family conversion renames away from its scale still loads by value. A dimension that is neither one block nor a block multiple is refused, because transformers' dequantizer would scale its blocks off by the tail. Load such a release's BF16 sibling |

Anything else is refused with the reason given.

`modelopt` is refused everywhere else because transformers has no ModelOpt quantizer. It skips the scheme and casts every code by value into the bf16 parameters, and so loses the scales. For families with [frozen expert banks](../optimization/low-precision-moe-kernels.md#frozen-expert-banks), the refusal names `frozen_quantized_experts`.

`fp8` is refused without `dequantize: true`, because transformers then leaves `FP8Linear` modules on an SM 8.9+ GPU, where a cast reads the float8 weights by value, and dequantizes elsewhere.

All other methods are also refused, including Halo's own `quantize_to_lowp` exports (`block_scaled`, `compressed-tensors`). Those are for serving. Training starts from the BF16 checkpoint they were written from.

A Qwen3.8-Flash-Next or Qwen4 config with any `quantization_config` (`Qwen/Qwen4-35B-A3B-FP8`) takes no route, not even with `dequantize: true`, because the host n-gram table attaches the stored table parts without their scales. Train from the BF16 release. The family patches refuse it with the same text.

A whole-model MXFP4 load where the caller passes its own `quantization_config` without `dequantize: true` is refused, because transformers keeps the experts as MXFP4 modules wherever `kernels` can be imported.

If you have a fine-grained FP8 release, dequantize it once with a streaming converter. You can use `convert_glm5_bf16.py --model_id <checkpoint>` for any block-wise release, `convert_mistral4_bf16.py` for per-matrix scales and `convert_deepseek_v4_bf16.py` for DeepSeek-V4.

There is no converter here for a ModelOpt release, so load its BF16 sibling. Inkling 2 ships no BF16 sibling, so it only trains under `frozen_quantized_experts`.

Of the checkpoints that declare a `quantization_config`, the lazy EP and PP loaders only stream gpt-oss's
MXFP4, a frozen-bank release and Mistral Small 4's static-FP8 release (`lazy_load_blocker`). Mistral Small 4
only streams under EP, because the config-time check prevents it from streaming under PP.

The EP loader passes any other checkpoint with a `quantization_config` to the whole-model loader, which
refuses to load it. A PP stage itself refuses to load it.

Checkpoints with float codes and no `quantization_config` stream until the first such code, which the lazy
reader refuses before it is cast.

## Resuming training

Set `resume_from_checkpoint: true` (or a `checkpoint-N` path) and re-run the same command, leaving
`model_name_or_path` at the base:

```bash
torchrun --nproc_per_node=8 scripts/training/sft.py config.yaml --resume_from_checkpoint=true
```

How a run resumes is decided once, in `init_training_script` (`halo/entrypoints/script.py`). It first finds
the checkpoint ([Checkpoint detection](#checkpoint-detection)), and then `resolve_resume_weights_source()`
decides where the weights come from. It either repoints to the checkpoint directory or keeps
`model_name_or_path`.

Some modes transform the model when it is built. For example, EP fuses the experts into 3-D tensors, and CP
wraps the attention. These modes cannot load the gathered HF checkpoint back through the Trainer. So when
`needs_ep_layers`, `is_cp_mode` or `is_tp_mode` is true, the function repoints to the checkpoint directory,
and the trained weights are loaded when the model is constructed (Path B). With the default
`use_grouped_gemm: true`, this is what you get with every stock torchrun run, dense included.

There are only two cases where it keeps `model_name_or_path`. The first is a `use_grouped_gemm: false` run
without EP, CP or TP, where the weights are reloaded into the built model (Path A). The second is an adapter
checkpoint, either adapter-only or merge-on-save (detected by its marker), where the loader restores the
adapter onto the base.

TP repoints on `is_tp_mode` alone, not on `use_grouped_gemm`, because TP+DP is the one shape where the loader
refuses to reload into a built model. If it did not repoint, a restarted run would hit that refusal. A
full-finetune Path-B resume from a checkpoint that is neither loadable nor an adapter, like an unmerged
per-rank save, raises before construction.

`model_config` is not changed, so the frozen reference or teacher and the preprocessed-dataset check keep the base path. If the policy is built from the checkpoint, its config still has the base as its `_name_or_path`. The `config.json` and model card of a resumed run therefore name the same `base_model` as an uninterrupted run's.

`trainer.train()` then loads `global_step` / `epoch` from `trainer_state.json`. It skips the batches that were already consumed, and restores the optimizer and LR scheduler. WandB does **not** continue the same run on its own ([Multi-node](#multi-node)).

If the run has an MTP head, it follows the same paths and reads its head from the checkpoint ([MTP heads](../optimization/mtp-heads.md#checkpoints)).

### Resume by parallelism mode

| Mode | Path | Weight loading | Optimizer | Notes |
|------|------|----------------|-----------|-------|
| **FSDP2** (standard DP) | A at `use_grouped_gemm: false`, else B | Path A: `load_full_state_dict()` on rank 0 → `ModuleLayoutView` → `set_model_state_dict(full_state_dict=True, broadcast_from_rank0=True)`. Path B: loaded at construction, the re-read skipped | Per-rank FSDP2 shards | Exact resume, also on [another layout](#resuming-under-another-layout) |
| **Single process / DDP** | A at `use_grouped_gemm: false`, else B | Path A: each rank streams the weights into its own copy through `ModuleLayoutView`, and an adapter-only checkpoint is restored through `restore_adapters` at the adapters' live dtype. The base Trainer's loader is kept for Accelerate-managed FSDP and for sentence-transformers pipelines. | The base Trainer's `optimizer.pt` | Exact resume |
| **TP** | B | Loaded at construction. Where it is read later (a best-model reload, a model built elsewhere), each rank streams the checkpoint (`StreamingCheckpointReader`, no rank-0 buffer) and `distribute_tensor`s each tensor into the live placements (`src_data_rank=None`), slicing GptOss `sinks` by `tp_rank`. TP+DP raises for a model not constructed from the checkpoint | Per-rank shards | Exact resume, also on [another layout](#resuming-under-another-layout) |
| **CP** | B | Loaded at construction via `load_distributed_model()` | Per-rank shards | Exact resume, also on [another layout](#resuming-under-another-layout), CP on or off included. Checkpoint has HF keys, model has CP wrapper keys |
| **EP / ETP / EP+CP / EP+TP** | B | Loaded at construction; the checkpoint holds the hub-spelled full expert tensors, not the rank-local slices the EP model registers | Per-rank shards (matching fingerprint) | If the model was built from anything but the checkpoint, the loader refuses the resume |
| **[PP / PP+EP](../parallelism/pipeline-parallelism.md)** | B at the default `use_grouped_gemm`, else stage-aware A | Path B: the stage loader reads the trained tensors at construction. Path A (and a best-model load): each rank maps the merged index's hub names onto the unsplit model (`ModuleLayoutView`, with the conversions the stage snapshotted), then onto its stage through `global_parameter_name`, and reads only those. A missing stage-retained tensor raises, as does a stage shard absent from this node's copy. On per-node output storage the locally-absent cross-stage tensors are skipped. | Per-rank shards, gated on the fingerprint **and** `pp_stage_partition` | Any topology drift raises, with no warm-restart fallback. PP+EP expert weights load at construction only, so a stage not built from the resume directory raises, on every rank at once. |

Before any whole-weight read into an already-built model (Path A, and all best-model loads), the checkpoint is
mapped onto the live names with `ModuleLayoutView` (`halo/checkpoint/hub_layout.py`). The view replays the
conversions that the save reverted, so a per-expert checkpoint is loaded into the fused experts. The view uses
the same planner as the lazy loaders (`halo/model_loading/checkpoint_keys.py`) to plan the keys, so a resume
reads a checkpoint in the same way as a lazy build.

`resolve_checkpoint_weights()` (`halo/checkpoint/reading.py`) finds the tensors. It first tries the index
(read as the map itself, so that a key-only read doesn't open any shards), then a single `model.safetensors`,
then a legacy `pytorch_model.bin`. Each reader has its own verdict for an empty, per-rank or torn directory.

Global rank 0 decides whether the checkpoint is readable, and it broadcasts that verdict to all ranks, so a
torn file sends every rank to the base-Trainer fallback together. If a rank itself fails to read the
checkpoint after the verdict is positive, it raises.

Because the Path-B base is built anew, `load_resume_weights` restores adapters separately. It reads them from
the checkpoint root or `resume_adapter/` (`restore_adapters`, in `halo/checkpoint/parallel/adapters.py`).

For native EP, it slices the expert adapters per rank. For PEFT, it copies each attention adapter into the
live tensor that is behind its saved key, at the live dtype.

A single-process or DDP PEFT run's adapter-only checkpoint is also restored this way. That is not done with
the base Trainer's `load_adapter`, which would cast bf16 adapters to fp32 before the optimizer is built over
them.

Before any adapter is copied, every rank checks the file against what a save of the live model would write,
key for key, at the saved shape. That is the PEFT selection over the attention adapters, `modules_to_save` and
their persistent buffers, and for each EP layer the gathered expert layout, with every expert along dim 0. A
missing, unexpected or reshaped tensor raises on every rank, naming the keys.

This can happen because `lora_r` or `lora_target_modules` was changed, because the file doesn't have the
expert half that the run trains, or because one node has a short copy of the file.

A LoRA scaling other than the one in the saved `adapter_config.json` raises the same way. So do saved
attention tensors on a model that doesn't have PEFT.

The attention and the expert verdicts are each joined across ranks before either set of adapters copies a
tensor. See [PEFT](../optimization/peft.md#checkpoint-saving).

The router balancing biases are stored in the family's own checkpoint slot when you use `bias_update`.
`balancing_param_keys` exempts them from the bf16 cast, so they are saved in `model.safetensors` at their
trained fp32 and served at those values. When you use `bias_update_transient`, the biases are a regular
per-layer attribute. They are not exported anywhere
([mechanism](../training-methods/callbacks.md#balancingbiascallback)).

In both modes, the save rank writes the biases to `router_balancing_biases.pt` and every rank restores them
([The balancing sidecar](../training-methods/callbacks.md#the-balancing-sidecar)). The export tools apply
them again using `apply_training_sidecars`. Either they are applied to the native slots of an adapter merge,
or they are re-read at fp32 from a source that has weights.

### Checkpoint detection

`resume_checkpoint_from_config()` (`halo/entrypoints/run_setup.py`) reads `resume_from_checkpoint`.

If it is set to `true`, the function looks for the newest `checkpoint-N` directory in `output_dir` that has
its `trainer_state.json` on every rank. A newer step directory that a save never completed is passed over. If
there are only incomplete directories, the function raises. If it is set to an explicit path, the path must
exist and have its trainer state on every rank. If it is not set or is `false`, the function returns `None`.
If auto-detection finds nothing, the run is fresh, and the non-empty `output_dir` guard applies (which you can
bypass with `overwrite_output_dir: true`).

The checkpoint selection logic is in `resolve_resume_checkpoint()`
(`halo/checkpoint/parallel/resume_source.py`). `trainer.train(resume_from_checkpoint=True)` also calls it, so
a resume from the Python API picks the same checkpoint. (The base Trainer would pick the highest-numbered
directory, even if it is incomplete.) Each FS-aware save rank lists its own `output_dir`. Rank 0 then merges
the lists and broadcasts them to all ranks. Checking whether a given candidate is complete is one all-reduce,
so every rank picks the same checkpoint, or raises over it.

When you resume, Halo moves every incomplete step directory into `output_dir/_incomplete_checkpoints/` on
every save rank that has a copy of the directory. The data is preserved. If there is already a directory with
the same name, Halo adds a `.1`, `.2` suffix to the moved directory.

If a torn directory were left in place with a number higher than the next saves, it would take one of the
slots in the save rotation. Halo rotates by mtime, except on mounts where it does not trust mtimes (fuse/S3),
in which case it falls back to step ordering. In the latter case, `save_total_limit: 1` would delete the
complete checkpoints instead.

Nothing is moved if the resume raises.

The `_` prefix prevents the directory from being pushed to the Hub and from being copied into an export, but
the directory still counts as content for the `output_dir` guard on a later fresh run.

### Configuration

Every training script under `scripts/training/` supports resume. The settings are `resume_from_checkpoint`,
`save_strategy`, `save_steps`, `save_total_limit`, `save_only_model`, `save_on_each_node`,
`allow_optimizer_warm_restart` and `save_sharded_ep` ([Configuration Reference](configuration-reference.md)).

`resume_from_checkpoint` is either `true` to auto-detect the checkpoint, or a path to a specific
`checkpoint-N`. `save_only_model` decides between the warm restart and the exact resume described below. The
output filesystem declaration forces `save_on_each_node`.

### Warm restart vs exact resume (torchrun)

This applies to every torchrun sharded mode: FSDP2 DP, EP, EP+ETP, EP+CP, EP+TP, CP and pure TP.

| Aspect | Warm restart (`save_only_model: true`) | Exact resume (`save_only_model: false`) |
|--------|:--:|:--:|
| Model weights | Restored (Path A) / rebuilt via `load_distributed_model()` (Path B) | Same — the weight path is independent of optimizer resume |
| Dataloader position | Skipped to step | Skipped to step |
| Optimizer state | Reinitialized | Restored from per-rank shards (matching fingerprint), or [remapped](#resuming-under-another-layout) |
| LR scheduler | Restored from `scheduler.pt` | Restored from `scheduler.pt` |
| RNG states | New | Restored per-rank |
| Checkpoint size | Smaller | ~2–3× larger (optimizer shards) |
| World size + layout | Any | The saved fingerprint, or another world size, HSDP, TP or CP layout without EP, ETP or PP |

Exact resume saves the optimizer state as per-rank shards with `torch.distributed.checkpoint.state_dict`,
without gathering to rank 0, and loads the state back with `set_optimizer_state_dict`. The load is gated on
the `optimizer_meta.pt` fingerprint, which records `world_size`, `pp_size`, `ep_size`, `cp_size`, `tp_size`,
`expert_tp_size`, `ep_scope`, `nvlink_domain_size`, `use_hsdp` (saved as `hsdp`), `use_grouped_gemm`,
`fsdp_shard_ep1_experts`, `expert_replica_size` and the optimizer class.

`reshard_fsdp2_modules` is applied to all FSDP2 modules before saving the shards, and before loading the FSDP2
weights.

The reshard before the save is needed because, with `eval_strategy: steps`, HF runs the evaluation right
before the save at the end of training. That evaluation-only forward leaves behind transient unsharded
parameters, which the torch APIs can't map to FQNs. Without the reshard, the save would contain no optimizer
state.

**Multi-group EP deduplicates the replicated half.** Only the lowest rank in an `expert_replica_group` keeps
the replicated moments in its shard, and the other ranks read them back from it. This works because the EP
groups are DP replicas, so the FSDP-ignored parameters (the whole EP module) and their moments are identical
across the group. Gradients are averaged over the group, and `AdamWBF16` rounding is keyed by the step and
parameter name. On Qwen3.5-397B-A17B at 512 GPUs and `ep64`, this reduces the 8 copies to one, so the EP
optimizer state goes from about 14 TB to about 1.8 TB.

A peer reads the writer's shard if it tracks replicated parameters and holds no state for any of them. That
includes the case where its own shard is empty, as with an expert-only LoRA peer, which has no other state to
hold. An optimizer that has never taken a step is saved as zero-initialized, rather than empty. A run in which
all EP-layer parameters are frozen does not read a writer's shard.

If you resume a run and a peer's node does not have the shard it would read from the writer, it raises an error. A
stateless optimizer (plain SGD) does not write any state on any rank, so all of its peers also read from the
writer's shard. For that optimizer alone, `allow_optimizer_warm_restart: true` loses nothing when the shard is
missing. Any other optimizer would lose its state.

The dedup only works if the output filesystem is shared. If it is per-node, every rank writes its own copy and
the save warns once. `expert_replica_size` in the fingerprint is the number of shards that were collapsed into
a single one. It is `1` for every dense run and every default `ep1` run.

Every rank enters the node-level `max_concurrent_loading` throttle described in
[Multi-Node → Model loading](../parallelism/multi-node.md#model-loading) when it saves, and for both of its
reads during a resume (its own shard, and also the writer's shard if it is a follower).

When saving, a rank stays in the throttle for as long as it has a host copy of its state, from the offload
until it has finished writing its shard. This way, at most `max_concurrent_loading` copies are in host memory
per node at a time, and this is what the low-RAM warning estimates.

While the throttle does stagger the reads of a resume, each rank holds onto its state until the collective
apply, so a node has all the copies regardless of what `max_concurrent_loading` is set to. The warning
under-counts here, and lowering `max_concurrent_loading` does not help.

**FSDP2 replicas keep a copy each.** Nothing deduplicates FSDP2's shards. On a shared filesystem, that means
every extra replica adds another copy of its moments.

The sizes below are for AdamW, which keeps two moments per parameter. With `use_hsdp`, the moments are written
once per NVLink domain. A full fine-tune with R domains has a checkpoint that is 1 + 2R times the size of its
weights. With 1D FSDP2, that is 3 times.

If you have several EP groups over several domains, the non-expert parameters are sharded inside each EP
group, so their moments are written once per EP group. If you have G groups, and the non-expert parameters are
a share f of the parameters, the checkpoint is 3 + 2f(G − 1) times the size of its weights.

Every restore decision is made uniformly across the ranks, so they all either restore, warm-restart or raise
together:

- **Fingerprint mismatch** triggers a warm restart if no [remap](#resuming-under-another-layout) covers it,
  with a warning that names each key that differs, and shows `saved='<absent>'` for a key that is missing from
  the meta. If the saved meta does not have `expert_replica_size`, then the shards have every rank's own expert
  moments in them, so they can be restored with any replica size.
- **Shards absent on every rank** trigger a warm restart, except when the directory still has proof that state
  was written, in which case it raises. The proof is either the shards of other ranks, or a
  fingerprint-matched meta on a non-shared filesystem, where a restart permuted the placement of the ranks on
  the nodes. **Shards on a subset** of the ranks raise as torn, if the fingerprint matches.
- **Unrestorable saved state** raises. It is either shards that have a missing or unreadable
  `optimizer_meta.pt`, or a replicated `optimizer.pt` without any shards. The first case is an interrupted
  save, because the meta is written after all the ranks have written their shards. The second case is the
  state of a non-sharded run, because a sharded save does not write a replicated `optimizer.pt`.
- **A meta with no fingerprint at all** is refused outright in every mode. There is no warm-restart fallback,
  because nothing records the sharding under which the layouts were produced.
- **FQN drift** raises. It means that the shard does not hold state for a trainable parameter and does not
  list it in its `param_groups` either. A parameter the shard does track passes, even if the shard has no
  state for it, because it has never received a gradient, like GptOss sinks when using a sink-dropping kernel.
  A replica follower also raises if its writer's shard has state, but none under the replicated FQNs.
- **A restore that passes every gate and still fails** on some rank raises on all ranks, naming the ranks that
  failed and the error of the first one. The reason might be that a shard cannot be read, that a replica
  writer's shard cannot be reached, that there's a CUDA OOM in `set_optimizer_state_dict`, or that a moment is
  not the same shape as its parameter.

With `allow_optimizer_warm_restart: true`, an interrupted save or a failed restore is turned into a warm
restart. Rank 0 logs a warning with the same summary. The other gates keep their outcomes.

The explicit way to opt into a warm restart is to delete all of the `optimizer_shard_*.pt` files and
`optimizer_meta.pt`. The base Trainer's loader only reads `optimizer.pt`/`.bin`, so resuming from a
sharded-optimizer checkpoint in a non-sharded mode (single GPU or DDP) raises.

#### Resuming under another layout

A run without EP, ETP or PP can resume its optimizer state on another world size, or on another `use_hsdp`,
`tensor_parallel_size` or `context_parallel_size` layout. There is no setting to turn on. Turning CP on or off
is covered too, because the names are compared without the levels that the CP wrapper adds. The new layout
must write per-rank shards itself. One GPU without FSDP2, or DDP, still refuses them.

The save records in `optimizer_meta.pt` which index ranges of every global tensor each shard holds
(`halo/checkpoint/parallel/optimizer_remap.py`). If the fingerprint differs on resume, each rank opens the
shards that overlap the slices it now holds, and copies its part out. The shards are memory-mapped and opened
under the node's `max_concurrent_loading` throttle. Every moment and step count is restored bit for bit, and
rank 0 logs `Remapping the optimizer state onto this run's layout` with the keys that changed.

The param groups are those of the resuming run, and turning TP or CP on or off can change how many there are.
Every group then takes the saved LR schedule, as long as the groups share one. If their learning rates
differ, a changed number of groups raises, and the error names both counts.

Either every rank rebuilds its whole state or the run warm-restarts, never a mix. The run still warm-restarts
in the cases below, and rank 0's warning says which one applied:

- The run or the checkpoint uses EP, ETP or PP. Under PP, any change raises instead.
- `optimizer_class`, `use_grouped_gemm`, `ep_scope` or `fsdp_shard_ep1_experts` changed.
- A parameter is trained by only one of the two runs, or has another global shape.
- The checkpoint has a fingerprint but no table. Either an earlier release wrote it, or its optimizer state is
  not shaped like its parameters (FlashAdamW), which the save warns about.
- The nodes read different `optimizer_meta.pt` files, for example because one of them kept another run's
  checkpoint under the same step on a non-shared filesystem. The gates above still apply, so the resume raises
  if a node's file is missing or unreadable, or has no fingerprint at an unchanged world size.

A remap that fails partway is a failed restore. If a shard is missing or unreadable, or the shards do not
cover what a rank holds, every rank raises, unless `allow_optimizer_warm_restart: true` is set.

On a **non-shared output filesystem**, a rank reads only the shards of its own node. The remap works there if
those shards cover the rank's slices, as one HSDP replica does for another. Otherwise it raises and names the
absent files. In that case, copy every node's `optimizer_shard_*.pt` and `optimizer_meta.pt` into the
checkpoint directory on every node, or resume from a shared filesystem.

Keep the global batch size (per-device batch × data-parallel size × accumulation) the same across the change,
so that the resume skips the samples the run already trained on. RNG states are per rank, and they do not
carry over to ranks that the save did not have.

Checkpoint rotation (`save_total_limit`) only happens after all of Halo's sidecar files have been written, and
never after a failed save. This way the base Trainer does not delete the oldest checkpoint before this save's
optimizer shards have been written.

With `save_only_model: false`, a checkpoint that cannot carry its optimizer state is treated as a failed save.
`OptimizerShardStore.save` raises on every rank if any rank is unable to produce or write its state (joined
over the store after the throttled writes). The checkpoint is then never committed, and rotation does not run.
The shards written by the other ranks are left behind, without the `optimizer_meta.pt` that would vouch for
them. The known trigger is an optimizer whose `state_dict` refuses the live sharding (FlashAdamW on
unevenly-sharded DTensors). `save_only_model: true` is the explicit opt-in for weights-only checkpoints.

**Disk check.** Checkpoints are rotated after a new one is saved, so at the peak you have `save_total_limit` +
1 checkpoints. (If no limit is set, no checkpoints are ever deleted, and one more save is counted.) The
`checkpoint-N` directories already in `output_dir` are also part of this peak when you resume, so only the
remaining number is counted, but never less than the next save.

When the trainer is constructed, the save rank on each filesystem estimates the size of one checkpoint and
compares the peak to the free space of the nearest existing parent directory of `output_dir`
(`verify_checkpoint_disk_space`, `halo/checkpoint/parallel/disk_budget.py`). The estimate counts:

- The model at the run dtype, sized from a config-only meta shell, so sharded layouts need no gather.
- The adapters alone, if the run saves adapters only (PEFT, or native expert LoRA). Expert adapters are
  counted at the full expert count, because that is how many are gathered on save.
- If `merge_expert_lora_on_save` is set, the merged model and the unmerged adapters that the run would resume
  from.
- Unless `save_only_model` is set, the optimizer state that each rank would write, counted as AdamW's: two
  moments per trainable element of its own shard, at the parameter's dtype, without the expert moments it
  leaves to be written by the replica group's writer. One all-reduce sums them, over the world if the
  filesystem is shared and per node if it is node-local, so all
  [replicas' copies](#warm-restart-vs-exact-resume-torchrun) are counted. If the run has no per-rank shards,
  the check counts the single state that the save rank would write.

Below 1.1x, the check only warns. Below 1.0x, it raises on every rank if the run builds AdamWBF16 or the stock
AdamW. A run on any other optimizer is refused only if its weights alone do not fit, and warned if the whole
estimate does not. That is because Muon, FlashAdamW and SGD keep less than two moments, and the state of an
optimizer that the caller passes in is not known.

On a node-local filesystem, a sharded EP save and a PP save split the weights over the nodes, but the check
counts them as whole, which is an upper bound. If you save with fp32 master weights, they are written in fp32,
but the check sizes them at the run dtype, so it under-counts such a run. The checkpoint of a small EP2 model
with fp32 masters is 1.21 times the estimate.

You can skip the check by setting `save_strategy: "no"`. If the shell cannot build the model, the check warns
that it could not size it.

#### Interrupted saves

Resume detection is based on `trainer_state.json`, so that file is the last one to be published during a save.
`_save_checkpoint` writes it as `.trainer_state.json.uncommitted`. Only after all of the other files are on
disk, and before rotation, does it rename the file and sync it with its directory. Every FS-aware save rank
does this for its own copy, and a failure raises on every rank. A save rank that has no uncommitted copy to
rename is also treated as a failure, since otherwise rotation would remove the last checkpoint a resume takes.

The base save's Hub push (per `hub_strategy`) starts only after this commit. On a per-node output filesystem,
it uploads the copy from global rank 0's node, and that copy holds the optimizer shards of that node only. A
multi-node PP run there refuses `push_to_hub`
([PP rejected combinations](../parallelism/pipeline-parallelism.md#rejected-combinations)).

Every strategy except `end` uploads the top level of `output_dir` at each save, excluding `_*` and
`checkpoint-*`. That includes `log/run.log` and, for a GRPO run, the `completions/` parquet, which includes
the prompts. `checkpoint` and `all_checkpoints` also upload the checkpoint directory, which includes the
training state. `end` uploads only from a final `save_model` or `push_to_hub` call, which no training script
makes.

A run that resumes and then saves a step it had already saved writes into that step's existing directory. So
every save first deletes the completion markers from that directory (`trainer_state.json`, its uncommitted
spelling, `optimizer_meta.pt` and `resume_adapter.json`) and the per-rank resume files
(`optimizer_shard_*.pt`, `rng_state*` and `prefetch_pending*`), on each filesystem's save rank and before any
rank writes.

A save that stops partway through the weights, the sidecars or the shards (a preemption, a full disk)
therefore leaves a step directory with no `trainer_state.json`. `resume_from_checkpoint: true` passes over
that directory and moves it out of rotation's reach with a warning. An explicit path to it raises.

Deleting the per-rank files first also keeps a merged directory intact, because the optimizer-shard and RNG
writers truncate an existing name, and a [shard merge](#expert-parallelism-ep-eptp-epcp) hard-linked these
files into that directory.

> [!NOTE]
> **accelerate launch**
>
> `save_only_model: false` is always supported under `accelerate launch` (DDP or accelerate-managed
> FSDP). The optimizer, scheduler and RNG states are restored by HF Trainer and accelerate's FSDP
> plugin.

## Multi-node

The save rank and the listing used for resume detection depend on the output filesystem
([above](#checkpoints-and-training-resume)). If the output filesystem is shared, the trainer forces
`save_on_each_node` off, because otherwise the local rank 0 on each node would write and rotate the same
files. If the output filesystem is not shared, the trainer forces `save_on_each_node` on, and each node must
have an equivalent checkpoint directory at the same path, which the local rank 0 on each node creates before a
barrier.

`save_pretrained` from transformers only writes the weights and config if `is_main_process` is true and the
process is global rank 0. Halo has two places where it calls a plain model's `save_pretrained`: the trainer's
base save for a DDP or single-process model, and the embedding trainer's save of the sentence-transformers
backbone. Both of these run inside `save_pretrained_on_save_rank` (`halo/checkpoint/parallel/writing.py`),
which has the weights written by the filesystem-aware save rank. That rank is the local rank 0 on each node
for a per-node output filesystem, and global rank 0 alone for a shared one. Halo's own savers and PEFT adapter
saves write on that rank without it.

In a gathered save, the non-writers wait in the next chunk's gather while the writer flushes a part, so
`DIST_NCCL_TIMEOUT_MINUTES` has to cover the time it takes to write one part (`save_max_shard_size`) at the
speed of your filesystem. The last part and the index are joined over the c10d store, so they are subject to
`DIST_STORE_TIMEOUT_HOURS`.

WandB gets a new automatic run ID on each launch. To continue a WandB run, export `WANDB_RUN_ID` and
`WANDB_RESUME=allow` ([Environment variables](configuration-reference.md#environment-variables)).

If a write fails on any rank (ENOSPC, EIO, a stale NFS handle), the whole job stops at the next collective
with that rank's real error. The job stops through `DeferredRankFailure` (`halo/runtime/consensus.py`), which
records the local error, lets all ranks finish the collectives, and then raises on all ranks.

## Troubleshooting

These symptoms are specific to checkpoints. For the rest of Halo, see [Troubleshooting](troubleshooting.md).

- **`missing keys: ['lm_head.weight']` on resume:** This is expected for models with
  `tie_word_embeddings=true` (Qwen3), because their `lm_head.weight` shares storage with the embedding.
- **`resume_from_checkpoint: true` but starts at step 0:** This happens when there is no `checkpoint-N`
  directory in `output_dir`. The run warns `no checkpoint found` and starts fresh. Check the path.
- **TP resume shape mismatch or hang:** The load requires a device mesh that has `"tp"` in `mesh_dim_names`.
  A 2-D `(dp, tp)` mesh is fine, and resolves to its `tp` sub-mesh. All ranks must also reach the same
  checkpoint directory. The weights are gathered, so the only thing that needs the same `tp_size` as the run
  that saved the checkpoint is the optimizer shards.
- **OOM saving TP gathered:** Each `full_tensor()` call reconstructs a full matrix on the save rank. For a
  very large embedding, this can use more host RAM than the node has, even though the write is streamed. You
  can reduce `save_max_shard_size`, reduce `tp_size`, or give the node more host RAM.
- **A re-saved VLM fails to reload as a VLM:** Only the tokenizer was saved, and `preprocessor_config.json`,
  `processor_config.json` and `chat_template` were dropped. The tools save the full processor using
  `load_processing_class` (see `halo/model_loading/tokenizer_setup.py`). The exception is an adapter from a
  `text_only_model` run, which is merged or converted with the tokenizer from the run and does not get any
  processor files. `reattach_vision_tower.py` can be used to restore those files for serving.
- **An export serves different routing or sinks than training:** The weights do not contain the
  router-balancing biases (`router_balancing_biases.pt`, the only copy for families without a native slot) or
  the GptOss sink policy (`training_provenance.json`). Use `merge_peft_adapters.py` or `convert_to_bf16.py`
  for the export, as they re-apply these via `apply_training_sidecars`. Otherwise, near-tied top-k picks are
  resolved differently than in training, and there is no error. A `bias_update_transient` bias has no slot to
  land in, and both tools give a warning naming its routers
  ([The balancing sidecar](../training-methods/callbacks.md#the-balancing-sidecar)).

## Related pages

[Trainer Architecture](trainer-architecture.md) · [Expert Parallelism](../parallelism/expert-parallelism.md) ·
[Tensor Parallelism](../parallelism/tensor-parallelism.md) · [Context Parallelism](../parallelism/context-parallelism.md) ·
[Pipeline Parallelism](../parallelism/pipeline-parallelism.md) · [Multi-Node](../parallelism/multi-node.md)
