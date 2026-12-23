# Checkpoints and Training Resume

Saving and resuming live in `halo/checkpoint/parallel/`. The trainer's `save_model()` passes a
`CheckpointContext` (built from explicit trainer fields by `CheckpointingMixin._checkpoint_context`) to
`save_checkpoint()`, which writes the tokenizer and then runs the first saver that its
`select_checkpoint_saver()` ladder matches. Every saver takes `(ctx, output_dir)`. On resume,
`load_resume_weights()` restores the weights or leaves them to the base Trainer's own load,
`OptimizerShardStore` restores the per-rank optimizer shards, and `sidecars.py` restores the LR scheduler
and the router balancing biases.

The **save rank** follows the output side of the filesystem declaration
(`DIST_OUTPUT_SHARED_FILESYSTEM`, falling back to the `DIST_SHARED_FILESYSTEM` umbrella, default shared).
On a shared output FS only global rank 0 writes; on a non-shared one each node's local rank 0
writes its own copy.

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

Selection is based on the built model, not the configured sizes, so a model with EP layers takes the
EP rung even at `ep_size == 1` (experts replicated and FSDP2-sharded), for every trainer.

`EmbeddingTrainer` runs the same ladder, re-pointing the checkpoint context from the `SentenceTransformer`
`nn.Sequential` at the `auto_model` backbone, and then writes the ST pipeline config next to it. Its LoRA is
injected in place and is not a `PeftModel`, so the PEFT rung never sees it. A LoRA save therefore skips the
ladder: it writes the tokenizer through the same `save_tokenizer`, folds the adapter into each tensor as it is
gathered and streams the result through `stream_gathered_checkpoint`.
[Embedding — Saving](../training-methods/embedding.md#saving) covers how a LoRA run and a full fine-tune resume.

Every gather is a collective, so all ranks run it, but only a writer copies the result to host memory. The writer is
the save rank, or the writer that owns the chunk under an EP stripe. The other ranks only run `materialize_dtensor`,
and under EP the same `retain` flag skips the layout assembly in `EPGatherMixin.gather_layer_state_dict` for them, so
a node holds one writer's copy instead of `gpus_per_node` × model. Every gathered save streams through
`stream_gathered_checkpoint`. FSDP2, CP and TP stream one conversion-closed chunk (a decoder layer) at a time, and EP
streams its non-expert tensors, then each MoE layer as it is gathered. The writer holds at most one chunk, the shard
it is filling and one shard per background write thread (`HALO_CHECKPOINT_WRITE_THREADS`), so host memory stays well
under 1× model ([computed peaks](../parallelism/expert-parallelism.md#checkpointing)). By default each part is written
in line. A positive count writes the finished parts on that many threads while the next chunk is gathered and
converted, and the bytes on disk are the same at any thread count. A failed part write is raised on every rank,
through the stream's deferred guard or the finalize's, and no write outlives the save that started it. If a write
fails while the save is already raising another error, the write failure is logged beside that error.

**Striped writers.** After an EP layer's all-gather, every rank of the EP group holds the whole layer and `retain` only
decides which rank copies it to the host, so striping the write adds no collective. On a shared output filesystem,
`WriterStripe` (`halo/checkpoint/parallel/writing.py`) picks the first rank of each node as a writer (more per node
with `HALO_CHECKPOINT_WRITERS_PER_NODE`). The save rank writes chunk 0 (the non-expert tensors, tied embeddings, MTP
trunk copies, external tables), and the later layers are assigned round-robin to the writers. Each writer gets its own
part prefix (`stripe_writer_part_prefix`) and closes its parts. The save rank then joins the fragments
(`merge_streamed_parts`, which refuses a key two writers claim), renames all parts to HF's names and writes the index
last, so `trainer_state.json` still commits after every part. A striped checkpoint holds the same tensors and loads the
same as a single-writer one, and only the part boundaries differ (one short trailing part per writer). Striping assumes
every EP group holds equal copies, which training maintains. With per-node storage (`DIST_OUTPUT_SHARED_FILESYSTEM=0`)
there is still one writer per node, and with `HALO_CHECKPOINT_WRITERS_PER_NODE=0` the save rank is the only writer. The
FSDP2, CP, TP and PP savers keep their single writer (PP already writes one shard per stage).

The tokenizer is written once per save, before the weights (`save_tokenizer`), so a save stopped after
its index names the weight files is already loadable with its tokenizer. A failed tokenizer write raises
on every rank.

Once the count is known and every part is on disk, the streamed parts are renamed to HF's own `model-{i}-of-{n}`,
so `from_pretrained` reads the result exactly as a `save_pretrained` checkpoint. The streaming writer flushes a
block before an oversized tensor, so its part boundaries, file count and key-to-file mapping can differ from HF's
splitter's while both load the same.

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

`save_max_shard_size` ([default](configuration-reference.md#model-checkpoint-and-from-scratch-flags))
bounds the parts of the **gathered** writers. A per-rank EP save writes one file per rank regardless, and
logs so. The after-training tools size their output with their own `--max_shard_size`
([Scripts](scripts-reference.md#post-training-scripts)).

The per-rank EP layout holds partial tensors, so every loader detects the marker and refuses the directory,
naming the merge script. Every after-training tool also refuses a per-rank directory whose index never landed,
which it recognizes by the `.shard_N` keys in the file headers
([input guards](scripts-reference.md#input-guards)).

The PP layout is not a per-rank format, so it carries no marker. Each stage writes complete tensors under the
hub names, by taking the unsplit model's names (`stage.global_parameter_name`, with EP experts re-exported
through their family gather) and reverting them through the load conversions it snapshotted at its build, as the
EP-gathered save does ([Serving](#serving-on-vllm--sglang)). Each stage owns a filename prefix derived from its
`pp_rank`, which lets the writers stream concurrently into one directory. The index exchange then gathers the
weight-map fragments to rank 0 and broadcasts back the merged map with the collision verdict, so a key claimed
by two stages raises on every rank. On a per-node output filesystem, each node's directory holds the full index
but only its stages' parts, and every tool refuses it, naming the absent parts, until `merge_pp_stages.py`
merges the node directories ([Per-node export](../parallelism/pipeline-parallelism.md#per-node-export)).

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
| `prefetch_pending-<rank>-of-<world>.pt` | Yes | Yes | Each environmental GRPO rank saves its layout, pending prompts, halting counters and, inside a round, the [scored batch and its position](../training-methods/async-grpo/setup.md#prefetch-across-a-resume). |
| `resume_adapter/`, `resume_adapter.json` | Yes | Yes | `merge_expert_lora_on_save` and embedding LoRA only: the unmerged adapter the merged checkpoint resumes from, and the marker that says so ([Merge-on-save checkpoints](#merge-on-save-checkpoints)) |
| `training_provenance.json` | Yes | Yes | GptOss adapter saves only: whether the attention sinks were live or neutralized ([PEFT saving](#peft-lora-saving)) |
| `lowp_training.json` | Yes | Yes | A low-precision run only: every `lowp_*` setting and `moe_backend`, removed by a later bf16 save into the same directory. A resume under other values is refused before the model loads. `quantize_to_lowp.py` refuses an export off its scope and names its activation mode and backends in the manifest, and a model merge, adapter merge or vocabulary patch drops it ([Activation precision](../optimization/low-precision-moe-kernels.md#activation-precision)) |

Under `save_only_model=true`, a save on a [`full_state_save_steps`](#full-state-interval) step writes every
file of the `save_only_model=false` column.

A torchrun sharded mode (FSDP2, pure TP) never writes `optimizer.pt`. It holds per-rank shards, so the base
Trainer's copy would be the save rank's own state a second time. The mixin writes `scheduler.pt` itself in
this case. Plain `accelerate launch` DDP is not intercepted by the mixin, so the base HF Trainer writes and
keeps `optimizer.pt`.

Every gathered save writes the persistent buffers along with the parameters, including Gemma4's `layer_scalar`
and the vision `std_scale` and `std_bias`, because a dropped residual scalar would corrupt its layer on reload.
The save also reconstructs the neutralized GptOss attention `sinks`, which FA2 fine-tuning removes from
`named_parameters()`. Non-persistent buffers (rotary caches, attention masks) are recomputed on load. One
`persistent_buffers()` helper drives the EP, TP and FSDP2 gathers, and CP gets the set through the wrapper's
`state_dict()`. The buffer leg is collective too, so the FSDP2, TP and CP gathers share one preamble that runs it
on every rank.

A training checkpoint (`checkpoint-N`, `CheckpointContext.training_checkpoint`) writes every tensor at
its live dtype, while the `save_model` export casts everything to bf16 except normalization parameters,
the live router-balancing tensors and the family's fp32 pins. fp32 masters (`fp32_router`,
`fp32_experts`, `fp32_non_ep_params`) and fp32 adapters therefore take 4 bytes per element in a
checkpoint, so `fp32_experts` doubles an MoE checkpoint's expert bytes. Every checkpoint start restores
them at FP32 under every parallelism mode ([Load precision](../models/README.md#load-precision)), but a
BF16 export cannot recover the precision it discarded.

`ReferenceLogpsMixin` writes DPO/KTO and offline GRPO scores on the filesystem-aware save rank, and the save
completes only after the file and its parent directory are synced. Unchanged checkpoints hardlink the
immutable file (a copy where links are unavailable), and write failures rendezvous across ranks before
rotation can remove the previous complete checkpoint. See the
[reference contract](../training-methods/grpo/offline.md#reference-model) for offline GRPO's ragged payload
and its recovery.

Staging and durable publication live in `halo/checkpoint/atomic.py` (`staged_file` for one file). Halo's
writers create every file with `0o666` under the process umask, and a file copied from a source keeps that
file's mode. `link_or_copy_file` carries an unchanged file into another directory, hard-linking it where the
filesystem allows and otherwise copying it with its mode and mtime. It replaces an existing destination and
never writes through it, and it refuses a destination that is the source's own entry reached by another path.
safetensors creates its files `0600`, so every safetensors writer goes through `save_safetensors_file`. A
`save_pretrained` writer is followed by `apply_umask_mode` on its weight file or on the directory it owns,
including each sentence-transformers module folder (`2_Dense/`, `2_Router/query_0_Dense/`). `apply_umask_mode`
reads the mode off a probe file, so a default ACL applies too. Export copies omit every unpublished file an
interrupted save leaves: a staged write's stage, the withheld `.trainer_state.json.uncommitted`, and the
`.<name>.<uuid hex>.tmp` spelling.

A failed write raises on every rank, and no gathered save falls back to `pytorch_model.bin`. Only the
config write is gated on the model carrying a config, so a model without one still gets normalized
weights in safetensors.

### External tables

An external table is a frozen table a module keeps outside its state, like Qwen3.8-Flash-Next's
[n-gram table](../models/qwen4_exp.md#n-gram-table) (`ExternalTable`, `halo/models/external_tables.py`). It is not a
parameter or buffer, so the gathered writer writes it separately, after the streamed weights and before the index
(`halo/checkpoint/external_tables.py`). With background part writes, it is written while the last parts are still in
flight, and the index waits for every part. Its parts go into table-only files, `model-tableNN-*.safetensors`, under
`<module path>.<part key>`, the keys transformers concatenates on load. A save that holds a table always gets an
index, and its streamed part is never named `model.safetensors`, which `from_pretrained` reads in preference to an
index.

A pipeline-parallel save writes each stage's tables from that stage's writer, under the same keys the unsplit model
would use (`checkpoint_name=global_parameter_name`). The files carry the stage's part prefix
(`model-ppSSSSS-of-PPPPP-tableNN-*`), so no two stages' table files share a name. The stage-aware loader attaches a
stage's table by the same unsplit keys, so a stage starting past layer 0 reads its own layer's table.

The first save of a process writes the table from the views it was attached as. Each later save hard-links the
previous save's table files, or copies them when the filesystems differ (`link_or_copy_file`). A table attached from
a checkpoint's table-only files links those files on its first save. A model the gathered writer would not otherwise
save (one process, or DDP without EP layers) goes through `save_unsharded_checkpoint`, because the base Trainer's
`save_pretrained` state dict holds no table. The family patch refuses a direct `save_pretrained`
(`reject_state_dict_save`), and the sharded EP save refuses a model holding a table too. Under accelerate-managed
FSDP the base Trainer owns every save, so the trainer refuses a model holding a table at construction unless it
trains adapters (`reject_unsaveable_external_tables`).

The table is attached from the directory the loader read the weights from, which for a Hub id is the snapshot of
the agreed source. The policy loaders, the trainer-path load, and a frozen reference or teacher load that agreed
its source pass that directory to `finalize_loaded_model`, since the model's config records the Hub id but no
revision. A model loaded outside these paths from a Hub id is refused. A model built with random weights
(`init_from_scratch`) is refused before the build (`reject_random_init_tables`), since only the checkpoint supplies
the frozen table.

### Exported `config.json`

Every config write ends with `finalize_exported_config` (`halo/checkpoint/config_export.py`, which owns the
whole contract). A path that runs only part of it produces a directory that trains and reloads, but that the
merge tools or the pinned server refuse. The function rewrites the written `config.json` and then tags the
model card ([Hub model card](#hub-model-card)):

- **The `model_type` restore** (`restore_model_type`) puts the live `model_type` back for a vendor config class
  (Bailing/Ling) that leaves it undeclared. Without it, every model-type-keyed reader, like the shard merge and the
  hub renames, sees no family. Every Halo writer runs it, but transformers' own `save_pretrained` of such a model does
  not, so a run from that save finds no family spec until you write the release's `model_type` into its `config.json`
  by hand, as the low-precision expert refusal says.
- **The source checkpoint's own schema** is kept for a family an engine reads only in the source's spellings, not in transformers' serialization (`exports_source_config_schema`, Step-3.7 Flash and Nemotron-H). `export_source_config_schema` writes the run's changed values back under the source's spellings and copies the `auto_map` modules in transitively. The source is the checkpoint the model was loaded from, so a resume or a `patch_vocab.py` output carries the schema on. A Hub source is read at the commit the weights were read at. A change lands under the spelling the source already uses: the key itself, its `attribute_map` alias or its `_legacy_field_names` alias. The rewritten config is re-parsed and compared with the live one, so a change the source schema swallows raises, but a field the class does not hold, such as the Trainer's `use_cache` on Nemotron-H's composite, does not count as a change. A source of the same `model_type` in transformers' causal mapping (Nemotron 3.5 Lightning) needs no `auto_map`, because stock `from_pretrained` and vLLM read it through transformers' class and SGLang through its own, so its schema is carried over with no modules to copy. Any other source with no `auto_map` warns and keeps transformers' own schema, and a source of another `model_type` (a text-only load of a composite) keeps it with no warning.
- **The `auto_map` trim** drops an entry naming a module the directory does not carry, since an in-library
  load serializes the hub's `auto_map` without copying the code, as Laguna's does without
  `trust_remote_code`. A cross-repo `repo--module.Class` reference is left alone.
- **The aux `auto_map` carry** (`carry_aux_auto_map_modules`) copies the remote-code modules named by the
  processor and tokenizer configs in the directory, taken from the source checkpoint at its read commit. A
  module missing from the source only warns.

The rest is how transformers serializes the config ([Gemma 4](../models/gemma4.md#export) exports its full-attention
geometry as `per_layer_config`, for example).

The parallel saves (`save_model_config`) and the trainer's base-save fallback both serialize the config inside
`config_export_ready`. Before the write, it restores the balancing strategy's zeroed `router_aux_loss_coef`, forced
`output_router_logits` and toolkit stamp, because those values configure the run rather than the artifact, and exporting
them would destroy the hub's aux coefficient for later stages. It also lifts out every `_halo_` key
(`TOOLKIT_STAMP_PREFIX`: the applied Liger config, the CP fused-loss flag, the resolved sinks reset, the router-logits
forced-off mark), recorded or not. Some go unrecorded because the loader stamps the config before `from_pretrained`,
which hands the model a deep copy. A `config.json` another writer serialized can still carry stamps, which transformers
reads back as live attributes, so every load drops them (`drop_toolkit_stamps`) before the run stamps its own: the
policy and frozen-model loaders from the config they read first, `from_pretrained_verified` from a config the load reads
from the checkpoint itself, and the default embedding path from the backbone sentence-transformers loads. A new writer
that serializes a training run's config needs `config_export_ready` too; `finalize_exported_config` does not apply it.

Gathered saves also reconcile `tie_word_embeddings`. In distributed training, tied embeddings can diverge, because
FSDP2 shards them independently and FLCE trains `lm_head` directly. A merged save also keeps a `modules_to_save` copy
of one half, which leaves the other half its own key once the original is dropped. A single copy both halves share is
written once and stays tied. If the saved `lm_head` and `embed_tokens` differ (matched by key suffix), the config is
written `tie_word_embeddings: false` on every level that declares it (`untie_word_embeddings`), and the trained
`lm_head` is used on reload.

## Hub model card

Every checkpoint Halo writes, tool conversions included, carries a `README.md` card tagged `halo` (`HUB_TAGS` in
`halo/checkpoint/model_card.py`). The tag is applied in `finalize_exported_config` (full-model writes),
`copy_checkpoint_aux_files` (exports built from a source directory), `save_peft_adapters`,
`save_expert_lora_adapters`, the checkpointing mixin's `create_model_card` (TRL's per-checkpoint card) and the
SentenceTransformer's `model_card_data`. A new writer has to end in one of the first two or call a tagger
itself. `tag_model_card` only changes the `tags` value of a card already present, re-dumping its metadata block
(YAML comments and flow style are lost). If the metadata is malformed, it raises, so the save that called it
fails. The export finalizers and `reset_sinks` call `tag_exported_model_card` instead, which leaves such a card
untagged with a warning. A fresh card in an adapter directory stock PEFT loads also carries `library_name: peft`
and a Hub `base_model`, while an existing card's `base_model` is left alone. PEFT's own card, which the
single-GPU and DDP adapter saves write, can name a local path. The Hub refuses one, so replace it with the Hub
id before uploading.

Under `push_to_hub: true`, the four trainers that extend `transformers.Trainer` directly (SMPO, offline
GRPO, classification, teacher distillation) do not upload a card to the repo root, because
`Trainer._push_from_checkpoint` copies only the model files into `output_dir`. If you set
`hub_strategy` to `checkpoint` or `all_checkpoints`, the checkpoint directory is also uploaded, but its
card is only in that subfolder.

## Serving on vLLM / SGLang

A gathered checkpoint is a standard HF checkpoint, which stock `from_pretrained` loads as-is. Live RL
weight sync covers fewer families ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

A multimodal checkpoint's export carries its processor, because both engines build the composite's processor at startup
and raise on tokenizer files alone. The RL trainers keep a tokenizer as `processing_class` (TRL's would take a
processor for an image run), so their saves write the checkpoint's processor beside it (`load_export_processor`).

Every writer saves the names transformers' own `save_pretrained` writes, which reverse what the load converted.
transformers reads several hubs through renames its module tree drops: a SigLIP tower's `vision_model` level (Command
A+, LFM2-VL), Mistral 3's legacy llava prefixes and the vendor namespaces (Inkling's `model.llm.*`, GLM-5 Next's
`hc_attn_*`, Step-3.7's `moe.*` and DeepSeek-V4's `attn`/`ffn` names). Each writer reverts the conversions the load
recorded (`conversions_to_revert`, `halo/checkpoint/hub_layout.py`). A model built from its config or by the lazy
loader has no record, so it reverts the family's registered mapping, and so does a model whose load dequantized fp8 or
MXFP4 weights. The lazy loaders' decode of a native MXFP4 gpt-oss release is not part of that mapping and is never
reverted. Because the load drops `quantization_config`, a save writes each expert projection as one bf16 `<proj>`
tensor, not as `<proj>_blocks` and `<proj>_scales`, and stock `from_pretrained` reads it with no quantizer
([GPT-OSS](../models/gpt-oss.md#configs)). A static-FP8 Mistral Small 4 release loads the same way. Each weight is
saved as one tensor with no `_scale_inv` beside it, at the run's dtype: bf16, or fp32 for the masters
`fp32_non_ep_params` keeps ([Mistral4](../models/mistral4.md)). The EP-gathered save and the RL weight sync leave out
only the per-expert merges (`export_conversions`), because the gather owns the expert layout. If a revert fails, the
save fails on every rank, since a chunk written under module names would leave two layouts in one checkpoint.
vLLM 0.32.0 raises on a SigLIP tower key that lacks its `vision_model` level.

**Un-fuse experts.** transformers keeps MoE experts fused in memory (`experts.gate_up_proj` / `experts.down_proj`),
but most hub checkpoints are per-expert, so `from_pretrained` fuses them on load. Qwen3.5/3.6, Qwen3.8-Flash-Next
and Zaya already ship the fused pair. Writers without an EP layer and the base-Trainer save write the layout the
model was loaded from. A model with no record reverts through the family's mapping, which is per-expert for
Qwen3.5/3.6. An EP-gathered save writes the layout the family spec declares (`MoEFamilySpec.expert_layout`,
`halo/models/moe/family_specs.py`). The default `FUSED` layout is the fused pair, and DeepSeek-V4 and Cohere2 MoE
keep it although their hubs are per-expert. A family whose spec declares a per-expert layout
(`FUSED_SPLIT_PER_EXPERT` or `SEPARATE_GLU`) writes the hub's per-expert names, so its gathered saves, sharded saves
merged by `merge_ep_shards.py` and weight sync need no rewrite. A fused checkpoint of such a family loads as is and
un-fuses with `unfuse_moe_experts.py`. A reload into a built model maps any of these back
([Resuming training](#resuming-training)). Rewrite a fused checkpoint only for a per-expert-only serving loader,
with `scripts/after_training/unfuse_moe_experts.py`. Step-3.7 Flash needs no rewrite, because its EP-gathered save
lands in the hub's per-layer-stacked `moe.*` namespace ([Step-3.7](../models/step3p7.md#checkpoint)).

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

SGLang 0.5.22 reads each family's hub layout through its own per-family loader, so the same un-fuse rule applies there
too, Cohere2 MoE and DeepSeek-V4 included. Those two loaders drop the fused pair without an error, and a DeepSeek-V4
export is unverified on SGLang even after the rewrite. SGLang's LFM-2 loader also takes the fused pair. SGLang has no
registered class for Mistral4, Ring's architecture or Muse Spark, and its Zaya loader reads a per-expert layout that
the gathered export does not have. Halo's SGLang image reads Qwen4-35B-A3B's composite as Flash-Next's, as the vLLM
image does ([Qwen4 on SGLang](../models/qwen4_exp.md#environment-grpo-on-sglang)).

Under `frozen_quantized_experts`, a run does not write a full-model export. Its frozen EP layers refuse every gather, merged save and weight sync, so the run saves adapters ([Frozen expert banks](../optimization/low-precision-moe-kernels.md#frozen-expert-banks)). For Inkling 2, run `scripts/after_training/export_engine_adapter.py` on the adapters to produce the directory vLLM loads ([Inkling 2 → Frozen quantized experts](../models/inkling2.md#frozen-quantized-experts)). For Muse Spark, merge the attention adapters into the NVFP4 release with the streaming merge ([NVFP4 release](../models/muse-spark.md#nvfp4-release)).

**MLA backend on Blackwell.** flashinfer's MLA kernel rejects GLM-4 MoE Lite's head config on SM100+, so
serve with vLLM `--attention-backend CUTLASS_MLA` or SGLang `--attention-backend triton`.

**Text-only exports of a multimodal checkpoint.** A `text_only_model` load, or a merge of its adapter, reads the checkpoint through its `*ForCausalLM` sibling, so `model.language_model.` becomes `model.`. Every writer reverts the load's conversions except for that strip (`save_pretrained_layout`): the gathered and EP saves, the base-Trainer save, the weight sync and the tools' `save_full_checkpoint`. The export therefore stores `model.*` under its `*_text` config, and `reattach_vision_tower.py` restores the multimodal layout ([Qwen3.5/3.6](../models/qwen3_5.md)). A tower its engine serves only inside the composite, as both engines serve Qwen4's, is pushed under the composite's names ([Construction gates](../infrastructure/rollout-servers.md#construction-gates)). A family whose composite keeps its text tower elsewhere declares where (`text_only_layout`, [Adding a model](../models/adding-a-model.md#text-only-load-of-a-composite)).

### LoRA adapters on vLLM

vLLM 0.32.0 serves the directory [PEFT saving](#peft-lora-saving) writes beside the base the run trained, with
`vllm serve <base> --enable-lora --max-lora-rank <R> --lora-modules <name>=<dir>`. A request whose `model` is `<name>`
runs the adapter, and the base's name runs the base. If the loader refuses an adapter, the server stops at startup.
The loader does not read `base_model_name_or_path` or `revision` from `adapter_config.json`, so `<base>` loads at the
Hub's default revision unless `--revision` names the commit the adapter records. The tokenizer follows `--revision`.
vLLM renders every model name it serves with `<base>`'s chat template, or the file `--chat-template` names, and does
not read a tokenizer or template from an adapter directory. A run that set `chat_template` saves the template it
trained on beside the adapter as `chat_template.jinja`, which `--chat-template <dir>/chat_template.jinja` serves.
Without one, that file holds the base's own template.

- `--max-lora-rank` accepts 1, 8, 16, 32, 64, 128, 256, 320 or 512 and defaults to 16. Any other value fails
  argument parsing. The loader also refuses an adapter whose `r`, or any `rank_pattern` entry, exceeds this limit
  (`LoRA rank 24 is greater than max_lora_rank 16.`), so round `lora_r` up to the next allowed value: `lora_r: 24`
  serves at 32.
- The loader refuses `use_dora: true` (`vLLM does not yet support DoRA.`), and any `lora_modules_to_save` entry other
  than a classification head's `classifier` or `score`
  (`vLLM only supports modules_to_save being either None or ["classifier", "score"] for classification models.`). It
  loads those two only into the classification head of a model it serves for classification. It also refuses the
  adapter of a run that grew its vocabulary, which carries the grown embedding and head (on Qwen3-VL,
  `base_model.model.language_model.lm_head.weight is unsupported LoRA weight`). `merge-peft-adapters` folds each of
  these adapters into a full checkpoint ([PEFT → Merging adapters](../optimization/peft.md#merging-adapters)), which
  you serve in the base's place with no LoRA flags.
- vLLM doesn't read `training_provenance.json`, so a GptOss adapter trained with `reset_sinks: true` runs over
  the base model's live attention sinks. Merge it to serve the neutralized sinks it was trained with
  ([GPT-OSS → Attention sinks](../models/gpt-oss.md#attention-sinks)).
- On a vision-language model, `lora_target_modules: all-linear` also adapts the vision tower and its mergers. On
  Qwen3-VL these are the `qkv`, `attn.proj`, `linear_fc1` and `linear_fc2` modules under `model.visual.`. The loader
  accepts their keys, because it expects every linear module name the model holds, but it applies them only under
  `--enable-tower-connector-lora`, which vLLM marks experimental. Without the flag, the tower runs its base weights
  with no error. The startup log then prints one INFO line naming `enable_tower_connector_lora` and a
  `no matching PunicaWrapper is found; <module> will be ignored` warning for each tower and merger module, whatever
  the adapter holds. To see what the adapter holds, read its own keys: its tower tensors are the ones in
  `adapter_model.safetensors` whose names contain `model.visual.`. A regex on the language model, as the
  [Ministral 3 LoRA recipe](../../examples/sft/ministral3/ministral3-14b-ultrachat-lora.yaml) sets it, keeps the
  adapter off the tower, and a merged checkpoint carries the tower's trained weights.

## Saving by parallelism mode

### Expert parallelism (EP, EP+TP, EP+CP)

`save_ep_gathered_checkpoint()` (`halo/checkpoint/parallel/ep.py`) handles all three modes and three parameter
classes. EP expert weights are gathered into the full runtime tensors by each layer's `gather_layer_state_dict()`
and written in the family's `ExpertLayout` via `to_hub_expert_tensors` (`halo/models/moe/expert_layout.py`).
DTensor parameters (EP+TP attention, embeddings, `lm_head`, FSDP2-sharded parameters such as the router under ep1
sharding) are resolved with `full_tensor()`. The hand-sliced GptOss `sinks` are all-gathered by
`gather_hand_sliced_params`. Under EP+CP the iteration runs on the unwrapped model with an explicit CP-prefix
strip, and experts are replicated per CP rank, so any rank holds the complete set.

Keys are written in the hub spelling. transformers' save-side revert of the load's conversions, minus the per-expert
merges, runs on every streamed chunk, so a vendor or wrapper namespace comes back as the hub spells it. No reverse
entry fuses tensors across two chunks, which `tests/cpu/checkpoint/test_ep_hub_namespace_export.py` pins per family.
Inside an EP layer, a family whose live names differ from its hub's declares the pairs in its spec's
`export_key_renames` (Laguna), which the gather and `merge_ep_shards.py` apply. The lazy loader reads the hub
spelling through transformers' own Laguna renamings. Every lazy build plans its keys with the family's whole
transformers conversion mapping, as `from_pretrained` does (`halo/model_loading/checkpoint_keys.py`), and this
includes a SigLIP tower's `vision_model` level. A family whose hub checkpoints need a conversion mapping declares it
in `hub_conversion_keys`, and each declared key must resolve in the installed transformers. A text-only class with no
mapping of its own (Inkling's text artifact) plans with those entries. A key is left unconverted when its rename
target is missing from the live names while the key itself is live, as in the retry transformers' own loader makes,
so a canonical checkpoint, such as the Halo save an EP resume reads, loads untouched.

**Sharded (`save_sharded_ep: true`)** writes each rank's expert shard keyed by global rank, with global
rank 0 adding non-expert parameters and the index. `merge_ep_shards.py` needs the shards co-located and
complete, so `reject_unmergeable_ep_sharded_save()` raises at trainer construction (and again at
the save) on:

- **multiple EP groups / DP replicas** (`ep_group_size != world_size`): replicas share an `ep_rank` and the
  same expert slice;
- **`expert_tp_size > 1`** or **context parallelism**: layouts the merge cannot reconstruct;
- **multi-node on a non-shared filesystem**: no directory holds a complete set;
- **a `model_type` no family spec claims** (`find_moe_family_spec` finds no `ExpertLayout`);
- **a load that converted names the merge cannot respell** (Step-3.7 Flash, Inkling, DeepSeek-V4, GLM-5 Next, a
  SigLIP tower, a legacy Mistral 3 checkpoint), decided per model off the load's record;
- **native expert LoRA**, whose `_lora_A`/`_lora_B` keys the merge would copy through without folding them;
- **`merge_expert_lora_on_save: true`**, since folding needs the gathered save;
- **a model holding an [external table](#external-tables)**, which the merge has no model to read from;
- **a run with no EP layers at all**, whose saves are ordinary gathered checkpoints.

Pipeline parallelism refuses `save_sharded_ep` at its split because the per-rank keys don't have the stage layer
offset.

Use gathered saves for deployment, and on a non-shared multi-node filesystem, where they write a complete checkpoint
per node. Use sharded saves only for fast intermediate checkpoints of a large MoE on a shared filesystem or a single
node. Every rank writes its shard in parallel, so the pause per save is bounded by one rank's shard. The only reason
to shard is write bandwidth, since the gathered path streams and bounds host memory either way. Merge before loading
([tool and guards](scripts-reference.md#post-training-scripts)):

```bash
python scripts/after_training/merge_ep_shards.py \
    --input_dir /path/to/sharded_checkpoint --output_dir /path/to/merged_checkpoint
```

The merge carries the resume state along with the weights: step counters, scheduler, balancing biases,
reference log-probs, the active and pending rollout rounds with their halting counters, RNG states, and every rank's optimizer shard with the
`optimizer_meta.pt` that vouches for them. So the merged directory resumes exactly on the topology that wrote
it, and under any other topology it meets the same [fingerprint gates](#warm-restart-vs-exact-resume-torchrun)
as the save. The merge refuses a meta that names a rank whose shard is absent, and a resume pointed at the
unmerged directory raises the merge-first error.

The per-rank files and the meta are hard-linked into the merged directory when it is on the input's filesystem, so the
optimizer state is not stored twice. Otherwise they are copied, with their mode. The disk preflight counts the bytes
of any of these files on a filesystem other than the output's. This is an estimate, because the output's filesystem
can still refuse a link, and then the file is copied without being counted. A link fails across two bind mounts of one
volume, across a project-quota boundary, and on a protected hard link to a file the merging user does not own.

A linked file is one file under two names. Deleting the input, including with `--delete_input_shards` (which only
removes the input's weight shards), leaves the merged directory intact. A training run that reaches the same step
again in the same `output_dir` rewrites one of the two directories in place, but its save unlinks the per-rank files
and `optimizer_meta.pt` before writing them ([Interrupted saves](#interrupted-saves)), so the other directory keeps
its copy. A writer outside a training save that truncates one of these files in place changes both.

`merge_pp_stages.py` carries a pipeline-parallel save's per-rank files the same way
([Per-node export](../parallelism/pipeline-parallelism.md#per-node-export)).

### Tensor parallelism (TP)

HF-native TP (`tp_plan="auto"`) is the dense path, and selective TP (`apply_tp_to_attention_only()`) is the MoE
attention-only path, including EP+TP. Both place their sharded parameters as DTensors, so `save_tp_checkpoint()`
reconstructs either with a single `full_tensor()` walk, plus the plain-tensor all-gather of GptOss `sinks`. One writer
per filesystem scope (`is_fs_save_rank`, never `tp_rank == 0`) avoids write races between the TP groups a node holds.
There is no per-rank TP save. A tied embedding/head pair is one vocabulary-sharded DTensor under HF-native TP
([Load paths](../parallelism/tensor-parallelism.md#load-paths)), so the checkpoint carries a single
`embed_tokens.weight` and `tie_word_embeddings: true`, as a single-GPU save does.

### Context parallelism (CP)

`UlyssesModel.state_dict()` (`halo/distributed/context_parallel/ulysses_model.py`) strips the
`.original_attention.` segment that the patcher introduces. It also drops the stale duplicate dense
`.mlp.{gate,up,down}_proj` keys per layer, but only on layers that carry routed experts, so a hybrid
model's dense layers (GLM-4 MoE Lite, Mistral4 `first_k_dense_replace`) keep their MLP weights.
`save_cp_checkpoint` finds the wrapper through the trainer's `_find_cp_wrapper()`, which handles both the
plain and PEFT-nested layouts. A tied pair is written once under `embed_tokens.weight`, the key set the
FSDP2 and TP savers write.

## PEFT (LoRA) saving

`save_peft_adapters` (`halo/checkpoint/parallel/adapters.py`) is the first rung of the ladder, except under
accelerate-managed FSDP, where the base Trainer's save owns the flat-parameter layout, and when
`merge_expert_lora_on_save` is set, where the mode's saver is used for a merged base. It saves only adapter
weights: `adapter_config.json`, `adapter_model.safetensors` (`adapter_model.bin` on a safetensors write
failure) and `tokenizer.*`.

`adapter_config.json` records the base as the run read it, in `base_model_name_or_path` and, for a Hub base,
`revision`, the commit every rank agreed on at load. `revision` is PEFT's own field, so `AutoPeftModel` also reads
the base at that commit, and an expert-only save writes the same two keys. A local base records no revision. Every
tool that loads an adapter's base reads it at the recorded commit
([PEFT → Merging adapters](../optimization/peft.md#merging-adapters)).

| Mode | LoRA params | Saving rank | Collective |
|------|-------------|-------------|:----------:|
| **EP** | Attention adapters + native grouped expert adapters | Save rank | Yes (expert gather) |
| **ETP** | Only attention adapters. Expert LoRA is rejected at config time when `expert_tp_size > 1` | Save rank | Yes |
| **FSDP2** | DTensors (sharded across DP mesh) | Global rank 0 (shared FS) / local rank 0 | Yes |
| **Dense SFT + pure TP** | Native PEFT TP factors, gathered into portable adapter weights | Save rank | Yes |
| **QLoRA + CP** | Regular tensors (no DTensor adapters) | Save rank | No |

LoRA is rejected at construction under EP+TP, and under pure TP except for dense SFT with DP=1. It is also rejected over
weights `load_distributed_model` drew at random, which both adapter savers refuse too
([Pre-training → Random initialization](../training-methods/pretraining.md#random-initialization)). The saver checks for
DTensor adapters before the CP branch. LoRA+CP takes the FSDP2 path, because a CP run is wrapped over the whole rank
block and so holds FSDP2-sharded DTensor adapters at any data-parallel size. Only QLoRA+CP takes the collective-free CP
branch. Under EP the native grouped expert adapters are gathered into the same `adapter_model.safetensors`. A directory
holding them carries a `peft_type` that stock PEFT does not know, so an external load raises instead of loading the
attention half alone ([PEFT](../optimization/peft.md#checkpoint-saving)).

When a run's `added_special_tokens` outgrow the checkpoint's embedding, `configure_run_tokenizer` grows the embedding,
and an untied head, to the tokenizer's length and marks the model. The run saves the grown embedding and head with its
adapters on every branch. Every selection, including the resume's, passes `save_embedding_layers=True` once
`vocabulary_grown` is set, because PEFT's `"auto"` only detects a grown vocabulary by reading the base config again. It
skips that read offline or without the Hub, and misses the growth on a composite config, whose `vocab_size` is on the
text config alone. The resume's selection matches, so it restores the added rows. If an adapter file lacks the frozen
embedding and head tensors, the resume keeps this run's added rows with a warning. The saving run kept its own at the
same mean-resize init, so they differ only by the random draw. The resume still refuses any other tensor the file lacks.

The gathered file writes a tied pair under one name. The other files write it under both names, each with its own copy
(`write_adapter_file`), because safetensors refuses two keys over one storage. The resume takes a tied tensor's value
from whichever name the file holds. The exception is a `modules_to_save` copy two wrappers share
(`ensure_weight_tying`). Every file writes it under each wrapper's key, because PEFT's load reads every wrapper's key,
but the gather still resolves it once. Two kinds of PEFT run would still drop added rows on save, so they are refused
at construction (`reject_unsaved_grown_vocabulary`). Under accelerate-managed FSDP, the base Trainer saves with PEFT's
own check. With LoRA on one layer of an untied embedding pair, PEFT saves only adapted layers' base weights.

Every save reshards the FSDP2 modules first (`save_model`), because mid-training they can still hold the
transient unsharded parameters a forward registered, which the optimizer never stepped. Otherwise every
writer would read tensors one step stale, and the PEFT path's DTensor probe would mis-route to the rank-0
`save_pretrained` branch. On resume, each rank reads the adapter file present on every rank (safetensors
or `.bin`), because two ranks reading different files would order the per-key DTensor loads differently.

GptOss runs also write `training_provenance.json` (`write_training_provenance`, `halo/checkpoint/sidecars.py`),
recording whether attention sinks were live or neutralized, beside a PEFT adapter and beside an expert-only one.
Merges rebuild the base from the hub, whose sinks are always live, so the export tools re-apply the record
through `apply_training_sidecars`. The streaming merge does it by writing the sinks at their dtype minimum. The
record is a file of its own, so stock PEFT keeps loading the adapter unchanged.

### Merge-on-save checkpoints

A `merge_expert_lora_on_save` checkpoint can be served from its merged weights, but it cannot be resumed from
them, because the bf16 fold loses part of the delta and the optimizer moments belong to the adapters. So
`_save_checkpoint` adds the unmerged adapter to every training checkpoint in `resume_adapter/`
(`save_peft_adapters` for a mixed run, `save_expert_lora_adapters` for expert-only), then writes the root marker
`resume_adapter.json` once every save rank's copy is complete. Each save first clears its step directory of
markers from an earlier save ([Interrupted saves](#interrupted-saves)). The adapter is in a subdirectory because
a root `adapter_config.json` would make `from_pretrained` apply it on top of weights that already hold its delta;
vLLM, SGLang and `from_pretrained` read only the root. The final `save_model()` export carries neither the
adapter nor the marker. The attention adapters are folded out of place as each tensor is written, with the weight
sync's fold ([PEFT](../optimization/peft.md#weight-sync-to-the-rollout-server-in-online-rl)), so the run stays
bit-identical.

On a resume from a marked checkpoint, `resolve_resume_weights_source` keeps `model_name_or_path`, and the
loader restores `resume_adapter/` onto the base-built model at the adapters' live dtype (exact for fp32
adapters). It refuses a model built from the merged weights, since the delta would be applied twice, and a
marked checkpoint missing its adapter. Resuming an unmarked merged checkpoint with an adapter run also
raises; start a new run from those weights (point `model_name_or_path` at the checkpoint) instead.
`tests/common/merged_resume_e2e.py` covers this resume.

`copy_checkpoint_aux_files` treats the adapter and its marker as resume sidecars. Tools that write the same
run's weights keep them: `convert_to_bf16`, `merge_ep_shards`, `unfuse_moe_experts`, `reset_sinks`,
`quantize_to_lowp`, `reattach_vision_tower`. Tools that write a new base drop them with every other resume
sidecar: `merge_models`, `patch_vocab.py`, `merge_peft_adapters.py`. An embedding LoRA checkpoint uses the
same marker and directory, written and restored by `EmbeddingTrainer`
([Embedding — Saving](../training-methods/embedding.md#saving)).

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

`from_pretrained` re-initializes any key the checkpoint does not carry and only reports this through the transformers
logger, which non-logging ranks silence. So a truncated or wrong-architecture directory would train from random
weights with no output. Every Halo load path (the per-mode loaders, the lazy EP loader, the reference/teacher loads)
routes its absent set through `verify_checkpoint_coverage` (`halo/model_loading/checkpoint_coverage.py`) and raises.
A new loader calls `from_pretrained_verified`, which loads with `use_kernels=False`, as do the lazy loaders' meta
shell and the embedding script's sentence-transformers load. transformers' default kernelizes the loaded model,
swapping layer forwards for kernel-hub builds fetched at the load, and its kernelize step refuses a meta device.

The gate reads the legitimate absences off the model. It tolerates a task head outside `base_model_prefix` (`score`,
`classifier`, an untied `lm_head`), which lets reward and classification training start from a base checkpoint, and a
tensor the checkpoint carried under another name, found by object identity over `state_dict(keep_vars=True)`. It also
tolerates the instance's `_keys_to_ignore_on_load_missing`, which `post_init` unions over the nested models, so a
composite honors what its tower declares. A class that is itself the backbone excuses nothing, and the gate inspects
`missing_keys` only. A caller that only consumes a head passes `excuse_task_head=False` (reward-model inference), so
a plain causal-LM directory raises instead of scoring through a random `score` head.
`HALO_ALLOW_MISSING_CHECKPOINT_KEYS=1` downgrades the raise to a warning.

A local directory holding `adapter_config.json` is refused before the load (`reject_adapter_directory`), with or
without a model's `config.json` beside it. Otherwise transformers would apply the adapter to the weights beside it,
or else to the base it names, and return only the adapter load's report, so the gate would pass a base tensor the
directory does not hold.

### Quantized checkpoints

`from_pretrained_verified` refuses, before any weight is read, a quantized checkpoint no route decodes
(`reject_undecodable_quantization`, `halo/model_loading/quantization_routes.py`). It runs on every whole-model load:
the single-GPU, FSDP2, CP, eager-EP and TP loaders, the trainer-path load, a frozen reference or teacher, the reward
scorer, the dedup embeddings, and the checkpoint tools that build a model. It also runs in the embedding script, before
sentence-transformers loads the backbone itself. Whether a checkpoint is quantized is read from the passed config, else
the checkpoint's `config.json`, else its safetensors headers. In the headers, a quantized checkpoint shows as float
codes narrower than 16 bits (`F8_*`, `F6_*`, `F4`) under no `quantization_config`, or as packed `U8`/`I8` tensors
beside an `hf_quant_config.json`, an older ModelOpt export's manifest. A Hub repo this host has not cached is judged on
the passed config alone. `merge_models.py` refuses a quantized input or base by the same rule before it reads a tensor.

| Scheme | Route |
|---|---|
| `bitsandbytes` | loads packed (`Params4bit`), as QLoRA does |
| `mxfp4` on gpt-oss (`lazy_decodes_mxfp4`) | the lazy loaders decode the experts to bf16, and so does a whole-model load under `dequantize: true`, which `from_pretrained_verified` passes when the call names no `quantization_config` |
| `modelopt` where a transformers conversion dequantizes the experts (Inkling-2-Mini) | loads as bf16 |
| static `fp8` on Mistral Small 4 (`lazy_decodes_static_fp8`) | the lazy EP loader decodes it to bf16 under an EP group outside PP with `ep_lazy_loading: true`, which `reject_unsupported_model` allows; any other load is refused, including with `dequantize: true`, as no whole-model load decodes it ([Mistral 4](../models/mistral4.md)) |
| `fp8` (fine-grained) under `dequantize: true`, the caller's (the DeepSeek-V4 converter) or else its `config.json`'s | loads as bf16 if every fp8 tensor is a matrix stored beside a scale that transformers pairs with it, in any shard, on a block grid that tiles it. transformers reads the scale of an fp8 `…weight` from `…weight_scale_inv`, or from the DeepSeek-V4 and Mistral Large 4 spellings `.scale` and `.qscale_weight`, which it renames to that. It casts by value any fp8 tensor it cannot pair, with no error, so such a tensor is refused. Every fp8 expert bank is refused too. transformers decodes a bank only where a conversion collects it with its scale under a name ending in `weight`, which the headers do not show. It casts Step-3.7-Flash-FP8's `down_proj` banks by value, because the family's conversion renames them to a name that does not end in `weight`. The check reads key names and replays no conversion, so a matrix that a family conversion renames away from its scale still loads by value. A dimension that is neither one block nor a block multiple is refused, because transformers' dequantizer would scale its blocks off by the tail. Load such a release's BF16 sibling |

Everything else is refused with its cause. `modelopt` is refused anywhere else because transformers has no ModelOpt quantizer, so it skips the scheme and casts every code by value into the bf16 parameters, dropping the scales. For a family with [frozen expert banks](../optimization/low-precision-moe-kernels.md#frozen-expert-banks), the refusal names `frozen_quantized_experts`. `fp8` is refused without `dequantize: true`, because transformers then keeps `FP8Linear` modules on an SM 8.9+ GPU, where a cast reads the float8 weights by value, and dequantizes elsewhere. Every other method is refused too, including Halo's own `quantize_to_lowp` exports (`block_scaled`, `compressed-tensors`), which are serving artifacts: training starts from the BF16 checkpoint they were written from. A Qwen3.8-Flash-Next or Qwen4 config with any `quantization_config` (`Qwen/Qwen4-35B-A3B-FP8`) takes no route, `dequantize: true` included, because the host n-gram table attaches the stored table parts without their scales. It trains from the BF16 release, and the family patches refuse it with the same text. An MXFP4 whole-model load whose caller passes its own `quantization_config` without `dequantize: true` is refused, because transformers keeps the experts as MXFP4 modules wherever `kernels` imports. A fine-grained FP8 release is dequantized once with a streaming converter: `convert_glm5_bf16.py --model_id <checkpoint>` handles any block-wise release, `convert_mistral4_bf16.py` handles per-matrix scales and `convert_deepseek_v4_bf16.py` handles DeepSeek-V4. A ModelOpt release has no converter here, so load its BF16 sibling. Inkling 2 ships none, so it trains only under `frozen_quantized_experts`.

Of the checkpoints that declare a `quantization_config`, the lazy EP and PP loaders stream only gpt-oss's MXFP4, a
frozen-bank release and Mistral Small 4's static-FP8 release (`lazy_load_blocker`). The Mistral Small 4 release streams
under EP only, since the config-time check prevents it under PP. The EP loader passes any other to the whole-model load,
which refuses it, and a PP stage refuses it itself. Checkpoints with float codes and no `quantization_config` stream
until the first such code, which the lazy reader refuses before casting it.

## Resuming training

Set `resume_from_checkpoint: true` (or a `checkpoint-N` path) and re-run the same command, leaving
`model_name_or_path` at the base:

```bash
torchrun --nproc_per_node=8 scripts/training/sft.py config.yaml --resume_from_checkpoint=true
```

Resume is resolved once in `init_training_script` (`halo/entrypoints/script.py`). It picks the checkpoint
([Checkpoint detection](#checkpoint-detection)), then `resolve_resume_weights_source()` decides the weights source.
Modes that transform the model at construction, like EP fusing experts into 3-D tensors or CP wrapping attention, cannot
load the gathered HF checkpoint back through the Trainer. So when `needs_ep_layers`, `is_cp_mode` or `is_tp_mode` holds,
the function repoints to the checkpoint directory (Path B, the trained weights are loaded at construction). With the
default `use_grouped_gemm: true`, this is every stock torchrun run, dense included. Only two cases keep
`model_name_or_path`: a `use_grouped_gemm: false` run with no EP, CP or TP (Path A, a reload into the built model), and
an adapter checkpoint, either adapter-only or merge-on-save via its marker, whose adapter the loader restores onto the
base. TP repoints on `is_tp_mode` alone, not on `use_grouped_gemm`, because TP+DP is the one shape where the loader
refuses to reload into a built model, so a restarted run would otherwise hit that refusal. A full-finetune Path-B resume
from a checkpoint that is neither loadable nor an adapter, like an unmerged per-rank save, raises before construction.

`model_config` is not modified, so the frozen reference or teacher and the preprocessed-dataset check keep the
base path. A policy built from the checkpoint keeps the base as its config's `_name_or_path`, so a resumed run's
`config.json` and model card name the same `base_model` as an uninterrupted run's. `trainer.train()` then reads
`global_step` / `epoch` from `trainer_state.json`, skips the consumed batches, and restores the optimizer and LR
scheduler. WandB does **not** continue the same run on its own ([Multi-node](#multi-node)).

A run with an MTP head replays through the same paths, reading its head from the checkpoint ([MTP heads](../optimization/mtp-heads.md#checkpoints)).

### Resume by parallelism mode

| Mode | Path | Weight loading | Optimizer | Notes |
|------|------|----------------|-----------|-------|
| **FSDP2** (standard DP) | A at `use_grouped_gemm: false`, else B | Path A: `load_full_state_dict()` on rank 0 → `ModuleLayoutView` → `set_model_state_dict(full_state_dict=True, broadcast_from_rank0=True)`. Path B: loaded at construction, the re-read skipped | Per-rank FSDP2 shards | Exact resume, also on [another layout](#resuming-under-another-layout) |
| **Single process / DDP** | A at `use_grouped_gemm: false`, else B | Path A: each rank streams the weights into its own copy through `ModuleLayoutView`, and an adapter-only checkpoint is restored through `restore_adapters` at the adapters' live dtype. The base Trainer's loader is kept for Accelerate-managed FSDP and for sentence-transformers pipelines. | The base Trainer's `optimizer.pt` | Exact resume |
| **TP** | B | Loaded at construction. Where it is read later (a best-model reload, a model built elsewhere), each rank streams the checkpoint (`StreamingCheckpointReader`, no rank-0 buffer) and `distribute_tensor`s each tensor into the live placements (`src_data_rank=None`), slicing GptOss `sinks` by `tp_rank`. TP+DP raises for a model not constructed from the checkpoint | Per-rank shards | Exact resume, also on [another layout](#resuming-under-another-layout) |
| **CP** | B | Loaded at construction via `load_distributed_model()` | Per-rank shards | Exact resume, also on [another layout](#resuming-under-another-layout), CP on or off included. Checkpoint has HF keys, model has CP wrapper keys |
| **EP / ETP / EP+CP / EP+TP** | B | Loaded at construction; the checkpoint holds the hub-spelled full expert tensors, not the rank-local slices the EP model registers | Per-rank shards (matching fingerprint) | If the model was built from anything but the checkpoint, the loader refuses the resume |
| **[PP / PP+EP](../parallelism/pipeline-parallelism.md)** | B at the default `use_grouped_gemm`, else stage-aware A | Path B: the stage loader reads the trained tensors at construction. Path A (and a best-model load): each rank maps the merged index's hub names onto the unsplit model (`ModuleLayoutView`, with the conversions the stage snapshotted), then onto its stage through `global_parameter_name`, and reads only those. A missing stage-retained tensor raises, as does a stage shard absent from this node's copy. On per-node output storage the locally-absent cross-stage tensors are skipped. | Per-rank shards, gated on the fingerprint **and** `pp_stage_partition` | Any topology drift raises, with no warm-restart fallback. PP+EP expert weights load at construction only, so a stage not built from the resume directory raises, on every rank at once. |

Every whole-weight read into an already-built model (Path A and every best-model load) first maps the checkpoint
onto the live names with `ModuleLayoutView` (`halo/checkpoint/hub_layout.py`). The view replays the conversions the
save reverted, so a per-expert checkpoint lands in fused experts. It plans the keys with the lazy loaders' planner
(`halo/model_loading/checkpoint_keys.py`), so a resume and a lazy build read a checkpoint the same way.
`resolve_checkpoint_weights()` (`halo/checkpoint/reading.py`) finds the tensors, taking the index first (read as the
map itself, so a key-set read opens no shard), then a single `model.safetensors`, then a legacy `pytorch_model.bin`.
Each reader keeps its own verdict on an empty, per-rank or torn directory. Global rank 0 decides whether the
checkpoint is readable and broadcasts that verdict, so a torn file sends all ranks to the base-Trainer fallback
together. A rank-local read failure after a positive verdict raises.

Because the Path-B base is rebuilt fresh, `load_resume_weights` restores adapters separately, from the checkpoint root
or `resume_adapter/` (`restore_adapters`, `halo/checkpoint/parallel/adapters.py`). It slices native EP expert adapters
per rank and copies each PEFT attention adapter into the live tensor behind its saved key, at the live dtype. A
single-process or DDP PEFT run's adapter-only checkpoint is restored the same way rather than through the base
Trainer's `load_adapter`, which recasts bf16 adapters to fp32 before the optimizer is built over them. Before any
copy, every rank matches the file, key for key at the saved shape, to what a save of the live model writes: the PEFT
selection over the attention adapters, `modules_to_save` and their persistent buffers, and each EP layer's gathered
expert layout (every expert along dim 0). A missing, unexpected or reshaped tensor raises on every rank, naming the
keys. It can come from a changed `lora_r` or `lora_target_modules`, a file without the expert half a run trains, or a
short copy on one node. A LoRA scaling other than the saved `adapter_config.json`'s raises the same way, and so do
saved attention tensors on a model without PEFT. The attention and the expert verdicts are each joined across ranks
before either set of adapters copies a tensor ([PEFT](../optimization/peft.md#checkpoint-saving)).

Under `bias_update`, the router balancing biases live in the family's own checkpoint slot. They are saved in
`model.safetensors` at their trained fp32 (`balancing_param_keys` exempts them from the bf16 cast) and are
served at those values. Under `bias_update_transient`, they are a plain per-layer attribute that is not
exported anywhere ([mechanism](../training-methods/callbacks.md#balancingbiascallback)). In both modes, the
save rank writes the biases to `router_balancing_biases.pt` and every rank restores them
([The balancing sidecar](../training-methods/callbacks.md#the-balancing-sidecar)). The export tools re-apply
them through `apply_training_sidecars`, either into the native slots of an adapter merge or re-read at fp32
from a source that carries weights.

### Checkpoint detection

`resume_checkpoint_from_config()` (`halo/entrypoints/run_setup.py`) reads `resume_from_checkpoint`. `true`
auto-detects the newest `checkpoint-N` in `output_dir` with its `trainer_state.json` present on every rank, passing
over newer step directories that a save never completed, and raises if only incomplete ones exist. An explicit path
must exist with its trainer state on every rank, and unset or `false` returns `None`. When auto-detection finds
nothing, the run is fresh and the non-empty `output_dir` guard applies (`overwrite_output_dir: true` bypasses it).
Under `full_state_save_steps`, `true` takes the newest complete full state
([Full-state interval](#full-state-interval)).

The selection logic is `resolve_resume_checkpoint()` (`halo/checkpoint/parallel/resume_source.py`), which is
also called by `trainer.train(resume_from_checkpoint=True)`, so a Python-API resume picks the same checkpoint
(the base Trainer would pick the highest-numbered directory, complete or not). Each FS-aware save rank lists
its own `output_dir`; rank 0 merges the lists and broadcasts them, and each candidate's completeness is one
all-reduce, so every rank picks the same checkpoint, or raises over it.

On resume, every incomplete step directory is moved into `output_dir/_incomplete_checkpoints/` on each save
rank that holds a copy, with the data kept (a taken name is given a `.1`, `.2` suffix). A torn directory left
in place and numbered above the next saves would take a rotation slot. Rotation orders by mtime, but falls back
to step order on a mount whose mtimes it does not trust (fuse/S3), where `save_total_limit: 1` would delete the
complete checkpoints instead. Nothing is moved if the resume raises. The `_` prefix keeps the directory out of
the Hub push and export copies, but it does count as content for a later fresh run's `output_dir` guard.

### Configuration

The resume settings are `resume_from_checkpoint`, `save_strategy`, `save_steps`, `save_total_limit`,
`save_only_model`, `save_on_each_node`, `allow_optimizer_warm_restart` and `save_sharded_ep`
([Configuration Reference](configuration-reference.md)). `resume_from_checkpoint` takes `true` to auto-detect or a
`checkpoint-N` path. `save_only_model` selects between the warm restart and the exact resume described below, and the
output filesystem declaration forces `save_on_each_node`. Every training script under `scripts/training/` supports
resume.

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

Exact resume uses `torch.distributed.checkpoint.state_dict` to save per-rank optimizer shards, without
gathering to rank 0, and `set_optimizer_state_dict` to restore them. The restore is gated on the
`optimizer_meta.pt` fingerprint, which records `world_size`, `pp_size`, `ep_size`, `cp_size`, `tp_size`,
`expert_tp_size`, `ep_scope`, `nvlink_domain_size`, `use_hsdp` (saved as `hsdp`), `use_grouped_gemm`,
`fsdp_shard_ep1_experts`, `expert_replica_size` and the optimizer class.

`reshard_fsdp2_modules` runs on every FSDP2 module before the shard save and before the FSDP2 weight load. HF
evaluates right before the end-of-training save under `eval_strategy: steps`, and that eval-only forward leaves
transient unsharded parameters, which the torch APIs cannot map to FQNs, so the save would hold no optimizer state.

**Multi-group EP deduplicates the replicated half.** Because the EP groups are DP replicas, the FSDP-ignored
parameters (the whole EP module) and their moments are identical across an `expert_replica_group`. Gradients are
averaged over the group, and `AdamWBF16` rounding is keyed by step and parameter name. Only the lowest rank in the
group keeps the moments in its shard, and its peers read them back from it. On Qwen3.5-397B-A17B at 512 GPUs and
`ep64`, this reduces 8 copies to one, lowering the EP optimizer state from about 14 TB to about 1.8 TB.

A peer reads the writer's shard when it tracks replicated parameters and holds no state for any of them. This includes
an empty shard, since expert-only LoRA leaves a peer nothing else. A never-stepped optimizer is saved zero-initialized,
not empty, and a run with every EP-layer parameter frozen reads no writer's shard. A stateless optimizer (plain SGD)
writes no state on any rank, so its peers read the writer's shard too. A resume where a peer's node lacks that shard
raises, and `allow_optimizer_warm_restart: true` loses nothing there. The dedup requires a shared output filesystem. On
a per-node one, every rank writes its own copy and the save warns once. `expert_replica_size` in the fingerprint
records how many shards collapsed into one (`1` for every dense run and every default `ep1` run).

Both reads of a resume, this rank's shard and, for a follower, the writer's, run under the node's
`max_concurrent_loading` throttle, as does the save. Every rank enters it
([Multi-Node → Model loading](../parallelism/multi-node.md#model-loading)). Each rank's host copy of its state
stays inside the throttle from the offload to the end of its shard write, so a node holds at most that many copies
at once, which is what the low-RAM warning estimates. The throttle also staggers a resume's reads, but each rank
keeps its state until the collective apply, so a node holds all of the copies whatever `max_concurrent_loading` is
set to. The warning under-counts there, and lowering `max_concurrent_loading` does not help.

**FSDP2 replicas keep a copy each.** Nothing deduplicates FSDP2's shards, so on a shared filesystem each extra replica
adds one more copy of its moments. The sizes below are for AdamW, which keeps two moments per parameter. `use_hsdp`
writes them once per NVLink domain: at R domains a full fine-tune's checkpoint is 1 + 2R times its weights, where 1D
FSDP2's is 3 times. Several EP groups over several domains shard the non-expert parameters inside each group, so those
moments are written once per EP group. At G groups and a non-expert share f of the parameters the checkpoint is
3 + 2f(G − 1) times its weights.

Every restore verdict is rank-uniform, so all ranks restore, warm-restart or raise together:

- **Fingerprint mismatch** that no [remap](#resuming-under-another-layout) covers gives a warm restart, with a warning
  naming each differing key (`saved='<absent>'` for a key the meta lacks). A meta without `expert_replica_size` holds every rank's own expert moments in its
  shards, so they restore under any replica size.
- **Shards absent on every rank** give a warm restart, or raise when the directory still proves state was written
  (other ranks' shards, or a fingerprint-matched meta on a non-shared filesystem where a restart permuted the
  ranks' node placement). **Shards on a subset** under a matching fingerprint raise as torn.
- **Unrestorable saved state** raises. It is either shards whose `optimizer_meta.pt` is missing or unreadable, or a
  replicated `optimizer.pt` with no shards next to it. The former is an interrupted save, since the meta is written
  after every rank's shard, and the latter is a non-sharded run's state, since a sharded save does not write one.
- **A meta with no fingerprint at all** is refused outright in every mode, with no warm-restart fallback:
  nothing records the sharding that produced those layouts.
- **FQN drift** raises. It means the shard neither holds state for a trainable parameter nor lists it in its
  `param_groups`. A parameter it tracks but holds no state for passes, because it never received a gradient, like
  GptOss sinks under a sink-dropping kernel. A replica follower raises too if its writer's shard holds state, but none
  under the replicated FQNs.
- **A restore that passes every gate and still fails** on some rank raises on every rank, naming the failing ranks and
  the first one's error. This can be an unreadable shard, a replica writer's shard out of reach, a CUDA OOM in
  `set_optimizer_state_dict`, or a moment shaped unlike its parameter.

With `allow_optimizer_warm_restart: true`, an interrupted save or a failed restore becomes a warm restart
(rank 0 warns with the same summary); the other gates keep their outcomes. Deleting every
`optimizer_shard_*.pt` and `optimizer_meta.pt` is the explicit warm-restart opt-in. Resuming a
sharded-optimizer checkpoint in a non-sharded mode (single GPU, DDP) raises, because the base Trainer's loader
only reads `optimizer.pt`/`.bin`.

#### Resuming under another layout

A run without EP, ETP or PP resumes its optimizer state on another world size, `use_hsdp`, `tensor_parallel_size` or
`context_parallel_size` layout, with no setting to turn on. Turning CP on or off counts, since the names are compared
without the levels its wrapper adds. The new layout must write per-rank shards itself: one GPU without FSDP2, or DDP,
still refuses them. The save records in `optimizer_meta.pt` which index ranges of every global tensor each shard holds
(`halo/checkpoint/parallel/optimizer_remap.py`). When the fingerprint differs, each rank opens the shards that overlap
the slices it now holds, memory-mapped and under the node's `max_concurrent_loading` throttle, and copies its part
out. Every moment and step count is restored bit for bit, and rank 0 logs `Remapping the optimizer state onto this
run's layout` with the keys that changed. The param groups are the resuming run's own. TP or CP on or off can change how
many there are. Every group then takes the saved LR schedule, as long as the groups share one. If their learning rates
differ, a changed count raises and names both counts.

A rank rebuilds its whole state or the run warm-restarts, never a mix. These keep the warm restart, and rank 0's
warning says which one applied:

- a run or a checkpoint with EP, ETP or PP. Any change under PP raises.
- a changed `optimizer_class`, `use_grouped_gemm`, `ep_scope` or `fsdp_shard_ep1_experts`.
- a parameter that only one of the two runs trains or that has another global shape.
- a checkpoint with a fingerprint but no table: one from an earlier release, or one whose optimizer state is not
  shaped like its parameters (FlashAdamW), which the save warns about.
- nodes that read different `optimizer_meta.pt` files, as when one kept another run's checkpoint under the same step on
  a non-shared filesystem. The gates above still apply: a node whose file is missing or unreadable, or carries no
  fingerprint at an unchanged world size, makes the resume raise.

A remap that fails partway is a failed restore: a missing or unreadable shard, or shards that do not cover what a rank
holds, raises on every rank unless `allow_optimizer_warm_restart: true`. On a **non-shared output filesystem** a rank
reads only its own node's shards. The remap works there when those cover its slices, as one HSDP replica does for
another, and otherwise raises, naming the absent files. Copy every node's `optimizer_shard_*.pt` and
`optimizer_meta.pt` into the checkpoint directory on every node, or resume from a shared filesystem.

Keep the global batch size (per-device batch × data-parallel size × accumulation) across the change, so that the
resume skips the samples the run already trained on. RNG states are per rank and do not carry over to ranks the save
did not have.

Checkpoint rotation (`save_total_limit`) runs only after every Halo sidecar is on disk and never after a failed save,
so the base Trainer does not delete the oldest checkpoint before this save's optimizer shards exist. Under
`save_only_model: false`, a checkpoint that cannot carry its optimizer state counts as a failed save:
`OptimizerShardStore.save` raises on every rank when any rank could not produce or write its state (joined over the
store after the throttled writes), so the checkpoint is never committed and rotation does not run. The shards its
peers wrote stay behind without the `optimizer_meta.pt` that would vouch for them. The known trigger is an optimizer
whose `state_dict` refuses the live sharding (FlashAdamW on unevenly-sharded DTensors). `save_only_model: true` is
the explicit opt-in for weights-only checkpoints.

**Disk check.** Rotation happens after the new save, so `save_total_limit` + 1 checkpoints coexist at the peak (one
more save when no limit is set, since nothing is deleted then). The `checkpoint-N` directories already in `output_dir`
(a resume) are part of this peak, so only the remainder is counted, but never less than the next save. At trainer
construction, each filesystem's save rank estimates one checkpoint and compares the peak to the free space of
`output_dir`'s nearest existing parent (`verify_checkpoint_disk_space`, `halo/checkpoint/parallel/disk_budget.py`).
The estimate counts:

- the model at the run dtype, sized from a config-only meta shell so sharded layouts need no gather;
- the adapters alone where a PEFT or native expert-LoRA save writes only those, with the expert adapters at the
  full expert count that their gather writes;
- under `merge_expert_lora_on_save`, the merged model plus the unmerged adapters it resumes from;
- unless `save_only_model`, the optimizer state each rank writes, counted as AdamW's: two moments per trainable element
  of its own shard, at the parameter's dtype, without the expert moments it leaves to the replica group's writer. One
  all-reduce sums them, over the world on a shared filesystem and per node on node-local ones, so every
  [replica's copy](#warm-restart-vs-exact-resume-torchrun) counts. For a run without per-rank shards, the check counts
  the one state the save rank writes.
  Under `full_state_save_steps`, one checkpoint in every `full_state_save_steps / save_steps` of the peak, rounded
  up, is billed that state.

Below 1.1x the check warns. Below 1.0x it raises on every rank when the run builds AdamWBF16 or the stock AdamW. Muon,
FlashAdamW and SGD keep less than two moments, and the state of an optimizer the caller passes in is unknown. A run on
one of these is refused only when its weights alone do not fit, and warned when the whole estimate does not. A sharded EP
save and a PP save split the weights over the nodes of a node-local filesystem, but the check counts them whole there,
which is an upper bound. fp32 master weights are written at fp32 while the check sizes the weights at the run dtype, so
it under-counts such a run: the checkpoint of a small EP2 model with fp32 masters is 1.21 times the estimate.
`save_strategy: "no"` skips the check. If the shell cannot build the model, the check warns that it could not size
it.

#### Full-state interval

`full_state_save_steps: N` on a `save_only_model: true` run makes every save on a multiple of `N` a full
state. That save runs as under `save_only_model: false`, so it carries the optimizer state, `scheduler.pt` and
the RNG files, and the other saves stay weights-only. No file is removed from a finished checkpoint, so each
directory keeps the mtime of its save, which rotation orders by. The save at `max_steps` is a full state only
when `max_steps` is a multiple of `N`, and it takes a rotation slot either way, so a run can end with no full
state on disk.

`reject_unusable_full_state_save_steps` in `halo/trainers/construction/trainer_rules.py` runs before the
resume resolves and again at trainer construction. It refuses the key without `save_only_model: true` and
`save_strategy: steps`, and an `N` that is no positive multiple of a whole-number `save_steps`. It also refuses a
`save_total_limit` below `N / save_steps`: rotation keeps the newest `save_total_limit` checkpoints, and the
newest full state is up to `N / save_steps - 1` saves behind the newest one. A run that sets
`metric_for_best_model`, as `load_best_model_at_end` does, needs one more, since rotation keeps the best-model
checkpoint in one of the slots.

`resume_from_checkpoint: true` takes the newest complete step directory on a multiple of `N` that holds
optimizer state on every rank, and rank 0 logs the newer checkpoints it passes over. In a sharded mode that
state is the shard meta, which the save writes after every rank's shard. Whether this run's layout can restore
the shards is decided where it is for any other resume
([Resuming under another layout](#resuming-under-another-layout)). The run trains the steps it passed over
again, evaluations included, and saves over their directories. With no such directory, as before the
first full state, it takes the newest complete checkpoint and rank 0 warns. An explicit path is resumed as
given. The entry scripts and `trainer.train(resume_from_checkpoint=True)` pick through the same
`resolve_resume_checkpoint()` call with the same key. A directory off a multiple of `N` never counts as a full
state, even when an earlier run left optimizer state in it.

A kill while rotation deletes a checkpoint can leave a directory that still holds `trainer_state.json`. The
delete gave it a new mtime, so rotation ranks it above the checkpoints saved before the kill and can delete
the newest full state one interval early. Remove such a directory before the resume.

#### Interrupted saves

Resume detection recognizes a checkpoint by its `trainer_state.json`, so that file is published last.
`_save_checkpoint` writes it as `.trainer_state.json.uncommitted` and renames it, synced with its directory, only
after every other file is on disk and before rotation. Each FS-aware save rank does this for its own copy, and a
failure raises on every rank. A save rank with no uncommitted copy to rename counts as a failure, since rotation
would otherwise remove the last checkpoint a resume takes. The base save's Hub push (per `hub_strategy`) starts only
after that commit. On a per-node output filesystem, it uploads global rank 0's node's copy, holding that node's
optimizer shards only (a multi-node PP run there refuses `push_to_hub`:
[PP rejected combinations](../parallelism/pipeline-parallelism.md#rejected-combinations)). Every strategy but `end`
uploads the top level of `output_dir` at each save (`_*` and `checkpoint-*` excluded), which includes `log/run.log`
and a GRPO run's `completions/` parquet (prompts included). `checkpoint` and `all_checkpoints` also upload the
checkpoint directory (training state included). `end` pushes only from a final `save_model` or `push_to_hub` call,
which no training script makes.

A resumed run that saves a step it saved before writes into that step's existing directory. Every save therefore first
removes the completion markers there (`trainer_state.json`, its uncommitted spelling, `optimizer_meta.pt`,
`resume_adapter.json`) and the per-rank resume files (`optimizer_shard_*.pt`, `rng_state*`, `prefetch_pending*`), on
each filesystem's save rank and before any rank writes. A save that stopped mid-weights, mid-sidecars or mid-shards (a
preemption, a full disk) thus leaves a step directory with no `trainer_state.json`. `resume_from_checkpoint: true`
passes over that directory and moves it out of rotation's reach with a warning, while an explicit path to it raises.
Removing the per-rank files first also keeps a merged directory intact, because the optimizer-shard and RNG writers
truncate an existing name and a [shard merge](#expert-parallelism-ep-eptp-epcp) hard-linked these files into that
directory.

> [!NOTE]
> **accelerate launch**
>
> Under `accelerate launch` (DDP or accelerate-managed FSDP), `save_only_model: false` is always
> supported, and HF Trainer and accelerate's FSDP plugin restore the optimizer, scheduler, and RNG
> states.

## Multi-node

The save rank and the listing for resume detection follow the output filesystem
([above](#checkpoints-and-training-resume)). On a shared filesystem, the trainer forces `save_on_each_node`
off, because each node's local rank 0 would otherwise write and rotate the same files. On a non-shared
filesystem, it forces `save_on_each_node` on, and each node must hold an equivalent checkpoint directory at
the same path, which its local rank 0 creates before a barrier.

`save_pretrained` from transformers only writes weights and config where `is_main_process` is true and the process is
global rank 0. Halo's two plain-model calls therefore run inside `save_pretrained_on_save_rank`
(`halo/checkpoint/parallel/writing.py`): the trainer's base save for a DDP or single-process model, and the embedding
trainer's sentence-transformers backbone save. Inside it, the filesystem-aware save rank writes the weights, which is
each node's local rank 0 on a per-node output filesystem and global rank 0 alone on a shared one. Halo's own savers
and PEFT adapter saves write on that rank without it.

In a gathered save, the non-writers wait in the next chunk's gather while the writer flushes a part, so
`DIST_NCCL_TIMEOUT_MINUTES` must cover one part (`save_max_shard_size`) at the filesystem's write speed. The last
part and the index are joined over the c10d store (`DIST_STORE_TIMEOUT_HOURS`).

WandB's automatic run ID is stamped per launch. To continue a WandB run, export `WANDB_RUN_ID` and
`WANDB_RESUME=allow` ([Environment variables](configuration-reference.md#environment-variables)).

A write that fails on any rank (ENOSPC, EIO, a stale NFS handle) stops the whole job at the next collective
with that rank's real error. `DeferredRankFailure` (`halo/runtime/consensus.py`) records the local failure,
lets every rank finish the collectives, then raises everywhere.

## Troubleshooting

These symptoms are specific to checkpoints. For the rest of Halo, see [Troubleshooting](troubleshooting.md).

- **`missing keys: ['lm_head.weight']` on resume:** this is expected for `tie_word_embeddings=true` models
  (Qwen3), whose `lm_head.weight` shares storage with the embedding.
- **`resume_from_checkpoint: true` but starts at step 0:** `output_dir` holds no `checkpoint-N`
  directory, so the run warns `no checkpoint found` and starts fresh. Check the path.
- **TP resume shape mismatch or hang:** the load needs a device mesh whose `mesh_dim_names` include
  `"tp"` (a 2-D `(dp, tp)` mesh resolves to its `tp` sub-mesh), and all ranks must reach the same checkpoint
  dir. The weights are gathered, so only the optimizer shards need the saving run's `tp_size`.
- **OOM saving TP gathered:** each `full_tensor()` reconstructs one whole matrix on the save rank, so a huge
  embedding can exceed host RAM even though the write streams. Lower `save_max_shard_size`, reduce
  `tp_size`, or give the node more host RAM.
- **A re-saved VLM fails to reload as a VLM:** the save only kept the tokenizer, dropping
  `preprocessor_config.json`, `processor_config.json` and `chat_template`. The tools save the full processor
  through `load_processing_class` (`halo/model_loading/tokenizer_setup.py`). The exception is an adapter from
  a `text_only_model` run, which is merged or converted with the run's tokenizer and no processor files.
  `reattach_vision_tower.py` restores those for serving.
- **An export serves different routing or sinks than training:** the router-balancing biases
  (`router_balancing_biases.pt`, the only copy for families with no native slot) and the GptOss sink policy
  (`training_provenance.json`) are not in the weights. Use `merge_peft_adapters.py` or `convert_to_bf16.py` to
  export, which re-apply them through `apply_training_sidecars`. Otherwise, near-tied top-k picks flip against
  training with no error. A `bias_update_transient` bias has no slot to land in, and both tools name its routers
  in a warning ([The balancing sidecar](../training-methods/callbacks.md#the-balancing-sidecar)).

## Related pages

[Trainer Architecture](trainer-architecture.md) · [Expert Parallelism](../parallelism/expert-parallelism.md) ·
[Tensor Parallelism](../parallelism/tensor-parallelism.md) · [Context Parallelism](../parallelism/context-parallelism.md) ·
[Pipeline Parallelism](../parallelism/pipeline-parallelism.md) · [Multi-Node](../parallelism/multi-node.md)
