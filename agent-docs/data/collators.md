# Collators

Collators turn tokenized samples into batches. They handle padding, sequence packing, completion-only label
masking, and per-sequence position IDs, and they live in `halo/data/collators/`. `factory.py` selects
among the SFT collators of `padded.py` and `packing.py` after `collator_rules.py` refuses the option combinations none can serve. All of them share the span resolver and label rule in
`halo/data/completion_spans.py` and the turn terminators in `halo/data/turn_markers.py`.

The per-method leaves (`smpo.py`, `vlm.py`, `self_distill.py`, `classification.py`, `offline_grpo.py`, `vlm_preference.py`) are built by their own trainers and scripts. For a prefix-LM model (PaliGemma), the VLM collators in `vlm.py` and `self_distill.py` write `token_type_ids` from the labels and handle the processor's `<bos>` and appended newline as described in [SFT → Vision-language models](../training-methods/sft.md#vision-language-models). Every VLM collator passes the processor one image list per row (`run_vlm_processor`), since the Gemma 3 and Gemma 4 processors read a flat list as one row's images and refuse a batch of several rows. Audio clips are decoded and passed as a single flat list in row order. The processor's expanded audio tokens and their opening and closing markers are masked from the labels, as are the image and video placeholder tokens and markers. `fixed_shape.py` wraps any of them for a consumer that freezes buffer shapes on the first batch.

| Collator | Packing | Padding-Free | Completion Masking | Position IDs |
|----------|---------|--------------|-------------------|--------------|
| `DataCollatorForCompletionOnlyLM` | No | No | Yes | No |
| `DataCollatorWithPacking` | Yes | No | No | reset per sequence |
| `DataCollatorForCompletionOnlyLMWithPacking` | Yes | No | Yes | reset per sequence |
| `DataCollatorWithFlattening` | No | Yes | No | reset per sequence |
| `DataCollatorWithFlatteningAndCompletionMask` | No | Yes | Yes | reset per sequence |
| `DataCollatorForCausalLMWithPadding` | No | No | No | No |
| `DataCollatorForLanguageModelingWithVarlen` | No | No | No | No |

`DataCollatorForCausalLMWithPadding` is the SFT CP-mode padded route. It keeps the precomputed `labels`, which the
parent `DataCollatorForLanguageModeling` would otherwise rebuild from `input_ids` and crash on when they are ragged.
`DataCollatorForLanguageModelingWithVarlen` is TRL's own SFT collator, extended to give attention the varlen set of a
one-document batch ([One-document batches](#one-document-batches)).

`select_data_collator()` picks one from the YAML config, so you rarely construct these directly.

## Collator classes

These constructor notes matter when you build one directly:

- `response_prompt_template` (`str` or `List[int]`, the assistant-header template) is required for
  `DataCollatorForCompletionOnlyLM`, `DataCollatorForCompletionOnlyLMWithPacking` and
  `DataCollatorWithFlatteningAndCompletionMask`. The flattening one refuses `None` at construction.
  An empty template raises, since it would match every position and train on all tokens.
- `tokenizer` is required for every collator except `DataCollatorWithFlattening`, which defaults it
  to `None` and never uses it. `DataCollatorWithPacking` and its subclass refuse a left-padding tokenizer,
  whose leading pads would become an attended document.
- `pad_to_multiple_of` is set to `cp_size` under CP. The masked-label fill value is `-100`
  throughout.

`DataCollatorForCompletionOnlyLM`, which extends `DataCollatorForLanguageModeling`, masks the loss on everything
except assistant completion tokens (user and system tokens get `ignore_index`). If `response_prompt_template` is
not found in a sequence, that sequence is dropped from the loss.

`DataCollatorWithPacking` packs several sequences into a single sample. It resets position IDs at each boundary and
sets labels at `position_ids == 0` to `-100`, so the model is not penalized for predicting the first token of the
next document across a boundary.

It drops the dense `attention_mask`, since packed rows don't carry one (`coordinated_pack` leaves it out), so Flash Attention runs its varlen kernel over per-document `cu_seq_lens`, either passed by the collator or derived from the resetting position IDs. It also flattens the packed mini-batch into a single `[1, total_tokens]` row of real tokens only, because transformers only detects packed sequences at batch size 1 and a `[B>1, L]` batch would silently fall back to dense-causal attention.

On a flash run (the resolved backend `select_data_collator` reads) it also gives attention the varlen set of every multi-document row: `cu_seq_lens_q`/`cu_seq_lens_k` and host-int `max_length_q`/`max_length_k`, the values transformers would derive from the position IDs. No attention layer then needs to re-derive them, which would take a packed-row check, a `nonzero` and a max-length read-back per layer, each a device sync. A gradient-checkpointing recompute, reentrant or not, re-runs attention on the same set. A one-document row follows [One-document batches](#one-document-batches). PP keeps the packed rows separate, and those rows carry no set, because the schedule splits only batch-dim tensors. Each pipeline stage builds the set per microbatch instead, along with the segment markers its conv / linear-attention layers read ([PP packing](../parallelism/pipeline-parallelism.md#packing)).

The set cuts a step of packed Qwen3-8B SFT from 310 host syncs to 24 and makes it 9.5% faster, from 13,141 to 14,391 tok/s/GPU, with identical losses at step 1 and step 2. The runs used FA4 and FSDP2 (8× B300, s4096, 1.2.0, five rounds).

The flatten drops inter-row padding, because every kept pad carries position 0 and would become its own varlen segment, and the FA4 backward has a fixed cost per segment.

Where the pads must be kept (a fixed-shape batch), the position IDs of the tail are a ramp that restarts every `PAD_TAIL_SEGMENT_CHUNK` (256) tokens, so the tail is a few no-op segments.

Whether packed documents stay isolated depends on the family ([Document isolation under packing](#document-isolation-under-packing)).

The non-varlen path builds a dense `[L, L]` mask over the flattened row, where `L` is the token count of the whole batch (up to `per_device_train_batch_size × max_length`), so it runs out of memory at long context. `select_data_collator` warns you to keep `per_device_train_batch_size` at 1 on this path.

The packing collator reads a row's documents from its `seq_lengths` field. TRL's `pack_dataset()` emits this for `bfd` and `bfd_split`, and `coordinated_pack` adds it to `wrapped` rows. It has one entry per piece of a source document. Pieces are cut at document ends and at the row edge, and the entries sum to the row length. A document cut by the row edge is split into two pieces in two rows, each isolated from the other documents in its row.

The first token of a piece has no earlier token in its row to be predicted from, so its label is masked like any
document's first token, including when the piece continues a cut document. Such a continuation restarts its
`position_ids` at 0 too, so it doesn't see the prefix. When the collator masks completions, the tail of a cut assistant
turn trains nothing, since a span only starts at an assistant marker within the piece. Prefer `bfd_split` over
`wrapped` in this case.

Rows without `seq_lengths` (such as a corpus baked by an earlier release) are collated as one document, so
concatenated documents will attend to each other. The collator warns once per instance when it sees such rows. Both
online packing (`packing: true` at training time) and the offline `prepare_dataset.py` pipeline accept all three
strategies (see [Pre-Processing](dataset-preparation.md#parameters)).

`DataCollatorForCompletionOnlyLMWithPacking` adds completion masking to packing. It masks each packed sub-sequence
independently and falls back to standard completion masking for non-packed input.

`DataCollatorWithTreePacking` builds packed rows of prefix-sharing trees (`tree_packing: true`). The SFT script builds
it, not the factory ([Tree Packing](../optimization/tree-packing.md)).

`DataCollatorWithFlattening` is padding-free: it flattens the batch into one `[1, total_tokens]` sequence and emits
the Flash Attention varlen kwargs. Its output keys are `input_ids`, `labels`, `position_ids` (reset per sequence),
`cu_seq_lens_q`/`cu_seq_lens_k` and `max_length_q`/`max_length_k`. The first token of every sub-sequence is masked
out of the labels, since it cannot be predicted from the previous document by the causal shift.

`DataCollatorWithFlatteningAndCompletionMask` adds completion masking to padding-free rows.

### One-document batches

Without the varlen set, transformers checks whether a row is packed (`_is_packed_sequence`, a device sync) in every flash attention layer of an unpacked batch-1 row before its dense kernel. It does this again on each checkpoint recompute, so gradient checkpointing does it twice per layer and step. The SFT script passes `emit_varlen_one_document=True` to `select_data_collator`, so a batch that is one unpadded document (an unpacked batch-1 row, or a one-document packed or `wrapped` row) also carries the set. The set is `cu_seq_lens_q/k` `[0, S]` and host-int `max_length_q/k` `S`, as transformers derives them from its positions (`single_row_varlen_kwargs` in `halo/models/segment_markers.py`). Attention then runs the varlen kernel over one segment and no layer checks the row.

Every other tensor of the batch is the one the route builds without the set. With neither packing nor completion
masking, the factory returns `DataCollatorForLanguageModelingWithVarlen` built with TRL's `pad_token_id` and
`pad_to_multiple_of`, or `None` where the set does not apply, and then TRL builds its own collator.

The set is passed on FA2, FA3 and FA4 only. It is not passed to models whose GatedDeltaNet layers also read it
(Qwen3.5/3.6, Qwen3-Next), because the delta rule would then take its varlen path. On FA4, it is also not passed to
models whose attention the varlen kernels refuse (`fa4_varlen_refusal`). Gemma 2 has a softcap, so its one-document
rows keep FA4's dense kernel. `supports_one_document_varlen_set` in `collator_rules.py` decides this. The set is never
passed under CP, where Ulysses passes its own `cu_seqlens`, or PP, where each stage builds the set of its packed
microbatches. Teacher distillation does not take it either, because its batch also reaches the teacher.

A batch of several rows, or a single padded one, takes transformers' mask path, and a multi-document packed row carries
the set of its documents. A remote-code forward that declares no `**kwargs` raises on the set at the first step, as it
does on a packed row's.

### Teacher tokens

`TeacherTokensCollator` (`teacher_tokens.py`) wraps the student's collator for a
[cross-tokenizer](../training-methods/distillation/teacher-distillation.md#cross-tokenizer) teacher-distillation
run so the student's collator never sees the teacher's columns. It right-pads `teacher_input_ids` with a
`teacher_attention_mask`, and places `student_group_ids` at the student's attended positions, so any padding side
and `pad_to_multiple_of` keep them next to their tokens. Both group columns are padded with `-1`.

### Offline GRPO

The trainer, not this factory, builds `OfflineGRPODataCollatorWithPadding` and, under CP,
`OfflineGRPOCPDataCollatorWithPadding` ([Offline GRPO](../training-methods/grpo/offline.md)).

## Factory `select_data_collator()`

`halo/data/collators/factory.py` picks the collator from config flags and refuses the combinations no collator can
serve:

```python
from halo.data.collators.factory import select_data_collator

collator = select_data_collator(
    tokenizer=tokenizer,
    padding_free=True,
    train_on_completions_only=True,
    assistant_message_template="<|im_start|>assistant\n",
)
```

Its flags are keyword-only, and `train_on_completions_only` is required. With `packing` above batch 1, the collator
merges the mini-batch's packed rows into one row, which doesn't change document isolation or throughput. The factory
warns that you should raise `max_length` instead if you want a longer pack. `keeps_packed_rows` suppresses the warning,
and only the PP seam sets it. Setting `pad_to_multiple_of` alongside `packing` or `padding_free` raises, because those
rows have no padding.

Pass `model_config` and `generation_config` so they reach
`resolve_eos_token_ids(tokenizer, model_config, generation_config)`. Without them the collator falls back
to the tokenizer's EOS alone, which mis-masks any family whose turn terminators live in
`config.eos_token_id` (GLM-4) or `generation_config.json` (gpt-oss's `<|call|>`, Gemma 4's
`<|tool_response>`). The SFT script passes both from its model. `train_on_last_assistant_only=True`
requires `train_on_completions_only=True` and raises otherwise.

| Configuration | Collator |
|---------------|----------|
| CP + packing | Rejected: the Ulysses CP attention path has no per-document boundaries, so packed documents would attend across each other |
| PP + padding_free | Rejected: the flattened width varies per step while the pipeline's P2P buffers are frozen after the first |
| PP + packing on a model whose conv / linear-attention layers read no boundary at all (KDA, Lightning Attention-2, Inkling's short convolutions) | Rejected whatever `allow_cross_document_linear_attention` says, because no marker reaches those layers and they cross the kept rows' documents; each stage rebuilds the segment markers GatedDeltaNet and LFM-2 ShortConv read ([PP packing](../parallelism/pipeline-parallelism.md#packing)) |
| CP + completion masking | `DataCollatorForCompletionOnlyLM` (CP mode) |
| CP | `DataCollatorForCausalLMWithPadding` (a label-preserving `DataCollatorForLanguageModeling` subclass in `padded.py`) |
| padding_free + completion masking | `DataCollatorWithFlatteningAndCompletionMask` |
| padding_free | `DataCollatorWithFlattening` |
| packing + completion masking | `DataCollatorForCompletionOnlyLMWithPacking` |
| packing | `DataCollatorWithPacking` |
| completion masking only | `DataCollatorForCompletionOnlyLM` |
| none | `DataCollatorForLanguageModelingWithVarlen` where one-document batches take the set, else `None` (TRL builds its own) |

In the YAML, `packing`, `packing_strategy`, `padding_free` and `eval_packing` come from TRL's `SFTConfig`. `train_on_completions_only` and `assistant_message_template` come from `ConversationRenderArguments` and `train_on_last_assistant_only` from `SFTScriptArguments`, both in `halo/configs/sft.py`:

```yaml
padding_free: false
packing: true
train_on_completions_only: true
assistant_message_template: "<|start_header_id|>assistant<|end_header_id|>\n\n"
train_on_last_assistant_only: false
```

`assistant_message_template` must be the tokenizer's exact assistant-header encoding (the ChatML form above for Qwen;
see [Constraints](#constraints)), and a missing or non-rendering marker raises at startup.

For a pre-processed dataset, the SFT script derives the flags from the data, not the config. It sets
`packing` from `metadata.packed`, because offline-packed chunks still need the packing collator's
per-document position IDs. It also disables completion masking at runtime, because the baked `labels` are
authoritative ([SFT Dataset Pre-Processing](dataset-preparation.md)).

After building its collator a script calls `disable_trl_dataset_prep` (`halo/entrypoints/data_setup.py`). This sets
`dataset_kwargs: {skip_prepare_dataset: true}` and clears `packing` and `padding_free` on the TRL config, because
TRL reads both again at collator selection and would otherwise substitute its own collator over rows it never
tokenized. A custom script must call this too. A user `dataset_kwargs` or `dataset_text_field` is refused at
startup (`reject_trl_dataset_prep_args`).

## Document isolation under packing

A packed row is correctly isolated if changing the content of document A does not change the logits of
document B. The table below shows the verdict for each family. The collator emits correct `position_ids`
everywhere, but a family's forward has to carry them into its mask, and non-attention mixers carry state
along the sequence regardless of the mask.

When the on-policy GRPO trainers pack micro-batches (`packed_microbatch_tokens`), flattening several rows into one varlen call, these same rules apply, with no opt-in. The trainers refuse at construction a family whose rows cross documents (the rows below marked refused, and the families `allow_cross_document_linear_attention` would admit for SFT), compressed-KV layers and attention that reads a token's row index. An RL step that crosses documents corrupts the policy gradient without a trace ([Packed micro-batches](../training-methods/async-grpo/performance.md#packed-micro-batches)).

| Family | Attention layers | Other layers |
|---|---|---|
| Qwen3 (dense + MoE), Qwen3-VL, GLM-4 MoE Lite, Laguna, Gemma 4, and dense Llama, Qwen2, Mistral, Ministral 3, Mixtral, OLMo3, Cohere2, Gemma 1, 2 and 3, and PaliGemma | isolated on their supported backends | — |
| Inkling | isolated | four depthwise causal convs per layer **cross by construction** — the modeling reads `seq_idx` but its call sites never forward kwargs, so no emission can reach them; `packing` and `padding_free` are **refused** unless `allow_cross_document_linear_attention` |
| Inkling 2 | isolated — `inkling2_relative_flex` reads the documents off `position_ids`; `padding_free` is refused (no varlen flash kernel) | the four depthwise causal convs per layer are isolated by the family's patches, which stop each tap at its document's start |
| Mistral4 | isolated — flash reads the `position_ids` the attention hands its interface; dense clean to grouped-GEMM reduction noise | — |
| GPT-OSS | isolated on flash only; eager/SDPA/flex **leak** — the model's mask kwargs omit `position_ids`, so the packed row runs as one dense causal sequence | — |
| DeepSeek-V4 (eager-only) | isolated on the training path (`use_cache=False`; a live cache suppresses the packed mask) | the CSA/HCA compressors cut KV windows at row indices and judge their causality by position, so every document after the first attends the row's first windows — `packing` and `padding_free` are **refused** |
| Qwen3.5 / 3.6, Qwen3-Next | isolated | GatedDeltaNet reads `seq_idx` for the conv and `cu_seq_lens_q` for the delta rule, and the collators and SMPO's padding-free forward emit both for the family, so its boundaries reach the kernels. Only the `fla` / `causal-conv1d` fast paths consume them (both installed in the images). The torch fallbacks take neither, so a multi-document row would cross in both the conv and the scan. The factory therefore refuses `packing` / `padding_free`, and SMPO its `padding_free`, unless transformers' own fast-path predicates hold |
| Qwen3.8-Flash-Next | isolated — its sparse (QSA) layers run Halo's block-sparse kernel per `seq_idx` document (the tiled path under `full_determinism` or where that kernel cannot run), and a packed row without `seq_idx` is refused ([Qwen3.8-Flash-Next](../models/qwen4_exp.md#attention-and-rows)) | GatedDeltaNet as Qwen3.5; the per-layer embedding's n-gram history and dilated conv restart at every `seq_idx` document start |
| Bailing / Ling | Ling 2.0, Ring: isolated on flash only (`patch_remote_llama_flash_template`); eager/SDPA **leak** — the remote file builds its mask from `attention_mask` alone ([Bailing/Ling](../models/bailing.md#attention-and-packing)). Ling 3.0: flash refused, MLA on SDPA leaks the same way, so Ling 3.0 cannot pack | Ling 3.0 KDA and Ring's Lightning-Attention-2 linear layers — **cross**. The KDA op accepts a `cu_seqlens` kwarg, but the model forward never threads kwargs down to it, so no boundary reaches it, as with Inkling's convs |
| GLM-5 Next | both layer types receive the 2D padding mask `create_recurrent_attention_mask` builds, so no packed-boundary parameter reaches the DSA attention either — flat packing **crosses**, so it is refused; [tree packing](../optimization/tree-packing.md) isolates it (the DSA forward reads the plan's path links) | KDA linear attention — **crosses** under flat packing, because no boundary reaches it, as with Bailing/Ling; isolated under tree packing (conv and scan segmented by the plan) |
| LFM-2 | isolated | ShortConv is isolated exactly: the collators and SMPO's padding-free forward emit `seq_idx` for this family and both conv paths honor it |
| Zaya | isolated — flash needs `patch_zaya_packed_document_isolation` | CCA convolution + delayed-value recurrence — isolated exactly by the same patch, which restarts both at every document start ([Zaya](../models/zaya.md#document-isolation-under-packing)) |
| Cohere2 MoE | isolated on every backend, no patch needed — the forward feeds `position_ids` into mask construction and through layer kwargs to the attention interface | — |
| Nemotron-H | isolated on FA4, FA2 and SDPA | the Mamba conv and scan are isolated exactly: the collators and SMPO's padding-free forward emit `seq_idx` for the family, and Halo's scan runs each document from a zero state ([Nemotron-H](../models/nemotron-h.md#mamba-layers)) |
| Muse Glimmer | isolated on FA4, FA2 and SDPA, no patch needed — the forward feeds `position_ids` into both mask constructions (full and sliding); measured on CPU (SDPA) and on GPU (FA4, FA2 and plain SDPA). Training path only: a live cache suppresses the packed mask (`use_cache=False`) | — |
| Muse Spark | isolated on FA4, no patch needed — the decoder passes its kwargs, which carry the collator's `cu_seq_lens` set on a flash run and the packed `position_ids`, to every attention call, and feeds `position_ids` into both mask constructions (full and sliding); measured on GPU (FA4) at EP1, at EP2 and with Liger's kernels ([Muse Spark → Tests](../models/muse-spark.md#tests)) | — |
| Step-3.7 Flash | isolated on SDPA and eager, no patch needed — the forward feeds `position_ids` into both mask constructions (full and sliding); bit-exact through dense layers, MoE layers add expert-summation reduction noise (~1e-7 fp32). Training path only: a live cache suppresses the packed mask (`use_cache=False`, as DeepSeek-V4) | — |

`select_data_collator` refuses these families' multi-document rows. Its checks read the text sub-config
too, so a composite (VLM) wrapper is covered:

- GPT-OSS, Bailing / Ling (Ling 2.0, Ring, Ling 3.0) and GLM-5 Next raise under packing on a non-varlen backend
  (`reject_dense_attention_rows`). They set `dense_packing_leaks` on their `MoEFamilySpec`, which
  `has_dense_packing_leak` in `halo/models/segment_markers.py` reads. The SFT script also runs that check before the
  model load, against the backend the loader will resolve. Use a flash backend or turn packing off. Ling 3.0 and
  GLM-5 Next have no flash backend.
- DeepSeek-V4 and any other model whose `layer_types` declare a compressed-KV layer (the `"compressed"` kind in
  `halo/models/attention/layout.py`: `compressed_sparse_attention` and `heavily_compressed_attention`) raise under
  `packing` and `padding_free` on every backend (`reject_compressed_kv_rows`). Positions restart per document, but the
  compressor windows are cut at row indices, so a later document reads another document's compressed KV as its own
  context. Train with padded batches. The SFT script runs the same check before the model load, and `prepare_dataset.py`
  before an offline `--pack_sequences` pass. The SFT trainer runs it for a packing or padding-free collator passed to it
  directly (`reject_multi_document_collator`, keyed on the same two collator roots as the CP gate), and SMPO for its
  `padding_free` forward.

`halo/models/segment_markers.py` decides which families get which segment markers and holds the kernel refusal
below. It is shared by the collators and SMPO's padding-free forward. LFM-2's ShortConv is matched by family.
GatedDeltaNet is matched by the layers a config declares, under any `model_type`: `linear_attention` in
`layer_types` on a config that also carries GatedDeltaNet's `linear_num_key_heads` and `linear_num_value_heads`
split. Kimi Delta Attention uses the same layer name but declares a single `linear_num_heads`, so it gets no
markers.

A model with GatedDeltaNet layers is also refused if its markers would be emitted but not read.
transformers selects the segment-aware linear-attention kernels at modeling-import time with
`is_causal_conv1d_available()` and `is_flash_linear_attention_available()`, requiring the package to
be installed, `fla >= 0.2.2`, and a CUDA-capable torch.

Otherwise the torch fallbacks drop `seq_idx` and `cu_seq_lens_q`, which lets conv and recurrent state
run across document boundaries while attention stays isolated, and nothing in the loss would show it.
SFT's `packing` and `padding_free` and SMPO's `padding_free` are therefore refused unless those same
predicates hold, so the refusal always matches the kernels transformers selected. The production images
satisfy them.

A linear-attention layer no segment marker reaches is refused unless the run opts in. `find_unmarked_sequence_mixer` in
`halo/models/segment_markers.py` finds such layers outside the families that read segment markers: hybrid layer groups
(`layer_group_size` above 1, as in Ring's Lightning Attention-2 and Ling 3.0's KDA), `linear_attention` layer types
(GLM-5 Next's KDA), and the sequence mixer a family spec names in `unmarked_sequence_mixer` (Inkling's short
convolutions).

On every backend, SFT's `packing` and `padding_free` (checked before the model load and again when the collator is
selected) and SMPO's `padding_free` raise through `reject_unmarked_sequence_mixer_rows`. This is true even for flash,
where the softmax layers isolate the documents and the loss shows nothing. The SFT trainer also raises when given a
packing or padding-free collator directly (`reject_multi_document_collator`). It reads the opt-in that the factory
records on the collators it builds, and leaves a tree collator to its plan. You can train such rows anyway with
`allow_cross_document_linear_attention: true` (`SFTScriptArguments`, `SMPOConfig`), which logs a warning. The recurrent
state of these layers then carries from each document of a row into the next.

The opt-in does not admit GLM-5 Next. That family runs on dense backends only, where its DSA layers read only the
padding mask. The SFT script (before the model load) and the collator factory therefore refuse its flat packing before
the opt-in is read, and its `padding_free` needs a varlen kernel it does not have. Tree packing skips this check and
refuses the opt-in, because its plan segments the linear-attention layers of every family it admits
([Tree Packing](../optimization/tree-packing.md)).

Distillation does not use packed rows. The teacher script builds its collator without packing, and
self-distillation refuses `packing` and `padding_free`.

A model whose text tower is outside the table above and the family specs gets a warning on every backend
(`packing_isolation_is_measured`, `halo/models/segment_markers.py`). BERT- and BART-family decoders, OPT and BioGPT
leak on dense backends, and GPT-Neo and Moshi on flash too.

## Constraints

- `packing` and `padding_free` are mutually exclusive. Packing concatenates documents into rows of at most
  `max_length` (flattened to one row of real tokens outside PP, as in [Collator classes](#collator-classes)),
  while padding-free flattens the unpacked rows to a single variable-length tensor. Use packing for short
  sequences and padding-free for long or variable ones.

- Both are built for a varlen Flash Attention backend. The gate checks the model's resolved
  `_attn_implementation` against `VARLEN_ATTN_IMPLEMENTATIONS` (`flash_attention_2/3/4`,
  `halo/models/attention/selection.py`) and consults no list of model families.

    On any other backend, `padding_free` raises because nothing reads its `cu_seq_lens` kwargs, and `packing` warns
    because it builds a dense `[L, L]` mask per layer. If the family's dense path leaks documents, packing raises too
    ([Document isolation](#document-isolation-under-packing)). DeepSeek-V4 refuses both on every backend, since its
    compressed-KV windows cross documents. Gemma 4 gets the warning, and its shipped config packs at batch 1. See
    [Padding-Free Collator](../optimization/padding-free-collator.md).

- A softcapped model (Gemma 2) is refused on FA4's varlen kernels, which packed, padding-free and multi-row padded
  batches all use. The check runs before the model loads and again in `select_data_collator`
  (`reject_fa4_varlen_training`). If you leave `attn_implementation` unset, you get FA2 there
  ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)).

- Padding-free is incompatible with Context Parallelism, and packing is rejected under CP.
  Under CP use the padded collator, which sets `pad_to_multiple_of=cp_size`.

- Completion masking requires an `assistant_message_template` matching the tokenizer's exact
  assistant-header encoding. Unmatched sequences are dropped from the loss.

    `select_data_collator`, the self-distillation collators and the VLM collator refuse a marker that the
    chat template never renders, because that would mask every label and the run would train zero tokens
    at loss ≈ 0. The text probe renders both a plain and a `thinking` assistant turn, so a marker that
    gpt-oss harmony only emits under thinking passes it and is caught per batch instead.

    `select_data_collator`, the VLM collators and the text self-distillation collator also refuse assistant turns that
    end in no turn terminator (`reject_untrainable_completions`). They render two exchanges through the chat template
    and mask them under the route's span policy: the packed policy for packed and padding-free rows, the
    self-distillation policy for self-distillation, and the padded policy for every other route. They refuse only when
    no probed conversation that the marker matches trains a span. A text tokenizer without a chat template is not
    probed.

    A template borrowed from another family (a Gemma template on PaliGemma,
    whose turns close with `<end_of_turn>` while its eos is `<eos>`) is refused until `eos_token` names
    the token it closes a turn with. A template that ends a turn at the next role marker (GLM's) passes
    through the model config's terminator set.

    Because the self-distillation policy runs a terminator-less span to the end of the row unless another role's turn begins first, it only refuses a setup where every span meets such a turn. An example is a marker written from the turn before (`<|im_end|>\n<|im_start|>assistant\n`) on a base checkpoint whose only terminator is `<|endoftext|>`, where each reply's own `<|im_end|>` opens the next turn. The packed and padding-free routes accept a terminator-less template too, since their policy runs the final turn to the end of the row, but they also refuse the marker above, because the reply's own `<|im_end|>` cuts the final turn. Padded rows refuse every terminator-less template. The offline bake and tree packing do not run this probe.

## EOS, pad, and the response template

The turn terminator is the resolved terminator set, the ids a served model stops at. A turn ends at
the first token in the union of the tokenizer's EOS, the model config's `eos_token_id` (scalar or list;
`text_config.eos_token_id` only where the top level declares none) and the generation config's
`eos_token_id` (`resolve_eos_token_ids`, `halo/data/turn_markers.py`). Role-marker templates need the model config's
list, because GLM-4 ends an assistant turn with `<|user|>` or `<|observation|>` and lists both in `config.eos_token_id`.
Tool calls need the generation config's, because gpt-oss ends a call with `<|call|>` and Gemma 4 with
`<|tool_response>`, which no model config lists.

The resolver reads the checkpoint's files, not a server, so whether a generation-config id ends a served turn depends
on whether the server applies that list. vLLM 0.32 adds the `eos_token_id` list of the `generation_config.json` it
loads to the stop ids of every request, unless the request sets `ignore_eos`. That file is the model's own unless
`--generation-config` names another directory, and `--override-generation-config` does not reach it. Serving gpt-oss
with harmony off, as Halo's vLLM image does, changes none of this, so a stock gpt-oss turn stops at `<|call|>`. A
stop that file does not list reaches a rollout only through `rollout_stop_tokens`
([Tool calls](../training-methods/async-grpo/episodes.md#tool-calls)).

A run reads both from its model, `model.config` and `model.generation_config`. The generation config comes
from the checkpoint's `generation_config.json`, whatever class loads the model. A `text_only_model` load,
whose model config is the text sub-config, therefore resolves the same set as the composite load wherever that
file lists the top level's ids. An `eos_token` setting that names an id a config already lists keeps that
list, via `sync_special_token_id` on both configs, so GLM's role markers and gpt-oss's `<|call|>` stay
terminators and stay in the exported generation config. An id outside the list replaces it. A
[pre-processed](dataset-preparation.md) bake with the same `eos_token` resolves the same set from the
checkpoint's two files.

A distinct pad token that only the generation config lists is not treated as a terminator (Qwen3, Qwen-VL and gpt-oss
list `<|endoftext|>` there). Otherwise, a right-padded row whose turn has no real terminator would train the model to
predict pad, because the first trailing pad would close the span. Instead, that turn falls through to the warn-and-mask
path. A pad that is the tokenizer's eos or is named in the model config's `eos_token_id` is still a terminator, as in
Qwen3.5, 3.6 and 3.8, which name their pad `<|endoftext|>` in `text_config.eos_token_id`.

Set `assistant_message_template` to the assistant role token alone if the model adds a thinking
marker before the content (GLM's `<|assistant|></think>` vs `<|assistant|><think>…`, Qwen3's
`<think>` blocks). The full template `"<|assistant|></think>"` only matches the non-thinking render,
so it silently drops every thinking turn from the loss. The role token matches every assistant turn
and produces the same span for the non-thinking ones.

The completion-only collators find each turn at its role token and unmask from there to that turn's first
terminator, stopping at the next response start or at another role's turn. A turn of another role starts at an occurrence of the marker's first token, when that token is special (gpt-oss's `<|start|>`, ChatML's `<|im_start|>`) and the full marker does not follow it. A plain first token (`###`) does not bound anything, because it also
starts markdown inside an answer. A first token that is itself a terminator does not bound anything either,
because it would end each span before the reply's own terminator. A marker written from the turn before it,
`<|im_end|>\n<|im_start|>assistant\n`, starts with such a token.

A truncated turn, or one the template closes with a token outside the set (gpt-oss's `<|end|>`), therefore
yields an empty span and does not borrow a later turn's terminator. So a gpt-oss answer followed by a user
turn and a tool call never trains on through them to the call's `<|call|>`. An answer whose text spells the
opener (a literal `<|im_start|>user`) tokenizes to it, so its span ends there and, with no terminator before
it, trains nothing. Likewise, a literal terminator in an answer ends its span early.

The packed and padding-free routes add a global end-of-sequence fallback, which substitutes the last
position only when the sequence has no terminator at all. The padded route has no fallback, because the
last position is pad on a padded row, so a terminator-less turn is masked out entirely there.

A row's last assistant turn is closed at tokenization time. This is needed for templates that only close a
turn when the next role marker appears (GLM's native ones, tool data included), because they write nothing
after the last turn of a row. Left open, that turn would be masked under the padded and packed policies,
because an earlier turn's role marker keeps the end-of-sequence fallback from firing. Under the
self-distillation policy, or without completion masking, it would train with no stop.

If a row ends on an assistant turn with no terminator from the resolved set, it gets the token the template
writes after such a turn when the conversation continues (`resolve_final_turn_closer`,
`halo/data/chat_render.py`). For GLM, that is `<|observation|>` after a tool call and `<|user|>` after an
answer. The last turn then trains the same stop it trains mid-row and that a served model stops at.

The probe renders a turn of the row's kind (a tool call or an answer) twice, once closed and once followed by
a tool reply or a user turn. It does this once per template, terminator set and tools declaration. The row
takes the tokenizer's eos if a probe render raises, if the closed turn is not a token prefix of the followed
turn, or if the first token after the closed turn is not in the resolved set.

The text renders append the closer to the token ids (`close_final_assistant_turn`, `halo/data/chat_render.py`), in the text row maps (flat SFT, teacher-distillation and tree rows, the offline text bake) and in the student and teacher branches of the text self-distillation collator. A cross-tokenizer teacher-distillation row also passes the closer's decoded text to the teacher, which tokenizes it with the rest of the row. The VLM renders (the runtime collators, their over-length filter and the offline VLM bake) append the closer to the text (`render_vlm_training_text`, `halo/data/vlm_render.py`), because a processor tokenizes and pads in one call, and they probe the processor's template. On a prefix LM, the closing token lands ahead of the newline the processor appends.

For SMPO (text and VLM), DPO text and offline-GRPO, `_close_completions`
(`halo/data/pipeline/prompt_completion.py`) appends the tokenizer's eos to completions that do not end on a token
from the same set. DPO message rows keep TRL's path
([DPO → Text rows](../training-methods/preference/dpo.md#text-rows)). The async-GRPO re-render does not add
anything to the template's own render.

A turn the template terminates is left exactly as it is. A row that ends on a user or tool turn, like a
generation prompt, takes nothing. A tool-call turn ends at its stop, so gpt-oss's `…<|call|>` and Gemma
4's `…<tool_call|><|tool_response>` take nothing after them, and the span ends there.

A span restarts after a block the template writes into the model's own turn. Gemma 4 does this for the
tool's reply, which it renders inside the model turn that called the tool, with the answer after it and
no new marker:
`<|turn>model\n<|tool_call>…<tool_call|><|tool_response>response:…<tool_response|>ANSWER<turn|>`. When
served, the model stops at `<|tool_response>`, the client writes the reply, and the model resumes after
`<tool_response|>`. Mistral 4's hub template does the same after `</s>`
(`[TOOL_RESULTS]…[/TOOL_RESULTS]ANSWER</s>`).

`resolve_span_bounds` (`halo/data/completion_spans.py`) reads both bounds, the turn opener and this block
(`find_injected_block`), off the tokenizer and chat template once per collator, tree map or bake. The block probe
renders one tool round with two answers and finds a block where the call's span ends at a stop and neither a terminator
nor the marker's first token comes between that stop and the answer. It then takes the stop as the block's opener, the
block's last special token as its closer, and the block's first token, where special, as its head. The closer is read
only up to where the round rendered with no answer ends, since what the template writes past that point opens the answer
(Gemma 4's thought channel after a reply with thinking on) and trains with it. `resolve_completion_spans` ends a span at
the opener and opens a new one after the closer, past every further block that opens at the opener or the head (one
reply per parallel call).

The row trains the call and its stop, then the answer and its terminator, but never the tool's output. Under
`train_on_last_assistant_only` the answer is the last span. A closer is searched only up to the next terminator, which
no reply holds. Every completion route takes both bounds: the padded, packed and padding-free collators, the VLM and
self-distillation collators, tree rows and both offline bakes. A template that opens a new turn for the answer, or
renders no tool round, yields no block, so its spans end at their terminators alone.

A turn the template writes in segments is trained as a whole. Muse Glimmer opens each segment at the marker
and closes all but the turn's last with `<|eom|>`, which does not end a turn:
`<|start|>assistant to=self<|message|>REASONING<|eom|><|start|>assistant to=user<|message|>ANSWER<|eot|>`.
Every tool call but a turn's last is closed the same way. Muse Spark's template does this too, and also
closes a commentary before a call with `<|eom|>`. Inkling and Inkling 2 open each segment of a model message
at `<|message_model|>` and close its thinking, its text before a call and every call but the last with
`<|end_message|>`, so those are trained with the answer. Under
`assistant_message_template: <|start|>assistant`, gpt-oss's templates close an analysis channel with
`<|end|>` and open the final channel at the marker, so that analysis is trained with the answer. On the hub
template and `gpt-oss-harmony.jinja` this is the last turn's analysis. On `gpt-oss-multiturn.jinja` it is the
empty analysis segment written before every turn's answer
([GPT-OSS → Chat template](../models/gpt-oss.md#chat-template)). When served, the model writes the whole run,
including the inner markers.

`resolve_span_bounds` reads that closer as a third bound, via `find_segment_closer`. Its probe renders
one reply with its reasoning (`reasoning_content`), and the closer is the special token immediately
before a second marker that no terminator and no other role's turn precede. Under the padded and packed
policies, a span that no terminator closes continues through the next marker if the closer is immediately
before it, so the turn is one span, under `train_on_last_assistant_only` too. The span's marker must open
a message, at the row's start or immediately after a terminator or the closer, and the span must not
contain an earlier closer, so text that spells the marker does not join anything. A closer before another
role's turn does not end anything, and a turn whose last segment has no terminator trains nothing. The
self-distillation policy's single scan already goes through a turn's markers. Every other recipe's
template writes a reply as one segment and yields no closer, and so does gpt-oss under the final-channel
marker its recipes pass.

Every completion mask locates its spans with `resolve_completion_spans` in `halo/data/completion_spans.py`, under one
of three declared policies:

- `PADDED_SPAN_POLICY` is the padded route's, described above.
- `PACKED_SPAN_POLICY` adds the global end-of-sequence fallback the packed and padding-free routes take.
- Under `SELF_DISTILL_SPAN_POLICY`, the span starts after the marker and runs to the first terminator after it. It can
  cross later markers, because gpt-oss's analysis and final blocks are one completion, but it never crosses into
  another role's turn. If no such turn follows, a terminator-less span falls back to the end of the row.

All three go through `resolve_spans_or_warn`, which applies the policy and, if the marker never matched
or every span closed at `-1`, warns that the sequence trains zero tokens and returns the no-span
verdict, a fully-masked row. `build_span_labels` then refills the spans, copying each from `input_ids`
or from already-masked `labels`, and optionally restoring each span's closing token from `input_ids`
(the packed route's EOS rescue).

The padded collator and the self-distillation and VLM label builder (`build_training_labels`) share one batch masker
built on top of it, `mask_batch_to_completion_spans`, which also takes an optional `attention_mask` to restrict the span
search to a row's real tokens.

It also takes `extra_ignore_token_ids` (media tokens on the VLM path) and masks them after the span refill, since the
refill copies from `input_ids` and masking them first would bring every extra id inside a completion span back as a
trainable target.

A VLM run keeps its processor's padding side, and some processors pad left (Gemma 4, Nemotron 3.5 Super VL). With
`train_on_completions_only: false`, `VLMDataCollator` and its self-distillation subclass also mask the first token of
each left-padded row, because the only logit that predicts it sits at a pad.

The offline label bake (`prepare_dataset.py`, `_completion_only_labels`) calls `resolve_spans_or_warn` and
`build_span_labels` directly on `list[int]` and applies the same `extra_ignore_token_ids` mask after the refill.

The packed and padding-free collators instead mask each sequence separately, copying spans out of
`labels` so that a document boundary keeps its own masking. The bake takes its policy from the
artifact it writes (`PACKED_SPAN_POLICY` when that artifact is packed), so a preprocessed dataset and
the same YAML on a raw dataset train on the same tokens when a turn is missing its terminator.

When `pad_token_id == eos_token_id` (e.g. GLM-4, which uses `<|endoftext|>` for both), completion masking
is unaffected because the completion-only collators detect turn boundaries in `input_ids`, not `labels`.
The full-label collators (`DataCollatorWithPacking`, `DataCollatorForCausalLMWithPadding`) restore the
real EOS from `input_ids` at every real position after the parent collator's value-based masking
(`collate_preserving_precomputed_labels`). Offline-precomputed `labels` pass through untouched, since
their baked `-100` spans are authoritative.

## Per-message loss flags on the VLM path

`message_loss_mask_field` names a boolean carried by every assistant message of a raw VLM row, beside its role and
content (so it travels in the row's `fields_json`, with no schema change). `true` leaves that assistant turn out of
the loss while keeping its tokens in the context; `false` trains it as usual. The flag is removed before the chat
template renders, so the rendered text and token positions are unchanged.

`VLMDataCollator` reads one flag per assistant message and passes the train/not-train flags to `build_training_labels`
(`halo/data/completion_spans.py`). Each completion span is paired with the last assistant marker at or before its
start, and spans of flagged turns are dropped; everything outside the remaining spans stays at the ignore index. The
number of rendered assistant markers must equal the number of assistant messages, or the collator raises: a marker
inside a message's text would shift every flag onto the wrong turn. Gemma 4 rows with tool calls and Muse Glimmer
replies with reasoning write one assistant turn under several markers and therefore raise. A missing or non-boolean
flag on any assistant message raises too.

The field requires `train_on_completions_only: true` and is refused on text rows, pre-processed datasets (whose labels
are baked), and `token_sources` runs. It belongs to `SFTScriptArguments` only
([Configuration Reference](../reference/configuration-reference.md#sftscriptarguments)); teacher distillation does
not read it.
