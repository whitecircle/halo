# Collators

Collators turn tokenized samples into batches. They live in `halo/data/collators/`, and they handle padding, sequence packing, completion-only label masking and per-sequence position IDs. `factory.py` selects among the SFT collators in `padded.py` and `packing.py`, after `collator_rules.py` refuses the option combinations that none of them can serve. All of them share the span resolver and label rule in `halo/data/completion_spans.py` and the turn terminators in `halo/data/turn_markers.py`.

The per-method collators (`smpo.py`, `vlm.py`, `self_distill.py`, `classification.py`, `offline_grpo.py`, `vlm_preference.py`) are built by their own trainers and scripts. For a prefix-LM model (PaliGemma), the VLM collators in `vlm.py` and `self_distill.py` write `token_type_ids` from the labels, and they handle the processor's `<bos>` and appended newline as described in [SFT → Vision-language models](../training-methods/sft.md#vision-language-models).

Every VLM collator passes the processor one image list per row (`run_vlm_processor`), since the Gemma 3 and Gemma 4 processors read a flat list as one row's images and refuse a batch of several rows. Audio clips are decoded and passed as a single flat list in row order. The processor's expanded audio tokens and their opening and closing markers are masked from the labels, as are the image and video placeholder tokens and markers.

`fixed_shape.py` wraps any of these collators for a consumer that freezes its buffer shapes on the first batch.

| Collator | Packing | Padding-Free | Completion Masking | Position IDs |
|----------|---------|--------------|-------------------|--------------|
| `DataCollatorForCompletionOnlyLM` | No | No | Yes | No |
| `DataCollatorWithPacking` | Yes | No | No | reset per sequence |
| `DataCollatorForCompletionOnlyLMWithPacking` | Yes | No | Yes | reset per sequence |
| `DataCollatorWithFlattening` | No | Yes | No | reset per sequence |
| `DataCollatorWithFlatteningAndCompletionMask` | No | Yes | Yes | reset per sequence |
| `DataCollatorForCausalLMWithPadding` | No | No | No | No |
| `DataCollatorForLanguageModelingWithVarlen` | No | No | No | No |

For padded SFT rows in CP mode, the collator is `DataCollatorForCausalLMWithPadding`. It keeps the precomputed
`labels`. The parent class, `DataCollatorForLanguageModeling`, would otherwise rebuild the labels from the
`input_ids` and crash on them when they are ragged.

`DataCollatorForLanguageModelingWithVarlen` is TRL's own SFT collator, but it is extended to give attention
the varlen set of a one-document batch ([One-document batches](#one-document-batches)).

You don't usually construct these directly. `select_data_collator()` picks one from your YAML config.

## Collator classes

If you instantiate a collator yourself, these rules apply:

- `DataCollatorForCompletionOnlyLM`, `DataCollatorForCompletionOnlyLMWithPacking` and
  `DataCollatorWithFlatteningAndCompletionMask` all require `response_prompt_template`, which can be
  either a `str` or a `List[int]`, and is the template for the assistant header. The flattening one
  refuses `None` at construction. An empty template raises, because it would match at every position, and
  all the tokens would be trained on.
- All of the collators require a `tokenizer`, except for `DataCollatorWithFlattening`, which defaults it
  to `None` and never uses it. `DataCollatorWithPacking` and its subclass refuse a left-padding tokenizer,
  because the leading pads would become an attended document.
- `pad_to_multiple_of` is set to `cp_size` if you use CP. The fill value for the masked labels is `-100`
  everywhere.

`DataCollatorForCompletionOnlyLM` is a subclass of `DataCollatorForLanguageModeling` that only computes loss on the assistant completion tokens. User and system tokens are masked out by setting them to `ignore_index`. If a sequence doesn't contain `response_prompt_template`, it's dropped from the loss.

`DataCollatorWithPacking` packs several sequences into a single sample. At the boundaries of each document it resets the position IDs and sets the labels at `position_ids == 0` to `-100`. This way, the model isn't penalized for predicting the first token of the next document across a boundary.

It also drops the dense `attention_mask`, because packed rows do not have a dense attention mask (`coordinated_pack` leaves it out). Flash Attention then uses its varlen kernel on the per-document `cu_seq_lens`, either passed in by the collator or derived from the resetting position IDs.

Finally, it flattens the packed mini-batch into a single `[1, total_tokens]` row that contains only real tokens. This is because transformers only detects packed sequences at batch size 1. A `[B>1, L]` batch would silently fall back to dense-causal attention.

On a flash run (the resolved backend `select_data_collator` reads) it also gives attention the varlen set of every multi-document row: `cu_seq_lens_q`/`cu_seq_lens_k` and host-int `max_length_q`/`max_length_k`, the values transformers would derive from the position IDs. No attention layer then needs to re-derive them, which would take a packed-row check, a `nonzero` and a max-length read-back per layer, each a device sync. A gradient-checkpointing recompute, reentrant or not, re-runs attention on the same set. A one-document row follows [One-document batches](#one-document-batches). PP keeps the packed rows separate, and those rows carry no set, because the schedule splits only batch-dim tensors. Each pipeline stage builds the set per microbatch instead, along with the segment markers its conv / linear-attention layers read ([PP packing](../parallelism/pipeline-parallelism.md#packing)).

The set cuts a step of packed Qwen3-8B SFT from 310 host syncs to 24 and makes it 9.5% faster, from 13,141 to 14,391 tok/s/GPU, with identical losses at step 1 and step 2. The runs used FA4 and FSDP2 (8× B300, s4096, 1.2.0, five rounds).

The flatten drops inter-row padding, because every kept pad carries position 0 and would become its own varlen segment, and the FA4 backward has a fixed cost per segment.

Where the pads must be kept (a fixed-shape batch), the position IDs of the tail are a ramp that restarts every `PAD_TAIL_SEGMENT_CHUNK` (256) tokens, so the tail is a few no-op segments.

Whether packed documents can see each other depends on the family ([Document isolation under packing](#document-isolation-under-packing)).

The non-varlen path creates a dense `[L, L]` mask over the flattened row, where `L` is the total token count of the batch. That can be up to `per_device_train_batch_size × max_length`, so the path runs out of memory at long context. `select_data_collator` warns you to keep `per_device_train_batch_size` at 1 on this path.

The packing collator reads the documents in a row from the row's `seq_lengths` field. TRL's `pack_dataset()` emits this field for `bfd` and `bfd_split`, and `coordinated_pack` adds it to `wrapped` rows.

The field has one entry per piece of a source document. Pieces are cut at document ends and at the row edge, and the entries sum to the row length. A document that gets cut by the row edge is split into two pieces in two different rows, and each is isolated from the other documents in its row.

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

Its flags are keyword-only, and `train_on_completions_only` is required.

With `packing` above batch 1, the collator merges the mini-batch's packed rows into a single row. This doesn't
change document isolation or throughput. The factory warns that you should increase `max_length` instead if
you want a longer pack. `keeps_packed_rows` suppresses the warning, and only the PP seam sets it.

Setting `pad_to_multiple_of` together with `packing` or `padding_free` raises, because those rows don't have
any padding.

Pass `model_config` and `generation_config` so that they reach
`resolve_eos_token_ids(tokenizer, model_config, generation_config)`. Otherwise the collator falls back to the
tokenizer's EOS alone, which mis-masks any family that has turn terminators in `config.eos_token_id` (GLM-4)
or `generation_config.json` (gpt-oss's `<|call|>`, Gemma 4's `<|tool_response>`). The SFT script passes both
from its model.

`train_on_last_assistant_only=True` requires `train_on_completions_only=True`, and raises otherwise.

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

`assistant_message_template` has to be the exact encoding of the assistant header in the tokenizer (the ChatML
form above for Qwen, see [Constraints](#constraints)). If the marker is missing or doesn't render, the script
raises at startup.

When you use a pre-processed dataset, the SFT script sets the flags based on the data, not the config. It sets
`packing` based on `metadata.packed`, because offline-packed chunks still need the packing collator to get the
per-document position IDs. It also disables completion masking at runtime, because the baked `labels` are
authoritative ([SFT Dataset Pre-Processing](dataset-preparation.md)).

After it builds its collator, a script calls `disable_trl_dataset_prep` (`halo/entrypoints/data_setup.py`).
This sets `dataset_kwargs: {skip_prepare_dataset: true}` and clears `packing` and `padding_free` in the TRL
config, because TRL reads both of these again when it selects the collator and would otherwise use its own
collator on rows it never tokenized. If you write your own script, it must call this too. A user
`dataset_kwargs` or `dataset_text_field` is refused at startup (`reject_trl_dataset_prep_args`).

## Document isolation under packing

A packed row is correctly isolated if changing the content of document A does not change the logits of
document B. The table below shows the verdict for each family. The collator emits correct `position_ids`
everywhere, but a family's forward has to carry them into its mask, and non-attention mixers carry state
along the sequence regardless of the mask.

When the on-policy GRPO trainers pack micro-batches (`packed_microbatch_tokens`), flattening several rows into one varlen call, these same rules apply, with no opt-in. The trainers refuse at construction a family whose rows cross documents (the rows below marked refused, and the families `allow_cross_document_linear_attention` would admit for SFT), compressed-KV layers and attention that reads a token's row index. An RL step that crosses documents corrupts the policy gradient without a trace ([Packed micro-batches](../training-methods/async-grpo/performance.md#packed-micro-batches)).

| Family | Attention layers | Other layers |
|---|---|---|
| Qwen3 (dense + MoE), Qwen3-VL, GLM-4 MoE Lite, Laguna, Gemma 4, and dense Llama, Qwen2, Mistral, Ministral 3, Mixtral, OLMo3, Cohere2, Gemma 1, 2 and 3, and PaliGemma | isolated on their supported backends | — |
| Inkling | isolated | The four depthwise causal convs per layer **cross by construction**. The modeling does read `seq_idx`, but no call site forwards kwargs into them, so no emission can reach them. `packing` and `padding_free` are both **refused** unless `allow_cross_document_linear_attention` is set |
| Inkling 2 | isolated — `inkling2_relative_flex` reads the documents off `position_ids`; `padding_free` is refused (no varlen flash kernel) | the four depthwise causal convs per layer are isolated by the family's patches, which stop each tap at its document's start |
| Mistral4 | isolated — flash reads the `position_ids` the attention hands its interface; dense clean to grouped-GEMM reduction noise | — |
| GPT-OSS | isolated on flash only; eager/SDPA/flex **leak** — the model's mask kwargs omit `position_ids`, so the packed row runs as one dense causal sequence | — |
| DeepSeek-V4 (eager-only) | isolated on the training path (`use_cache=False`; a live cache suppresses the packed mask) | the CSA/HCA compressors cut KV windows at row indices and judge their causality by position, so every document after the first attends the row's first windows — `packing` and `padding_free` are **refused** |
| Qwen3.5 / 3.6, Qwen3-Next | isolated | GatedDeltaNet reads `seq_idx` for the conv and `cu_seq_lens_q` for the delta rule. The collators and SMPO's padding-free forward both emit those for the family, so the boundaries do reach the kernels. But they are only read by the `fla` / `causal-conv1d` fast paths, which are installed in the images. The torch fallbacks would not see them, and a multi-document row would cross in both the conv and the scan. For that reason the factory refuses `packing` / `padding_free`, and SMPO refuses `padding_free`, unless transformers' own predicates for its fast paths hold |
| Qwen3.8-Flash-Next | isolated — its sparse (QSA) layers run Halo's block-sparse kernel per `seq_idx` document (the tiled path under `full_determinism` or where that kernel cannot run), and a packed row without `seq_idx` is refused ([Qwen3.8-Flash-Next](../models/qwen4_exp.md#attention-and-rows)) | GatedDeltaNet as Qwen3.5; the per-layer embedding's n-gram history and dilated conv restart at every `seq_idx` document start |
| Bailing / Ling | Ling 2.0 and Ring are isolated on flash only (`patch_remote_llama_flash_template`). On eager/SDPA they **leak**, because the remote file builds its mask from `attention_mask` alone ([Bailing/Ling](../models/bailing.md#attention-and-packing)). Ling 3.0 cannot pack, because flash is refused and MLA on SDPA leaks the same way | Ling 3.0 KDA and Ring's Lightning-Attention-2 linear layers — **cross**. The KDA op accepts a `cu_seqlens` kwarg, but the model forward never threads kwargs down to it, so no boundary reaches it, as with Inkling's convs |
| GLM-5 Next | Both layer types get the 2D padding mask that `create_recurrent_attention_mask` builds, so the DSA attention doesn't get a packed-boundary parameter either. Flat packing is refused because it **crosses**. [Tree packing](../optimization/tree-packing.md) isolates the documents, because the DSA forward reads the plan's path links | KDA linear attention — **crosses** under flat packing, because no boundary reaches it, as with Bailing/Ling; isolated under tree packing (conv and scan segmented by the plan) |
| LFM-2 | isolated | ShortConv is isolated exactly: the collators and SMPO's padding-free forward emit `seq_idx` for this family and both conv paths honor it |
| Zaya | isolated — flash needs `patch_zaya_packed_document_isolation` | CCA convolution + delayed-value recurrence — isolated exactly by the same patch, which restarts both at every document start ([Zaya](../models/zaya.md#document-isolation-under-packing)) |
| Cohere2 MoE | isolated on every backend, no patch needed — the forward feeds `position_ids` into mask construction and through layer kwargs to the attention interface | — |
| Nemotron-H | isolated on FA4, FA2 and SDPA | the Mamba conv and scan are isolated exactly: the collators and SMPO's padding-free forward emit `seq_idx` for the family, and Halo's scan runs each document from a zero state ([Nemotron-H](../models/nemotron-h.md#mamba-layers)) |
| Muse Glimmer | The forward passes `position_ids` into both the full and sliding mask constructions, so FA4, FA2 and SDPA are isolated with no patch needed. Measured on CPU (SDPA) and on GPU (FA4, FA2 and plain SDPA). Only the training path is isolated, because with a live cache the packed mask is suppressed (`use_cache=False`) | — |
| Muse Spark | Isolated on FA4 with no patch needed, because the decoder passes its kwargs, which carry the collator's `cu_seq_lens` set on a flash run and the packed `position_ids`, to every attention call, and it feeds `position_ids` into both mask constructions, the full one and the sliding one. Measured on GPU (FA4) at EP1, at EP2 and with Liger's kernels ([Muse Spark → Tests](../models/muse-spark.md#tests)) | — |
| Step-3.7 Flash | No patch needed. SDPA and eager are already isolated, because the forward passes `position_ids` into both the full and sliding mask constructions. Bit-exact through the dense layers, while MoE layers add expert-summation reduction noise (~1e-7 in fp32). Only the training path is isolated, because a live cache suppresses the packed mask (`use_cache=False`, as in DeepSeek-V4) | — |

`select_data_collator` refuses multi-document rows for these families. It reads the text sub-config too, so a
composite (VLM) wrapper is also covered:

- GPT-OSS, Bailing / Ling (Ling 2.0, Ring, Ling 3.0) and GLM-5 Next raise if you pack on a non-varlen backend
  (`reject_dense_attention_rows`). These families set `dense_packing_leaks` on their `MoEFamilySpec`, which is
  read by `has_dense_packing_leak` in `halo/models/segment_markers.py`. The SFT script also checks for this
  before loading the model, using the backend that the loader will resolve. Either use a flash backend or turn
  packing off. Ling 3.0 and GLM-5 Next do not have a flash backend.
- DeepSeek-V4 and any other model that declares a compressed-KV layer in its `layer_types` (the `"compressed"`
  kind in `halo/models/attention/layout.py`: `compressed_sparse_attention` and `heavily_compressed_attention`)
  raise on every backend, both for `packing` and for `padding_free` (`reject_compressed_kv_rows`). Although
  positions restart for each document, the compressor windows are cut at row indices, so a later document
  would read another document's compressed KV as its own context. Train with padded batches. The SFT script
  checks for this before loading the model, and `prepare_dataset.py` checks before an offline
  `--pack_sequences` pass. If you pass the SFT trainer a packing or padding-free collator directly, it runs
  the check too (`reject_multi_document_collator`, which is keyed on the same two collator roots as the CP
  gate). SMPO runs it for its `padding_free` forward.

Which model families get which segment markers is decided in `halo/models/segment_markers.py`, which also
contains the kernel refusal below. The collators and SMPO's padding-free forward both use it. LFM-2's
ShortConv is matched by family. GatedDeltaNet is matched by the layers declared in the config, under any
`model_type`. The config must have `linear_attention` in its `layer_types` and also GatedDeltaNet's
`linear_num_key_heads` and `linear_num_value_heads` split. Kimi Delta Attention uses the same layer name, but
it declares a single `linear_num_heads`, so it doesn't get the markers.

A model with GatedDeltaNet layers is also refused if it would get markers that would not be read. transformers
selects the segment-aware linear-attention kernels at modeling-import time, using
`is_causal_conv1d_available()` and `is_flash_linear_attention_available()`. These require the package to be
installed, `fla >= 0.2.2`, and a CUDA-capable torch.

Otherwise the torch fallbacks drop `seq_idx` and `cu_seq_lens_q`, so the conv and recurrent state would flow
across document boundaries while attention stayed isolated. Nothing in the loss would show this. For that
reason, SFT's `packing` and `padding_free` and SMPO's `padding_free` are all refused unless the same
predicates hold, so the refusal always matches the kernels transformers picked. The production images satisfy
these predicates.

If no segment marker reaches a linear-attention layer, the model's multi-document rows are refused unless you
opt in. These layers are found by `find_unmarked_sequence_mixer` in `halo/models/segment_markers.py`. It looks
for layers outside the families that read segment markers: hybrid layer groups (`layer_group_size` above 1, as
in Ring's Lightning Attention-2 and Ling 3.0's KDA), `linear_attention` layer types (GLM-5 Next's KDA), and
the sequence mixer a family spec names in `unmarked_sequence_mixer` (Inkling's short convolutions).

On every backend, SFT's `packing` and `padding_free` raise through `reject_unmarked_sequence_mixer_rows`, and
so does SMPO's `padding_free`. That includes flash, where the softmax layers isolate the documents and the
loss shows nothing. SFT checks this before the model is loaded and again when the collator is selected. The
SFT trainer also raises when it is given a packing or padding-free collator directly
(`reject_multi_document_collator`). It reads the opt-in that the factory records on the collators it builds,
and leaves a tree collator to its plan.

You can still train on these rows if you set `allow_cross_document_linear_attention: true`
(`SFTScriptArguments`, `SMPOConfig`). You then get a warning in the log, and the recurrent state of these
layers carries from each document of a row into the next.

This opt-in does not work on GLM-5 Next. That family only has dense backends, and there its DSA layers only
read the padding mask. The SFT script, before loading the model, and the collator factory both check for this
and refuse its flat packing before they read the opt-in. Its `padding_free` also needs a varlen kernel that it
doesn't have. Tree packing skips this check and refuses the opt-in, because its plan segments the
linear-attention layers of every family it admits ([Tree Packing](../optimization/tree-packing.md)).

Distillation does not use packed rows. The teacher script does not use packing when it builds its collator,
and self-distillation refuses `packing` and `padding_free`.

If your model's text tower is not in the table above and not in the family specs, you get a warning on every
backend (`packing_isolation_is_measured`, `halo/models/segment_markers.py`). BERT- and BART-family decoders,
OPT and BioGPT leak on dense backends. GPT-Neo and Moshi leak on dense backends and on flash as well.

## Constraints

- `packing` and `padding_free` are mutually exclusive. Packing concatenates documents into rows of at most
  `max_length`, and outside PP, these are then flattened into a single row of real tokens, as in
  [Collator classes](#collator-classes). Padding-free takes the unpacked rows and flattens them into a single
  variable-length tensor. Use packing when you have short sequences and padding-free when you have long or
  variable-length ones.

- Both are designed to work with a varlen Flash Attention backend. The check is whether the model's resolved
  `_attn_implementation` is in `VARLEN_ATTN_IMPLEMENTATIONS` (`flash_attention_2/3/4`,
  `halo/models/attention/selection.py`). It does not consult any list of model families.

    On any other backend, `padding_free` raises, because nothing reads the `cu_seq_lens` kwargs it passes
    through. `packing` just logs a warning, since it builds a dense `[L, L]` mask for each layer.

    The exception to the warning is if the model family has a dense path that doesn't isolate documents. In
    that case, `packing` raises as well ([Document isolation](#document-isolation-under-packing)).

    DeepSeek-V4 is stricter and refuses both options on all backends, because its compressed-KV windows span
    documents.

    Gemma 4 just gets the warning, and its shipped config uses packing at batch size 1. You can read more on
    this in [Padding-Free Collator](../optimization/padding-free-collator.md).

- Softcapped models (Gemma 2) are refused on FA4's varlen kernels. Packed, padding-free and multi-row padded
  batches all use these. Halo checks for this before loading the model, and again in `select_data_collator`
  (`reject_fa4_varlen_training`). If you don't set `attn_implementation`, you get FA2 there
  ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)).

- Padding-free is incompatible with Context Parallelism, and packing is also rejected with CP. Use the padded
  collator with CP. It sets `pad_to_multiple_of=cp_size`.

- Completion masking requires an `assistant_message_template` that matches the tokenizer's exact
  assistant-header encoding. Any sequence that doesn't match is dropped from the loss.

    If the chat template never renders the marker, `select_data_collator`, the self-distillation collators and
    the VLM collator refuse it. Such a marker would mask every label, and the run would train on zero tokens,
    with the loss at ≈ 0. The text probe renders both a plain assistant turn and a `thinking` one, so a marker
    that gpt-oss harmony only emits under thinking passes the probe and is caught per batch instead.

    `select_data_collator`, the VLM collators and the text self-distillation collator also refuse assistant
    turns that have no turn terminator at the end (`reject_untrainable_completions`). They do this by
    rendering two exchanges through the chat template and masking them with the span policy of the route: the
    packed policy for packed and padding-free rows, the self-distillation policy for self-distillation, and
    the padded policy for every other route. They only refuse when no probed conversation that the marker
    matches trains a span. A text tokenizer that does not have a chat template is not probed.

    A template that was copied from some other model family is refused until you set `eos_token` to the token that it closes a turn with. For example, a Gemma template on PaliGemma closes its turns with `<end_of_turn>`, but the eos is `<eos>`.

    A template that ends a turn at the next role marker (like GLM's) is accepted, because the set of terminators in the model config covers it.

    Under the self-distillation policy, a span with no terminator runs to the end of the row, unless another role's turn begins first. The policy therefore only refuses a setup where every span meets such a turn.

    An example of this is a marker that is written from the turn before it (`<|im_end|>\n<|im_start|>assistant\n`), with a base checkpoint that only has `<|endoftext|>` as a terminator. The `<|im_end|>` in each assistant reply then opens the next turn.

    The packed and padding-free routes also accept a template that doesn't have a terminator, because their policy runs the final turn to the end of the row. But they refuse the marker above too, because the reply's own `<|im_end|>` cuts the final turn. Padded rows refuse every template that doesn't have a terminator. The offline bake and tree packing do not run this probe.

## EOS, pad, and the response template

| Rule | Padded SFT | Packed / padding-free SFT | Self-distillation | Offline bake / tree pack |
|---|---|---|---|---|
| Template with no turn terminator (`reject_untrainable_completions`) | Refused because trailing pad blocks any end-of-row fallback | Accepted via end-of-sequence fallback unless a marker prefix such as `<\|im_end\|>` cuts the final turn | Accepted unless every span hits another role's turn | Probe not run |
| Resolved terminator set (`halo/data/turn_markers.py`) | Union of tokenizer EOS, `config.eos_token_id` (or `text_config`) and `generation_config.json` `eos_token_id`, excluding a distinct pad token listed only in `generation_config.json` | Same | Same | Same |
| Where another role's turn stops an unclosed span (`halo/data/completion_spans.py`) | At the marker's first token only when that token is special (not plain text like `###` and not itself a terminator) and the full response marker does not follow it | Same | Same | Same |

The turn terminator is the resolved terminator set, which is the set of ids that a served model stops at.

A turn ends at the first token that is in the union of the tokenizer's EOS, the model config's `eos_token_id`
and the generation config's `eos_token_id`. The model config's `eos_token_id` can be either a scalar or a
list. If the top level does not declare one, `text_config.eos_token_id` is used instead. The set is resolved
by `resolve_eos_token_ids` in `halo/data/turn_markers.py`.

You need the list from the model config if you are using a role-marker template, because GLM-4 ends an
assistant turn with `<|user|>` or `<|observation|>` and it lists both in `config.eos_token_id`.

You need the list from the generation config for tool calls, because gpt-oss ends a tool call with `<|call|>`
and Gemma 4 ends a tool call with `<|tool_response>`, and no model config lists these.

The resolver reads files from the checkpoint, not from a server. This means that whether a generation-config
id ends a turn when you serve the model depends on the server applying that list.

With vLLM 0.32, the `eos_token_id` list in the `generation_config.json` that the server loads is added to the
stop ids of every request, unless `ignore_eos` is set on the request. The file is the model's own, unless a
different directory is passed with `--generation-config`. `--override-generation-config` doesn't reach it.

Serving gpt-oss with harmony off, as in Halo's vLLM image, doesn't affect any of this, so a stock gpt-oss
still ends its turn at `<|call|>`.

If you want some other stop that isn't in the file, the only way to set it for a rollout is
`rollout_stop_tokens` ([Tool calls](../training-methods/async-grpo/episodes.md#tool-calls)).

A run reads both configs off the model, as `model.config` and `model.generation_config`. The generation config
is whatever `generation_config.json` in the checkpoint contains, no matter which class loads the model.

So for a `text_only_model` load, where the model config is the text sub-config, the run resolves the same set
as the composite load wherever that file lists the ids of the top level.

If you set `eos_token` to an id that a config already lists, `sync_special_token_id` leaves that list alone,
on both configs. The role markers of GLM and `<|call|>` of gpt-oss therefore stay terminators and stay in the
exported generation config. If you set an id that is not in the list, it replaces the list.

A [pre-processed](dataset-preparation.md) bake with the same `eos_token` resolves the same set from the
checkpoint's two files.

A pad token that is distinct from the eos and only listed in the generation config, such as `<|endoftext|>` in
Qwen3, Qwen-VL and gpt-oss, is not treated as a terminator. If it were, the first trailing pad would close the
span of a right-padded row whose turn has no real terminator, and the row would train the model to predict
pad. Instead, that turn falls through to the warn-and-mask path.

A pad token that is the tokenizer's eos or is named in the model config's `eos_token_id` is still a
terminator. Examples are Qwen3.5, 3.6 and 3.8, which name their pad `<|endoftext|>` in
`text_config.eos_token_id`.

When the model adds a thinking marker before the content, like GLM's `<|assistant|></think>` vs `<|assistant|><think>…`, or Qwen3's `<think>` blocks, set `assistant_message_template` to the assistant role token alone. The full template `"<|assistant|></think>"` only matches the non-thinking render, so the collator would silently drop every thinking turn from the loss.

The role token matches every assistant turn, and it gives the same span as the full template for the non-thinking ones.

The completion-only collators find each turn at its role token, and unmask from there to the first terminator of that turn. They stop at the start of the next response, or at the start of a turn of another role. A turn of another role starts at an occurrence of the first token of the marker, if that token is special, like gpt-oss's `<|start|>` or ChatML's `<|im_start|>`, and the full marker does not follow it.

A plain first token, like `###`, doesn't stop anything, because it also starts markdown inside an answer. A first token that is itself a terminator doesn't stop anything either, because it would end each span before the reply's own terminator. That is the case with a marker written from the turn before it, `<|im_end|>\n<|im_start|>assistant\n`.

So a truncated turn, or one that the template closes with a token outside the set (gpt-oss's `<|end|>`),
yields an empty span. It does not borrow the terminator of a later turn.

A gpt-oss answer followed by a user turn and a tool call therefore never trains on through them to the tool
call's `<|call|>`.

Also, if an answer contains the literal text of the opener (`<|im_start|>user`), it is tokenized as that
opener and the span ends there. With no terminator before it, the span trains nothing.

Likewise, if an answer contains the literal text of a terminator, the span ends early.

The packed and padding-free routes add a global end-of-sequence fallback. It substitutes the last position
only if the sequence has no terminator at all.

The padded route has no fallback, because the last position is pad on a padded row. A turn with no
terminator is therefore masked out entirely there.

The last assistant turn of a row is closed at tokenization time. This matters for templates that only close
a turn when the next role marker appears, such as GLM's native ones (tool data included), because they do
not write anything after the last turn of a row. If that turn were left open, it would be masked under the
padded and packed policies, because the role marker of an earlier turn keeps the end-of-sequence fallback
from firing. Under the self-distillation policy, or if you do not mask completions, it would train with no
stop.

If the last turn in a row is an assistant turn and does not have a terminator from the resolved set, it
gets the token that the template writes after such a turn when the conversation continues
(`resolve_final_turn_closer` in `halo/data/chat_render.py`). For GLM, this is `<|observation|>` after a
tool call and `<|user|>` after an answer. The last turn then trains the same stop that it would train in
the middle of a row, and that a served model stops at.

The probe renders a turn of the row's kind, a tool call or an answer, twice. The turn is closed in the first render, and followed by a tool reply or a user turn in the second. It does this once per template, terminator set and tools declaration. If a probe render raises, if the closed turn is not a token prefix of the followed turn, or if the first token after the closed turn is not in the resolved set, the row takes the tokenizer's eos.

The text row maps (flat SFT, teacher-distillation and tree rows, and the offline text bake) and the student and teacher branches of the text self-distillation collator append the closer to the token ids. They do this with `close_final_assistant_turn` in `halo/data/chat_render.py`. For a cross-tokenizer teacher-distillation row, the closer's decoded text is also passed to the teacher, which tokenizes it together with the rest of the row.

The VLM renders (the runtime collators, their over-length filter and the offline VLM bake) append the closer to the text, because a processor does the tokenization and padding in one call. They do this with `render_vlm_training_text` in `halo/data/vlm_render.py`, and they probe the processor's template. On a prefix LM, the closing token lands before the newline that the processor appends.

For SMPO (text and VLM), DPO text and offline-GRPO, a completion that already ends on a token from the same
set is left alone. `_close_completions` in `halo/data/pipeline/prompt_completion.py` appends the tokenizer's
eos to the others. DPO message rows keep TRL's path
([DPO → Text rows](../training-methods/preference/dpo.md#text-rows)). The async-GRPO re-render does not add
anything on top of the template's own render.

A turn that is closed by the template is not modified in any way. A row that ends on a user or tool turn, like
a generation prompt, gets nothing. A tool-call turn ends at its stop, so nothing is added after gpt-oss's
`…<|call|>` or Gemma 4's `…<tool_call|><|tool_response>`, and that is where the span ends.

When the template puts a block within the model's own turn, a span starts again after that block. Gemma
4 does this for the tool's reply. It puts the reply inside the model turn that called the tool, and
then continues with the answer, without a new marker:
`<|turn>model\n<|tool_call>…<tool_call|><|tool_response>response:…<tool_response|>ANSWER<turn|>`. When
you serve the model, it stops at `<|tool_response>`, the client writes the reply, and the model
continues after `<tool_response|>`. Mistral 4's template on the hub does the same thing after `</s>`
(`[TOOL_RESULTS]…[/TOOL_RESULTS]ANSWER</s>`).

`resolve_span_bounds` (`halo/data/completion_spans.py`) reads both bounds, the turn opener and this block, off
the tokenizer and chat template. It does this once per collator, tree map or bake. The block probe
(`find_injected_block`) renders one tool round with two answers, and looks for a block where the call's span
ends at a stop. Neither a terminator nor the marker's first token may come between that stop and the answer.
It then uses the stop as the block's opener, the block's last special token as its closer, and the block's
first token, where it is special, as its head.

A span ends at the opener, and `resolve_completion_spans` starts a new span after the closer, past any further
block that opens at the opener or the head (one reply per parallel call). The closer is only read up to where
the round rendered with no answer ends, because anything the template writes after that point opens the answer
and trains with it, like Gemma 4's thought channel after a reply with thinking on.

The row trains the call and its stop, and then the answer and its terminator. The tool's output is never
trained. With `train_on_last_assistant_only`, the answer is the last span. The closer is searched only up to
the next terminator, and no reply contains one.

All of the completion routes take both bounds. This includes the padded, packed and padding-free collators,
the VLM and self-distillation collators, tree rows and both offline bakes. If the template opens a new turn
for the answer, or doesn't render a tool round, you get no block, and the spans end at their terminators
alone.

Some templates write a turn in separate segments. Such a turn is trained as a whole.

Muse Glimmer opens each segment at the marker. It closes all but the last segment of a turn with `<|eom|>`,
which does not end a turn:
`<|start|>assistant to=self<|message|>REASONING<|eom|><|start|>assistant to=user<|message|>ANSWER<|eot|>`. It
also closes every tool call but the last one of a turn this way. Muse Spark's template uses the same pattern,
and also closes a commentary before a call with `<|eom|>`.

Inkling and Inkling 2 start each segment of a model message at `<|message_model|>`. They close the thinking,
the text before a call and every call but the last with `<|end_message|>`, so those are trained with the
answer.

Under `assistant_message_template: <|start|>assistant`, gpt-oss's templates close an analysis channel with
`<|end|>` and open the final channel at the marker, so that analysis is trained with the answer. On the hub
template and `gpt-oss-harmony.jinja`, this is the analysis of the last turn. On `gpt-oss-multiturn.jinja`,
this is the empty analysis segment that is written before the answer in every turn
([GPT-OSS → Chat template](../models/gpt-oss.md#chat-template)).

When you serve the model, it writes the whole run, including the inner markers.

`resolve_span_bounds` also reads that closer as a third bound, using `find_segment_closer`. Its probe
renders one reply with its reasoning (`reasoning_content`) and finds the special token that comes
immediately before a second marker that is not preceded by a terminator or another role's turn.

Under the padded and packed policies, when a span is not closed by a terminator, it continues through the
next marker if the closer comes immediately before it, so the turn is one span, under
`train_on_last_assistant_only` too. The span's marker must open a message, either at the start of the row
or immediately after a terminator or the closer, and the span must not contain an earlier closer, so text
that spells the marker does not join anything. A closer before another role's turn does not end anything,
and a turn whose last segment does not have a terminator does not train anything.

The self-distillation policy already goes through all the markers of a turn in its single scan. The
templates of all the other recipes write a reply as a single segment and do not yield a closer, and
gpt-oss also does not yield a closer under the final-channel marker that its recipes pass.

Every completion mask locates its spans using `resolve_completion_spans` in `halo/data/completion_spans.py`.
This uses one of three declared policies:

- `PADDED_SPAN_POLICY`, which is used by the padded route and described above.
- `PACKED_SPAN_POLICY`, which is used by the packed and padding-free routes. It adds the global
  end-of-sequence fallback.
- `SELF_DISTILL_SPAN_POLICY`, used for self-distillation. The span starts after the marker and ends at the
  first terminator following that marker. It can cross later markers, because gpt-oss has the analysis and
  final blocks as a single completion, but it never crosses into the turn of a different role. If no such turn
  follows, a span without a terminator falls back to the end of the row.

These three all go through `resolve_spans_or_warn`, which applies the policy. If the marker never matched
or every span closed at `-1`, it warns that the sequence trains zero tokens and returns the no-span
verdict, a fully-masked row. `build_span_labels` then refills the spans, copying each one from `input_ids`
or from already-masked `labels`, and optionally restores the closing token of each span from `input_ids`
(the packed route's EOS rescue).

The padded collator, the offline label bake (`prepare_dataset.py`) and the self-distillation and VLM label
builder (`build_training_labels`) all share one batch masker built on top of `resolve_spans_or_warn`,
`mask_batch_to_completion_spans`. It also takes an optional `attention_mask` to restrict the span search
to the real tokens of a row.

It also takes `extra_ignore_token_ids`, which are the media tokens on the VLM path, and it masks those after
the span refill. That order is important, because the refill copies from `input_ids`. If you masked the extra
ids before the refill, every one of them that is inside a completion span would come back as a trainable
target.

The packed and padding-free collators apply the masking per sequence instead. They copy the spans out of
`labels`, so that a document boundary keeps its own masking. The bake takes its policy from the artifact that
it writes. If that artifact is packed, it uses `PACKED_SPAN_POLICY`. This way, a preprocessed dataset and the
same YAML on a raw dataset train on the same tokens when a turn is missing its terminator.

When `pad_token_id == eos_token_id`, as with GLM-4, which uses `<|endoftext|>` for both, completion
masking is unaffected, because the completion-only collators do not look at `labels` for turn boundaries,
but instead detect them in `input_ids`.

The full-label collators (`DataCollatorWithPacking` and `DataCollatorForCausalLMWithPadding`) restore the
real EOS from `input_ids` at every real position after the parent collator masks labels by value
(`collate_preserving_precomputed_labels`). If `labels` are precomputed offline, they are passed through
as-is, because the baked `-100` spans are authoritative.
