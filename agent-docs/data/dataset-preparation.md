# SFT Dataset Pre-Processing

`scripts/before_training/prepare_dataset.py` converts raw conversation data into tokenized, optionally packed and sharded datasets ready for training. The SFT script `scripts/training/sft.py` (text or VLM, auto-detected) detects a pre-processed dataset via its `metadata.json` and skips tokenization, cutting startup latency on large runs.

Only SFT (text and VLM) supports offline pre-processing. DPO, SMPO, GRPO, and Classification use different
data formats and tokenize during training. The script runs as a single process, so launch it with plain
`python`. A `torchrun` or `accelerate` launch of several processes exits before the input loads.
`--num_proc` is the number of HF `map` workers, not ranks. The flags are the `PreprocessingConfig` fields
(`halo/data/preprocessed/metadata.py`) plus the tool's own `PrepareDatasetArguments`, spelled like the
training YAML keys. You can pass a YAML file of them as the first argument, with `--key=value` overrides
after it.

The pipeline loads the input from S3, the HuggingFace Hub or a local path and tokenizes it with the tokenizer or VLM
processor. It then optionally packs the rows (text SFT only) and shards them Megatron-LM style, and saves the result
to S3, the Hub or a local path.

> [!WARNING]
> **`--max_length` must equal the training config's `max_length` exactly**
>
> A mismatch raises at startup in either direction. Preprocessed rows are not re-truncated at runtime, so a larger
> baked length would let over-length batches through silently and a smaller one would discard tokens the config
> keeps. Re-preprocess or change `max_length` to match.

The knobs baked into the rows are recorded in `metadata.json` and re-checked against the training
config at startup. If they disagree, and the training YAML states the knob, the run raises, because a
runtime value cannot re-render baked rows. If the YAML leaves the knob at its own default, the run only
warns, because that config says nothing about the artifact and the run trains on the prepared value.
The rendered-template check below still applies.

Two groups of knobs are compared. The chat-render knobs are `--conversation_field`, `--system_prompt`,
`--model_supports_system_role false`, `--tools_field`, `--reasoning_effort_field`, `--interleaved_thinking`,
`--images_field`, and, under completion masking, `--assistant_message_template`. A stamp that predates
`--reasoning_effort_field` is treated as having been baked without it. The tokenizer knobs are
`--pad_token`, `--eos_token`, `--bos_token` and `--chat_template`, which change the ids themselves.
Overriding EOS moves the completion-mask boundaries, and overriding the template re-renders every turn.
`--chat_template` is recorded as the resolved template text, so a path and the text it names compare equal.

The template the rows were rendered with is also recorded, as `rendered_chat_template` (the processor's under `--is_vlm`), and training raises when the tokenizer or processor it ends up with, whose template the checkpoint exports, has a different one. Preparation applies `--chat_template` whatever template the tokenizer ships. Training applies `chat_template` over a shipped one only with `force_chat_template: true`, and raises on a differing one without it. A `--chat_template` bake therefore trains with the same `chat_template` and that flag. A stamp without `rendered_chat_template` is checked against its recorded `--chat_template` outside `--is_vlm`, and against nothing otherwise.

A chat or `--is_vlm` bake also records the turn terminators it used to close each row's last assistant turn and to end
its completion spans (`eos_token_ids` in `metadata.json`, the set `resolve_label_eos_token_ids` resolves). SFT refuses
such a bake if the run's own set (`resolve_eos_token_ids` over its tokenizer, model config and generation config)
differs. It also refuses a bake that records no set, as `IncompatiblePreprocessedDataset`, because there is nothing to
check, and on a template that leaves the last turn open (GLM's) the rows may end where a raw run's would not. In
either case, re-run `prepare_dataset.py` with the run's model and `eos_token`.

Such a bake also records the token that closed a row's last assistant turn where the template leaves it open
(`final_turn_closer_ids`, per kind of turn: `answer`, `call`, each also `_with_tools`;
[Collators](collators.md#eos-pad-and-the-response-template)), read off the processor's template under `--is_vlm`. SFT
reads the same closers off its own tokenizer or processor and refuses a bake whose record differs. A bake that records
none closed every such turn with the tokenizer's eos, so SFT accepts it where the run closes them with the eos too, as
on a template that closes its last turn itself. Where the run closes one with another token (GLM's `<|user|>` and
`<|observation|>`), SFT refuses the bake as `IncompatiblePreprocessedDataset`. Re-run `prepare_dataset.py` to record
the closers.

The checked set is every `PreprocessingConfig` field outside `_UNCOMPARED_FIELDS`, so a new knob is compared by
default. A knob the metadata does not record warns instead. `--mode text` artifacts render no template, so only
`--eos_token` and `--bos_token`, which the tokenizer writes into their ids, are checked. A training config
setting `packing: true` against an unpacked artifact also warns, since preprocessed rows are never packed at
runtime. A `model_name_or_path` that differs from the prep `--model_name_or_path` only warns, but a run
tokenizer whose length differs from the recorded `tokenizer_vocab_size` raises, in either mode, because the
baked ids would mean other text. A run that adds tokens (`added_special_tokens`) must therefore bake from a
checkpoint that already holds them (`patch_vocab.py`).

`PreprocessingConfig` validates `--mode` itself so a typo like `txt` cannot fall through every `mode == "text"` branch
and chat-template a raw pretraining corpus. It also rejects a knob belonging to the other mode set to a non-default
value, like `--system_prompt` with `--mode text` or `--text_field` with `--mode chat`. `_KNOB_MODES` names the mode that
reads each mode-specific knob. `PreprocessingConfig` also refuses `--pack_sequences` with `--is_vlm` and an unknown
`--packing_strategy`, so every refusal happens before the input is fetched.

Over-length rows are dropped in `chat` and `--is_vlm` mode. `--mode text` instead
truncates each document to `--max_length` (reserving the last slot for the appended EOS), unless
`--pack_sequences` is set.

If dropping empties a split, the script raises and names the usual cause: a wrong
`--conversation_field`, or an `--assistant_message_template` that does not match the rendered
assistant turn. The same two causes are checked again after the label bake, where a probe of the
first and last 64 rows raises if every label is `-100`.

`--tokenizer_backend gigatoken` (from the optional extra `halo[gigatoken]`) encodes text to ids with the [gigatoken](https://github.com/marcelroed/gigatoken) Rust encoder, while chat templating and decoding still use the model's tokenizer (`halo/model_loading/tokenizer_backend.py`). On UltraChat 200K with Qwen3-0.6B, tokenization ran about 6× faster. Token IDs are checked against the HF tokenizer at startup, and any divergence raises. VLM mode swaps the processor's inner tokenizer the same way, but image processing dominates there, so the gain is small. For training, the same choice is available through its own `tokenizer_backend` field ([Configuration Reference](../reference/configuration-reference.md#commonscriptarguments)).

With `--train_on_completions_only`, the completion-only `labels` are baked into the saved dataset by `resolve_spans_or_warn` and `build_span_labels`, under the span policy the artifact's own runtime collator applies. Marker tokens are trained, the search for a turn's terminator stops at the next marker start and at the next turn of another role, and a span restarts after a block the template writes into the model's own turn (Gemma 4's tool reply, [Collators](collators.md#eos-pad-and-the-response-template)).

The policy is `PADDED_SPAN_POLICY`, which has no end-of-sequence fallback. Under `--pack_sequences` it is `PACKED_SPAN_POLICY`, which ends a turn with no terminator anywhere (and no other role's turn after it) at the end of the sequence. Preprocessed and runtime training therefore see identical loss masks, including for image tokens, which are masked after the span refill on both paths.

Baked labels are authoritative at training time. The SFT script disables runtime completion re-masking for preprocessed data, since it would overwrite the baked labels. For example, re-masking a packed chunk where the response marker landed in the previous chunk would drop its trained tokens.

The training config's `train_on_completions_only` therefore cannot change them. It is only validated, and a value that disagrees with the baked labels raises at startup. The collator only pads the stored labels (VLM uses `PreprocessedVLMDataCollator`).

Offline-packed data (`--pack_sequences`) still needs per-document position IDs at collation, so the SFT script selects the packing collator from `metadata.packed` rather than the config flag. TRL-side packing is disabled either way.

## Usage

```bash
python scripts/before_training/prepare_dataset.py \
    --input "s3://bucket/raw/my_dataset" \
    --output "s3://bucket/preprocessed/my_dataset" \
    --model_name_or_path "Qwen/Qwen3-8B" \
    --max_length 8192 \
    --test_size 0.01 \
    --num_shards 64 \
    --pack_sequences \
    --conversation_field prompt \
    --assistant_message_template $'<|im_start|>assistant\n'
```

`--conversation_field` and `--train_on_completions_only` default to the training-side values (`prompt`, and
masking on), so a dataset prepared with defaults is one the training defaults accept. Masking on requires
`--assistant_message_template`, the marker your model's chat template renders. Pass
`--train_on_completions_only false` for a full-sequence loss. A full-sequence artifact stores no `labels`.
Its rows are the ones the runtime path collates, and the collator derives the labels from `input_ids` as it
does there (a pad-valued token is masked, the turn-ending EOS kept where `pad == eos`).

`--input` accepts an S3 URI, a Hub dataset ID (`org/name`, with optional `:config` and `@split` suffixes,
e.g. `HuggingFaceH4/ultrachat_200k@train_sft`), or a local path. `--output` accepts an S3 URI,
`hf://org/name`, or a local path (add `--private` for a private Hub dataset). Only the explicit `hf://`
prefix uploads to the Hub: a bare `org/name` output is a local directory, unlike `--input`, so a relative
path like `preprocessed/my_dataset` is never published. To read it back, use `./preprocessed/my_dataset` or
an absolute path, because a Hub-shaped source that names a local directory is refused as ambiguous
([S3 Utilities → Dataset path formats](s3-utilities.md#dataset-path-formats)).

The output has two splits, `train` and `test`. A multi-split input must have a `train` split. If it
has no `test` split, its `validation` split is baked as `test`. Any other split (`validation`
alongside `test`, or an `unsupervised` split) is left out with a warning that names it. To prepare
one of those, point `--input` at it with an `@split` suffix.

VLM mode, `--is_vlm`, refuses packing and stores `input_ids` with
vision placeholders expanded, `attention_mask`, `labels` (image tokens masked to -100),
`pixel_values` (float16 bytes), `pixel_values_shape`, and the patch grid (`image_grid_thw`, or `image_grid_hw` on Nemotron-H).

A row with a video or audio part raises, and so does an `audios` column, since the artifact stores neither and dropping
them would leave one that looks whole. SFT and distillation train audio rows through the runtime VLM path
([Dataset Formats → SFT-VLM](dataset-formats.md#sft-vlm)).

`--is_vlm` raises and points at the runtime VLM path when you combine it with `--tools_field`, `--reasoning_effort_field` or `--interleaved_thinking`, because the offline render would diverge from the runtime one. It also does so when the processor emits a vision key outside this fixed schema on an image row (`mm_token_type_ids` and the like, which the model needs at forward). The Qwen2.5-VL, Qwen3-VL, Qwen3.5/3.6, Qwen3.8-27B, Qwen3.8-Flash-Next and Gemma 4 processors all emit it, so their image rows train through the runtime VLM path and `--is_vlm` bakes only their text rows.

VLM sequences are never truncated, since cutting expanded placeholders while `pixel_values` keeps
every patch desyncs text from vision. Instead, over-length rows are dropped here. The runtime VLM
collator raises on an over-length row, because a live batch cannot drop rows without desyncing DP
ranks. `--min_pixels` and `--max_pixels` are part of the map cache key, so re-running at a new
resolution does not reuse stale pixels.

Images may be in the conversation's content parts or in a separate column, as in Hub VLM datasets
like FineVision, the_cauldron and Docmatix. `--images_field <column>` merges the column into the
messages exactly as the runtime VLM path does, so both routes bake the same rows.

The merge fills the conversation's image placeholders in order, or prepends the images to the first
user turn if there are none. It requires `--is_vlm`, as the text tokenization merges nothing.

A dataset with an image column (`images`, `image` or `pixel_values`) that no `--images_field` names
is refused. Every source column is dropped at tokenization, so the column would otherwise be
discarded in silence, and the artifact would carry `is_vlm: true` over rows with no pixels, which
training reads as multimodal.

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--input` | *required* | Input: S3 URI, Hub ID, or local path |
| `--output` | *required* | Output: S3 URI, `hf://org/name`, or local path |
| `--model_name_or_path` | *required* | Model name/path for the tokenizer; a chat or VLM bake also reads its `config.json` and `generation_config.json` for the turn-terminator ids, which close a row's last assistant turn ([Collators](collators.md#eos-pad-and-the-response-template)) and end each completion span, so it must be the model checkpoint, not a bare tokenizer |
| `--max_length` | `8192` | Maximum sequence length |
| `--trust_remote_code` / `--no-trust_remote_code` | `False` | Execute the checkpoint's own tokenizer/processor and config code when loading them — off, since `--model_name_or_path` may be a Hub repo; pass it for a remote-code family (Bailing/Ling, Laguna) you trust ([Scripts](../reference/scripts-reference.md#input-guards)) |
| `--mode` | `chat` | `chat` = apply chat template to `--conversation_field` (SFT); `text` = raw-text causal-LM for (continued) pre-training (tokenize `--text_field`, append EOS per document). See [Pre-training](../training-methods/pretraining.md). |
| `--text_field` | `text` | (mode=text) column holding raw text |
| `--append_eos` | `True` | (mode=text) the per-document EOS that preserves document boundaries; `false` skips it |
| `--conversation_field` | `prompt` | Conversation field name (mode=chat). Matches the training-side default |
| `--system_prompt` | `None` | System prompt to prepend |
| `--tools_field` | `None` | Dataset field holding a tool list (list of dicts or JSON string), forwarded into `apply_chat_template` — must match the `tools_field` used at training time. Rejected with `--is_vlm` |
| `--reasoning_effort_field` | `None` | Dataset field holding each row's reasoning-effort level, forwarded into `apply_chat_template` as `reasoning_effort` — must match the `reasoning_effort_field` used at training time. Refused before tokenizing under a template that renders no level, as at training ([Dataset Formats](dataset-formats.md#required-columns-by-method)). Rejected with `--is_vlm` |
| `--interleaved_thinking` | off | Keep thinking blocks in non-final assistant turns (`clear_thinking=False`), matching the live path's `interleaved_thinking`. Rejected with `--is_vlm` |
| `--model_supports_system_role` | `True` | `false` merges the system prompt into the first user message (models without a system role) |
| `--train_on_completions_only` | `True` in `--mode chat`, `False` in `--mode text` | Mask user turns; train only on assistant responses. The chat default matches the training side and requires `--assistant_message_template`; asking for masking under `--mode text` is rejected (raw documents have no assistant turns) |
| `--assistant_message_template` | `None` | Template marking start of assistant response |
| `--pack_sequences` | `False` | Pack multiple sequences (text SFT only). Refused where training would refuse the rows: compressed-KV layers (DeepSeek-V4), a family with no flash backend whose dense forward leaks (GLM-5 Next), and sequence mixers no boundary reaches (Ring, Ling 3.0, Inkling) unless `--allow_cross_document_linear_attention` |
| `--allow_cross_document_linear_attention` | `False` | Needs `--pack_sequences`. Bakes rows for a model whose mixers receive no document boundary; training them takes the same opt-in |
| `--packing_strategy` | `bfd` | Needs `--pack_sequences`. TRL strategy: `bfd` (best-fit-decreasing, drops overflow), `bfd_split` (carries overflow into later examples) or `wrapped` (concatenate-and-chunk, cutting a document at the row edge; `seq_lengths` keeps the documents of a row apart) |
| `--is_vlm` | `False` | VLM mode (stores `pixel_values` and their patch grid, `image_grid_thw` or `image_grid_hw`; refuses an image row whose processor emits another vision key) |
| `--images_field` | `None` | (`--is_vlm`) column holding the row's image(s) for datasets that keep them outside the conversation; merged into the messages like the runtime path. An image column named by nothing is refused |
| `--min_pixels` / `--max_pixels` | `None` | VLM image pixel bounds; refused without `--is_vlm` and on a processor that does not resize by pixel count (Gemma 4) |
| `--num_shards` | `1` | `1` writes an unsharded dataset that trains at any data-parallel size. Above `1` see [Sharded loading](#sharded-loading) |
| `--num_proc` | `HALO_DATASET_NUM_PROC` | Processes for dataset map. With neither set, every CPU the process may use but two, since the tool runs alone ([`HALO_DATASET_NUM_PROC`](../reference/configuration-reference.md#environment-variables)) |
| `--tokenizer_backend` | `hf` | `hf` = the model's tokenizer; `gigatoken` = Rust bulk encoder (see above) |
| `--test_size` | `None` | Test split fraction (e.g. `0.01`), cut from `train` at a fixed seed; the split's index files go to `HF_DATASETS_CACHE`, so a read-only input works. Refused when the input already carries a `test`/`validation` split — point `--input` at the train split alone. Without it (and without a `test` or `validation` split in the input) the output is train-only: an unsharded one trains with the first 100 train rows warned in as a placeholder test split, and `--num_shards` above `1` is refused before tokenization, since training rejects a sharded dataset with no test split |
| `--pad_token` / `--eos_token` / `--bos_token` | `None` | Override pad / EOS / BOS token. Recorded in `metadata.json` and re-checked at training time |
| `--chat_template` | `None` | Override chat template (Jinja2 string, or a path to a `.jinja`/`.jinja2`/`.j2` file), applied whatever template the tokenizer ships. The resolved text is recorded and re-checked; training applies it over a shipped template only with `force_chat_template: true` |
| `--overwrite` | `False` | Replace an existing output. Only the local writer keeps the previous dataset intact through a failed publish (see below) |
| `--dry_run` | `False` | Print the planned output paths and exit before the tokenizer or input dataset load — it validates nothing about the data |
| `--private` | `False` | Make Hub dataset private. The `hf://` upload and every load read the ambient credentials (`HF_TOKEN` or the stored login) |
| `--verbose` | `False` | Log at DEBUG |

## Output structure

`--num_shards 1` (the default) writes a `DatasetDict.save_to_disk` directory with no shard index.
Every rank loads it whole and the DataLoader splits the rows by data-parallel rank:

```text
s3://bucket/preprocessed/dataset/
├── metadata.json              # Preprocessing config and stats
├── dataset_dict.json
├── train/                     # Arrow files + dataset_info.json + state.json
└── test/                      # only when the input has a test/validation split or --test_size is set
```

`--num_shards > 1` writes per-split shards and a shard index:

```text
s3://bucket/preprocessed/dataset/
├── metadata.json              # Preprocessing config and stats
├── train/
│   ├── shard_index.json       # Shard mapping for distributed loading
│   ├── shard_0000/            # Arrow dataset shards
│   └── ...
└── test/
    ├── shard_index.json
    └── shard_0000/
```

`metadata.json` records the preprocessing config and stats. The authoritative field list is the
`PreprocessedDatasetMetadata` dataclass in `halo/data/preprocessed/metadata.py`.

The `version` stamp is checked on load. If this build does not read it, the load raises
`IncompatiblePreprocessedDataset` naming the version, and never falls back to the raw
(re-tokenizing) path in silence. The same is true for unknown fields at a stamp this build does
read, as this indicates a build that has diverged. A `metadata.json` that has no `preprocessed` key
is somebody else's file, so the dataset is treated as raw with a warning.

One rank per input-filesystem scope runs the detection probe, and its answer holds for the scope. Only a
confirmed absence reads as raw: no file, an S3 404, or a Hub repo that has no stamp (offline, a cache that has
no stamp). A stamp that does not parse, or a Hub that cannot be reached, raises on every rank. The one failure
that is tolerated is an S3 outage when there is no local mirror of the stamp, which reads as raw with a
warning, because an absence is never mirrored and a warm-cache raw dataset loads without S3.

Each split's `shard_index.json` (`ShardIndex`, `halo/data/preprocessed/shard_index.py`) carries the same
`version` stamp and is held to it the same way. A stamp this build does not read, or a field it does not
know, raises the same `IncompatiblePreprocessedDataset`, defined in that leaf so a loader can refuse
without importing the writer.

A diverged index read with this build's field meanings gives ranks the wrong rows, because the index
decides which shards each rank loads.

An index that lists no shards for `train` raises too, instead of giving every rank an empty split.
On a non-train split it only warns, because a small eval split that does not reach every rank is
legitimate.

`metadata.json` is also the completion marker that `is_preprocessed_dataset` checks, so it is written
last and a publish never leaves it next to an incomplete payload. A local output is baked once, into a
sibling of the destination (`<output>.halo-staging`, on its filesystem), then swapped in by rename, so
a failed bake leaves the previous dataset intact.

An S3 or Hub output is baked beside the scratch directory below (`prepare-dataset-<md5>.halo-staging` under `HF_DATASETS_CACHE`) and uploaded from there. If the upload fails, the error names that staging copy, which is kept until the next run to that output, and `s3.py push <dir> <uri> --overwrite` finishes an S3 publish with the same marker-last order. Every destination is checked before the input is loaded. An existing one is refused without `--overwrite`, and the check on an S3 destination also catches a missing bucket and credentials that may not read it. Credentials that may read but not write fail at the upload.

A second run to the same output exits before loading the input if another is already baking it with the same
`HF_DATASETS_CACHE` (the lock sits next to the scratch directory). Bakes of one output from hosts with
different caches are not serialized.

Each tokenize, filter, label and pack step writes a full copy of the corpus. The tool writes these to a scratch
directory under `HF_DATASETS_CACHE` that it deletes when the bake ends, so peak disk use there is those copies, plus
the baked dataset for an S3 or Hub output. The directory is named after `--output`, so a rerun to the same output first
deletes the copies a killed bake left there. Completion-only labels are stored at the integer width of `input_ids`
(`int32`).

A map's callable is pickled once per map, not per worker task (`_PickledOnceCallable`,
`halo/data/pipeline/coordinated_map.py`), so a 190-worker bake of `HuggingFaceH4/ultrachat_200k` takes 69 s as chat
rows and 50 s as packed text.

The pack also runs on the `--num_proc` workers. TRL packs each 1000-row batch separately, so every worker
packs whole batches and the artifact holds the same rows at any worker count. Packed rows do not store an
`attention_mask` (the packing collator builds its own and drops it), so a packed full-sequence text artifact
holds only `input_ids` and `seq_lengths`, about 4 bytes per token.

With `--overwrite`, the Hub and S3 writers both delete the marker first and re-upload it after the payload,
so an interrupted upload reads as raw and fails loudly, rather than as a silently truncated preprocessed
dataset. Neither clears the destination up front. The S3 writer overwrites objects in place and, after the
payload but before the marker, deletes the ones the new tree does not include. The Hub upload deletes the
old bake's `dataset_dict.json`, `train/` and `test/` files that it does not replace, but keeps the dataset
card.

Training does not read a Hub-published dataset in place. `load_dataset` on a saved tree returns the tree's sidecar
files as rows, so a preprocessed dataset named by its Hub id (`org/name`) is refused at startup. Download it first,
into an empty directory (`hf download org/name --repo-type dataset --local-dir <dir>`), and point `dataset:` at it.
If you copy over an earlier bake (that download, `rsync` without `--delete`), you can end up with one bake's shard
index beside another's rows. Training refuses a dataset whose shard index disagrees with its stamp's `num_shards`.

## Sharded loading

Point your training config at the dataset (`dataset: "s3://my-bucket/preprocessed/my_dataset"`). Each
data-parallel rank then loads only its own shards.
[Distributed Data Loading](../parallelism/data-loading.md#pre-processed-sharded-datasets) explains how
ranks divide the shards, the `num_shards >= data_parallel_size` requirement and what a starved rank does.

Set `--num_shards` to the largest DP degree you train at. A multiple of it balances evenly. For
example, a run on 64 GPUs across 8 nodes (DP 64, no CP/TP) takes `--num_shards 64`.

> [!WARNING]
> **Verify the effective shard count**
>
> `prepare_dataset` drops empty shards when a split has fewer examples than `--num_shards`, so the
> effective count can be smaller than requested, typically on the test split. It warns at the end
> of preparation, naming the resulting ceiling ("this dataset can only train at
> `data_parallel_size <= N`"). Only `shard_index.json` records the real per-split count
> (`num_shards=len(shards)`), while `metadata.json` keeps the requested value.
