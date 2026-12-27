# SFT Dataset Pre-Processing

`scripts/before_training/prepare_dataset.py` takes raw conversation data and converts it into a tokenized, optionally packed and sharded dataset that can be used for training. The SFT script `scripts/training/sft.py` (text or VLM, auto-detected) detects a pre-processed dataset by its `metadata.json` and skips tokenization, which reduces startup latency on large runs.

Only SFT (text and VLM) supports offline pre-processing. DPO, SMPO, GRPO, and Classification use different data formats and perform tokenization during training.

The script is run as a single process, so you launch it with plain `python`. A `torchrun` or `accelerate` launch with multiple processes exits before the input is loaded. `--num_proc` is the number of HF `map` workers, not the number of ranks.

The flags are the `PreprocessingConfig` fields (`halo/data/preprocessed/metadata.py`) plus the tool's own `PrepareDatasetArguments`, and are spelled the same way as the keys in the training YAML. You can pass a YAML file of these flags as the first argument, and then pass `--key=value` overrides after it.

The pipeline takes an input, tokenizes it with the tokenizer or VLM processor, and saves the result. Both the
input and the output can be on S3, on the HuggingFace Hub or at a local path. The pipeline can also pack the
rows (text SFT only) and shard them in Megatron-LM style before it saves them.

> [!WARNING]
> **`--max_length` must equal the training config's `max_length` exactly**
>
> If they don't match, in either direction, the run raises at startup. Preprocessed rows are not re-truncated
> at runtime, so if the baked length is larger than your config's, over-length batches would get through
> silently. If it is smaller, you would lose tokens that your config keeps. Either re-preprocess the dataset
> or change `max_length` to match.

The knobs that were baked into the rows are saved in `metadata.json`, and Halo checks them against your
training config at startup. If they don't match, and your training YAML sets the knob, the run raises. The
rows are already baked, so a runtime value can't be used to re-render them. If the training YAML leaves the
knob at its default value, the run only warns, because the default doesn't say anything about the artifact
and the run trains on the value that was baked into the rows. The rendered-template check below still
applies.

There are two groups of knobs that are compared. The first group is the chat-render knobs:
`--conversation_field`, `--system_prompt`, `--model_supports_system_role false`, `--tools_field`,
`--reasoning_effort_field`, `--interleaved_thinking`, `--images_field` and, if you use completion masking,
`--assistant_message_template`. If a stamp was created before `--reasoning_effort_field` existed, it is
treated as if it was baked without it. The second group is the tokenizer knobs: `--pad_token`,
`--eos_token`, `--bos_token` and `--chat_template`. These knobs change the token ids themselves. Overriding
the EOS token changes where the completion-mask boundaries are. Overriding the chat template re-renders
every turn. `--chat_template` is recorded as the resolved template text, so a path and the text it names are
considered the same.

The template the rows were rendered with is also recorded, as `rendered_chat_template`. It is the template of the processor if you used `--is_vlm`.

At training time, Halo checks that this matches the template of the tokenizer or processor it ends up with, which is also the one the checkpoint exports, and raises if not.

When preparing the data, Halo applies `--chat_template` even if the tokenizer ships a different template. At training time, however, Halo only applies `chat_template` over a shipped template if `force_chat_template: true` is set. Otherwise it raises if the two differ. If you prepare data with `--chat_template`, you therefore need to train with the same `chat_template` and `force_chat_template: true`.

A stamp without `rendered_chat_template` is checked against its recorded `--chat_template` when not using `--is_vlm`. Under `--is_vlm`, it is not checked against anything.

For chat and `--is_vlm` bakes, the turn terminators used to close each row's last assistant turn and to end
its completion spans are also recorded (`eos_token_ids` in `metadata.json`, the set
`resolve_label_eos_token_ids` resolves).

SFT checks this against the run's own set, which `resolve_eos_token_ids` resolves from the run's tokenizer,
model config and generation config, and refuses the bake if they differ. It also refuses a bake that does not
record a set, raising `IncompatiblePreprocessedDataset`, because there is nothing to check, and on a template
that leaves the last turn open (GLM's) the rows may end where a raw run's would not.

In either case, re-run `prepare_dataset.py` with the run's model and `eos_token`.

Such a bake also records, per kind of turn (`answer`, `call`, each also `_with_tools`), the token that closed
the last assistant turn of a row when the template leaves it open (`final_turn_closer_ids`,
[Collators](collators.md#eos-pad-and-the-response-template)). Under `--is_vlm` the closers are read off the
processor's template.

SFT reads the same closers off its own tokenizer or processor, and refuses a bake whose record differs. If a
bake records none, it closed every such turn with the tokenizer's eos, so SFT accepts it when the run closes
those turns with the eos as well, as on a template that closes its last turn itself. When the run closes one
with another token, like GLM's `<|user|>` and `<|observation|>`, SFT refuses the bake as
`IncompatiblePreprocessedDataset`, and you have to re-run `prepare_dataset.py` to record the closers.

A new knob is compared by default, because the check covers every `PreprocessingConfig` field that is not in
`_UNCOMPARED_FIELDS`. If a knob is not recorded in the metadata, you only get a warning. In `--mode text`, the
rows are not rendered through a template, so `--eos_token` and `--bos_token` are the only knobs that get
checked. The tokenizer writes those into the ids.

You also get a warning if your training config sets `packing: true` but the artifact is unpacked, because
preprocessed rows are never packed at runtime. A `model_name_or_path` that differs from the
`--model_name_or_path` used in preparation only warns as well.

A run tokenizer with a different length than the recorded `tokenizer_vocab_size` raises, in either mode,
because the baked ids would then mean different text. If you are adding tokens to the run
(`added_special_tokens`), you must therefore bake from a checkpoint that already has them (`patch_vocab.py`).

`PreprocessingConfig` validates `--mode` itself, so a typo like `txt` cannot fall through all of the
`mode == "text"` branches and chat-template a raw pretraining corpus. It also rejects any knob that only
applies to the other mode if you set it to a non-default value, e.g. `--system_prompt` with `--mode text` or
`--text_field` with `--mode chat`. You can see which mode reads each mode-specific knob in `_KNOB_MODES`.

`PreprocessingConfig` also refuses `--pack_sequences` with `--is_vlm`, and an unknown `--packing_strategy`.
All of its refusals happen before the input is fetched.

In `chat` mode or `--is_vlm` mode, any row that is too long is dropped. In `--mode text`, each document is
truncated to `--max_length` instead, except if you set `--pack_sequences`. The truncation reserves the last
slot for the EOS token that is appended.

If dropping rows empties a split, the script raises and names the two usual causes, which are a wrong `--conversation_field` or an `--assistant_message_template` that does not match the rendered assistant turn.

The same two causes are checked again after the labels are baked. The script takes a probe of the first and last 64 rows, and raises if all the labels are `-100`.

You can use `--tokenizer_backend gigatoken` to encode text to ids using the [gigatoken](https://github.com/marcelroed/gigatoken) Rust encoder. This requires the optional `halo[gigatoken]` extra. Chat templating and decoding still happen using the model's tokenizer (`halo/model_loading/tokenizer_backend.py`). On UltraChat 200K with Qwen3-0.6B, tokenization was about 6× faster. The token ids are checked against the HF tokenizer at startup, and the script raises if they differ. In VLM mode, the processor's inner tokenizer is swapped in the same way, but image processing dominates there, so the gain is small. For training, the same choice is available through its own `tokenizer_backend` field ([Configuration Reference](../reference/configuration-reference.md#commonscriptarguments)).

When you pass `--train_on_completions_only`, the script bakes the completion-only `labels` into the saved dataset. `resolve_spans_or_warn` and `build_span_labels` compute them under the span policy that the artifact's own runtime collator applies. That policy trains on the marker tokens and, when searching for a turn's terminator, stops at the start of the next marker or the next turn of a different role. After a block that the template writes into the model's own turn, like Gemma 4's tool reply ([Collators](collators.md#eos-pad-and-the-response-template)), the span restarts.

The policy depends on `--pack_sequences`. Without it, the script uses `PADDED_SPAN_POLICY`, which has no end-of-sequence fallback. With it, the script uses `PACKED_SPAN_POLICY`, which ends a turn that has no terminator anywhere, and no turn of another role after it, at the end of the sequence.

So when you preprocess and then train, you have the same loss masks in training as you would get if you had not preprocessed. The same is true of image tokens, which are masked after the span refill in both training paths.

When you train, the labels baked into the data are authoritative. If the data is preprocessed, the SFT script disables runtime completion re-masking, because it would overwrite the labels that are already baked in. For example, if a packed chunk has its response marker in the previous chunk, re-masking would drop the trained tokens for this chunk.

You therefore can't change the labels with `train_on_completions_only` in the training config. It is only validated, and if it disagrees with the baked labels, the run raises at startup. The collator only pads the labels that are stored (for VLM, this is `PreprocessedVLMDataCollator`).

If you pack the data offline with `--pack_sequences`, it still needs to have position IDs per document at collation time. Because of this, the SFT script chooses the packing collator based on `metadata.packed`, rather than the config flag. TRL-side packing is disabled in either case.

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

By default, `--conversation_field` and `--train_on_completions_only` are set to the values the training
side uses, `prompt` and masking on, so the training defaults accept a dataset that you prepared with the
defaults.

With masking on, you need to pass `--assistant_message_template`, which is the marker that your model's
chat template renders. You can instead set `--train_on_completions_only false` if you want a full-sequence
loss.

A dataset prepared with full-sequence loss does not store `labels`. The rows are the ones that the runtime
path collates, and the collator derives the labels from the `input_ids` as it does there (masking
pad-valued tokens, and keeping the turn-ending EOS where `pad == eos`).

`--input` can be an S3 URI, a Hub dataset ID (`org/name`, with optional `:config` and `@split` suffixes,
e.g. `HuggingFaceH4/ultrachat_200k@train_sft`), or a local path.

`--output` can be an S3 URI, `hf://org/name`, or a local path. Only the explicit `hf://` prefix uploads to
the Hub: a bare `org/name` output is a local directory, unlike `--input`, so a relative path like
`preprocessed/my_dataset` is never published. To read it back, use `./preprocessed/my_dataset` or an
absolute path, because a Hub-shaped source that names a local directory is refused as ambiguous
([S3 Utilities → Dataset path formats](s3-utilities.md#dataset-path-formats)).

If you want the dataset on the Hub to be private, pass `--private`.

There are two splits in the output, `train` and `test`. The input must have a `train` split if it has several
splits, and if it does not have a `test` split, its `validation` split is baked as `test`. Any other split,
such as `validation` alongside `test`, or `unsupervised`, is left out, and a warning names the split. To
prepare one of those, use the `--input` option with an `@split` suffix.

VLM mode is `--is_vlm`, and it refuses packing. It stores `input_ids` with the vision placeholders already
expanded, `attention_mask`, `labels` with the image tokens set to -100, `pixel_values` as float16 bytes,
`pixel_values_shape`, and the patch grid (`image_grid_thw`, or `image_grid_hw` on Nemotron-H).

A row that contains a video or audio part raises, and so does an `audios` column, since the artifact stores neither and dropping them would leave you with one that looks complete but is not. SFT and distillation train audio rows through the runtime VLM path ([Dataset Formats → SFT-VLM](dataset-formats.md#sft-vlm)).

Passing `--is_vlm` together with `--tools_field`, `--reasoning_effort_field` or `--interleaved_thinking` also raises, and points you at the runtime VLM path, because the offline render would be different from the one you get at runtime.

The command also raises, pointing you at the runtime VLM path, if the processor emits a vision key outside of the fixed schema above for an image row, such as `mm_token_type_ids`, which the model needs at forward. The Qwen2.5-VL, Qwen3-VL, Qwen3.5/3.6, Qwen3.8-27B, Qwen3.8-Flash-Next and Gemma 4 processors all emit that key, so you train their image rows through the runtime VLM path, and `--is_vlm` only bakes their text rows.

VLM sequences are never truncated. Truncating them would cut the expanded image placeholders while
`pixel_values` still holds every patch, which would desync the text from the vision. Instead, rows
that are too long are dropped here.

The runtime VLM collator raises if it encounters an over-length row, because it cannot drop a row
from a live batch without desyncing the DP ranks.

`--min_pixels` and `--max_pixels` are part of the map cache key, so re-running the script with a new
resolution does not reuse stale pixels.

Images can either be in the content parts of the conversation, or be in their own column, like in
Hub VLM datasets such as FineVision, the_cauldron and Docmatix.

You can use `--images_field <column>` to merge that column into the messages, exactly as the runtime
VLM path does. Both routes then bake the same rows.

If the conversation has image placeholders, they are filled with the images, in order. If there are
no placeholders, the images are prepended to the first user turn. The merge requires `--is_vlm`,
since the text tokenization merges nothing.

If your dataset has an image column (`images`, `image` or `pixel_values`), and you don't pass
`--images_field` to point at it, the dataset is refused. All of the source columns are dropped at
tokenization, so the images would otherwise silently go missing. The artifact would then have
`is_vlm: true`, but the rows would have no images, and training would still read it as multimodal.

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--input` | *required* | Input: S3 URI, Hub ID, or local path |
| `--output` | *required* | Output: S3 URI, `hf://org/name`, or local path |
| `--model_name_or_path` | *required* | The model name or path to use for the tokenizer. It must be the model checkpoint, not a bare tokenizer, because a chat or VLM bake also reads its `config.json` and `generation_config.json` to get the turn-terminator ids. These close the last assistant turn in a row ([Collators](collators.md#eos-pad-and-the-response-template)) and end each completion span |
| `--max_length` | `8192` | Maximum sequence length |
| `--trust_remote_code` / `--no-trust_remote_code` | `False` | Execute the checkpoint's own tokenizer/processor and config code when loading them. It is off, since `--model_name_or_path` may be a Hub repo. Pass it for a remote-code family (Bailing/Ling, Laguna) you trust ([Scripts](../reference/scripts-reference.md#input-guards)) |
| `--mode` | `chat` | `chat` = apply chat template to `--conversation_field` (SFT); `text` = raw-text causal-LM for (continued) pre-training (tokenize `--text_field`, append EOS per document). See [Pre-training](../training-methods/pretraining.md). |
| `--text_field` | `text` | (mode=text) column holding raw text |
| `--append_eos` | `True` | (mode=text) the per-document EOS that preserves document boundaries; `false` skips it |
| `--conversation_field` | `prompt` | Conversation field name (mode=chat). Matches the training-side default |
| `--system_prompt` | `None` | System prompt to prepend |
| `--tools_field` | `None` | Dataset field holding a tool list (list of dicts or JSON string), forwarded into `apply_chat_template`. It must match the `tools_field` used at training time. Rejected with `--is_vlm` |
| `--reasoning_effort_field` | `None` | Dataset field with the reasoning-effort level for each row, passed to `apply_chat_template` as `reasoning_effort`. Must match the `reasoning_effort_field` used at training time. If the template renders no level, this is refused before tokenizing, the same as at training ([Dataset Formats](dataset-formats.md#required-columns-by-method)). Rejected with `--is_vlm` |
| `--interleaved_thinking` | off | Keep thinking blocks in non-final assistant turns (`clear_thinking=False`), matching the live path's `interleaved_thinking`. Rejected with `--is_vlm` |
| `--model_supports_system_role` | `True` | `false` merges the system prompt into the first user message (models without a system role) |
| `--train_on_completions_only` | `True` in `--mode chat`, `False` in `--mode text` | Train only on the assistant responses and mask the user turns. `--assistant_message_template` is required for this, and the chat default is the same as on the training side. With `--mode text`, asking for masking is rejected, since raw documents don't have assistant turns |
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
| `--test_size` | `None` | The fraction to cut off `train` as a test split (e.g. `0.01`), at a fixed seed. The index files for the split are written to `HF_DATASETS_CACHE`, so a read-only input works. If the input already has a `test` or `validation` split, this is refused, so point `--input` at the train split alone. Without this flag, and without a `test` or `validation` split in the input, the output is train-only. An unsharded output then trains with the first 100 train rows as a placeholder test split, with a warning. In that case a `--num_shards` above `1` is refused before tokenization, since training rejects a sharded dataset with no test split |
| `--pad_token` / `--eos_token` / `--bos_token` | `None` | Override pad / EOS / BOS token. Recorded in `metadata.json` and re-checked at training time |
| `--chat_template` | `None` | Override chat template (Jinja2 string, or a path to a `.jinja`/`.jinja2`/`.j2` file), applied whatever template the tokenizer ships. The resolved text is recorded and re-checked; training applies it over a shipped template only with `force_chat_template: true` |
| `--overwrite` | `False` | Replace an existing output. Only the local writer keeps the previous dataset intact through a failed publish (see below) |
| `--dry_run` | `False` | Print the planned output paths and exit before the tokenizer or input dataset load — it validates nothing about the data |
| `--private` | `False` | Make Hub dataset private. The `hf://` upload and every load read the ambient credentials (`HF_TOKEN` or the stored login) |
| `--verbose` | `False` | Log at DEBUG |

## Output structure

By default (`--num_shards 1`), you get a directory saved with `DatasetDict.save_to_disk`, with no
shard index. Every rank loads the whole directory, and the DataLoader splits the rows across the
data-parallel ranks:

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

`metadata.json` is where the config and stats of the preprocessing are stored. For the authoritative
list of fields, see the `PreprocessedDatasetMetadata` dataclass in
`halo/data/preprocessed/metadata.py`.

When the dataset is loaded, the `version` stamp is checked. If this build doesn't read that version,
the load raises `IncompatiblePreprocessedDataset` and names the version. It never silently falls
back to the raw (re-tokenizing) path. Any unknown fields in a stamp that this build does read are
treated the same way, as they indicate a build that has diverged.

If `metadata.json` does not have a `preprocessed` key, then it is somebody else's file, and the
dataset is treated as raw, with a warning.

The detection probe is executed on one rank per input-filesystem scope, and the result is used for the whole
scope. A dataset is considered to be raw only if the absence of a stamp is confirmed. That is, no file is
found, S3 returns a 404, or the Hub repo has no stamp (offline, a cache that has no stamp). If the stamp is
present but does not parse, or the Hub cannot be reached, every rank raises.

The only failure that is tolerated is an S3 outage when there is no local mirror of the stamp. In that case,
the dataset is considered to be raw, and a warning is logged, because an absence is never mirrored and a raw
dataset with a warm cache can be loaded without S3.

The `shard_index.json` file of each split (`ShardIndex` in `halo/data/preprocessed/shard_index.py`) has
the same `version` stamp and is checked in the same way. If the stamp is not one this build reads, or if
the file has a field that this build does not know about, the load raises the same
`IncompatiblePreprocessedDataset`. The error is defined in this leaf module so that a loader can refuse
an index without importing the writer.

If a diverged index were read with the field meanings of this build, the ranks would load the wrong
rows, because the index is what decides which shards each rank loads.

An index that has no shards for the `train` split also raises, instead of giving every rank an empty
split. For the other splits it only warns, because it is legitimate for a small eval split to not reach
every rank.

`metadata.json` is also the completion marker that `is_preprocessed_dataset` checks. For that reason Halo writes it last, and a publish never leaves it next to an incomplete payload.

If the output is local, Halo bakes the dataset once, into a staging directory next to the destination (`<output>.halo-staging`, on the same filesystem), and then renames it into place, so a failure to bake the dataset leaves the previous version intact.

If the output is S3 or Hub, Halo first bakes into a staging directory next to the scratch directory below, `prepare-dataset-<md5>.halo-staging` under `HF_DATASETS_CACHE`, and uploads from there. If the upload fails, the error message points to that staging copy, which is left on disk until the next run to that output. You can use `s3.py push <dir> <uri> --overwrite` to finish the publish to S3, and that also writes `metadata.json` last.

All destinations are checked before the input is loaded. An existing destination is refused without `--overwrite`. The check on an S3 destination also catches a missing bucket, or credentials that may not read it. Credentials that may read but not write fail at the upload.

If you start a second bake to the same output while a first one is still in progress, and they share the same
`HF_DATASETS_CACHE`, the second one exits before loading the input. The lock is placed next to the scratch
directory. If the two run on hosts with different caches, they are not serialized in this manner, even if they
are writing to the same output.

The steps for tokenizing, filtering, labeling and packing each write out a full copy of the corpus. The copies
go to a scratch directory under `HF_DATASETS_CACHE`, and that directory is deleted when the bake ends. The
peak disk use in there is these copies, plus the baked dataset if you are outputting to S3 or the Hub. A rerun
to the same output first deletes any copies that were left behind by a killed bake, because the scratch
directory is named after `--output`.

Completion-only labels are stored as integers with the same width as `input_ids` (`int32`).

A map function is pickled once per map, not once per worker task (`_PickledOnceCallable` in
`halo/data/pipeline/coordinated_map.py`). With 190 workers, baking `HuggingFaceH4/ultrachat_200k` therefore
takes 69 s as chat rows and 50 s as packed text.

The `--num_proc` workers also do the packing. TRL packs each batch of 1000 rows separately, and every worker
gets whole batches, so the artifact contains the same rows no matter how many workers you use.

Packed rows do not store an `attention_mask`, because the packing collator constructs its own and then
discards it. A packed full-sequence text artifact therefore has only `input_ids` and `seq_lengths`, which is
about 4 bytes per token.

If you pass `--overwrite`, both the Hub and S3 writers first delete the marker, and then re-upload it once the
payload is done. An interrupted upload is therefore read as raw and fails loudly. You don't get a preprocessed
dataset that has been silently truncated.

Neither writer clears the destination at the start. The S3 writer overwrites the objects in place, and after
the payload is uploaded but before the marker is, it deletes the objects that are not part of the new tree.
The Hub upload keeps the dataset card, and deletes the `dataset_dict.json`, `train/` and `test/` files from
the old bake that it does not replace.

You can't train on a preprocessed dataset in place on the Hub. `load_dataset` on a saved tree returns the
tree's sidecar files as rows, so a preprocessed dataset given by its Hub id (`org/name`) is refused at
startup. Download it into an empty directory first
(`hf download org/name --repo-type dataset --local-dir <dir>`), and point `dataset:` at that directory.

If you copy a dataset over an earlier bake (that download, `rsync` without `--delete`), you can end up with a
shard index from one bake and rows from another. Training refuses a dataset whose shard index disagrees with
the `num_shards` in its stamp.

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
> If a split has fewer examples than `--num_shards`, `prepare_dataset` drops the empty shards, so
> you can end up with fewer shards than you asked for, typically on the test split. You get a
> warning at the end of preparation that names the resulting ceiling ("this dataset can only train
> at `data_parallel_size <= N`"). `metadata.json` keeps the requested number. Only
> `shard_index.json` has the real number of shards per split (`num_shards=len(shards)`).
