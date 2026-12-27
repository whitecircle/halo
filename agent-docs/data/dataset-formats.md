# Dataset Formats for Training Scripts

This page lists the columns each method needs. [Async GRPO with Environments](../training-methods/async-grpo/README.md)
takes `prompt`, and an `answer` column only when the environment grades against one.
[Distillation](../training-methods/distillation/README.md) uses the SFT format for teacher and self-distillation
(self-distillation adds a privileged-answer field), and the GRPO prompt/answer format for online SDPG.

Sources are S3, the HuggingFace Hub (including the `:config` and `@split` suffixes) or local paths.
[S3 Utilities](s3-utilities.md) has the resolution rules and caching.

## Splits and combining

A dataset must have a `train` split or loading raises (with an `@split` suggestion). If there is no
`test` split, Halo uses a `validation` split as the test split. If there is neither, Halo splits off
`test_size` from train, or falls back to the first 100 samples.

If you set `test_size` on a dataset that is already split (a `test` split, or a `validation` split
treated as one), Halo concatenates train and test and divides them again, so the original split is
lost. If you want `test_size` to split only one split, pin it with `@split` (e.g.
`openai/gsm8k:main@train`).

A sharded or pre-processed dataset already has its split from preparation time, so `test_size` is ignored
with a warning. A pre-processed dataset also has its rows fixed, so a `dataset_ratio` below 1 raises.

To combine multiple datasets, pass lists. `dataset_ratio` sets the fraction of each dataset to keep:

```yaml
dataset:
  - "s3://my-bucket/chat/v1/train"
  - "HuggingFaceH4/ultrachat_200k"
dataset_ratio:
  - 1.0
  - 0.5
```

The pipeline loads each source, filters out rows where the conversation field is `None` or `[]`,
applies the ratio, normalizes the schema and concatenates.

A source without a `test` or `validation` split contributes only training rows. The corpus test
split comes from the sources that have one, and if no source has one, a placeholder is cut from the
corpus's own train rows (set `test_size` to carve a held-out split from every source instead).

Before the ratios are applied, the entries are made to agree on the type of each column that every
train and test split carries, and of each declared render column (`_agree_column_types`,
`halo/data/sources/corpus.py`). Where the splits type such a column differently, the ones off the
common type are rewritten to it by a cached coordinated map. Every value reads back unchanged, and a
`Json` value already held by an entry keeps its stored text. A corpus whose entries already agree is
not rewritten and keeps its cache files.

A key inside such a column that is null in every row of one entry (Arrow's `null` type) takes the other
entries' type. Dicts with different keys across entries become `Json`, matching how the JSON loader types
them within one file ([Dataset maps](#dataset-maps)), and so does any place where one entry already holds
`Json`. So a file where only some turns carry `thinking` (`List(Json)`) joins a file whose turns never
do, and each message keeps only its own keys.

There is no common type where a `Json` join would hold a value whose JSON text does not read back as
itself, or where the two sides have different types, such as a string and a list or an integer and a
float. Floats are values of the first kind, because `datasets` reads the text `0.3` back as
`0.30000000000000004`, and so are bytes, dates, images and class labels. In either case the column stays
as each entry types it, and so does a whole column that one entry holds only as nulls while the other
entries agree on its type.

`_normalize_dataset_schema` keeps the intersection of columns over train and test together, so any
column missing from any dataset, or still typed differently across them, is dropped. There is no
fixed allowlist.

Declared render columns are the exception. A declared `conversation_field` must be present in every entry,
so a source that lacks it raises and names that source. A declared `tools_field` or `reasoning_effort_field`
may be absent from some entries, or present only as nulls, in which case a null-filled column of the
carrying entry's type is added, so a mixed corpus keeps its tools and levels. A declared column with no
common type across the datasets (either across two entries, or across one entry's train and test) raises as
a type mismatch and names the datasets, rather than rendering the whole corpus without it.

The rows a ratio keeps are drawn without replacement from `numpy.random.default_rng(seed)` (PCG64), with
seed `42`, `+1` for the `test` split and stepped per list entry, so every rank selects the same rows with
no exchange. The entries are subset independently and concatenated, with no dedup across entries. If you
list the same source twice, it is drawn twice and every row both draws keep is included twice.

The dataset fingerprint records the seed and the resulting sizes, never the row set, so a change of
RNG API, algorithm or per-split seed would swap the training corpus under an unchanged fingerprint.
`tests/cpu/data/test_dataset_ratio_seed.py` pins the exact selection, so no such change passes unnoticed.

> [!WARNING]
> **A list disables sharded and pre-processed loading**
>
> Every entry of a `dataset:` list is loaded fully replicated on every rank, since passing the DP
> rank and size would double-shard a sharded entry, and the pre-processed-dataset probe runs only for
> a single string path. Point `dataset:` at one path to use a pre-processed or sharded dataset.

## Required columns by method

| Method | Script | Columns | Types | Config field |
|--------|--------|---------|-------|--------------|
| SFT | `scripts/training/sft.py` | `prompt` | `List[Dict]` | `conversation_field` |
| SFT-VLM | `scripts/training/sft.py` | `prompt` | `List[Dict]` (multimodal) | `conversation_field` |
| DPO | `scripts/training/preference/dpo.py` | `chosen`, `rejected` (+ optional `prompt`) | all `List[Dict]` | hardcoded |
| SMPO | `scripts/training/preference/smpo.py` | `chosen`, `rejected` (+ optional `prompt`) | all `List[Dict]` | hardcoded |
| KTO | `scripts/training/preference/kto.py` | `prompt`, `completion`, `label`, or text `chosen`, `rejected` (+ optional `prompt`) | `List[Dict]`/`str`, bool; a pair's `chosen`/`rejected` `List[Dict]` or `str` | `completion_field`, `label_field` |
| Offline GRPO | `scripts/training/grpo/offline.py` | `prompt`, `completions`, `rewards` (+ optional `images`) | `List[Dict]`, `List[List[Dict]]`, `List[float]` | `images_field` |
| Classification | `scripts/training/classification.py` | `prompt` or `text_field`, `label` | `List[Dict]` or `str`, `str`/`List[str]` | `text_field` (label hardcoded) |
| Reward Model | `scripts/training/reward/reward_model.py` | `chosen`, `rejected` (+ optional `prompt`, `images`) | all `List[Dict]` | `images_field` |

Every text message is `{"role": "system"|"user"|"assistant", "content": str}`; [SFT-VLM](#sft-vlm) gives the
multimodal form.

`conversation_field` must name a column the dataset has. The loader checks the `train` and `test`
schemas at load and raises, listing the available columns. Without this check, a typo would silently
disable the empty-conversation filter and fail much later with a `KeyError` in the tokenizer map.

The script decides whether this check runs. SFT, both distillation scripts, and the three
prompt-rendering GRPO scripts (offline, online, environmental) declare a conversation column, each with
its own default (`messages` for teacher distillation, `prompt` elsewhere), so a dataset without one
raises whether or not the YAML names one. The scripts that don't render a conversation (preference,
reward, classification, embedding) declare no conversation column and skip this check.

`tools_field` and `reasoning_effort_field` (the latter is each row's own level, rendered as the template's
`reasoning_effort`; see [Configuration Reference](../reference/configuration-reference.md#commonscriptarguments))
get the same check for a single dataset. Across a `dataset:` list, each raises only when no source has its column
in either split, and otherwise warns, naming the splits of each source that lack it. A tool-use or effort-labeled
corpus concatenated with plain chat is a valid shape, and only the rows of the splits without the column render
toolless or with no level. Pre-processed datasets skip these checks because their rows are already tokenized.

`reasoning_effort_field` is also refused at setup (`reject_unrendered_reasoning_effort`,
`halo/model_loading/tokenizer_setup.py`) when the chat template renders a conversation identically at no level, `none`,
`low`, `medium` and `high`, whether it ends with an assistant turn or is left open on the generation prompt. The hub
Qwen3, Qwen3.5/3.6, GLM-4.7 and Gemma 4 templates do this. The bundled `*-reasoning-effort.jinja` templates state the
level ([Reasoning Budgets → Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)).

The probe reads the template that renders the rows: the text path uses the run's tokenizer, a VLM run uses its
processor on its own template (not the tokenizer it holds), and an offline text bake uses its own tokenizer
([Pre-Processing](dataset-preparation.md)). A template that refuses a level it does not take (Mistral 4 `low`,
Qwen3.8 `high`) reads the level and passes, and so does one that reads it in only one form (Command A reads `none` in
its generation prompt alone).

## SFT

```jsonl
{"prompt": [{"role": "user", "content": "What is machine learning?"}, {"role": "assistant", "content": "Machine learning is a subset of AI..."}]}
```

For a multi-turn conversation, include all turns in the single `prompt` list.

Tool-use rows keep the OpenAI message shape: an assistant turn has `tool_calls`, a `tool` turn has the
result, and `tools_field` names the column holding the tool schemas. A call's `arguments` can be a
mapping or its JSON text ([Tool-call arguments](#tool-call-arguments)).

```yaml
conversation_field: "prompt"             # conversation column
system_prompt: null                      # optional system prompt to prepend
model_supports_system_role: true         # if false, merge system into first user message
train_on_completions_only: true          # train only on assistant responses
train_on_last_assistant_only: false      # train only on the LAST assistant message
assistant_message_template: "<|start_header_id|>assistant<|end_header_id|>\n\n"  # completion masking
```

The pipeline loads the rows, drops empty conversations, applies the chat template, tokenizes, drops sequences over `max_length` and optionally packs. Datasets load with `keep_in_memory=False`, so Arrow files are memory-mapped, not copied into RAM.

Offline tokenization, packing and sharding are optional ([SFT Dataset Pre-Processing](dataset-preparation.md)).

## datatrove token folders

`token_sources` reads a flat folder that datatrove's `DocumentTokenizer` or `DocumentTokenizerMerger` wrote, and takes its files in name order (`halo/data/sources/token_shards.py`). Each non-empty `<name>.ds` needs two files beside it:

| File | Holds |
|---|---|
| `<name>.ds` | Token ids back to back, little-endian, with no header: 2 bytes each for a vocabulary of at most 65,536 ids, else 4 |
| `<name>.ds.index` | The end of every document in tokens, cumulative within the file, as little-endian `uint64` with no leading 0 |
| `<name>.ds.metadata` | First line `<tokenizer>\|<bytes per token>`, then the token count |

An empty `.ds` is skipped, and so is everything else in the folder. This covers the empty files a task with no input leaves, the merger's total `<name>.ds.metadata` with no `.ds` beside it, and `.ds.loss` masks, which no row reads. The token width comes from each file's metadata, and all files in one folder, and all folders in one run, must share it. [Pre-training](../training-methods/pretraining.md#training-from-datatrove-token-folders) covers how the folders train, mix and resume, and what a folder is refused for.

## SFT-VLM

Messages carry text and images:

```jsonl
{"prompt": [{"role": "user", "content": [{"type": "image", "image": "<image_data>"}, {"type": "text", "text": "What's in this image?"}]}, {"role": "assistant", "content": "A sunset over the ocean."}]}
```

The `image` field accepts a base64 data URI (`data:image/png;base64,...`), a file path, a PIL Image, raw bytes, or an `Image` column's `{"bytes", "path"}`. It also accepts the transformers chat format's spellings of the image part: `path`, `base64`, and `url` for a local path, `file://` or a `data:` URI. An `http(s)` URL in `url` is refused rather than downloaded. Text-only messages keep the plain `"content": str` form. A conversation stored as a JSON string parses the same as on the text path.

The map stores each image as the source encoded it, in its own bytes and format, so the collator decodes the source's pixels and a JPEG or WebP is never re-compressed. A file path is read in RGB, and a file whose pixels change under that conversion is stored as PNG. An image that arrives already decoded, such as a PIL Image made in memory, is stored in a lossless format, either PNG, including a palette's transparency, or TIFF for a mode other than 1, L, LA, P, RGB and RGBA.

Every image given as a file, in any of these forms, goes through the `datasets` `Image` column, which turns an image upright by its orientation tag. The column reads the tag from the EXIF block, or else from a raw EXIF profile in a PNG or from XMP. An image embedded in a part therefore reads upright the same way as one in an image column does, in the map, the offline bake and the collator alike (`decode_image`, `halo/data/vlm_render.py`). A PIL Image not opened from a file is left as is. The column's read raises on a tag Pillow reads but cannot write back after turning the image, and would raise again at collation, so the map turns the pixels by that orientation itself and stores them losslessly as above, and such a file reads upright too. The read also raises on metadata Pillow cannot parse, such as an EXIF block with a broken header or a raw profile that is not hex. Pillow reads no orientation from such a file, so the map stores its pixels unturned. A file whose pixels do not decode, or that is missing, raises in the map.

A `{"bytes", "path"}` value that names a local file and holds no bytes is stored as that reference, as is a PIL Image opened from a file, which is how an `Image` column stores one. The file must stay readable for training, as it must for the source dataset. A value that names a remote file is fetched once, in the map, and stored, just as an `Image` column's own read fetches it.

Hub datasets that store their images in a separate column are trained through `images_field`, which injects that column into the first user turn. The paired `{user, assistant}` turns from the HuggingFaceM4 `texts` column are normalized to role/content messages ([SFT → Vision-language models](../training-methods/sft.md#vision-language-models)).

Audio rows carry bare `{"type": "audio"}` parts in the conversation and keep their clips in an `audios` column, one clip or a list of clips per row, which the parts take in order. A clip is either the bytes of a WAV file or a `{"path": ...}` dict naming the file, read relative to the working directory if the path is relative. JSON can't hold bytes, so a JSON-lines dataset names each clip by path:

```json
{"messages": [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "Who is upset?"}]}, {"role": "assistant", "content": "The second speaker."}], "audios": [{"path": "clips/0001.wav"}]}
```

A hub `Audio` column, or a list of them, is cast to `Audio(decode=False)` at load, before any row access, so its storage bytes or paths are read without torchcodec. The row map keeps the clips as WAV bytes, and the collator decodes each one and passes the batch's clips to the processor's `audio=` as one list in row order (`run_vlm_processor`, `halo/data/vlm_render.py`).

The map cache keys path-backed WAVs by their contents, so if you replace a WAV between runs, the affected split is refreshed even if the path does not change. Keep the clips stable while dataset preparation runs. One rank per input filesystem, the [load rank](filesystem-handling.md), reads and hashes each path-backed clip on every run, cache hit or not, and the other ranks wait for its digest. On a presharded load, where each data-parallel rank holds other clips, every rank hashes its own. At about 1.4 GiB/s on one core, 1,000 hours of 16 kHz mono audio (about 107 GiB) takes the hashing rank about 75 s before the first step. Inline WAV bytes in a binary column cost nothing here, as the dataset fingerprint already covers them. A hub `Audio` column whose clips carry their bytes still reads every clip to skip it, at about 4 GiB/s on one core from a warm page cache, so the same 107 GiB takes that rank about 26 s, and more from a cold cache.

The row map refuses a clip that is not a complete mono 16-bit PCM WAV file (`validate_wav_clip`), a part count that differs from the row's clip count and an audio part that carries a source of its own. The over-length filter then refuses a clip at a rate other than the processor's `feature_extractor.sampling_rate`, because the feature extractor does not resample, and a clip longer than `audio_seq_length * audio_ms_per_token`, rather than relying on processor truncation. The map and the filter both raise before the first step. The audio placeholder and the markers opening and closing its span are never trained on.

Audio is only trained through the raw VLM path, which SFT and distillation share (`prepare_vlm_dataset`, `VLMDataCollator`). The processor's feature extractor and the checkpoint's `audio_config` must both declare audio support, and that `audio_config` must project raw frames into the language model without an audio encoder, as Gemma 4 12B's does ([Gemma 4 → Audio rows](../models/gemma4.md#audio-rows)). Every other training method and offline VLM preprocessing refuse an `audios` column rather than dropping it or training its placeholders as text.

A run uses the VLM data path only when both conditions are met (`is_vlm_run_across_ranks`, `halo/data/vlm_detection.py`): the checkpoint is multimodal, and the run declares image or audio data. The model class is chosen from the checkpoint alone, so a natively multimodal checkpoint on text-only rows loads the multimodal class but goes through the text pipeline, including packing.

A run declares media in any one of four ways:

- `images_field` names the column.
- The dataset carries an `images`, `image` or `pixel_values` column, which the map reads as if named.
- The dataset carries an `audios` column.
- The `conversation_field` column embeds `{"type": "image"}` content parts.

The preference scripts have no `conversation_field`, so DPO declares by column only.

For a column whose parts are a struct, the embedded-parts declaration is read from that column's Arrow schema, typed over the whole split. An image payload field (`image`, `path`, `base64` or `url`), or a `datasets.Image` feature under any name, is enough to declare the run, regardless of which rows carry images.

Where the type leaves it open, every row the split shows is read, in any order, until the first image part is found. This covers a parts struct with a `type` field and no payload field, whose `{"type": "image"}` placeholders can appear on any row, and a conversation stored as JSON text, either a string column or a `datasets.Json` leaf where the conversation, a message, its content, a part or a part's `type` sits. `datasets` loads a JSONL file whose parts or messages differ in keys as `Json`.

Arrow kernels select the rows that can contain an image part, and `conversation_carries_images` decides each row they select, so a pattern match alone never declares a run. Over 1M conversations with no image, the scan takes 0.8 to 1.3 s on one core of a Xeon Platinum 8559C, whether the column is stored as `List(Json)` or as a string, 1.25 GB in both cases. The higher end of that range is text with more JSON syntax per byte.

The verdict is agreed across ranks, and any rank that declares images decides it. Every rank probes a disjoint slice of a pre-sharded corpus, made of its own rows and the Arrow schema `datasets` inferred for the shard set it owns. If the ranks disagreed, the barrier on one path would meet the store wait on the other, so the probe runs one collective per call whatever the answer.

`is_vlm_model` (`halo/models/introspection/modality.py`) judges the checkpoint by its config, which `probe_checkpoint` reads once on every rank at the pinned revision. A checkpoint is multimodal if its `model_type` is registered under `AutoModelForImageTextToText` and the mapped class doesn't end in `ForCausalLM` (mistral4 and fuyu are registered there but decode text), or if its config has a `vision_config`. This covers natively-multimodal models (Qwen3.5/3.6, Gemma3/4, Mistral3) without a name list. A config transformers knows also settles the opposite case: a `model_type` in `CONFIG_MAPPING` that matches neither test is text-only, and the name is never consulted.

The name is only used when the config cannot be loaded (offline, or a raw weights directory without `config.json`) or its `model_type` is not registered (e.g. remote code). It is matched against the substring hints `-vl`, `vl-`, `vl2`, `llava`, `vision`, `pixtral`, `molmo`, `idefics`, `paligemma`, `cogvlm`, `minicpm-v`, `qwen3.5-` and `qwen3.6-`. The hints match mid-word, so a path containing `revision` would be treated as a VLM. Pass an explicit config when the path is not under your control.

Every text renderer refuses a conversation containing an image part (`reject_image_content`). This covers SFT, preference prep (DPO/SMPO), Bradley-Terry reward prep, the GRPO generation-prompt renderer, generation eval, offline GRPO's text templater and classification. Expanding the part into placeholder tokens with no pixels behind them would train vision placeholders as text without an error. Use an image column on the dataset or offline `--is_vlm` preprocessing instead. A text checkpoint also refuses image or audio data of any declaration rather than dropping it.

The VLM path refuses an image part with no payload. Every path refuses video and `image_url` parts, which no collator passes to a processor, and audio parts outside that raw VLM path. The text renderers also refuse any other non-text part (`input_image`, `input_text`), which, depending on the template, would otherwise render as a placeholder with no data behind it or vanish without an error. A `thinking` part passes, since the Mistral Small 4 and Command A+ templates write it as their reasoning block.

Packing and padding-free training are not supported on the VLM path, because images cannot be packed. Offline pre-processing uses `--is_vlm`, which the Qwen and Gemma 4 processors' image rows do not fit, so those train through this runtime path ([SFT pre-processing](dataset-preparation.md)).

### Training rows on a chat server

vLLM 0.32.0's `/v1/chat/completions` returns HTTP 400 (`Unsupported chat content part type: 'image'`) for a training row's image part. The endpoint expects an image as `{"type": "image_url", "image_url": {"url": ...}}`, where the URL is an `http(s)` URL that the server downloads, a `data:` URI, or a `file://` path under the directory the server names in `--allowed-local-media-path`. A bare path is refused.

A row loaded through `datasets` has every key any part of its column holds, so a text part reads `{"type": "text", "image": null, "text": ...}` and an image part has `"text": null` too. vLLM passes a text part's extra keys on to the template, and Qwen3-VL's template renders a user or tool part that has an `image` key as an image, null or not. A row whose image parts are converted but whose nulls are kept therefore renders each user text part as one more image slot, with its text lost. The conversion must drop null keys, as training does.

The converter below runs anywhere Halo is installed. It rebuilds the messages the way training reads them, including from a conversation stored as a JSON string, the `images` column and HuggingFaceM4 pairs, and drops null keys. It writes each image as a PNG `data:` URI in the mode training decoded it in, or as RGBA for a CMYK image, which PNG cannot hold. vLLM then loads from the URI the RGB pixels that Qwen3-VL's processor took from the same row in training, since both flatten transparency onto white. This holds for every payload form above, and for RGBA, LA, L, P, 1-bit and CMYK images.

```python
import base64
import io
import json

from halo.data.conversation import fold_system_into_conversation, resolve_json_value
from halo.data.pipeline.vlm_rows import normalize_vlm_conversation
from halo.data.vlm_render import decode_image_part


def image_url_part(part):
    image = decode_image_part(part).pixels
    if image.mode not in ("1", "L", "LA", "P", "RGB", "RGBA"):
        image = image.convert("RGBA")  # a mode PNG cannot hold, such as CMYK
    png = io.BytesIO()
    image.save(png, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def wire_tool_call(call):
    """The call with its arguments as the JSON text the request takes."""
    arguments = call["function"]["arguments"]
    if isinstance(arguments, str):
        return call
    return {**call, "function": {**call["function"], "arguments": json.dumps(arguments, ensure_ascii=False)}}


def to_chat_messages(conversation, images=None, system_prompt=None, model_supports_system_role=True):
    """A training row's messages as /v1/chat/completions takes them: images is the row's images column, and
    system_prompt and model_supports_system_role are the run's."""
    messages = fold_system_into_conversation(
        normalize_vlm_conversation(resolve_json_value(conversation), images),
        system_prompt,
        model_supports_system_role,
        demote_existing_system=False,
    )
    for message in messages:
        if message.get("tool_calls"):
            message["tool_calls"] = [wire_tool_call(call) for call in message["tool_calls"]]
            if message["content"] == "":
                message["content"] = None  # "" reaches a list-content template as one empty text part, which is truthy
        if isinstance(message["content"], list):
            message["content"] = [
                image_url_part(part) if part.get("type") == "image"
                else {key: value for key, value in part.items() if value is not None}
                for part in message["content"]
            ]
    return messages
```

The converter applies the run's `system_prompt` and `model_supports_system_role` the same way a VLM run does. If the model has a system role, a row that opens with its own system turn keeps it and gets no prompt. A run that declares no image data uses the text path, which without the system role also folds a row's own system turn into the user turn after it.

vLLM 0.32.0's request model only accepts a tool call's `arguments` as JSON text, and it refuses a call without `id` or `type`. The converter writes a mapping as JSON text. It also sends an empty tool-call turn's content as null, because vLLM passes `""` to Qwen3-VL's template as one empty text part, which makes the template write an extra newline. vLLM parses the text back into a mapping before the template renders, so the call renders as it did in training. A row whose arguments are text the template writes as stored ([Tool-call arguments](#tool-call-arguments)), such as compact JSON under Qwen3's template, renders on the server with `json.dumps` spacing instead.

vLLM converts a `thinking` part to a `text` part before the template renders, so the Mistral Small 4 and Command A+ templates render it on the server as plain text. An assistant turn's `reasoning` or `reasoning_content` key reaches the template under both names, and if a turn has both, the `reasoning` text is used. A `thinking` key is dropped.

## Preference (DPO/SMPO)

DPO and SMPO share the format below. Full history goes in `prompt`.

```jsonl
{"prompt": [{"role": "user", "content": "Capital of France?"}], "chosen": [{"role": "assistant", "content": "Paris, the largest city in France..."}], "rejected": [{"role": "assistant", "content": "France capital is Paris I think."}]}
```

Hub shape variants are normalized to this contract (`normalize_preference_row`, `halo/data/pipeline/preferences.py`). Two turns match when they have the same role and content. A plain-string `prompt` becomes a user turn. When chosen/rejected repeat the prompt turns (ultrafeedback_binarized, the Tulu-3 mixtures), that prefix is stripped off them, so a string prompt is stripped only from a user turn whose content is that same string. If there is no `prompt` column (Skywork-Reward style), or the row's `prompt` is null or an empty list, the matching leading turns of chosen/rejected are taken as the prompt. A pair that has no reply turn left once the prompt is stripped, or whose reply does not end on an assistant turn, raises as a mis-mapped dataset.

A pair with an empty chosen or rejected reply is dropped from the train and test splits before any chat template is applied, regardless of template, with a `Filtered out N/M examples` log line. The reply is the last assistant turn, and it counts as empty if its content is `None`, empty or blank, or if it holds only reasoning (`reasoning_content` or `thinking` chunks). Against a real reply, such a pair teaches the model when to end the turn, not which reply is better, and Mistral's templates refuse to render it.

This filter applies to DPO, SMPO and reward modeling, for text and image rows alike. A reply with tool calls but no content is kept. If a split is left with no pairs, the filter raises on every rank. An empty assistant turn before the last one is not checked, and KTO rows are not checked either.

On `allenai/llama-3.1-tulu-3-8b-preference-mixture`, the filter drops 940 of 272,898 pairs (25 chosen, 915 rejected). A checkpoint trained on a dataset with such pairs resumes on fewer rows and skips batches by index, so it continues on different rows than its run would have. [DPO → Resuming a precompute run](../training-methods/preference/dpo.md#resuming-a-precompute-run) explains how a `precompute_ref_log_probs` resume treats a changed row count.

Completions are rendered as `template(prompt + completion)` minus the rendered-prompt prefix, so strict chat templates like Qwen3.5's work and `prompt + chosen` always reconstructs the full conversation exactly. Text DPO and SMPO tokenize these strings themselves, each completion closed by the model's own turn terminator ([DPO → Text rows](../training-methods/preference/dpo.md#text-rows)).

The prompt is rendered with the template variable `turns_follow` set, because completions follow it. A template that renders the last turn of a conversation differently can then render the last turn of the prompt as the history it is in the whole conversation. Both shipped Gemma 4 templates do this ([Gemma 4 → Tool-call rows](../models/gemma4.md#tool-call-rows)). If a pair's full render still does not start with the prompt's render, it raises, quoting both renders where they diverge. Offline GRPO groups are split the same way. A prompt that ends in an assistant turn raises this way under a template that opens the last assistant turn with an empty reasoning block and does not read `turns_follow`, as Qwen3's thinking templates do. Store such a prompt up to the user or tool turn before that assistant turn, and open each completion with that assistant turn.

- DPO requires a reference model ([DPO → Reference model](../training-methods/preference/dpo.md#reference-model)).
- SMPO is reference-model-free, and its VLM mode works on any multimodal model. It takes the same rows as the text
  version, plus an optional `images` or `image` column, and the trainer normalizes the rows itself, so you can pass the
  hub-shape variants. Images are processed at collation by `DataCollatorForVLMSMPO`, and padding-free and CP are
  text-only ([SMPO → Vision-language](../training-methods/preference/smpo.md#vision-language)).

[Trainer compatibility](../reference/trainer-architecture.md#trainer-compatibility) lists which parallelism axes each trainer takes.

If the dataset has an `images` or `image` column, vision DPO and KTO use TRL's vision collators, which read each row as is. The DPO trainer first reshapes image message pairs as described above ([Dataset maps](#dataset-maps)). Pairs already in TRL's text format, with all three columns as strings, are passed through unchanged. Vision KTO only supports unpaired rows ([KTO → Vision-language](../training-methods/preference/kto.md#vision-language)). The modality routing is based on the dataset, so a natively-multimodal model with text-only preference data will be trained with the regular text pipeline.

[DPO → Vision-language](../training-methods/preference/dpo.md#vision-language) has the reference-model shapes for vision rows.

## Offline GRPO

```jsonl
{"prompt": [{"role": "user", "content": "Write a haiku about programming."}], "completions": [[{"role": "assistant", "content": "Code flows like water..."}], [{"role": "assistant", "content": "print hello world"}]], "rewards": [0.95, 0.23]}
```

- Group sizes can vary (1 to 1000+ completions per prompt).
- Provide one reward per completion. A length mismatch raises `ValueError` naming the offending row.
- Each group's rewards become group-relative advantages via `advantage_method`.
- On a multimodal checkpoint, an image run is triggered by image parts in `prompt` or an `images` column. Image parts in a completion raise ([Offline GRPO → Images](../training-methods/grpo/offline.md#images)).

The config is `OfflineGRPOConfig` (`halo/configs/grpo_offline.py`), and [Offline GRPO → Configuration](../training-methods/grpo/offline.md#configuration) has the defaults.

Full-fine-tune KL runs need a finite, unsharded dataset ([Offline GRPO → Reference model](../training-methods/grpo/offline.md#reference-model)).

## Classification

A single-label row has a string label and a multi-label row has a list. The row has a `prompt` conversation, or a raw text column named by `text_field` (e.g. imdb's `text`), which is wrapped as one user turn:

```jsonl
{"prompt": [{"role": "user", "content": "Best purchase ever!"}], "label": "positive"}
{"text": "A romantic comedy about time travel.", "label": ["comedy", "romance", "sci-fi"]}
```

[Classification → Dataset](../training-methods/classification.md#dataset) has the label-set rules, `-1` included.

```yaml
dataset: "path/to/classification/dataset"
text_field: text   # only when rows have no 'prompt' conversation
max_length: 2048
```

CP is not supported, since pooling needs the complete sequence.

## Reward modeling

The format is the same as for preference data, and there is no pre-tokenization step: rows go straight to `DistributedRewardTrainer`, a TRL `RewardTrainer`, which chat-templates and tokenizes `chosen`/`rejected` itself and trains the Bradley-Terry loss. Implicit-prompt datasets, where the shared leading turns are inside `chosen`/`rejected` (e.g. Skywork-Reward), therefore work with no `prompt` column. Rows over `max_length` are filtered out by the trainer, not truncated. `tools_field` is aliased onto the `tools` column the trainer renders.

CP is not supported, since pooling needs the complete sequence.

## Dataset maps

`dataset_num_proc` sets the number of worker processes for the map/filter operations. It is Halo's own
field on the SMPO, classification, distillation, offline GRPO, online GRPO and environmental GRPO
configs, and TRL's own on the remaining configs taken from TRL. If it is not set, Halo's maps use Halo's
default, not one worker. See
[`HALO_DATASET_NUM_PROC`](../reference/configuration-reference.md#environment-variables) for how the
default is derived and how it is shared across ranks.

Trainer-side map/filter callables must be module-level functions that take their state through `fn_kwargs`,
never bound methods. At `num_proc > 1`, `datasets` ships the callable to worker processes via dill, which
pickles a bound method's entire `self`. That would pickle the model and, under EP, the DeepEP/NCCL process
groups, which are unpicklable, so the map dies partway through.

`reject_self_capturing_fn` enforces this at `coordinated_map` and `coordinated_filter`. Passing
tunables through `fn_kwargs` also puts them in the cache key, which values read off `self` never
reach.

At `num_proc > 1`, both seams pickle the callable once per call, including its `fn_kwargs`, and every worker task
carries those bytes. Otherwise `datasets` pickles the callable into each task one after another in the calling
process, regardless of dataset size. dill takes about 1.2 s per task for a captured Qwen3 tokenizer and 3.6 s for
Gemma 4. The key reads the bare callable, so every rank names the same cache file regardless of how many workers
it maps with.

The key (`halo/data/pipeline/map_cache_key.py`) hashes the callable's source and that of every first-party
module-level function it calls by bare name, so editing one of those functions re-maps. A helper reached as a
module attribute or a method is not part of the key, so editing it reuses stale rows. Call helpers by bare name
from a mapped function, a `functools.partial` of one, or a builder closure. A map with no `features=` over a
dataset with a `Json` column in any split also hashes the source of the `Json` typing described below, whatever
the map returns, and so does a map whose `features=` hold a `Json` leaf, whatever its dataset holds. A change
to that typing runs those maps again on every split of such a dataset. Every other map keeps its cache files. A
`features=` schema enters the key whole, so a map that pins a column at another type maps again.

`coordinated_map(..., decode_images=False)` hands the function each `Image` value as stored,
`{"bytes", "path"}`, so an image it returns as received keeps its encoded bytes. Such a map has to pin
`features=`, and `coordinated_map` raises without it, because the output would otherwise type a
passed-on image column as the undecoded input does and give every later reader those dicts. A column
whose `Image` feature names a `mode` stays decoded, since its read converts. The key records the choice,
so a cache file written while the images were decoded, holding re-encoded copies, is never served to
such a map. The SFT, teacher-distillation and self-distillation image maps (`prepare_vlm_dataset`) read
their images this way, and so do the SMPO and reward models' image maps.

`coordinated_map` and `coordinated_filter` do their own rank ordering, so they must never be nested
inside a main-first block ([Filesystem Handling](filesystem-handling.md#coordination-primitives)).

The JSON loader types a column whose dicts differ in keys as `Json`. For example, messages where one
turn carries `thinking` or `tool_calls` and another does not load as `List(Json)`, and each message
reads back with only its own keys. Tool-call `arguments` whose keys differ from row to row load as
`Json` inside the message struct. Such a value is stored as JSON text with its floats rounded to ten
decimal places, so the last digit may be off when it is read back: `1e-12` reads back as `0.0` and
`0.3` as `0.30000000000000004`. A string that is itself JSON text is loaded as the value it parses to,
so `"42"` loads as `42` and `"null"` as None. `datasets` picks the `Json` type from the first 10 MB of
the first file, so if a key difference first appears later, the load fails with
`DatasetGenerationError`.

`datasets` first tries the input column's feature for a column a map returns under the same name, and
a `Json` leaf accepts any value, so this never fails. Left to `datasets`, a rendered prompt over
`List(Json)` is stored as its characters, a dict is stored as its keys, and a string of JSON text
such as `"7"` reads back as the value it parses to.

A coordinated map retypes only input columns whose feature has a `Json` leaf
(`halo/data/pipeline/map_column_types.py`). A returned value whose lists and dicts match that feature down to its
`Json` leaves keeps that feature, so a string of JSON text at a leaf reads back unchanged. Any other value gets the
type `datasets` infers for it, under the column's name. Examples are a rendered string, a list of them over message
lists, and a dict over a list. Every other column is written as `datasets` writes it, so `"12"` returned over an
`int64` column reads back as `12`. A map with `features=` writes that schema instead, and a string of JSON text
returned at a `Json` leaf of it reads back unchanged too. So does one in a column the function reads but does not
return, which `datasets` alone would write back from the value the function read.

A `Json` column returned in both shapes raises a `TypeError` naming it, across workers and splits. A
returned None fits either shape, as does an empty list or a list of None next to other lists. A row
that omits the column keeps the input's value and counts as the feature's shape, even when that value
is an empty list. An input None counts as neither, except in a map given `input_columns`, whose
function never sees the row. Return one shape per column, or write the other values to a new column
name.

The other shape goes to a new column, whose type `datasets` fixes at the first batch a worker writes, which
is its first `writer_batch_size` rows (1,000 by default) or the first batch of a batched map. If that column
holds only None or empty lists there and the other shape after it, the map raises a `TypeError` that names
the column, though with more workers the same map can pass. Return that shape from the first row on, such as
`""` for a dropped prompt, or pass `features=` to such a map.

A column a map adds under a new name is typed the same way, by each worker from its own first rows. If a
message list is copied there, it takes the struct of the keys those rows hold. If messages have
different keys, or a key is null in all of one worker's first rows, the workers can then end up with
types that do not concatenate, or with a type that a later batch does not cast to.

Online GRPO's map writes the prompt messages to `conversation` under `features=`. A message list takes the
prompt column's own type, and a string becomes its one user turn, so each message keeps the keys it loaded
with at any worker count, and a value outside a `Json` field reads back as it loaded. A `Json` field is
encoded again, so text the JSON loader stored reads back the same, and text stored unrounded, as a string
column cast to `Json` holds it, comes back rounded as above. Where the prompt's type cannot hold the
`system_prompt` turn, as with content given as a list of parts, `conversation` is `List(Json)` and every float
in its messages is rounded the same way.

Environment GRPO's map pins its columns too. The prompt messages go under `prompt`: a message list keeps the
`prompt_field` column's type, a string becomes its one user turn of text, and a column of any other type goes
in as `List(Json)`. A renamed `answer_field` is copied to `answer` at that column's type, overwriting a row's
own `answer` unless `context_fields` names `answer`, in which case the row's `answer` is kept and the renamed column is dropped. The
context fields, and a row's own `answer` when nothing is copied over it, pass through as they loaded. A float
inside a struct-typed message stays exact, where `Json` would round it. The preference map that builds the
`generate_eval_examples` prompts returns no prompt column, only each pair's replies and its tokenized
generation prompt, so a dataset's own `prompt` column passes through as it loaded.

TRL's reward tokenize map writes `prompt + chosen` and `prompt + rejected` back into the reply columns.
When the prompt's messages carry a key or type that a reply column's struct lacks, the reward trainer
first retypes that reply column as `List(Json)` with `retype_reward_replies`. The values then read back
as they were loaded. A reply that the prompt's messages fit keeps its struct, as does a reply struct that
holds a float, bytes or date field, because TRL tokenizes the values it reads and `Json` would change
that field. TRL's map then types that column from each worker's first rows, as it types a new column, and
can fail the same ways.

The KTO trainer unpairs text `chosen`/`rejected` pairs itself, using TRL's own `extract_prompt` and `_unpair_row`.
Each worker unpairs its shard batch by batch, so the rows keep TRL's order at the worker count the rank maps with
(`dataset_num_proc`), and the KL completions pair neighboring rows of that order. On a pre-sharded corpus, a rank
other than the load rank maps with its `1/LOCAL_WORLD_SIZE` share
([`HALO_DATASET_NUM_PROC`](../reference/configuration-reference.md#environment-variables)), so its order is TRL's at
that smaller count.

The KTO trainer writes `prompt` at the prompt column's type, or at `chosen`'s type when the prompt is extracted.
It writes `completion` at the type both replies read back under: their shared struct, `large_string` for
`string` text beside `large_string` text, or `List(Json)` for message lists of two types. Two message lists have
different types when their messages have different keys, when one is a `LargeList` and the other a `List`, or
when one has string content and the other a list of parts. No type holds message lists of two types where either
holds a float, bytes or date field, and none holds text beside a message list. On those pairs
`reject_unpairable_replies` raises before the KTO script loads the model.

The DPO trainer extracts the prompts of message pairs that have no prompt column before TRL's
preparation, using TRL's own `extract_prompt`, in a map that writes `prompt` at `chosen`'s type, because
TRL's own map would type that column from each worker's rows. A pair whose replies share no leading
message raises here with that cause, where TRL's own preparation fails on its empty prompt.

Each of these maps is a collective. On a pre-sharded corpus, if some ranks' shards have reply columns
to retype, pairs to unpair or prompts to extract and others' do not, the other ranks rewrite their
shards unchanged, in step with the map. On text rows, the DPO trainer tokenizes TRL's text form itself
and passes message pairs to TRL's preparation, so if some ranks' shards have one form and others the
other, every rank raises.

The DPO trainer rewrites a split of image message pairs (`normalize_preference_split`) only when some
pair needs shaping. A filter runs first, which reads `prompt`, `chosen` and `rejected` alone and writes
only row indices, so a split whose pairs are already in the contract shape is left as stored and no map
writes its images to a new cache file. A split with any pair to shape is rewritten whole, its images
included, so the `datasets` cache needs room for a copy of each such split, including the test split.
The map also reads only the three message columns, so no image is decoded. On a pre-sharded corpus, a
rank whose shard holds TRL's text form beside ranks holding message pairs runs the filter and the map
in step and keeps its pairs as stored.

The map writes `prompt` under `features=`, with `chosen`'s type when the split has no prompt column or
only nulls in it, and the column's own type when it holds message lists. The type is a user turn of
text when the column holds strings, and `List(Json)` otherwise. So the messages keep their keys even
when they differ across rows, at any worker count.

A row with no prompt takes `chosen`'s leading turns. When `chosen`'s messages carry a key or a type that
the prompt's type lacks, `prompt` takes the type both read back under, `List(Json)` where their keys
differ. If no type holds both, as when the prompt's struct has a float field beside a key it lacks, a row
whose prompt comes from `chosen` fails the map's cast.

## Chat templates

```yaml
chat_template: "jinja-templates/qwen3/qwen3-instruct.jinja"  # file path or inline Jinja string
force_chat_template: true                                 # needed over a template the model ships, or the run raises

pad_token: "<|endoftext|>"
eos_token: "<|im_end|>"
bos_token: null
added_special_tokens:
  - "<special1>"

model_supports_system_role: false   # merge system message into first user message
```

The bundled templates live under `jinja-templates/<family>/`: stripped training templates (`*-instruct.jinja` for
single-turn, `*-multiturn.jinja` and `*-chat.jinja` for multi-turn) and verbatim upstream `*-native.jinja` templates
that include system messages, tools and thinking, for Qwen3, Qwen3.5/3.6, GLM and Ling. GPT-OSS has
`gpt-oss-harmony.jinja`, which is the upstream one with [two deviations](../models/gpt-oss.md#chat-template), and
`gpt-oss-multiturn.jinja`, the SFT form that terminates every assistant turn. Gemma 4 26B-A4B and 31B have
`gemma4-chat.jinja`. It is their hub template with two tool-row changes
([Gemma 4 → Tool-call rows](../models/gemma4.md#tool-call-rows)), and in every model turn it writes the closed thought
channel that the generation prompt writes. E2B and E4B keep their stock template
([Gemma 4 → Training chat template](../models/gemma4.md#training-chat-template)). Pin a native template whenever the
training render must match serving byte-for-byte.

A reply rendered for training has to start with the generation prompt the template writes before one, or every reply the run trains follows a prefix the served model never answers after. The row setups of SFT (text, tree and VLM rows), teacher and self-distillation, DPO, SMPO and KTO pairs, offline GRPO and both bakes check this. Each probes the template that renders its rows with one user turn and one reply under the template's defaults, and warns once per template on rank 0, naming both texts (`warn_if_reply_misses_generation_prompt`, `halo/data/chat_render.py`). The two texts differ under the Gemma 4 26B-A4B and 31B hub template with thinking off, its default. They also differ under the hub templates of GLM-4.7 and Nemotron 3.5 with thinking on, their default, where a reply that carries no reasoning renders the thinking-off form, and under Ring's with either value. The probe warns rather than refuses, because it renders under the template's defaults, and a run that trains the form of another switch value is right when it is served under that value.

`adopt_tokenizer_chat_template` writes the template to the tokenizer, and to its processor too for a
VLM run. A processor renders and saves with its own `chat_template`, so it controls both the VLM
rows and the exported `chat_template.jinja`. The same applies to `prepare_dataset.py --is_vlm` and
`patch_vocab.py --chat_template`.

A checkpoint that ships no template, such as a base release, renders a conversation only under `chat_template`.
Without it, the first row Halo renders raises (`render_chat_template`), naming `chat_template` and the raw-text path.
You can train on a raw corpus without a template once `prepare_dataset.py --mode text` has tokenized it
([Raw-text data preparation](../training-methods/pretraining.md#raw-text-data-preparation)). KTO rows, DPO image rows
and reward-model text rows raise transformers' message instead, because TRL renders them.

### Tool-call arguments

A tool call's `arguments` is a mapping or its JSON text, the latter being the OpenAI wire form. Halo parses the text
into the mapping, the way a serving engine parses a request's before rendering it, unless the chat template writes the
text as stored. `supports_wire_form_arguments` (`halo/data/chat_render.py`) renders one probe call both ways, once per
template and separately for a render that declares tools and one that does not (a tokenizer holding named templates
renders the first with its `tool_use` one). A row keeps its text where the template writes it verbatim (the bundled
`qwen3-native.jinja`, `ling-native.jinja` and `gpt-oss-harmony.jinja`), renders it as it renders the mapping
(`qwen3-multiturn.jinja` leaves calls out) or raises on the mapping alone. Every other template takes the mapping:

- One that writes a block per argument (Qwen3.5/3.6, Gemma 4, GLM native) raises on the text.
- One that applies `tojson` to it writes a quoted, escaped string.
- One that raises on both probes tells nothing, so it takes the mapping, as a serving engine would give it. Mistral
  v0.3's template checks a call id's length, and a single-turn template (the bundled `*-instruct` ones) refuses the multi-turn probe.

Parsing treats empty text as no arguments and raises on other text that is not a JSON object, including
under a single-turn template, whose render leaves the call out. Every text renderer applies this rule
(`resolve_template_conversation`): SFT (`conversation_field` rows, including self-distillation), preference
text (DPO and SMPO) and its generation-eval prompts, classification, the offline and online GRPO prompts,
the env-GRPO prompt-length probe and the generation CLIs' reward-model scoring (`encode_for_scoring`). KTO
and reward modeling, whose rows TRL templates itself, and a `source: reward_model` reward term
(`ServedRewardModel`) pass a call to the template as stored.

The VLM render (`render_vlm_text`, `halo/data/vlm_render.py`) applies this under the processor's own template to every
row it renders: SFT-VLM and VLM self-distillation rows, the `--is_vlm` bake, and the SMPO and Bradley-Terry reward image
rows. A VLM row's messages keep their content as written and every key beside their role and content (`tool_calls`,
`reasoning_content`, a tool reply's `tool_call_id` and `name`, as JSON text under `MESSAGE_FIELDS_KEY`) through the row
map's pinned schema, so a VLM row renders as the text path renders it, its image placeholders aside. A string content
reaches the template as that string, JSON text such as `"42"` included. Only under a template that writes no string
content, one looping over a content's parts as LLaVA's does, is it passed as one text part (`supports_string_content`,
probed once per template).

### Special-token ownership

Rendered chat-template text is tokenized with `tokenize_rendered` (`halo/data/chat_render.py`), which
probes each tokenizer once by tokenizing `""` with `add_special_tokens=True` to learn what its
post-processor adds. `bos_token` alone is not reliable, because gpt-oss and Bailing declare a nominal
BOS that their post-processor never emits, and Zaya appends a trailing `<|im_end|>` instead of
prepending BOS.

- A leading BOS is stripped from the rendered text only when the post-processor re-adds it, so
  specials appear exactly once and no BOS is forced onto a tokenizer that never emits one (gemma-4's
  template-emitted BOS is kept).
- Training rows keep any trailing specials the tokenizer appends, unless the render already ends
  with the same terminator sequence (Zaya), in which case the duplicate is stripped.
- They are always stripped from generation prompts (`for_generation=True`), so a prompt never ends
  with a turn terminator.
- The `offset_mapping` it returns indexes the text it was given. The prepended BOS covers the stripped BOS
  text, so a [cross-tokenizer](../training-methods/distillation/teacher-distillation.md#cross-tokenizer)
  teacher-distillation row covers every byte of the render.

This tokenization is used by SFT (runtime and offline), classification, reward-model scoring
(`encode_for_scoring`), teacher and self-distillation, and generation-eval prompts. The SMPO, text DPO and
offline-GRPO prompt paths use the same probe to prepend BOS only when the post-processor owns it.

`render_generation_prompt`, the prompt stage shared by the online and async GRPO scripts, applies
the same rule to the text it returns and measures `max_prompt_length` with the generation
tokenization the row will carry.
