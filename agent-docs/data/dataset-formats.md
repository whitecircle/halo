# Dataset Formats for Training Scripts

This page lists the columns each method needs. [Async GRPO with Environments](../training-methods/async-grpo/README.md)
takes `prompt`, and an `answer` column only when the environment grades against one.
[Distillation](../training-methods/distillation/README.md) uses the SFT format for teacher and self-distillation
(self-distillation adds a privileged-answer field), and the GRPO prompt/answer format for online SDPG.

Sources are S3, the HuggingFace Hub (including the `:config` and `@split` suffixes) or local paths.
[S3 Utilities](s3-utilities.md) has the resolution rules and caching.

## Splits and combining

Every dataset must have a `train` split, and loading raises with an `@split` suggestion if it
doesn't. If there is no `test` split, Halo uses a `validation` split as the test split. If there is
neither, it creates one by splitting off `test_size` from train, or by falling back to the first 100
samples.

Setting `test_size` on a dataset that is already split (it has a `test` split, or a `validation`
split treated as one) makes Halo concatenate train and test and re-split them, which loses your
original split. If you only want `test_size` to split one split, pin it with an `@split` suffix
(e.g. `openai/gsm8k:main@train`).

If a dataset is sharded or pre-processed, it already has its split from when it was prepared, so
`test_size` is ignored with a warning. A pre-processed dataset also has a fixed set of rows, so a
`dataset_ratio` below 1 raises.

You can also combine several datasets by passing lists. `dataset_ratio` is then the fraction of each
dataset to keep:

```yaml
dataset:
  - "s3://my-bucket/chat/v1/train"
  - "HuggingFaceH4/ultrachat_200k"
dataset_ratio:
  - 1.0
  - 0.5
```

The pipeline loads each source, drops any row where the conversation field is `None` or `[]`,
applies the ratio, normalizes the schema and concatenates.

Sources that don't have a `test` or `validation` split only contribute training rows. The corpus
test split is built from the sources that have one. If no source has one, the test split is a
placeholder cut from the corpus's own training rows. Set `test_size` to carve a held-out split out
of every source instead.

Before the ratios are applied, the entries are made to agree on the type of each column that every
train and test split carries, and of each declared render column (`_agree_column_types`,
`halo/data/sources/corpus.py`). When the splits type such a column differently, the ones that are
not of the common type are rewritten to that type with a cached coordinated map. Every value reads
back unchanged, and a `Json` value that an entry already holds keeps its stored text. If the entries
already agree, the corpus is not rewritten and keeps its cache files.

If a key inside such a column is null in every row of one entry (Arrow's `null` type), it takes the type
the other entries give it. Where the dicts in different entries have different keys, they become `Json`,
which matches how the JSON loader types dicts within a single file ([Dataset maps](#dataset-maps)). This
also happens in any place where one of the entries already holds `Json`. A file where only some of the
turns have a `thinking` key (`List(Json)`) can therefore be joined with a file where no turns have one,
and each message keeps only its own keys.

Two kinds of mismatch have no common type. The first is a `Json` join that would hold a value whose JSON
text doesn't read back as itself. Floats are values of this kind, because `datasets` reads the text `0.3`
back as `0.30000000000000004`, and so are bytes, dates, images and class labels. The second is two sides
with different types, such as a string and a list or an integer and a float. In either case the column
stays as each entry types it. The same happens to a whole column that is only nulls in one entry, while
the other entries agree on its type.

`_normalize_dataset_schema` keeps the intersection of the columns across the train and test of all the
datasets together. A column that is missing from any of the datasets, or still has a different type in one
of them, is dropped. There is no fixed allowlist.

There is one exception, the declared render columns. If a source is missing the declared
`conversation_field`, which is required in every entry, loading raises and names the source. A declared
`tools_field` or `reasoning_effort_field` can be missing from some entries, or present only as nulls. In
this case a column of nulls is added, with the type of the column in the entry that has it, so a mixed
corpus keeps its tools and levels.

If a declared column has no common type across the datasets (either across two entries, or across the train
and test of one entry), it raises as a type mismatch and names the datasets, rather than rendering the whole
corpus without the column.

When a ratio is applied, the rows to keep are drawn without replacement from
`numpy.random.default_rng(seed)` (PCG64). The seed is `42`, `+1` for the `test` split and stepped per
list entry, so every rank selects the same rows without exchanging anything.

Each entry is subset independently, and the results are concatenated. Nothing is deduplicated across
entries, so if you list the same source twice, it is drawn twice and any row that both draws keep is
included twice.

The fingerprint of the dataset records the seed and the resulting sizes, but not the set of rows, so a
change in the RNG API, the algorithm or the per-split seed would change the training corpus without
changing the fingerprint. `tests/cpu/data/test_dataset_ratio_seed.py` pins the exact selection, so that
can't happen unnoticed.

> [!WARNING]
> **A list disables sharded and pre-processed loading**
>
> Every entry of a `dataset:` list is loaded fully replicated on every rank, since passing the DP
> rank and size would double-shard a sharded entry. The pre-processed-dataset probe runs only for a
> single string path. To use a pre-processed or sharded dataset, point `dataset:` at one path.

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

`tools_field` and `reasoning_effort_field` get the same check for a single dataset. The second one is each
row's own level, rendered as the template's `reasoning_effort`
([Configuration Reference](../reference/configuration-reference.md#commonscriptarguments)).

Across a `dataset:` list, each raises only when no source has its column in either split. Otherwise it warns
and names the splits of each source that lack the column. A tool-use or effort-labeled corpus concatenated
with plain chat is a valid shape, and only the rows of the splits without the column render toolless or with
no level.

Pre-processed datasets skip these checks because their rows are already tokenized.

`reasoning_effort_field` is also refused at setup (`reject_unrendered_reasoning_effort`,
`halo/model_loading/tokenizer_setup.py`) when the chat template renders a conversation identically at no
level, `none`, `low`, `medium` and `high`, whether the conversation ends with an assistant turn or is left
open on the generation prompt. The hub Qwen3, Qwen3.5/3.6, GLM-4.7 and Gemma 4 templates do this. The bundled
`*-reasoning-effort.jinja` templates state the level
([Reasoning Budgets → Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)).

The probe reads the template that renders the rows. The text path uses the run's tokenizer. A VLM run uses its
processor on its own template, not the tokenizer it holds. An offline text bake uses its own tokenizer
([Pre-Processing](dataset-preparation.md)). A template that refuses a level it does not take (Mistral 4 `low`,
Qwen3.8 `high`) reads the level and passes. So does a template that reads the level in only one form (Command
A reads `none` in its generation prompt alone).

## SFT

```jsonl
{"prompt": [{"role": "user", "content": "What is machine learning?"}, {"role": "assistant", "content": "Machine learning is a subset of AI..."}]}
```

A multi-turn conversation goes in a single `prompt` list that contains all of its turns.

Tool-use rows keep the OpenAI message shape. An assistant turn has `tool_calls`, a `tool` turn has the
result, and `tools_field` names the column with the tool schemas. The `arguments` of a call can be a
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

Any image that is given as a file, in any of these forms, goes through the `datasets` `Image` column. That column turns the image upright according to its orientation tag. It reads the tag from the EXIF block, or, failing that, from a raw EXIF profile in a PNG or from XMP.

Because of that, an image embedded in a part is read upright the same way as an image in an image column. This holds in the map, in the offline bake and in the collator (`decode_image`, `halo/data/vlm_render.py`). A PIL Image not opened from a file is left as is.

The column's read raises if Pillow can read the tag but cannot write it back after turning the image. The read would raise again at collation, so the map turns the pixels by that orientation itself and stores them losslessly in a format described above. An image of this kind is therefore also read upright.

The column's read also raises if the image's metadata cannot be parsed by Pillow, for example an EXIF block with a broken header or a raw profile that is not hex. Pillow reads no orientation from such an image, so the map stores the pixels without turning them.

An image file whose pixels cannot be decoded, or that is missing, raises in the map.

A `{"bytes", "path"}` value that names a local file and holds no bytes is stored as that reference, as is a PIL Image opened from a file, which is how an `Image` column stores one. The file must stay readable for training, as it must for the source dataset. A value that names a remote file is fetched once, in the map, and stored, just as an `Image` column's own read fetches it.

Hub datasets that store their images in a separate column are trained through `images_field`, which injects that column into the first user turn. The paired `{user, assistant}` turns from the HuggingFaceM4 `texts` column are normalized to role/content messages ([SFT → Vision-language models](../training-methods/sft.md#vision-language-models)).

Audio rows carry bare `{"type": "audio"}` parts in the conversation and keep their clips in an `audios` column, one clip or a list of clips per row, which the parts take in order. A clip is either the bytes of a WAV file or a `{"path": ...}` dict naming the file, read relative to the working directory if the path is relative. JSON can't hold bytes, so a JSON-lines dataset names each clip by path:

```json
{"messages": [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "Who is upset?"}]}, {"role": "assistant", "content": "The second speaker."}], "audios": [{"path": "clips/0001.wav"}]}
```

Hub datasets can have an `Audio` column, or a list of them. Halo casts it to `Audio(decode=False)` during load, before any row is accessed, so the storage bytes or paths are read without torchcodec.

The clips stay WAV bytes in the row map. The collator then decodes each one and hands the batch's clips to the processor's `audio=` as a single list in row order (see `run_vlm_processor` in `halo/data/vlm_render.py`).

Path-backed WAVs are keyed by their contents in the map cache, so if you swap a WAV between runs, the affected split is refreshed even if the path is the same. Leave the clips as they are while dataset preparation runs.

One rank per input filesystem (the [load rank](filesystem-handling.md)) reads and hashes each path-backed clip on every run, cache hit or not, and the other ranks wait for its digest. On a presharded load, where each data-parallel rank holds other clips, every rank hashes its own.

At about 1.4 GiB/s on one core, 1,000 hours of 16 kHz mono audio (about 107 GiB) takes the hashing rank about 75 s before the first step. Inline WAV bytes in a binary column cost nothing here, since the dataset fingerprint already covers them. A hub `Audio` column whose clips carry their bytes still reads every clip to skip it, at about 4 GiB/s on one core from a warm page cache, so it takes about 26 s on that rank for the same 107 GiB, and more from a cold cache.

The row map refuses a clip that isn't a complete mono 16-bit PCM WAV file (`validate_wav_clip`), a number of audio parts that doesn't match the row's number of clips, and an audio part that carries its own source.

After that, the over-length filter refuses a clip whose rate is not the processor's `feature_extractor.sampling_rate`, because the feature extractor does not resample. It also refuses a clip longer than `audio_seq_length * audio_ms_per_token`, rather than relying on the processor to truncate it. Both the map and the filter raise before the first step.

The audio placeholder, and the markers that open and close the span of audio, are never trained on.

Audio is only trained through the raw VLM path, the one that SFT and distillation share (`prepare_vlm_dataset`, `VLMDataCollator`). The processor's feature extractor and the checkpoint's `audio_config` must both declare audio support, and that `audio_config` must project raw audio frames into the language model without an audio encoder, as is the case for Gemma 4 12B (see [Gemma 4 → Audio rows](../models/gemma4.md#audio-rows)). All other training methods and offline VLM preprocessing refuse a dataset with an `audios` column rather than drop the column or train its placeholders as text.

A run uses the VLM data path only if the checkpoint is multimodal and the run declares image or audio data (`is_vlm_run_across_ranks` in `halo/data/vlm_detection.py`). The model class is selected only from the checkpoint, so a natively multimodal checkpoint loads the multimodal class even on text-only rows, but it is trained with the text pipeline, including packing.

There are four ways for a run to declare media, any one of which is enough:

- `images_field` names the column that holds the images.
- The dataset has a column called `images`, `image` or `pixel_values`, and the map reads it as if
  `images_field` were set to that name.
- The dataset has an `audios` column.
- The column named by `conversation_field` contains `{"type": "image"}` content parts.

DPO declares by column only, because the preference scripts do not have a `conversation_field`.

If the parts of a column are a struct, the embedded-parts declaration is read from the Arrow schema of that column, which is typed over the whole split. The run is declared if the schema has a payload field for an image (`image`, `path`, `base64` or `url`), or a `datasets.Image` feature under any name. It does not matter which rows have images.

When the type does not say, every row the split shows is read, in any order, until the first image part is found. There are two kinds of column where that happens. One is a parts struct that has a `type` field but no payload field, where the `{"type": "image"}` placeholders can be in any row. The other is a conversation stored as JSON text, either as a string column or as a `datasets.Json` leaf in place of the conversation, a message, its content, a part or a part's `type`. `datasets` loads a JSONL file as `Json` when its parts or messages have different keys.

Arrow kernels select the rows that can contain an image part, and `conversation_carries_images` decides each of those rows, so a pattern match alone never declares a run.

Over 1M conversations that do not contain any images, the scan takes 0.8 to 1.3 s on one core of a Xeon Platinum 8559C. This is true whether the column is stored as `List(Json)` or as a string. In both cases the column is 1.25 GB. The higher end of the range is for text with more JSON syntax per byte.

The verdict is agreed across ranks, and any rank that declares images decides it.

Every rank probes a disjoint slice of a pre-sharded corpus. The slice is made of the rank's own rows and the Arrow schema that `datasets` inferred for the shard set that the rank owns.

If the ranks disagreed, the barrier on one path would meet the store wait on the other, so the probe runs one collective per call regardless of the answer.

Whether a checkpoint is multimodal is decided from its config by `is_vlm_model` (`halo/models/introspection/modality.py`). `probe_checkpoint` reads that config once on every rank, at the pinned revision.

There are two ways for a checkpoint to be multimodal. Either its `model_type` is registered under `AutoModelForImageTextToText` and the mapped class does not end in `ForCausalLM` (mistral4 and fuyu are registered there, but they decode text), or its config has a `vision_config`. This works for natively multimodal models (Qwen3.5/3.6, Gemma3/4, Mistral3) without needing a name list.

If transformers knows the config, it also settles the opposite case. A `model_type` that is in `CONFIG_MAPPING` and matches neither test is text-only, and the name is never looked at.

The name only comes into play if the config cannot be loaded (offline, or a raw weights directory without `config.json`), or if its `model_type` is not registered (e.g. remote code). It is then compared against a list of substrings: `-vl`, `vl-`, `vl2`, `llava`, `vision`, `pixtral`, `molmo`, `idefics`, `paligemma`, `cogvlm`, `minicpm-v`, `qwen3.5-` and `qwen3.6-`. Since these match mid-word, a path containing `revision` would be treated as a VLM. If the path is not under your control, pass an explicit config.

A conversation that contains an image part is refused by every text renderer (`reject_image_content`). That applies to SFT, preference prep (DPO/SMPO), Bradley-Terry reward prep, the GRPO generation-prompt renderer, generation eval, the text templater for offline GRPO, and classification. If the part were expanded into placeholder tokens with no pixels behind them, vision placeholders would be trained as text without an error. Use an image column on the dataset, or offline `--is_vlm` preprocessing instead.

Image or audio data of any declaration is also refused by a text checkpoint, rather than dropped.

An image part that has no payload is refused on the VLM path. Every path refuses video and `image_url` parts, because no collator passes them to a processor, and every path but the raw VLM path refuses audio parts. The text renderers also refuse any other non-text part (`input_image`, `input_text`). Depending on the template, that part would otherwise either render as a placeholder with no data behind it or disappear without any error. A `thinking` part is allowed, as the Mistral Small 4 and Command A+ templates write it as their reasoning block.

You cannot pack images, so packing and padding-free training are not supported on the VLM path. Offline pre-processing uses `--is_vlm`, but the image rows of the Qwen and Gemma 4 processors do not fit it, so those train through this runtime path ([SFT pre-processing](dataset-preparation.md)).

### Training rows on a chat server

vLLM 0.32.0 does not accept a training row's image part on `/v1/chat/completions`. It returns HTTP 400 with `Unsupported chat content part type: 'image'`.

The endpoint expects an image as `{"type": "image_url", "image_url": {"url": ...}}`. The URL can be an `http(s)` URL that the server downloads, a `data:` URI, or a `file://` path under the directory the server names in `--allowed-local-media-path`. A bare path is refused.

A row loaded through `datasets` has every key that any part of its column holds, so a text part looks like `{"type": "text", "image": null, "text": ...}`, and an image part has `"text": null` in it too.

vLLM passes the extra keys on a text part through to the template. Qwen3-VL's template renders a user or tool part that has an `image` key as an image, whether or not the value is null. If you convert the image parts in a row but leave the nulls in place, each user text part renders as one more image slot and its text is lost. The conversion must drop the null keys, as training does.

You can run the converter below anywhere Halo is installed. It drops null keys and rebuilds the messages the way training reads them. That includes a conversation stored as a JSON string, the `images` column and HuggingFaceM4 pairs.

Each image is written as a PNG `data:` URI in the same mode training decoded it in, except for a CMYK image, which PNG can't store and which is written as RGBA. When vLLM loads the URI, it gets the RGB pixels that Qwen3-VL's processor took from the same row in training, since both flatten transparency onto white. This works for every payload form above, and for RGBA, LA, L, P, 1-bit and CMYK images.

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

The converter applies the run's `system_prompt` and `model_supports_system_role` the same way a VLM run does. If the model has a system role, a row that opens with its own system turn keeps it and gets no prompt.

A run that declares no image data uses the text path. Without a system role, that path also folds a row's own system turn into the user turn that follows it.

vLLM 0.32.0's request model only accepts a tool call's `arguments` as JSON text, and it refuses a call that is missing an `id` or a `type`. The converter writes a mapping as JSON text. It also sends the content of an empty tool-call turn as null, because vLLM passes `""` to Qwen3-VL's template as one empty text part, which causes the template to write an extra newline. vLLM parses the text back into a mapping before the template is rendered, so the tool call is rendered the same way it was in training.

A row whose arguments are text that the template writes as stored ([Tool-call arguments](#tool-call-arguments)), such as compact JSON under Qwen3's template, is rendered on the server with `json.dumps` spacing instead.

vLLM converts a `thinking` part to a `text` part before the template renders, so the Mistral Small 4 and Command A+ templates render it on the server as plain text. An assistant turn's `reasoning` or `reasoning_content` key reaches the template under both names, and if a turn has both, the `reasoning` text is used. A `thinking` key is dropped.

## Preference (DPO/SMPO)

DPO and SMPO share the format below. Full history goes in `prompt`.

```jsonl
{"prompt": [{"role": "user", "content": "Capital of France?"}], "chosen": [{"role": "assistant", "content": "Paris, the largest city in France..."}], "rejected": [{"role": "assistant", "content": "France capital is Paris I think."}]}
```

Hub shape variants are normalized to this contract (`normalize_preference_row`, `halo/data/pipeline/preferences.py`).

Two turns match if they have the same role and content. A plain-string `prompt` becomes a user turn. When chosen and rejected repeat the prompt turns (ultrafeedback_binarized, the Tulu-3 mixtures), that prefix is stripped off them, so a string prompt is stripped only from a user turn whose content is that same string.

If the dataset has no `prompt` column (Skywork-Reward style), or the row's `prompt` is null or an empty list, the prompt is taken as the matching leading turns of chosen and rejected.

A pair that has no reply turn left once the prompt is stripped, or whose reply does not end on an assistant turn, raises as a mis-mapped dataset.

Pairs with an empty chosen or rejected reply are dropped from the train and test splits before any chat template is applied, regardless of template. This is logged as `Filtered out N/M examples`.

The reply is the last assistant turn. It is considered empty if its content is `None`, empty or blank, or if it only contains reasoning (`reasoning_content` or `thinking` chunks).

Against a real reply, an empty one teaches the model when to end the turn, rather than which reply is better. Mistral's templates also refuse to render such pairs.

This filter applies to DPO, SMPO and reward modeling, for text and image rows alike. A reply with tool calls but no content is kept. If a split is left with no pairs, the filter raises on every rank. An empty assistant turn before the last one is not checked, and KTO rows are not checked either.

On `allenai/llama-3.1-tulu-3-8b-preference-mixture`, the filter drops 940 of 272,898 pairs (25 chosen, 915 rejected). A checkpoint trained on a dataset with such pairs resumes on fewer rows and skips batches by index, so it continues on different rows than its run would have. [DPO → Resuming a precompute run](../training-methods/preference/dpo.md#resuming-a-precompute-run) explains how a `precompute_ref_log_probs` resume treats a changed row count.

Completions are rendered as `template(prompt + completion)` minus the rendered-prompt prefix, so strict chat templates like Qwen3.5's work and `prompt + chosen` always reconstructs the full conversation exactly. Text DPO and SMPO tokenize these strings themselves, and each completion is closed by the model's own turn terminator ([DPO → Text rows](../training-methods/preference/dpo.md#text-rows)).

The prompt is rendered with the template variable `turns_follow` set, because completions follow it. A template that renders the last turn of a conversation differently can then render the last turn of the prompt as the history it is in the whole conversation. Both shipped Gemma 4 templates do this ([Gemma 4 → Tool-call rows](../models/gemma4.md#tool-call-rows)). If a pair's full render still does not start with the prompt's render, it raises, quoting both renders where they diverge. Offline GRPO groups are split the same way.

A prompt that ends in an assistant turn raises this way under a template that opens the last assistant turn with an empty reasoning block and does not read `turns_follow`, as Qwen3's thinking templates do. Store such a prompt up to the user or tool turn before that assistant turn, and open each completion with that assistant turn.

- DPO needs a reference model
  ([DPO → Reference model](../training-methods/preference/dpo.md#reference-model)).
- SMPO is reference-model-free, and its VLM mode works on any multimodal model. It takes the same rows as the
  text version, with an optional `images` or `image` column added. The trainer normalizes the rows, so you can
  use the hub-shape variants. Images are processed at collation, in `DataCollatorForVLMSMPO`. Padding-free and
  CP are text-only ([SMPO → Vision-language](../training-methods/preference/smpo.md#vision-language)).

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

The format is the same as for preference data, and there is no pre-tokenization step. Rows go straight to `DistributedRewardTrainer`, a TRL `RewardTrainer`, which chat-templates and tokenizes `chosen`/`rejected` itself and trains the Bradley-Terry loss. Implicit-prompt datasets, where the shared leading turns are inside `chosen`/`rejected` (e.g. Skywork-Reward), therefore work with no `prompt` column. Rows over `max_length` are filtered out by the trainer, not truncated. `tools_field` is aliased onto the `tools` column the trainer renders.

CP is not supported, since pooling needs the complete sequence.

## Dataset maps

`dataset_num_proc` sets the number of worker processes for the map/filter operations. If it is not set,
Halo's maps use Halo's default, not one worker. The load rank of each input filesystem maps with the full
count while the other ranks on the node wait and read its cache; only on a pre-sharded per-rank dataset do
the waiting ranks compute concurrently, each with `max(1, count // LOCAL_WORLD_SIZE)` workers
([`HALO_DATASET_NUM_PROC`](../reference/configuration-reference.md#environment-variables)). In environment
GRPO dataset maps, a renamed `answer_field` overwrites `answer` unless `context_fields` names `answer`, in
which case the row's own `answer` is kept and the renamed `answer_field` is dropped. The field
`dataset_num_proc` is Halo's own on the SMPO, classification, distillation, offline GRPO, online GRPO and
environmental GRPO configs, and TRL's own on the remaining configs taken from TRL.

Trainer-side map/filter callables must be module-level functions that take their state through `fn_kwargs`,
never bound methods. At `num_proc > 1`, `datasets` ships the callable to the worker processes via dill,
which pickles the entire `self` of a bound method. That would pickle the model and, under EP, the
DeepEP/NCCL process groups, which are unpicklable, so the map dies partway through.

`reject_self_capturing_fn` enforces this at `coordinated_map` and `coordinated_filter`. Tunables that are
passed through `fn_kwargs` are also part of the cache key. Values that are read off `self` never reach it.

At `num_proc > 1`, both seams pickle the callable once per call, including its `fn_kwargs`, and every worker
task carries those bytes. Otherwise, `datasets` would pickle the callable into each task, one after another,
in the calling process, regardless of the size of the dataset. dill takes about 1.2 s per task for a captured
Qwen3 tokenizer and 3.6 s for Gemma 4.

The cache key is computed from the bare callable. So regardless of how many workers a rank uses for mapping,
every rank names the same cache file.

The cache key (`halo/data/pipeline/map_cache_key.py`) hashes the source of the callable itself, plus the
source of every first-party module-level function it calls by bare name. That is what makes a map run again
when you edit one of those functions. Helpers reached through a module attribute, and methods, are not part of
the key, so editing one of those reuses stale rows. Call helpers by bare name from your mapped function, from
a `functools.partial` of one, or from a builder closure.

Two kinds of map also hash the source of the `Json` typing described below. One is a map with no `features=`
over a dataset that has a `Json` column in any split, regardless of what the map returns. The other is a map
whose `features=` contain a `Json` leaf, regardless of what its dataset holds. Changing that typing re-runs
these maps on every split of such a dataset, and every other map keeps its cache files.

A `features=` schema is hashed as a whole, so a map that pins a column at another type will re-map.

When you use `coordinated_map(..., decode_images=False)`, the function receives each `Image` value in
its as-stored form, `{"bytes", "path"}`, so an image that it returns as received keeps its encoded
bytes.

You have to set `features=` for a map that does this, and `coordinated_map` raises without it. The
output would otherwise type the passed-on image column the same way the undecoded input is typed, and
every later reader would get those dicts. A column whose `Image` feature names a `mode` stays decoded,
because its read converts.

The choice is part of the cache key. A cache file written when the images were decoded, which contains
re-encoded copies, is therefore never served to such a map. The image maps of the SFT,
teacher-distillation and self-distillation datasets (`prepare_vlm_dataset`) use this mode, and so do the
image maps of the SMPO and reward models.

You must never nest `coordinated_map` or `coordinated_filter` inside a main-first block. They already
take care of their own rank ordering
([Filesystem Handling](filesystem-handling.md#coordination-primitives)).

If a column contains dicts with different keys, it is loaded as `Json` by the JSON loader. For
example, if one turn in your messages has `thinking` or `tool_calls` and another does not, then it is
loaded as `List(Json)`, and you get back each message with only the keys it has. The `arguments` of a
tool call can also have different keys from row to row, in which case they are loaded as `Json` inside
the message struct.

When a value is loaded as `Json`, it is stored as JSON text. The floats are rounded to ten decimal
places, so the last digit may be off when you read it back. For example, `1e-12` comes back as `0.0`
and `0.3` comes back as `0.30000000000000004`. If a string is itself JSON text, it is loaded as the
value that string parses to. So `"42"` is loaded as `42` and `"null"` is loaded as None.

`datasets` decides whether to use the `Json` type by looking at the first 10 MB of the first file. If
a key difference only shows up later, the load fails with a `DatasetGenerationError`.

If a map returns a column with the same name as an input column, `datasets` first tries to use the
input's feature for it. That never fails on a `Json` leaf, because the leaf accepts any value.

Left to `datasets`, a rendered prompt over `List(Json)` is stored as its characters, a dict is stored
as its keys, and a string of JSON text such as `"7"` reads back as the value it parses to.

A coordinated map only retypes the input columns whose feature contains a `Json` leaf (see
`halo/data/pipeline/map_column_types.py`). If the value you return has lists and dicts that match the column's
feature down to its `Json` leaves, the column keeps that feature, so a string of JSON text at a leaf reads
back unchanged. Otherwise the value gets the type that `datasets` infers for it, under the column's name.
Examples are a rendered string, a list of strings over a list of messages, and a dict over a list. Every other
column is written the way `datasets` writes it, so if you return `"12"` over an `int64` column, you get back
`12`.

If you set `features=`, the map writes that schema instead. A string of JSON text that you return at a `Json`
leaf of the schema also reads back unchanged. The same goes for one in a column that the function reads but
does not return, where `datasets` alone would write back the value the function read.

Return one shape per `Json` column, or write the other values to a new column name. If a column is
returned in both shapes, the map raises a `TypeError` that names it, even when the two shapes come
from different workers or different splits.

A returned None fits either shape, and so does an empty list or a list of None next to other lists. A
row that omits the column keeps its input value and counts as the feature's shape, even if that value
is an empty list. An input None counts as neither shape, unless the map is given `input_columns`, in
which case the function never sees the row.

The other shape goes to a new column, and the first batch a worker writes fixes the type `datasets` gives
that column. This is the worker's first `writer_batch_size` rows (1,000 by default), or the first batch of a
batched map. If the column holds only None or empty lists in that batch, and the map returns the other shape
after it, the map raises a `TypeError` that names the column. With more workers, the same map can pass.

To avoid the error, return that shape from the first row on, such as `""` for a dropped prompt, or pass
`features=` to the map.

The same typing applies to a column that a map adds under a new name, where each worker looks at its own first
rows. A message list you copy into it gets the struct of the keys those rows hold. If messages have different
keys, or a key is null in all of the first rows of a worker, the workers can then end up with types that do
not concatenate, or with a type that a later batch cannot be cast to.

In online GRPO, the map writes the prompt messages to `conversation` under `features=`. A message list takes
the prompt column's own type, and a string becomes its one user turn, so each message keeps the keys it was
loaded with, at any worker count. Values outside a `Json` field read back as they were loaded.

`Json` fields are encoded again, so text that the JSON loader stored comes back the same, but text that was
stored unrounded, as a string column cast to `Json` holds it, comes back rounded as above. If the prompt
column's type cannot hold the `system_prompt` turn, as when the content is given as a list of parts,
`conversation` is `List(Json)`, and every float in its messages is rounded the same way.

The map of environment GRPO also pins its columns. It puts the prompt messages under `prompt`, where a message list keeps the type of the `prompt_field` column and a string becomes its one user turn of text. A column of any other type goes in as `List(Json)`.

A renamed `answer_field` is copied to `answer` at the type of the renamed column. This overwrites the `answer` that is already in the row, unless `context_fields` names `answer`. In that case the row's `answer` is kept, and the renamed column is dropped. The context fields are kept as they loaded, and so is a row's own `answer` if nothing is copied over it. A float inside a struct-typed message stays exact, unlike with `Json`, which would round it.

The prompts for `generate_eval_examples` are built by the preference map, which returns no prompt column. It only returns the replies in each pair and the pair's tokenized generation prompt, so if the dataset has its own `prompt` column, it passes through as it loaded.

When TRL's reward map tokenizes, it writes `prompt + chosen` and `prompt + rejected` back into the reply
columns. If the messages in the prompt carry a key or type that's missing from the struct of a reply
column, the reward trainer first retypes that reply column as `List(Json)` via `retype_reward_replies`.
The values then read back as they were loaded.

A reply column keeps its struct if the messages in the prompt fit it, or if the struct itself holds a
float, bytes or date field, because TRL tokenizes the values it reads and `Json` would change such a
field. TRL's map then types that column based on the first rows seen by each worker, the same way it
types a new column, and it can fail in the same ways.

For text `chosen`/`rejected` pairs, the KTO trainer does the unpairing itself, using TRL's own
`extract_prompt` and `_unpair_row`. Each worker unpairs its shard batch by batch. This keeps the rows in TRL's
order at the worker count the rank maps with (`dataset_num_proc`), and the KL completions pair up neighboring
rows in that order. If you're using a pre-sharded corpus, a rank other than the load rank maps with its
`1/LOCAL_WORLD_SIZE` share
([`HALO_DATASET_NUM_PROC`](../reference/configuration-reference.md#environment-variables)), so its order is
TRL's at that smaller count.

The trainer writes `prompt` as the prompt column's type, or as `chosen`'s type if the prompt is extracted. For
`completion` it uses the type both replies read back as, which is their shared struct, `large_string` for
`string` text next to `large_string` text, or `List(Json)` for message lists of two types.

Two message lists have different types when their messages have different keys, one is a `LargeList` and the
other a `List`, or one has string content and the other a list of parts. No type can hold text next to a
message list, and none can hold message lists of two types where either contains a float, bytes or date field.
If your dataset has such pairs, `reject_unpairable_replies` raises before the KTO script loads the model.

If message pairs do not have a prompt column, the DPO trainer extracts their prompts before TRL's own
preparation. It uses TRL's `extract_prompt` in a map that writes `prompt` at the type of `chosen`,
because TRL's own map would type that column from the rows it saw on each worker. When the two replies
of a pair share no leading message, this step raises with that cause, while TRL's own preparation fails
on the empty prompt.

These maps are all collectives. On a pre-sharded corpus, some ranks' shards may have reply columns to
retype, pairs to unpair or prompts to extract while others do not. The ranks that have nothing to do
then rewrite their shards unchanged, in step with the map.

On text rows, the DPO trainer tokenizes TRL's text form itself and passes message pairs to TRL's
preparation, so if some ranks' shards have one form and some the other, every rank raises.

Splits of image message pairs are only rewritten (`normalize_preference_split`) if some pair needs
shaping. To find out, the DPO trainer first runs a filter that reads `prompt`, `chosen` and `rejected`
alone and writes only row indices. A split that already follows the contract is left as stored, and no
map writes its images to a new cache file. Any split with a pair that needs to be shaped is rewritten
whole, images included, so the `datasets` cache needs to hold a copy of each such split, including the
test split.

The map also reads only the three message columns, so no image is decoded. On a pre-sharded corpus, a
rank may have a shard of TRL's text form while the other ranks have message pairs. It then runs the
filter and map in step, and its pairs are kept as stored.

The map writes `prompt` under `features=`. If the split has no prompt column, or only nulls in it, the
type is `chosen`'s. The column's own type is used when it holds message lists, a user turn of text when
it holds strings, and `List(Json)` otherwise. That way the messages keep their keys even when they differ
from row to row, at any number of workers.

A row with no prompt takes its prompt from `chosen`'s leading turns. If the messages in `chosen` have a
key or a type that the prompt's type does not have, `prompt` gets the type that both can be read back
under, which is `List(Json)` if they have different keys. There may be no such type, as when the prompt's
struct has a float field beside a key it lacks. In that case, a row whose prompt comes from `chosen`
fails the map's cast.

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

The bundled templates are in `jinja-templates/<family>/`. The training templates are stripped down:
`*-instruct.jinja` for single turn, and `*-multiturn.jinja` or `*-chat.jinja` for multi-turn. The
`*-native.jinja` templates for Qwen3, Qwen3.5/3.6, GLM and Ling are the upstream ones, verbatim, and include
system messages, tools and thinking. Each one is only for its own family. Whenever the training render must
match serving byte-for-byte, pin the template that your model is served with.

There are two templates for GPT-OSS. `gpt-oss-harmony.jinja` is the upstream template with
[two deviations](../models/gpt-oss.md#chat-template), and `gpt-oss-multiturn.jinja` is the SFT form, which
terminates every assistant turn.

Gemma 4 26B-A4B and 31B have `gemma4-chat.jinja`. It is their hub template, with two changes to tool rows
([Gemma 4 → Tool-call rows](../models/gemma4.md#tool-call-rows)), and it also writes the closed thought
channel in every model turn, as the generation prompt does. E2B and E4B keep their stock template
([Gemma 4 → Training chat template](../models/gemma4.md#training-chat-template)).

A reply that is rendered for training has to begin with the generation prompt that the template writes before a reply. Otherwise, every reply the run trains on follows a prefix that the served model never answers after.

The row setups of SFT (text, tree and VLM rows), teacher and self-distillation, DPO, SMPO and KTO pairs, offline GRPO and both bakes all check this. Each one takes the template that renders its rows and renders one user turn and one reply with it, using the template's defaults. If the reply doesn't start with the generation prompt, it warns once per template on rank 0 and names both texts (`warn_if_reply_misses_generation_prompt`, in `halo/data/chat_render.py`).

Under the Gemma 4 26B-A4B and 31B hub template, the two texts differ with thinking off, which is its default. Under the hub templates of GLM-4.7 and Nemotron 3.5 they differ with thinking on, which is their default, because a reply that carries no reasoning renders in the thinking-off form. Under Ring's template they differ with either value.

This is a warning rather than a refusal because the probe renders under the template's defaults, and a run that trains the form of another switch value is right when it is served under that value.

The template is written to the tokenizer by `adopt_tokenizer_chat_template`, and into the processor too if
you're running a VLM. A processor renders and saves with its own `chat_template`, so it controls both the VLM
rows and the exported `chat_template.jinja`. The same is true for `prepare_dataset.py --is_vlm` and
`patch_vocab.py --chat_template`.

If a checkpoint doesn't ship a template, as with a base release, it can only render a conversation when you
pass `chat_template`. Without it, Halo raises on the first row it renders (`render_chat_template`), and the
message names `chat_template` and the raw-text path. A raw corpus can be trained on without a template, once
`prepare_dataset.py --mode text` has tokenized it
([Raw-text data preparation](../training-methods/pretraining.md#raw-text-data-preparation)). For KTO rows, DPO
image rows and reward-model text rows you get transformers' message instead, because TRL renders them.

### Tool-call arguments

A tool call's `arguments` is a mapping or its JSON text, which is the OpenAI wire form. Halo parses the text into the mapping, the same way a serving engine parses the arguments of a request before rendering it, unless the chat template writes the text as stored.

`supports_wire_form_arguments` (`halo/data/chat_render.py`) finds out by rendering one probe call both ways, once per template and separately for a render that declares tools and one that does not (a tokenizer holding named templates renders the first with its `tool_use` one). A row keeps its text where the template does one of three things. It writes the text verbatim (the bundled `qwen3-native.jinja`, `ling-native.jinja` and `gpt-oss-harmony.jinja`), renders it as it renders the mapping (`qwen3-multiturn.jinja` leaves calls out) or raises on the mapping alone. Every other template takes the mapping:

- One that writes a block per argument (Qwen3.5/3.6, Gemma 4, GLM native) raises on the text.
- One that applies `tojson` to it writes a quoted, escaped string.
- One that raises on both probes tells nothing, so it takes the mapping, as a serving engine would give it. Mistral v0.3's template checks a call id's length, and a single-turn template (the bundled `*-instruct` ones) refuses the multi-turn probe.

Parsing treats empty text as no arguments and raises on other text that is not a JSON object. It raises
even under a single-turn template, whose render leaves the call out. Every text renderer applies this rule
(`resolve_template_conversation`): SFT (`conversation_field` rows, including self-distillation), preference
text (DPO and SMPO) and its generation-eval prompts, classification, the offline and online GRPO prompts,
the env-GRPO prompt-length probe and the generation CLIs' reward-model scoring (`encode_for_scoring`). KTO
and reward modeling, whose rows TRL templates itself, and a `source: reward_model` reward term
(`ServedRewardModel`) pass a call to the template as stored.

The VLM render applies this to every row it renders: SFT-VLM and VLM self-distillation rows, the `--is_vlm`
bake, and the SMPO and Bradley-Terry reward image rows. It does so under the processor's own template
(`render_vlm_text`, `halo/data/vlm_render.py`).

A VLM row's messages keep their content as written, and keep every key next to their role and content
(`tool_calls`, `reasoning_content`, and `tool_call_id` and `name` on a tool reply) as JSON text under
`MESSAGE_FIELDS_KEY` through the row map's pinned schema. A VLM row therefore renders as the text path renders
it, apart from the image placeholders.

A string content goes to the template as that string, including JSON text like `"42"`. The one exception is a
template that writes no string content, one that loops over a content's parts as LLaVA's does. The template is
then given the string as one text part (`supports_string_content`, which is probed once per template).

### Special-token ownership

`bos_token` alone is not a reliable sign of what a tokenizer adds, because gpt-oss and Bailing both
declare a nominal BOS that their post-processor never emits, and Zaya's appends a trailing
`<|im_end|>` instead of prepending BOS. Halo therefore tokenizes rendered chat-template text with
`tokenize_rendered` (in `halo/data/chat_render.py`), which finds out what the post-processor adds by
tokenizing `""` with `add_special_tokens=True`, once per tokenizer.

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
