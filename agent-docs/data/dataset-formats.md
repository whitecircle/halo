# Dataset Formats for Training Scripts

Required columns per method. [Async GRPO with Environments](../training-methods/async-grpo/README.md) takes
`prompt`, plus an `answer` column only where the environment grades against one. For
[Distillation](../training-methods/distillation/README.md), teacher and self-distillation use the SFT format
(self-distillation adds a privileged-answer field), and online SDPG uses the GRPO prompt/answer format.

Sources are S3, the HuggingFace Hub (including the `:config` and `@split` suffixes) or local paths;
[S3 Utilities](s3-utilities.md) holds the resolution rules and caching.

## Splits and combining

A dataset must have a `train` split; loading raises otherwise (with an `@split` suggestion). With no
`test` split a `validation` split is read as the test split; with neither, Halo splits off
`test_size` from train, or falls back to the first 100 samples.

Setting `test_size` on an already-split dataset (a `test` split, or a `validation` read as one)
re-splits it: train and test are concatenated and re-divided, destroying the curated split. Pin the
split you want with `@split` to keep `test_size` splitting only that one (`openai/gsm8k:main@train`).

A sharded or pre-processed dataset carries the split decided at preparation time; `test_size` there
is ignored with a warning. A pre-processed dataset also fixed its rows, so a `dataset_ratio` below 1 raises.

Combine multiple datasets by passing lists; `dataset_ratio` is the per-dataset fraction kept:

```yaml
dataset:
  - "s3://my-bucket/chat/v1/train"
  - "HuggingFaceH4/ultrachat_200k"
dataset_ratio:
  - 1.0
  - 0.5
```

The pipeline loads each source, filters rows whose conversation field is `None` or `[]`,
ratio-subsets, normalizes the schema, and concatenates.

A source that ships neither a `test` nor a `validation` split contributes training rows only. The
corpus test split comes from the sources that ship one, and only a corpus where none does falls back
to a placeholder cut from its own train rows (set `test_size` to carve a held-out split from every
source instead).

Before the ratios apply, the entries agree on the type of each column every train and test split holds,
and of each declared render column (`_agree_column_types`, `halo/data/sources/corpus.py`). Where the
splits type such a column differently, the ones off the common type are rewritten under it by a cached
coordinated map. Every value reads back unchanged, and a `Json` value an entry already holds keeps its
stored text. A corpus whose entries already agree is not rewritten and keeps its cache files.

A key inside such a column that is null in every row of one entry (Arrow's `null` type) takes the other
entries' type. Dicts whose keys differ from one entry to another become `Json`, as the JSON loader types
them within one file ([Dataset maps](#dataset-maps)), and so does any place where one entry already holds
`Json`. So a file where only some turns carry `thinking` (`List(Json)`) joins a file whose turns never
do, and each message keeps only its own keys.

No common type exists where a `Json` join would hold a value whose JSON text does not read back as
itself, or between two different types such as a string and a list, or an integer and a float. Floats are
such values, since `datasets` reads the text `0.3` back as `0.30000000000000004`, and so are bytes,
dates, images and class labels. Such a column stays as each entry types it, as does a whole column that
one entry holds only as nulls while the other entries agree on its type.

`_normalize_dataset_schema` then keeps the intersection over train and test together: a column missing
from any dataset, or still typed differently across them, is dropped, with no fixed allowlist.

The declared render columns are the exception. A declared `conversation_field` must be in every
entry: a source without it raises, naming that source. `tools_field` and `reasoning_effort_field` may be
missing from some entries, or held as nulls only, which get a null-filled column of the carrying entry's
type, so a mixed corpus keeps its tools and levels. A declared column with no common type across the
datasets (two entries, or one entry's train and test) raises as a type mismatch naming them, rather than
rendering the whole corpus without it.

The rows a ratio keeps are drawn without replacement from `numpy.random.default_rng(seed)` (PCG64),
with seed `42`, `+1` for the `test` split and stepped per list entry, so every rank selects the same rows
with no exchange. Entries are subset independently and concatenated, with no cross-entry
dedup: the same source listed twice is drawn twice, and every row both draws keep lands twice.

The dataset fingerprint records the seed and the resulting sizes, never the row set, so a change of
RNG API, algorithm or per-split seed would swap the training corpus under an unchanged fingerprint.
`tests/cpu/data/test_dataset_ratio_seed.py` pins the exact selection to keep that a deliberate edit.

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

`conversation_field` must name a column the dataset actually carries: the loader checks the
`train`/`test` schemas at load and raises, naming the available columns. Without it a typo silently
no-ops the empty-conversation filter and surfaces much later as a `KeyError` inside the tokenizer map.

The check follows the script, not the YAML. SFT, both distillation scripts and the three
prompt-rendering GRPO scripts (offline, online, environmental) declare a conversation column, each with
its own default (`messages` for teacher distillation, `prompt` elsewhere), so a dataset without it
raises whether or not the YAML names one. Scripts that render no conversation (preference, reward,
classification, embedding) declare none and skip the check.

`tools_field` and `reasoning_effort_field` (each row's own level, rendered as the template's
`reasoning_effort`: [Configuration Reference](../reference/configuration-reference.md#commonscriptarguments))
are checked the same way for a single dataset. Across a `dataset:` list each raises only when no
source carries its column in either split, and otherwise warns, naming each source's splits without it.
A tool-use or effort-labeled corpus concatenated with plain chat is a legitimate shape: only the rows
of the splits without the column render toolless or with no level. Pre-processed datasets skip these
checks; their rows are already tokenized.

`reasoning_effort_field` is also refused at setup (`reject_unrendered_reasoning_effort`,
`halo/model_loading/tokenizer_setup.py`) under a chat template that renders a conversation alike at no level,
`none`, `low`, `medium` and `high`, whether closed by an assistant turn or open on its generation prompt. The hub
Qwen3, Qwen3.5/3.6, GLM-4.7 and Gemma 4 templates render so. The bundled `*-reasoning-effort.jinja` templates state the level
([Reasoning Budgets → Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)).

The template that renders the rows is probed: the run's tokenizer on the text path, a VLM run's processor on its own
template (not the tokenizer it holds), and the tokenizer of an offline text bake
([Pre-Processing](dataset-preparation.md)). A template refusing a level it does not take (Mistral 4 `low`, Qwen3.8
`high`) reads the level and passes, as does one reading it in one form only (Command A reads `none` in its generation
prompt alone).

## SFT

```jsonl
{"prompt": [{"role": "user", "content": "What is machine learning?"}, {"role": "assistant", "content": "Machine learning is a subset of AI..."}]}
```

Multi-turn: include all turns in the single `prompt` list.

Tool-use rows keep the OpenAI message shape: an assistant turn carries `tool_calls`, a `tool` turn its
result, and `tools_field` names the column of tool schemas. A call's `arguments` is a mapping or its JSON
text: [Tool-call arguments](#tool-call-arguments).

```yaml
conversation_field: "prompt"             # conversation column
system_prompt: null                      # optional system prompt to prepend
model_supports_system_role: true         # if false, merge system into first user message
train_on_completions_only: true          # train only on assistant responses
train_on_last_assistant_only: false      # train only on the LAST assistant message
assistant_message_template: "<|start_header_id|>assistant<|end_header_id|>\n\n"  # completion masking
```

The pipeline loads the rows, drops empty conversations, applies the chat template, tokenizes, drops sequences over `max_length` and optionally packs. Datasets load with `keep_in_memory=False`, so Arrow files are memory-mapped, not copied into RAM.

Offline tokenization, packing and sharding are optional: [SFT Dataset Pre-Processing](dataset-preparation.md).

## datatrove token folders

`token_sources` reads a folder that datatrove's `DocumentTokenizer` or `DocumentTokenizerMerger` wrote, flat, its files in name order (`halo/data/sources/token_shards.py`). Each non-empty `<name>.ds` needs two files beside it:

| File | Holds |
|---|---|
| `<name>.ds` | Token ids back to back, little-endian, with no header: 2 bytes each for a vocabulary of at most 65,536 ids, else 4 |
| `<name>.ds.index` | The end of every document in tokens, cumulative within the file, as little-endian `uint64` with no leading 0 |
| `<name>.ds.metadata` | First line `<tokenizer>\|<bytes per token>`, then the token count |

An empty `.ds` is skipped, as is everything else in the folder: the empty files a task with no input leaves, the merger's total `<name>.ds.metadata` with no `.ds` beside it, and `.ds.loss` masks, which no row reads. The token width comes from each file's metadata, and all files of one folder, and all folders of one run, must share it. How the folders train, mix and resume, and what a folder is refused for: [Pre-training](../training-methods/pretraining.md#training-from-datatrove-token-folders).

## SFT-VLM

Messages carry text and images:

```jsonl
{"prompt": [{"role": "user", "content": [{"type": "image", "image": "<image_data>"}, {"type": "text", "text": "What's in this image?"}]}, {"role": "assistant", "content": "A sunset over the ocean."}]}
```

The `image` field accepts: base64 data URI (`data:image/png;base64,...`), file path, PIL Image, raw bytes, or an `Image` column's `{"bytes", "path"}`. So do the transformers chat format's spellings of the part: `path`, `base64`, and `url` for a local path, `file://` or a `data:` URI. An `http(s)` URL in `url` is refused rather than downloaded. Text-only messages keep the plain `"content": str` form. A conversation stored as a JSON string parses the same as on the text path.

The map stores each image as the source encoded it, in the file's own bytes and format. The collator then decodes the source's pixels, and a JPEG or WebP is never compressed a second time. A file path is read in RGB, and a file whose pixels that conversion changes is stored as PNG. An image handed over already decoded, such as a PIL Image made in memory, is stored in a lossless format: PNG, a palette's transparency included, or TIFF for a mode other than 1, L, LA, P, RGB and RGBA.

Every image given as a file, in any of these forms, decodes through the `datasets` `Image` column, which turns an image upright by its orientation tag: the EXIF block's, or else one in a PNG's raw EXIF profile or in XMP. An image embedded in a part therefore reads upright as one in an image column does, in the map, the offline bake and the collator alike (`decode_image`, `halo/data/vlm_render.py`). A PIL Image not opened from a file is taken as it is. The column's read raises on a tag Pillow reads but cannot write back after turning the image, and would raise again at collation, so the map turns the pixels by that orientation itself and stores them losslessly as above: such a file reads upright too. The read also raises on metadata Pillow cannot parse, such as an EXIF block with a broken header or a raw profile that is not hex. Pillow reads no orientation from such a file, and the map stores its pixels unturned. A file whose pixels do not decode, or that is missing, raises in the map.

A `{"bytes", "path"}` value that names a local file and holds no bytes is stored as that reference, and so is a PIL Image opened from a file, as an `Image` column stores one; the file must stay readable for training, as it must for the source dataset. A value that names a remote file is fetched once, in the map, and stored, as an `Image` column's own read fetches it.

Hub datasets that store images in a separate column train via `images_field`, which injects the column into the first user turn. The paired `{user, assistant}` turn shape of the HuggingFaceM4 `texts` column is normalized to role/content messages ([SFT → Vision-language models](../training-methods/sft.md#vision-language-models)).

Audio rows leave bare `{"type": "audio"}` parts in the conversation and hold their clips in an `audios` column, one clip or a list of them per row, which the parts take by order. A clip is a WAV file's bytes, or a `{"path": ...}` dict naming the file, read relative to the working directory where the path is relative. JSON cannot hold bytes, so a JSON-lines dataset names each clip by path:

```json
{"messages": [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "Who is upset?"}]}, {"role": "assistant", "content": "The second speaker."}], "audios": [{"path": "clips/0001.wav"}]}
```

A hub `Audio` column, or a list of them, is cast to `Audio(decode=False)` at load, before any row access, so its storage bytes or paths are read without torchcodec. The row map keeps the clips as WAV bytes, and the collator decodes each one and hands the batch's clips to the processor's `audio=` as one list in row order (`run_vlm_processor`, `halo/data/vlm_render.py`).

The map cache keys path-backed WAVs by their contents. Replacing a WAV between runs refreshes the affected split even if its path does not change. Keep the clips stable while dataset preparation runs. One rank per input filesystem, the [load rank](filesystem-handling.md), reads and hashes each path-backed clip on every run, cache hit or not, and the other ranks wait for its digest. On a presharded load, where each data-parallel rank holds other clips, every rank hashes its own. At about 1.4 GiB/s on one core, 1,000 hours of 16 kHz mono audio (about 107 GiB) takes the hashing rank about 75 s before the first step. Inline WAV bytes in a binary column cost nothing here, as the dataset fingerprint already covers them. A hub `Audio` column whose clips carry their bytes still reads every clip to skip it, at about 4 GiB/s on one core from a warm page cache, so the same 107 GiB takes that rank about 26 s, and more from a cold cache.

The row map refuses a clip that is not a complete mono 16-bit PCM WAV file (`validate_wav_clip`), a part count that differs from the row's clip count and an audio part carrying a source of its own. The over-length filter then refuses a clip at another rate than the processor's `feature_extractor.sampling_rate`, since the feature extractor does not resample, and one longer than `audio_seq_length * audio_ms_per_token`, rather than relying on processor truncation. Both raise before the first step. The audio placeholder and the markers opening and closing its span never train.

Audio trains only on the raw VLM path SFT and distillation share (`prepare_vlm_dataset`, `VLMDataCollator`). Both the processor's feature extractor and the checkpoint's `audio_config` must declare audio support, and that `audio_config` must project raw frames into the language model with no audio encoder, as Gemma 4 12B's does ([Gemma 4 → Audio rows](../models/gemma4.md#audio-rows)). Every other training method and offline VLM preprocessing refuse an `audios` column rather than dropping it or training its placeholders as text.

A run takes the VLM data path only when both halves agree (`is_vlm_run_across_ranks`, `halo/data/vlm_detection.py`): the checkpoint is multimodal, and the run declares image or audio data. The model class follows the checkpoint alone, so a natively-multimodal checkpoint carrying text-only rows loads its multimodal class but trains through the text pipeline, packing included.

A run declares media in any one of four ways:

- `images_field` names the column.
- The dataset carries an `images`, `image` or `pixel_values` column, which the map reads as if named.
- The dataset carries an `audios` column.
- The `conversation_field` column embeds `{"type": "image"}` content parts.

The preference scripts have no `conversation_field`, so DPO declares by column only.

The embedded-parts declaration is read from the column's Arrow schema where the parts are a struct, typed over the whole split. An image payload field (`image`, `path`, `base64` or `url`), or a `datasets.Image` feature under any name, therefore declares the run no matter which rows carry images.

Where the type leaves it open, every row the split shows is read, in any order, up to the first image part. That covers a parts struct with a `type` field and no payload field, whose `{"type": "image"}` placeholders can sit on any row. It also covers a conversation stored as JSON text: a string column, or a `datasets.Json` leaf where the conversation, a message, its content, a part or a part's `type` sits. `datasets` loads a JSONL file whose parts or messages differ in keys as `Json`.

Arrow kernels pick the rows that can hold an image part, and `conversation_carries_images` decides each row they pick, so a pattern match alone never declares a run. Over 1M conversations with no image, 1.25 GB stored as `List(Json)` or as a string column, the scan takes 0.8 to 1.3 s on one core of a Xeon Platinum 8559C. Text with more JSON syntax per byte sits at the top of that range.

The verdict is agreed across ranks, and any rank that declares images decides it. On a pre-sharded corpus every rank probes a disjoint slice: its own rows, and the Arrow schema `datasets` inferred for its own shard set. A split verdict would pair one arm's barrier against the other's store wait, so the probe runs one collective per call whatever the answer.

The checkpoint half is `is_vlm_model` (`halo/models/introspection/modality.py`), judged on the config that `probe_checkpoint` reads once on every rank at the pinned revision. A checkpoint is multimodal with a `model_type` registered under `AutoModelForImageTextToText` whose mapped class does not end in `ForCausalLM` (mistral4 and fuyu are registered there but decode text), or a config carrying a `vision_config`. This covers natively-multimodal models (Qwen3.5/3.6, Gemma3/4, Mistral3) with no name list. A config transformers knows decides both ways: a `model_type` present in `CONFIG_MAPPING` that matches neither test is text-only, and the name is never consulted.

The name decides only when the config cannot load (offline, or a raw weights dir without `config.json`) or its `model_type` is unregistered (remote code). It is matched against substring hints: `-vl`, `vl-`, `vl2`, `llava`, `vision`, `pixtral`, `molmo`, `idefics`, `paligemma`, `cogvlm`, `minicpm-v`, `qwen3.5-` and `qwen3.6-`. The hints match mid-word (a path containing `revision` reads as a VLM), so pass an explicit config where the path is uncontrolled.

Every text renderer refuses a conversation carrying an image part (`reject_image_content`): SFT, preference prep (DPO/SMPO), Bradley-Terry reward prep, the GRPO generation-prompt renderer, generation eval, offline GRPO's text templater and classification. Expanding the part into placeholder tokens with no pixels behind them would train vision placeholders as text in silence. The escape is an image column on the dataset, or offline `--is_vlm` preprocessing. A text checkpoint refuses image or audio data of any declaration rather than drop it.

The VLM path refuses an image part with no payload, and every path refuses video and `image_url` parts, which no collator hands a processor, and audio parts outside that raw VLM path. The text renderers refuse any other non-text part too (`input_image`, `input_text`): by template it renders as a placeholder with no data behind it, or vanishes with no error. A `thinking` part passes, as the Mistral Small 4 and Command A+ templates write it as their reasoning block.

Limitations: packing and padding-free training are not supported on the VLM path (images cannot be packed). Offline pre-processing uses `--is_vlm`, which the Qwen and Gemma 4 processors' image rows do not fit, so those train through this runtime path; see [SFT pre-processing](dataset-preparation.md).

### Training rows on a chat server

vLLM 0.32.0's `/v1/chat/completions` answers a training row's image part with HTTP 400 (`Unsupported chat content part type: 'image'`). It takes an image as `{"type": "image_url", "image_url": {"url": ...}}`, where the URL is an `http(s)` URL the server downloads, a `data:` URI, or a `file://` path under the directory the server names in `--allowed-local-media-path`. A bare path is refused.

A row loaded through `datasets` carries every key that any part of its column holds, so a text part reads `{"type": "text", "image": null, "text": ...}` and an image part gains `"text": null`. vLLM passes a text part's extra keys on to the template, and Qwen3-VL's template renders a user or tool part that holds an `image` key as an image, null or not. A row whose image parts are converted and whose nulls are kept therefore renders each user text part as one more image slot, with its text gone. The conversion has to drop null keys too, as training does.

This converter runs wherever Halo is installed. It rebuilds the messages as training reads them, from a conversation stored as a JSON string, the `images` column and HuggingFaceM4 pairs too, and drops null keys. It writes each image as a PNG `data:` URI in the mode training decoded it in, and a CMYK image, which PNG cannot hold, as RGBA. On every payload form above, and for RGBA, LA, L, P, 1-bit and CMYK images, vLLM loads from the URI the RGB pixels that Qwen3-VL's processor took from the same row in training, since both flatten transparency onto white:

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

The converter applies the run's `system_prompt` and `model_supports_system_role` as a VLM run does. Where the model has a system role, a row that opens with its own system turn keeps it and takes no prompt. A run that declares no image data takes the text path, which without the system role also folds a row's own system turn into the user turn after it.

vLLM 0.32.0's request model takes a tool call's `arguments` only as JSON text, and refuses a call without `id` or `type`. The converter writes a mapping as JSON text. It also sends an empty tool-call turn's content as null, because vLLM passes `""` to Qwen3-VL's template as one empty text part, after which the template writes an extra newline. vLLM parses the text back into the mapping before the template renders, so the call renders as in training. A row whose arguments are text the template writes as stored ([Tool-call arguments](#tool-call-arguments)), such as compact JSON under Qwen3's template, renders on the server with the spacing of `json.dumps` instead.

vLLM turns a `thinking` part into a `text` part before the template renders, so the Mistral Small 4 and Command A+ templates render it on the server as plain text. An assistant turn's `reasoning` or `reasoning_content` key reaches the template under both names, with the `reasoning` text where a turn holds both, and a `thinking` key is dropped.

## Preference (DPO/SMPO)

DPO and SMPO share the format below; full history goes in `prompt`.

```jsonl
{"prompt": [{"role": "user", "content": "Capital of France?"}], "chosen": [{"role": "assistant", "content": "Paris, the largest city in France..."}], "rejected": [{"role": "assistant", "content": "France capital is Paris I think."}]}
```

Hub shape variants normalize to this contract (`normalize_preference_row`, `halo/data/pipeline/preferences.py`). Two turns match when their role and content are equal. A plain-string `prompt` becomes a user turn. Chosen/rejected that repeat the prompt turns (ultrafeedback_binarized, the Tulu-3 mixtures) have that prefix stripped, so a string prompt is stripped only from a user turn whose content is that same string. A missing `prompt` column (Skywork-Reward style), or a row whose `prompt` is null or an empty list, takes the matching leading turns of chosen/rejected as its prompt. A pair with no reply turn left once the prompt is stripped, or whose reply does not end on an assistant turn, raises as a mis-mapped dataset.

A pair whose chosen or rejected reply is empty is dropped from the train and test splits before any chat template sees it, whatever the template, with a `Filtered out N/M examples` line. A reply, the last assistant turn, counts as empty when its content is `None`, empty or blank, or it holds only reasoning (`reasoning_content` or `thinking` chunks). Against a real reply such a pair teaches when to end the turn, not which reply is better, and Mistral's templates refuse to render it.

The filter covers DPO, SMPO and reward modeling, text and image rows alike. A reply holding tool calls and no content is kept. A split left with no pairs raises on every rank. An empty assistant turn before the last one is not checked, nor are KTO's rows.

On `allenai/llama-3.1-tulu-3-8b-preference-mixture` the filter drops 940 of 272,898 pairs (25 chosen, 915 rejected). A checkpoint trained on a dataset with such pairs resumes on fewer rows and skips batches by index, so it continues on other rows than its run would have. How a `precompute_ref_log_probs` resume treats a changed row count: [DPO → Resuming a precompute run](../training-methods/preference/dpo.md#resuming-a-precompute-run).

Completions are rendered as `template(prompt + completion)` minus the rendered-prompt prefix, so strict chat templates (Qwen3.5) work and `prompt + chosen` always reconstructs the full conversation exactly. Text DPO and SMPO tokenize those strings themselves, each completion closed by the model's own turn terminator ([DPO → Text rows](../training-methods/preference/dpo.md#text-rows)).

The prompt renders with the template variable `turns_follow` set, as completions follow it, so a template that renders a conversation's last turn otherwise can render the prompt's last turn as the history it is in the whole conversation; both shipped Gemma 4 templates do ([Gemma 4 → Tool-call rows](../models/gemma4.md#tool-call-rows)). A pair whose full render still does not start with the prompt's render raises, quoting both renders where they part; offline GRPO groups split the same way. A prompt that ends in an assistant turn meets this under a template that opens the last assistant turn with an empty reasoning block and reads no `turns_follow`, as Qwen3's thinking templates do: store such a prompt up to the user or tool turn before that assistant turn, and open each completion with it.

- DPO requires a reference model ([DPO → Reference model](../training-methods/preference/dpo.md#reference-model)).
- SMPO is reference-model-free. Its VLM mode (any multimodal model; the trainer normalizes rows itself, so hub-shape
  variants work) takes the same rows plus an optional `images`/`image` column. `DataCollatorForVLMSMPO` processes
  images at collation, and padding-free and CP are text-only
  ([SMPO → Vision-language](../training-methods/preference/smpo.md#vision-language)).

Which parallelism axes each trainer takes: [Trainer compatibility](../reference/trainer-architecture.md#trainer-compatibility).

An `images`/`image` column routes vision DPO and KTO to TRL's vision collators, which read each row as it is. The DPO trainer first shapes image message pairs as above ([Dataset maps](#dataset-maps)). Pairs in TRL's text form, all three columns strings, stay as stored. Vision KTO takes unpaired rows only ([KTO → Vision-language](../training-methods/preference/kto.md#vision-language)). Modality routing keys on the dataset, so a natively-multimodal model with text-only preference data trains through the normal text pipeline.

Reference-model shapes for vision rows: [DPO → Vision-language](../training-methods/preference/dpo.md#vision-language).

## Offline GRPO

```jsonl
{"prompt": [{"role": "user", "content": "Write a haiku about programming."}], "completions": [[{"role": "assistant", "content": "Code flows like water..."}], [{"role": "assistant", "content": "print hello world"}]], "rewards": [0.95, 0.23]}
```

- Variable group sizes allowed (1 to 1000+ completions per prompt).
- Provide one reward per completion. A length mismatch raises `ValueError` naming the offending row.
- Each group's rewards become group-relative advantages via `advantage_method`.
- On a multimodal checkpoint, image parts in `prompt` or an `images` column make an image run; images in a completion raise ([Offline GRPO → Images](../training-methods/grpo/offline.md#images)).

Config in `OfflineGRPOConfig` (`halo/configs/grpo_offline.py`); defaults: [Offline GRPO → Configuration](../training-methods/grpo/offline.md#configuration).

Full-fine-tune KL runs need a finite, unsharded dataset ([Offline GRPO → Reference model](../training-methods/grpo/offline.md#reference-model)).

## Classification

Single-label uses a string; multi-label uses a list. The row carries a `prompt` conversation, or a raw text column named by `text_field`, such as imdb's `text`, which is wrapped as one user turn:

```jsonl
{"prompt": [{"role": "user", "content": "Best purchase ever!"}], "label": "positive"}
{"text": "A romantic comedy about time travel.", "label": ["comedy", "romance", "sci-fi"]}
```

Label-set rules, `-1` included: [Classification → Dataset](../training-methods/classification.md#dataset).

```yaml
dataset: "path/to/classification/dataset"
text_field: text   # only when rows have no 'prompt' conversation
max_length: 2048
```

CP is not supported, since pooling needs the complete sequence.

## Reward modeling

Same format as preference data. There is no pre-tokenization pass: the rows go straight to
`DistributedRewardTrainer`, a TRL `RewardTrainer`, which chat-templates and tokenizes
`chosen`/`rejected` itself and trains the Bradley-Terry loss. Implicit-prompt datasets (shared
leading turns inside `chosen`/`rejected`, e.g. Skywork-Reward) therefore work with no `prompt`
column. Rows over `max_length` are filtered by the trainer, not truncated. `tools_field` is aliased onto the `tools` column the trainer renders.

CP is not supported, since pooling needs the complete sequence.

## Dataset maps

`dataset_num_proc` sets the map/filter worker processes: Halo's field on the SMPO, classification,
distillation, offline GRPO, online GRPO and environmental GRPO configs, TRL's own on the remaining
configs taken from TRL. Unset, Halo's maps run Halo's default, not one worker; how that default is
derived and how ranks share it:
[`HALO_DATASET_NUM_PROC`](../reference/configuration-reference.md#environment-variables).

Trainer-side map/filter callables must be module-level functions taking their state through
`fn_kwargs`, never bound methods. At `num_proc > 1` `datasets` ships the callable to worker
processes through dill, which pickles a bound method's whole `self`: the model, and under EP the
DeepEP/NCCL process groups (unpicklable, so the map dies mid-pass).

`reject_self_capturing_fn` enforces this at `coordinated_map` / `coordinated_filter`. Passing
tunables through `fn_kwargs` also puts them in the cache key, which values read off `self` never
reach.

At `num_proc > 1` both seams pickle the callable once per call, its `fn_kwargs` bound, and every
worker task carries those bytes. `datasets` otherwise pickles the callable into each task one after
another in the calling process, whatever the dataset size: about 1.2 s of dill per task for a captured
Qwen3 tokenizer, 3.6 s for Gemma 4. The key reads the bare callable, so every rank names the same cache
file whatever worker count it maps with.

The key (`halo/data/pipeline/map_cache_key.py`) hashes the callable's source plus the source of every
first-party module-level function it calls by bare name, so editing such a helper re-maps. A helper
reached as a module attribute or a method stays out of the key, and editing it reuses stale rows: call
helpers by bare name from a mapped function, a `functools.partial` of one, or a builder closure. A map
with no `features=` over a dataset with a `Json` column in any split also hashes the source of the
`Json` typing described below, whatever the map returns, and so does a map whose `features=` hold a
`Json` leaf, whatever its dataset holds. A change to that typing maps those once more, every split of
such a dataset. Every other map keeps its cache files. A `features=` schema enters the key whole, so a
map that pins a column at another type maps again.

`coordinated_map(..., decode_images=False)` gives the function each `Image` value as stored,
`{"bytes", "path"}`, so an image it returns as handed keeps its encoded bytes. Such a map pins
`features=`, and `coordinated_map` raises without it: unpinned, the output would type a passed-on image
column as the undecoded input does and hand every later reader those dicts. A column whose `Image`
feature names a `mode` stays decoded, since its read converts. The key records the choice, so a cache
file written while the images were decoded, holding re-encoded copies, is never served to such a map.
The SFT, teacher-distillation and self-distillation image maps (`prepare_vlm_dataset`) read their images
this way, and so do the SMPO and reward models' image maps.

`coordinated_map` and `coordinated_filter` carry their own rank ordering and must never be nested in
a main-first block ([Filesystem Handling](filesystem-handling.md#coordination-primitives)).

The JSON loader types a column whose dicts differ in keys as `Json`. Messages where one turn carries
`thinking` or `tool_calls` and another does not load as `List(Json)`, and each message reads back with
only its own keys. Tool-call `arguments` whose keys differ from row to row load as `Json` inside the
message struct. Such a value is stored as JSON text with its floats rounded to ten decimal places, and
read back off in the last digit: `1e-12` reads back as `0.0`, and `0.3` as `0.30000000000000004`. A
string that is itself JSON text loads there as the value it parses to, `"42"` as `42` and `"null"` as
None.
`datasets` picks the `Json` type from the first 10 MB of the first file, so a key difference that
first shows later fails the load with `DatasetGenerationError`.

`datasets` first tries the input column's feature for a column a map returns under the same name, and
a `Json` leaf takes any value, so that try never fails. Left to `datasets`, a rendered prompt over
`List(Json)` is stored as its characters and a dict as its keys, and a string of JSON text such as
`"7"` reads back as the value it parses to.

A coordinated map retypes only input columns whose feature holds a `Json` leaf
(`halo/data/pipeline/map_column_types.py`). A returned value whose lists and dicts match that feature
down to its `Json` leaves stays under it, and a string of JSON text at a leaf reads back unchanged. Any
other value takes the type `datasets` infers for it, under the column's name: a rendered string, a list
of them over message lists, a dict over a list. Every other column is written as `datasets` writes it,
so `"12"` returned over an `int64` column reads back as `12`. A map given `features=` writes that
schema instead, and a string of JSON text returned at a `Json` leaf of it reads back unchanged too. So
does one in a column the function reads and does not return, which `datasets` alone writes back from
the value the function read.

A `Json` column returned in both shapes raises a `TypeError` that names it, across workers and splits.
A returned None fits either shape, and so does an empty list or a list of None beside other lists. A
row that leaves the column out keeps the input's value and counts as the feature's shape, even when
that value is an empty list. An input None counts as neither, except in a map given `input_columns`,
whose function never sees the row. Return one shape per column, or write the other values under a new
column name.

The other shape goes to a new column, whose type `datasets` fixes at the first batch a worker writes:
its first `writer_batch_size` rows, 1,000 by default, or the first batch of a batched map. A column that
holds only None or empty lists there and the other shape after it raises a `TypeError` that names it,
though at more workers the same map can pass. Return that shape from the first row on, such as `""` for
a dropped prompt, or pass `features=` to such a map.

A column a map adds under a new name is typed the same way, by each worker from its own first rows. A
message list copied there takes the struct of the keys those rows hold. Messages whose keys differ, or a
key that is null in all of one worker's first rows, then give the workers types that do not concatenate,
or a type that a later batch does not cast to.

Online GRPO's map writes the prompt messages to `conversation` under `features=`: a message list in
the prompt column's own type, a string as its one user turn. So each message keeps the keys it loaded
with at any worker count, and a value outside a `Json` field reads back as it loaded. A `Json` field is
encoded again: text the JSON loader stored reads back the same, and text stored unrounded, as a string
column cast to `Json` holds it, comes back rounded as above. Where the prompt's type cannot hold the
`system_prompt` turn, as with content given as a list of parts, `conversation` is `List(Json)` and
every float in its messages is rounded so.

Environment GRPO's map pins its columns too. The prompt messages go under `prompt`: a message list at
the `prompt_field` column's type, a string as its one user turn of text, and a column of any other type
as `List(Json)`. A renamed `answer_field` is copied to `answer` at that column's type, over a row's own
`answer`, unless `context_fields` names `answer`: that column then stays and the renamed one is dropped.
The context fields, and a row's own `answer` where nothing is copied over it, pass through as they
loaded. A float inside a struct-typed message stays exact, which `Json` would round. The preference map
that builds the `generate_eval_examples` prompts returns no prompt column, only each pair's replies and
its tokenized generation prompt, so a dataset's own `prompt` column passes through as it loaded.

TRL's reward tokenize map writes `prompt + chosen` and `prompt + rejected` back into the reply columns.
Where the prompt's messages carry a key or a type that a reply column's struct lacks, the reward trainer
first retypes that reply column as `List(Json)` with `retype_reward_replies`. Each value reads back as it
loaded. A reply that the prompt's messages fit keeps its struct. So does a reply struct holding a float,
bytes or date field, because TRL tokenizes the values it reads and `Json` would change that field. TRL's
map then types that column from each worker's first rows, as it types a new column, and can fail the
same ways.

The KTO trainer unpairs text `chosen`/`rejected` pairs itself, with TRL's own `extract_prompt` and
`_unpair_row`. Each worker unpairs its shard batch by batch, so the rows keep TRL's order at the worker
count the rank maps with, and the KL completions pair neighboring rows of that order. That count is
`dataset_num_proc`. On a pre-sharded corpus a rank other than the load rank maps with its
`1/LOCAL_WORLD_SIZE` share ([`HALO_DATASET_NUM_PROC`](../reference/configuration-reference.md#environment-variables)),
so its order is TRL's at that smaller count.

The KTO trainer writes `prompt` at the prompt column's type, or `chosen`'s where the prompt is extracted.
It writes `completion` at the type both replies read back under: their shared struct, `large_string` for
`string` text beside `large_string` text, or `List(Json)` where they are message lists of two types.
Messages whose keys differ, a `LargeList` beside a `List`, and string content beside a list of parts are
such lists. No type holds message lists of two types where either holds a float, bytes or date field, or
text beside a message list. On those pairs `reject_unpairable_replies` raises before the KTO script loads
the model.

The DPO trainer extracts the prompts of message pairs with no prompt column before TRL's preparation,
with TRL's own `extract_prompt`, in a map that writes `prompt` at `chosen`'s type. TRL's own map would
type that column from each worker's rows. A pair whose replies share no leading message raises with that
cause, where TRL's own preparation fails on its empty prompt.

Each of these maps is a collective. On a pre-sharded corpus where some ranks' shards hold reply columns
to retype, pairs to unpair or prompts to extract and others' do not, those other ranks rewrite their
shards unchanged, in step with the map. On text rows the DPO trainer tokenizes TRL's text form itself
and passes message pairs to TRL's preparation, so where some ranks' shards hold one form and others the
other, every rank raises.

The DPO trainer rewrites a split of image message pairs (`normalize_preference_split`) only when some
pair needs shaping. A filter first reads `prompt`, `chosen` and `rejected` alone and writes only row
indices. A split whose pairs are already in the contract shape then stays as stored, and no map writes
its images to a new cache file. A split with any pair to shape is rewritten whole, its images included,
so the `datasets` cache needs room for a copy of each such split, the test split too. That map also
reads only the three message columns, so no image is decoded. On a pre-sharded corpus a rank whose
shard holds TRL's text form beside ranks holding message pairs runs the filter and the map in step, and
keeps its pairs as stored.

That map writes `prompt` under `features=`. The type is `chosen`'s where the split has no prompt column
or only nulls in it, and the column's own where it holds message lists. It is a user turn of text where
the column holds strings, and `List(Json)` otherwise. So messages whose keys differ between rows keep
them at any worker count.

A row with no prompt takes `chosen`'s leading turns. Where `chosen`'s messages carry a key or a type that
the prompt's type lacks, `prompt` takes the type both read back under, `List(Json)` where their keys
differ. Where no type holds both, as with a float field in the prompt's struct beside a key it lacks, a
row whose prompt comes from `chosen` fails the map's cast.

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

Bundled templates live under `jinja-templates/<family>/`: stripped training templates
(`*-instruct.jinja` single-turn, `*-multiturn.jinja`/`*-chat.jinja` multi-turn) plus verbatim
upstream `*-native.jinja` templates (system messages, tools, thinking) for Qwen3, Qwen3.5/3.6,
GLM and Ling. GPT-OSS has `gpt-oss-harmony.jinja`, upstream's with [two deviations](../models/gpt-oss.md#chat-template),
and `gpt-oss-multiturn.jinja`, the SFT form that terminates every assistant turn. Gemma 4 26B-A4B and
31B have `gemma4-chat.jinja`, their hub template with the closed thought channel its generation prompt writes in every
model turn and two tool-row changes ([Gemma 4 → Tool-call rows](../models/gemma4.md#tool-call-rows)); E2B and E4B
keep their stock template
([Gemma 4 → Training chat template](../models/gemma4.md#training-chat-template)). Pin a native
template whenever the training render must match serving byte-for-byte.

A reply rendered for training has to start with the generation prompt the template writes before one, or every trained
reply follows a prefix the served model never answers after. The row setups of SFT (text, tree and VLM rows), teacher
and self-distillation, DPO, SMPO and KTO pairs, offline GRPO and both bakes probe the template that renders their rows
with one user turn and one reply under the template's defaults, and warn once per template on rank 0, naming both
texts (`warn_if_reply_misses_generation_prompt`, `halo/data/chat_render.py`). The Gemma 4 26B-A4B and 31B hub
template parts there with thinking off, its default. The hub templates of GLM-4.7 and Nemotron 3.5 part with thinking
on, their default, where a reply carrying no reasoning renders the thinking-off form, and Ring's under either value.
It warns rather than refuses: the probe renders under the template's defaults, and a run that trains the form of
another switch value is right when it is served under that value.

The template lands on the tokenizer and, for a VLM run, on its processor as well
(`adopt_tokenizer_chat_template`): a processor renders and saves with a `chat_template` of its own,
so the processor is what decides both the VLM rows and the exported `chat_template.jinja`. The same
holds for `prepare_dataset.py --is_vlm` and `patch_vocab.py --chat_template`.

A checkpoint that ships no template, such as a base release, renders a conversation only under `chat_template`.
Without it the first row Halo renders raises (`render_chat_template`), naming `chat_template` and the raw-text path: a
raw corpus trains with no template once `prepare_dataset.py --mode text` has tokenized it
([Raw-text data preparation](../training-methods/pretraining.md#raw-text-data-preparation)). KTO rows, DPO image rows
and reward-model text rows, which TRL renders, raise transformers' message instead.

### Tool-call arguments

A tool call's `arguments` is a mapping or its JSON text (the OpenAI wire form). The text is parsed into the
mapping, as a serving engine parses a request's before it renders, unless the chat template writes the text
as stored. `supports_wire_form_arguments` (`halo/data/chat_render.py`) renders one probe call both ways, once
per template and separately for a render that declares tools and one that does not (a tokenizer holding named
templates renders the first with its `tool_use` one). A row keeps its text where the template writes it
verbatim (the bundled `qwen3-native.jinja`, `ling-native.jinja` and `gpt-oss-harmony.jinja`), renders it as it renders the mapping
(`qwen3-multiturn.jinja` leaves calls out) or raises on the mapping alone. Every other template takes the
mapping:

- one that writes a block per argument (Qwen3.5/3.6, Gemma 4, GLM native) raises on the text;
- one that applies `tojson` to it writes a quoted, escaped string;
- one that raises on both probes tells nothing, so it takes what a serving engine hands it: Mistral v0.3's
  checks a call id's length, and a single-turn template (the bundled `*-instruct` ones) refuses the multi-turn probe.

Parsing reads empty text as no arguments and raises on other text that is not a JSON object, also under a
single-turn template, whose render leaves the call out. Every text renderer applies the rule
(`resolve_template_conversation`): SFT (`conversation_field` rows, self-distillation
included), preference text (DPO and SMPO) and its generation-eval prompts,
classification, the offline and online GRPO prompts, the env-GRPO prompt-length probe and the generation
CLIs' reward-model scoring (`encode_for_scoring`). KTO and reward modeling, whose rows TRL templates itself,
and a `source: reward_model` reward term (`ServedRewardModel`) hand a call to the template as stored.

The VLM render (`render_vlm_text`, `halo/data/vlm_render.py`) applies it under the processor's own template to every row it
renders: SFT-VLM and VLM self-distillation, the `--is_vlm` bake, and the SMPO and Bradley-Terry reward image
rows. A VLM row's messages keep their content as written and every key beside their role and content
(`tool_calls`, `reasoning_content`, a tool reply's `tool_call_id` and `name`, as JSON text under
`MESSAGE_FIELDS_KEY`) through the row map's pinned schema, so such a row renders as the text path renders it,
its image placeholders aside. A string content reaches the template as that string, JSON text such as `"42"`
included. Only under a template that writes no string content, one looping over a content's parts as LLaVA's does,
is it handed over as one text part (`supports_string_content`, probed once per template).

### Special-token ownership

Rendered chat-template text tokenizes through `tokenize_rendered`
(`halo/data/chat_render.py`), which probes each tokenizer once, tokenizing `""` with
`add_special_tokens=True`, to learn what its post-processor adds. `bos_token` alone is
unreliable: gpt-oss and Bailing declare a nominal BOS their post-processor never emits, and Zaya
appends a trailing `<|im_end|>` instead of prepending BOS.

- A rendered leading BOS is stripped only when the post-processor re-adds it, so specials appear
  exactly once and no BOS is forced onto a tokenizer that never emits one (gemma-4's
  template-emitted BOS survives).
- Tokenizer-appended trailing specials stay on training rows, unless the render already ends with
  the same terminator sequence (Zaya), which strips the duplicate.
- They are always stripped from generation prompts (`for_generation=True`), so a prompt never ends
  with a turn terminator.
- An `offset_mapping` it returns indexes the text it was given: the prepended BOS spans the stripped
  BOS text, so a [cross-tokenizer](../training-methods/distillation/teacher-distillation.md#cross-tokenizer)
  teacher-distillation row covers every byte of the render.

This seam covers SFT (runtime and offline), classification, reward-model scoring (`encode_for_scoring`),
teacher/self-distillation, and generation-eval prompts. The SMPO, text DPO and offline-GRPO prompt paths use
the same probe to prepend BOS only when the post-processor owns it.

`render_generation_prompt`, the prompt stage the online and async GRPO scripts share, applies
the same rule to the rendered text it returns, and measures `max_prompt_length` with the generation
tokenization the row will carry.
