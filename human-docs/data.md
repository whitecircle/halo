# Datasets

A dataset is a list of records, with conversation columns holding lists of
`{"role": "system"|"user"|"assistant", "content": "..."}` messages. An SFT record looks like this:

```jsonl
{"prompt": [{"role": "user", "content": "What is machine learning?"}, {"role": "assistant", "content": "Machine learning is ..."}]}
```

## Columns per method

| Method | Required columns | Types |
| --- | --- | --- |
| SFT (incl. VLM) | `prompt` | `List[Dict]` |
| DPO / SMPO | `chosen`, `rejected` (+ optional `prompt`) | `List[Dict]` (`prompt` may be `str`) |
| Reward | `chosen`, `rejected` (+ optional `prompt`) | `List[Dict]` (`prompt` may be `str`) |
| KTO | `prompt`, `completion`, `label`, or text `chosen`, `rejected` (+ optional `prompt`) | `List[Dict]`, `List[Dict]`/`str`, `bool`; a pair's `chosen`/`rejected` `List[Dict]` or `str` |
| Offline GRPO | `prompt`, `completions`, `rewards` | `List[Dict]`, `List[List[Dict]]`, `List[float]` |
| Classification | `prompt` or `text_field`, `label` | `List[Dict]`/`str`, a label or a list of labels (strings or ints) |
| Online GRPO | `prompt`, `answer` | `str`/`List[Dict]`, `str` |
| Async GRPO with environments | `prompt` (+ `answer` where the environment grades one) | `str`/`List[Dict]`, `str` |
| Teacher distillation | `messages` | `List[Dict]` |
| Self-distillation | `prompt`, `answer` | `List[Dict]`, `str` |

You can rename these columns in the config:

- SFT: `conversation_field`
- Classification: `text_field`
- KTO: `completion_field`, `label_field`
- Online and async GRPO: `prompt_field`, `answer_field`
- Teacher and self-distillation: `conversation_field`, plus `sdpg_answer_field`
  for self-distillation's answer

The preference and reward columns (`prompt`, `chosen`, `rejected`), and the offline GRPO columns,
are fixed. If a preference pair has no `prompt` column, Halo derives it from the turns that both
sides share.

## Where data can come from

`dataset` can be:

- A HuggingFace Hub ID (`repo@split`, `repo:config`).
- A local path to JSON/JSONL, Parquet, Arrow or CSV data, or to a directory saved with
  `save_to_disk`.
- An S3 path (`s3://my-bucket/key`), using your own AWS credentials.

A bare `org/name` is read as a Hub ID. If you want to use a local directory, write it as
`./data/corpus` or an absolute path. An `org/name` that is also the name of a local directory is
refused as ambiguous
([Dataset path formats](../agent-docs/data/s3-utilities.md#dataset-path-formats) ↗).

You can pass a list to mix sources. `dataset_ratio` is the fraction of each source to keep, not a
mixing weight:

```yaml
dataset:
  - HuggingFaceH4/ultrachat_200k@train_sft
  - s3://my-bucket/chat/v1/train
dataset_ratio: [1.0, 0.5]
```

Mixing sources has some side effects:

- When loading, only the columns that are present in every source are kept. The conversation column
  that your config names must be in every source, or the load raises and names the source. The tools
  and reasoning-effort columns that your config names are filled with nulls where a source doesn't
  have them or only has nulls.
- If a column has different types in the different sources, it is kept if there is one type that
  holds every source's values exactly. So if a message key is always null in one source, it takes
  the type of the other sources, and if messages have different keys in different sources, each
  message keeps its own keys. If there is no such type, the column is dropped. This happens if a
  column is a string in one source and a list in another, if messages have different keys in
  different sources and a field holds a float, or if a whole column is only nulls in one source. The
  conversation, tools or reasoning-effort column that your config names is not dropped but refused
  ([Splits and combining](../agent-docs/data/dataset-formats.md#splits-and-combining) ↗).
- Every entry of a list is loaded in full on every rank, even if it is sharded, and a pre-processed
  dataset is detected only at a single path. Point `dataset` at a single path to use either.

## Preprocess large corpora once

Tokenizing and packing a large corpus on the fly slows down the start of every run, so do it once
offline:

```bash
halo run prepare-dataset -- --help
```

The tool tokenizes your corpus, optionally packs it (`--pack_sequences`), and shards it, and it can
push the result to the Hub or S3. You can use `--mode text` to tokenize raw text for pre-training,
or the default `chat` mode to render the conversation through the chat template.

There are four rules you have to follow to be able to train on the output:

- `--max_length` is saved with the data. It must match the `max_length` in the training config,
  otherwise the load raises, because rows are never re-truncated.
- If you set `--num_shards` above 1, it must be at least as large as your data-parallel size. The
  default, `1`, works at any size.
- The run that trains on the data must end with the same template that the rows were rendered with,
  as the template of the run is exported in the checkpoint. If you bake data with `--chat_template`,
  then you must set the same `chat_template` and `force_chat_template: true` in your training run,
  otherwise the load raises.
- The tokenizer used in your training run must contain as many tokens as the tokenizer used to bake
  the rows, otherwise the load raises (because the ids would mean different text with a different
  vocabulary). If your run adds tokens, bake the data from a checkpoint that already has the new
  tokens (`patch_vocab.py`).

`--tokenizer_backend gigatoken` uses a Rust encoder instead, which was about 6× faster on UltraChat
200K with Qwen3-0.6B. At startup, its IDs are checked against the HF tokenizer. You can choose the
same backend in training configs with `tokenizer_backend`.
[Pre-Processing](../agent-docs/data/dataset-preparation.md#parameters) ↗ covers every flag and the
packing strategies.

## Train on datatrove token folders

If you use datatrove to tokenize, you can train on its output folders as they are and mix them by
weight, without a preprocessing step:

```yaml
token_sources:
  - {name: web, path: s3://my-bucket/tok/fineweb-edu, weight: 7}
  - {name: code, path: /mnt/data/tok/code, weight: 3}
max_steps: 50000
packing: true
train_sampling_strategy: sequential
train_on_completions_only: false
```

Halo doesn't run datatrove. It only reads the files, so you do the tokenization yourself in your own
environment with `DocumentTokenizer`.

Use the model's tokenizer for all of the folders, and pass `DocumentTokenizer` an `eos_token` and a
`seed`. Without a seed, a second run of the tokenizer writes the documents in a different order, and
then resuming your run onto that folder stops, because it counts as a changed mix.

The weights are held exactly over every 4,096 samples, and a single step stays within about two
samples of them. If you give a source a weight that is too high for its size, it is read again in a
new order. All of the tokens after the first one in a document are used for training, including the
end-of-document token.

Every checkpoint records the mix and the number of rows per step. If you resume the run with
different sources, weights, files, `max_length`, seed or global batch, it stops and names what
changed.

[Pre-training](../agent-docs/training-methods/pretraining.md#training-from-datatrove-token-folders) ↗
has the recipe and the rules, and also tells you what is refused.

## Data for the RL environments

The code-contests environment doesn't take a plain dataset. It expects a prepared pool, and you
build the pool in two steps:

1. `halo run compact-code-tests` reduces a test corpus to one row per problem and caps the number of
   tests in each suite.
2. `halo run prepare-code-dataset` builds the pool. If you pass `--push_bands`, it also pushes one
   config per rating band. This is what most shipped examples use, with `<repo>:<band>` in
   `dataset:`. If you instead pass `--config_name`, it pushes a single config with that name, which
   is how stage 1 of the curriculum builds its pool.

[Code Contests datasets](../agent-docs/training-methods/async-grpo/environments/tasks/code-contests/datasets.md) ↗
describes the pool format, the build flags and the bands.

See [Dataset Formats](../agent-docs/data/dataset-formats.md) ↗ for the full schema, including
multimodal content, and [Collators](../agent-docs/data/collators.md) ↗ and
[S3 Utilities](../agent-docs/data/s3-utilities.md) ↗ for the collators and S3 helpers.
