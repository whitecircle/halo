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

`dataset` takes one of:

- a HuggingFace Hub ID (`repo@split`, `repo:config`);
- a local path: JSON/JSONL, Parquet, Arrow, CSV, or a `save_to_disk` directory;
- an S3 path (`s3://my-bucket/key`), with your own AWS credentials.

A bare `org/name` is read as a Hub ID. If you want to use a local directory, write it as
`./data/corpus` or an absolute path. An `org/name` that is also the name of a local directory is
refused as ambiguous
([Dataset path formats](../agent-docs/data/s3-utilities.md#dataset-path-formats) ↗).

You can pass a list to mix sources. Note that `dataset_ratio` is the fraction of each source to
keep, not a mixing weight:

```yaml
dataset:
  - HuggingFaceH4/ultrachat_200k@train_sft
  - s3://my-bucket/chat/v1/train
dataset_ratio: [1.0, 0.5]
```

Mixing sources has side effects:

- Loading keeps only columns present in every source. Every source must have the conversation column
  your config names, or the load raises and names the source. The tools and reasoning-effort columns
  your config names are filled with nulls where a source lacks them or has only nulls.
- A column whose sources disagree on its type is kept if one type holds every source's values
  exactly. So a message key that is always null in one source takes the type of the others, and
  messages whose keys differ between sources each keep their own. If there is no such type, the
  column is dropped. This happens when a column is a string in one source and a list in another,
  when messages have different keys in different sources and a field holds a float, or when a whole
  column is only nulls in one source. The conversation, tools or reasoning-effort column your config
  names is refused instead
  ([Splits and combining](../agent-docs/data/dataset-formats.md#splits-and-combining) ↗).
- Every entry of a list is loaded in full on every rank, even if it is sharded, and a pre-processed
  dataset is detected only at a single path. Point `dataset` at a single path to use either.

## Preprocess large corpora once

Tokenizing and packing a large corpus on the fly adds startup time to every run, so do it once
offline:

```bash
halo run prepare-dataset -- --help
```

The tool tokenizes, optionally packs (`--pack_sequences`), and shards the corpus, and can push the
result to the Hub or S3. Use `--mode text` to tokenize raw text for pre-training, or the default
`chat` to render the conversation through the chat template. Four rules decide whether you can train
on the output:

- `--max_length` is stored with the data and must match the training config's `max_length`, or the
  load raises, because rows are never re-truncated.
- `--num_shards` must be at least your data-parallel size when you set it above 1. The default, `1`,
  works at any size.
- The training run must end with the same template the rows were rendered with, because the
  checkpoint exports the run's template. After baking with `--chat_template`, set the same
  `chat_template` and `force_chat_template: true`, or the load raises.
- The training tokenizer must have as many tokens as the one that baked the rows, otherwise the load
  raises, because with a different vocabulary the ids would mean different text. If your run adds
  tokens, bake from a checkpoint that already has them (`patch_vocab.py`).

`--tokenizer_backend gigatoken` uses a Rust encoder instead, which tokenized UltraChat 200K about 6×
faster with Qwen3-0.6B. Its IDs are checked against the HF tokenizer at startup. Training configs
choose the same backend through `tokenizer_backend`.
[Pre-Processing](../agent-docs/data/dataset-preparation.md#parameters) ↗ covers every flag and the
packing strategies.

## Train on datatrove token folders

If you tokenize with datatrove, you can train on its output folders directly
and mix them by weight, with no preprocessing step:

```yaml
token_sources:
  - {name: web, path: s3://my-bucket/tok/fineweb-edu, weight: 7}
  - {name: code, path: /mnt/data/tok/code, weight: 3}
max_steps: 50000
packing: true
train_sampling_strategy: sequential
train_on_completions_only: false
```

Halo reads the files and never runs datatrove, so you tokenize in your own environment with
`DocumentTokenizer`. Use the model's tokenizer for every folder, and pass `DocumentTokenizer` an
`eos_token` and a `seed`. Without the seed, a second tokenizer run writes the documents in a
different order, and resuming onto that folder stops as a changed mix.

The weights are held exactly over every 4,096 samples, and a single step stays within about two
samples of them. If a source is weighted beyond its size, it is read again in a new order. Every
token after the first of a document is trained on, including the end-of-document token. Each
checkpoint records the mix and the number of rows per step, so if you resume with different sources,
weights, files, `max_length`, seed or global batch, the run stops and names what changed.
[Pre-training](../agent-docs/training-methods/pretraining.md#training-from-datatrove-token-folders) ↗
has the recipe, the rules and what is refused.

## Data for the RL environments

The code-contests environment expects a prepared pool, not a plain dataset. You build it in two
steps:

1. `halo run compact-code-tests` reduces a test corpus to one row per problem, capping the number of
   tests in each suite.
2. `halo run prepare-code-dataset` builds the pool. With `--push_bands`, it also pushes one config
   per rating band, which is what most shipped examples use (`<repo>:<band>` in `dataset:`).
   `--config_name` pushes a single named config instead, which is how stage 1 of the curriculum
   builds its pool.

[Code Contests datasets](../agent-docs/training-methods/async-grpo/environments/tasks/code-contests/datasets.md) ↗
describes the pool format, the build flags and the bands.

See [Dataset Formats](../agent-docs/data/dataset-formats.md) ↗ for the full schema, including
multimodal content, and [Collators](../agent-docs/data/collators.md) ↗ and
[S3 Utilities](../agent-docs/data/s3-utilities.md) ↗ for the collators and S3 helpers.
