# Datasets

A dataset is a list of records. Conversation columns hold lists of
`{"role": "system"|"user"|"assistant", "content": "..."}` messages. One SFT
record:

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

The preference and reward columns (`prompt`, `chosen`, `rejected`) and the
offline GRPO ones are fixed. A
preference pair without a `prompt` column gets the turns both sides share
extracted as the prompt.

## Where data can come from

`dataset` takes one of:

- a HuggingFace Hub ID (`repo@split`, `repo:config`);
- a local path: JSON/JSONL, Parquet, Arrow, CSV, or a `save_to_disk` directory;
- an S3 path (`s3://my-bucket/key`), with your own AWS credentials.

A bare `org/name` is read as a Hub ID, so write a local directory as
`./data/corpus` or an absolute path; an `org/name` that also names a local
directory is refused as ambiguous
([Dataset path formats](../agent-docs/data/s3-utilities.md#dataset-path-formats) ↗).

Pass a list to mix sources. `dataset_ratio` is the fraction of each source to
keep, not a mixing weight:

```yaml
dataset:
  - HuggingFaceH4/ultrachat_200k@train_sft
  - s3://my-bucket/chat/v1/train
dataset_ratio: [1.0, 0.5]
```

Mixing sources has side effects:

- Only columns common to every source survive. Every source must carry the
  conversation column your config names, or the load raises naming the source.
  The tools and reasoning-effort columns it names are null-filled where a source
  lacks them or holds only nulls.
- A column the sources type differently is kept where one type holds every
  source's values exactly: a message key that is always null in one source takes
  the others' type, and messages whose keys differ between sources each keep
  their own. With no such type the column is dropped: a string in one source and
  a list in another, messages whose keys differ where a field holds a float, or
  a whole column that one source holds only as nulls. The conversation, tools or
  reasoning-effort column your config names is refused instead
  ([Splits and combining](../agent-docs/data/dataset-formats.md#splits-and-combining) ↗).
- Every entry of a list loads whole on every rank, a sharded one included, and
  a pre-processed dataset is detected only at a single path. Point `dataset` at
  a single path to use either.

## Preprocess large corpora once

Tokenizing and packing a large corpus on the fly costs startup time on every
run. Do it once, offline:

```bash
halo run prepare-dataset -- --help
```

The tool tokenizes, optionally packs (`--pack_sequences`), and shards the
corpus, and can push the result to the Hub or S3. `--mode text` tokenizes raw
text for pre-training; the default `chat` renders the conversation through the
chat template. Four rules decide whether the output trains:

- `--max_length` is stored with the data and must equal the training config's
  `max_length`, or the load raises, since rows are never re-truncated.
- `--num_shards` above 1 must be at least your data-parallel size. The default
  `1` trains at any size.
- The training run must end with the template the rows were rendered with, since
  the checkpoint exports the run's: after a `--chat_template` bake, set the same
  `chat_template` plus `force_chat_template: true`, or the load raises.
- The training tokenizer must have as many tokens as the one that baked the rows,
  or the load raises: with another vocabulary the ids mean other text. A run that
  adds tokens bakes from a checkpoint that already holds them (`patch_vocab.py`).

`--tokenizer_backend gigatoken` swaps in a Rust encoder, which tokenized
UltraChat 200K about 6× faster with Qwen3-0.6B. Its IDs are checked against the
HF tokenizer at startup, and training configs take the same choice through
`tokenizer_backend`. Every flag and the packing strategies:
[Pre-Processing](../agent-docs/data/dataset-preparation.md#parameters) ↗.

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

Halo reads the files and never runs datatrove, so you tokenize in your own
environment with `DocumentTokenizer`. Use the model's tokenizer for every
folder, and pass `DocumentTokenizer` an `eos_token` and a `seed`. Without the
seed, a second tokenizer run writes the documents in another order, and a
resume onto that folder stops as a changed mix.

Every 4,096 samples hold the weights exactly, and a single step stays within
about two samples of them. A source weighted past its size is read again in a
new order. Every token after a document's first trains, the end-of-document
token included. Each checkpoint records the mix and the rows per step, so a
resume with other sources, weights, files, `max_length`, seed or global batch
stops and names what changed. The recipe, the rules and what is refused:
[Pre-training](../agent-docs/training-methods/pretraining.md#training-from-datatrove-token-folders) ↗.

## Data for the RL environments

The code-contests environment reads a prepared pool, not a plain dataset. You
build the pool in two steps:

1. `halo run compact-code-tests` compacts a test corpus into one row per
   problem, capping the tests in each suite.
2. `halo run prepare-code-dataset` builds the pool. With `--push_bands` it also
   pushes one config per rating band: the `<repo>:<band>` most shipped examples
   name in `dataset:`. `--config_name` pushes one named config instead, which is
   how stage 1 of the curriculum builds its pool.

Pool format, build flags and bands:
[Code Contests datasets](../agent-docs/training-methods/async-grpo/environments/tasks/code-contests/datasets.md) ↗.

Full schema (multimodal content included), collators and the S3 utilities:
[Dataset Formats](../agent-docs/data/dataset-formats.md) ↗ ·
[Collators](../agent-docs/data/collators.md) ↗ ·
[S3 Utilities](../agent-docs/data/s3-utilities.md) ↗.
