# Embedding Models

Fine-tune a text encoder for retrieval, semantic similarity, deduplication or clustering, using
[sentence-transformers](https://sbert.net/) losses under Halo's parallelism, and load the result
with `SentenceTransformer(path)`.

## Data

The collator reads columns **by position**, not by name. The label is the first of `label`, `labels`,
`score`, `scores` that exists, and every other column is one text input. The shape of the table
determines which `loss_type` to use: anchor-positive pairs use `mnrl` (the default) or `cached_mnrl`, a
third negative column adds `triplet`, a float score uses `cosent` or `angle`, and a 0/1 label uses the
contrastive losses ([shapes and losses](../../agent-docs/training-methods/embedding.md#dataset-formats)
↗). Embedding training is text-only.

## Run

```bash
halo launch embedding examples/embedding/qwen3/embedding-qwen3-4b-nq.yaml -n 8
```

Recipes for Qwen3-Embedding, Qwen3.5, GPT-OSS and Gemma 4 ship under `examples/embedding/`.

- `mnrl` draws its negatives from the other rows in the same micro-batch, so
  `per_device_train_batch_size` is the main hyperparameter. Gradient accumulation and extra GPUs do not
  enlarge the pool. Use `cached_mnrl` if a larger batch runs out of memory.
- `pooling_mode` must match the backbone: `lasttoken` for decoder-based embedders like
  Qwen3-Embedding, `mean` for most encoders.
- `batch_sampler: no_duplicates` keeps two copies of one text out of a batch, where they would become
  each other's false negatives. Tensor and expert-tensor parallelism take only the plain
  `batch_sampler`.

sentence-transformers owns tokenization and the pipeline around the backbone, so the chat-template and special-token
knobs, the freeze patterns, `tools_field`, `reasoning_effort_field`, `log_decoded_samples`, `text_only_model` and
`tokenizer_backend: gigatoken` raise at startup. Context and pipeline parallelism are also refused, and LoRA only runs
on plain data parallelism, on a MoE at `use_grouped_gemm: false`. A module past pooling and normalization (a `Dense`
head) is also refused when it trains or FSDP2 shards it. This applies under FSDP2 (`torchrun`), under expert or tensor
parallelism, and on a MoE at the default `use_grouped_gemm`. One GPU and DDP (`accelerate launch`) train it, on a MoE
only with `use_grouped_gemm: false`.

## What to watch

The `embed/*` metrics are computed from the sentence embeddings of the loss forward, on logging steps
and on every eval batch.

- `embed/cos_sim` should go up, and on a dataset with a third text column `embed/neg_cos_sim` should
  go down. `embed/recall@1` and `embed/mrr` give you the ranking view of the same thing.
- Collapse looks like `embed/std` going to zero, or a high `embed/cos_sim` with poor
  `embed/recall@1`.
- `embed/mrr` saturating at 1.0 within a few steps usually means the batch is too small to be a real
  ranking task.

The save and resume rules, the limits per parallelism mode and every knob are in the
[Embedding reference](../../agent-docs/training-methods/embedding.md) ↗.
