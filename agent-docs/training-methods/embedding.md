# Embedding Training

Fine-tune embedding models with [sentence-transformers](https://sbert.net/) losses under distributed parallelism. `EmbeddingTrainer` (`halo/trainers/embedding/trainer.py`) adds the ST losses to `DistributedTrainerMixin`, and `EmbeddingConfig` (`halo/configs/embedding.py`) extends `SentenceTransformerTrainingArguments`.

EP, TP, EP+TP, pure ETP and EP+ETP are supported, as are DDP and FSDP2. CP and PP raise at config time, CP because pooling needs the whole sequence. Training is text-only, and image columns are refused at dataset load.

## Dataset formats

`SentenceTransformerDataCollator` reads the text columns by position. It uses the first of `label`, `labels`, `score`, `scores` that the dataset has, in that priority order, as the label. Every other column, in dataset order, is one text input, and its name does not matter.

| Text columns | Label | Use case | Losses |
|---|---|---|---|
| 2 (`anchor`, `positive`) | — | Semantic search, retrieval | `mnrl`, `cached_mnrl` |
| 3 (+ `negative`) | — | Hard-negative training | `triplet`, `mnrl` |
| 2 | float `score` | Semantic textual similarity | `cosent`, `angle`, `cosine_similarity` |
| 2 | `label` 0/1 | Duplicate detection | `online_contrastive`, `contrastive` |
| 1 | class int | Classification-based embedding | `batch_hard_triplet`, `batch_all_triplet` |

## Loss functions

`loss_type` selects one of ten ST losses: `mnrl` (the default), `cached_mnrl`, `cosent`, `angle`, `cosine_similarity`, `triplet`, `contrastive`, `online_contrastive`, `batch_all_triplet`, `batch_hard_triplet`. `loss_scale` reaches only `mnrl`, `cached_mnrl`, `cosent` and `angle`; any other loss raises on it.

`mnrl` is InfoNCE: the negatives of each anchor are the other `batch_size - 1` positives in the same micro-batch, so batch size is the most important hyperparameter. `gradient_accumulation_steps` does not increase the pool, nor does using more GPUs, because the loss is built without ST's `gather_across_devices`. Raise `per_device_train_batch_size`. If that OOMs, switch to `cached_mnrl`, which caches embeddings across sub-forwards of `cached_mnrl_mini_batch_size` rows.

Matryoshka wraps any loss to train truncatable embeddings:

```yaml
loss_type: mnrl
matryoshka_dimensions: [256, 128, 64, 32]
# matryoshka_weights: [1.0, 1.0, 1.0, 1.0]   # optional; same length as the dimensions
```

`matryoshka_weights` raises without `matryoshka_dimensions`, since the weights only reach `MatryoshkaLoss` and the run would otherwise train the plain loss with them dropped. A length mismatch raises too.

## Configuration

[EmbeddingConfig](../reference/configuration-reference.md#embeddingconfig) lists the types and defaults.

`max_length` is set as the pipeline's `max_seq_length`, which the sentence-transformers collator passes for every text column. The entry script resolves `null` or a non-positive value to the backbone's context window; a hand-built `EmbeddingTrainer` refuses a non-positive value.

`batch_sampler: no_duplicates` or `no_duplicates_hashed` avoids in-batch false negatives under MNRL, and `group_by_label` is for the batch-triplet losses. All three are refused under TP, ETP or a pre-sharded dataset, since those runs batch through Halo's DP-sharded loader, which builds plain batches.

On any multi-process launch, sentence-transformers sets `dataloader_drop_last` to `true` with a warning, even if you set it to `false` in the YAML. The eval loader then also drops its last incomplete round. You can override this with a CLI `--dataloader_drop_last=false`. On a multi-process plain DP or pure EP run over a map-style dataset that is not pre-sharded, that override raises right after the datasets load. The sentence-transformers loader shards its batch sampler with `even_batches` off, so if it kept the remainder, some ranks would do one more step than the others, and the run would hang in it.

On a multi-process plain DP or pure EP run, an iterable dataset that is not pre-sharded raises unless you set `accelerator_config.dispatch_batches: false` and either `split_batches: true` or at most one file shard per process. Accelerate's default dispatches an iterable by concatenating collated batches, which fails on the collator's string modality fields. An iterable with more shards than processes is split by shard, unevenly, whatever `drop_last` is set to.

`pooling_mode`, `normalize_embeddings` and `max_length` describe the pipeline that both loading paths train. Each path aligns the checkpoint's own pipeline to these fields. The parallel loader does so after rebuilding the checkpoint's `Pooling` and `Normalize`, and over a bare backbone it builds these modules from the fields.

A `pooling_mode` that differs from the checkpoint's is applied and logged, so set it deliberately. `normalize_embeddings: false` raises if the checkpoint ends with `Normalize`, because dropping that module would silently change the similarity scale. A pipeline with no `Pooling` module raises too.

## Launch

```bash
# single GPU
python scripts/training/embedding.py examples/embedding/qwen3/embedding-qwen3-4b-nq.yaml

# FSDP2 data parallel (8 GPUs)
torchrun --nproc_per_node=8 scripts/training/embedding.py examples/embedding/qwen3/embedding-qwen3-4b-nq.yaml

# EP (MoE, 8 GPUs)
torchrun --nproc_per_node=8 scripts/training/embedding.py \
    examples/embedding/gptoss/embedding-gptoss-20b-gooaq-ep.yaml

# TP (2 GPUs): the DP-sharded loader takes only the plain batch sampler
torchrun --nproc_per_node=2 scripts/training/embedding.py \
    examples/embedding/qwen3/embedding-qwen3-4b-nq.yaml \
    --tensor_parallel_size=2 --batch_sampler=batch_sampler
```

`halo launch embedding <config> --nproc 8` builds the same line. Recipes for Qwen3-Embedding, Qwen3.5, GPT-OSS and Gemma 4 are in `examples/embedding/`. All four use `loss_type: mnrl`, `pooling_mode: lasttoken`, `max_length: 512` and `batch_sampler: no_duplicates`. If you use TP or ETP, override the sampler to `batch_sampler`.

Qwen3-Embedding-4B is a decoder-based embedder, so use `pooling_mode: lasttoken` and not `mean`. It is also a long-context model, so keep `max_length` low unless you are embedding long documents.

Under EP or TP the backbone goes through the parallel loader, like every other trainer's, into `PreloadedTransformer` (`halo/trainers/embedding/preloaded_transformer.py`). At `expert_parallel_size: 1` the same loader is used for a MoE whose family has an EP layer class, when `use_grouped_gemm` (on by default) requests the grouped-GEMM EP layers. sentence-transformers' own `Transformer` reloads from a path, so it would discard the EP and TP patches, and its own load would build the stock experts.

Before any weight loads, this pipeline rebuilds the rest of a sentence-transformers checkpoint from its files: each `Pooling` from its saved config, a `Normalize`, the backbone module's `do_lower_case`, and the `prompts`, `default_prompt_name` and `similarity_fn_name`. It aligns them to the config the way sentence-transformers' own load does, so the configured pooling mode wins with a warning, and dropping the checkpoint's `Normalize` raises. A checkpoint whose pipeline holds any other module, such as a `Dense` head, raises, because the run would train and export without it. A bare backbone takes the configured pooling and normalization. Under `accelerate launch` the EP layers are refused, as for every trainer, so set `use_grouped_gemm: false` there.

The load uses the loader's attention pick, except on Blackwell, where a softcapped backbone (Gemma 2) uses FA2 if its training or evaluation batch holds more than one row. sentence-transformers pads each text column's batch, and a padded batch reaches FA4's varlen kernels, which Halo does not run with a softcap. If you pin `flash_attention_4` and the load keeps it for such batches, the run raises before any weight loads ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)).

Every other backbone uses the plain ST loader with its stock experts: a dense backbone, a MoE that no EP layer class wraps (Mixtral), or any MoE at `use_grouped_gemm: false`. That loader applies the same family patches as the parallel loader. The backend-independent ones, like Zaya's checkpointing refusal, apply even when no backend is pinned. Since it builds no EP layer, `fp32_router` and `fp32_experts` raise there before any weight loads.

`EmbeddingTrainer` calls `patch_sentence_transformer_gradient_checkpointing()` from the same module when it is constructed. It routes both names transformers uses for this call, `activation_checkpointing_enable` (which its trainer tries first) and `gradient_checkpointing_enable`, to the pipeline's transformers model, with `every_n_layers` and `offload`. It raises if the pipeline has no such model. sentence-transformers' own methods drop those keywords in 6.1, and in 6.3 they enable nothing on a pipeline without a transformers model.

## PEFT / LoRA

`use_peft: true` injects LoRA in place (`inject_adapter_in_model`) and freezes every other parameter. Only the transformer backbone, `model[0].auto_model`, gets adapters, and `lora_task_type` is never read. LoRA runs on one GPU, DDP or FSDP2 data parallelism.

EP raises at trainer construction, including pure ETP. The save folds the adapters over the backbone's own parameters, which under EP are each rank's expert shards under their local names, so the checkpoint would not load anywhere. The grouped-GEMM EP layers also raise at `expert_parallel_size: 1`, since their parameters keep the layers' own expert layout. LoRA can train such a MoE at `use_grouped_gemm: false`, on its stock experts. The script rejects both cases before the model loads, and the trainer mixin's LoRA gate rejects TP ([PEFT → Parallelism compatibility](../optimization/peft.md#parallelism-compatibility)).

Targets may include the input embedding (`embed_tokens`, BERT's `word_embeddings`), and `use_dora` applies. Quantization, `lora_modules_to_save` and `train_sinks: true` raise at startup. A PEFT tuner layer outside the backbone, or an adapter the save cannot fold (an `nn.MultiheadAttention` LoRA, trainable tokens), raises at trainer construction.

Injected LoRA is detected by its PEFT tuner layers, not by parameter name, so the fold only drops the adapter tensors those layers own. This means a remote-code backbone that uses `lora_*` parameter names for its own parameters (e.g. jina-embeddings-v3's LoRA parametrizations) is not treated as injected LoRA, and its saves retain those parameters.

## Saving

Saves go through the shared `save_checkpoint` ladder ([Checkpoints](../reference/checkpoints.md)), except under injected LoRA. There the save gathers the backbone itself and folds the adapters into each tensor as it arrives, the same out-of-place fold as the weight sync ([PEFT](../optimization/peft.md#weight-sync-to-the-rollout-server-in-online-rl)). It streams the base model's names through the same gathered writer, so a failed write raises on every rank. In either case all ranks run the gather collective and only the writer keeps the tensors. The ST pipeline config (`modules.json`, `sentence_bert_config.json`, the per-module directories) is written alongside, so the output loads with `SentenceTransformer(path)`.

The folded weights can be served but not resumed from, so every LoRA training checkpoint also saves the unfolded trainable tensors in `resume_adapter/`, in their live dtype and under their top-level parameter names. The run's `LoraConfig` is saved beside them as `adapter_config.json`, and the marker `resume_adapter.json` is written to the checkpoint root. On a non-shared filesystem, each node's save rank writes its own copy.

On resume, the model is built from the base in `model_name_or_path`, and the script re-injects the adapters. `EmbeddingTrainer._load_from_checkpoint` then restores them bit-exact before the optimizer state (`halo/trainers/embedding/injected_lora.py`). The folded weights are never read. The resume raises when:

- the model was loaded from the checkpoint itself
- a marked checkpoint is missing its adapter file
- the adapter file is for other target modules or another rank
- a LoRA run resumes an unmarked checkpoint, or a full fine-tune a marked one
- the scaling (`lora_alpha`, `use_rslora`, `use_dora`, `alpha_pattern`) changed or was not recorded, since names and shapes would match and the delta would silently rescale

The final `save_model()` export carries no resume state ([Merge-on-save checkpoints](../reference/checkpoints.md#merge-on-save-checkpoints)).

A full fine-tune resumes through `load_resume_weights`, which the trainer's `_weights_load_context` points at the backbone that the saves write. Under FSDP2 and pure TP that loader reads the checkpoint on a best-model load and on a resume whose model was built from the base (FSDP2 with `use_grouped_gemm: false`). When it declines, sentence-transformers' own reload runs (`_load_weights_through_base`). The optimizer state stays keyed by the `SentenceTransformer`.

Under FSDP2 (torchrun), TP, EP or the grouped-GEMM EP layers, the trainer refuses at construction any parameter outside the backbone that is trainable or that FSDP2 has sharded, such as a `Dense` head's. The distributed save writes those modules rank-locally and the resume reloads only the backbone. A frozen module that FSDP2 leaves unsharded because of its dtype is fine. One GPU and DDP (`accelerate launch`) without EP layers are unaffected, and the error points you there. A single GPU with EP layers saves through the ladder's EP saver, the only writer of their experts in the hub layout, with the pipeline config beside it.

## What to watch

The metrics reuse the sentence embeddings from the loss forward, so they do not add a forward pass. They cover the first 256 rows of each text group, on logging steps and on every eval batch. The eval metrics are prefixed with `eval_` (`eval_embed/norm`, …).

Each eval value is the mean of its per-batch values over every batch of every rank, weighted by the rows read. Every rank holds the same value, so you can use it for `metric_for_best_model`, `save_strategy: best` and early stopping. A batch that cannot define a metric, such as `embed/std` at one row or `embed/recall@10` with fewer than ten candidates, is left out of that metric's mean, and a metric that no batch defines is absent. The training values come from rank 0's own batch. Under TP or ETP with more than one data-parallel replica, a CLI `--dataloader_drop_last=false` pads the eval loader's final round with repeats of the split's first rows, which enter that round's means and its in-batch ranking candidates. A pre-sharded split is cut to the shortest rank's length and gets no padding. Plain DP and pure EP, which require `dataloader_drop_last: true`, drop the incomplete round instead.

| Metric | When | Reading |
|---|---|---|
| `embed/norm`, `embed/std` | always | Mean L2 norm (~1.0 when normalized) and per-dim std; std → 0 is collapse |
| `embed/cos_sim`, `embed/mrr`, `embed/recall@{1,3,10}` | ≥ 2 text groups | Anchor-positive similarity and in-batch ranking; should rise |
| `embed/neg_cos_sim`, `embed/triplet_margin` | ≥ 3 text groups | Negative similarity should fall |

High `embed/cos_sim` with low `embed/recall@1` is also collapse. If `embed/mrr` hits 1.0 early, the batch is too small.

## Testing a setup

```bash
pytest tests/cpu/trainers tests/cpu/config/test_embedding_pipeline_alignment.py -m cpu
torchrun --nproc_per_node=2 tests/gpu/trainers/other/test_embedding.py
```

The GPU suite trains MNRL, CoSENT and LoRA, and round-trips the gathered save and the LoRA merge, on `sentence-transformers/paraphrase-MiniLM-L3-v2`.

`tests/gpu/trainers/lora/test_embedding_lora_resume.py` resumes a run from its mid checkpoint and compares it with the uninterrupted one. It covers five backbone families (BERT, Qwen3, Qwen3.5, Gemma 4, GPT-OSS) on one GPU, FSDP2, accelerate DDP and pre-sharded data, and checks that stock `SentenceTransformer` serves every export with the configured pooling and `Normalize`.

- The LoRA rows (`--lora`) train the attention projections, with or without the input embedding, or the input embedding alone. The MoE families train on their stock experts. TP, EP and the ep1 EP layers must refuse the adapters.
- The full fine-tune (`--lora off`) also runs under TP (Qwen3, Qwen3.5, GPT-OSS), under EP, and on the ep1 EP layers. The last two use Gemma 4 and GPT-OSS, and GPT-OSS also runs the ep1 EP layers on a single GPU and with gradient checkpointing. The rows whose model has no EP layers also check the best-model load.

`tests/cpu/models/test_embedding_source_pipeline.py` checks the parallel loader's pipeline against the checkpoint's, and `tests/gpu/trainers/other/test_entry_scripts.py --method embedding --family gpt_oss` runs the script itself on a MoE.

## Related pages

- [Expert Parallelism](../parallelism/expert-parallelism.md) · [Tensor Parallelism](../parallelism/tensor-parallelism.md)
- [Dataset Formats](../data/dataset-formats.md) · [PEFT](../optimization/peft.md) · [Scripts Reference](../reference/scripts-reference.md)
