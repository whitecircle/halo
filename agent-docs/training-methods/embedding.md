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

Setting `matryoshka_weights` without `matryoshka_dimensions` raises, because the weights are only used by `MatryoshkaLoss` and the run would otherwise train the plain loss with the weights dropped. A length mismatch also raises.

## Configuration

[EmbeddingConfig](../reference/configuration-reference.md#embeddingconfig) lists the types and defaults.

`max_length` is used to set the `max_seq_length` of the pipeline, which the sentence-transformers collator passes for every text column. When you run the entry script, `null` or a non-positive value is resolved to the context window of the backbone. If you build the `EmbeddingTrainer` yourself, it refuses a non-positive value.

When using MNRL, `batch_sampler: no_duplicates` or `no_duplicates_hashed` avoids false negatives in the batch, and `group_by_label` is for the batch-triplet losses. All three are refused under TP, ETP or a pre-sharded dataset, as those runs use Halo's DP-sharded loader, which builds plain batches.

On any multi-process launch, sentence-transformers sets `dataloader_drop_last` to `true` and logs a warning, even if you set it to `false` in the YAML. This also affects the eval loader, which then drops its last incomplete round. You can override it with a CLI `--dataloader_drop_last=false`. That raises right after the datasets are loaded if you have a multi-process plain DP or pure EP run over a map-style dataset that is not pre-sharded. The sentence-transformers loader shards its batch sampler with `even_batches` off, so if it kept the remainder, some ranks would do one more step than the others, and the run would hang in that step.

If your dataset is an iterable that is not pre-sharded, a multi-process plain DP or pure EP run raises unless you set `accelerator_config.dispatch_batches: false` and either `split_batches: true` or at most one file shard per process. By default, Accelerate dispatches an iterable by concatenating the collated batches, which fails on the string modality fields from the collator. An iterable with more shards than processes is split by shard, and not evenly, regardless of what `drop_last` is set to.

`pooling_mode`, `normalize_embeddings` and `max_length` describe the pipeline that both loading paths train, and each path aligns the checkpoint's own pipeline with these fields. The parallel loader does this after rebuilding the checkpoint's `Pooling` and `Normalize`. Over a bare backbone, it builds these modules from the fields.

The value you set for `pooling_mode` is applied even if it is different from the checkpoint's, and it is logged, so set it deliberately. If you set `normalize_embeddings: false`, and the checkpoint ends with a `Normalize` module, the run raises, because dropping that module would silently change the similarity scale. It also raises if there is no `Pooling` module in the pipeline.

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

You can also use `halo launch embedding <config> --nproc 8`, which builds the same line. In `examples/embedding/` there are recipes for Qwen3-Embedding, Qwen3.5, GPT-OSS and Gemma 4. All of them use `loss_type: mnrl`, `pooling_mode: lasttoken`, `max_length: 512` and `batch_sampler: no_duplicates`. If you use TP or ETP, change the sampler to `batch_sampler`.

Qwen3-Embedding-4B is a decoder-based embedder, so use `pooling_mode: lasttoken` and not `mean`. It is also a long-context model, so unless you are embedding long documents, keep `max_length` low.

When you use EP or TP, the backbone is loaded with the parallel loader, like in any other trainer, into `PreloadedTransformer` (`halo/trainers/embedding/preloaded_transformer.py`). This is also the case at `expert_parallel_size: 1` for a MoE whose family has an EP layer class, when `use_grouped_gemm` (on by default) asks for the grouped-GEMM EP layers. sentence-transformers' own `Transformer` reloads from a path, so it would throw away the EP and TP patches, and its own load would build the stock experts.

This pipeline rebuilds the rest of a sentence-transformers checkpoint from its files before any weights are loaded: each `Pooling` from its saved config, a `Normalize`, the `do_lower_case` of the backbone module, and the `prompts`, `default_prompt_name` and `similarity_fn_name`. It aligns them with the config the same way sentence-transformers' own load does. So if the config specifies a different pooling mode, the config wins with a warning, and dropping the checkpoint's `Normalize` raises.

If the pipeline in the checkpoint contains any other module, such as a `Dense` head, it raises, because the run would train and export without it. A bare backbone gets the configured pooling and normalization. Under `accelerate launch`, the EP layers are refused, as for every trainer, so set `use_grouped_gemm: false` there.

The load uses the attention that the loader picks, except on Blackwell, where a softcapped backbone (Gemma 2) uses FA2 if its training or evaluation batch has more than one row. The reason is that sentence-transformers pads each text column's batch, and a padded batch reaches the varlen kernels of FA4, which Halo does not run with a softcap. If you pin `flash_attention_4` and the load keeps it for such batches, the run raises before any weight is loaded ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)).

The plain ST loader, with its stock experts, is used for every other backbone: a dense one, a MoE that no EP layer class wraps (Mixtral), or any MoE at `use_grouped_gemm: false`. This loader applies the same family patches as the parallel loader. The backend-independent patches, like Zaya's checkpointing refusal, are applied even if no backend is pinned. Because it does not build any EP layer, `fp32_router` and `fp32_experts` raise there before any weight is loaded.

When it is constructed, `EmbeddingTrainer` calls `patch_sentence_transformer_gradient_checkpointing()` from that same module. The patch covers both names transformers uses to make this call, `activation_checkpointing_enable`, which is the one its trainer tries first, and `gradient_checkpointing_enable`. Both are routed to the transformers model in the pipeline, with `every_n_layers` and `offload`, and it raises if the pipeline does not have such a model. sentence-transformers' own methods drop these keywords in 6.1, and in 6.3 they enable nothing on a pipeline without a transformers model.

## PEFT / LoRA

With `use_peft: true`, LoRA is injected in place (`inject_adapter_in_model`) and all other parameters are frozen. The adapters only go into the transformer backbone, `model[0].auto_model`, and `lora_task_type` is never read. LoRA works on one GPU, or with DDP or FSDP2 data parallelism.

EP, including pure ETP, raises when the trainer is constructed. When saving, the adapters are folded over the backbone's own parameters. Under EP, those are the expert shards on each rank, under their local names, so the checkpoint would not load anywhere. The grouped-GEMM EP layers also raise at `expert_parallel_size: 1`, because their parameters keep the layers' own expert layout. You can still train such a MoE with LoRA at `use_grouped_gemm: false`, on its stock experts. The script checks for both cases and rejects them before the model is loaded, and the trainer mixin's LoRA gate rejects TP ([PEFT → Parallelism compatibility](../optimization/peft.md#parallelism-compatibility)).

You can target the input embedding too (`embed_tokens`, BERT's `word_embeddings`), and `use_dora` applies. At startup, quantization, `lora_modules_to_save` and `train_sinks: true` all raise. Trainer construction raises if there is a PEFT tuner layer outside the backbone, or an adapter that the save cannot fold (an `nn.MultiheadAttention` LoRA, trainable tokens).

Halo detects injected LoRA by its PEFT tuner layers, not by parameter name. The fold therefore only drops the adapter tensors that those layers own. If you have a remote-code backbone that uses `lora_*` parameter names for its own parameters (e.g. jina-embeddings-v3's LoRA parametrizations), it is not treated as injected LoRA and its saves keep those parameters.

## Saving

Every save writes the ST pipeline config (`modules.json`, `sentence_bert_config.json`, the per-module directories) alongside the weights, so you can load the result with `SentenceTransformer(path)`. The weights go through the shared `save_checkpoint` ladder ([Checkpoints](../reference/checkpoints.md)), except when LoRA is injected into the model.

In that case the save gathers the backbone itself and folds the adapters into each tensor as it arrives, the same out-of-place fold as the weight sync ([PEFT](../optimization/peft.md#weight-sync-to-the-rollout-server-in-online-rl)). It also streams the base model's names through the same gathered writer, so if the write fails, every rank raises. In either case, every rank runs the gather collective, and only the writer keeps the tensors.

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
