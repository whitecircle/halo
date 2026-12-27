# Pre-training (from scratch & continued)

Pretraining differs from [SFT](sft.md) in three ways: the model can be randomly initialized, the data is raw text (prepared by Halo, or tokenized by datatrove), and training is step-based. The trainer, launcher and checkpoints are the same as in SFT, and `scripts/training/sft.py` is the entry script.

`init_from_scratch` is accepted only by that script. Every other script raises on it, since it would silently fine-tune the pretrained weights. Continued pre-training, which loads a checkpoint and trains on raw text, works in every parallelism mode, but CP refuses packed data.

## Random initialization

```yaml
model_name_or_path: Qwen/Qwen3-4B   # architecture/config + tokenizer only
init_from_scratch: true             # random weights — no checkpoint read
```

```bash
torchrun --nproc_per_node=8 scripts/training/sft.py my-pretrain.yaml --init_from_scratch=true
```

The model is built on the meta device from the config. The family's own `_init_weights` then draws it on CPU, one module at a time, under a seed derived from the run's `seed` and the module's name. A fused expert bank is drawn one expert at a time, with the expert's index in the key (`halo/model_loading/parallel/keyed_init.py`). The weights therefore depend only on the seed and the config, so every rank and every layout of a job starts from the same ones. The run's global random state is not touched. Hosts with different ATen CPU capability (AVX512, or `ATEN_CPU_CAPABILITY=default`) can draw different values for the same seed.

The weights match `from_config`'s distribution, not its values, so one seed gives different weights than `from_config` does. A parameter that the family's `_init_weights` does not draw takes what `from_config` gives it, under the same key. That is either its module's own `reset_parameters`, as for a remote-code router, or transformers' default `_init_weights`, as for a remote-code norm whose constructor writes ones. A tensor that none of these draws is refused by name.

Every layout draws the weights in one of four ways:

- **The whole model on every rank:** data parallelism (DDP, FSDP2, `ep1`), CP, attention-only TP on a MoE, and EP with `ep_lazy_loading: false` hold the whole model on a rank. Every rank draws it on CPU, a node's ranks at a time, and the loader shards it as it shards a checkpoint.
- **Each rank's part:** the lazy EP loader (EP, EP+CP and EP+TP) and the PP stage loader plan the config-built model as they plan a checkpoint, and each rank draws only what it keeps (`halo/model_loading/parallel/sharded_init.py`). An EP rank draws its slice of every expert bank and the rest of the model, a node's ranks at a time as in the whole-model draw. A stage draws its layers, keyed on their names in the unsplit model, with no throttle across a node's stages. No rank holds the whole model, on the host or the GPU.
- **ETP:** the plan splits the expert axis across EP ranks only, and ETP narrows each expert after the draw, as it narrows a loaded one. So an EP+ETP rank draws its EP slice of every expert bank at full width on CPU, `expert_tp_size` times the expert weights it keeps, and pure ETP draws the whole model on every rank.
- **Dense TP:** every rank draws the whole dense model on CPU, a node's ranks at a time, and HF's `tp_plan` load keeps its shard of that draw, as it keeps its shard of a checkpoint. Each rank holds its whole draw until that load ends, so a node's host memory peaks at its local ranks times the model, regardless of `max_concurrent_loading`.

A family whose lazy load was never checked against `from_pretrained` (`supports_lazy_loading=False`, Cohere2 MoE) draws the whole model under EP and is refused under PP, as its checkpoint is. The copies several ranks hold of one parameter also come from one rank: DDP broadcasts rank 0's weights, and the FSDP2 wrap gives every HSDP replica the first replica's shards and every FSDP-ignored parameter DP rank 0's copy ([Data Parallelism → HSDP](../parallelism/data-parallelism.md#hsdp-hybrid-sharded-data-parallel)).

A resumed run restores its checkpoint. If it has EP layers, or uses CP or TP, the policy is loaded from the checkpoint and draws nothing. This is the case for every stock torchrun run at the default `use_grouped_gemm: true` ([Resuming training](../reference/checkpoints.md#resuming-training)). A `use_grouped_gemm: false` run with no EP, CP or TP draws the keyed weights first, and the trainer restores the checkpoint over them. A GptOss run's sinks keep the from-scratch handling they started with, so `reset_sinks` never neutralizes the trained ones.

Five setups are refused:

- **Adapters** (`use_peft: true`, on attention, experts or both) raise in `reject_peft_adapters_under_init_from_scratch`, before the parallelism config is built. The saved adapter records `model_name_or_path` as its base ([Checkpoints → PEFT (LoRA) saving](../reference/checkpoints.md#peft-lora-saving)), so the merges would fold it into the pretrained weights and an engine would serve it over those, not over the draw it was trained against. To train adapters over random weights, save the draw first ([A random-init checkpoint ahead of the job](#a-random-init-checkpoint-ahead-of-the-job)) and train them over that directory, which the adapter then names. `frozen_quantized_experts` trains adapters, so it is refused here too. Drop `init_from_scratch` for it, since a draw builds bf16 experts, never the release's packed banks.
- **Quantization** raises, because QLoRA loads pretrained weights.
- **A multimodal checkpoint** raises at the VLM load; `text_only_model: true` routes it to the text-only sibling, which does random-init.
- **A model with external tables** raises `ValueError` (`reject_random_init_tables`): Qwen3.8-Flash-Next's n-gram table is frozen and comes only from the checkpoint, so random weights would train against a pretrained table.
- **GptOss under CP** raises `ValueError`: CP needs `reset_sinks: true`, but a from-scratch run's drawn sinks are live and trained, and the Ulysses attention kernels never receive the sink column. Train it without CP.

Adapters are refused on a model drawn by `load_distributed_model(init_from_scratch=True)` wherever they would train or be written, whether a script or the caller built the model (`reject_adapters_over_drawn_weights`). A trainer built over PEFT or native expert adapters raises at construction, before any step. `save_peft_adapters` and `save_expert_lora_adapters` raise before writing, including the resume adapter of a `merge_expert_lora_on_save` checkpoint. PEFT adapters already trained over a draw in one process can be folded into it with `merge_and_unload()`, and the folded model saves as full weights with `save_pretrained`.

A from-scratch GptOss has no pretrained sinks to neutralize, so they stay live and only a sink-carrying attention backend is accepted: FA4, `flex_attention` or `eager`, never FA2 or SDPA.

`model_init_kwargs` overrides fields in the config, so you can resize the architecture before init. Each key is written to every config level that declares it, so a decoder field of a composite config (Qwen3.5/3.6, Gemma 4) reaches the nested `text_config` the model reads. A key no level declares raises, and `dtype` is refused.

```yaml
model_init_kwargs:
  num_hidden_layers: 24
  hidden_size: 2048
  num_attention_heads: 16
```

### A random-init checkpoint ahead of the job

Data parallelism, CP, attention-only TP, dense TP and EP with `ep_lazy_loading: false` draw the whole model on every rank. A checkpoint saves the host memory only for a loader that reads just its rank's part: lazy EP, PP and dense TP. Lazy EP and PP also draw only their part from scratch. Data parallelism, CP and attention-only TP on a MoE hold a whole model per rank either way. If the draw does not fit in each rank's host memory, materialize the random-init checkpoint once outside the distributed job, then train from it:

```python
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from halo.model_loading.parallel.keyed_init import build_keyed_model

config = AutoConfig.from_pretrained("Qwen/Qwen3-30B-A3B")
config.num_hidden_layers = 32   # optional resize before init
model = build_keyed_model(AutoModelForCausalLM, config, torch.bfloat16, seed=42, trust_remote_code=False)
model.save_pretrained("/mnt/init/fresh")
AutoTokenizer.from_pretrained("Qwen/Qwen3-30B-A3B").save_pretrained("/mnt/init/fresh")
```

`build_keyed_model` is the same draw `init_from_scratch` makes, so at the run's `seed` this checkpoint holds the weights every layout would start from. Point `model_name_or_path` at that directory and drop `init_from_scratch`. For GptOss, also set `reset_sinks: false`, since the default `true` would neutralize the sinks the draw gave it. Profile that artifact before committing to the long run ([benchmarks](../optimization/throughput-benchmarks.md#running-benchmarks)).

## Raw-text data preparation

Raw text is tokenized with document packing and no chat template:

```bash
python scripts/before_training/prepare_dataset.py \
    --input  "s3://my-bucket/raw/my_corpus" \
    --output "s3://my-bucket/preprocessed/my_corpus_packed" \
    --model_name_or_path "Qwen/Qwen3-4B" \
    --mode text --text_field text \
    --max_length 8192 --test_size 0.005 \
    --pack_sequences --packing_strategy bfd_split \
    --num_shards 256
```

`--mode text` tokenizes `--text_field` and appends an EOS per document, unless you set `--append_eos false` for a corpus that already delimits them. The packer receives complete documents, so the strategy decides what happens to the overflow. `bfd_split` carries it into later packs, where each fragment starts at position 0, sees none of its earlier half and loses its first token as a target. `bfd` discards every token beyond `--max_length`. `wrapped` splits the token stream across document boundaries. [Pre-Processing](../data/dataset-preparation.md#parameters) lists the flags.

`--num_shards` must be at least the data-parallel size, or the train split raises; how the ranks take and truncate shards is in [Data Loading](../parallelism/data-loading.md#pre-processed-sharded-datasets).

The SFT trainer detects the artifact and holds the run to its settings. Text mode bakes in `train_on_completions_only: false` while the training-side default is `true`, so you must set it in the YAML or startup raises. `max_length` must match the prep `--max_length` exactly, and a mismatch in either direction raises.

## Training from datatrove token folders

`token_sources` trains on folders that datatrove's `DocumentTokenizer` wrote, mixing them by weight, with no dataset preparation. Halo reads the file layout ([Dataset Formats](../data/dataset-formats.md#datatrove-token-folders)) and never imports datatrove, which is not in the image, so you tokenize in an environment of your own.

```python
# pip install datatrove, outside the Halo image
from datatrove.executor import LocalPipelineExecutor
from datatrove.pipeline.readers import ParquetReader
from datatrove.pipeline.tokens.tokenizer import DocumentTokenizer

LocalPipelineExecutor(
    pipeline=[
        ParquetReader("hf://datasets/HuggingFaceFW/fineweb-edu/sample/10BT"),
        DocumentTokenizer(
            output_folder="/data/tok/fineweb-edu",
            tokenizer_name_or_path="Qwen/Qwen3-4B",
            eos_token="<|endoftext|>",
            seed=0,
        ),
    ],
    tasks=16,
).run()
```

- `eos_token` appends that token to the end of every document. Without it, a tokenizer whose template adds nothing (Qwen3's) writes documents back to back. Halo takes document boundaries from each file's `.ds.index` either way, never from a separator.
- `seed` fixes the order in which `DocumentTokenizer` shuffles each task's documents. Without it, a re-run writes a different order. A resume onto a whole re-run is refused as a changed mix, but a re-run of some tasks can keep every window the fingerprint samples and pass.
- `DocumentTokenizerMerger` (one task) merges the per-task files into fewer, larger ones. You can train on
  either output.

```yaml
model_name_or_path: Qwen/Qwen3-4B
token_sources:
  - {name: web, path: s3://my-bucket/tok/fineweb-edu, weight: 7}
  - {name: code, path: /mnt/data/tok/code, weight: 3}
eval_token_sources:
  - {name: web-val, path: s3://my-bucket/tok/fineweb-edu-val}
max_length: 4096
max_steps: 50000
packing: true                         # each window is a packed row
train_sampling_strategy: sequential   # the mix is shuffled already
train_on_completions_only: false
per_device_train_batch_size: 4
gradient_accumulation_steps: 8
```

**Rows.** Each folder's non-empty `.ds` files are read in name order and cut into windows of `max_length` tokens. A window never crosses a file, and a file's tail is dropped if it is shorter than a window. A window is a packed row, written the way the `wrapped` packing writes one: positions restart at every document end the index records, and each document's first label is masked. A document cut at a window edge therefore loses one target there. Every other token trains, including the document separator. The row carries labels equal to its ids, so the collator never masks an id for matching the pad id (Qwen3, Qwen3.5 and gpt-oss pad with `<|endoftext|>`).

**Mix.** The weights are relative, so set them on every source or on none. With none set, each source gets its share of the windows. The weights become whole-sample quotas over a pattern of 4,096 samples. Every 4,096 consecutive samples hold each quota exactly, and a shorter stretch, such as one step's rows, stays within about two samples of its share. Each source's windows are drawn in a keyed permutation, so a source weighted past its size starts another pass, in a new order. A source whose quota rounds to zero is refused.

At startup, each source logs its share, its windows, the share of its tokens they hold and the number of passes it makes over the run. The mix holds nothing that grows with the token count (`halo/data/sources/token_mix.py`).

**Order.** Sample `i` is a pure function of `i`, the sources, `max_length` and the seed (`data_seed`, else `seed`). A step reads `G` rows, where `G` is `per_device_train_batch_size × gradient_accumulation_steps × data-parallel size`. Under pipeline parallelism the accumulation is the microbatch count, which splits the per-device batch, so `G` leaves it out. The run holds `max_steps × G` samples, and the sequential sampler gives step `t` the samples `[t·G, (t+1)·G)`, split across the data-parallel ranks. Tensor- and pipeline-parallel siblings read the same rows ([Data Loading](../parallelism/data-loading.md)).

**Resume.** A resume skips the `t` trained steps as `t·G` samples and reads the rows of the uninterrupted run, so it must keep `G`. A different data-parallel size can read the same rows if the per-device batch or the accumulation makes up for it. The optimizer state follows it to another world size unless EP, ETP or PP is on ([Checkpoints](../reference/checkpoints.md#resuming-under-another-layout)).

**Fingerprint.** The fingerprint records the order version, `max_length`, the seed, `G` as `rows_per_step`, and for each source its quota, token width, files and a digest of 16 evenly spaced windows. Each checkpoint carries it in `trainer_state.json`, under `stateful_callbacks` as `TokenMixCheckpointCallback`. The save publishes that file last, so every checkpoint a resume can pick has the fingerprint, wherever the run stopped. A resume whose live run differs in any field raises before the model load and names each change. Paths and `max_steps` are not part of it, so you can resume from moved folders or for a longer run.

**Several ranks and nodes.** At startup the ranks compare fingerprints of `token_sources`, then of `eval_token_sources`, in one all-reduce each. They compare file names, token counts and the 16-window digest, so a copy that differs only outside those windows passes. If one rank sees other files (a folder still being written, a stale NFS view, a node-local copy that differs), every rank raises and names the ranks and nodes that differ. On per-node storage, a local path must hold the same files on every node.

**S3 sources.** An `s3://` path is downloaded whole into the [S3 dataset cache](../data/s3-utilities.md), once per input-filesystem scope, and nothing streams from S3. The other ranks wait for their scope's download in one store join, bounded by `DIST_STORE_TIMEOUT_HOURS`. If a download is cut short, it starts from zero at the next launch, so stage a larger prefix with `aws s3 sync` and give its local path.

If a prefix has changed since it was cached, Halo refuses it and does not download it again, because a run reading the copy and the checkpoints trained on it need its files as they are. Remove the cached folder to fetch the new state, upload the new state under a new prefix, or point the source at the cached folder to keep training on it. A failed fetch names the source and its prefix.

**Reading and open files.** A rank reads a window with a positional read of its `.ds` file and takes the window's document ends from a memory map of the file's index. It keeps both open for the next row, up to 512 files per folder at two descriptors each. If a folder has more than 512 files, a row can reopen a file, which is a metadata request on a network filesystem. In that case, merge the folder with `DocumentTokenizerMerger`.

At startup, each rank raises its soft open-file limit toward the hard one, so it can hold every descriptor the folders can keep plus 512 for the rest of the run. If the hard limit is too low, the run is refused at startup. Either raise it (`docker run --ulimit nofile=N:N`) or merge the files.

A folder must not change while a run reads it. If a file is cut short, the run raises at its next row past the cut. If reading an index fails on a network filesystem, the rank ends with a bus error.

**Held-out folders.** Each `eval_token_sources` folder is read whole, in file order, as its own eval split. It is reported as `eval_<name>_loss` and takes no weight. The other eval metrics, such as `eval_mean_token_accuracy`, carry no folder name, so every folder logs them under one key. If an evaluation's last round is uneven, it is padded with the folder's first windows under data parallelism, weighed as a full batch on one rank, and dropped under `dataloader_drop_last`. A folder whose windows fill whole rounds of `per_device_eval_batch_size × data-parallel size` scores their exact token mean. Evaluation (`eval_strategy`, `eval_on_start` or the MTP acceptance gate) runs on these folders only, so it needs at least one. The gate takes exactly one, because it compares the last reading of its one key with the first.

These are **refused**, and each error names its remedy:

- `max_steps` unset, a sampler other than `sequential`, `packing` off, a `packing_strategy` or `eval_packing` off its default, `padding_free`;
- `ignore_data_skip: true`, which would train the resumed steps' rows again, and `auto_find_batch_size: true`, since a halved batch reads fewer than `G` rows a step and the resume skip miscounts;
- `dispatch_batches` or `split_batches` on under `accelerator_config`, which change the rows a step reads or a resume skips, and `even_batches` off, which hangs the evaluation of a held-out folder that does not split evenly over the ranks;
- `dataloader_in_order: false` with loader workers, since a batch returned out of turn trains at another step than the resume skips;
- evaluation without `eval_token_sources`, the MTP acceptance gate with more than one, and a `metric_for_best_model` other than a held-out folder's `eval_<name>_loss` (a token run logs no `eval_loss`, which `load_best_model_at_end` reads unless told otherwise);
- `train_on_completions_only: true`, and `dataset`, `dataset_ratio`, `test_size` or a rendering field (`conversation_field`, `images_field`, `system_prompt`, `tools_field`, `reasoning_effort_field`, `tree_packing`, …) beside `token_sources`;
- context parallelism, which refuses packed rows, before any folder is read;
- a `.ds` without its `.ds.index` or `.ds.metadata`, a file whose index ends elsewhere than its tokens (a partial write or copy), and a folder with no window of `max_length`;
- a metadata line naming `Unknown Tokenizer`, which `DocumentTokenizerMerger` writes over inputs without metadata, with a guessed token width;
- a folder mixing token widths, and trained or held-out folders of two token widths: datatrove writes 2-byte ids up to a vocabulary of 65,536 and 4-byte ids past it, so two widths are two tokenizers;
- a resume onto a checkpoint whose `trainer_state.json` carries no fingerprint, or whose mix or `rows_per_step` differs from the live run's;
- a run without `token_sources` that resumes a token run's checkpoint, because its trainer state would carry the fingerprint into every checkpoint that run saves;
- a sampled window holding an id at or past the model's vocabulary.

Metadata that names more than one tokenizer across the folders, or one other than the run's, only warns and lists each folder's names, since a local path spells the same tokenizer differently.

Halo does not tokenize for these runs, read `.ds.loss` masks or Megatron `.bin`/`.idx` folders, pack whole documents without cutting them, change the mix on resume or report training metrics per source.

## Step-based training

```yaml
max_steps: 200000
lr_scheduler_type: cosine
warmup_steps: 2000
learning_rate: 3.0e-4
save_steps: 1000
max_grad_norm: 1.0
train_on_completions_only: false   # matches the text-mode artifact
```

`warmup_steps` behaves as on [SFT](sft.md#learning-rate-and-global-batch-size). `max_grad_norm` clips on the global gradient norm reduced across all DP/EP/TP shards ([clipping](../reference/trainer-architecture.md#ep-aware-gradient-clipping)).

Under `bf16` with a stock AdamW, the optimizer is AdamWBF16 with stochastic rounding, unless accelerate manages DDP ([BF16 Optimizer](../optimization/bf16-optimizer.md)). Checkpoints are written as HF-standard safetensors sharded at `save_max_shard_size`, and under EP, ETP or PP an exact optimizer resume needs the same world size ([Checkpoints](../reference/checkpoints.md#resuming-under-another-layout)).

For MoE pre-training, balance the router from step 0. [`BalancingBiasCallback`](callbacks.md#balancingbiascallback) implements DeepSeek-V3's aux-loss-free bias update.

## Large corpora

There is no streaming path. `datasets` loads at `keep_in_memory=False`, so the corpus is memory-mapped from Arrow. The whole dataset must fit on disk, but it does not need to fit in RAM. For a multi-terabyte corpus, split it at the source, tokenize each batch to its own prefix with `prepare_dataset.py`, and train the phases in sequence. A `token_sources` run refuses `ignore_data_skip` and a mix that changed on resume, so its next phase is a new run from the last checkpoint's weights.

Every phase, including the first, runs a schedule that does not read `max_steps`, such as `constant_with_warmup` with `warmup_steps` as a step count. The scheduler is rebuilt over each phase's `max_steps`, so a decaying schedule ends a phase near zero and jumps back up in the next. Each phase after the first resumes from the previous phase's last checkpoint with two settings, since a resume counts the steps already trained against the new prefix:

- `ignore_data_skip: true`, or the resume skips the new prefix's first batches as if the earlier steps had read them.
- `max_steps` set to the steps trained so far plus this phase's, or the earlier steps count toward this phase's length.

Resuming in the middle of a phase starts a new pass over its prefix, as `ignore_data_skip` skips no batch, so raise that phase's `max_steps` by the number of steps it had trained.

Keep `--max_length` and `--model_name_or_path` the same across batches so the shards stay interchangeable, and point `TMPDIR` and `HF_DATASETS_CACHE` at the large volume. Do not mix prepared prefixes with a `dataset:` list, because only a single string path is probed for the pre-processed stamp, and list entries load whole, with no per-rank sharding. For a weighted mix of tokenized sources, use [`token_sources`](#training-from-datatrove-token-folders). `dataset_ratio` (a keep fraction, broadcast or one per entry) applies to raw sources, single or mixed.

Set `DIST_SHARED_FILESYSTEM=0` for per-node local storage ([Filesystem](../data/filesystem-handling.md)).

## Related pages

- [SFT](sft.md) · [Pre-Processing](../data/dataset-preparation.md) · [Distributed Data Loading](../parallelism/data-loading.md)
- [Multi-Node Training](../parallelism/multi-node.md) · [Checkpoints & Resume](../reference/checkpoints.md) · [Scale & Limits](../reference/scale-and-limitations.md)
