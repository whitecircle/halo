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

The weights depend only on the seed and the config, so every rank and every layout of a job starts from the same ones. That follows from how they are drawn: Halo builds the model on the meta device from the config, and the family's own `_init_weights` then initializes it on the CPU, one module at a time, each with a seed derived from the run's `seed` and the module's name. If the model has a fused expert bank, that is drawn one expert at a time, with the expert's index in the key (`halo/model_loading/parallel/keyed_init.py`). The run's global random state is not touched. Hosts with different ATen CPU capability (AVX512, or `ATEN_CPU_CAPABILITY=default`) can draw different values for the same seed.

The weights are drawn from the same distributions as `from_config`, but they are not the same values, so a given seed does not reproduce the same weights as `from_config`.

If a parameter is not drawn by the family's `_init_weights`, then it is initialized the same way as in `from_config`, under the same key. This is either the module's own `reset_parameters`, as for a router defined in remote code, or the default `_init_weights` of transformers, as for a norm defined in remote code whose constructor sets it to ones. Any tensor that none of these functions draws is refused by name.

The weights are drawn in one of four ways, depending on the layout:

- **The whole model on every rank:** Data parallelism (DDP, FSDP2, `ep1`), CP, attention-only TP on a MoE, and EP with `ep_lazy_loading: false` all have the whole model on every rank. Every rank draws it on the CPU, a node's ranks at a time, and the loader shards it as it would a checkpoint.
- **Each rank's part:** No rank holds the whole model, on the host or on the GPU, with the lazy EP loader (EP, EP+CP and EP+TP) and the PP stage loader. They plan the config-built model the way they plan a checkpoint, and each rank draws only the weights it keeps (`halo/model_loading/parallel/sharded_init.py`). For EP, that is the rank's slice of every expert bank and the rest of the model, a node's ranks at a time, like the whole-model draw. For PP, each stage draws its layers, keyed on the names of the layers in the unsplit model, with no throttle across the stages of a node.
- **ETP:** The plan splits the expert axis across the EP ranks only, and ETP narrows each expert after the draw, the same way it narrows a loaded expert. Pure ETP therefore draws the whole model on every rank, and each rank of an EP+ETP run draws its EP slice of every expert bank at full width on the CPU, `expert_tp_size` times the expert weights it keeps.
- **Dense TP:** The whole dense model is drawn on the CPU by every rank, a node's ranks at a time. HF's `tp_plan` load then keeps the shard of that draw it would keep from a checkpoint. Because each rank holds on to its whole draw until that load is complete, the host memory use on a node peaks at that node's local ranks times the model, no matter what you set `max_concurrent_loading` to.

If the lazy load of a family was never verified against `from_pretrained` (`supports_lazy_loading=False`, Cohere2 MoE), the family draws the whole model under EP and is refused under PP, the same as its checkpoint. When several ranks hold a copy of the same parameter, those copies also come from one rank. DDP broadcasts rank 0's weights, and the FSDP2 wrap gives every HSDP replica the shards of the first replica and every FSDP-ignored parameter DP rank 0's copy ([Data Parallelism → HSDP](../parallelism/data-parallelism.md#hsdp-hybrid-sharded-data-parallel)).

A resumed run restores its checkpoint. With EP layers, CP or TP, the policy is loaded from the checkpoint and draws nothing, and this is the case for every stock torchrun run at the default `use_grouped_gemm: true` ([Resuming training](../reference/checkpoints.md#resuming-training)). With `use_grouped_gemm: false` and neither EP, CP nor TP, the keyed weights are drawn first, and the trainer restores the checkpoint on top of them. A GptOss run keeps the from-scratch handling its sinks started with, so `reset_sinks` never neutralizes the trained ones.

`init_from_scratch` is refused in the following five cases:

- **Adapters** (`use_peft: true`), whether on attention, the experts or both, raise in `reject_peft_adapters_under_init_from_scratch`, which runs before the parallelism config is constructed. The adapter is saved with `model_name_or_path` as its base model ([Checkpoints → PEFT (LoRA) saving](../reference/checkpoints.md#peft-lora-saving)), so the merges would apply it on top of the pretrained weights, and an engine would serve it over those, not over the randomly initialized weights on top of which it was trained. To train adapters on top of randomly initialized weights, save those weights first ([A random-init checkpoint ahead of the job](#a-random-init-checkpoint-ahead-of-the-job)) and train the adapters on top of that directory. The adapter then names that directory as its base model. `frozen_quantized_experts` also trains adapters, and so it is refused here too. Turn off `init_from_scratch` in that case, because a random draw builds bf16 experts, never the packed banks of a release.
- **Quantization** raises, because QLoRA loads pretrained weights.
- **A multimodal checkpoint** raises when you load the VLM. If you want a random init, you can set `text_only_model: true`, which loads the text-only sibling model, and that can be randomly initialized.
- **A model with external tables** raises a `ValueError` in `reject_random_init_tables`. Qwen3.8-Flash-Next has a frozen n-gram table, which can only be loaded from the checkpoint, so random weights would be trained against a pretrained table.
- **GptOss under CP** raises a `ValueError`. CP requires `reset_sinks: true`, but the sinks that a from-scratch run draws are live and trained, and the Ulysses attention kernels never see the sink column. Train GptOss without CP.

On a model drawn by `load_distributed_model(init_from_scratch=True)`, adapters are refused wherever they would be trained or written, whether the model was built by a script or by the caller (`reject_adapters_over_drawn_weights`). If you create a trainer over PEFT or native expert adapters, it raises when you construct it, before any step is run. `save_peft_adapters` and `save_expert_lora_adapters` raise before any file is written, including for the resume adapter of a `merge_expert_lora_on_save` checkpoint. PEFT adapters that you already trained over a draw in one process can be folded into that model with `merge_and_unload()`, and you can save the result as full weights with `save_pretrained`.

Since a from-scratch GptOss has no pretrained sinks to neutralize, the sinks stay live, and only attention backends that carry sinks are accepted: FA4, `flex_attention` or `eager`, never FA2 or SDPA.

You can change the architecture before initialization by using `model_init_kwargs` to override fields in the config.

Every key you set is written to every config level that declares it. If you set a decoder key for a composite config (Qwen3.5/3.6, Gemma 4), then it is written to the nested `text_config`, which is what the model reads.

If no level declares a key, that raises, and `dtype` is refused.

```yaml
model_init_kwargs:
  num_hidden_layers: 24
  hidden_size: 2048
  num_attention_heads: 16
```

### A random-init checkpoint ahead of the job

Data parallelism, CP, attention-only TP, dense TP and EP with `ep_lazy_loading: false` all draw the whole model on every rank.

A checkpoint saves the host memory only for a loader that reads just its rank's part of the model. That is the case for lazy EP, PP and dense TP. Lazy EP and PP also draw only the part they hold when initializing from scratch. Data parallelism, CP and attention-only TP on a MoE hold a whole model per rank, whether you initialize from a checkpoint or from scratch.

If the draw doesn't fit in each rank's host memory, materialize the random-init checkpoint once, outside the distributed job, and train from it:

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

`build_keyed_model` makes the same draw that `init_from_scratch` would, so at the run's `seed` this checkpoint contains the weights that each layout would start from. Point `model_name_or_path` at this directory, and remove `init_from_scratch`. For GptOss, you should also set `reset_sinks: false`, because otherwise the default `true` would neutralize the sinks that come from the random initialization.

You should profile this artifact before starting the long run (see [benchmarks](../optimization/throughput-benchmarks.md#running-benchmarks)).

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

`--mode text` tokenizes the text in `--text_field` and appends an EOS at the end of each document. If the documents are already delimited in your corpus, then set `--append_eos false`.

The packer receives complete documents, so the packing strategy determines what happens to the overflow. With `bfd_split`, the overflow is included in later packs. There, each fragment starts at position 0, it doesn't see any of the earlier part of the document, and its first token is not used as a target. With `bfd`, all of the tokens past `--max_length` are discarded. With `wrapped`, the token stream is split across document boundaries. See [Pre-Processing](../data/dataset-preparation.md#parameters) for the flags.

`--num_shards` must be at least the data-parallel size, or the train split raises. See [Data Loading](../parallelism/data-loading.md#pre-processed-sharded-datasets) for how the ranks take and truncate the shards.

The SFT trainer detects this type of artifact and enforces the settings in it. In text mode, the dataset is prepared with `train_on_completions_only: false`, while the default on the training side is `true`, so you have to set the value of the prep in the YAML or startup raises.

`max_length` must also exactly match the `--max_length` used to prepare the dataset. If it is greater than or less than the value used to prepare the dataset, startup raises.

## Training from datatrove token folders

`token_sources` lets you train directly on folders that you generated with datatrove's `DocumentTokenizer`. You can mix several folders by weight, and there is no dataset preparation step.

Halo reads the file layout ([Dataset Formats](../data/dataset-formats.md#datatrove-token-folders)), but it never imports datatrove, which is not installed in the image, so you need to run datatrove in an environment of your own.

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

**Rows.** A folder's non-empty `.ds` files are read in name order, and each is cut into windows of `max_length` tokens. A window never spans two files, and a file loses its tail if that is too short to fill a window. A window becomes a packed row, written the same way `wrapped` packing writes one: positions restart at every document end the index records, and the first label of each document is masked. A document that is cut at a window edge loses one target there, but every other token is trained on, including the document separator. The row carries labels equal to its ids, so the collator never masks an id because it matches the pad id (Qwen3, Qwen3.5 and gpt-oss pad with `<|endoftext|>`).

**Mix.** Set the weights on every source or on none, because they are relative. If you don't set them, each source gets its share of the windows. The weights become whole-sample quotas over a pattern of 4,096 samples. Any 4,096 consecutive samples hold each quota exactly, and a shorter stretch, like the rows in one step, is within about two samples of its share. Each source's windows are drawn in a keyed permutation, so a source that is weighted beyond its size starts another pass, in a new order. A source with a quota that rounds to zero is refused.

At startup, each source logs its share of the mix, how many windows it has, the share of its tokens those windows hold and how many passes it makes over the run. The mix itself holds nothing that scales with the token count (`halo/data/sources/token_mix.py`).

**Order.** Sample `i` is a pure function of `i`, the sources, `max_length` and the seed (`data_seed`, or `seed` if you don't set it). A step reads `G` rows, where `G` is `per_device_train_batch_size × gradient_accumulation_steps × data-parallel size`. Under pipeline parallelism, the accumulation is the microbatch count, which is how the per-device batch is split, so `G` doesn't include it. The run is made of `max_steps × G` samples, and the sequential sampler gives step `t` the samples `[t·G, (t+1)·G)`, which are split across the data-parallel ranks. Ranks that are tensor- or pipeline-parallel siblings read the same rows ([Data Loading](../parallelism/data-loading.md)).

**Resume.** A resume skips over the `t` steps that were already trained, that is, `t·G` samples, and reads the same rows as if the run had not been interrupted, so you must keep `G`. You can change the data-parallel size and still read the same rows, as long as the per-device batch or the accumulation compensates. The optimizer state also carries over to another world size, unless EP, ETP or PP is on ([Checkpoints](../reference/checkpoints.md#resuming-under-another-layout)).

**Fingerprint.** The fingerprint contains the order version, `max_length`, the seed, `G` as `rows_per_step`, and for each source the quota, token width, files and a digest of 16 evenly spaced windows. It is saved with every checkpoint in `trainer_state.json` under `stateful_callbacks` as `TokenMixCheckpointCallback`. The save publishes the file last, so every checkpoint that a resume can pick up contains the fingerprint, regardless of where the run stopped. If any field in the live run differs from the fingerprint in the checkpoint, the resume raises an error before loading the model and names each change. Paths and `max_steps` are not part of the fingerprint, so you can resume from moved folders or use the checkpoint to continue for a longer run.

**Several ranks and nodes.** If one rank sees different files (a folder that is still being written, a stale NFS view or a node-local copy that differs), then every rank raises and names the ranks and nodes that differ. The ranks find this at startup by comparing fingerprints of `token_sources`, then of `eval_token_sources`, in one all-reduce each. The fingerprints contain the file names, the token counts and the 16-window digest, so a copy that differs from the others only outside those windows passes the check. If you use per-node storage, a local path must have the same files on every node.

**S3 sources.** Nothing is streamed from S3. An `s3://` path is downloaded whole into the [S3 dataset cache](../data/s3-utilities.md), once per input-filesystem scope, and the other ranks wait for their scope's download in a single store join, bounded by `DIST_STORE_TIMEOUT_HOURS`. If a download is cut short, it starts from zero at the next launch, so stage a larger prefix with `aws s3 sync` and provide the local path.

If a prefix has changed since it was cached, Halo refuses it and does not download it again, because the files have to stay as they are for a run that is reading the copy and for the checkpoints that were trained on it. You can delete the cached folder to fetch the new state, upload the new state to a new prefix, or point the source at the cached folder and continue training on it. The error message of a failed fetch names the source and its prefix.

**Reading and open files.** A rank reads a window by doing a positional read on its `.ds` file, and it gets the document ends for the window from a memory map of the file's index. It keeps both open for the next row, for up to 512 files per folder, which is two file descriptors per file. If a folder has more than 512 files, a row may have to reopen a file, and that is a metadata request on a network filesystem. Merge such a folder with `DocumentTokenizerMerger`.

Each rank raises its soft limit on open files toward the hard limit at startup. It does this so that it can hold all the file descriptors that its folders can keep open, plus 512 more for the rest of the run.

If the hard limit is too low to allow this, the run is refused at startup. Either raise the limit (`docker run --ulimit nofile=N:N`), or merge the files.

A folder must not be modified while a run is reading it. If a file is cut short, the run raises an error at the next row it tries to read past the cut. If reading an index fails on a network filesystem, the rank dies with a bus error.

**Held-out folders.** Each folder in `eval_token_sources` is read in full, in file order, as its own eval split. It is reported as `eval_<name>_loss` and takes no weight. The other eval metrics, like `eval_mean_token_accuracy`, do not carry the name of a folder, so every folder logs them under a single key. If the last round of an evaluation is uneven, it is padded with the folder's first windows under data parallelism, weighted as a full batch on one rank, and dropped under `dataloader_drop_last`. A folder whose windows evenly fill rounds of `per_device_eval_batch_size × data-parallel size` is scored as the exact mean of its tokens. Only these folders are used for evaluation (`eval_strategy`, `eval_on_start` or the MTP acceptance gate), so evaluation needs at least one. The gate takes exactly one, because it compares the last reading of its single key to the first.

These are all **refused**, and each error message tells you how to fix it:

- `max_steps` unset, a sampler other than `sequential`, `packing` off, `packing_strategy` or `eval_packing` off their default, or `padding_free`;
- `ignore_data_skip: true`, because it would train on the rows of the resumed steps again, or `auto_find_batch_size: true`, because a halved batch reads fewer than `G` rows per step and the resume skip would miscount;
- `dispatch_batches` or `split_batches` on under `accelerator_config`, because they change the rows a step reads or a resume skips, or `even_batches` off, because it hangs the evaluation of a held-out folder that does not evenly divide over the ranks;
- `dataloader_in_order: false` with loader workers, because a batch returned out of turn would be trained at a different step than the resume skips;
- evaluation without `eval_token_sources`, an MTP acceptance gate with more than one, or a `metric_for_best_model` other than the `eval_<name>_loss` of a held-out folder (a token run does not log `eval_loss`, which `load_best_model_at_end` reads unless told otherwise);
- `train_on_completions_only: true`, or `dataset`, `dataset_ratio`, `test_size` or any of the rendering fields (`conversation_field`, `images_field`, `system_prompt`, `tools_field`, `reasoning_effort_field`, `tree_packing`, ...) alongside `token_sources`;
- context parallelism, which refuses packed rows, before any folder is read;
- a `.ds` that is missing its `.ds.index` or `.ds.metadata`, a file with an index that does not end where its tokens end (a partial write or copy), and a folder with no window of `max_length`;
- a metadata line that says `Unknown Tokenizer`, which `DocumentTokenizerMerger` writes over input with no metadata, with a guessed token width;
- mixed token widths in a folder, and trained or held-out folders that have two token widths: datatrove writes 2-byte ids up to a vocabulary of 65,536 and 4-byte ids past it, so two token widths mean two tokenizers;
- resuming a checkpoint that has no fingerprint in its `trainer_state.json`, or that has a different mix or `rows_per_step` from the live run;
- running without `token_sources` while resuming a token run's checkpoint, because the trainer state would carry the fingerprint into every checkpoint saved by that run;
- a sampled window with an id that is at or past the model's vocabulary.

If the metadata names more than one tokenizer across the folders, or a tokenizer that is not the one used for the run, Halo only warns and lists the names of each folder, since the same tokenizer is spelled differently in a local path.

Halo does not tokenize for these runs, nor does it read `.ds.loss` masks or Megatron `.bin`/`.idx` folders. It also does not pack whole documents without cutting them, change the mix on resume or report training metrics per source.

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

There is no streaming path. The whole dataset must fit on disk, but it does not need to fit in RAM, because `datasets` loads with `keep_in_memory=False` and the corpus is memory-mapped from Arrow.

For a multi-terabyte corpus, split it at the source. Then tokenize each batch to its own prefix with `prepare_dataset.py`, and train the phases in sequence. With `token_sources`, the next phase is a new run from the weights in the last checkpoint, because such a run refuses `ignore_data_skip` and a mix that changed on resume.

For each phase, including the first, you need a schedule that doesn't read `max_steps`, like `constant_with_warmup` with a step count for `warmup_steps`. The scheduler is rebuilt over the phase's `max_steps`, so if you use a decaying schedule it decays close to zero by the end of the phase, and then jumps back up in the next one.

For each phase after the first, you resume from the last checkpoint of the previous phase. When you resume, the steps already trained are counted against the new prefix, so you need to set two things:

- `ignore_data_skip: true`, otherwise the resume skips the first batches of the new prefix, as if the earlier steps had already read them.
- `max_steps` to the sum of all steps trained so far and this phase's steps, otherwise the earlier steps count toward this phase's length.

If you resume in the middle of a phase, it starts a new pass over its prefix, because `ignore_data_skip` does not skip any batches. In that case, you need to increase the `max_steps` for that phase by the number of steps that it had already trained.

To keep the shards interchangeable, use the same `--max_length` and `--model_name_or_path` in all of the batches. `TMPDIR` and `HF_DATASETS_CACHE` should point to the large volume.

Do not mix prepared prefixes with a `dataset:` list, because Halo only probes for the pre-processed stamp on a single string path, and if you give it a list, it loads each entry in its entirety, without any per-rank sharding.

For a weighted mix of tokenized sources, use [`token_sources`](#training-from-datatrove-token-folders). `dataset_ratio` (a keep fraction, either broadcast or one per entry) applies to raw sources, either single or mixed.

Set `DIST_SHARED_FILESYSTEM=0` for per-node local storage ([Filesystem](../data/filesystem-handling.md)).

## Related pages

- [SFT](sft.md) · [Pre-Processing](../data/dataset-preparation.md) · [Distributed Data Loading](../parallelism/data-loading.md)
- [Multi-Node Training](../parallelism/multi-node.md) · [Checkpoints & Resume](../reference/checkpoints.md) · [Scale & Limits](../reference/scale-and-limitations.md)
