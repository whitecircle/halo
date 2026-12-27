# Distributed Data Loading

Each parallelism mode shards data differently, depending on which ranks need the same batch.

| Mode | Data requirement | Reason |
|------|------------------|--------|
| DDP | Each rank gets different data | Standard data parallelism |
| EP | Each rank gets different data | EP is orthogonal to DP: it routes tokens to experts and returns them to the origin rank |
| TP | Ranks in a TP group get the same data | Weights are sharded; all shards need the same activations, combined by AllReduce |
| CP | Ranks in a CP group get the same sequence | The sequence is split across ranks (Ulysses) |
| Expert TP | Ranks in an expert-TP group get the same data | Expert FFN is sharded across the group |
| PP | The stages of one pipeline chain get the same batch | Stage 0 reads its `input_ids`, the last stage its `labels` |

Each rank reads its own copy of the source, such as a per-node S3 cache, a pre-staged directory or a cached
hub revision, so the load checks that the ranks have the same rows before any rank trains on them
(`halo/data/sources/replica_identity.py`).

For a replicated load, Halo compares each split's row count, schema and a digest of 16 evenly spaced rows
across the world. Media columns are excluded, whether decoded or not and at any depth, because their stored
paths can name a node's own cache. For a sharded load, it compares each split's `shard_index.json` across
the world and the same row identity among the ranks sharing a DP rank (TP/CP/ETP siblings and pipeline
chains). A disagreement raises `ValueError` on every rank. The row-identity check names the ranks and nodes
holding each version, and the shard-index check lists each split's distinct digests and rank 0's mapping.
Without these checks, a stale node would train on different rows.

## Data parallel size

`data_parallel_size` is the number of distinct batches, derived in
[Stacking the dimensions](README.md#stacking-the-dimensions) and listed per mode in
[Supported combinations](README.md#supported-combinations).

It is computed once in `ParallelismConfig.__post_init__` (`halo/distributed/parallelism_config.py`).
`get_data_parallel_rank()` derives the shard index from the stage-local rank, so every stage of a
pipeline chain gets the same one. TP/CP use `rank // group_size`, and expert-TP uses its sub-group
membership (strided under node-local EP, contiguous under cross-node EP), so partners sharing a
dispatch rank process the same batch.

## How the DataLoader is built

`DataParallelLoaderMixin` (`halo/trainers/loop/dataloaders.py`, composed into
`DistributedTrainerMixin`) takes the custom path when `uses_dp_sharded_loader` sees
`non_dp_replication_factor > 1` (more than one rank sees each batch: TP, CP, ETP or PP) or a
pre-sharded dataset. Otherwise (DDP, EP-only, HSDP) it uses the base Trainer flow.

On the custom path, `_prepare_dataloader()` passes the loader through Accelerate's `prepare_data_loader`,
giving it the DP size and rank as `num_processes=data_parallel_size` and
`process_index=data_parallel_rank`. For pre-sharded datasets it passes `num_processes=1` (device placement
only), so Accelerate does not re-shard the already-disjoint slice. A loader that is already prepared
(`_is_accelerate_prepared`) passes through unchanged.

The custom path never dispatches, because accelerate's dispatching loader (its default for an iterable dataset) slices
rank 0's batches by global rank whatever size/rank it is handed, so siblings would draw different rows. An iterable
dataset is sharded by DP rank instead. Online and async GRPO refuse an iterable dataset here, because their
prompt-group sampler needs a length. An explicit `accelerator_config.dispatch_batches: true` raises, as does
`train_sampling_strategy: batch_rebalance`, whose HF sampler shards over every process. An iterable dataset has no
length, so a resume skips the batches of `global_step` optimizer steps from the stream's start. A run resumed after the
stream's first pass reads the current pass again from its first row.

On the base flow (DDP, plain FSDP2 data parallel, pure EP), `train_sampling_strategy: batch_rebalance` uses HF's
`BatchRebalanceSampler`. It draws each optimizer step's rows from its own shuffle, seeded 42 plus the epoch. HF
passes it no seed, so `seed` and `data_seed` do not change the data order, and the steps hold different rows than
under `random`. Within a step, it only reassigns those rows among (rank, accumulation slot), splitting them by
length into groups of near-equal padded cost so the ranks of a micro-step finish together. A rank's row count per
micro-step varies whenever `per_device_train_batch_size > 1`, so `per_device_train_batch_size × max_length` does
not bound the tokens one MoE forward presents. A dispatch spanning NVLink domains past the proxy-Gin ceiling raises
at that step.

The sampler reads each row's length from `processing_class.model_input_names[0]`, which is an image
or audio input for a multimodal checkpoint's processor (Command A+, Inkling, Gemma 4). A text row
lacks that input, so on those checkpoints the sampler raises at loader build.

The samplers are not `DistributedSampler`. Distribution happens in `prepare_data_loader` via
Accelerate's `BatchSamplerShard`, which yields batch `idx` to a process when
`idx % num_processes == process_index`. `data_seed` is passed through, so it sets the shuffle order as
it does on the standard path. If it is unset, the seedable sampler falls back to the ambient torch seed.
The custom-path train loader seeds its workers by DP rank, so TP/CP/ETP siblings and pipeline chains
draw identical worker randomness. The eval loader does not set `worker_init_fn`. Under CP, every loader
collates through `_loader_collate_fn` (including offline GRPO's grouped and reference-sweep loaders),
which refuses a left-padded batch on the host before it moves to the device
([CP requirements](context-parallelism.md#requirements)).

Every rank of one split must draw the same permutation. A sampler with no generator shuffles off the
rank's own torch RNG, which EP ranks consume differently. So on every path, a train sampler without
a generator gets one seeded with `data_seed`, falling back to `seed` (`_get_train_sampler`). This
covers the two shuffles accelerate's seedable sampler does not reach:
`train_sampling_strategy: group_by_length`, and a `RandomSampler` on a one-process loader
(`data_parallel_size == 1`, or a pre-sharded dataset) under
`accelerator_config.use_seedable_sampler: false`.

Each epoch reseeds the generator with the seed plus the epoch, so a resumed run draws the order of the
epoch it resumes into. This holds wherever the sampler keeps the generator: under `group_by_length`,
and for a `RandomSampler` under `use_seedable_sampler: false` at any data-parallel size. The on-policy
GRPO trainers' `RepeatSampler` uses its own generator, seeded with `seed` and never `data_seed`, and each
epoch reseeds it with `seed` plus the epoch. Under `shuffle_dataset: false` it has no generator and reads the
rows in dataset order.

`group_by_length` measures every row's `input_ids` in Python on each rank, at each launch and
resume. On a Xeon Platinum 8559C, one process takes about 7 minutes per million 2,048-token rows and
1 minute per million 256-token rows.

The `precompute_ref_log_probs` sweep over the dataset builds its own loader and prepares it with the
world-keyed accelerator. If left alone, it would shard by global rank, and TP/CP/expert-TP siblings would
forward different rows through a collective attention/expert path.

`data_parallel_sweep()` pins both ends of such a sweep to the DP axis for its duration. It routes
`prepare_data_loader` to `_prepare_dataloader` and deduplicates the gather to one chunk per DP rank
in DP order. It changes nothing when `dp_size == world_size`.

Pre-sharded datasets are rejected under `precompute_ref_log_probs`, because the sweep gathers one set of
log-probs in dataset order and each rank would attach it to its own different shard. Offline GRPO's
full-finetuning KL sweep has the same restriction in every mode, CP included, and requires finite,
unsharded splits ([reference lifecycle](../training-methods/grpo/offline.md#reference-model)).

The standard path shards by global rank, so each rank gets a distinct batch. The custom path shards
by DP rank, so the ranks in a TP/CP group share a batch.

![Standard dataloader path: with no TP/CP/ETP and no pre-sharded dataset the base Trainer's loader goes through accelerator.prepare with num_processes = world_size, so BatchSamplerShard hands each of the 16 ranks its own batch](../assets/diagrams/dataloader_standard.png)

![Custom dataloader path: under TP/CP/ETP/PP or a pre-sharded dataset the loader passes num_processes = data_parallel_size and process_index = dp_rank, so at tp 2 on 16 ranks the eight TP pairs read eight distinct batches](../assets/diagrams/dataloader_custom.png)

## Per-trainer sampling

| Trainer | Sampler | Handles DP itself | `_prepare_dataloader` |
|---------|---------|-------------------|----------------------|
| SFT / SMPO | `RandomSampler` | No | for TP / CP / ETP / PP |
| Classification | `RandomSampler` | No | for TP / ETP / PP (no CP) |
| Online GRPO | `RepeatSampler` (TRL) | No (same seed all ranks) | for TP / ETP (no CP) |
| Offline GRPO | `MultiGroupSampler` | Yes (DP rank/size) | uses `prepare_data_loader(num_processes=1)` |

**Online GRPO** uses TRL's `RepeatSampler` to give every GPU the same prompts (for reward
normalization across generations) and reuse prompts across updates, with
`mini_repeat_count = num_generations` and `repeat_count = num_iterations * steps_per_generation`.

All ranks use the same seed, so they get the same prompt ordering. Each GPU generates different
completions, and the advantage centers each completion's reward on the statistics of its prompt group
(`advantage[i] = (reward[i] - mean(group)) / (std(group) + eps)` under TRL's default
`scale_rewards="group"`). When TP or ETP reduces DP, `_prepare_dataloader` shards prompts across DP
groups, and all ranks within a TP group get the same prompts.

On that custom-dataloader path, the trainers override `_get_train_sampler` (`GenerationRoundMixin`
in `halo/trainers/grpo/on_policy.py`) to size the sampler at the loader's real DP consumption rate,
since TRL's world-rate geometry would re-roll part of every prompt block and silently skip the rest.

The trainers raise unless the DP-rate generation batch is divisible by `num_generations`, since
every round covers whole prompt groups. Under TP/ETP they also raise unless the per-rank rows are
divisible by it, because TP siblings inject duplicate blocks into TRL's world-order reward gather
and only whole per-rank groups regroup correctly. Pre-sharded datasets are consumed per DP rank, so
the rate is one rank's.

A round is `steps_per_generation × num_iterations` consecutive batches, and TRL picks each micro-step's slice of it
from a counter that no checkpoint stores. A resume skips the batches of the steps already trained,
`(global_step mod optimizer steps per epoch) × gradient_accumulation_steps` of the resumed epoch.
`GenerationRoundMixin` starts the counter at that count, so a save inside a round resumes at the same micro-step of
it. Online GRPO and SDPG use that offset on the first round they generate.
[Environmental GRPO](../training-methods/async-grpo/setup.md#prefetch-across-a-resume) can finish the saved batch.
Under `ignore_data_skip`, nothing is skipped and the counter starts at 0, the start of a round.

**Offline GRPO** uses `MultiGroupSampler` (`halo/trainers/grpo/offline/group_sampler.py`). Because
advantages are pre-computed per example at tokenization time (`compute_group_advantages` normalizes a
group's rewards via `advantage_method`), the sampler does not pack a group into one batch. It emits each
group's indices in group-appearance order, shards the sequence across DP ranks itself, then seed-shuffles
each rank's slice and re-shuffles it each epoch. The shuffle moves single rows by default. Under
`group_contiguous_batches: true` it moves groups, and the rank's rows of each group stay together and in order
([Offline GRPO → Images](../training-methods/grpo/offline.md#images)).

The dataloader passes `num_processes=1` to skip Accelerate's sharding. Per-rank index counts differ (the remainder
goes to the first ranks), so the loader all-reduces the per-rank batch count with MIN and truncates to the global
minimum, and every rank runs the same number of optimizer steps. If the global minimum is 0, it raises.

## Pre-processed (sharded) datasets

A sharded dataset (a `train/shard_index.json` layout) is loaded at the shard level before the DataLoader is built. Every
training script passes the DP rank and size to its loader (`load_script_datasets`, `halo/entrypoints/data_setup.py`), so
CP/TP/ETP group members and a pipeline chain's stages load the same shards. SFT also detects a pre-processed (tokenized)
dataset through `load_datasets_auto()`. Each DP rank takes a contiguous range of shards, with the remainder going to the
first ranks: 10 shards over 3 ranks gives `[4, 3, 3]` (`ShardedDatasetLoader`, `halo/data/sources/sharded_dataset.py`).

**Hard requirement:** `num_shards >= data_parallel_size`. A train split with fewer shards raises at
load time, because ranks with index `>= num_shards` would get zero examples. Any other split warns. A
missing `train`/`test` split, or one that is empty on every rank, is rejected at load
(`halo/data/sources/loading.py`). The sharded loader skips a split with no shard index, and this check
turns that into a failure.

The length-equalizer (`_equalize_presharded_length`, a collective every rank must reach) runs for the
train, eval and test splits. If ranks have different lengths, they run different numbers of steps and
hang at the gradient sync or metrics gather, so each split is truncated to the global minimum. When
ranks differ, global rank 0 warns of the largest drop any rank takes. The drop is about a shard when
`num_shards` is not a multiple of `data_parallel_size`, and up to one row per shard a rank holds when
it is, because shard sizes differ by one row.

A minimum of 0 raises rather than truncating every rank to empty. For eval, this means a small test
split must still provide at least `data_parallel_size` non-empty shards (sharding skips empty
shards), or evaluation must be disabled.

Downstream map/filter caches are keyed by a forced deterministic fingerprint (`load_datasets` in
`halo/data/sources/loading.py`) that includes a content signature of the newly loaded data, so an in-place re-push
cannot serve stale mapped rows. Every cache name also includes the transformers and TRL versions
(`halo/data/pipeline/map_cache_key.py`), as no third-party source is hashed, so the first run on an image with a
different transformers or TRL version tokenizes and packs its datasets again, once.

A tokenizer or processor in the map's `fn_kwargs` is keyed by content, not path: the fast backend's
serialized state (vocabulary, merges, normalizer), else the sorted vocabulary table, plus the
chat-template hash and the special-token ids. `name_or_path` is the fallback only when no content is
readable. A resume that repoints the load at the run's own checkpoint therefore reuses the map cache
instead of re-tokenizing the corpus, and an edited vocabulary, template or special-token id invalidates
it. If a content read raises, the key falls back to the path with a one-time warning per tokenizer
class. That key misses on every resume leg and survives an in-place edit.

For pre-sharded loads, the key also includes the DP rank and size, since each rank holds a disjoint slice. Without the DP identity, equal-length shards would get the same key, and non-writer ranks would load rank 0's mapped shard. Replicated loads use a shared key so single-writer caching works.

The map/filter runs on one rank per filesystem scope, with the others reading its cache. See
[Filesystem Handling](../data/filesystem-handling.md#coordination-primitives) for the rank ordering,
the store joins and the never-nest rule.

The ranks agree through `is_sharded_dataset_across_ranks`, an all-reduce MAX, on whether a source is sharded. A
per-rank S3 probe that fails on credentials errs only toward "not sharded", and ranks that disagreed would load
different sizes and hang the first collective.

A rank past the last shard gets an empty split with the artifact's schema, read off the split's
first shard. Every downstream `column_names` test gates a coordinated operation, so a rank whose
split had no columns would skip a barrier its peers enter.

## Common pitfalls

- **Double-sharding:** a sampler that already shards DP, such as `MultiGroupSampler`, must pass
  `num_processes=1, process_index=0` to `_prepare_dataloader` rather than let it resolve DP itself.
- **Global rank instead of DP rank:** use `parallelism_config.get_data_parallel_rank()` / `.data_parallel_size` for
  samplers under TP/CP/ETP/PP, not `accelerator.process_index` / world_size.
- **Treating EP like TP:** EP does not reduce DP. `dp_size = world_size` for EP-only.
- **Expecting a dataset list to shard:** `load_datasets` deliberately does not pass DP rank/size for
  a list path, so every entry loads whole. If it did, a sharded entry would get `1/dp` of its own
  `1/dp` slice and silently lose data. To combine sharded corpora, do it offline with
  `scripts/before_training/prepare_dataset.py`.
