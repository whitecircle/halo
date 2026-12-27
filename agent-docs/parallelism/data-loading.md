# Distributed Data Loading

Each parallelism mode shards the data differently, based on which ranks need to see the same batch.

| Mode | Data requirement | Reason |
|------|------------------|--------|
| DDP | Each rank gets different data | Standard data parallelism |
| EP | Each rank gets different data | EP is orthogonal to DP: it routes tokens to experts and returns them to the origin rank |
| TP | Ranks in a TP group get the same data | Weights are sharded; all shards need the same activations, combined by AllReduce |
| CP | Ranks in a CP group get the same sequence | The sequence is split across ranks (Ulysses) |
| Expert TP | Ranks in an expert-TP group get the same data | Expert FFN is sharded across the group |
| PP | The stages of one pipeline chain get the same batch | Stage 0 reads its `input_ids`, the last stage its `labels` |

Each rank loads its own copy of the source, such as a per-node S3 cache, a pre-staged directory or a cached
hub revision. Without a check, a stale node would train on different rows. So before any rank trains on the
data, Halo checks that the ranks have the same rows (`halo/data/sources/replica_identity.py`).

For a replicated load, it compares the row count, the schema and a digest of 16 evenly spaced rows for each
split, across the world. Media columns are excluded, whether they are decoded or not and at any depth,
because their stored paths can name a node's own cache. For a sharded load, it compares the
`shard_index.json` of each split across the world, and also the same row identity among the ranks that
share a DP rank (TP/CP/ETP siblings and pipeline chains).

If the ranks disagree, every rank raises a `ValueError`. For the row-identity check, the message names the
ranks and nodes that hold each version. For the shard-index check, it lists the distinct digests of each
split and rank 0's mapping.

## Data parallel size

`data_parallel_size` is the number of distinct batches, as derived in
[Stacking the dimensions](README.md#stacking-the-dimensions) and given per mode in
[Supported combinations](README.md#supported-combinations).

The value is computed once in `ParallelismConfig.__post_init__` in
`halo/distributed/parallelism_config.py`. `get_data_parallel_rank()` then derives the shard index
from the stage-local rank, so every stage of a pipeline chain gets the same one. For TP/CP it is
`rank // group_size`. For expert-TP it comes from the sub-group membership, which is strided under
node-local EP and contiguous under cross-node EP. Partners that share a dispatch rank therefore
process the same batch.

## How the DataLoader is built

`DataParallelLoaderMixin` (`halo/trainers/loop/dataloaders.py`) is composed into
`DistributedTrainerMixin`. It uses the custom path when `uses_dp_sharded_loader` sees a pre-sharded
dataset or `non_dp_replication_factor > 1`, which means that more than one rank sees each batch (TP, CP,
ETP or PP). Otherwise (DDP, EP-only, HSDP) it uses the base Trainer flow.

On the custom path, `_prepare_dataloader()` passes the loader through Accelerate's `prepare_data_loader`,
giving it the DP size and rank as `num_processes=data_parallel_size` and
`process_index=data_parallel_rank`. For pre-sharded datasets it instead passes `num_processes=1`, so that
Accelerate only handles device placement and does not re-shard the already disjoint slice. A loader that
is already prepared (`_is_accelerate_prepared`) is passed through unchanged.

The custom path never dispatches, because accelerate's dispatching loader, which is its default for iterable
datasets, slices rank 0's batches by global rank whatever size/rank it is handed, so siblings would draw
different rows. An iterable dataset is sharded by DP rank instead. Setting
`accelerator_config.dispatch_batches: true` explicitly raises. So does
`train_sampling_strategy: batch_rebalance`, because its HF sampler shards over all processes. Online and async
GRPO refuse an iterable dataset here, because their prompt-group sampler needs a length.

Since an iterable dataset has no length, a resume skips the batches of `global_step` optimizer steps from the
start of the stream. If you resume after the stream has gone through its first pass, the run reads the current
pass again from its first row.

With `train_sampling_strategy: batch_rebalance`, the base flow (DDP, plain FSDP2 data parallel, pure EP) uses
HF's `BatchRebalanceSampler`. It draws the rows for each optimizer step from its own shuffle, with a seed of
42 plus the epoch. HF doesn't pass the sampler a seed, so `seed` and `data_seed` don't affect the data order.
The steps hold different rows from what they would under `random`.

Within a step, the sampler only reassigns those rows among the (rank, accumulation slot) pairs. It splits them
by length into groups that have nearly the same padded cost, so that the ranks of a micro-step finish at about
the same time. A rank's number of rows therefore varies per micro-step whenever you set
`per_device_train_batch_size > 1`, so you can't use `per_device_train_batch_size × max_length` to bound the
tokens that one MoE forward sees. If a dispatch that crosses NVLink domains goes over the proxy-Gin ceiling,
it raises at that step.

The sampler reads the length of each row from `processing_class.model_input_names[0]`. For the processor
of a multimodal checkpoint (Command A+, Inkling, Gemma 4), this is an image or audio input. A text row
doesn't have this field, so on these checkpoints the sampler raises when the loader is created.

The samplers are not `DistributedSampler`. Distribution is done in `prepare_data_loader` using
Accelerate's `BatchSamplerShard`, which yields batch `idx` to a process when
`idx % num_processes == process_index`. `data_seed` is passed through, which means it sets the shuffle
order in the same way as on the standard path. If it is not set, the seedable sampler falls back to the
ambient torch seed.

The custom-path train loader seeds its workers by DP rank, so TP/CP/ETP siblings and pipeline chains get
the same randomness in their workers. The eval loader does not set `worker_init_fn`.

Under CP, all loaders (including offline GRPO's grouped loader and reference-sweep loaders) go through
`_loader_collate_fn`, which refuses a left-padded batch on the host before it is moved to the device
([CP requirements](context-parallelism.md#requirements)).

Every rank of one split must draw the same permutation from its sampler. If a sampler has no generator, its
shuffle comes from the torch RNG of its own rank, and the EP ranks consume that RNG differently.

So, on every path, `_get_train_sampler` gives a train sampler that has no generator one that is seeded with
`data_seed`, or with `seed` if `data_seed` is not set. This covers the two shuffles that accelerate's
seedable sampler does not reach. The first is `train_sampling_strategy: group_by_length`. The second is a
`RandomSampler` on a one-process loader (`data_parallel_size == 1`, or a pre-sharded dataset), with
`accelerator_config.use_seedable_sampler: false`.

The generator is reseeded for each epoch, with the seed plus the epoch, so a resumed run draws the order of
the epoch that it resumes into. This works wherever the sampler keeps the generator, which is the case under
`group_by_length`, and for a `RandomSampler` under `use_seedable_sampler: false` at any data-parallel size.

The on-policy GRPO trainers use a `RepeatSampler`, which has its own generator. It is seeded with `seed`,
never with `data_seed`, and is reseeded for each epoch with `seed` plus the epoch. Under
`shuffle_dataset: false`, it has no generator and reads the rows in dataset order.

With `group_by_length`, every rank has to measure the `input_ids` of every row in Python. This happens at
each launch and resume. On a Xeon Platinum 8559C, a single process takes about 7 minutes per million rows
of 2,048 tokens and 1 minute per million rows of 256 tokens.

The `precompute_ref_log_probs` sweep over the dataset builds its own loader and prepares it with the
world-keyed accelerator. If you left it as is, the loader would shard by global rank, and your
TP/CP/expert-TP siblings would be sending different rows through a collective attention or expert path.

While that sweep runs, `data_parallel_sweep()` keeps both ends of it keyed to the DP axis. It does that
by redirecting `prepare_data_loader` to `_prepare_dataloader` and by deduplicating the gather, so you get
one chunk per DP rank, in DP rank order. If `dp_size == world_size`, it doesn't change anything.

`precompute_ref_log_probs` rejects pre-sharded datasets, because the sweep gathers one set of log-probs
in dataset order and each rank would attach that same set to its own, different shard. The
full-finetuning KL sweep of offline GRPO has the same restriction in every mode, including CP, and it
requires finite, unsharded splits
([reference lifecycle](../training-methods/grpo/offline.md#reference-model)).

On the standard path, the dataset is sharded by global rank, so each rank gets its own batch. On the
custom path it is sharded by DP rank, so the ranks in a TP/CP group get the same batch.

![Standard dataloader path: with no TP/CP/ETP and no pre-sharded dataset the base Trainer's loader goes through accelerator.prepare with num_processes = world_size, so BatchSamplerShard hands each of the 16 ranks its own batch](../assets/diagrams/dataloader_standard.png)

![Custom dataloader path: under TP/CP/ETP/PP or a pre-sharded dataset the loader passes num_processes = data_parallel_size and process_index = dp_rank, so at tp 2 on 16 ranks the eight TP pairs read eight distinct batches](../assets/diagrams/dataloader_custom.png)

## Per-trainer sampling

| Trainer | Sampler | Handles DP itself | `_prepare_dataloader` |
|---------|---------|-------------------|----------------------|
| SFT / SMPO | `RandomSampler` | No | for TP / CP / ETP / PP |
| Classification | `RandomSampler` | No | for TP / ETP / PP (no CP) |
| Online GRPO | `RepeatSampler` (TRL) | No (same seed all ranks) | for TP / ETP (no CP) |
| Offline GRPO | `MultiGroupSampler` | Yes (DP rank/size) | uses `prepare_data_loader(num_processes=1)` |

**Online GRPO** samples its prompts with TRL's `RepeatSampler`, using
`mini_repeat_count = num_generations` and `repeat_count = num_iterations * steps_per_generation`.
This gives every GPU the same prompts, for reward normalization across generations, and reuses
prompts across updates.

All ranks receive the same ordering of prompts because they use the same seed. Each GPU generates
different completions. The advantage centers the reward of each completion on the statistics of its
prompt group (`advantage[i] = (reward[i] - mean(group)) / (std(group) + eps)` under TRL's default
`scale_rewards="group"`). When TP or ETP reduces DP, `_prepare_dataloader` shards the prompts across
the DP groups, and all ranks within a TP group receive the same prompts.

On that custom-dataloader path, the trainers override `_get_train_sampler` (`GenerationRoundMixin`
in `halo/trainers/grpo/on_policy.py`), so that the sampler is sized for the loader's real DP
consumption rate. With TRL's world-rate geometry, it would re-roll part of every prompt block and
silently skip the rest. Pre-sharded datasets are consumed per DP rank, so there the rate is that of
a single rank.

Every round covers whole prompt groups, so the trainers raise if the DP-rate generation batch is not
divisible by `num_generations`. Under TP/ETP, they also raise if the per-rank rows are not divisible
by it, because the TP siblings inject duplicate blocks into TRL's world-order reward gather, and
only whole per-rank groups regroup correctly.

A round is `steps_per_generation × num_iterations` consecutive batches. TRL picks the slice of it for each
micro-step from a counter, and no checkpoint stores that counter.

A resume skips the batches of the steps that were already trained, which is
`(global_step mod optimizer steps per epoch) × gradient_accumulation_steps` of the resumed epoch.
`GenerationRoundMixin` starts the counter at that count, so if you save inside a round, you resume at the same
micro-step of it. Online GRPO and SDPG use that offset on the first round they generate.
[Environmental GRPO](../training-methods/async-grpo/setup.md#prefetch-across-a-resume) can finish the saved
batch. With `ignore_data_skip`, no batches are skipped and the counter starts at 0, the start of a round.

**Offline GRPO** uses `MultiGroupSampler` (`halo/trainers/grpo/offline/group_sampler.py`). A group is not
packed into a single batch, because the advantages are pre-computed per example at tokenization time, when
`compute_group_advantages` normalizes a group's rewards with `advantage_method`.

The sampler first emits each group's indices, in the order the groups appear, then shards that sequence across
the DP ranks itself. It then uses the seed to shuffle the indices on each rank, and reshuffles them every
epoch. By default, the shuffle moves single rows. With `group_contiguous_batches: true` it moves groups, and
the rank's rows of each group stay together and in order
([Offline GRPO → Images](../training-methods/grpo/offline.md#images)).

The dataloader passes `num_processes=1` to skip Accelerate's sharding. The number of indices on each rank is
not the same (the remainder goes to the first ranks), so the dataloader all-reduces the number of batches on
each rank with MIN and truncates to the global minimum. That way all ranks run the same number of optimizer
steps. It raises if that minimum is 0.

## Pre-processed (sharded) datasets

A sharded dataset (a `train/shard_index.json` layout) is loaded at the shard level, before the DataLoader is
built. All training scripts pass the DP rank and size to their loader (`load_script_datasets` in
`halo/entrypoints/data_setup.py`), so the same shards are loaded by all members of a CP/TP/ETP group and by
all stages of a pipeline chain. SFT also detects a pre-processed (tokenized) dataset through
`load_datasets_auto()`.

Each DP rank is given a contiguous range of shards, and the first ranks get the remainder. With 10 shards over
3 ranks, that is `[4, 3, 3]` (`ShardedDatasetLoader` in `halo/data/sources/sharded_dataset.py`).

**Hard requirement:** `num_shards >= data_parallel_size`. If the train split has fewer shards, the load
raises, because ranks with index `>= num_shards` would be given zero examples. For any other split, it warns.
A `train` or `test` split that is missing, or empty on every rank, is also rejected at load
(`halo/data/sources/loading.py`). The sharded loader skips a split that has no shard index, and this check
turns that into a failure.

The length equalizer (`_equalize_presharded_length`) runs on the train, eval and test splits. It is a
collective, so every rank must reach it. If the ranks had different lengths, they would run different
numbers of steps, and the run would then hang at the gradient sync or the metrics gather.

To avoid this, the equalizer truncates each split to the global minimum length. If there is a
difference between ranks, global rank 0 warns about the largest drop that any rank takes. The drop is
about one shard if `num_shards` is not a multiple of `data_parallel_size`, or up to one row per shard
that the rank holds if it is, because the shard sizes differ by one row.

If the minimum is 0, it raises, because otherwise every rank would be truncated to empty. For eval, this means
that a test split must provide at least `data_parallel_size` non-empty shards even when it is small (sharding
skips empty shards). If it can't, evaluation must be disabled.

An in-place re-push cannot serve stale mapped rows, because downstream map/filter caches are keyed by a forced
deterministic fingerprint (`load_datasets` in `halo/data/sources/loading.py`), and that fingerprint includes a
content signature of the newly loaded data. No third-party source is hashed, so the transformers and TRL
versions are also part of every cache name (`halo/data/pipeline/map_cache_key.py`). On an image with a
different transformers or TRL version, the first run therefore tokenizes and packs its datasets again, once.

A tokenizer or processor in a map's `fn_kwargs` is keyed by its content, not by the path it was loaded
from. For a fast backend, that is its serialized state (vocabulary, merges, normalizer). Otherwise it
is the sorted vocabulary table. The key also includes the chat-template hash and the special-token ids.
It only uses `name_or_path` when no content can be read.

Because of this, if you resume a run and set the load to point to a checkpoint from that run, the map
cache is reused and the corpus is not re-tokenized. If you change the vocabulary, the chat template or
a special-token id, the cache is invalidated.

If reading the content raises, the key falls back to the path, with a warning logged once per tokenizer
class. This key misses on every resume leg, and it survives an in-place edit.

When you load a dataset that is already sharded, the DP rank and size are also part of the key. That's because each rank holds a disjoint slice of the dataset, and if you left them out, shards of the same length would get the same key. In that case, the ranks that are not the writer would load the shard that rank 0 mapped.

For replicated datasets, the key is shared across ranks, so that single-writer caching works.

The map and filter are run on one rank per filesystem scope, and the other ranks read its cache. See [Filesystem Handling](../data/filesystem-handling.md#coordination-primitives) for how the ranks are ordered, the store joins they wait in, and the rule against nesting.

The ranks also have to agree on whether a source is sharded. If they don't, they load different sizes and the first collective hangs. They agree through `is_sharded_dataset_across_ranks`, which is an all-reduce MAX. A per-rank S3 probe can fail on credentials. In that case it can only err in one direction, toward "not sharded".

A rank that lands beyond the last shard gets an empty split, with the artifact's schema read off the
first shard of the split. The schema is needed because every downstream test of `column_names` gates
a coordinated operation. A rank whose split had no columns would skip a barrier that its peers
enter.

## Common pitfalls

- **Double-sharding:** If your sampler already shards DP, such as `MultiGroupSampler`, you must pass
  `num_processes=1, process_index=0` to `_prepare_dataloader` instead of letting it resolve DP on its own.
- **Global rank instead of DP rank:** Use `parallelism_config.get_data_parallel_rank()` /
  `.data_parallel_size` for samplers under TP/CP/ETP/PP, not `accelerator.process_index` / world_size.
- **Treating EP like TP:** EP does not reduce DP. With EP-only, `dp_size = world_size`.
- **Expecting a dataset list to shard:** You get the whole dataset for every entry of a list path, because
  `load_datasets` deliberately does not pass DP rank/size for it. If it did, a sharded entry would get `1/dp`
  of its own `1/dp` slice, and you would silently lose data. To combine sharded corpora, do it offline with
  `scripts/before_training/prepare_dataset.py`.
