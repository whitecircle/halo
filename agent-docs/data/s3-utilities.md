# S3 Utilities

Halo has utilities for reading and writing HuggingFace `Dataset`/`DatasetDict` objects, as well as arbitrary
folders, in S3. It also has a local cache for distributed training and a CLI. The default bucket is taken from
`HALO_S3_DEFAULT_BUCKET`, which you should set to your own bucket. There are four modules, plus the CLI and
its commands, so a consumer only takes on the dependency it needs:

| File | Holds |
|---|---|
| `halo/data/sources/paths.py` | source/destination classification — string rules, no boto3 |
| `halo/data/sources/dataset_cache.py` | the local cache-publish protocol — `os`/`shutil`/`filelock`, the fetch injected |
| `halo/data/sources/s3_client.py` | S3 transport: the boto3 `S3Client`, the bounded parallel transfer pool, the default-bucket helpers |
| `halo/data/sources/s3_dataset_store.py` | dataset trees on S3: the push protocol, the cached load, the mirrored control-file reads |
| `halo/data/sources/s3_commands.py` | the CLI's commands — push, download, list, exists, delete — over one `S3Client` |
| `scripts/before_training/s3.py` | the CLI's flags |

## Dataset path formats

`parse_dataset_source` works out what kind of path you have, and returns
`('s3' | 'hf_hub' | 'local', bucket, key)`:

- An `s3://` URI is an S3 path, as in `"s3://my-bucket/datasets/my_dataset/train"`.
- A Hub path has exactly one slash and no part that starts with a dot, as in `"HuggingFaceH4/ultrachat_200k"`.
  You can add a `:config` suffix to select a dataset config (`"openai/gsm8k:main"`) or an `@split` suffix to
  select a single split when the repo doesn't have a plain `train` split
  (`"HuggingFaceH4/ultrachat_200k@train_sft"`). The key keeps the suffixes, and the load strips them.
- Anything else is a local path. This can be an absolute path, a path that starts with `./` or `../`, a
  `file://` URI (in which case the prefix is stripped), any path that ends in `.jsonl`, `.json`, `.parquet`,
  `.arrow` or `.csv`, or a relative path that has no slash or has more than one.

All of the readers (training, `prepare_dataset.py --input`, the eval runner and the deduplication tool) refuse
a Hub-shaped path that also names a local directory. For example, if you pass `preprocessed/my_dataset` and
that relative path is also the path to a directory, the path is refused.

If you want to load from a local directory, write `./preprocessed/my_dataset` or the absolute path, without a
`:config` or `@split` suffix, because a saved split is its own subdirectory. The check behind this is
`reject_ambiguous_hub_source`. In training it runs as part of the rank-joined load and probe. That way, if you
have a directory that only exists on some of the nodes, every rank fails with the same cause.

`parse_dataset_destination` parses a bare `org/name` as local, which is the opposite of its read-side twin, so
if you want to write to the Hub you need to use an explicit `hf://org/name`. See
[Dataset Formats](dataset-formats.md) for how to combine sources and the required schemas.

## Caching

Halo caches S3 datasets locally to avoid re-downloading them. The cache directory is
`$HALO_DATA_ROOT/s3_datasets` (default `~/.cache/halo/s3_datasets`). You can point `HALO_DATA_ROOT`
to a large mount, or override just this cache with `HALO_S3_DATASET_CACHE_DIR`:

```bash
HALO_S3_DATASET_CACHE_DIR="$LARGE_VOLUME"/s3_datasets torchrun --nproc_per_node=8 \
    scripts/training/sft.py examples/sft/qwen3/qwen3-4b-ultrachat.yaml
```

The cache directory is organized into a subdirectory for each dataset. The name of the subdirectory is the MD5
of `bucket/key`.

Before downloading, a process takes a `filelock.FileLock`. This prevents two processes from downloading the
same dataset at the same time. If the fingerprint of a complete cache matches live S3, or if it cannot be
checked, the cache is served without taking the lock. This is what makes it possible to use a pre-staged cache
on a read-only mount.

A `.download_complete` file is used to indicate that a cache is valid. It records the source URI and the ETag
content fingerprint of the S3 prefix.

The prefix is listed before the download. If that listing fails, it is listed after the download instead. If
the listing of the prefix changes during the download, the download raises, and nothing is published, because
the downloaded copy may contain files from both states of the prefix.

The tree is downloaded with the client's parallel transfer (`download_dataset_tree`) into a unique temp directory, and then atomically renamed into place. A crashed writer can therefore never leave behind a half-valid cache, and no second copy waits under `TMPDIR`.

If the tree is larger than the free space on the cache volume, it raises before the first byte is transferred. If the tree is missing its load gates, due to a torn promote, it raises and the partial download is removed. If a stale tree cannot be renamed aside, due to a permission error for example, the load raises and discards the fresh download instead of serving the stale rows.

On a cache hit, Halo checks the fingerprint in the marker against live S3. If you re-pushed a dataset in place
to the same URI, the ETags have changed, so the stale dataset tree or shard is downloaded again. A stale
`token_sources` folder is not downloaded again but refused, also without the lock
([Pre-training](../training-methods/pretraining.md#training-from-datatrove-token-folders)). If a marker has no
fingerprint, it is trusted and upgraded in place.

A complete cache is used without the existence probe or the download. Its staleness probe is allowed to fail,
so if S3 is unreachable (no credentials, expired SSO, an outage), Halo treats it as "cannot validate" and
serves the cache. If the cache is cold and S3 is unreachable, the load raises, naming the cache path and how
to get past it.

`metadata.json` and `shard_index.json` are read by `read_control_json_with_cache`. This function writes a
local mirror to `$HALO_S3_DATASET_CACHE_DIR/control/` on every live read. When S3 is unreachable, it serves
the mirror instead, so the preprocessed and sharded classification of a dataset survives an outage too.

A live read wins over the mirror. A live 404 drops the mirror, so if you re-push a raw dataset, it can't keep
its old classification offline.

A training script reads these files once per launch. Global rank 0 reads the stamp and both shard indexes
(`share_s3_control_files`). The later probes and loads of every rank then use that same read. Each node's
local rank 0 writes the mirror. If rank 0 can't read a file, every rank reads it itself.

The sharded pre-processed datasets (`halo/data/sources/sharded_dataset.py`) use the same marker and fingerprint for their cache, per shard.

The first probe that finds S3 unreachable logs a warning and skips the probes of the remaining shards. If you are running offline and everything is already cached, you therefore wait for a few timeouts from the control reads instead of one per shard. The control reads come from the sharded probe itself, as well as from each per-split index, which try live first.

An empty prefix listing is treated as a real absence, and so the probes remain armed.

The shard load of each rank joins across the world on the c10d store (`DIST_STORE_TIMEOUT_HOURS`), so if a rank fails or is slow in downloading on a first run, all the ranks report the real cause rather than an NCCL watchdog dump.

To force a re-download, use `load_dataset_from_s3_uri(..., use_cache=False)`. To clear the cache, delete
the resolved cache directory, which is `$HALO_DATA_ROOT/s3_datasets` unless you override it as shown
above.

On multi-node runs with a shared filesystem, such as NFS or Lustre, the cache is shared, so only one node
downloads. If you have per-node local storage, each node has its own cache. In that case, set
`DIST_SHARED_FILESYSTEM=0` (see [Filesystem Handling](filesystem-handling.md)). A node can then serve its
own stale cache while it can't reach S3. For that reason the load checks that the rows agree across all
ranks and fails the launch if they don't agree (see
[Distributed Data Loading](../parallelism/data-loading.md)).

## Authentication

`S3Client` uses boto3's default credential chain (env vars, `~/.aws/credentials`, SSO) with your own account and
bucket. [AWS Auth](../infrastructure/aws-auth.md) covers setup and credential failures. For an S3-compatible
service or non-default bucket, pass `aws_access_key_id`, `aws_secret_access_key`, `endpoint_url` and
`region_name` directly to `S3Client(...)`.

Retries follow the AWS configuration, either `AWS_MAX_ATTEMPTS` and `AWS_RETRY_MODE` or the profile's
`max_attempts` and `retry_mode`. If a key is unset, Halo uses its default, 4 total attempts in
`standard` mode. Raise both if you see S3 throttling (`SlowDown`) in a many-node fetch.

## Python API

Dataset trees go through `halo.data.sources.s3_dataset_store`, and everything else through `halo.data.sources.s3_client`
(see the modules for full signatures and defaults):

| Function | Purpose |
|----------|---------|
| `load_dataset_from_s3_uri(s3_uri, keep_in_memory=None, use_cache=True)` | Load HF dataset by URI; cached with file locking |
| `push_dataset_to_s3_uri(dataset, s3_uri, overwrite=True)` | Push HF dataset by URI: the tree uploads whole to a `.staging-*` sibling prefix, is sealed, then promoted by server-side copy with the load gates (`state.json`/`dataset_dict.json`) deleted first and copied last. A crash leaves either a complete copy at the destination or the sealed push, which `load_dataset_from_s3_uri` falls back to; the next successful push heals and sweeps. One writer per destination at a time |
| `push_dataset(client, dataset, key, ...)` / `load_s3_dataset(client, key, ...)` | The same on an explicit `S3Client` (the URI functions above wrap these) |
| `build_s3_uri(path, subfolder=None, *, given_as)` (`s3_client`) | The S3 URI a CLI path names, without constructing a client: a full `s3://` URI as given, a bare key (+ optional subfolder) under `HALO_S3_DEFAULT_BUCKET`. A bare key with the variable unset raises naming `given_as`, the flag the path came from |

`subfolder` is prepended to a bare key, and key paths may be nested. Folder transfers, listings and deletes are
`S3Client` methods, called on a client built for the bucket in question.

### S3Client

For a non-default bucket or an S3-compatible service:

```python
from halo.data.sources.s3_client import S3Client
from halo.data.sources.s3_dataset_store import push_dataset

client = S3Client(bucket="<bucket>")
push_dataset(client, dataset, "data")

# MinIO / S3-compatible
client = S3Client(
    bucket="<bucket>",
    endpoint_url="http://localhost:9000",
    aws_access_key_id="minioadmin",
    aws_secret_access_key="minioadmin",
)
```

`S3Client` has the transport methods `exists`, `object_exists`, `list_objects` and `delete`, along with
the folder transfers. A batched delete raises naming the first key S3 refused, since `DeleteObjects`
reports a refusal as success with an error list:

| Method | Purpose |
|--------|---------|
| `push_folder(local_path, key, subfolder=None, overwrite=True, show_progress=False)` | Upload a local folder. Overwrites in place (no prefix delete): a top-level `metadata.json` is removed first and re-uploaded last, and objects the new tree lacks are swept after the rest of the upload, before the marker |
| `download_folder(key, local_path, subfolder=None, overwrite=True, show_progress=False)` | Download a folder. An existing `local_path` is refused without `overwrite`, and under it removed only after the source is listed and sized, so a refused download keeps it. A key with no file under it (a single object, or a folder holding only folder markers) is refused, and so is a folder larger than the free space at `local_path` plus what the replaced copy frees |

Both transfer files concurrently, up to `HALO_S3_MAX_FOLDER_CONCURRENCY` at a time.

## CLI

```bash
python scripts/before_training/s3.py push ./data project/experiment/data
python scripts/before_training/s3.py download project/experiment/data ./data
python scripts/before_training/s3.py list my_project/ --recursive
python scripts/before_training/s3.py delete my_folder/data.json --yes
python scripts/before_training/s3.py delete my_folder --recursive --yes
python scripts/before_training/s3.py download s3://my-bucket/project/experiment/data ./data
```

The commands are `push`, `download`, `list`, `exists` and `delete`. Every command takes `--subfolder/-s`,
`--bucket/-b` (default `HALO_S3_DEFAULT_BUCKET`; a bare key needs one of the two) and `--verbose/-v`. A
key (or `list`'s prefix) given as a full `s3://bucket/key` URI names its own bucket, so it refuses
`--subfolder` and a different `--bucket`. The other flags are per command:

| Flag | Commands | Notes |
|---|---|---|
| `--overwrite` | push, download | Replace an existing destination, refused without it: `push` then deletes the objects the folder lacks, `download` removes the local path once the source is listed and fits, before the transfer |
| `--quiet/-q` | push, download | Suppresses the transfer progress bar |
| `--recursive/-r` | list, delete | Opt-in on `delete`: removes every object under the prefix. The Python `delete()` above defaults the other way (`recursive=True`) |
| `--yes/-y` | delete | Skips the confirmation |
| `--max_keys/-n` | list | Default 100 here, unlike `list_objects`'s 1000 |

If you don't pass `--recursive`, the CLI `delete` command deletes one object, and refuses to delete
a prefix rather than reporting success as a no-op. It exits non-zero when it refuses a prefix, when
you use `--recursive` on a single object, and when a delete fails. If the key has nothing behind it,
the CLI reports that but still exits 0.
