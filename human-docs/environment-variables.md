# Environment variables

Most runs set only the paths and secrets below; the image already sets the
tricky ones. Every toolkit variable, with its default, is in the
[Configuration Reference](../agent-docs/reference/configuration-reference.md#environment-variables) ↗.

Halo never loads `.env` itself
([Installation](installation.md#3-create-a-env-file)). The GPU test targets pass
it like `make train` does (`ENV_FILE=` turns that off), and compose also reads
it for `${VAR}` substitution.

**Leave NCCL settings to the image.** It bakes in the NCCL tuning, the CUDA
connection limit and the TF32 fix, so don't copy `-e NCCL_*=...` flags from
other clusters. The exceptions are the EFA recipe (`make ... EFA=1`), the
no-fabric recipe a GRPO trainer shares with its rollout server
([Before a GRPO run](cookbooks/README.md#before-a-grpo-run)), and
`NCCL_SOCKET_IFNAME` on a multi-homed host ([Clusters](clusters.md)).

## Paths

Point all four at a large disk; their defaults land on the root filesystem,
which is usually too small for real runs:

- `HF_HOME`: model downloads.
- `HF_DATASETS_CACHE`: the dataset and Arrow cache.
- `TMPDIR`: temp files.
- `HALO_DATA_ROOT`: Halo's scratch (S3 dataset cache, profiler output).

On the host, the `make` targets mount the volume named by `HALO_SCRATCH` and
put all four on it; unset, they pick the local mount other than `/` with the
most free space.
The compose `training` service uses it for `TMPDIR` and `HALO_DATA_ROOT`,
and the vLLM compose file refuses to start without it, even for the server
alone; its HF cache follows the host's `HF_HOME`. Export `HALO_SCRATCH` in the shell
to choose the volume yourself: `make` does not read `.env`, so a value set only there moves compose alone.

## Secrets

`.env` holds the ones you need:

- `HF_TOKEN`: gated models and datasets.
- `WANDB_API_KEY`: Weights & Biases logging.
- The `AWS_*` trio: `s3://` datasets. A mounted `~/.aws` works instead.
- `OPENAI_API_KEY` / `OPENROUTER_API_KEY`: the external-LLM judge and the
  generation scripts.
- `WHITECIRCLE_API_KEY`: a `whitecircle` reward term.
- `SERPER_API_KEY` / `TAVILY_API_KEY` / `BRAVE_API_KEY` / `KEENABLE_API_KEY`:
  the matching web-search backend. `duckduckgo` needs none.
- `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`, or a mounted `~/.modal.toml`: the
  `modal` code sandbox
  ([Modal](../agent-docs/training-methods/async-grpo/environments/sandbox.md#modal) ↗).
- `BASETEN_API_KEY`: the `baseten` code sandbox.
- `DAYTONA_API_KEY`: the `daytona` code sandbox, with the optional `DAYTONA_API_URL`
  and `DAYTONA_TARGET` (region).
- `GITHUB_PERSONAL_ACCESS_TOKEN`, or `SLACK_BOT_TOKEN` and `SLACK_TEAM_ID`: the
  `github` or `slack` MCP server
  ([MCP](../agent-docs/training-methods/async-grpo/environments/protocols/mcp.md) ↗).
- `VLLM_API_KEY`: a keyed OpenAI-compatible endpoint.

## When to set the others

Boolean variables accept `1`, `true`, `yes` and `on`, or `0`, `false`, `no` and
`off`; any other value, like a malformed number, logs a warning and falls back to
the default.

- **Per-node disks:** `DIST_SHARED_FILESYSTEM=0`. On NFS or EFS that reports
  `Stale file handle`, set only `DIST_INPUT_SHARED_FILESYSTEM=0` and keep the
  output side shared ([Clusters](clusters.md#storage)). Set them identically on
  every rank.
- **Long waits:** raise `DIST_STORE_TIMEOUT_HOURS` when one rank's download,
  dataset pack, queued model load or checkpoint write outlasts it, and
  `DIST_NCCL_TIMEOUT_MINUTES` for slow cross-node all-to-alls or a gathered-save
  part that writes slower than it.
- **Shared NFS with long attribute caching:** raise
  `DIST_FS_PROBE_TIMEOUT_SECONDS` when the multi-node startup probe refuses a
  mount you declared shared.
- **Slow EP saves on a shared filesystem:** raise
  `HALO_CHECKPOINT_WRITERS_PER_NODE` (default `1`), and that many ranks of each
  node write a gathered checkpoint. Every writer holds one gathered layer and the
  part it is filling in host RAM.
- **NVL72:** `NVLINK_DOMAIN_SIZE=72`, since the NVLink domain spans the rack.
- **Dense SFT, DPO or SMPO launch:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  in front of the command, as their examples carry it (`make train` takes it as
  `EXTRA_DOCKER_ENV="-e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"`).
  Keep it out of a `.env` EP runs also read, since under EP it costs
  throughput ([Performance](performance.md#levers-that-help)).
- **One W&B run across restarts:** a fixed `WANDB_RUN_ID` on the whole job, with
  `WANDB_RESUME=allow` ([Monitoring](monitoring.md)).
- **S3 helpers given a bare key:** `HALO_S3_DEFAULT_BUCKET`.
- **Dataset map and packing workers:** `HALO_DATASET_NUM_PROC` overrides the default (three
  quarters of the CPUs the process may use, at most 64; all but two in
  `prepare_dataset.py`), for example on a memory-tight host.
- **A fused kernel fails on your GPU:** turn off the one that fails
  ([Turning off a fused kernel](../agent-docs/reference/troubleshooting.md#turning-off-a-fused-kernel) ↗).
  - `HALO_FUSED_GLU=0`: the GLU kernels.
  - `HALO_HC_KERNELS=0`: the hyper-connections of GLM-5 Next and DeepSeek-V4.
  - `HALO_DSA_MATMUL=0`: the DSA layers of GLM-5 Next, which go back to stock SDPA.
  - `HALO_QSA_KERNEL=off`: the QSA layers of Qwen3.8-Flash-Next and Qwen4-35B-A3B,
    which go back to tiled SDPA.
  - `HALO_GATED_RESIDUAL_KERNELS=0`: the gated residuals of Qwen3.8-Flash-Next and
    Qwen4-35B-A3B.
  - `HALO_FLEX_SLIDING=0` on every rank: FlexAttention on SDPA runs of
    sliding-window models such as Gemma 4 and Step-3.7. A `full_determinism`
    run of such a model on more than one GPU needs it too.
- **A weight sync that raises naming `HALO_WEIGHT_SYNC_CHUNK_MB`:** set it above the
  held size the message states, as Step-3.7 Flash needs under `fp32_non_ep_params`
  (`1536`).
- **RL code sandboxes:** `HALO_SANDBOX_BACKEND`; the default `local` does not
  isolate the program ([Async GRPO](training-methods/async-grpo-environments.md#the-environments)).
- **A rollout server that cannot dial back on the trainer's routed address:**
  `VLLM_GROUP_HOST` / `SGLANG_GROUP_HOST`
  ([Rollout servers](rollout-servers.md#how-the-trainer-finds-it)).

The rollout-server switches in the compose files (`VLLM_ENABLE_R3`,
`VLLM_SPECULATIVE_CONFIG`, the `*_ATTENTION_BACKEND` pair and others) are
`docker compose` interpolation variables: export them, or put them in `.env`,
where you run compose. The `HALO_TEST_*` variables belong to the test launcher
([Contributing](../agent-docs/contributing/README.md) ↗).
