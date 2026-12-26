# Environment variables

For most runs you only need to set the paths and secrets below, and the image already sets the tricky
variables. See the
[Configuration Reference](../agent-docs/reference/configuration-reference.md#environment-variables) ↗
for every toolkit variable and its default.

Halo never loads `.env` itself ([Installation](installation.md#3-create-a-env-file)). The GPU test
targets pass it to the container the same way `make train` does (`ENV_FILE=` turns this off), and
compose also reads it for `${VAR}` substitution.

**Leave NCCL settings to the image.** The image already includes the NCCL tuning, the CUDA
connection limit and the TF32 fix, so don't copy `-e NCCL_*=...` flags from other clusters. The
exceptions are the EFA recipe (`make ... EFA=1`), the no-fabric recipe a GRPO trainer shares with
its rollout server ([Before a GRPO run](cookbooks/README.md#before-a-grpo-run)) and
`NCCL_SOCKET_IFNAME` on a multi-homed host ([Clusters](clusters.md)).

## Paths

By default all four of these end up on the root filesystem, and that is usually too small for a real
run, so point them at a large disk:

- `HF_HOME` is where model downloads go.
- `HF_DATASETS_CACHE` holds the dataset and Arrow cache.
- `TMPDIR` is for temp files.
- `HALO_DATA_ROOT` is Halo's own scratch space, used for the S3 dataset cache and profiler output.

On the host, the `make` targets mount the volume named by `HALO_SCRATCH` and put all four on it. If
`HALO_SCRATCH` is not set, they use the local mount other than `/` with the most free space.

In the compose `training` service, `HALO_SCRATCH` is used for `TMPDIR` and `HALO_DATA_ROOT`. The vLLM
compose file refuses to start without `HALO_SCRATCH`, even if you only want to run the server, and its HF
cache follows the `HF_HOME` on the host.

To pick the volume yourself, export `HALO_SCRATCH` in your shell, since `make` doesn't read `.env` and a
value set only there affects only compose.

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

For boolean variables, `1`, `true`, `yes` and `on` are interpreted as true, and `0`, `false`, `no`
and `off` are interpreted as false. Anything else, as well as a malformed number in a numeric
variable, logs a warning and falls back to the default.

- **Per-node disks:** set `DIST_SHARED_FILESYSTEM=0`. If you're on NFS or EFS and it reports
  `Stale file handle`, set only `DIST_INPUT_SHARED_FILESYSTEM=0` and leave the output side shared
  ([Clusters](clusters.md#storage)). Set the same values on every rank.
- **Long waits:** increase `DIST_STORE_TIMEOUT_HOURS` if one rank takes longer than the timeout for
  a download, dataset pack, queued model load or checkpoint write. Increase
  `DIST_NCCL_TIMEOUT_MINUTES` if the cross-node all-to-alls are slow, or if a gathered-save part
  takes longer than the timeout to write.
- **Shared NFS with long attribute caching:** increase `DIST_FS_PROBE_TIMEOUT_SECONDS` if the
  multi-node startup probe refuses a mount that you declared shared.
- **Slow EP saves on a shared filesystem:** increase `HALO_CHECKPOINT_WRITERS_PER_NODE` (default
  `1`), which is how many ranks per node write a gathered checkpoint. Each writer holds one gathered
  layer and the part it is filling in host RAM.
- **NVL72:** the NVLink domain spans the rack, so set `NVLINK_DOMAIN_SIZE=72`.
- **Dense SFT, DPO or SMPO launch:** prefix the command with
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, as their examples do. If you're using
  `make train`, use `EXTRA_DOCKER_ENV="-e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"`. This
  setting costs throughput under EP, so don't put it in a `.env` that EP runs also read
  ([Performance](performance.md#levers-that-help)).
- **One W&B run across restarts:** set a fixed `WANDB_RUN_ID` on the whole job, with `WANDB_RESUME=allow`
  ([Monitoring](monitoring.md)).
- **S3 helpers given a bare key:** set `HALO_S3_DEFAULT_BUCKET`.
- **Dataset map and packing workers:** by default, Halo uses three quarters of the CPUs the process may
  use, up to 64. In `prepare_dataset.py` it uses all but two. Set `HALO_DATASET_NUM_PROC` to override
  this, for example on a host that is short on memory.
- **A fused kernel fails on your GPU:** turn off the one that fails
  ([Turning off a fused kernel](../agent-docs/reference/troubleshooting.md#turning-off-a-fused-kernel) ↗).
  - `HALO_FUSED_GLU=0`: the GLU kernels.
  - `HALO_HC_KERNELS=0`: the hyper-connections of GLM-5 Next and DeepSeek-V4.
  - `HALO_DSA_MATMUL=0`: the DSA layers of GLM-5 Next, which go back to stock SDPA.
  - `HALO_QSA_KERNEL=off`: the QSA layers of Qwen3.8-Flash-Next and Qwen4-35B-A3B, which go back to tiled
    SDPA.
  - `HALO_GATED_RESIDUAL_KERNELS=0`: the gated residuals of Qwen3.8-Flash-Next and Qwen4-35B-A3B.
  - `HALO_FLEX_SLIDING=0` on every rank: FlexAttention on SDPA runs of sliding-window models such as Gemma
    4 and Step-3.7. You also need this for a `full_determinism` run of such a model on more than one GPU.
- **A weight sync that raises naming `HALO_WEIGHT_SYNC_CHUNK_MB`:** set it above the held size the
  message gives, for example `1536` for Step-3.7 Flash under `fp32_non_ep_params`.
- **RL code sandboxes:** choose one with `HALO_SANDBOX_BACKEND`. The default `local` does not
  isolate the program ([Async GRPO](training-methods/async-grpo-environments.md#the-environments)).
- **A rollout server that cannot dial back on the trainer's routed address:**
  set `VLLM_GROUP_HOST` or `SGLANG_GROUP_HOST`
  ([Rollout servers](rollout-servers.md#how-the-trainer-finds-it)).

If you want to change one of the rollout-server switches in the compose files (`VLLM_ENABLE_R3`,
`VLLM_SPECULATIVE_CONFIG`, the `*_ATTENTION_BACKEND` pair and others), export it or put it in `.env`
where you run compose, because they are `docker compose` interpolation variables. The `HALO_TEST_*`
variables are for the test launcher ([Contributing](../agent-docs/contributing/README.md) ↗).
