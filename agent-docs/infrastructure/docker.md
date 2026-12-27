# Docker Guide

The host has no usable Python: PyTorch, DeepEP and Flash Attention are only in the images, so everything runs inside one except the host-runnable gates ([Contributing → Ground rules](../contributing/README.md#ground-rules)), the voice scanner and `scripts/profiling/nvlink_health.py`.

- `halo:hopper` runs on H100/H200 (SM90) with FA2, FA3 and DeepEP.
- `halo:blackwell` runs on B200 (SM100) and B300 (SM103) with FA2, FA4 and DeepEP, and has no FA3.
- `halo:vllm-0.32.0` is the vLLM rollout server, a separate container.
- `halo:vllm-0.34.0rc1.dev1133` is the vLLM rollout server for Inkling-2-Small and Inkling-2-Mini.
- `halo:sglang-0.5.22` is the SGLang rollout server, a separate container.

Release images are published to Amazon ECR Public under `public.ecr.aws/whitecircle/halo` with the same tags, and you
can pull them anonymously without an AWS account ([Registry](#registry)). You can also build them from source under
these local names, without credentials ([Building](#building)). A published image contains the dependencies of its
release, so it runs the checkout of the same release tag, and a checkout of `main` needs an image built from it. A
checkout and an image from opposite sides of the move to transformers 5.26.0 fail at `import halo`: a checkout on that
pin fails on the 1.3.0 images, which shipped transformers 5.24.1, and a checkout from before the pin fails on an image
built on it. The images are x86_64-only, and Grace-based GB200/GB300 hosts (aarch64) need an arm64 build, which the
Dockerfile does not provide.

The host needs the NVIDIA Container Toolkit and an NVIDIA driver R580 or newer, the CUDA 13 floor
that the images' CUDA 13.2 requires. The GPU tiers run on 580.159.03.

## Standard training launch

The `Makefile` wraps the `docker run`, and its `train` target runs `halo launch` with `METHOD` (default `sft`):

```bash
make train CONFIG=examples/sft/gptoss/gptoss-20b-multinode-ep.yaml NPROC=8 EXTRA="--expert_parallel_size=8 --use_grouped_gemm=true"
```

The Makefile's `DOCKER_RUN` runs in the foreground and adds `--network host` (the server GPU tiers
reach the compose server at `localhost:8000`) plus
`-e PYTHONPATH=/workspace -e CUDA_DEVICE_MAX_CONNECTIONS=1`. It mounts `--env-file` and `~/.aws` only
when `ENV_FILE` / `AWS_DIR` are non-empty, so CI runs without credentials. It omits
`--cap-add=SYS_PTRACE`, so py-spy can only attach to a `make` job when `kernel.yama.ptrace_scope` is
0 ([Debugging](../reference/debugging.md#1c-py-spy--cpu-flame-graph-dataloader--python-stalls)).

The detached equivalent is:

```bash
# The local mount other than / (not tmpfs, overlay or a network FS) with the most free space over 20 GB.
D=$(findmnt -rbno TARGET,AVAIL,FSTYPE | awk '$1!="/" && $3!~/tmpfs|overlay|squashfs|nfs|fuse|autofs/ && $2+0>20e9{print $2,$1}' | sort -rn | head -1 | awk '{print $2}')
docker run -d --rm --name <job> --gpus all \
    --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=128g \
    --cap-add=SYS_PTRACE --env-file .env \
    -e HF_HOME="$D/hf" -e HF_DATASETS_CACHE="$D/hf/datasets" \
    -e TMPDIR="$D/tmp" -e HALO_DATA_ROOT="$D" \
    -v "$(pwd)":/workspace -v "$D:$D" -v ~/.aws:/root/.aws -w /workspace \
    halo:blackwell \
    bash -lc "torchrun --nproc_per_node=8 scripts/training/sft.py <config> > \"$D/<job>.log\" 2>&1"
```

These flags matter:

- `--env-file .env` loads `WANDB_API_KEY` and `HF_TOKEN`, and `AWS_DEFAULT_REGION` once you uncomment it
  and give it a value. Nothing loads `.env` for you. Create it from the template (`cp .env.example .env`),
  because the GPU `make` targets and the dev container both require it.
- Set `HF_HOME`, `HF_DATASETS_CACHE`, `TMPDIR` and `HALO_DATA_ROOT` to move the caches, temp files and
  Halo's scratch root (S3 dataset cache under `s3_datasets/`, profiler artifacts under `profiling/`) off
  the small root FS. None of these is a code default: unset, they fall back to `~/.cache/huggingface`, the
  system `/tmp` and `~/.cache/halo`. Keep `TMPDIR` a short path, because a multiprocessing socket under it
  is capped at 108 bytes ([Troubleshooting](../reference/troubleshooting.md#symptom--cause--fix)).
- `--ipc=host` gives the container the host's IPC namespace, which a trainer and a rollout server in
  separate containers on the same host need to sync weights. `docker-compose.vllm.yml` sets `ipc: host`
  on both containers. The container then uses the host's `/dev/shm`, so `--shm-size` has no effect.
- `--shm-size=128g` sets the size of `/dev/shm` in a container with its own IPC namespace, where
  docker's default is 64 MB. NCCL creates its shared-memory segments there, and DataLoader workers
  (`dataloader_num_workers` above 0) pass every batch through it. If a worker's batch does not fit,
  the worker logs `unable to allocate shared memory(shm)` and the run hangs.
- `--ulimit memlock=-1` lifts the locked-memory limit, which NCCL's container guidance asks for
  alongside a larger `/dev/shm`. The EFA compose overlays set it on every service.
- `--ulimit stack=67108864` holds the stack limit at 64 MiB, which the environment sandbox's compiled
  programs take as their cap ([Sandbox → Limits](../training-methods/async-grpo/environments/sandbox.md#limits)).
- `--cap-add=SYS_PTRACE` lets py-spy attach for hang triage (`halo run py-spy-diag`).

A single process on a single GPU needs neither `--ipc=host` nor `--ulimit memlock=-1`. It needs
`--shm-size` only when the batches its DataLoader workers hold at once do not fit in docker's 64 MB
`/dev/shm`. The workers hold `dataloader_num_workers` × `dataloader_prefetch_factor` batches, with the
factor defaulting to 2. Keep `--ulimit stack=67108864` when an environment grades compiled programs in the
local sandbox, because their stack limit is the container's hard stack limit, which is otherwise whatever
the docker daemon or the platform sets.

`HALO_SCRATCH` is the one knob for the scratch volume: the Makefile derives the mount and the four
variables from it, the dev container requires it, and `docker-compose.vllm.yml` mounts it. If you
leave it unset, the Makefile resolves it with the recipe above and stops a target that needs it when
no mount qualifies, while the compose file has no fallback
([Rollout server images](#rollout-server-images)). Export it on a host with more than one large
volume, where the recipe picks by free space, and on a CI runner whose seeded HF cache must stay in
place. Check the volume with `findmnt` or `df -h` before any multi-GB write.

On a host whose docker default runtime rejects `--gpus` (sysbox-runc, for one), set
`DOCKER_RUNTIME=nvidia` on any `make` target.

Drop `--gpus all`, the ulimits and the shm size for a CPU-only job (CPU tests, a one-off script), as
the Makefile's `DOCKER_RUN_CPU` does. Keep both mounts: without `-v "$D:$D"` the log dies with the
`--rm` container, and the CPU tests that call `from_pretrained` directly fail without an HF cache once
the Hub is unreachable.

```bash
docker run -d --rm --name <job> \
    -e PYTHONPATH=/workspace -e HF_HOME="$D/hf" \
    -v "$(pwd)":/workspace -v "$D:$D" -w /workspace \
    halo:blackwell \
    bash -lc "pytest -m cpu tests/cpu > \"$D/<job>.log\" 2>&1"
```

## Image matrix

| Component | Hopper | Blackwell |
|-----------|--------|-----------|
| Base NGC `nvcr.io/nvidia/pytorch:26.03-py3` (Ubuntu 24.04, Python 3.12, CUDA 13.2) | Yes | Yes |
| PyTorch 2.11.0+cu130 (reinstalled from the cu130 index over the base's build) | Yes | Yes |
| Transformers 5.26.0 · TRL 1.14.2 · Accelerate 1.11.0 · PEFT 0.22.0 · sentence-transformers 6.3.0 · Liger 0.8.4 (`uv.lock`) | Yes | Yes |
| huggingface-hub 2.5.0 · tokenizers 0.23.3 · datasets 5.2.0 · `kernels` 0.19.1 (`uv.lock`) | Yes | Yes |
| Flash Attention 2 | Built from tag `v2.8.3.post1`, split-K kernels stubbed | Inherited from `BASE_IMAGE`, which is the pin; the build asserts it imports |
| Flash Attention 3 (SM90) | Yes | No |
| Flash Attention 4 (`flash-attn-4[cu13]==4.0.0b37`, `flash_attn.cute`) | No | Yes |
| DeepEP V2 (commit `af9a040`, built `9.0+PTX`) | Yes | Yes |
| NCCL `nvidia-nccl-cu13` at `uv.lock`'s exact pin, shared with the rollout images (asserted at build) | Yes | Yes |
| EFA userspace: rdma-core, AWS libfabric and one pinned `aws-ofi-nccl` build (`docker/efa/install_efa_userspace.sh`), shared with the rollout images | Yes | Yes |
| cuBLAS `nvidia-cublas` 13.8.0.4 (CUDA 13.4.3), overriding torch's locked 13.1.0.3; asserted at build | Yes | Yes |
| NVSHMEM (`nvidia-nvshmem-cu13`, transitive via torch) | Yes | Yes |
| `nvidia-cutlass-dsl` 4.6.2 (CUDA 13 runtime flavor only) + `quack-kernels` 0.6.4 | Yes | Yes |
| `flash-linear-attention` 0.6.0 + `causal-conv1d` 1.6.2.post1, built at `uv.lock`'s pins (FLA's Blackwell state-kernel restriction and its Hopper gated-backward refusal: [Qwen3.5](../models/qwen3_5.md#linear-attention-qwen3_5moegateddeltanet)) | Yes | Yes |
| FlashAdamW (`flashoptim==0.1.4`) | Yes | Yes |
| DeepGEMM (2.8.2, commit `5081f85`; native fp8/fp4 grouped MoE GEMM behind `lowp_backend: native`; JIT-compiles at runtime) | No | Yes |
| Mixture-of-Kittens (commit `f3a8bd2`, the fused MoE kernels behind `moe_backend: mok`; SM103 code only, so B300 and not B200; the published images of 1.3.1 and earlier do not carry it) | No | Yes |
| Gigatoken tokenizer backend (`gigatoken` 0.9.x, `tokenizer_backend: gigatoken`) | Yes | Yes |
| uv 0.13.x, AWS CLI v2, bubblewrap (Claude Code via `INSTALL_CLAUDE_CODE=1`, off by default) | Yes | Yes |

`TARGET_GPU` sets the build's CUDA arch list in `/etc/cuda_arch`: `9.0` for Hopper, `10.0+PTX` for Blackwell
(one image serves SM100 and SM103). Each source build exports it as `TORCH_CUDA_ARCH_LIST`, except
Mixture-of-Kittens, which `MOK_ARCH` builds for SM103 alone. The image's `ENV` keeps the base's
`TORCH_CUDA_ARCH_LIST=7.5 8.0 8.6 9.0 10.0 12.0+PTX`, which a bare `docker run ... python` and a `bash -lc`
job see (`.bashrc` re-exports `/etc/cuda_arch` only in an interactive shell). DeepEP overrides it, and
[DeepEP](deepep.md) explains why that list does not bound the kernels Halo runs. `transformer_engine` is
uninstalled.

On Blackwell, FA4 is the auto-selected attention, but FA2 is still available
([Flash Attention](../optimization/flash-attention.md)). Either training image is about 30–32 GB. A cold
build takes tens of minutes, with Hopper the longest because it builds FA2 and FA3 from source.

## Building

The build needs no GPU (it cross-compiles via `TORCH_CUDA_ARCH_LIST`) and no credentials.

```bash
make build-hopper
make build-blackwell
make build-vllm      # halo:vllm-0.32.0
make build-vllm-inkling2   # halo:vllm-0.34.0rc1.dev1133, Dockerfile.vllm with --build-arg VLLM_ENGINE=inkling2
make build-sglang    # halo:sglang-0.5.22
make build-all       # all five

# Raw equivalent; pass the stamps `make` adds yourself
docker build --build-arg SOURCE_REVISION=$(git rev-parse --short HEAD) \
  --build-arg BUILD_DATE=$(date -u +%Y-%m-%d) --build-arg TARGET_GPU=blackwell -t halo:blackwell .
```

A bare `docker build` targets Hopper (`ARG TARGET_GPU=hopper`). The server tags carry the engine
release read off `Dockerfile.vllm` / `Dockerfile.sglang` (`ARG VLLM_VERSION`, `ARG VLLM_INKLING2_VERSION`,
`ARG SGLANG_VERSION`).

- **uv, not Poetry.** Dependencies install into the system interpreter. `uv export --locked` writes the dev
  group plus the `gigatoken`, `flash-optimizers`, `modal` and `whitecircle` extras to a requirements file, and
  `uv pip install --system --no-deps -r` installs it. Keep `--no-deps`, because without it the resolver
  reinstalls torch, Flash Attention and DeepEP over the source builds. The source-built pre-installs
  (`causal-conv1d`, `flash-linear-attention`) take it too, so their dependencies come from the lock.
  `make check-lock` replays this install in a throwaway container and fails on a stale lock.
- **`SOURCE_REVISION`** busts the source-COPY cache: `make build-*` stamps the short git SHA, so a
  code-only change reruns only the COPY and the editable reinstall. All five images carry it as
  `org.opencontainers.image.revision`, with `VERSION` and `BUILD_DATE` as `.version` and `.created`
  (a raw build without the stamps labels the revision `dev` and leaves the date empty), so
  `docker inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' halo:blackwell`
  names the commit an image carries.
- **Every upstream clone is pinned** to a commit or tag: DeepEP `af9a040`; Blackwell's DeepGEMM `5081f85` and
  Mixture-of-Kittens `f3a8bd2`;
  Hopper's FA2 `v2.8.3.post1` and FA3 at the `main` commit `c46b8144` (no FA3 release supports CUDA 13);
  `aws-ofi-nccl` at the commit the EFA script pins, configured `--disable-tests` (its tests need `mpi.h`);
  `gdrcopy` at `GDRCOPY_COMMIT`. Blackwell's FA2 comes from `BASE_IMAGE` (default
  `nvcr.io/nvidia/pytorch:26.03-py3`).
- **Mixture-of-Kittens build.** The build refuses an nvcc other than torch's CUDA 13.0, but the base ships 13.2,
  so for this step the Blackwell build installs the 13.0 compiler and the CUDA development headers that torch's
  own headers include, then purges them afterwards, since the extension links cudart statically. It also
  installs with `--no-deps`, so pip keeps the locked NCCL that DeepEP was built against and does not replace it
  with torch's metadata pin.
- **Hopper FA2 split-K stub.** The build works around a hang in CUDA 13.2's ptxas on the 24 sm_90 split-K kernels
  by replacing them with throw-stubs (`docker/training/flash_attn_split_stubs_hopper.cpp`). It also pins the dense
  and varlen forwards to one split by changing `num_splits` from 0 to 1 in `flash_api.cpp`, which the build
  asserts. Otherwise their split heuristic would pick split-K for a small unpadded batch and for decode under GQA.
  The backward never uses split-K, and only `flash_attn_with_kvcache`, which nothing in Halo calls, can still
  reach a stub.
- **No `flash_attn.cute` on Hopper.** FA2's source build also installs an old copy of FA4's CuTe DSL
  sources, which does not import against the pinned cutlass-dsl; the Hopper build removes it, so every
  FA4 probe reads FA4 as not installed there.
- **Known `pip check` gaps.** The cutlass-dsl metapackage requires its CUDA 12 runtime flavor, which
  neither image has (both run CUDA 13), and neither has the `nvidia-cuda-nvdisasm` wheel it declares,
  because the pinned set is installed without its dependencies. cutlass-dsl only runs `nvdisasm` to
  keep SASS (`CUTE_DSL_KEEP=sass`).
- **Build-time checks.** `docker/training/verify_image.py` imports the stack, the target GPU's
  attention kernels, the cutlass-dsl the locked install re-pins and the extras. The build then runs
  `halo --help` and checks the bubblewrap jail's subordinate id maps. DeepEP's kernels need a GPU, so
  they are checked at runtime ([Verifying](#verifying-and-debugging)).
- **License.** The images are labeled `LicenseRef-Halo` and carry `LICENSE` + `APACHE-2.0.txt`.

Rebuild after a `pyproject.toml` / `uv.lock` change (run `uv lock` first) or to move Flash Attention,
DeepEP or the base image.

## Baked-in environment variables

| Variable | Value | Effect |
|----------|-------|--------|
| `CUDA_DEVICE_MAX_CONNECTIONS` | `1` | This is latched by the driver at `cuInit` (DeepEP import), so it must be set from PID 1. EP is validated with this setting ([DeepEP](deepep.md#environment-variables)), but it does not make racy single-domain multi-group EP safe, which `ParallelismConfig` rejects. |
| `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` | `0` | The NGC base defaults fp32 matmuls to TF32, whose 10-bit mantissa collapses adjacent RoPE positions past 2048 in remote code that computes RoPE with a matmul. |
| `USE_HUB_KERNELS` | `NO` | With `kernels` installed, a stock `from_pretrained` kernelizes the model by default, swapping layer forwards for kernel-hub builds it fetches from the Hub at load time. `NO` turns this off for every load, even an explicit `use_kernels=True`. Halo's own loads pass `use_kernels=False` either way. Set `YES` to let your own stock loads in the image kernelize, which fetches the builds from the Hub. `NO` also leaves `kernels`' per-call wrappers off every modeling module imported after `halo`, which saves host time on each layer forward ([Qwen3.5 → Linear attention](../models/qwen3_5.md#linear-attention-qwen3_5moegateddeltanet)). Outside the image the variable is unset, which transformers reads as `YES`, so set `NO` there too. |
| `FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED` | `1` | Persist the FA4 CuTe DSL kernel cache. FA4 compiles each kernel on its first use: the first call of one forward kernel at 4,096 tokens and 16 heads took 2.4 s on one B300, and 2.9 ms from a filled cache ([GPU Training Theory → The first call is slow](../reference/gpu-training-theory.md#the-first-call-is-slow)). |
| `CUTE_DSL_ENABLE_TVM_FFI` | `1` | TVM-FFI direct-invocation ABI for CuTe DSL kernels. Liger's CuTe DSL RoPE returns wrong results under it, so Halo pins Liger's RoPE to Triton ([Liger → Kernel implementation](../optimization/liger-kernels.md#kernel-implementation)). |
| `EP_SUPPRESS_NCCL_CHECK` | `1` | Silences DeepEP's duplicate-NCCL-runtime check, which flags the NGC base's HPC-X NCCL transport plugin beside the pip `libnccl.so.2`. |
| `NCCL_IB_DISABLE=0`, `NCCL_NET_GDR_LEVEL=2`, `NCCL_IB_HCA=mlx5`, `NCCL_P2P_LEVEL=NVL`, `NCCL_DEBUG=WARN` | — | Mellanox IB/RoCE defaults; IB clusters need no extra env. |
| `PYTHONPATH` | `/workspace` | Lets `python tests/.../foo.py` resolve the `tests` package. |
| `TOKENIZERS_PARALLELISM` | `false` | — |
| `HF_XET_HIGH_PERFORMANCE` | `1` | High-throughput Hub transfers (supersedes `HF_HUB_ENABLE_HF_TRANSFER`). |
| `HF_HUB_DISABLE_TELEMETRY` | `1` | Stops the Hub usage pings, such as the one TRL's trainers send from rank 0 at construction. Export `0` to send them. |
| `TRANSFORMERS_NO_ADVISORY_WARNINGS` | `1` | Silences transformers' advisory warnings. |

`FLASH_ATTENTION_CUTE_DSL_CACHE_DIR` and `TRITON_CACHE_DIR` are not baked into the image. When they are
unset, Halo points each at `$HF_HOME/<subdir>` (else the temp dir), so one mounted volume keeps every
kernel cache across `--rm` containers. If the location is not writable, Halo falls back with a warning.
Set the variables to use a different location. fla's autotuners persist measured configs in the Triton
cache (`FLA_CACHE_RESULTS` defaults on), and some keys are shape-derived, so an ephemeral cache
re-benchmarks for each sequence length on every run.

When an autotuner starts from a fresh cache, it can pick a different config, which changes bf16 rounding, and routing
and index selection can amplify this. Across separate cold caches, tiny GLM-5 Next's logits moved by up to 12.4%,
while Qwen3.5-35B-A3B, Qwen3.6-35B-A3B and GLM-5.3-Flash cut to six layers stayed bit-identical. Across two runs that
shared one cold cache, tiny Qwen3-Next's gradients moved by up to 6.1e-5, Qwen3.5 MoE's by 2.4e-7 and
Qwen3.8-Flash-Next's by 6e-8, while the 13 other tiny families stayed bit-identical. Runs that need to match bit for
bit must share an already warm cache, and no other run may fill that cache in the meantime.

The FA4 cache serializes each kernel file's writer with `flock`. If `flock` fails (Lustre without
`flock`), the first use of each kernel raises after a 15 s lock timeout, even mid-run. If locks are
node-local (NFS `nolock` or `local_lock=flock`, Lustre `localflock`), one node can load a file another
is still writing. In either case, set `FLASH_ATTENTION_CUTE_DSL_CACHE_DIR` to node-local storage.

The runtime NCCL is the pip wheel `nvidia-nccl-cu13`, pinned to the exact version in `uv.lock`. The
NGC `NCCL_VERSION` environment variable is the base image's label and does not reflect this pin. All
three Dockerfiles read the pin through `docker/nccl_pin.py`, which also holds the DeepEP V2 floor.
Its `--verify` fails the build if a later step re-resolved the wheel or if the `libnccl.so.2` a
process resolves is not that wheel's (otherwise the base's older system copy would reach the
weight-sync communicator).

The runtime cuBLAS is the pip wheel `nvidia-cublas`, pinned with an `override-dependencies` entry in
`pyproject.toml`, because torch's `cuda-toolkit[cublas]` extra pins 13.1.0.3, which drops the trailing rows
of some bf16 matmuls ([pytorch/pytorch#203481](https://github.com/pytorch/pytorch/issues/203481)). 13.8.0.4
passes the reproducer cases, while 13.7.0.27 was reported to still fail. The wheel's `nvidia-cuda-nvrtc`
dependency is not pinned and stays at torch's lock. `docker/training/verify_image.py` fails the build if the
library torch loads is not this wheel. The pin only reaches the two training images. The vLLM and SGLang
rollout images use the cuBLAS of their own bases and do not pin or check it.

## RDMA networking (InfiniBand and EFA)

Every image is EFA-ready as built. `docker/efa/install_efa_userspace.sh` installs the EFA installer
1.46.0's rdma-core (60) and AWS libfabric 2.3.1amzn4.0 (`/opt/amazon/efa`), replacing the NGC base's
MOFED rdma-core in the training images and the distro rdma-core of the server bases. It also builds
`aws-ofi-nccl` at one pinned commit against the `uv.lock` NCCL. The plugin is GIN-capable and exposed
as `libnccl-gin.so`, with GDRCopy's `libgdrapi` alongside it in the training images. Both ends of a
weight-sync group must run this one build, rdma-core included
([Rollout Servers → Servers on other nodes](rollout-servers.md#servers-on-other-nodes-efa)).

InfiniBand and RoCE run on the [baked defaults](#baked-in-environment-variables); EFA is selected per
job, so there is no separate `-efa` tag. [Multi-Node → RDMA fabrics](../parallelism/multi-node.md#rdma-fabrics)
gives the launch env per fabric.

## Rollout server images

`halo:vllm-0.32.0` is upstream `vllm/vllm-openai:v0.32.0` and `halo:sglang-0.5.22` upstream
`lmsysorg/sglang:v0.5.22`, each with the `uv.lock` NCCL, the EFA userspace and the weight-sync patches
asserted at build. `halo:vllm-0.34.0rc1.dev1133` is the same `Dockerfile.vllm` over vLLM's Inkling 2 build, vLLM main
at commit `647a76866b4559a74e27d1c6b55fbffe85c07ce4`. It serves
[Inkling-2-Small](../models/inkling2.md#rollouts) and [Inkling-2-Mini](../models/inkling2.md#inkling-2-mini). Its base is upstream's
`vllm/vllm-openai` pinned by digest, and the build asserts the engine reports
`0.34.0rc1.dev1133+g647a76866`. Each image pins its own torch and transformers, so the trainer never imports
either engine.

Each compose file requires one host path, with no fallback: `docker-compose.vllm.yml` requires
`HALO_SCRATCH`, even to start the server alone, and `docker-compose.sglang.yml` requires
`SGLANG_MODEL_DIR`. Set these in your shell or in the repo-root `.env`.
[Rollout Servers](rollout-servers.md) covers the build gates, patches, serving flags and the families
each serves.

## Registry

Prebuilt images live on Amazon ECR Public:

```bash
docker pull public.ecr.aws/whitecircle/halo:blackwell     # or :hopper
docker pull public.ecr.aws/whitecircle/halo:vllm-0.32.0
docker pull public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133   # Inkling 2
docker pull public.ecr.aws/whitecircle/halo:sglang-0.5.22
```

Each moving tag has an immutable release pin: `blackwell-1.3.2`, `hopper-1.3.2`, `vllm-0.32.0-1.3.2`,
`vllm-0.34.0rc1.dev1133-1.3.2`, `sglang-0.5.22-1.3.2`. There is deliberately no `latest` tag, which would let a
Hopper host pull a Blackwell image. Use trainer and server images from the same release, because the vLLM image
unpickles the trainer's `ncclUniqueId` through a shim at the trainer's module path. To pin a release, pull its tag
and retag it under the local name the `make` targets use:

```bash
docker pull public.ecr.aws/whitecircle/halo:hopper-1.3.2
docker tag  public.ecr.aws/whitecircle/halo:hopper-1.3.2 halo:hopper
```

The compose files take the server images from `VLLM_IMAGE` / `SGLANG_IMAGE` (default: the local
`halo:vllm-0.32.0` / `halo:sglang-0.5.22`) and build nothing, so a pulled server image needs no
retag: `export VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0`.

Maintainers publish with `make push-public-all` (`ecr-public-login` plus the five `push-public-*`
targets). To host the images elsewhere, `docker tag` and `docker push` the local builds, which hold
nothing sensitive. `tests/cpu/config/test_release_version_in_sync.py` holds every statement of the
release to `pyproject.toml`'s `version`: the `uv.lock` entry, the `Makefile` `VERSION`, each Dockerfile's
`ARG VERSION`, `CITATION.cff`, the README's newest release entry and every documented image pin.

## Verifying and debugging

```bash
docker run --gpus all --rm halo:hopper bash -c "
    python -c \"import torch; print(torch.__version__, torch.cuda.is_available())\" && \
    python -c \"import transformers, trl, accelerate; print(transformers.__version__, trl.__version__)\" && \
    python -c \"import flash_attn; print('FA2', flash_attn.__version__)\" && \
    python -c \"from flash_attn_interface import flash_attn_func; print('FA3 OK')\" && \
    python -c \"import deep_ep; print('DeepEP OK')\"
"

docker exec -it <container_id> bash        # shell into a running container
docker logs <container_id>                 # view job logs
docker system prune -a                     # free disk on "no space left"
```

The FA3 line is Hopper-only. `import deep_ep` also succeeds without a GPU, so that line only checks the build,
and DeepEP's kernels only run with `--gpus`. Containers have no AWS credentials, so mount `-v ~/.aws:/root/.aws`
for S3 and re-run `aws sso login` on the host after an `SSOTokenLoadError` ([AWS Auth](aws-auth.md)).

[Claude Code](https://code.claude.com) is installed only with `--build-arg INSTALL_CLAUDE_CODE=1`,
at `/root/.local/bin/claude` (best-effort, non-fatal). The skills (`skills/`, symlinked from
`.claude/skills` and `.agents/skills`) are copied into `/workspace` at build time. If you mount a
checkout at `/workspace`, its own skills replace them.

## Cloud and dev setup

[RunPod](runpod.md), [SkyPilot](skypilot.md) and [Nomad](nomad.md) have their own pages, and
[Development Environment](../contributing/development-environment.md) covers VS Code, the dev container and a
host `.venv`.

### Platforms that start the container

Platforms like Modal start the container themselves and do not accept `docker run` flags. The image's
ENTRYPOINT is NGC's `nvidia_entrypoint.sh`, which prints the NGC banner and then runs the command it is
given (`exec "$@"`), or bash when it gets none. The default CMD prints `Halo ready.` and exits, so a
platform that runs the CMD stops there. Give it a command instead, such as `sleep infinity` on RunPod.
Clear the entrypoint only to drop the banner.

`halo launch` and `halo run` work from any directory because the package is installed editable at
`/workspace`. `halo launch` resolves a relative config path against your directory first and the repo root
second, then runs the script from the repo root. Every recipe sets a relative `output_dir`
(`checkpoints/<run>`), so its checkpoints land under `/workspace` inside the container. Pass `--output_dir`
on a mounted volume if you want them to outlast the container. Check `df -h /dev/shm` in the platform's
container before you raise `dataloader_num_workers` ([Standard training launch](#standard-training-launch)).

This minimal Modal app runs one SFT recipe and keeps its checkpoints on a volume. Most recipes report to
Weights & Biases, so it passes `--report_to=none` to run without a key:

```python
import subprocess

import modal

image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper").entrypoint([])  # drops the banner
app = modal.App("halo-sft", image=image)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True)


@app.function(gpu="H100", volumes={"/vol": volume}, timeout=60 * 60)
def train():
    subprocess.run(
        [
            "halo", "launch", "sft", "examples/sft/<family>/<recipe>.yaml",
            "--output_dir=/vol/runs/<run>", "--report_to=none",
        ],
        check=True,
    )
    volume.commit()
```

On Modal's Image Builder `2025.06`, a function on a vLLM server image fails at startup until the Modal client is
installed into the image ([Modal → Serving with vLLM](../../human-docs/modal.md#serving-with-vllm)).
