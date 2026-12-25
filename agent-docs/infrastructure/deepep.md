# DeepEP

DeepEP provides the all-to-all GPU kernels (dispatch and combine) for MoE Expert Parallelism. EP has no NCCL
fallback, so without DeepEP, `DeepEPDispatcher.__init__` raises an `ImportError` pointing here. Every other
mode runs without it, as does EP under
[`moe_backend: mok`](../parallelism/expert-parallelism.md#mixture-of-kittens-backend), which does not build a
DeepEP dispatcher. The images ship DeepEP. This page is the from-source runbook and the runtime reference.

The images pin DeepEP V2 at commit `af9a040`, built with `TORCH_CUDA_ARCH_LIST=9.0+PTX` on both. That
list governs only the ahead-of-time `legacy` (V1) kernels in `deep_ep._C`. The `elastic` V2
dispatch/combine kernels ship as sources (`deep_ep/include/deep_ep/impls/*.cuh`) and JIT-compile for
the live device, so the image keeps the full CUDA toolkit and the architecture list needs no
Blackwell entry.

V2 uses `deep_ep.ElasticBuffer` for EP. It uses the **NCCL Gin** backend (GPU-Initiated Networking
over RDMA) across NVLink domains, and a non-Gin NVLink path within one domain. You can still use the
legacy `deep_ep.Buffer` (CUDA IPC over NVLink) for intranode EP
([Transport backend](#transport-backend)).

## Prerequisites

- NVLink within a node: Blackwell (B200/B300) or Hopper (H100/H200).
- RDMA for an EP group that spans NVLink domains (`EPConfig.spans_domains`: more than one domain and
  `node_local=False`). An intranode group runs the non-Gin path and needs none.
- Python 3.12, PyTorch 2.11 (`torch>=2.11.0,<2.12.0`), CUDA 12.3+ (the image runs 13.2), ninja (nvcc
  device linking under `-rdc=true`).
- **NCCL 2.30.4+**, the Gin floor. `uv.lock` pins the exact version every image shares, overriding the
  `nvidia-nccl-cu13==2.28.9` that torch 2.11+cu130 declares.

## Build from source

```bash
# 1. NCCL at uv.lock's EXACT pin, the version every image shares: a floor lets two images resolve
#    different wheels, and the RL weight-sync ncclCommInitRank then fails on the skew. torch's
#    libtorch_cuda.so links the same nvidia/nccl/lib/libnccl.so.2, so torch moves with it
#    (torch.cuda.nccl.version() still prints its 2.28.9 compile-time constant).
pip install "nvidia-nccl-cu13==$(python docker/nccl_pin.py uv.lock)" --no-deps
pip install ninja

# 2. Build DeepEP against the PyTorch in this environment.
git clone https://github.com/deepseek-ai/DeepEP.git && cd DeepEP && git checkout af9a040
export TORCH_CUDA_ARCH_LIST="9.0+PTX"
export CPATH=/usr/local/cuda/targets/x86_64-linux/include/cccl:${CPATH}   # CUDA 13 moved the CCCL headers
PYBIN=$(python -c "import sys; print(sys.prefix + '/bin')")               # ninja must be on PATH for nvcc
export PATH="$PYBIN:/usr/local/bin:/usr/bin:/usr/local/cuda/bin:$PATH"
pip install --no-build-isolation .

# 3. Verify (needs a GPU: the import runs cuInit).
python -c "import deep_ep; print(deep_ep.__version__, deep_ep.ElasticBuffer, deep_ep.topk_idx_t)"
```

**NVSHMEM** is needed for DeepEP's device linking and the legacy buffer; V2 internode uses Gin. With
PyTorch 2.11+cu130 it arrives as `nvidia-nvshmem-cu13`. **Do not** install `nvidia-nvshmem-cu12` on top,
because it clobbers the cu13 headers and breaks device linking against CUDA 13's `nvshmem_device.a`.

A PyTorch upgrade makes the compiled `deep_ep/_C*.so` ABI-incompatible (undefined-symbol errors). Clean
`build/`, `*.egg-info`, `deep_ep/_C*.so` and any `site-packages/deep_ep*`, then rebuild with the same
exports.

## Environment variables

The DeepEP knobs (`EP_DISABLE_GIN`, `EP_SUPPRESS_NCCL_CHECK`, `CUDA_DEVICE_MAX_CONNECTIONS`,
`HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK`, `HALO_DEEPEP_NUM_SMS`, `HALO_DEEPEP_NUM_QPS`,
`HALO_DEEPEP_GPU_TIMEOUT_SECONDS`, `HALO_EP_SHARED_OVERLAP`, `HALO_EP_CAPACITY_DEDUP`) and their
defaults are cataloged in
[Environment variables](../reference/configuration-reference.md#environment-variables).

`CUDA_DEVICE_MAX_CONNECTIONS=1` is an image `ENV` that serializes device work onto one hardware queue. The EP suites
are validated with it, and the trainer warns at startup when it differs. No supported shape is known to require it.
On 8 GPUs, `ep_size=2` (four 2-rank dispatch groups) and `ep4+etp2` (two 4-rank groups) each train 120 steps cleanly
at `8` too, on gpt-oss-20b at sequence length 4096 (Halo 1.1.0). It costs no throughput: against `8`, `ep_size=8`
reads +1.5% and `ep_size=2` +0.2% (8× B300, gpt-oss-20b, sequence length 4096, batch 1, GC on, Halo 1.1.0). The
driver latches it at `cuInit`, so a launch outside the image has to export it before the process starts. It does not
make the racy single-domain multi-group shape safe ([EP grouping](#reliable-ep-group-shapes)).

If a setting differs between ranks, the job hangs or the ranks drift apart silently, and it does not show up as a
slow run. These must agree across every rank of the job:

- `HALO_EP_CAPACITY_DEDUP` changes how many collectives a rank runs.
- `HALO_GRAD_BUCKET_MB` sets the chunk boundaries of the bucketed gradient reductions (EP, TP and QLoRA alike).
- `HALO_CHECKPOINT_WRITE_THREADS` controls whether a rank refuses a save that its peers have entered (a negative
  count raises on every rank once the ranks agree). `HALO_CHECKPOINT_WRITERS_PER_NODE` controls which ranks keep
  which chunks of a gathered save.
- `DIST_NCCL_TIMEOUT_MINUTES` and `DIST_STORE_TIMEOUT_HOURS` decide which rank gives up on a join first, and
  the others then die on the next collective and blame it. `DIST_FS_PROBE_TIMEOUT_SECONDS` decides how long
  each rank waits for the filesystem probe's file.
- `FLASH_ATTENTION_DETERMINISTIC` is transformers' determinism switch and selects the attention backend, FA4 or its
  fallback, for a head_dim-256 model
  ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)). `HALO_FLEX_SLIDING` selects the
  backend for an SDPA run. `HALO_FP32_MATMUL_PRECISION` determines whether a rank's fp32 matmuls are rounded through
  TF32.
- `HALO_WEIGHT_SYNC_GATHER_AHEAD` sets the order in which a push issues its expert gathers, and
  `HALO_WEIGHT_SYNC_PARITY_PROBE` whether a rank runs the first push's probe forward.
- `HALO_DEEPEP_GPU_TIMEOUT_SECONDS`, `HALO_DEEPEP_NUM_SMS`, `HALO_DEEPEP_NUM_QPS`,
  `HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK` and `EP_DISABLE_GIN` are wire parameters both ends of the all-to-all share.

`agree_rank_uniform_env` (`halo/distributed/rank_uniform_env.py`) gathers the values after the device
bind and before the weight load, and `load_distributed_model` repeats it as a latched backstop. If they
differ, it raises `Rank-uniform toolkit environment differs across ranks` with rank 0's values. It
compares the resolved settings, so an unset knob and one exported at its default are the same. DeepEP
reads `EP_DISABLE_GIN` as a raw string, so the check compares it as one, with a blank export reading as
unset. `FLASH_ATTENTION_DETERMINISTIC` is compared by transformers' own rule, under which only `1` turns
it on.

The NCCL watchdog (`DIST_NCCL_TIMEOUT_MINUTES`) covers every group the EP config creates, but not the
dispatch/combine barrier, which is a GPU spin-wait with its own budget, `HALO_DEEPEP_GPU_TIMEOUT_SECONDS`. The
default of 100 is long enough to tolerate transient host stalls, and to let an FA4 kernel that failed to warm up at
load time compile on first use.

That budget bounds the skew between ranks. The clock starts when a rank enters the
barrier, so a gap between steps does not count against it. A single-writer checkpoint can exceed it at scale,
so every save path and the teardown fence on a host-side collective first, under the much larger
watchdog. Raise the budget only for a phase whose skew is expected and outlasts it, because a larger budget
also makes a real hang surface later.

## Buffer sizing

`ElasticBuffer` is sized from the global max per-rank token count, so the dispatcher all-reduces that
max before building or growing the buffer. The buffer only grows, and its capacity rounds up to a
multiple of 256 tokens.

Every MoE layer in a forward sees the same token count, so with `HALO_EP_CAPACITY_DEDUP` on (the default) the
first MoE layer all-reduces the capacity and the rest reuse it, saving N−1 collectives and their `.item()` syncs
per forward. A forward pre-hook opens each forward's scope (`capacity_scope`, a `CapacityScope` in
`halo/distributed/expert_parallel/deepep/capacity.py`), so the first-layer miss lands on every rank together. The
hook is installed on the model EP patches, or the stage PP builds, and on the trainer's top-level model.

The first hooked forward that runs inside another shares that one's scope, so the generation advances once per
forward whether the wrapper calls the patched model as a module (`PeftModel`, `UlyssesModel`) or through
`.forward()`, which runs none of its hooks. A second pass through the patched model in one forward opens its own
scope. A paired forward hook marks where a hooked forward ends, even when it raises an `Exception`. A
gradient-checkpointing recompute reruns only the layers, outside every hooked forward. If you enter the backbone
directly, open your own scope with `bump_forward_generation()`, as the chunked log-prob path does when it peels the
hidden-state backbone off the wrapper.

A layer that dispatches more tokens than the cached capacity raises, so the wire buffer is never under-sized.
This happens when a model's later MoE layers dispatch more tokens than its first (no family in the roster does
this), or when the forward pass never opened its own scope. Because the check is rank-local, the rank that ran
out of capacity raises while its peers wait in the dispatch for `HALO_DEEPEP_GPU_TIMEOUT_SECONDS`. Set
`HALO_EP_CAPACITY_DEDUP=0` to size every layer with its own all-reduce.

Every EP layer that dispatches the same shape on the same group shares one arena, on both backends. Under
`HALO_EP_CAPACITY_DEDUP=0`, each layer keeps its own elastic arena. `_ElasticArena` is keyed on group, padded hidden,
top-k, QP count and deterministic mode, and `_LegacyArena` is keyed on group and buffer bytes. Sharing is safe because a
dispatch copies its results into allocator-owned tensors and the handle carries the routing layout rather than buffer
state, so a later layer does not disturb an earlier layer's pending backward (bit-exact against per-layer arenas, see
`tests/gpu/parallelism/ep/test_ep_shared_arena.py`). Without sharing, V1's buffer alone is about 100 MiB per layer at
`hidden=4096`/`ep4` regardless of token count, which is 5.9 GiB across 60 layers.

The elastic arena grows with `ep_size`, because it is a receive-side region sized for every peer sending
its whole batch.

```text
bytes ≈ ep_size × tokens_per_rank × (2·hidden + 4·top_k)
```

At `hidden=4096`, `top_k=10` and 8192 tokens per rank the arena is 0.51 GiB at `ep8` and 4.06 GiB at `ep64`,
and on B300 each doubling of `ep_size` grew it exactly 2.0×. The formula holds within one NVLink domain. DeepEP
sizes the arena from `num_scaleout_ranks × num_scaleup_ranks`, so widening a group by adding nodes grows only the
scale-out factor, and the arena grows sub-linearly. Treat the formula as an upper bound cross-node and as the
actual size for a single-domain group (an NVL72 `ep64` is single-domain;
[Large-scale scenarios](../parallelism/large-scale-scenarios.md#per-rank-memory-model)).

The capacity latches to the largest count any rank in the group has presented, so the first oversized batch, or a
larger `per_device_eval_batch_size` at the first eval, raises it for the rest of the run. A grow retires the previous
arena rather than freeing it, since an in-flight microbatch's backward may still reference it. The trainer frees the
retired arenas once the optimizer step's last backward is done, on every rank in the group. Within the step that
grew, the group holds the sum of the capacities it grew through (about 4 GiB per generation at `ep64` with 8k tokens
per rank). From the next step it holds only the live arena.

A build or grow sizes the arena to the tokens per rank that the forward needs, times 1.5 (`ARENA_HEADROOM`, a
constant so that every rank sizes the same), rounded up to 256. If the group spans NVLink domains, the arena is
capped at the largest aligned capacity that the Gin ceiling allows. A group within one domain has no ceiling. A
rising high-water mark therefore rebuilds the arena a few times per run, and an arena already at the Gin ceiling
takes no headroom. The capacity dedup still caches the exact need, and the legacy arena is never grown.

Each growth still rebuilds the arena, so either pack the corpus or let the first forward present the run's maximum
tokens per rank. The `DeepEP arena grew …` line, once per EP group, reports the old and new capacity of each
growth. `tests/gpu/profiling/bench_ep_arena_headroom.py` times dispatch and combine at an exact and a headroomed
capacity. Packed batches above batch 1 flatten to a row of variable width, so a later step can still set a new
high-water mark, bounded by `per_device_train_batch_size × max_length`.

**Freeing a buffer is a collective**, so it never happens from a Python finalizer. If a rank enters the
NVLink barrier alone on its garbage collector's schedule, it waits out the whole
`HALO_DEEPEP_GPU_TIMEOUT_SECONDS` and aborts with `cudaErrorLaunchFailure`. Dropping a dispatcher only
relinquishes its claim. `destroy_all_dispatchers()` (`halo/distributed/expert_parallel/deepep/dispatcher.py`)
barriers, drops every live claim and frees every buffer in build order, claimed or not. Every other free
happens only once no rank of the buffer's group claims it: the `free_unclaimed_ep_buffers()` sweep, a layer's
`destroy()` under `cleanup_ep`, and a top-k or determinism change moving a layer to a new buffer
(`tests/cpu/parallelism/test_ep_buffer_teardown_order.py`,
`tests/gpu/parallelism/ep/test_ep_buffer_gc_safety.py`). `destroy_all_dispatchers()` must run before
`dist.destroy_process_group()`, because Gin frees the symmetric heap through the group communicator and the
reverse order raises `cudaErrorIllegalAddress`.

## Reliable EP group shapes

Single-domain multi-group pure EP with `ep_size > 2` (`ep4` on one 8-GPU domain) is refused at config
time.
[Expert Parallelism → Single-domain multi-group EP](../parallelism/expert-parallelism.md#single-domain-multi-group-ep-races-and-hangs)
covers the race, both transports' failures and the safe shapes.

## Transport backend

`ep_buffer_backend` selects the EP all-to-all transport and is fixed for a run. The dispatcher hides
the choice behind one interface (`DeepEPBackend`, built by `build_ep_backend` in
`halo/distributed/expert_parallel/deepep/backends.py`).

| `ep_buffer_backend` | Buffer | Transport | Dispatch limit | Cross-node |
|---|---|---|---|---|
| `elastic` (= `auto`, default) | `deep_ep.ElasticBuffer` (V2) | NCCL Gin across domains; NVLink within one | intranode: no ceiling; cross-node Gin: [~8k tok/rank](#expert-parallelism-over-aws-efa) | **Yes** (AWS EFA) |
| `legacy` | `deep_ep.Buffer` (V1) | CUDA IPC P2P over NVLink | fixed-size chunked pipeline sized by hidden, streams any length | **No** (rejected at config time) |

The two are numerically identical: bit-identical loss and matching expert and router gradients on gpt-oss-20b
`ep2`. Legacy runs 9,826 tok/s/GPU against elastic's 11,896 at `ep8` (gpt-oss-20b, seq 4096, batch 1, GC on, 8×
B300, [1.2.0](../optimization/throughput-benchmarks.md#120-against-110)).
`tests/gpu/profiling/bench_ep_buffer_backends.py` A/Bs the two.

Use `legacy` for long-context `ep8` within a node. Elastic `ep8` on gpt-oss-20b fails at step 1 at 64k tokens per rank
or more at batch 1, because its combine barrier and FSDP2's reduce-scatter race into a deadlock. Legacy's CUDA-IPC
buffer has no such barrier and trains `ep8` at 64k. EP+CP is the other long-context `ep8` path. Elastic `ep8` ran
Qwen3.6-35B at `max_length` 65,536, about 63,200 tokens per rank, with no fault over its 8 steps, at
[8,113 tok/s/GPU](../optimization/throughput-benchmarks.md#recipes-and-real-text). That row sits just under the
threshold, so it says nothing about elastic past about 64k tokens per rank.

`legacy` is intranode-only. `ParallelismConfig` rejects it for an EP group spanning NVLink domains, for
a dispatch group wider than 8 or than `gpus_per_node`, and for a width outside DeepEP V1's tuned rank
table (`DEEPEP_V1_CONFIG_RANKS`). The dispatcher re-applies the same rules for a hand-built `EPConfig`.
The `gpus_per_node` bound refuses a node-local group that spans OS nodes (an NVL72 `ep8` over 4-GPU
trays), because the V1 buffer is built with `num_rdma_bytes=0`.

Under `full_determinism` the `elastic` buffer is built with
`deterministic=True`; a cross-domain group (hybrid kernels, no deterministic mode) is refused
([Expert Parallelism → Determinism](../parallelism/expert-parallelism.md#determinism)).

## SM control

`ElasticBuffer` derives the SM count from the MoE shape
(`get_theoretical_num_sms(num_experts, num_topk)`). On an inter-node Blackwell topology this can divide
by zero, in which case the dispatcher warns and uses 24. Set `HALO_DEEPEP_NUM_SMS=<n>` to pin it and
A/B the split between communication and compute. Sweep it per shape.

The pin applies to both backends. Elastic passes it per call, and legacy applies it through `Buffer.set_num_sms`
before V1 reads its per-rank `Config` tables. V1 splits SMs into send/recv channel pairs, so an odd pin is
rejected at buffer creation. `HALO_DEEPEP_NUM_QPS` is elastic-only, and legacy warns on it. The QP count is
allocated on the buffer and passed to every dispatch and combine, because dispatch asserts
`num_qps <= num_allocated_qps` (17 automatic, 65/129 in hybrid mode) and a combine inherits only `num_sms` from
the handle.

## Dispatch cost

The dispatch computes the routing layout and exchanges per-expert receive counts across the group. The combine reuses
that layout via the `handle`. With the counts exchanged, the local GEMM processes only the real tokens instead of a
capacity-padded buffer. Within one NVLink domain and with uniform token ids, the dispatch is 9–13% of the EP phases (8×
B300, forward and recompute), and at `ep8` the combine's larger share is mostly waiting for the busiest rank
([measured split](../optimization/throughput-benchmarks.md#where-the-ep-steps-time-goes)).

`HALO_EP_SHARED_OVERLAP=1` overlaps part of the dispatch with the shared-expert MLP. It improved throughput by 2.1–2.5%
on Qwen3.5-35B-A3B and Qwen3.6-35B-A3B `ep8` at 16k, with a small reduction-order shift in the gradients, and reduced
it by 4.6% on Qwen3.5-122B-A10B `ep8` with activation offload at 64k. `HALO_DEEPEP_NUM_SMS` tunes the split.

## Dispatch token ceiling

A dispatch within one NVLink domain has no token ceiling, because `ElasticBuffer` addresses its wire buffer with 64-bit
offsets and the legacy buffer streams any length through a fixed-size chunked pipeline. The only ceiling is
cross-node Gin at about 8k tokens per rank ([EFA](#expert-parallelism-over-aws-efa)). A long single-domain
sequence is bounded by memory and, for elastic `ep8`, by the combine-barrier deadlock under
[Transport backend](#transport-backend).

The Gin ceiling is also applied before any weight is read. `reject_unsupported_model` sizes the run's declared
budget through the dispatcher's own capacity alignment and refuses one over the ceiling, naming the budget, the
capacity and the EP group. The budget is `per_device_train_batch_size` × the row length, doubled for the trainers
that forward chosen and rejected together. The row length is `max_length`, or, where that is unbounded,
`max_prompt_length + max_completion_length` if the config bounds both, else the model's context window. The
dispatcher's check remains as the backstop for the batch in hand.

Online GRPO takes `max_prompt_length` (a script argument) plus `max_completion_length`, while async GRPO takes
`max_train_row_tokens` alone, because the turn and episode budgets bound what is sampled, not the tool and
observation tokens a multi-turn row carries. Both also size `per_device_eval_batch_size` rows when an evaluation
runs.

With a non-zero `sdpg_beta_base`, SDPG's teacher forwards prompt, hint and completion, so SDPG adds to that row the
byte length of its hint template's literal text, which bounds the text's tokens. The answer a template names is not
counted, since it has no config bound. A row with no such bound is judged against the context window only on a group
spanning NVLink domains. So a cross-node EP run needs `max_prompt_length` or `max_train_row_tokens` at or under 8,192
tokens per row, while a node-local run with no bound declares nothing. `packed_microbatch_tokens` (either trainer) is
a per-rank budget checked the same way at construction, and its planner caps every bin at the same Gin ceiling. The
NVLink domain decides whether the Gin ceiling applies, so a rack-wide NVL72 group is not bound by it.

There is no lower "symmetric-window" ceiling. Long-context `ep8` depends on the int64 program offset in the
fused GptOss SwiGLU kernel (`halo/kernels/fused_glu.py`). If a skewed router puts more than 745k tokens on one
rank (gpt-oss-20b `ep8` at 64k), the grouped activation goes past `2³¹` elements, where an int32 offset faults.
The fault shows up on the peer ranks at DeepEP's `symmetric.hpp:136` (`CUDA 700` / async `719`), which looks
like a transport limit. On a long sequence, it is the activation kernel or an OOM, not the all-to-all.

## How Halo drives DeepEP

Halo drives `DeepEPDispatcher` (`halo/distributed/expert_parallel/deepep/dispatcher.py`), not the raw buffer. The
dispatcher claims a shared buffer through its backend, which picks the Gin or non-Gin path from the topology and
sizes the buffer lazily. `dispatch` and `combine` are autograd-aware: the dispatch backward is a combine, and the
combine backward is a dispatch that reuses the cached layout through the `handle`. Under gradient checkpointing, the
recompute replays the original pass's cached results, since a second dispatch would invalidate the handle the
original backward holds. Replaying needs no extra all-to-all, but it holds more memory. Each MoE layer keeps its
received tokens, their top-k ids and weights, and its combined output from the forward until its backward, which is
several times the GC activation term
([sized per rank](../parallelism/large-scale-scenarios.md#per-rank-memory-model)).

```python
# Inside an EP MoE layer (EPMoELayerBase._dispatch_compute_combine); owner= keys the checkpoint-replay cache.
recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = self.dispatcher.dispatch(
    flat, experts, weights, owner=self
)
output = self._compute_experts(recv_x, recv_topk_idx, recv_topk_weights, input_dtype, recv_counts=recv_counts)
combined = self.dispatcher.combine(output, recv_topk_weights, handle, owner=self)
```

At `ep_size > 1`, the expert compute does not read anything back from the device to size its indices. The
dispatch already blocks the host until the receive counts arrive (`do_cpu_sync`, DeepEP's default), and both
backends pass them along as `recv_counts`, the (token, expert) slots each local expert received. V2 reads
them from `EPHandle.num_recv_tokens_per_expert_list` and V1 from its fourth dispatch output. The GC replay
caches them with the dispatch. On the grouped path, their sum sizes the routing sort's outputs, and its
counting sort takes the group offsets from its own histogram, so no count is copied to the device
([Grouped GEMM](../optimization/grouped-gemm.md)). The per-expert loop (`use_grouped_gemm: false`) selects
each local expert's slots with a `nonzero_static` of that expert's count.

A count that disagrees with the received ids trips a device-side assert (`torch._assert_async`) before any slot is
placed. The grouped path checks the sum, and the loop checks each count. On CUDA this surfaces as a
`device-side assert triggered` at the rank's next synchronizing call, and its peers then wait out DeepEP's timeout.
Besides each dispatch's own wait, the EP layer code reads back only the first MoE layer's capacity all-reduce
(`cap.item()`, once per forward, or per layer under `HALO_EP_CAPACITY_DEDUP=0`) and, at `ep_size == 1` (`ep1`, pure
ETP), where no dispatch counts exist, the loop's `torch.where` per local expert.

### Hidden padding (`hidden % 256`)

The TMA-vectorized combine kernel in V2 requires `hidden % 256 == 0`, so the elastic backend zero-pads the feature
dimension to the next multiple of 256 on the wire (from 2880 to 3072 on GPT-OSS) and slices the result back as a
row-strided view before it re-enters autograd. The padding is symmetric in forward and backward, so gradients are
exact and the MoE layer sees the real hidden. The view keeps its padded buffer alive, so the GC replay cache pins
received tensors at the padded width, costing `padded/hidden − 1` more memory. That is about 6.7% on GPT-OSS, or
about 0.5 GiB more peak on gpt-oss-20b `ep8`, and more on Gemma 4, which is padded from 2816 to 3072. The transport
also carries the same extra bandwidth. Conforming models (Qwen3 MoE) and the legacy backend need no padding.

## Expert parallelism over AWS EFA

Inter-node EP runs the Gin backend over RDMA, and DeepEP asserts `props.ginType != NCCL_GIN_TYPE_NONE`
at the first dispatch. NCCL gets Gin from a plugin, a `libnccl-gin.so` that exports
`ncclGinPlugin_v<N>` (the image builds `v13`). On Mellanox IB, Gin can be device-initiated (IBGDA).
AWS EFA has no IBGDA, so it uses host-driven **proxy Gin** (`NCCL_GIN_TYPE=2`), which copies
completions to GPU memory through GDRCopy.

| Need | Provided by | Detail |
|------|-------------|--------|
| GIN plugin | **image** | `docker/efa/install_efa_userspace.sh` builds a GIN-capable `aws-ofi-nccl` (exports `ncclGinPlugin_v13`) into every image and exposes it as `libnccl-gin.so`; the NGC-bundled 1.17.3 exports no `ncclGin` |
| GDRCopy ≥ 2.5 | **image + host** | `libgdrapi` is in the training images; the `gdrdrv` kernel module and `/dev/gdrdrv` come from the host. Pass `--device /dev/gdrdrv` |
| Launch env | **per job** | `NCCL_GIN_TYPE=2` on top of the EFA env ([Multi-Node → RDMA fabrics](../parallelism/multi-node.md#rdma-fabrics)) |

Without these, NCCL reports `globalGinSupport 0` / `GIN/Plugin: Failed to initialize any GIN plugin`
and DeepEP aborts with `NCCL GIN is unavailable`; `Failed to initialize GDRCopy` means the host lacks
`/dev/gdrdrv`.

Cross-node EP over EFA is latency-bound, not bandwidth-bound. The dispatch exchanges layouts through a CPU proxy,
so it pays proxy-Gin per-operation latency, and the cost grows with the number of cross-node operations. On two
8-GPU B300 nodes, an NCCL all-to-all gets about 173 GB/s of NCCL bus bandwidth, but a measured per-step dispatch
takes about 100× what that bandwidth predicts. In practice:

- **Fewer cross-node partners per rank is faster.** On 2-node 8× B300 EFA, gpt-oss-20b at `ep2`
  global (1 cross-node partner, 16 experts/GPU) ran about 2.4× the throughput of `ep16` (8 partners), at a
  batch shape the run did not record. `gptoss-20b-multinode-ep.yaml` at `ep16` (one 8,192-token row
  per rank, `gradient_accumulation_steps: 4`, loop path, `aux_loss`, no gradient checkpointing) runs
  3,636 tok/s/GPU at 8.97 s/step and a 55.4 GiB rank-0 allocated peak. The PP recipe's 15,715 is not
  comparable, because its dispatch stays on NVLink, with grouped GEMM and `bias_update`. The same arm at `ep16` with
  those two settings runs [4,115](../parallelism/pipeline-parallelism.md#measured-throughput). Combine `ep2` with
  `expert_tp_size` to shard those experts back down
  ([Expert Tensor Parallelism](../parallelism/expert-tensor-parallelism.md#process-groups-epetp-combo));
  the ETP partners share one batch, so tok/s/GPU falls as the ETP width grows.
- **At most about 8k tokens per rank per dispatch.** Above this limit, a proxy-Gin dispatch hangs rather
  than raising. On 2× 8× B300, 8,192 tokens/rank trains while 16,384 hangs, at `ep8` and `ep16`,
  `num_sms` 24 and 48. The receive counts never arrive, so the run dies in DeepEP's CPU wait
  (`Dispatch CPU wait ... received count 0`) or a GPU spin-wait (Xid 109 `CTX SWITCH TIMEOUT`, cascading
  into Xid 43 and an async `unspecified launch failure`). The dispatcher refuses a larger cross-node
  dispatch at buffer sizing (`HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK`, default 8192, `0` disables).
- **The latency sits in EFA's proxy path.** On Mellanox IB, Gin can run device-initiated (IBGDA), with
  no CPU proxy. On a rack-wide NVLink domain (GB200/GB300 NVL72), cross-node EP uses NVLink, so the
  Gin ceiling does not apply.

Reserve cross-node EP for a MoE too large for one node. The same recipe at `ep8` on one 8× B300 host, on
the same loop path and tokens per step (under `bias_update`), runs 14,402 tok/s/GPU against that 3,636.

## Troubleshooting

**Build: "ninja is required" / "gcc: No such file" / "Failed to preprocess host compiler properties."**
nvcc needs ninja and the host compiler on `PATH`; use the full `PATH` export above.

### Runtime errors

| Error | Cause → fix |
|---|---|
| `undefined symbol: _ZN5torch9TypeErrorC1EPKcz` | The `.so` was built against another PyTorch → rebuild from source |
| `NVSHMEM_DIR is not specified` | The cu13 NVSHMEM wheel is missing → `pip install nvidia-nvshmem-cu13` (torch 2.11+cu130 normally brings it) or set `NVSHMEM_DIR`; never add `nvidia-nvshmem-cu12` |
| `No device id is provided via init_process_group` | A warning; the launcher binds the device with `device_id=`, so it does not appear in normal runs |
| `DeepEP timeout check failed` → `CUDA error: unspecified launch failure` (~step 2) | Sustained severe host contention tripping the 100 s barrier → do not run EP training beside heavy CPU/IO load (a large build) on the same node |
| Memory allocation failures | The grow-only arena ([Buffer sizing](#buffer-sizing)) → fewer tokens per rank (batch, `max_length`) or a larger `ep_size`. Fragmentation OOMs on variable-shape packed runs respond to `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which costs throughput under EP: set it only to fit; the EP examples leave it off ([measured](../optimization/throughput-benchmarks.md#allocator-expandable-segments)) |
| `DeepEP receive counts disagree with the received expert ids` in a `device-side assert triggered` on one rank, its peers then timing out in DeepEP's barrier | The receive counts the dispatch returned do not match the expert ids it delivered ([How Halo drives DeepEP](#how-halo-drives-deepep)) → check that `deep_ep` is the image's build at `af9a040` ([Build from source](#build-from-source)); on that build, report it with the EP shape (`ep_size`, `ep_buffer_backend`) |
| `CUDA error: an illegal memory access` (Xid 31) at a large `num_max_tokens_per_rank` | An oversized dispatch faulting in the kernel on-stream; the DeepEP wire offsets are 64-bit, so check the activation kernels and memory first ([Dispatch token ceiling](#dispatch-token-ceiling)) → `per_device_train_batch_size: 1` for long trajectories, or shorten them |

Under EP+ETP, the EP group is split into `expert_tp_size` dispatch groups that are coupled by the
strided expert-TP all-reduce. This all-reduce must happen in token space (`SumGradAcrossGroup` before
dispatch and `SumAcrossGroup` after combine). An all-reduce across groups between dispatch and combine
will deadlock the coupled groups under FSDP2's multi-stream execution
([Expert-Tensor Parallelism](../parallelism/expert-tensor-parallelism.md)).
