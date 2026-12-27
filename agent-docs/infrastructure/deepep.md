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

V2 uses `deep_ep.ElasticBuffer` for EP. It uses the **NCCL Gin** backend, which is GPU-Initiated
Networking over RDMA, across NVLink domains, and within one domain it uses a non-Gin NVLink path.
You can still use the legacy `deep_ep.Buffer`, which does CUDA IPC over NVLink, for intranode EP
([Transport backend](#transport-backend)).

## Prerequisites

- NVLink within a node, on Blackwell (B200/B300) or Hopper (H100/H200).
- RDMA for an EP group spanning NVLink domains (`EPConfig.spans_domains`), i.e. when it spans more
  than one domain and `node_local=False`. An intranode group uses the non-Gin path, so it does not
  need RDMA.
- Python 3.12, PyTorch 2.11 (`torch>=2.11.0,<2.12.0`), CUDA 12.3+ (the image uses 13.2), and ninja,
  which nvcc needs for device linking under `-rdc=true`.
- **NCCL 2.30.4+**, the minimum version for Gin. Even though torch 2.11+cu130 declares
  `nvidia-nccl-cu13==2.28.9`, `uv.lock` overrides it and pins an exact version of NCCL that every
  image uses.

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

**NVSHMEM** is needed for DeepEP to link its device code, and for the legacy buffer. The V2 internode
path uses Gin instead. With PyTorch 2.11+cu130, you get NVSHMEM as `nvidia-nvshmem-cu13`. **Do not**
install `nvidia-nvshmem-cu12` on top of it, because it overwrites the cu13 headers and breaks device
linking against CUDA 13's `nvshmem_device.a`.

If you upgrade PyTorch, the compiled `deep_ep/_C*.so` is ABI-incompatible with the new version, which
gives undefined-symbol errors. Clean `build/`, `*.egg-info`, `deep_ep/_C*.so` and any
`site-packages/deep_ep*`, then rebuild with the same exports.

## Environment variables

The knobs for DeepEP are cataloged in
[Environment variables](../reference/configuration-reference.md#environment-variables), along with their
defaults. They are `EP_DISABLE_GIN`, `EP_SUPPRESS_NCCL_CHECK`, `CUDA_DEVICE_MAX_CONNECTIONS`,
`HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK`, `HALO_DEEPEP_NUM_SMS`, `HALO_DEEPEP_NUM_QPS`,
`HALO_DEEPEP_GPU_TIMEOUT_SECONDS`, `HALO_EP_SHARED_OVERLAP` and `HALO_EP_CAPACITY_DEDUP`.

`CUDA_DEVICE_MAX_CONNECTIONS=1` is an image `ENV` that makes all device work go through a single hardware
queue. The EP suites are validated with it, and the trainer warns at startup if it is anything else. No
supported shape is known to require it. On 8 GPUs, `ep_size=2` (four 2-rank dispatch groups) and `ep4+etp2`
(two 4-rank groups) each train 120 steps cleanly at `8` too, on gpt-oss-20b at sequence length 4096
(Halo 1.1.0). The setting also doesn't cost any throughput. Relative to `8`, `ep_size=8` is +1.5% and
`ep_size=2` is +0.2% (8× B300, gpt-oss-20b, sequence length 4096, batch 1, GC on, Halo 1.1.0). The driver
latches the value at `cuInit`, so a launch that doesn't go through the image has to export it before the
process starts. It does not make the racy single-domain multi-group shape safe
([EP grouping](#reliable-ep-group-shapes)).

A setting that differs from rank to rank does not show up as a slow run. It causes the job to hang, or the
ranks to silently drift apart. These must be the same on all the ranks of the job:

- `HALO_EP_CAPACITY_DEDUP` changes the number of collectives that a rank runs.
- `HALO_GRAD_BUCKET_MB` controls the chunk boundaries of the bucketed gradient reductions (EP, TP and QLoRA
  alike).
- `HALO_CHECKPOINT_WRITE_THREADS` and `HALO_CHECKPOINT_WRITERS_PER_NODE`. The former controls whether a rank
  refuses a save that its peers have entered (if negative, every rank raises once they agree). The latter
  controls which ranks keep which chunks of a gathered save.
- `DIST_NCCL_TIMEOUT_MINUTES` and `DIST_STORE_TIMEOUT_HOURS` control which rank is the first to give up on a
  join. The rest then die on the next collective and blame it. `DIST_FS_PROBE_TIMEOUT_SECONDS` controls how
  long each rank waits for the filesystem probe's file.
- `FLASH_ATTENTION_DETERMINISTIC` is the determinism switch in transformers. It determines which attention
  backend is used for a head_dim-256 model, FA4 or its fallback
  ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)). `HALO_FLEX_SLIDING`
  determines the backend for an SDPA run, and `HALO_FP32_MATMUL_PRECISION` determines whether the fp32 matmuls
  on a rank are rounded through TF32.
- `HALO_WEIGHT_SYNC_GATHER_AHEAD` controls the order in which a push issues its expert gathers, and
  `HALO_WEIGHT_SYNC_PARITY_PROBE` controls whether a rank runs the first push's probe forward.
- The wire parameters that are shared between both ends of the all-to-all, which are
  `HALO_DEEPEP_GPU_TIMEOUT_SECONDS`, `HALO_DEEPEP_NUM_SMS`, `HALO_DEEPEP_NUM_QPS`,
  `HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK` and `EP_DISABLE_GIN`.

`agree_rank_uniform_env` (`halo/distributed/rank_uniform_env.py`) gathers the values after the device is
bound and before the weights load, and `load_distributed_model` repeats it as a latched backstop. If
they differ, it raises `Rank-uniform toolkit environment differs across ranks` with rank 0's values.

It compares the resolved settings, so leaving a knob unset and exporting it at its default are the same
thing. DeepEP reads `EP_DISABLE_GIN` as a raw string, so that one is compared as a raw string too, with
a blank export counting as unset. `FLASH_ATTENTION_DETERMINISTIC` is compared by transformers' own rule,
under which only `1` turns it on.

The NCCL watchdog (`DIST_NCCL_TIMEOUT_MINUTES`) covers every group the EP config creates. It does not cover
the dispatch/combine barrier, which is a spin-wait on the GPU with its own budget,
`HALO_DEEPEP_GPU_TIMEOUT_SECONDS`. The default of 100 tolerates transient host stalls. It also gives an FA4
kernel that failed to warm up at load time enough time to compile when it is first used.

That budget is a limit on the skew between ranks. It runs from the moment a rank enters the barrier, so a gap
between steps does not count toward it. A single-writer checkpoint can exceed it at scale, so every save path
and the teardown first fence on a host-side collective, under the much larger watchdog. Only raise the budget
for a phase where the skew is expected and outlasts it, because a larger budget also means that a real hang
surfaces later.

## Buffer sizing

`ElasticBuffer` is sized from the global max of the per-rank token count, so the dispatcher has to all-reduce
that number before it can build or grow the buffer. The buffer only grows, and its capacity is rounded up to a
multiple of 256 tokens.

All MoE layers in a forward pass have the same token count, so with `HALO_EP_CAPACITY_DEDUP` on (the default)
the first MoE layer in a forward all-reduces the capacity and the rest reuse it, saving N−1 collectives and
their `.item()` syncs per forward. A pre-hook on the forward opens each forward's scope (`capacity_scope`, a
`CapacityScope` in `halo/distributed/expert_parallel/deepep/capacity.py`), so the first-layer miss happens on
all ranks at the same time. This hook is installed on the model EP patches, or the stage PP builds, and on the
trainer's top-level model.

The generation advances once per forward, no matter whether the wrapper calls the patched model as a module
(`PeftModel`, `UlyssesModel`) or through `.forward()`, which runs none of its hooks. This is because the first
hooked forward that runs inside another one shares that one's scope. If the patched model is called a second
time within one forward, that pass opens its own scope. A paired forward hook marks the end of a hooked
forward, even when the forward raises an `Exception`. A gradient-checkpointing recompute reruns only the
layers and is outside every hooked forward.

If you call the backbone directly, you need to open a scope yourself with `bump_forward_generation()`. The
chunked log-prob path does this when it peels the hidden-state backbone off the wrapper.

The wire buffer is never under-sized, because a layer that would dispatch more tokens than the cached capacity
raises an error. This happens if a model has later MoE layers that dispatch more tokens than its first MoE
layer, although none of the families in the roster do this. It also happens if the forward pass never opened
its own scope.

The check is done locally on each rank. If one rank runs out of capacity, it raises an error while the other
ranks wait in the dispatch for `HALO_DEEPEP_GPU_TIMEOUT_SECONDS`. To get past this, set
`HALO_EP_CAPACITY_DEDUP=0`, which sizes every layer with its own all-reduce.

All EP layers that dispatch the same shape on the same group share one arena, on both backends. With
`HALO_EP_CAPACITY_DEDUP=0`, each layer keeps its own elastic arena.

The key for `_ElasticArena` is group, padded hidden, top-k, QP count and deterministic mode. The key for
`_LegacyArena` is group and buffer bytes.

Sharing is safe because a dispatch copies its results into tensors owned by the allocator, and the handle
contains the routing layout, but not the buffer state. Running a layer that is later in the forward pass
therefore does not disturb the pending backward pass of a layer that is earlier in the forward pass.

Sharing is bit-exact against per-layer arenas (see `tests/gpu/parallelism/ep/test_ep_shared_arena.py`).

Without sharing, the V1 buffer alone is about 100 MiB per layer at `hidden=4096`/`ep4`, regardless of the
number of tokens. Across 60 layers, that is 5.9 GiB.

The elastic arena grows with `ep_size` because it is a receive-side region sized for every peer sending
its whole batch.

```text
bytes ≈ ep_size × tokens_per_rank × (2·hidden + 4·top_k)
```

At `hidden=4096`, `top_k=10` and 8192 tokens per rank, the arena is 0.51 GiB at `ep8` and 4.06 GiB at `ep64`.
On B300, it grew exactly 2.0× with each doubling of `ep_size`. The formula holds within a single NVLink
domain.

DeepEP sizes the arena from `num_scaleout_ranks × num_scaleup_ranks`. If you widen a group by adding nodes,
you are only increasing the scale-out factor, so the arena grows sub-linearly. Treat the formula as an upper
bound for cross-node groups, and as the actual size for single-domain groups (an NVL72 `ep64` group is
single-domain, see [Large-scale scenarios](../parallelism/large-scale-scenarios.md#per-rank-memory-model)).

The capacity is latched to the highest count any rank in the group has presented, so the first batch that is
too big, or a larger `per_device_eval_batch_size` at the first eval, raises it for the rest of the run. A grow
retires the old arena and does not free it, because a microbatch that is still in flight may have a backward
that references it. The trainer frees the retired arenas once the last backward of the optimizer step is done,
on all ranks in the group. During the step that grew, the group holds the sum of the capacities it grew
through (about 4 GiB per generation at `ep64` with 8k tokens per rank). From the next step onward, it holds
only the live arena.

When it is built or grown, the arena is sized to the number of tokens per rank the forward needs, times 1.5
(`ARENA_HEADROOM`, a constant so that every rank sizes the same), and rounded up to the nearest multiple
of 256. If the group spans NVLink domains, the arena is also capped at the largest aligned capacity that fits
in the Gin ceiling. A group within one domain has no ceiling.

With this headroom, a rising high-water mark causes the arena to be rebuilt a few times per run, and an arena
that is already at the Gin ceiling does not get any headroom. The capacity dedup still caches the exact need,
and the legacy arena is never grown.

Each growth rebuilds the arena, so either pack the corpus or make the first forward present the run's maximum
number of tokens per rank. Each growth also logs a line, `DeepEP arena grew …`, once per EP group, with the
old and new capacity. `tests/gpu/profiling/bench_ep_arena_headroom.py` can be used to time dispatch and
combine operations at an exact and a headroomed capacity.

Packed batches above batch size 1 are flattened into a single row of variable width. That means a later step
can still result in a new high-water mark, bounded by `per_device_train_batch_size × max_length`.

**Freeing a buffer is a collective**, so it is never done from a Python finalizer. If a rank enters the NVLink
barrier alone, on its garbage collector's schedule, it waits for the full `HALO_DEEPEP_GPU_TIMEOUT_SECONDS`
and then aborts with `cudaErrorLaunchFailure`. Dropping a dispatcher does not free anything. It only
relinquishes the dispatcher's claim on the buffer. `destroy_all_dispatchers()`
(`halo/distributed/expert_parallel/deepep/dispatcher.py`) first enters a barrier, then drops all live claims,
and finally frees all buffers in the order they were built, whether or not they are claimed.

All other frees are only done once no rank of the buffer's group claims it. This happens in the
`free_unclaimed_ep_buffers()` sweep, in a layer's `destroy()` under `cleanup_ep`, and when a change to the
top-k or determinism setting causes a layer to move to a new buffer
(`tests/cpu/parallelism/test_ep_buffer_teardown_order.py`,
`tests/gpu/parallelism/ep/test_ep_buffer_gc_safety.py`).

`destroy_all_dispatchers()` must be called before `dist.destroy_process_group()`. Gin frees the symmetric heap
using the group communicator, so the reverse order raises `cudaErrorIllegalAddress`.

## Reliable EP group shapes

Single-domain multi-group pure EP with `ep_size > 2`, such as `ep4` on one 8-GPU domain, is refused at config time. See [Expert Parallelism → Single-domain multi-group EP](../parallelism/expert-parallelism.md#single-domain-multi-group-ep-races-and-hangs) for the race, the failures with both transports and the shapes that are safe.

## Transport backend

`ep_buffer_backend` chooses the EP all-to-all transport. It is fixed for the run, and the dispatcher
hides that choice behind a single interface, `DeepEPBackend`, which is built by `build_ep_backend`
in `halo/distributed/expert_parallel/deepep/backends.py`.

| `ep_buffer_backend` | Buffer | Transport | Dispatch limit | Cross-node |
|---|---|---|---|---|
| `elastic` (= `auto`, default) | `deep_ep.ElasticBuffer` (V2) | NCCL Gin across domains; NVLink within one | intranode: no ceiling; cross-node Gin: [~8k tok/rank](#expert-parallelism-over-aws-efa) | **Yes** (AWS EFA) |
| `legacy` | `deep_ep.Buffer` (V1) | CUDA IPC P2P over NVLink | fixed-size chunked pipeline sized by hidden, streams any length | **No** (rejected at config time) |

The two are numerically identical, with bit-identical loss and matching expert and router gradients on
gpt-oss-20b `ep2`. Legacy is slower: 9,826 tok/s/GPU against 11,896 for elastic, both at `ep8` (gpt-oss-20b,
seq 4096, batch 1, GC on, 8× B300, [1.2.0](../optimization/throughput-benchmarks.md#120-against-110)). You can
A/B them with `tests/gpu/profiling/bench_ep_buffer_backends.py`.

Use `legacy` to train long-context `ep8` within a node. Elastic `ep8` on gpt-oss-20b fails at step 1 with 64k
tokens per rank or more at batch 1, because its combine barrier and FSDP2's reduce-scatter race into a
deadlock. Legacy's CUDA-IPC buffer has no such barrier, so it trains `ep8` at 64k.

The other way to do long-context `ep8` is EP+CP. Elastic `ep8` ran Qwen3.6-35B at `max_length` 65,536, about
63,200 tokens per rank, with no fault over its 8 steps, at
[8,113 tok/s/GPU](../optimization/throughput-benchmarks.md#recipes-and-real-text). That row is just under the
threshold, so it does not say anything about elastic `ep8` past about 64k tokens per rank.

`legacy` is intranode-only. `ParallelismConfig` rejects it for an EP group that spans NVLink domains,
for a dispatch group wider than 8 or wider than `gpus_per_node`, and for a width that is not in DeepEP
V1's tuned rank table (`DEEPEP_V1_CONFIG_RANKS`). The dispatcher re-applies the same rules for a
hand-built `EPConfig`. The `gpus_per_node` bound refuses a node-local group that spans OS nodes, like
an NVL72 `ep8` over 4-GPU trays, because the V1 buffer is built with `num_rdma_bytes=0`.

Under `full_determinism`, the `elastic` buffer is built with `deterministic=True`. A cross-domain group
(hybrid kernels, no deterministic mode) is refused
([Expert Parallelism → Determinism](../parallelism/expert-parallelism.md#determinism)).

## SM control

`ElasticBuffer` computes the number of SMs from the MoE shape, via
`get_theoretical_num_sms(num_experts, num_topk)`. On an inter-node Blackwell topology this can divide by zero.
In that case the dispatcher warns and uses 24. You can set `HALO_DEEPEP_NUM_SMS=<n>` to pin the count and A/B
the split between communication and compute. Sweep it for each shape.

The pin applies to both backends. For elastic, it is passed to each call. For legacy, it is set via
`Buffer.set_num_sms` before V1 reads the per-rank `Config` tables. V1 divides the SMs into send/recv channel
pairs, so an odd pin is rejected at buffer creation. `HALO_DEEPEP_NUM_QPS` is only supported by elastic. If
you set it for legacy, you get a warning. The QP count is allocated on the buffer and passed to every dispatch
and combine, because dispatch asserts that `num_qps <= num_allocated_qps` (17 automatic, 65/129 in hybrid
mode), and combine inherits only `num_sms` from the handle.

## Dispatch cost

The dispatch does two things: it figures out the routing layout, and it exchanges the receive counts for each
expert across the group. The combine reuses this layout through the `handle`. With the counts exchanged, the
local GEMM only processes the actual tokens, instead of a capacity-padded buffer.

On 8× B300, within one NVLink domain, with uniform token ids, the dispatch is 9–13% of the EP phases (forward
and recompute). At `ep8` it is the combine that is larger, but most of it is waiting for the busiest rank
([measured split](../optimization/throughput-benchmarks.md#where-the-ep-steps-time-goes)).

`HALO_EP_SHARED_OVERLAP=1` overlaps part of the dispatch with the shared-expert MLP. This improved throughput
by 2.1–2.5% on Qwen3.5-35B-A3B and Qwen3.6-35B-A3B `ep8` at 16k, with a small reduction-order shift in the
gradients. It reduced throughput by 4.6% on Qwen3.5-122B-A10B `ep8` with activation offload at 64k.
`HALO_DEEPEP_NUM_SMS` can be used to tune the split.

## Dispatch token ceiling

The only token ceiling on a dispatch applies to cross-node Gin, where it is about 8k tokens per rank
([EFA](#expert-parallelism-over-aws-efa)). There is no ceiling inside a single NVLink domain, because
`ElasticBuffer` addresses its wire buffer with 64-bit offsets and the legacy buffer streams any length through
a fixed-size chunked pipeline. What limits a long single-domain sequence is memory and, for elastic `ep8`, the
combine-barrier deadlock under [Transport backend](#transport-backend).

Halo also enforces the Gin ceiling before any weight is read. `reject_unsupported_model` sizes the run's
declared budget through the dispatcher's own capacity alignment. If the budget is over the ceiling, it refuses
the run and names the budget, the capacity and the EP group.

The budget is `per_device_train_batch_size` times the row length, doubled for the trainers that forward chosen
and rejected together. The row length is `max_length`. If that is unbounded, it is
`max_prompt_length + max_completion_length` when the config bounds both, and the model's context window when
it doesn't. The dispatcher's own check stays in place as the backstop for the batch in hand.

Online GRPO takes `max_prompt_length` (a script argument) plus `max_completion_length`, while async GRPO only
takes `max_train_row_tokens`, because the turn and episode budgets bound what is sampled, but not the tool and
observation tokens in a multi-turn row. Both also size `per_device_eval_batch_size` rows when an evaluation
runs.

If `sdpg_beta_base` is non-zero, SDPG's teacher forwards the prompt, the hint and the completion. So SDPG adds
to that row the byte length of the literal text in its hint template, which bounds the tokens in that text.
The answer the template names is not counted, because it does not have a bound in the config.

A row with no such bound is only judged against the context window if the group spans NVLink domains.
Therefore, a cross-node EP run needs `max_prompt_length` or `max_train_row_tokens` to be at or below 8,192
tokens per row. A node-local run with no bound declares nothing.

`packed_microbatch_tokens` can be set on either trainer. It is a per-rank budget checked the same way at
construction time, and its planner caps every bin at the same Gin ceiling. The NVLink domain decides whether
the Gin ceiling applies, so a rack-wide NVL72 group is not subject to it.

There is no lower "symmetric-window" ceiling. If the router is so skewed that one rank gets more than 745k
tokens (gpt-oss-20b `ep8` at 64k), the grouped activation has more than `2³¹` elements, where an int32 offset
faults. Long-context `ep8` therefore depends on the int64 program offset in the fused GptOss SwiGLU kernel
(`halo/kernels/fused_glu.py`). You would see the fault on the peer ranks, at DeepEP's `symmetric.hpp:136`
(`CUDA 700` / async `719`), so it looks like a transport limit. On a long sequence, it is the activation
kernel or an OOM and not the all-to-all.

## How Halo drives DeepEP

Halo drives `DeepEPDispatcher` (`halo/distributed/expert_parallel/deepep/dispatcher.py`), not the raw buffer.
The dispatcher claims a shared buffer through its backend, which decides whether to use the Gin or non-Gin
path, based on the topology, and sizes the buffer lazily.

`dispatch` and `combine` are autograd-aware. The backward of a dispatch is a combine, and the backward of a
combine is a dispatch that reuses the cached layout through the `handle`.

Under gradient checkpointing, the recompute replays the results that the original pass cached. It can't
dispatch again, because that would invalidate the handle the original backward holds. This replay costs no
extra all-to-all, but it does use more memory.

Each MoE layer keeps its received tokens, their top-k ids and weights, and its combined output, from the
forward until its backward. That is several times the GC activation term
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
dispatch already blocks the host until the receive counts come back (`do_cpu_sync`, which is DeepEP's
default). Both backends pass them on as `recv_counts`, the (token, expert) slots each local expert received.
V2 gets them from `EPHandle.num_recv_tokens_per_expert_list`, V1 from the fourth output of its dispatch. The
GC replay caches them along with the dispatch.

For the grouped path, the sum of the counts is used to size the outputs of the routing sort, and its
counting sort gets the group offsets from its own histogram, so no count is copied to the device
([Grouped GEMM](../optimization/grouped-gemm.md)). For the per-expert loop (`use_grouped_gemm: false`), each
local expert's slots are selected with a `nonzero_static` of that expert's count.

If a count does not match the received ids, it trips a device-side assert (`torch._assert_async`) before any
slot is placed. The grouped path checks the sum of the counts, and the loop checks each one. On CUDA you see a
`device-side assert triggered` error at the next synchronizing call on that rank, and its peers then wait out
DeepEP's timeout.

Apart from waiting for each dispatch, the EP layer code only reads back the capacity all-reduce of the first
MoE layer (`cap.item()`, once per forward pass, or per layer with `HALO_EP_CAPACITY_DEDUP=0`) and, at
`ep_size == 1` (`ep1`, pure ETP), where there are no dispatch counts, the loop's `torch.where` per local
expert.

### Hidden padding (`hidden % 256`)

The TMA-vectorized combine kernel in V2 requires `hidden % 256 == 0`, so the elastic backend zero-pads the
feature dimension to the next multiple of 256 on the wire (from 2880 to 3072 in the case of GPT-OSS) and
slices the result back down as a row-strided view before it re-enters autograd.

The padding is symmetric in the forward and backward passes, so the gradients are exact. The MoE layer sees
the actual hidden dimension.

However, the view keeps the padded buffer alive, so the GC replay cache keeps the received tensors at the
padded width. This costs `padded/hidden − 1` extra memory (about 6.7% on GPT-OSS, or about 0.5 GiB extra peak
on gpt-oss-20b `ep8`, and more on Gemma 4, which is padded from 2816 to 3072). The transport also carries the
same extra bandwidth.

Models whose hidden dimension is already a multiple of 256 (Qwen3 MoE) and the legacy backend do not need any
padding.

## Expert parallelism over AWS EFA

Inter-node expert parallelism runs through the Gin backend, which uses RDMA. DeepEP asserts
`props.ginType != NCCL_GIN_TYPE_NONE` at the first dispatch.

NCCL gets access to Gin through a plugin, a `libnccl-gin.so` that exports `ncclGinPlugin_v<N>`. The
image builds `v13`. On Mellanox IB, Gin can be device-initiated (IBGDA). AWS EFA has no IBGDA, so it
uses host-driven **proxy Gin** (`NCCL_GIN_TYPE=2`), which copies completions to GPU memory through
GDRCopy.

| Need | Provided by | Detail |
|------|-------------|--------|
| GIN plugin | **image** | `docker/efa/install_efa_userspace.sh` builds a GIN-capable `aws-ofi-nccl` (exports `ncclGinPlugin_v13`) into every image and exposes it as `libnccl-gin.so`; the NGC-bundled 1.17.3 exports no `ncclGin` |
| GDRCopy ≥ 2.5 | **image + host** | `libgdrapi` is in the training images; the `gdrdrv` kernel module and `/dev/gdrdrv` come from the host. Pass `--device /dev/gdrdrv` |
| Launch env | **per job** | `NCCL_GIN_TYPE=2` on top of the EFA env ([Multi-Node → RDMA fabrics](../parallelism/multi-node.md#rdma-fabrics)) |

Without these, NCCL reports `globalGinSupport 0` / `GIN/Plugin: Failed to initialize any GIN plugin`,
and DeepEP aborts with `NCCL GIN is unavailable`. `Failed to initialize GDRCopy` means that the host
does not have `/dev/gdrdrv`.

Cross-node EP over EFA is latency-bound, not bandwidth-bound. On two 8-GPU B300 nodes, an all-to-all over NCCL
gets about 173 GB/s of NCCL bus bandwidth, but the dispatch has to pay the per-operation latency of proxy-Gin
because it crosses a CPU proxy to exchange the layouts. That cost increases with the number of cross-node
operations. The dispatch time measured per step is about 100× what that bandwidth predicts.

In practice:

- **Fewer cross-node partners per rank is faster.** On 2-node 8× B300 EFA, gpt-oss-20b at `ep2` global (1
  cross-node partner, 16 experts/GPU) got about 2.4× the throughput of `ep16` (8 partners). This run did not
  record its batch shape. `gptoss-20b-multinode-ep.yaml` at `ep16` gets 3,636 tok/s/GPU at 8.97 s/step, with a
  55.4 GiB rank-0 allocated peak (one 8,192-token row per rank, `gradient_accumulation_steps: 4`, loop path,
  `aux_loss`, no gradient checkpointing). The PP recipe's 15,715 is not comparable, because its dispatch stays
  on NVLink and it uses grouped GEMM and `bias_update`. The same arm at `ep16` with those two settings gets
  [4,115](../parallelism/pipeline-parallelism.md#measured-throughput). To shard the experts back down at
  `ep2`, you can combine it with `expert_tp_size`
  ([Expert Tensor Parallelism](../parallelism/expert-tensor-parallelism.md#process-groups-epetp-combo)). The
  ETP partners share the same batch, so tok/s/GPU goes down as the ETP width goes up.
- **At most about 8k tokens per rank per dispatch.** Above that, a proxy-Gin dispatch hangs instead of
  raising an error. On 2× 8× B300, 8,192 tokens/rank trains and 16,384 hangs, at `ep8` and `ep16`, both
  with `num_sms` 24 and 48. The receive counts never arrive, so the run will die either in DeepEP's CPU
  wait (`Dispatch CPU wait ... received count 0`) or in a GPU spin-wait (Xid 109 `CTX SWITCH TIMEOUT`,
  which cascades into Xid 43 and an async `unspecified launch failure`). The dispatcher refuses a larger
  cross-node dispatch when it sizes the buffer (`HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK`, default 8192, `0`
  disables the check).
- **The latency sits in EFA's proxy path.** With Mellanox IB, Gin can be device-initiated (IBGDA),
  without a CPU proxy. With a rack-wide NVLink domain (GB200/GB300 NVL72), cross-node EP uses NVLink, so
  the Gin ceiling doesn't apply.

Only use cross-node EP if your MoE doesn't fit on one node. The same recipe on the same loop path and
tokens per step (under `bias_update`) gets 14,402 tok/s/GPU at `ep8` on a single 8× B300 host, compared
to that 3,636.

## Troubleshooting

**Build: "ninja is required" / "gcc: No such file" / "Failed to preprocess host compiler properties."**
nvcc requires ninja and the host compiler to be on your `PATH`. Use the full `PATH` export above.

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
