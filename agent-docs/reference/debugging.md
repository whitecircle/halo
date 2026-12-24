# Debugging & Profiling Distributed Pipelines

Every helper here is opt-in and costs nothing when disabled.

| Goal | Tool | Enable |
|------|------|--------|
| Kernel/operator flame graph + Chrome trace | `TorchProfilerCallback` / `torch_profiler_session` | `enable_torch_profiler` YAML flag |
| Automated trace analysis (compute/comm/idle, roofline, collective skew) | TraceLens | `scripts/profiling/trace_report.py` |
| GPU memory timeline + per-allocation flame graph | CUDA memory snapshot | `profiler_record_memory_snapshot` / `cuda_memory_history` |
| CPU-side stalls (dataloader, tokenization) | py-spy flame graph | `scripts/profiling/py_spy_diag.py record` |
| Step time, tokens/s, peak memory, MFU/S-MFU | `EfficiencyCallback` | `enable_efficiency_metrics` YAML flag; MFU/S-MFU also need `report_mfu_diagnostics` |
| Rank skew on a collective | TraceLens collective report | `profiler_ranks: "all"`, then `scripts/profiling/trace_report.py` |
| Cross-rank value divergence | `assert_rank_uniform` | add the call; `strict=True` raises instead of warning |
| Hang stack dump (every rank on the node) | `scripts/profiling/py_spy_diag.py dump` | run standalone; needs ptrace access ([py-spy](#1c-py-spy--cpu-flame-graph-dataloader--python-stalls)) |
| NVLink lane health (hard errors: Rx, symbol, link recovery, link integrity) | `scripts/profiling/nvlink_health.py` | Run standalone. Hard errors, down links and GPUs short of links give exit 1. An inactive link without counters counts as down and has `null` for `corrected_codewords` and `correction_rate` in JSON. A failed `nvidia-smi`, an unrecognized counter layout or an active link without readable counters raises an error. |
| NCCL watchdog timeout | `init_distributed` | `DIST_NCCL_TIMEOUT_MINUTES` (default 30) |
| Weight-sync hang or slow sync: the transport the trainer↔rollout-server group formed on (EFA, InfiniBand, sockets, CUDA IPC, shared memory), plugin build, GB/s | `scripts/profiling/weight_sync_transport.py` | run standalone against a live server; `--expect efa` exits 1 off the fabric ([Rollout Servers](../infrastructure/rollout-servers.md#servers-on-other-nodes-efa)) |

Each `scripts/profiling/` tool also runs by name: `halo run trace-report`, `halo run py-spy-diag dump`,
`halo run nvlink-health`, `halo run weight-sync-transport`.

The consistency check `assert_rank_uniform` lives in `halo/runtime/consensus.py`, the profiler session and
CUDA-memory helpers in `halo/diagnostics/profiling.py`, the py-spy captures behind `py_spy_diag.py` in
`halo/diagnostics/py_spy.py`, and the in-loop callbacks in `halo/callbacks/`.

## 1. Flame graphs

Use the torch profiler for the GPU and operator picture (which kernels dominate, the gaps between CPU and
GPU) and py-spy for the CPU picture (Python stalls between kernels).

### 1a. torch.profiler — GPU/operator trace

```yaml
enable_torch_profiler: true
profiler_output_dir: <large-volume>/profiling/torch   # default: $HALO_DATA_ROOT/profiling/torch
profiler_wait: 5        # skip the first 5 steps (warm caches, allocator settles)
profiler_warmup: 1      # 1 warmup step (profiler on, not yet recording)
profiler_active: 3      # record 3 steps into the trace
profiler_ranks: "0"     # "0" | "all" | "0,8"
profiler_record_memory_snapshot: false   # also dump a CUDA memory snapshot (§3)
```

On a multi-GPU EP run with FA4 active, CUPTI does not complete a step (the CuTe-DSL JIT). Trace with
`attn_implementation: sdpa`, one GPU or a smaller model, or answer the memory-vs-compute question with
`tests/gpu/profiling/benchmark_roofline.py`.

Each selected rank writes into `profiler_output_dir`; artifacts carry a `-cycleN` label, one per profiling cycle:

| Artifact | View with |
|----------|-----------|
| `<label>-cycleN-rankNN.trace.json.gz` (Chrome trace) | `chrome://tracing`, [Perfetto](https://ui.perfetto.dev), TensorBoard |
| `<label>-cycleN-rankNN.memory_timeline.html` | browser |
| `<label>-cycleN-rankNN.top_ops.txt` (top 25 ops by self-CUDA) | eyeball |

Traces label Halo's own phases as named ranges: `ep.dispatch` / `ep.expert_compute` /
`ep.combine` around the DeepEP spans of every EP layer (one `ep.mok` span under `moe_backend: mok`, whose kernel
fuses the three), and `grad_sync.reduce_bucketed` around the
post-backward grad-sync sweep, so the EP and grad-sync fractions read off the timeline directly. A rank's
`ep.combine` includes its wait for the slowest rank, so it is not wire time.

`with_stack=True` puts the Python frames in the trace itself as `python_function` events, which Perfetto
and the TraceLens workbook read. torch's collapsed-stacks export writes nothing on the image's torch, so
`export_profiler_artifacts` drops the empty file. For a collapsed-stack flame graph use
[py-spy](#1c-py-spy--cpu-flame-graph-dataloader--python-stalls).

Keep the window small, because stacks and shapes add real overhead; the capture runs once, so the rest
of training runs at full speed. On a large multi-GPU MoE, CPU per-op tracing starves the GPUs and the
first step crawls. Build `TorchProfilerCallback(cpu_activity=False)` for a trace of CUDA kernels only;
it loses the host-side op attribution and the TraceLens report. Profile an arbitrary region the same way:

```python
from halo.diagnostics.profiling import torch_profiler_session

with torch_profiler_session("<large-volume>/profiling/gen", label="generate", ranks="0"):
    out = model.generate(**inputs)
```

### 1b. TraceLens — automated trace analysis

[TraceLens](https://github.com/AMD-AGI/TraceLens) (in the images via the `profiling` dependency
group) turns the Chrome traces into workbooks: hierarchical compute/communication/idle attribution,
unique-op launcher tables, per-op roofline placement and, for `profiler_ranks: "all"` captures,
per-collective latency, bus bandwidth and cross-rank skew.

```bash
python scripts/profiling/trace_report.py                    # $HALO_DATA_ROOT/profiling/torch
python scripts/profiling/trace_report.py <large-volume>/profiling/torch --label trace-cycle1
```

Writes `<label>-rankNN.tracelens.xlsx` per rank and, for multi-rank captures dense from 0,
`<label>.collective.xlsx`, next to the traces (`--no_collective` skips the second). The report hangs
every kernel off the `cpu_op` that launched it, so it refuses a CUDA-only capture (`cpu_activity=False`).
Any trace set left without a report exits 1 unless `--keep_going`. For short-kernel
studies, CSV output, or report diffs, call the TraceLens CLIs directly
(`TraceLens_generate_perf_report_pytorch`, `TraceLens_compare_perf_reports_pytorch`).

### 1c. py-spy — CPU flame graph (dataloader / Python stalls)

When GPUs are idle between steps, the bottleneck is CPU-side. Attach to the running job from a
shell in the same container; it needs no launch-time flag.

```bash
# One SVG per rank → $HALO_DATA_ROOT/profiling/py_spy/flamegraphs/<ts>-rank00/pid<pid>.svg (--output_dir moves it)
python scripts/profiling/py_spy_diag.py record --duration 30
```

One SVG per torchrun rank, every rank sampled over the same window, spots a single straggler; `--pid`
narrows the target, `--rate` sets the sampling rate (default 100/s), `--native` adds C/CUDA-runtime
frames. In-script, `record_flamegraphs` defaults to `this_rank_only=True`, one SVG for the
calling process; pass `this_rank_only=False` for the per-rank sweep. Without py-spy on `PATH` the CLI
exits 2. A pid either subcommand cannot attach to is named with its reason (also in
`pid<pid>.error`) and the CLI exits 1.

Attaching needs ptrace access to the target, because py-spy reads its memory with `process_vm_readv`
and pauses it with `ptrace`. For a same-uid shell in the job's pid namespace (`docker exec`), the host
kernel's Yama setting (`kernel.yama.ptrace_scope`, which is not namespaced) and the container's
capabilities decide it:

| `ptrace_scope` | Attach from a sibling shell |
|---|---|
| 0 | works with Docker's default capabilities and seccomp profile, which admits `ptrace` and `process_vm_readv` on kernel ≥ 4.8 (Docker ≥ 19.03) |
| 1 (Ubuntu's default: descendants only), 2 | needs `CAP_SYS_PTRACE` — `--cap-add=SYS_PTRACE` |
| 3 | never |

The launch recipe keeps `--cap-add=SYS_PTRACE` so triage works at every scope below 3; without the
access py-spy fails with `Permission denied`.

## 2. Finding throughput bottlenecks

A few seconds of `nvidia-smi` samples during a steady step narrow it before any trace. Read power,
utilization and the SM clock together
([GPU Training Theory → Power and utilization](gpu-training-theory.md#power-and-utilization)).

Open the Chrome trace in Perfetto and read the gaps on the CUDA stream:

- Large gaps beside NCCL kernels (`ncclDevKernel…`, all-to-all, reduce-scatter) mean the step is
  communication-bound. On multi-node, check whether the slow collective crosses nodes over RDMA where it
  could stay inside the NVLink domain ([Multi-Node](../parallelism/multi-node.md)). At single-node ep8, DeepEP combine gaps are
  mostly the wait for the busiest rank ([measured split](../optimization/throughput-benchmarks.md#where-the-ep-steps-time-goes)).
- A busy CPU thread beside an idle GPU means dataloader or host overhead. Confirm it with a
  [py-spy flame graph](#1c-py-spy--cpu-flame-graph-dataloader--python-stalls) and raise `dataloader_num_workers`.
- Back-to-back kernels with no gaps mean no host or communication stall. Whether the step is compute- or
  memory-bound shows in the dominant kernels of `top_ops.txt`; utilization does not tell the two apart.

`enable_efficiency_metrics: true` logs per-step time, tokens/s, and peak memory. MFU/S-MFU are
computed every step but reach the headline log only with `report_mfu_diagnostics: true`, which logs MFU
as `step_mfu_percent` / `avg_mfu_percent` and S-MFU as `step_smfu_percent` / `avg_smfu_percent` (MoE
only, `sparsity_factor < 1.0`).

For MoE, read S-MFU and tokens/s/GPU, not plain MFU. Plain MFU charges every local expert for
every token, so it over-reads at low EP and falls as EP grows at the same throughput
([why](../optimization/throughput-benchmarks.md#why-moe-utilization-reads-low)). It matches S-MFU only
at `ep_size = num_experts / top_k`. Achieved TFLOPS has the same numerator as plain MFU, so it compares
only configurations with the same parameters per rank. Judge it against runs of the same model class
and EP degree.

To find a straggler, capture every rank with `profiler_ranks: "all"` and read the TraceLens
collective report (`scripts/profiling/trace_report.py`), which attributes wait time per collective
per rank without a code change.

For the EP phase split, `tests/gpu/profiling/benchmark_sft_ep.py --comm_profile` swaps the EP layers'
dispatch/expert-compute/combine labels for the benchmark's span timer (`tests/common/ep_span_timer.py`),
which times each phase on CUDA events, and prints each rank's per-layer split past the warm-up steps. It
syncs twice per phase, so it measures shares, not throughput, and a rank's combine includes its wait for the
slowest rank. `enable_torch_profiler` shows the same `ep.*` spans at no cost.

## 3. GPU memory profiling

```yaml
enable_torch_profiler: true
profiler_record_memory_snapshot: true   # dumps mem-<label>-rankNN.pickle
```

Recording starts when the first active step ends and stops one step past the window, so it is offset
from the trace: at `wait/warmup/active` 5/1/3 the history covers the last two active steps plus the
one after.

Or wrap any region manually:

```python
from halo.diagnostics.profiling import cuda_memory_history

with cuda_memory_history(ranks="all"):  # → $HALO_DATA_ROOT/profiling/memory/snapshot-rankNN.pickle
    trainer.train()      # or the step that OOMs
```

Drag the `.pickle` onto <https://pytorch.org/memory_viz> for the allocation timeline and
per-allocation flame graph, each block traced to its Python call site. For a quick textual check, `log_cuda_memory("after forward")` in
`halo.diagnostics.profiling` logs this rank's allocated, reserved and peak memory
(`read_cuda_memory()` returns them as GiB); `torch.cuda.reset_peak_memory_stats()` scopes the peaks to
a region. `EfficiencyCallback` already reports peak memory per step.

`HALO_WEIGHT_SYNC_MEM_LOG=1` brackets every collective weight sync with per-rank
`[mem rankNN] weight-sync pre/post` lines (allocated / reserved / peaks, GiB). Online GRPO and
Async GRPO with Environments share the sync path, so both emit them. The difference between the post
and pre lines isolates the sync, and the per-rank spread exposes forwarding-rank asymmetry.

Nothing resets the peak counters at a sync, so the pre peaks run since process start, or since the
current step began under `enable_efficiency_metrics: true`, which resets them every step.
`reserved` far above `peak_alloc` on
one rank means allocator pools are stranding blocks (e.g. allocations on short-lived CUDA streams),
not live tensors.

## 4. Diagnosing multi-node hangs

A hang is almost always a **collective mismatch**: one rank issues a collective (all-reduce,
all-gather, broadcast, barrier) that another never reaches, so NCCL blocks until the watchdog fires.

### Data-dependent backward graph desyncs FSDP/EP collectives

Signature: every GPU reads **100% utilization at the power of an idle process** (238 W, 22% of the
1,100 W board power limit, SM clock at its 2,032 MHz maximum, measured on two B300s), every rank spins
a full CPU core, and no NCCL error is raised until the watchdog fires. PyTorch's flight recorder for
its NCCL collectives names it exactly: at the same `collective_seq_id` one rank issues a different
collective than its peers (`_reduce_scatter_base` on one rank, `_all_gather_base` on the others).

Root cause is a **per-rank backward graph**: every rank must run the same FSDP2 / EP grad
collectives in the same order, so any rank that skips a module's backward deadlocks the rest.

The usual trigger is a masked or empty row (variable-row RL padding, a fully-masked turn) whose loss
contribution is zero. If its forward output is left disconnected from the loss, autograd prunes that
row's backbone backward and its reduce-scatter never fires, on the rank that padded more such rows.

Keep every row connected to the loss (a value masked downstream is fine) so the backward is
identical on all ranks. `CUDA_DEVICE_MAX_CONNECTIONS` does not cause it; it only shifts the timing
that decides which step the mismatch lands on.

### Dump every rank's stack

```bash
python scripts/profiling/py_spy_diag.py dump   # → $HALO_DATA_ROOT/profiling/py_spy/stacks/<ts>-rank00/pid<pid>.txt (--output_dir moves it)
```

It attaches to every training process on the node, so it needs ptrace access to each
([py-spy](#1c-py-spy--cpu-flame-graph-dataloader--python-stalls)). The rank that is not in a collective
(still in the dataloader, or in another `if` branch) is the culprit.
In-script, `dump_node_stacks` (`halo/diagnostics/py_spy.py`) takes the same snapshot.

### Catch divergence before it deadlocks

`assert_rank_uniform` compares a value's digest across a process group, so a divergence surfaces as
a warning, or a clear error, instead of a downstream NCCL hang. Pass `tuple(t.shape)` to compare only
a shape, the usual first sign of a TP/EP collective deadlock. Halo calls it nowhere itself, so add the
call at the suspect point. It warns by default, `strict=True` raises on every rank of
the group, and `group=None` or a one-rank group is a no-op.

```python
from halo.runtime.consensus import assert_rank_uniform
assert_rank_uniform(tuple(hidden_states.shape), group=tp_group, label="attn_in", strict=True)
```

### PyTorch's NCCL flight recorder + watchdog timeout

PyTorch's NCCL watchdog defaults to 10 minutes; `init_distributed()` raises it via
`DIST_NCCL_TIMEOUT_MINUTES` (default 30). Raise it further for very large cross-node all-to-all or
gathered checkpoint saves. The flight recorder captures every rank's NCCL state at the moment of a
timeout, which shows the collective a rank missed:

```bash
export DIST_NCCL_TIMEOUT_MINUTES=60
export TORCH_NCCL_TRACE_BUFFER_SIZE=20000   # ring buffer of recent collectives
export TORCH_NCCL_DUMP_ON_TIMEOUT=1         # dump the buffer when the watchdog fires
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE=$TMPDIR/halo_diag/nccl_trace
```

For NCCL transport/topology problems (RDMA not engaging, falling back to TCP), set
`NCCL_DEBUG=INFO` with `NCCL_DEBUG_SUBSYS=INIT,NET`. The NCCL/IB env vars themselves
(`NCCL_IB_DISABLE`, `NCCL_NET_GDR_LEVEL`, `NCCL_SOCKET_IFNAME`) are documented in
[Launch Recipes](../parallelism/launch-recipes.md).

## Related

- [Troubleshooting](troubleshooting.md): symptom, cause and fix
- [Multi-Node Parallelism](../parallelism/multi-node.md): NCCL and IB variables, launch, filesystem coordination
- [Throughput Benchmarks](../optimization/throughput-benchmarks.md): throughput methodology
