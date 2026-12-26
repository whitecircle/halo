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
| NVLink lane health (hard errors: Rx, symbol, link recovery, link integrity) | `scripts/profiling/nvlink_health.py` | Run this standalone. It exits 1 if it finds no links, a link has hard errors or is down, or a GPU is short of links. An inactive link without counters is treated as down, and its JSON reports `null` for `corrected_codewords` and `correction_rate`. A failed `nvidia-smi`, an unrecognized counter layout or an active link without readable counters raises an error. |
| NCCL watchdog timeout | `init_distributed` | `DIST_NCCL_TIMEOUT_MINUTES` (default 30) |
| Weight-sync hang or slow sync: the transport the trainer↔rollout-server group formed on (EFA, InfiniBand, sockets, CUDA IPC, shared memory), plugin build, GB/s | `scripts/profiling/weight_sync_transport.py` | run standalone against a live server; `--expect efa` exits 1 off the fabric ([Rollout Servers](../infrastructure/rollout-servers.md#servers-on-other-nodes-efa)) |

Each `scripts/profiling/` tool also runs by name: `halo run trace-report`, `halo run py-spy-diag dump`,
`halo run nvlink-health`, `halo run weight-sync-transport`.

The consistency check `assert_rank_uniform` lives in `halo/runtime/consensus.py`, the profiler session and
CUDA-memory helpers in `halo/diagnostics/profiling.py`, the py-spy captures behind `py_spy_diag.py` in
`halo/diagnostics/py_spy.py`, and the in-loop callbacks in `halo/callbacks/`.

## 1. Flame graphs

Use the torch profiler to find the dominant kernels and the gaps between CPU and GPU, and py-spy to find the
Python stalls between kernels.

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

On a multi-GPU EP run with FA4, CUPTI does not finish a step because of the CuTe-DSL JIT. Use
`attn_implementation: sdpa`, or profile one GPU or a smaller model. You can also answer the memory-vs-compute
question with `tests/gpu/profiling/benchmark_roofline.py`.

Each selected rank writes into `profiler_output_dir`; artifacts carry a `-cycleN` label, one per profiling cycle:

| Artifact | View with |
|----------|-----------|
| `<label>-cycleN-rankNN.trace.json.gz` (Chrome trace) | `chrome://tracing`, [Perfetto](https://ui.perfetto.dev), TensorBoard |
| `<label>-cycleN-rankNN.memory_timeline.html` | browser |
| `<label>-cycleN-rankNN.top_ops.txt` (top 25 ops by self-CUDA) | eyeball |

Halo writes named ranges around its own phases into the traces, so you can read the EP and grad-sync fractions off
the timeline. `ep.dispatch`, `ep.expert_compute` and `ep.combine` surround the DeepEP spans of every EP layer.
Under `moe_backend: mok` they are one `ep.mok` span, because its kernel fuses the three.
`grad_sync.reduce_bucketed` surrounds the post-backward grad-sync sweep. A rank's `ep.combine` includes its wait
for the slowest rank, so it is not wire time.

`with_stack=True` puts the Python frames in the trace itself as `python_function` events, which Perfetto
and the TraceLens workbook read. torch's collapsed-stacks export writes nothing on the image's torch, so
`export_profiler_artifacts` drops the empty file. For a collapsed-stack flame graph use
[py-spy](#1c-py-spy--cpu-flame-graph-dataloader--python-stalls).

Keep the window small, because stacks and shapes add a lot of overhead. The capture runs once, so the rest of
training runs at full speed. On a large multi-GPU MoE, CPU per-op tracing starves the GPUs and makes the first
step very slow. You can build `TorchProfilerCallback(cpu_activity=False)` to trace only the CUDA kernels, but
this loses the host-side op attribution and the TraceLens report. You can profile an arbitrary region the same
way:

```python
from halo.diagnostics.profiling import torch_profiler_session

with torch_profiler_session("<large-volume>/profiling/gen", label="generate", ranks="0"):
    out = model.generate(**inputs)
```

### 1b. TraceLens — automated trace analysis

[TraceLens](https://github.com/AMD-AGI/TraceLens) turns the Chrome traces into workbooks that contain a
hierarchical attribution of compute, communication and idle time, unique-op launcher tables and per-op roofline
placement. For `profiler_ranks: "all"` captures, the workbooks also contain per-collective latency, bus bandwidth
and cross-rank skew. The images install TraceLens through the `profiling` dependency group.

```bash
python scripts/profiling/trace_report.py                    # $HALO_DATA_ROOT/profiling/torch
python scripts/profiling/trace_report.py <large-volume>/profiling/torch --label trace-cycle1
```

It writes one `<label>-rankNN.tracelens.xlsx` per rank next to the traces, and, unless you pass `--no_collective`, a
`<label>.collective.xlsx` for a multi-rank capture whose ranks run from 0 without a gap. The report attributes every
kernel to the `cpu_op` that launched it, so it refuses a CUDA-only capture (`cpu_activity=False`). The command exits 1
if any trace set is left without a report, unless you pass `--keep_going`. For short-kernel studies, CSV output or
report diffs, call the TraceLens CLIs directly (`TraceLens_generate_perf_report_pytorch`,
`TraceLens_compare_perf_reports_pytorch`).

### 1c. py-spy — CPU flame graph (dataloader / Python stalls)

If GPUs are idle between steps, the bottleneck is CPU-side. Attach to the running job from a shell
in the same container (no launch-time flag needed).

```bash
# One SVG per rank → $HALO_DATA_ROOT/profiling/py_spy/flamegraphs/<ts>-rank00/pid<pid>.svg (--output_dir moves it)
python scripts/profiling/py_spy_diag.py record --duration 30
```

This command writes one SVG per torchrun rank, all sampled over the same window, so you can spot a single
straggler. Use `--pid` to narrow the target, `--rate` to set the sampling rate (default 100/s), and `--native` to
add C/CUDA-runtime frames. In-script, `record_flamegraphs` defaults to `this_rank_only=True`, which writes one SVG
for the calling process; pass `this_rank_only=False` for the per-rank sweep. If py-spy is not on `PATH`, the CLI
exits 2. If either subcommand cannot attach to a pid, it names that pid with the reason, which is also in
`pid<pid>.error`, and exits 1.

Attaching needs ptrace access to the target, because py-spy reads its memory with `process_vm_readv`
and pauses it with `ptrace`. For a same-uid shell in the job's pid namespace (`docker exec`), the host
kernel's Yama setting (`kernel.yama.ptrace_scope`, which is not namespaced) and the container's
capabilities decide it:

| `ptrace_scope` | Attach from a sibling shell |
|---|---|
| 0 | works with Docker's default capabilities and seccomp profile, which admits `ptrace` and `process_vm_readv` on kernel ≥ 4.8 (Docker ≥ 19.03) |
| 1 (Ubuntu's default: descendants only), 2 | needs `CAP_SYS_PTRACE` — `--cap-add=SYS_PTRACE` |
| 3 | never |

The launch recipe keeps `--cap-add=SYS_PTRACE` so you can triage at every scope below 3; without
ptrace access, py-spy fails with `Permission denied`.

## 2. Finding throughput bottlenecks

Sample `nvidia-smi` for a few seconds during a steady step to narrow down the cause before tracing. Check
power, utilization and the SM clock together
([GPU Training Theory → Power and utilization](gpu-training-theory.md#power-and-utilization)).

Open the Chrome trace in Perfetto and read the gaps on the CUDA stream:

- Large gaps next to NCCL kernels (`ncclDevKernel…`, all-to-all, reduce-scatter) mean the step is communication-bound.
  On multi-node, check whether the slow collective crosses nodes over RDMA when it could stay inside the NVLink domain
  ([Multi-Node](../parallelism/multi-node.md)). At single-node ep8, DeepEP combine gaps are mostly the wait for the
  busiest rank ([measured split](../optimization/throughput-benchmarks.md#where-the-ep-steps-time-goes)).
- If you see a busy CPU thread and an idle GPU, you have dataloader or host overhead. Confirm it with a
  [py-spy flame graph](#1c-py-spy--cpu-flame-graph-dataloader--python-stalls) and raise `dataloader_num_workers`.
- If there are no gaps between kernels, the step is not stalled on the host or on communication. You
  can't tell from utilization whether the step is compute-bound or memory-bound, but you can from the
  dominant kernels in `top_ops.txt`.

`enable_efficiency_metrics: true` logs per-step time, tokens/s, and peak memory. MFU and S-MFU are
computed every step, but they only appear in the headline log when `report_mfu_diagnostics: true` is
set, which logs MFU as `step_mfu_percent` / `avg_mfu_percent` and S-MFU as `step_smfu_percent` /
`avg_smfu_percent` (MoE only, `sparsity_factor < 1.0`).

For MoE, look at S-MFU and tokens/s/GPU rather than plain MFU. Plain MFU counts every local expert for
every token, so it over-reads at low EP and falls as EP grows at the same throughput
([why](../optimization/throughput-benchmarks.md#why-moe-utilization-reads-low)). It matches S-MFU only
at `ep_size = num_experts / top_k`. Achieved TFLOPS has the same numerator as plain MFU, so only
compare it across configurations with the same parameters per rank, for example runs of the same model
class and EP degree.

To find a straggler, capture every rank with `profiler_ranks: "all"` and read the TraceLens
collective report (`scripts/profiling/trace_report.py`), which attributes wait time per collective
per rank without a code change.

To get the EP phase split, run `tests/gpu/profiling/benchmark_sft_ep.py --comm_profile`. It replaces the EP
layers' dispatch, expert-compute and combine labels with the benchmark's span timer
(`tests/common/ep_span_timer.py`), which times each phase with CUDA events. It prints each rank's per-layer
split after the warm-up steps. The timer syncs twice per phase, so it gives shares, not throughput, and a
rank's combine includes its wait for the slowest rank. `enable_torch_profiler` shows the same `ep.*` spans at
no cost.

## 3. GPU memory profiling

```yaml
enable_torch_profiler: true
profiler_record_memory_snapshot: true   # dumps mem-<label>-rankNN.pickle
```

Recording is offset from the trace: it starts after the first active step and ends one step after
the last, so at `wait/warmup/active` 5/1/3 it records the last two active steps and the one after.

You can also wrap any region manually:

```python
from halo.diagnostics.profiling import cuda_memory_history

with cuda_memory_history(ranks="all"):  # → $HALO_DATA_ROOT/profiling/memory/snapshot-rankNN.pickle
    trainer.train()      # or the step that OOMs
```

To look at the allocation timeline and the per-allocation flame graph (with each block traced to its Python call site), drag the `.pickle` onto <https://pytorch.org/memory_viz>. For a quick textual check, call `log_cuda_memory("after forward")` from `halo.diagnostics.profiling`, which logs this rank's allocated, reserved and peak memory (`read_cuda_memory()` returns them in GiB); `torch.cuda.reset_peak_memory_stats()` scopes the peaks to a region. `EfficiencyCallback` already reports peak memory per step.

`HALO_WEIGHT_SYNC_MEM_LOG=1` prints per-rank `[mem rankNN] weight-sync pre/post` lines around every collective
weight sync, giving allocated, reserved and peak memory in GiB. Online GRPO and Async GRPO with Environments
both emit them, as they share the sync path. Subtracting the pre line from the post line isolates the sync, and
the spread across ranks shows forwarding-rank asymmetry.

The peak counters are not reset at a sync, so the pre peaks count from process start, or from the
start of the current step under `enable_efficiency_metrics: true`, which resets them every step. If
`reserved` is much higher than `peak_alloc` on one rank, the allocator pools are holding onto
stranded blocks (e.g. from allocations on short-lived CUDA streams), not live tensors.

## 4. Diagnosing multi-node hangs

A hang is almost always a **collective mismatch**: one rank issues a collective (all-reduce,
all-gather, broadcast, barrier) that another never reaches, so NCCL blocks until the watchdog fires.

### Data-dependent backward graph desyncs FSDP/EP collectives

In this hang, every GPU is at 100% utilization but drawing the power of an idle process, and each rank is spinning
on a full CPU core. No NCCL error is raised until the watchdog fires. On two B300s, the power draw was 238 W, 22%
of the 1,100 W board power limit, with the SM clock at its 2,032 MHz maximum. PyTorch's flight recorder for its
NCCL collectives shows the mismatch: at the same `collective_seq_id`, one rank issues a different collective than
its peers (`_reduce_scatter_base` on one rank, `_all_gather_base` on the others).

The cause is a backward graph that differs across ranks. Every rank must run the same FSDP2 / EP grad
collectives in the same order, so if a rank skips a module's backward, the rest deadlock.

The usual trigger is a masked or empty row (variable-row RL padding, a fully-masked turn) that
contributes zero to the loss. If you don't connect its forward output to the loss, autograd prunes
that row's backbone backward, so its reduce-scatter never runs, on the rank that padded more such
rows.

Make sure every row is connected to the loss, even if its value is masked downstream, so that the
backward is identical on all ranks. `CUDA_DEVICE_MAX_CONNECTIONS` does not cause this; it only
shifts the timing that determines which step the mismatch lands on.

### Dump every rank's stack

```bash
python scripts/profiling/py_spy_diag.py dump   # → $HALO_DATA_ROOT/profiling/py_spy/stacks/<ts>-rank00/pid<pid>.txt (--output_dir moves it)
```

This attaches to every training process on the node, so it needs ptrace access to each
([py-spy](#1c-py-spy--cpu-flame-graph-dataloader--python-stalls)). The rank that is not in a collective
(still in the dataloader, or in another `if` branch) is the one to look at. You can take the same
snapshot in-script with `dump_node_stacks` (`halo/diagnostics/py_spy.py`).

### Catch divergence before it deadlocks

`assert_rank_uniform` compares a value's digest across a process group, so a divergence is reported as
a warning or a clear error rather than surfacing as a downstream NCCL hang. Pass `tuple(t.shape)` to
compare only a shape, which is usually the first sign of a TP or EP collective deadlock. Halo doesn't
call this function anywhere itself, so you need to add the call at the point you suspect. It warns by
default, and with `strict=True` it raises on every rank of the group. `group=None` or a group of one
rank is a no-op.

```python
from halo.runtime.consensus import assert_rank_uniform
assert_rank_uniform(tuple(hidden_states.shape), group=tp_group, label="attn_in", strict=True)
```

### PyTorch's NCCL flight recorder + watchdog timeout

PyTorch's NCCL watchdog defaults to 10 minutes, which `init_distributed()` raises via
`DIST_NCCL_TIMEOUT_MINUTES` (default 30). For very large cross-node all-to-all or gathered
checkpoint saves you may need to raise it further. The flight recorder captures the NCCL state of
every rank at the time of the timeout, so you can see which collective a rank missed:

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
