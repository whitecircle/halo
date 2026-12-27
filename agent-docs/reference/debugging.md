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

On a multi-GPU EP run with FA4, CUPTI does not finish a step because of the CuTe-DSL JIT. You can either use
`attn_implementation: sdpa` to work around this, or profile on a single GPU or a smaller model. You can also
use `tests/gpu/profiling/benchmark_roofline.py` to check whether you are memory-bound or compute-bound.

Each rank you choose to profile writes into `profiler_output_dir`, and the artifacts are labeled with
`-cycleN`, one label per profiling cycle:

| Artifact | View with |
|----------|-----------|
| `<label>-cycleN-rankNN.trace.json.gz` (Chrome trace) | `chrome://tracing`, [Perfetto](https://ui.perfetto.dev), TensorBoard |
| `<label>-cycleN-rankNN.memory_timeline.html` | browser |
| `<label>-cycleN-rankNN.top_ops.txt` (top 25 ops by self-CUDA) | eyeball |

Halo adds named ranges to the traces for its own phases, so you can read off the fraction of time spent in EP
and grad sync from the timeline. The `ep.dispatch`, `ep.expert_compute` and `ep.combine` ranges are placed
around the DeepEP spans of every EP layer. Under `moe_backend: mok` you get one `ep.mok` span, because its
kernel fuses the three. The `grad_sync.reduce_bucketed` range is placed around the grad-sync sweep that
happens after backward. A rank's `ep.combine` includes the time it waits for the slowest rank, so it is not
wire time.

With `with_stack=True`, the Python frames are written to the trace itself as `python_function` events, which
Perfetto and the TraceLens workbook read. The collapsed-stacks export that torch provides writes nothing on
the image's torch, so `export_profiler_artifacts` drops the empty file. Use
[py-spy](#1c-py-spy--cpu-flame-graph-dataloader--python-stalls) for a collapsed-stack flame graph.

The collection of stacks and shapes is quite expensive, so keep the window short. Once the single capture is
finished, the rest of the training loop runs at full speed.

On a large multi-GPU MoE, the per-op tracing on the CPU starves the GPUs, making the first step very slow. You
can construct a `TorchProfilerCallback(cpu_activity=False)` to only trace the CUDA kernels, but you lose the
host-side op attribution and the TraceLens report.

You can also profile an arbitrary region in the same way:

```python
from halo.diagnostics.profiling import torch_profiler_session

with torch_profiler_session("<large-volume>/profiling/gen", label="generate", ranks="0"):
    out = model.generate(**inputs)
```

### 1b. TraceLens — automated trace analysis

[TraceLens](https://github.com/AMD-AGI/TraceLens) processes the Chrome traces into workbooks that break down
compute, communication and idle time hierarchically, show the unique-op launcher tables and place each op on a
roofline. If you used `profiler_ranks: "all"`, the workbooks also include per-collective latency, bus
bandwidth and cross-rank skew. The images install TraceLens through the `profiling` dependency group.

```bash
python scripts/profiling/trace_report.py                    # $HALO_DATA_ROOT/profiling/torch
python scripts/profiling/trace_report.py <large-volume>/profiling/torch --label trace-cycle1
```

The command writes one `<label>-rankNN.tracelens.xlsx` per rank, next to the traces. If you do not pass
`--no_collective`, it also writes a `<label>.collective.xlsx` for a multi-rank capture, provided the ranks are
numbered from 0 with no gaps.

The report attributes every kernel to the `cpu_op` that launched it, so it refuses a CUDA-only capture
(`cpu_activity=False`).

The command exits with code 1 if any trace set is left without a report, unless you pass `--keep_going`.

If you are looking at short kernels, or you want to work with CSV output or report diffs, call the TraceLens
CLIs directly (`TraceLens_generate_perf_report_pytorch`, `TraceLens_compare_perf_reports_pytorch`).

### 1c. py-spy — CPU flame graph (dataloader / Python stalls)

If the GPUs are idle between steps, the bottleneck is on the CPU side. You can attach to the running
job from a shell in the same container, and no flag is needed at launch time.

```bash
# One SVG per rank → $HALO_DATA_ROOT/profiling/py_spy/flamegraphs/<ts>-rank00/pid<pid>.svg (--output_dir moves it)
python scripts/profiling/py_spy_diag.py record --duration 30
```

This writes one SVG per torchrun rank, all sampled over the same window, so you can see if one rank is lagging
behind the others. You can narrow the target with `--pid`, set the sampling rate with `--rate` (default 100
samples per second), and include C/CUDA-runtime frames with `--native`.

When you call `record_flamegraphs` in a script, it defaults to `this_rank_only=True` and writes one SVG for
the calling process. Pass `this_rank_only=False` to get the per-rank sweep.

If py-spy is not on `PATH`, the CLI exits with code 2. If either subcommand cannot attach to a pid, it exits
with code 1 and reports that pid and the reason, which is also recorded in `pid<pid>.error`.

py-spy can only attach to a process that it has ptrace access to, because it reads the target's memory
with `process_vm_readv` and pauses it with `ptrace`.

If you have a shell that has the same uid as the job and is in the same pid namespace (`docker exec`),
whether py-spy has that access is determined by the Yama setting of the host kernel
(`kernel.yama.ptrace_scope`, which is not namespaced) and the capabilities of the container:

| `ptrace_scope` | Attach from a sibling shell |
|---|---|
| 0 | works with Docker's default capabilities and seccomp profile, which admits `ptrace` and `process_vm_readv` on kernel ≥ 4.8 (Docker ≥ 19.03) |
| 1 (Ubuntu's default: descendants only), 2 | needs `CAP_SYS_PTRACE` — `--cap-add=SYS_PTRACE` |
| 3 | never |

The launch recipe keeps `--cap-add=SYS_PTRACE`, so you can use py-spy at every scope below 3.
Without ptrace access, it fails with `Permission denied`.

## 2. Finding throughput bottlenecks

Before you start the trace, you can get a sense of the cause from a few seconds of `nvidia-smi` during a
steady step, looking at the power, utilization and SM clock together
([GPU Training Theory → Power and utilization](gpu-training-theory.md#power-and-utilization)).

Once you have the Chrome trace open in Perfetto, look at the gaps on the CUDA stream:

- If you see large gaps near NCCL kernels (`ncclDevKernel…`, all-to-all, reduce-scatter), the step is
  communication-bound. If you are running on multiple nodes, check whether the slow collective is crossing
  nodes over RDMA when it could be within the NVLink domain ([Multi-Node](../parallelism/multi-node.md)). At
  single-node ep8, the gaps in DeepEP combine are mostly the wait for the busiest rank
  ([measured split](../optimization/throughput-benchmarks.md#where-the-ep-steps-time-goes)).
- If you see a CPU thread that is busy and an idle GPU, you have dataloader or host overhead. Confirm this
  with a [py-spy flame graph](#1c-py-spy--cpu-flame-graph-dataloader--python-stalls) and increase
  `dataloader_num_workers`.
- If you don't see any gaps between kernels, the step is not stalled on the host or on communication. You
  can't tell from utilization whether the step is compute-bound or memory-bound, but you can tell from the
  dominant kernels in `top_ops.txt`.

Turn on `enable_efficiency_metrics: true` to get the per-step time, tokens/s and peak memory logged.
MFU and S-MFU are computed every step, but they are only in the headline log if
`report_mfu_diagnostics: true` is set. That logs MFU as `step_mfu_percent` / `avg_mfu_percent` and
S-MFU (MoE only, `sparsity_factor < 1.0`) as `step_smfu_percent` / `avg_smfu_percent`.

For MoE models, use S-MFU and tokens/s/GPU rather than plain MFU. Plain MFU counts every local expert
as if it were used by every token, so it over-reads at low EP and goes down as you increase EP at the
same throughput ([why](../optimization/throughput-benchmarks.md#why-moe-utilization-reads-low)). Plain
MFU and S-MFU are the same number only when `ep_size = num_experts / top_k`.

Achieved TFLOPS has the same numerator as plain MFU, so it should only be compared across
configurations with the same parameters per rank, for example runs of the same model class and EP
degree.

To find a straggler, capture every rank with `profiler_ranks: "all"` and use the TraceLens collective report
(`scripts/profiling/trace_report.py`). It tells you how much time each rank spends waiting, per collective,
without any changes to your code.

To see the EP phase split, run `tests/gpu/profiling/benchmark_sft_ep.py --comm_profile`. It swaps the EP
layers' dispatch, expert-compute and combine labels for the benchmark's span timer
(`tests/common/ep_span_timer.py`), which times each phase with CUDA events, and prints the per-layer split
for each rank after the warm-up steps. The timer syncs twice per phase, so it only gives you the shares, not
the throughput, and a rank's combine includes its wait for the slowest rank. You can also use
`enable_torch_profiler` to get the same `ep.*` spans at no cost.

## 3. GPU memory profiling

```yaml
enable_torch_profiler: true
profiler_record_memory_snapshot: true   # dumps mem-<label>-rankNN.pickle
```

The recording is offset from the trace. It starts after the first active step and ends one step
after the last active step, so for `wait/warmup/active` set to 5/1/3 it records the last two steps
of the active phase and the one step after it.

You can also manually record any region:

```python
from halo.diagnostics.profiling import cuda_memory_history

with cuda_memory_history(ranks="all"):  # → $HALO_DATA_ROOT/profiling/memory/snapshot-rankNN.pickle
    trainer.train()      # or the step that OOMs
```

To look at the allocation timeline and the per-allocation flame graph, including the Python call site of each block, drag the `.pickle` file onto <https://pytorch.org/memory_viz>.

For a quick look in the logs, call `log_cuda_memory("after forward")` from `halo.diagnostics.profiling`. It logs the allocated, reserved and peak memory for this rank (`read_cuda_memory()` returns them in GiB). Use `torch.cuda.reset_peak_memory_stats()` to scope the peaks to a region. `EfficiencyCallback` already reports the peak memory per step.

To get a memory log around every collective weight sync, set `HALO_WEIGHT_SYNC_MEM_LOG=1`. It prints `[mem rankNN] weight-sync pre/post` lines per rank, with the allocated, reserved and peak memory in GiB. Online GRPO and Async GRPO with Environments both log this, as they use the same weight sync path. You can subtract the pre line from the post line to isolate the sync, and the spread across ranks shows you the forwarding-rank asymmetry.

A sync does not reset the peak counters, so the pre peaks are measured from the start of the
process, or from the start of the current step under `enable_efficiency_metrics: true`, which resets
the counters every step.

If `reserved` is much larger than `peak_alloc` on one rank, the allocator pools are holding onto
stranded blocks, not live tensors. This can happen, for example, after allocations on short-lived
CUDA streams.

## 4. Diagnosing multi-node hangs

A hang is almost always caused by a **collective mismatch**. One rank calls a collective, such as an
all-reduce, all-gather, broadcast or barrier, and another rank never reaches it, so NCCL blocks
until the watchdog fires.

### Data-dependent backward graph desyncs FSDP/EP collectives

In this hang, every GPU is at 100% utilization, but it only draws the power of an idle process, and each rank
is spinning on a full CPU core. No NCCL error is raised until the watchdog fires.

On two B300s, the power draw was 238 W, which is 22% of the 1,100 W board power limit, with the SM clock at
its 2,032 MHz maximum. PyTorch's flight recorder for its NCCL collectives shows the mismatch. At the same
`collective_seq_id`, one rank issues a different collective than its peers, `_reduce_scatter_base` on one rank
and `_all_gather_base` on the others.

The root cause of this is that the backward graphs differ between ranks. Since all ranks must run the
same FSDP2 and EP gradient collectives in the same order, if a rank skips the backward of a module
then all the other ranks deadlock.

This usually happens when there are masked or empty rows, which contribute zero to the loss. They
come from variable-row RL padding or a turn that is entirely masked out. If the forward output of
such a row isn't connected to the loss, autograd prunes the backward of the backbone for that row, so
the corresponding reduce-scatter never runs on the rank that padded more such rows.

Make sure every row is connected to the loss, even if its value is masked downstream, so that the
backward is identical on all ranks. `CUDA_DEVICE_MAX_CONNECTIONS` doesn't cause this. It only shifts
the timing that determines which step the mismatch lands on.

### Dump every rank's stack

```bash
python scripts/profiling/py_spy_diag.py dump   # → $HALO_DATA_ROOT/profiling/py_spy/stacks/<ts>-rank00/pid<pid>.txt (--output_dir moves it)
```

This attaches to every training process on the node, so it needs ptrace access to each
([py-spy](#1c-py-spy--cpu-flame-graph-dataloader--python-stalls)). The rank that is not in a collective
(still in the dataloader, or in another `if` branch) is the one to look at. You can take the same
snapshot in-script with `dump_node_stacks` (`halo/diagnostics/py_spy.py`).

### Catch divergence before it deadlocks

`assert_rank_uniform` turns a divergence between ranks into a warning or a clear error, instead of a
downstream NCCL hang. It compares the digest of a value across a process group. You can pass
`tuple(t.shape)` to compare only the shape, which is usually the first sign of a deadlock in a TP or
EP collective.

Halo doesn't call `assert_rank_uniform` anywhere itself, so you need to add the call yourself at the
point you suspect. It issues a warning by default, but you can set `strict=True` to raise on every
rank of the group. If you set `group=None` or the group has a single rank, it does nothing.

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
