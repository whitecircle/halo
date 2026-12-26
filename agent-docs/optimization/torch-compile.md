# torch.compile

On EP MoE, `torch.compile` gains at most 1%, and its `reduce-overhead` mode is slower than eager, so the trainer compiles in `default` mode when `torch_compile_mode` is unset. On Qwen3-30B-A3B at EP=2 with 16,384-token rows at batch 1, `default` mode gains 1% on its own and 0.3% on top of Liger, while Liger alone gains 27% ([Benchmark results](#benchmark-results)). At that shape, keep `torch_compile` off and [Liger kernels](liger-kernels.md) on.

[GPU Training Theory → What fusion does not help with](../reference/gpu-training-theory.md#what-fusion-does-not-help-with) explains what fusion does and does not help with.

## Expert activations are not compiled

No expert activation is wrapped in `torch.compile`. Every GLU combine on the roster except Inkling 2's eager softcapped SwiGLU is a Triton kernel that takes its shape-dependent and numeric arguments at runtime (`halo/kernels/fused_glu.py`): the plain SwiGLU / tanh-GELU pair, DeepSeek-V4 and GLM-5 Next's clamped SwiGLU (`GluCombine.clamped_silu`), Step-3.7 Flash's post-activation clamp (`GluCombine.clamped_silu(..., clamp_activated=True)`), and GptOss's `GluCombine.gptoss` on the loop, grouped-GEMM and ETP paths alike.

A `torch.compile`d combine that takes a bound (or `alpha`) as a Python float re-traces it as a symbolic input once the token count goes dynamic. The inductor C++ backend then serves every later value from the first graph, so every layer after the first gets a silently wrong clamp.

The clamped combines are latched into `_fused_glu_mul`, the GLU-combine seam that every base expert path reads. DeepSeek-V4 arms its combine only when the block's activation probes as exactly SiLU, falling back to the family's eager clamped GLU otherwise. Step-3.7 takes the same probe, but only on a layer whose `swiglu_limit` is finite, and its unclamped layers keep the plain fused SiLU combine. GLM-5 Next's experts hardcode clamp-then-SiLU structurally, so its combine runs unconditionally.

The EP routing sort is eager too. The counting sort in `halo/kernels/moe_route_sort.py`, which every grouped-GEMM path runs on CUDA, is marked `torch.compiler.disable`, so a compiled EP layer breaks its graph there. Its three Triton kernels are already fused, and tracing it would turn the dispatch's host-side receive counts, which size the sort, into graph inputs that change every step.

The cached EP expert-weight quantize-dequantize round-trip is compiled for the power-of-two-scale formats, mxfp8 and mxfp4. If compilation fails, it falls back to eager for the rest of the run, while any other error propagates. nvfp4 uses its fused kernel on a GPU that runs it, and eager elsewhere. Uncached weights, such as the FSDP2-managed ep1 experts, are not compiled. They quantize on every call through the format's fused kernel, or eagerly on a GPU older than that kernel needs ([Low-Precision MoE](low-precision-moe-kernels.md)).

## Chunked log-prob head

The chunked log-prob head compiles its tile math on CUDA, with one graph per direction that serves every tile. There is no fallback, so a compile failure raises. Its temperature, logit scale and softcap are Python floats traced as symbolic inputs, the case described in [Expert activations are not compiled](#expert-activations-are-not-compiled). `tests/cpu/kernels/test_head_logprob_tiles.py` checks each new value against the eager result on the C++ backend without a recompile, and `tests/gpu/kernels/test_chunked_logprob_precision.py` does the same on CUDA. [Chunked log-probs](../training-methods/async-grpo/performance.md#chunked-log-probs) explains what compiles a graph and covers the limit of 8 per tile function.

## Whole-model compilation (opt-in)

```yaml
torch_compile: true
torch_compile_mode: default
torch_compile_backend: inductor
```

The CLI form is `torchrun ... scripts/training/sft.py --torch_compile=true --torch_compile_mode=default`.

`torch_compile_mode` and `torch_compile_backend` are HF `TrainingArguments` fields, and the mixin's compile call (`_apply_torch_compile`) uses `default` and `inductor` when they are not set, so `reduce-overhead` (CUDA graphs) only runs when you set it explicitly. On an accelerate-managed launch, the mixin compiles in `__init__` before Accelerate's `prepare`. A single-process `prepare` does not compile again, but a multi-process DDP `prepare` wraps the model and compiles the DDP wrapper with its `TorchDynamoPlugin`, which takes the same `torch_compile_mode` and also resolves an unset one to `default`.

On the mixin-managed path, `DistributedTrainerMixin` compiles after FSDP wrapping, at the end of
`_configure_distributed_modes`, because compiling before FSDP fails once FSDP restructures the parameter layout. To
keep HF Trainer from compiling too early, the mixin clears Accelerate's `ACCELERATE_DYNAMO_*` env vars while
building its plain accelerator, then applies `torch.compile` itself and assigns both `self.model` and
`self.model_wrapped` (the training loop runs the latter).

Pipeline parallelism refuses `torch_compile`, because the schedule captures the stage module at setup, so a compiled
wrapper installed afterwards never runs ([PP rejected combinations](../parallelism/pipeline-parallelism.md#rejected-combinations)).

Compilation costs steps up front. `torch.compile()` returns immediately, and the first step compiles (6–15 s
on Qwen3-30B-A3B EP=2, against 4–5 s eager). Each rank recompiles for dynamic shapes when it first meets a
second sequence length, which costs a 2–7 s step each time. Under `reduce-overhead`, slow steps keep coming
after that (up to 2.4 s against a 1.5 s median), which does not happen in `default` mode, without CUDA
graphs.

## Benchmark results

The runs trained Qwen3-30B-A3B-Instruct-2507 (128 experts, top_k=8) on 2× B300 at EP=2, with sequence length 16384 and batch 1, in bf16 with FA4 and gradient checkpointing. Each took 20 steps with the first 5 excluded, so the recompiles fall outside the window. Each process runs one cell, a cell is the mean of 2–3 runs, and the spread is (max − min) / mean. All were measured on the Blackwell image, Halo 1.1.0 or earlier, with the [benchmark below](#running-benchmarks):

| Mode | Liger | Compile | Step (s) | tokens/s/GPU | Spread | Peak mem (GiB) |
|------|:-----:|:-------:|---------:|-------------:|-------:|--------------:|
| `neither` | OFF | OFF | 1.44 | 11,399 | 0.4% | 128.5 |
| `liger_only` | ON | OFF | **1.13** | **14,490** (+27%) | 0.0% | 126.6 |
| `compile_only` | OFF | `default` | 1.42 | 11,536 (+1%) | 0.4% | 126.9 |
| `liger_compile` | ON | `default` | 1.13 | 14,539 (+0.3% vs `liger_only`) | 0.5% | 149.8 |
| `compile_only` | OFF | `reduce-overhead` | 1.54 | 10,600 (−7%) | 5.4% | 126.9 |
| `liger_compile` | ON | `reduce-overhead` | 1.26 | 13,024 (−10% vs `liger_only`) | 7.5% | 135.8 |

Liger gives 27% more throughput with 2 GiB less memory. Compile adds 0.3% on top in `default` mode but takes 10% away in `reduce-overhead`, whose slow steps also make the result noisy (5–8% between identical runs, against ≤ 0.5% for every other cell). With Liger on, compile also raises peak memory by 9–23 GiB. These peaks are from warm-cache runs, and each compiled cell's first run, on a cold compile cache, peaked 14–37 GiB higher.

## Graph breaks

Compile fuses the spans between graph breaks (norms, projections), not across them:

- **DeepEP dispatch and combine** split the graph at every MoE layer.
- **Flash Attention** is opaque, so the compiler cannot fuse across it. Because FA4's `autograd.Function` and its CuTe DSL launcher do not trace, each FA4 call also breaks the graph.
- **Hyper-connection kernels** of GLM-5 Next and DeepSeek-V4 run under `torch.compiler.disable`, since they are already fused and tracing them would make the token count a graph input.
- **Gradient checkpointing** adds graph breaks where it is reentrant, and EP, CP and every MoE force `use_reentrant=True`. On a dense model outside EP and CP, the config's `use_reentrant` is used.
- **TP** does not break the graph. The TP linears and their collectives trace on their local shards. Once Halo retargets the replicated-grad hooks after transformers' `tp_plan` load, the rest of a dense decoder layer's DTensor dispatch compiles into aten ops plus functional collectives. transformers' own module-level backward hooks would break the graph.
- **CP (Ulysses)** adds no break of its own, as each exchange is a single `all_to_all_single` wrapped in an autograd function. Reentrant checkpointing, which CP forces, does break the graph.

## Compile caches at scale

Every DP and EP rank compiles the same graphs, and Inductor keeps them in `TORCHINDUCTOR_CACHE_DIR`, which defaults to `$TMPDIR/torchinductor_<user>` (`/tmp` when `TMPDIR` is unset). The launch recipe sets `TMPDIR="$D/tmp"`, so it already lands on the verified scratch volume. Each process compiles with up to 32 worker threads, so an 8-GPU node starts up to 256 compile workers at warm-up. On a large job:

- where `$D` is one NFS/Lustre directory shared by every node, point `TORCHINDUCTOR_CACHE_DIR` at a node-local directory, because the cache's file-locked writes on a shared directory put every rank of the job on the same few keys;
- set `TORCHINDUCTOR_COMPILE_THREADS` to the node's CPUs divided by its local ranks.

## Running benchmarks

`tests/gpu/profiling/benchmark_torch_compile.py` runs one cell of the Liger × compile matrix per process (`--mode neither|liger_only|compile_only|liger_compile`, required). Liger patches the model classes process-wide, so a second cell in the same process would inherit the first one's kernels. `--compile_mode` picks the compile mode (default `default`, the trainer's fallback):

```bash
for mode in neither liger_only compile_only liger_compile; do
  torchrun --nproc_per_node=2 \
      tests/gpu/profiling/benchmark_torch_compile.py --model qwen3-30b-a3b --ep 2 --seq 16384 \
      --steps 20 --warmup 5 --mode "$mode"
done

# the reduce-overhead rows: add --compile_mode reduce-overhead; 8-GPU: --nproc_per_node=8 --ep 8
```
