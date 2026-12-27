# torch.compile

On EP MoE, `torch.compile` gains at most 1%, and its `reduce-overhead` mode is slower than eager, so the trainer compiles in `default` mode when `torch_compile_mode` is unset. On Qwen3-30B-A3B at EP=2 with 16,384-token rows at batch 1, `default` mode gains 1% on its own and 0.3% on top of Liger, while Liger alone gains 27% ([Benchmark results](#benchmark-results)). At that shape, keep `torch_compile` off and [Liger kernels](liger-kernels.md) on.

[GPU Training Theory → What fusion does not help with](../reference/gpu-training-theory.md#what-fusion-does-not-help-with) explains what fusion does and does not help with.

## Expert activations are not compiled

Halo does not wrap any expert activation in `torch.compile`. Every GLU combine on the roster except Inkling 2's eager softcapped SwiGLU is a Triton kernel (`halo/kernels/fused_glu.py`), and its shape-dependent and numeric arguments are passed at runtime. These kernels are the plain SwiGLU / tanh-GELU pair, the clamped SwiGLU of DeepSeek-V4 and GLM-5 Next (`GluCombine.clamped_silu`), the post-activation clamp of Step-3.7 Flash (`GluCombine.clamped_silu(..., clamp_activated=True)`), and `GluCombine.gptoss`, which GptOss uses on the loop, grouped-GEMM and ETP paths alike.

If a combine takes a bound (or `alpha`) as a Python float and is compiled with `torch.compile`, that float is re-traced as a symbolic input once the token count goes dynamic. From then on, the inductor C++ backend serves every later value from the first graph, so the clamp is silently wrong in every layer after the first.

The clamped combines are latched into `_fused_glu_mul`, the GLU-combine seam that all of the base expert paths read. Under DeepSeek-V4, the combine is only armed if the activation of the block probes as exactly SiLU. Otherwise, it falls back to the family's eager clamped GLU. Step-3.7 performs the same probe, but only for a layer with a finite `swiglu_limit`. Its unclamped layers run the plain fused SiLU combine. For GLM-5 Next, the clamp-then-SiLU is hardcoded into the expert structure, so the combine runs unconditionally there.

The EP routing sort is also not compiled. The counting sort in `halo/kernels/moe_route_sort.py`, which is used by every grouped-GEMM path on CUDA, is marked with `torch.compiler.disable`, so a compiled EP layer has a graph break there. The three Triton kernels that make up the sort are already fused, and tracing the sort would turn the dispatch's host-side receive counts, which size the sort, into graph inputs that change every step.

The quantize-dequantize round trip of the cached EP expert weights is compiled for the power-of-two-scale formats, mxfp8 and mxfp4. If the compilation fails, this falls back to eager for the rest of the run. Any other error propagates. With nvfp4, a GPU that runs the fused kernel uses it, and other GPUs run eagerly.

Weights that are not cached, such as the FSDP2-managed ep1 experts, are not compiled. They are quantized on every call. This happens with the fused kernel of the format, or eagerly if the GPU is older than that kernel needs ([Low-Precision MoE](low-precision-moe-kernels.md)).

## Chunked log-prob head

The chunked log-prob head compiles its tile math on CUDA, with one graph per direction that serves every tile. There is no fallback, so a compile failure raises. Its temperature, logit scale and softcap are Python floats traced as symbolic inputs, the case described in [Expert activations are not compiled](#expert-activations-are-not-compiled). `tests/cpu/kernels/test_head_logprob_tiles.py` checks each new value against the eager result on the C++ backend without a recompile, and `tests/gpu/kernels/test_chunked_logprob_precision.py` does the same on CUDA. [Chunked log-probs](../training-methods/async-grpo/performance.md#chunked-log-probs) explains what compiles a graph and covers the limit of 8 per tile function.

## Whole-model compilation (opt-in)

```yaml
torch_compile: true
torch_compile_mode: default
torch_compile_backend: inductor
```

The CLI form is `torchrun ... scripts/training/sft.py --torch_compile=true --torch_compile_mode=default`.

`torch_compile_mode` and `torch_compile_backend` are HF `TrainingArguments` fields. The mixin's compile call, `_apply_torch_compile`, uses `default` and `inductor` when they are not set, so `reduce-overhead` (CUDA graphs) only runs if you set it explicitly.

On an accelerate-managed launch, the mixin compiles in `__init__`, before Accelerate's `prepare`. `prepare` does not compile again on a single-process launch, but on a multi-process DDP launch it wraps the model and compiles the DDP wrapper with its `TorchDynamoPlugin`, which takes the same `torch_compile_mode` and also resolves it to `default` if it is not set.

On the mixin-managed path, `DistributedTrainerMixin` compiles the model after FSDP-wrapping it, at the end of `_configure_distributed_modes`. The other order fails once FSDP restructures the parameter layout. HF Trainer would compile too early, so while `DistributedTrainerMixin` builds its plain accelerator, it clears the `ACCELERATE_DYNAMO_*` environment variables that Accelerate reads, and then calls `torch.compile` itself and assigns both `self.model` and `self.model_wrapped`. `self.model_wrapped` is what the training loop runs.

`torch_compile` is refused together with pipeline parallelism. With pipeline parallelism the schedule captures the stage module at setup time, so if a compiled wrapper is installed afterwards, it never runs (see [PP rejected combinations](../parallelism/pipeline-parallelism.md#rejected-combinations)).

Compilation makes the first steps slower. `torch.compile()` returns immediately, but the model is compiled in the first step, which takes 6–15 s on Qwen3-30B-A3B EP=2, compared to 4–5 s in eager mode. When a rank first sees a second sequence length, it recompiles to support dynamic shapes, which costs a 2–7 s step each time. With `reduce-overhead`, slow steps also keep coming after that, up to 2.4 s, compared to a 1.5 s median. That doesn't happen with the `default` mode, since that does not use CUDA graphs.

## Benchmark results

All of these runs trained Qwen3-30B-A3B-Instruct-2507 (128 experts, top_k=8) on 2× B300 at EP=2, with sequence length 16384 and batch 1. They used bf16, FA4 and gradient checkpointing. Each run did 20 steps, and the first 5 are excluded, so the recompiles don't count.

Each process runs one cell. A cell is the mean of 2–3 runs, and the spread is (max − min) / mean. The runs were all measured on the Blackwell image, on Halo 1.1.0 or earlier, with the [benchmark below](#running-benchmarks):

| Mode | Liger | Compile | Step (s) | tokens/s/GPU | Spread | Peak mem (GiB) |
|------|:-----:|:-------:|---------:|-------------:|-------:|--------------:|
| `neither` | OFF | OFF | 1.44 | 11,399 | 0.4% | 128.5 |
| `liger_only` | ON | OFF | **1.13** | **14,490** (+27%) | 0.0% | 126.6 |
| `compile_only` | OFF | `default` | 1.42 | 11,536 (+1%) | 0.4% | 126.9 |
| `liger_compile` | ON | `default` | 1.13 | 14,539 (+0.3% vs `liger_only`) | 0.5% | 149.8 |
| `compile_only` | OFF | `reduce-overhead` | 1.54 | 10,600 (−7%) | 5.4% | 126.9 |
| `liger_compile` | ON | `reduce-overhead` | 1.26 | 13,024 (−10% vs `liger_only`) | 7.5% | 135.8 |

Liger gives you 27% more throughput while using 2 GiB less memory. Compilation on top of that gives you 0.3% more throughput in `default` mode, and in `reduce-overhead` mode it costs you 10%. In `reduce-overhead` mode there are also slow steps, so the measurement is noisy and you can see a 5–8% difference between identical runs, while every other cell is within 0.5%. Compiling also increases peak memory usage when Liger is on, by 9–23 GiB.

The peak memory numbers here are from warm-cache runs. The first run of each compiled cell, when the compile cache is cold, peaked 14–37 GiB higher.

## Graph breaks

Compile fuses the spans between graph breaks (norms, projections), not across them:

- **DeepEP dispatch and combine** split the graph at every MoE layer.
- **Flash Attention** is opaque, so the compiler cannot fuse across it. Because FA4's `autograd.Function` and its CuTe DSL launcher do not trace, each FA4 call also breaks the graph.
- **Hyper-connection kernels** of GLM-5 Next and DeepSeek-V4 run under `torch.compiler.disable`, since they are already fused and tracing them would make the token count a graph input.
- **Gradient checkpointing** adds graph breaks where it is reentrant, and EP, CP and every MoE force `use_reentrant=True`. On a dense model outside EP and CP, the config's `use_reentrant` is used.
- **TP** does not break the graph. The TP linears and their collectives trace on their local shards. Once Halo retargets the replicated-grad hooks after transformers' `tp_plan` load, the rest of a dense decoder layer's DTensor dispatch compiles into aten ops plus functional collectives. transformers' own module-level backward hooks would break the graph.
- **CP (Ulysses)** doesn't introduce any graph breaks of its own, since each exchange is a single `all_to_all_single` wrapped in an autograd function. It does force reentrant checkpointing, though, and that does break the graph.

## Compile caches at scale

All DP and EP ranks compile the same graphs. Inductor keeps them in `TORCHINDUCTOR_CACHE_DIR`, which is `$TMPDIR/torchinductor_<user>` by default (`/tmp` when `TMPDIR` is unset). Because the launch recipe sets `TMPDIR="$D/tmp"`, the cache is already on the verified scratch volume. With up to 32 worker threads per process, an 8-GPU node starts up to 256 compile workers at warm-up. On a large job:

- If `$D` is one NFS/Lustre directory that all nodes share, set `TORCHINDUCTOR_CACHE_DIR` to a node-local directory. The cache uses file-locked writes, and on a shared directory they put every rank of the job on the same few keys.
- Set `TORCHINDUCTOR_COMPILE_THREADS` to the number of CPUs on the node divided by its local ranks.

## Running benchmarks

`tests/gpu/profiling/benchmark_torch_compile.py` runs one cell of the Liger × compile matrix per process, selected with `--mode neither|liger_only|compile_only|liger_compile` (required). It has to be one process per cell, because Liger patches the model classes process-wide, and a second cell in the same process would inherit the first one's kernels. The compile mode is selected with `--compile_mode`, which defaults to `default`, the trainer's fallback:

```bash
for mode in neither liger_only compile_only liger_compile; do
  torchrun --nproc_per_node=2 \
      tests/gpu/profiling/benchmark_torch_compile.py --model qwen3-30b-a3b --ep 2 --seq 16384 \
      --steps 20 --warmup 5 --mode "$mode"
done

# the reduce-overhead rows: add --compile_mode reduce-overhead; 8-GPU: --nproc_per_node=8 --ep 8
```
