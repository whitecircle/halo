# FP8 and FP4 low-precision compute

Mixed precision here means **bf16/fp32 master weights with low-precision (fp8/fp4) matmul compute**. Parameters, checkpoints and optimizer state are never stored in low precision. Only the GEMM operands are cast to a block-scaled format, for the forward and, on the native path under `lowp_backward_precision: fp8`, for the backward. The gradient flows back to the bf16/fp32 master (straight-through estimator). This is quantization-aware training (QAT): a run shows whether the model converges in fp8 or fp4, and it pairs with a block-scaled weight export.

**Train in bf16; it stays the default.** No low-precision path that Halo ships has beaten it on a whole training step.

At ep8 on 8× B300, the simulated path, which uses fake quantization and is the QAT oracle, ran at 0.10–0.45× bf16 with an eager activation round trip ([Why bf16 is the default](#why-bf16-is-the-default)). mxfp8 and mxfp4 round-trip activations in a single fused kernel, and simulated mxfp4 runs at 0.93–0.99× bf16 on 8× H200 at ep8 ([The simulated path](#the-simulated-path)). nvfp4 also has a fused round trip, but no whole step has been measured with it.

The MoE layer of the opt-in DeepGEMM adapter runs at 0.70–1.24× DeepEP bf16 at EP 4 when timed alone ([DeepGEMM](#deepgemm-the-native-fp8fp4-path)), but its whole step is unmeasured. The only faster whole step that has been measured, torchao MXFP8, was run in a test wrapper, its quality is unmeasured, and Halo has not adopted it.

`scripts/after_training/quantize_to_lowp.py` quantizes MLP and expert weights to block-scaled fp8 or fp4. Including their scales, a quantized weight takes 0.52 of its bf16 bytes as mxfp8, 0.27 as mxfp4 and 0.28 as nvfp4 (calculated). You can read these weights with `halo.kernels.lowp.quantization.dequantize`. Serving engines do not load Halo's manifest as-is, so use `--export_format compressed-tensors` to write the layout vLLM loads. This works for dense models and for MoE checkpoints that store one tensor per gated expert ([Serving the export with vLLM](#serving-the-export-with-vllm)). [GPU Training Theory → When low precision speeds training up](../reference/gpu-training-theory.md#when-low-precision-speeds-training-up) gives the roofline argument.

## The three paths

| Path | What it is | Speed | When used |
|------|-----------|-------|-----------|
| **bf16** | `F.grouped_mm` (MoE) / `F.linear` (dense) | Baseline | Default; all production training |
| **Simulated** (fake-quant) | block-scale quantize→dequantize→bf16 matmul, straight-through gradient | Whole step 0.10–0.45× bf16 with the eager activation round trip (fp8, mxfp4, 8× B300); mxfp4 with the fused round trip 0.93–0.99× (8× H200) | QAT numerics oracle: `lowp_precision: fp8\|fp4\|mxfp4`. Dense MLPs on any GPU; MoE experts on the grouped-GEMM path (SM90+). |
| **DeepGEMM adapter** (fp8, mxfp4) | DeepSeek's on-device-`m_indices` grouped kernel, real fp8/fp4 tensor cores | One MoE layer with the fp8 backward at 0.78–1.24× DeepEP bf16 on fp8 and 0.70–1.15× on mxfp4 (EP 4, B300); whole step unmeasured | `lowp_backend: native`; never auto-selected |

The `lowp_*` keys build one `LowpSpec` (`halo/kernels/lowp/spec.py`), which is passed in as `ParallelismConfig.lowp` and validated there, via `LowpSpec.validate`. `LOWP_RECIPES` maps each `lowp_precision` mode to the block-scaled `QuantFormat` it applies and the peak-FLOPS key that the MFU callback uses to score its native path. That key is `fp8` for both native modes, because native `mxfp4` multiplies an fp8 activation and runs at the fp8 rate. The EP layers, the dense linear and the export tool all read it.

The apply step is `apply_lowp_compute(model, lowp, *, expert_weight_cacheable)` (`halo/model_loading/parallel/lowp_compute.py`), which is called before FSDP in `load_distributed_model`. According to `lowp_apply_*`, it sets the expert quantization format on each EP layer (`set_lowp_compute`) and converts the dense projections. `lowp_keep_first_blocks` and `lowp_keep_last_blocks` exempt whole blocks. The block counting is done over the text backbone only, so that a vision tower's `layers.N` is not miscounted.

A dense projection is an `nn.Linear` named `gate_proj`, `up_proj` or `down_proj` that belongs to a feed-forward block or a shared expert. A feed-forward block is an `mlp`, `feed_forward` or `ffn` attribute, or the feed-forward `mixer` in Nemotron-H, and a shared expert is any attribute that a family spec declares as one. The function that decides this is `is_dense_mlp_projection` in `halo/kernels/lowp/spec.py`.

A projection with one of those names that is owned by anything else stays bf16, like attention, embeddings, `lm_head` and norms. This covers the attention gate `self_attn.gate_proj` of Muse Spark and Muse Glimmer, the `self_attn.o_proj.gate_proj` of Inkling 2, the message gates of Inkling-2-Mini, the compressor gates of DeepSeek-V4 and the router `mlp.gate.down_proj` of ZAYA.

In an EP layer, only the shared expert counts. If a shared expert holds raw weights instead of `nn.Linear` projections, as [Inkling-Small's](../models/inkling.md#ep-layer) does, it stays bf16 and the load logs a warning that names it.

The dense conversion happens in place. `LowPrecisionLinear.convert_` (`halo/kernels/lowp/linear.py`) changes the class of an existing `nn.Linear` (`linear.__class__ = cls`) and adds one attribute, so the module keeps the DTensor parameters and the `_is_hooked` marker that tensor parallelism put on it.

Under TP, a projection also has its own instance-level `forward`, the [local-shard forward](../parallelism/tensor-parallelism.md#local-shard-linears), which runs Colwise's and Rowwise's collectives as explicit c10d calls. This would shadow the `forward` of the new class, and the module would keep computing in bf16, so `convert_` refuses to convert a module that still has one. `apply_lowp_compute` strips it, converts the module, and puts the forward back around the low-precision matmul. For a style that the local-shard path does not cover, that is transformers' own forward. An instance-level `forward` that is not a TP-plan style raises.

## Why bf16 is the default

**Whole steps.** The table reports bf16 in tok/s/GPU and each arm as a ratio to bf16 on its own shape. The runs use 8× B300 at 4,096-token rows, with gradient checkpointing on and uniform token ids, on a 1.2.0 development build. The simulated columns time the eager activation round trip, although mxfp8 and mxfp4 use the fused one. The fused round trip's mxfp4 whole step on H200 is under [The simulated path](#the-simulated-path). The native columns time that build's adapter (DeepGEMM's Python casts, a bf16 backward), not the [current one](#deepgemm-the-native-fp8fp4-path):

| Shape | bf16 | simulated fp8 | simulated mxfp4 | native fp8 | native mxfp4 |
|---|---:|---:|---:|---:|---:|
| gpt-oss-20b ep8 b4 | 13,399 | 0.449× | 0.183× | 0.539× | 0.531× |
| Qwen3-30B-A3B ep8 b8 | 14,063 | 0.294× | 0.098× | 0.425× | 0.369× |
| Qwen3.5-35B-A3B ep8 b8 | 16,536 | 0.442× | 0.171× | 0.533× | 0.373× |

![Whole-step tokens/s per GPU as a ratio to bf16 on three EP8 shapes on 8× B300: simulated fp8 and mxfp4 with the eager activation round trip at 0.10–0.45× (simulated mxfp4 with the fused round trip runs at 0.93–0.99× on 8× H200, not charted) and native fp8 and mxfp4 on a 1.2.0 development build at 0.37–0.54×, all left of bf16 at 1.0. torchao MXFP8 reads 1.13× on gpt-oss-20b in a test wrapper, in its own row, quality unmeasured and not adopted](../assets/benchmarks/lowp_whole_step.png)

**Kernels.** A sweep on a single B300 timed each expert GEMM in isolation, both in the forward and with both gradients. Each was timed with the local expert counts, widths and rows per expert of gpt-oss-20b, Qwen3-30B and Qwen3.5-35B, using both uniform and skewed routing, which gives 94 cells in total, each repeated 3 times. An arm only counts as faster if its range is disjoint from bf16's and the difference is at least max(2%, 2× bf16's spread).

In this sweep Halo's simulated path and the adapter in the 1.2.0 development build are faster in 0 of the 94 cells. The sweep also timed three arms that are not part of Halo's training path:

- DeepGEMM's fp8 kernel is faster than bf16 in the forward in 59 of 94 cells. That ratio is for the GEMM alone and does not include the casts. At the shape of gpt-oss-20b ep8 b4, DeepGEMM's Python activation cast takes 2.66 ms, while the whole bf16 forward takes 0.86–0.89 ms and Halo's Triton cast takes 0.10 ms.
- DeepGEMM's bf16 kernels do not show a net gain over torch. Their forward and weight-gradient pair is 0.69–1.01× torch's for uniform routing, using the median per model and row count.
- torchao MXFP8 as a whole path is only faster at 16,384 rows per expert, where it reads 1.08–1.30× on gpt-oss-20b and 0.90–1.07× across Qwen3-30B's GEMM pair. It is never faster on Qwen3.5-35B. `F.scaled_grouped_mm` refuses more than 32 groups, so it does not work for Qwen3-30B or Qwen3.5-35B at ep2, and its mxfp4 kernel failed to initialize on two wide cells.

**Where native's time goes.** bf16 takes 1,311 ms per step and native fp8 takes 2,424 ms, so native is 1,113 ms slower. These are the numbers for gpt-oss-20b at ep8, batch 4 with 4,096-token rows, using the adapter from the 1.2.0 development build, in a run that syncs the GPU around its timers.

The cast of the activations costs 392 ms, the cast of the weights costs 63 ms, the padding and un-padding costs 59 ms, and the combine wait costs 309 ms. The kernel saves 37 ms. There is another 327 ms left over, and about 300 ms of it is outside the EP spans and not attributed to anything. The backward GEMMs still run in bf16 at a cost of 114 ms either way.

So merely making the casts cheaper is not enough. If all of the casts and copies were free you would see native at about 1.08× (calculated).

![Waterfall from the 1,311 ms bf16 step to the 2,424 ms native fp8 step on gpt-oss-20b ep8 b4: activation cast +392, weight cast +63, padding and un-padding +59, expert kernel −37, combine wait +309, the rest +327](../assets/benchmarks/lowp_native_step.png)

**torchao MXFP8 as a whole step.** Through a test wrapper (torchao forward and input gradient, bf16 weight gradient), gpt-oss-20b at ep8, batch 4 and 4,096-token rows ran 1.133× bf16 over 3 repeats, with peak memory 0.9% higher. The two Qwen shapes above raised a GPU memory fault in that wrapper, at 16 and 32 local experts, and whether the kernel or the wrapper caused it is unresolved. Quality is unmeasured and torchao is not in the lock, so Halo has not adopted it. On the gpt-oss shape, lower EP and GC off, both of which Halo ships, gain more ([tables](throughput-benchmarks.md#gpt-oss-20b-8-b300)).

**Hardware.** `tcgen05` has no native bf16×fp4 mixed-input MMA. The only mixed-input modes are narrow×narrow (fp8×fp4), so a weight-only scheme (fp8/fp4 weight × bf16 activation) has to upcast the weight and then run the MMA at bf16 speed, and with that there is no gain above the bf16 ridge. A hand-rolled CuTe-DSL grouped kernel was measured at 0.03–0.31× of bf16 on Halo 1.1.0 or earlier, because the host launches paced the kernel, which was overhead-bound.

## Where the adapter closes on bf16

The number of rows per expert is `ep_size × tokens_per_rank × top_k / num_experts`. With 4,096-token rows that is 512–2048 rows at ep1 b1–b4 and 4096–16384 at ep8 b1–b4 for gpt-oss-20b (K=N=2880), and for Qwen3.6-35B (gate_up K2048 N1024, down K512 N2048) it is 256–1024 at ep2 b1–b4 and 1024–8192 at ep8 b1–b8.

The bf16 ridge on one B300 is about 210 FLOP/byte, which puts the crossover at 244 rows per expert for gpt-oss-20b, and at 301 and 427 for Qwen3.6-35B's gate_up and down (computed, [GPU Training Theory → When low precision speeds training up](../reference/gpu-training-theory.md#when-low-precision-speeds-training-up)). So, in the GEMM, most configurations are above their crossover.

The table gives forward time as bf16 ÷ adapter fp8, at 8 local experts on uniform routing. Each expert GEMM was timed alone on one B300 on the current adapter, 3 repeats. A ratio above 1.0 means the adapter is faster:

| K · N | 256 rows | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|-------|----|----|----|----|----|----|----|
| 4096 · 8192  | 1.03× | 0.92× | 1.10× | 1.44× | 1.56× | 1.71× | 1.95× |
| 4096 · 16384 | — | — | — | — | 1.55× | 1.73× | 1.94× |
| 2880 · 2880 (gpt-oss) | 0.99× | 0.83× | 0.79× | 0.81× | 0.88× | — | — |

These ratios include the adapter's Triton cast of the activations. The weight cast is cached once per optimizer step.

At K4096 N8192, the adapter's forward passes bf16 from 1,024 rows per expert (1.10×), and goes up to 1.95× at 16,384. With both gradients also in fp8, the forward and backward together read 1.40× at 2,048 rows per expert and 1.66–1.70× at 16,384.

At gpt-oss-20b's own width, the forward reads 0.79–0.88× for 512 rows per expert and up. The forward and backward together read 1.02× at 2,048 rows per expert and 1.07× at 4,096.

Longer rows also raise bf16 throughput, because they fill the expert GEMMs.

## The simulated path

The simulated path runs fp8/fp4 as block-scale fake quantization. It quantizes and dequantizes each operand, so the matmul sees the low-precision numerics, runs the bf16 matmul and passes the gradient straight through. It is the exact QAT oracle, but it does quantization work bf16 never does. The table times the forward of an expert grouped GEMM on one B300 (8 local experts, K=N=2880, uniform routing):

| rows per expert | bf16 | simulated mxfp8, weight cached | simulated mxfp8, no cache | simulated mxfp4 |
|-------|------|------|------|------|
| 256 | 80 µs | 322 µs | 2,810 µs | 658 µs |
| 4096 | 368 µs | 2,408 µs | 4,866 µs | 7,976 µs |

Weight quantization is the most expensive thing in the simulated path. If run eagerly, it takes 2.5 ms per call for a 133 MB expert weight, which is about 15 elementwise kernels. A per-step cache and compilation of the round trip reduce this cost.

**Per-step weight cache.** The expert weight is the same for all gradient-accumulation microbatches in an optimizer step, so it is quantized once per step (keyed on `weight._version`) and the quantized version is reused for all the microbatches. The fixed-shape weight round trip is also `torch.compile`d, which is about 6× faster and is bit-identical for the power-of-two-scale formats mxfp8 and mxfp4.

The nvfp4 weight is not compiled. The nvfp4 e4m3 scale is not a power of two, so the compiler would use a reciprocal multiply, which flips about 0.18% of elements at the block boundaries. This would cause the QAT forward to diverge from the eager checkpoint quantizer. nvfp4 uses the fused kernel below instead, which is bit-identical to the eager quantizer and keeps the relative error between QAT and inference at 0, except possibly on a sharded weight's blocks with a subnormal scale ([MX and NV formats](#mx-and-nv-formats)).

The cache covers the expert weights that the optimizer writes directly. Those are the plain EP parameters when `ep_group_size > 1`, whether from EP, expert TP or both, and the whole copies when `ep_group_size == 1` with `fsdp_shard_ep1_experts: false`.

Torch's fused AdamW doesn't increment `_version` when it writes to a parameter. Neither do bitsandbytes and `flashoptim`. Over these weights, the fused AdamW is the grouped `fp32_non_ep_params` build of the default `optim: adamw_torch_fused` when AdamWBF16 is off (`bf16_optimizer: false`, or `bf16: false`).

So when Halo caches the first weight, it registers a process-wide optimizer step post-hook that increments the counter of each cached weight that the stepped optimizer holds, regardless of which builder made that optimizer. The DeepGEMM cast cache below keys on the same counter.

`tests/cpu/kernels/test_weight_cache_invalidation.py` exercises both weight caches through the optimizer builds that run on CPU. From the grouped `fp32_non_ep_params` build it steps torch's fused AdamW over bf16 and fp32 expert banks, single-tensor AdamW, and a raw-pointer optimizer standing in for bitsandbytes. The remaining builds are grouped SGD, the eager path of AdamWBF16, Muon with torch stores in place of its Triton kernels, and the base Trainer's fused AdamW. It also exercises an EP layer, whose cache entries are on the Parameters the optimizer holds.

The test's other cases check that the hook advances the weights of a cache built after it registered, of a second optimizer and of a parameter group added after the first step. On GPU, `tests/gpu/kernels/test_lowp_ep_trainer.py` trains EP2 through the trainer under AdamWBF16 and, with `--optimizer adamw_torch_fused`, under the grouped fused AdamW, on both backends.

FSDP2-managed experts (the `ep_size==1` + `fsdp_shard_ep1_experts` default) are not cached. They are quantized on every call. FSDP2 pins the version counter of its unsharded parameter, so if you keyed a cache on it you would get the quantization from step 0 forever. The dense MLP linears and the fp32-master `weight.to(bf16)` copies (a new non-leaf tensor on every call) are not cached for the same reason.

On a single GPU, the experts are also quantized on every call at the `ep_size==1` default, even though FSDP2 does not wrap anything there.

You can disable the cache in the simulated path by setting `HALO_LOWP_WEIGHT_CACHE=0`. DeepGEMM's cast cache has no such switch. The simulated cache keeps a dequantized copy of each expert weight for the duration of the step, which costs memory under gradient checkpointing.

**Activation quantization.** Because the number of tokens after EP dispatch changes every step, an activation round trip that is compiled keeps recompiling until it eventually falls back to eager. So all three formats quantize activations with the fused kernels below, which don't require compilation. Eager activation quantization made the simulated expert GEMMs slow. With it, and with the weight cached and compiled, the median over the 94 cells above is 7× a bf16 expert GEMM forward for mxfp8 (21× uncached) and 22–23× for both fp4 formats.

**Fused round trip.** Fake-quantizing a CUDA tensor to mxfp8, mxfp4 or nvfp4 uses `fake_quant_triton` instead of the eager chain, with the kernel for the given format from `_FUSED_FAKE_QUANT`.

This applies to all activations, both operands of a dense lowp linear, the expert weights that are quantized on every call and nvfp4's cached weights. The kernel reads the tensor once and writes it once, independent of the token count, so it doesn't require compilation.

The fp4 kernels never pack, and round to e2m1 in registers. nvfp4's global scale requires the entire tensor, so it is performed in two launches. The first launch computes the abs-max of the tensor into a device scalar. The second is the block kernel, which derives the global scale from the scalar without a host sync.

If a tensor is blocked on another axis or is not contiguous, it is copied with that axis last, run through the kernel and then moved back, which costs an extra copy at peak. This covers the axis-1 expert weights of the FSDP2-managed ep1 path, which are quantized every forward. It also covers the cached EP expert weights of nvfp4, which go through `_round_trip` because nvfp4 cannot be compiled bit-identically.

The kernels for mxfp8 and nvfp4 require compute capability 8.9 or newer, because of Triton's fp8 type. The one for mxfp4 requires 8.0 or newer, because of the bf16 store. On GPUs older than that, the format runs eager.

The output of the kernels is bit-identical to the eager quantizer's on CUDA, so there is no switch. This holds even for NaN, inf, signed zeros and subnormal scales. On CPU, the results can differ because eager divides exactly.

To get the match on CUDA, eager MX scales a block by an exact power of two at every exponent, just like the kernels. The problem is that `exp2(-127)` is one ulp below 2^-127 on CUDA. So a tiny block (exponent -127) is multiplied by 2^127 instead of divided by `exp2(-127)`, and a block that holds an inf (exponent 127) is halved and then multiplied by 2^-126 instead of by `exp2(-127)`.

The block exponent is `ceil(log2(amax / format_max))`. On CUDA, torch divides by the Python-scalar `format_max` as a multiply by its fp32 reciprocal, and the kernels do the same. On CPU, torch does an exact division, so for the few amax values where the two land on either side of a power of two, a CPU run (including a CPU export with `quantize_to_lowp.py`) picks the other exponent for that block.

Simulated mxfp4 is 0.99× bf16 for a whole step on gpt-oss-20b at batch 4, 0.94× on Qwen3-30B-A3B at batch 8 and 0.93× on Qwen3.5-35B-A3B at batch 4 (3 runs each on 8× H200, ep8, 4,096-token rows). The Qwen3-30B-A3B shape runs out of memory on 140 GiB in the first step with the eager activation quantization.

The simulated path is for checking that a run converges, not for production runs. Run a few hundred steps to confirm that the loss tracks bf16. If it is bf16 throughput you want, leave low precision off (`lowp_precision: bf16`).

## Activation precision

`lowp_activation_precision` picks the simulated GEMMs' activation operand, beside the weight format `lowp_precision`
picks. The weight path, its cache and the export do not change with it.

| `lowp_activation_precision` | Activations | `fp8` | `fp4` | `mxfp4` |
|---|---|---|---|---|
| `match` (default) | the weight's own format | W8A8 | W4A4 | W4A4 |
| `bf16` | unquantized | W8A16 | W4A16 | W4A16 |
| `fp8` | e4m3, one power-of-two scale per 1×128 block along K | refused | W4A8 | W4A8 |

Train the numerics the model is served with. On Hopper, vLLM serves both fp4 compressed-tensors exports weight-only
(nvfp4 as `NVFP4A16`, mxfp4 through Marlin), so `bf16` trains exactly the served forward, while `match` spends capacity
on activation noise the server never applies. `fp8` trains what native DeepGEMM's mxfp4 kernel computes, an fp8
activation against the fp4 weight.

Measured on LFM2.5-8B-A1B: SFT at EP2 to 16.5M tokens (504 steps), three seeds per arm, 8× H200, each run exported as
compressed-tensors and scored through vLLM 0.32.0 (weight-only on Hopper) on 256 held-out UltraChat rows. The served
gap to the same seed's bf16 run, in mnat per assistant token, mean of the three seeds:

| Training | nvfp4 | mxfp4 |
|---|---|---|
| bf16, then the export (PTQ) | +5.26 | +8.31 |
| `match` (W4A4) | +4.25 | +7.08 |
| `bf16` (W4A16) | +3.85 | +5.51 |
| `fp8` (W4A8), served weight-only | | +5.65 |

`bf16` serves better than `match` on every seed, by 0.1 to 0.7 mnat in nvfp4 and 1.4 to 1.8 mnat in mxfp4, with a paired
standard error of about 0.3 mnat per gap. The bf16 runs themselves spread 1.4 mnat across seeds, and only the mxfp4 gain
reaches that, on two seeds of three. In each run's own forward the `bf16` runs sit 3.7 (nvfp4) and 5.7 (mxfp4) mnat above
bf16, against 9.3 and 21.1 for `match`: the served gap of a `bf16` run is the gap it trained at.

The `fp8` cast is DeepGEMM's: each 1×128 block scales by `2^ceil(log2(max(amax, 1e-4) / 448))`, built from the exponent
bits of the rounded quotient as the native path's `cast_rows_to_fp8` builds it (`halo/kernels/lowp/activation.py`). It
is not mxfp8's cast: mxfp8 blocks by 32 and floors a block's amax at the smallest fp32 normal, so the two differ on
every near-zero block. `tests/gpu/kernels/test_lowp_activation_precision.py` holds it bit for bit to
`cast_rows_to_fp8`, and to DeepGEMM's own `per_token_cast_to_fp8` where `deep_gemm` imports. Under `fp8` every
converted contraction must split into 128s, checked at load beside the weight's own block check.

`fp8` beside `lowp_precision: fp8` is refused, since it would only move mxfp8's activation blocks from 1×32 to 1×128.
`bf16` under `lowp_backend: native` is refused, since the native kernels cast the activations themselves. On DeepGEMM
(`moe_backend: deepep`) the native path takes `match` or `fp8`, which run the same 1×128 fp8 cast, `match` alone under
`lowp_precision: fp8`. Under `moe_backend: mok` the native path runs MoK's MXFP8 kernels, 1×32 blocks on both operands,
and MoK takes no other low precision on the experts, so `match` is the only mode there and means that MXFP8 cast.

Every save of a low-precision run writes `lowp_training.json` with every `lowp_*` setting: `lowp_precision`,
`lowp_backend`, `lowp_backward_precision`, `lowp_activation_precision`, `lowp_apply_dense_mlp`, `lowp_apply_moe_experts`,
`lowp_keep_first_blocks` and `lowp_keep_last_blocks`, and the run's `moe_backend`, which picks DeepGEMM's or MoK's
native kernels. A resume under other values is refused before the model loads
(the training scripts check as they resolve the resume), and the trainer checks again before it
restores the checkpoint, since the resume would go on training a different function under the restored optimizer
state. A change of `moe_backend` is refused only between two native runs, as a simulated run computes the same function
on either. A checkpoint without the file (a bf16 run, or one
saved before the record existed) resumes as it is. `quantize_to_lowp.py` refuses an export whose scope flags
disagree with the record, and copies its `activation_precision`, `backend` and `moe_backend` into the manifest's `scope`
([QAT → low-precision inference](#qat--low-precision-inference)). A model merge, an adapter merge
(`merge_peft_adapters.py`) and a vocabulary patch drop the record with the resume state, as their output is not the
weights it describes.

## DeepGEMM: the native fp8/fp4 path

Native fp8/mxfp4 uses the Blackwell grouped block-scaled kernels from **DeepGEMM** ([deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)), DeepSeek's GEMM library, through `halo/kernels/lowp/deepgemm.py`. A fixed-layout grouped kernel rebuilds the per-expert layout on the host every call. DeepGEMM instead resolves the expert for each row on the device, using a single int32 `m_indices[M]` in the tile scheduler, and launches one JIT-compiled kernel, which is cached to disk.

The activation and gradient casts, and the two weight casts (FP8 128×128 and MXFP4 1×32), are Triton kernels in `halo/kernels/lowp/deepgemm_cast_triton.py`. They are bitwise-identical to the reference casts from DeepGEMM, for finite activations and weights. The token casts read through the 128-row expert layout, so no padded bf16 copy is built. The weight casts read the `[E, K, N]` bank in place.

Since the routing sort of an EP layer has already put each expert's rows in whole 128-row segments (see [Grouped GEMM](grouped-gemm.md)), every GEMM reads the sorted tokens and writes the input for the next op directly, without reading back from the device. The projections of one expert FFN share one row layout, and gate and up share one activation cast.

The per-step cache holds the cast of each bank next to its 2-byte bf16 master. That costs 1.0 byte per parameter with FP8, 0.6 with MXFP4 (including the scales), and both with `mxfp4` plus the fp8 backward.

For one layer of DeepSeek-V3's experts on EP 4 (64 local experts, 5.3 GiB of bf16 banks per rank), the casts are 2.6 GiB under `fp8` and 4.3 GiB under `mxfp4` with the fp8 backward. A step of that layer at 4,096 tokens per GPU peaks at 15.0 GiB under `fp8` and 16.6 GiB under `mxfp4`, vs. 12.0 GiB for bf16. The peaks at 16,384 tokens are 20.4, 22.0 and 16.5 GiB.

A NaN or inf weight in the MXFP4 cast is flagged by the cast itself, and one host read after each forward of the last converted layer raises and names the weight. The read is on that layer because a PEFT wrapper skips the model's own hooks. The read happens once per forward, but if you use gradient checkpointing, the backward recomputes that layer, so you get two reads per step.

The raise is only on the rank that holds the weight. Its EP peers wait in their next collective until it times out ([DeepEP timeouts](../infrastructure/deepep.md)).

Native fp8 with the fp8 backward runs at 0.78–1.24× DeepEP bf16 on one MoE layer, forward and backward through Halo's EP layer at EP 4 on B300, with DeepEP dispatch and the expert weights cast every step. It reaches 1.24× on DeepSeek-V3's 2048-wide experts at 16,384 tokens per GPU and 0.92× on Qwen3-30B-A3B's 768-wide ones. With the weights cast every step it is faster than bf16 on DeepSeek-V3's shape from 4,096 tokens per GPU (1.06×) and from 8,192 tokens per GPU on a 3072-wide shape of 32 experts (1.10×). With the casts cached, that second shape is faster from 4,096 tokens per GPU too (1.05×).

Native mxfp4 with the fp8 backward is not faster than fp8. It is the same speed when the weight casts are cached, and it is 0.70 to 1.15× the speed of bf16 when they are not cached and must be recomputed every step, because then every bank is cast twice.

Its forward differs from that of fp8, so the numerics and the memory that the cache takes differ too, but the speed does not.

The native path is never chosen automatically. If you set `lowp_backend: native`, all the grouped expert GEMMs in a converted block use the native path, and a shape that the kernel rejects raises. The blocks in `lowp_keep_first_blocks` and `lowp_keep_last_blocks` are not converted and stay bf16.

If you set `moe_backend: mok`, the native setting uses [Mixture-of-Kittens' MXFP8 kernels](../parallelism/expert-parallelism.md#mixture-of-kittens-backend) instead.

There is no native kernel for the dense MLP projections, so you must set `lowp_apply_dense_mlp: false` and keep `lowp_apply_moe_experts: true`.

`fp8` and `mxfp4` have a native path. `fp4` (nvfp4) and `bf16` have none and are refused at config time.

- `fp8` uses DeepGEMM's fp8 grouped kernel with DeepSeek's UE8M0 recipe: 1×128 groups for the activation, 128×128 blocks for the weight. Forward rel is about 0.038 relative to bf16.
- `mxfp4` multiplies an FP8 activation (1×128) by an MXFP4 weight (1×32, UE8M0). Forward rel is about 0.12 relative to bf16. The weight cast rounds e2m1 ties to even, so the native weight is identical to simulated `mxfp4`'s except in blocks where the largest element is below 1e-4. In that case DeepGEMM floors the scale. Simulated `mxfp4` is 4-bit on both operands, while the native path is 8-bit on the activation, so the numerics of the two backends are different. The adapter also zero-pads K to a multiple of 256 (2880 to 3072), which does not change the product.
- By default the backward is in bf16, and runs on `F.grouped_mm`. Only the native path supports `lowp_backward_precision: fp8`. Setting it to `fp8` makes both gradients run on DeepGEMM. The dgrad uses DeepGEMM's kernel for the 128×128 FP8 weight and 1×128 gradient tiles (`m_grouped_fp8_gemm_nt_contiguous`, which reads the operand of the forward's `m_grouped_fp8_gemm_nn_contiguous` in N-major order). The wgrad uses DeepGEMM's kernel for 128×1 token tiles of the gradient and the activation (`k_grouped_fp8_gemm_tn_contiguous`, fp32 accumulation, at most 128 experts per call). It is written without an accumulator into an unfilled output, and experts with no rows get zeros.

    With `fp8`, the dgrad reuses the cast from the forward, as long as the weight is cached. If not, as with FSDP2's weight at `ep_size: 1` or the bf16 copy of an fp32 master, the dgrad casts the weight again.

    With `mxfp4`, the dgrad casts an FP8 copy of the weight, which is cached per step next to the MXFP4 copy. So the forward and the dgrad run on two different quantizations of the same weight, MXFP4 1×32 and FP8 128×128, respectively.

    The gradient casts scale each group by its own largest element, instead of flooring it at 1e-4 as the reference casts do. Under that floor, the gradients of a mean-reduced loss would round to subnormals or zero in fp8.

    DeepGEMM compiles a second weight-gradient kernel once a call has an average of 2,048 or more rows per expert (4,096 for an fp32 gradient). The layer warm-up also compiles this kernel (`warm_fp8_wgrad`).

    With either forward, each gradient is within fp8's error of bf16 (rel ≈ 0.038 with the fp8 forward). The master dtype, either bf16 or fp32, is preserved.

    The gradient path is the precision-sensitive one in the low-bit training literature (NVFP4 applies stochastic rounding to gradients only, see [arXiv 2509.25149](https://arxiv.org/abs/2509.25149)). So the fp8 backward is opt-in. Both kernels only take e4m3 because DeepGEMM has no e5m2 operand.

The `deep_gemm` package is required for the native path, and only ships in the **Blackwell** image. The kernels used are the SM100 block-scaled grouped ones. Every EP layer refuses `lowp_backend: native` at load if `deep_gemm` is not installed (this includes the Hopper image), unless `moe_backend: mok` is used to compute the experts. This check is on whether the package is installed, not on the GPU.

An EP layer also refuses a version of `deep_gemm` that is below 2.8.2, or that does not parse as dotted integers. A repository mounted into an earlier Blackwell image finds such a build. That build leaves part of the fp8 weight gradient unwritten and also rounds the MXFP4 cast differently, so rebuild the image with `make build-blackwell`.

Expert TP is refused with the native path at config time. FSDP2-managed experts (`ep_size: 1`) are cast every call, as they are on the simulated path.

DeepGEMM officially targets SM90 (Hopper) and SM100 (B200/GB200). It JIT-compiles for the family target of the device it is running on. The target is `sm_100f` on a B200 and `sm_103f` on a **B300**.

## Frozen expert banks

Set `frozen_quantized_experts: true` and each rank holds its slice of the packed NVFP4 or MXFP8 experts from a release, in the layout it ships in, and uses it as a frozen LoRA base. Each time an expert GEMM runs in the forward pass, the bank is dequantized into bf16, and then dequantized again in the backward pass. No bf16 copy is kept in between, and no gradients flow into the banks (`FrozenExpertBank` in `halo/kernels/lowp/frozen_bank.py`).

This is not QAT. It uses the release's own precision, and it works with the releases of [Inkling 2](../models/inkling2.md#frozen-quantized-experts), including Inkling-2-Mini, and [Muse Spark's NVFP4 release](../models/muse-spark.md#nvfp4-release).

**Requirements**, all of which are enforced at config time:

- `expert_parallel_size` ≥ 2 and `expert_tensor_parallel_size: 1`. A bank is only sliced on the expert axis, so each expert-TP rank would have to hold the full FFN width.
- `ep_lazy_loading: true` and `merge_expert_lora_on_save: false`.
- `use_peft: true`, with a LoRA target that is not part of the routed experts.
- `lowp_precision: bf16`, or `lowp_apply_moe_experts: false`. A bank's GEMM reads the packed weights, so the fake quantization of the experts would never run. Inkling 2, Inkling-2-Mini and Muse Spark do not have a dense MLP or shared expert outside of their banks, so the second option would leave nothing to convert, and the load refuses it. Use `lowp_precision: bf16` on those models.

`reject_unsupported_model` also refuses three other cases, which it checks in `config.json` before the process groups start:

- `frozen_quantized_experts` on a family whose EP layer doesn't hold banks.
- Expert LoRA targets on a family that declares `frozen_expert_lora_refusal` (Muse Spark).
- With the option off, a release that only banks can hold. Its family declares slots for the `quant_method` named in its `quantization_config`, and no transformers conversion for its model types dequantizes the experts. Without this check, transformers would skip the quantization with a warning and cast the packed codes by value, or fail on their shapes after reading the checkpoint. Inkling-2-Mini's release has such a conversion and loads as bf16.

Any other load of such a release (a frozen reference or teacher, the reward scorer or a checkpoint tool) is refused before it reads a weight, and the error on a model load names this option ([Checkpoints → Quantized checkpoints](../reference/checkpoints.md#quantized-checkpoints)).

**Declaring a release layout.** The family spec lists one `FrozenExpertSlot` per projection in `frozen_expert_slots`. A slot names the live weight, the release's stem and the sidecar scheme the release writes:

- Each scheme names the `quant_method` its release declares (`modelopt` for both).
- `AMAX_DENOMINATOR_SIDECARS` (Inkling 2) reads `_scale` block scales into transformers' `_scale_inv` target, and the global scale as `_amax` over a scalar `_outer_scale_denominator`.
- `MODELOPT_SIDECARS` (Muse Spark) reads `_weight_scale` block scales and the global `_weight_scale_2` as stored. It does not read `_input_scale`, a static activation scale, and the planner does not load or report it.

The family's EP layer lists `EPFrozenBankMixin` (`halo/distributed/expert_parallel/moe_layer/frozen_banks.py`) ahead of its base. That mixin sets `SUPPORTS_FROZEN_BANKS`, and `frozen_bank_families()` unions that flag for the config gate and the lazy gate.

**Loading.** Before the lazy plan runs, `apply_frozen_bank_slots` (`halo/model_loading/parallel/frozen_experts.py`) replaces each meta expert container's bf16 weights with buffers sized from the safetensors headers. Each rank loads only its expert rows, and every buffer keeps the dtype it was stored in.

- If the release stores the projections of a container as floats (BF16, F16 or F32), the container keeps its parameters and uses the bf16 expert path.
- A container that holds both packed and float projections is refused. A checkpoint that holds no packed container is refused too.
- An NVFP4 bank's global scale is either per expert, `[E]`, or per expert and row group, `[E, G]`. The `G` groups have equal numbers of rows, in order. ModelOpt's fused gate/up stores one global scale per half, and each row's block scales are multiplied by their own row group's global scale.

**Gathers and export.** A frozen layer refuses every expert gather, whether for a merged save, weight sync or a gathered export. The check reads the layer's kind, which every rank shares, so all ranks raise before a collective. The bank buffers are non-persistent, so checkpoints never contain them, and every load reads them from the release.

A run saves its adapters, which you can use to resume a Halo run. `merge_peft_adapters.py` merges an adapter whose rewritten tensors are stored as floats in the release (attention) and refuses one that rewrites a packed tensor ([Streaming merge](peft.md#streaming-merge)). The page for each family says what can serve its adapters. MFU and S-MFU count the banks as frozen expert weights.

On CUDA, a bank whose input width `K` is a multiple of 256 is dequantized in a single fused Triton kernel, `dequantize_bank_triton` (`halo/kernels/lowp/dequant_triton.py`). It produces bit-identical output to the eager `dequantize`. The kernel requires SM 8.9 or newer, because both formats' kernels load e4m3, which Triton doesn't lower on older GPUs. `supports_fused_dequant` checks all three conditions: CUDA, `K`, and the GPU.

The kernel reads a row's global scale at `row // (N / G)`, so a per-expert scale is the case `G = 1`. A bank on CUDA at any other `K`, or on an older GPU, uses the eager path, and logs one warning per format and `K`. A bank on CPU is always eager.

The kernel has one binary per format and `K`. The load-time warm-up (`warm_attention_kernels`) compiles these on every rank behind its barrier, so no rank compiles one between a dispatch and its combine. The kernel's timings are under [Inkling 2 → Measured](../models/inkling2.md#measured) and [Muse Spark → NVFP4 release](../models/muse-spark.md#nvfp4-release).

## MX and NV formats

A block-scaled format is defined by the type of its elements, the type of its scales and the block size.

MX (OCP Microscaling) uses one power-of-two `e8m0` exponent for every block of 32 elements. That scale is coarse, but it is also cheap and exact, so the simulated weight round-trip compiles bit-identically.

NV (`nvfp4`) is more accurate. It uses finer `e4m3` scales, one for every block of 16 elements. But dividing by a scale that is not a power of two does not compile bit-identically, so the weight round-trip for NV uses the fused kernel instead of a compiled one.

In all the simulated formats a NaN weight remains NaN. An MX block with a NaN amax takes the `0xFF` NaN code from the `e8m0` specification. Without it, `e2m1`, which has no NaN encoding, would decode the poison as a finite block of `format_max × 2^-127`, and a diverged run would be reported as near-zero weights.

`nvfp4` propagates NaN values through its `e4m3` block scale and its fp32 global scale. The native mxfp4 cast has no such code. A NaN element keeps its group's scale and gets a finite non-zero code, and an inf gets one under a 2^127 scale. The only thing guarding against this is the cast's flag, so a non-finite expert weight raises after the last converted layer in that forward. `quantize_to_lowp.py --verify` refuses to export a checkpoint that contains an inf or NaN, rather than writing a corrupt one.

`nvfp4` uses two levels of scale. First, a per-tensor fp32 global scale brings the amax of the tensor up to `e4m3`'s maximum. Second, each block has an `e4m3` scale that is relative to the global scale. If this were an absolute `e4m3` scale, it would underflow to zero for any block with an amax lower than `5.86e-3`, which is `E2M1_MAX ×` half of `e4m3`'s smallest subnormal, and the whole block would be quantized to zeros without any error. This threshold covers residual-scaled `down_proj` init, which is `0.02/√(2L)`.

The global scale is rounded up to a **power of two**. Under this rule, the `e4m3` rounding is invariant to the global scale, as long as the block scale is in the normal range of `e4m3`.

As a result, an EP rank that quantizes its `[E/ep, …]` expert shard and `quantize_to_lowp`, which quantizes the gathered `[E, …]` checkpoint, produce bit-identical weights, even though the tensor amax is different.

This bit-identity holds for a block whose `e4m3` scale, under the larger, gathered global scale, is at least the smallest normal value of `e4m3`, which is `2^-6`. This corresponds to a block amax of at least `2^-14.8` to `2^-13.8` of the tensor amax, depending on how the global scale was rounded.

If the block scale is less than `2^-6`, it is subnormal and the rounding is done on an absolute grid. In this case, the shard and the gathered tensor can dequantize the block differently.

There is one exception: if the shard's global scale is equal to the gathered one, it matches on every block.

A tensor-parallel shard of a dense projection follows the same rule, because it is quantized against its own global scale.

MX does not need a second level, since `e8m0` spans `2^±127`.

| Format | Element | Scale | Block | Accuracy | Weight quant |
|--------|---------|-------|-------|----------|--------------|
| **mxfp8** (OCP MX) | e4m3 | e8m0 (pow-2) | 1×32 | best (fp8) | compiled |
| **mxfp4** (OCP MX) | e2m1 | e8m0 (pow-2) | 1×32 | coarsest fp4 | compiled |
| **nvfp4** (NVIDIA) | e2m1 | e4m3 + per-tensor fp32 | 1×16 | best fp4 | fused kernel |
| DeepGEMM native fp8 | e4m3 | UE8M0 (pow-2) | act 1×128, weight 128×128 | — | (native kernel) |
| DeepGEMM native mxfp4 | e2m1 (act fp8) | UE8M0 | act 1×128, weight 1×32 | — | (native kernel) |
| MoK native mxfp8 (`moe_backend: mok`) | e4m3 | e8m0 (pow-2) | 1×32, both operands and gradients | — | (native kernel) |

There are three formats you can use with `lowp_precision`, taken from `LOWP_RECIPES`. Decide which one to use based on your deployment target. `fp8` is mxfp8. `fp4` is nvfp4, which is the accurate fp4 format. Use it when you want to validate an nvfp4 deployment. `mxfp4` is the OCP fp4 format. Its scale is a power of two, which means that its cached weight quantization can be compiled bit-identically.

In the cache-hit steady state, all three formats use the fused kernels for activation quantization, so none of them uses the eager one. A simulated mxfp4 step then runs at 0.93–0.99× the throughput of a bf16 step on 8× H200. See the ep8 rows under [The simulated path](#the-simulated-path).

DeepGEMM's native recipes are even coarser. They use UE8M0 scales over 1×128 activation groups and 128×128 blocks for the fp8 weight, so use the simulated path when you need exact mx or nv numerics.

The published end-to-end gains of MXFP8 over bf16 are 1.13× on DeepSeek-V3 (256 GB300, Megatron Bridge), 1.22× on DeepSeek-V3 671B (TorchAO #4798) and 1.22× on GPT-OSS 120B (64 B300, across containers). With MXFP8 on the attention projections alone, the gain is 1.19× on DeepSeek-V3 671B (64 GB300, TorchTitan). NVFP4 is about 3% faster than MXFP8 on Nemotron 3 Super. With MXFP8 attention projections, NVFP4 gets to 1.34–1.37× on DeepSeek-V3. Pretraining with NVFP4 keeps about the last 15% of blocks in bf16 ([arXiv 2509.25149](https://arxiv.org/abs/2509.25149)).

The experts in the gpt-oss release are stored in MXFP4. The lazy EP and PP loaders in Halo decode these to bf16 when the model is loaded. Alternatively you can fine-tune from the BF16 mirror (`unsloth/gpt-oss-*-BF16`) ([GPT-OSS](../models/gpt-oss.md#configs)). bf16 with stochastic rounding is the lowest precision that the master weights are stored in ([BF16 Optimizer](bf16-optimizer.md)).

## QAT → low-precision inference

The simulated path is QAT. For every forward, the bf16 master weights are quantized to the block-scaled format, so after training you have weights that are accurate for that format at inference time. The native path uses different block layouts (in fp8, the weight is 128×128 and the activation is 1×128), so this export does not reproduce it.

To export, convert the checkpoint once:

```bash
python scripts/after_training/quantize_to_lowp.py \
    --input_dir  <large-volume>/checkpoints/my-model \
    --output_dir <large-volume>/checkpoints/my-model-mxfp8 \
    --lowp_keep_first_blocks 1 --lowp_keep_last_blocks 1 \
    --format mxfp8            # or mxfp4 / nvfp4
```

Pass the **scope** of the run in again. The flags `--lowp_apply_dense_mlp`, `--lowp_apply_moe_experts`,
`--lowp_keep_first_blocks` and `--lowp_keep_last_blocks` are the four config fields verbatim, at the config's
default values, and the boolean flags can be disabled with their `--no-` form. A negative window is refused, as
in training.

A run that trained in low precision saves its precision, scope and backend in `lowp_training.json`, beside its
weights. If any of the four flags disagrees with that record, the export is refused before anything is written,
because it would quantize other layers than training did. A checkpoint without the record is exported at the flags
you give. That is the case for a bf16 run, for a run from before the record existed, and for the output of a merge
or a vocabulary patch, which drops the record.

The `scope` in the manifest carries the record's `activation_precision`, `backend` and `moe_backend`. The last one
tells you whose kernel cast the activations under native `match`: DeepGEMM's fp8 1×128 under `deepep`, or MoK's
MXFP8 1×32 under `mok`.

Pass the precision flags of the run too, either `--bf16` or, if the run computed in fp32, `--no-bf16`. `--fp16` is refused, because training refuses `fp16: true` with a low `lowp_precision`.

If you don't pass any of these, the export reads them from the `training_args.bin` file of the checkpoint. Only the base Trainer save writes this file, and Halo's own savers don't. They handle every save that has EP layers, FSDP2, TP, CP, PP or an MTP head.

The `training_args.bin` file is a pickle, so it is only read under `--trust_remote_code`. If it doesn't unpickle, because the arguments class changed since the run or the file is damaged, the export stops, and the flags are the remedy.

If there is no such record and you don't pass a flag, a selection that was stored in bf16 exports as bf16. If it was stored in fp32, the export refuses it before writing anything, because an fp32 master is quantized from its bf16 copy under `bf16: true`, and directly under `bf16: false`.

The forward quantizes a copy of the master at that compute dtype, both in the expert GEMMs and for the bf16 copies of FSDP2's `param_dtype`. So the export rounds an fp32 master (a `checkpoint-N` from a run with `fp32_experts` or `fp32_non_ep_params`) to the compute dtype before quantizing it.

If a weight was saved in a dtype narrower than the compute dtype, such as the bf16 `save_model` export of a run that computed in fp32, the export refuses it before writing anything, because the save already rounded away bits that the forward quantized.

The manifest records the compute dtype as `compute_dtype`.

The export builds the model from the checkpoint's `config.json` on the meta device, without any weights, and
maps each of the stored keys to the live name that `from_pretrained` loads it into. So if the family uses
remote code, the export needs `--trust_remote_code`, which is on by default, since the model comes from a
local checkpoint. If the config from the checkpoint cannot be used to build the model, the export is refused.

The kept-block window is resolved by the same helper used for the conversion in training, over the number of
blocks in the text decoder of the model, as training counts them. So the exempted blocks are exported in bf16
exactly as they were trained, regardless of which blocks do not have any quantized weights, or what
`--include` narrows to. If you select a weight that is at or past that number of blocks (a stored MTP head in
the trunk's numbering), it is refused when you export with a window. Use `--exclude` to leave that weight out.

The numbering has to be unambiguous. If the selected weights contain two `layers.N` stacks, such as an MTP/draft head or a vision tower that the excludes don't catch, the export refuses the keep window and names both roots, because block `N` would mean two different blocks, and the window would hold back whichever one it matched. Narrow `--include`/`--exclude` to the text backbone, or export without a window.

The export writes block-scaled MLP and expert weights under Halo's own `block_scaled` manifest, and copies the attention, norm, embedding and bias weights unchanged.

What gets quantized on export is decided by the same two rosters that decided what QAT quantized.

A dense projection is any 2-D matrix whose live name is accepted by `is_dense_mlp_projection`, which is also the rule `apply_lowp_compute` converts by. This rule reads the live name, the name that `from_pretrained` loads the stored key into, so the hub spelling doesn't matter.

DeepSeek-V4's `ffn.shared_experts.w1` becomes a shared expert's `gate_proj`, and is exported quantized. LFM-2's dense `feed_forward.w1` stays named `w1` in the live model and is exported in bf16.

Attention gates, compressor gates and router projections that are named like MLP projections are also exported in bf16, as they were trained. Among them are Muse Spark's `self_attn.gate_proj`, Inkling 2's `self_attn.o_proj.gate_proj`, DeepSeek-V4's compressor `gate_proj` and ZAYA's `mlp.gate.down_proj`.

An expert weight is matched by its hub spelling against the family specs' declared expert layouts. A fused expert weight is matched by `HF_FUSED_EXPERT_KEYS`, the same names the sharded merge and the un-fuse tool read. An un-fused per-expert weight is matched against `gate_proj`/`up_proj`/`down_proj` or `w1`/`w3`/`w2`.

If training left the experts in bf16, pass `--no-lowp_apply_moe_experts` to declare them out of scope. A 3-D bank never takes the dense branch, so Step-3.7's `moe.gate_proj.weight` banks stay in bf16 there too.

Only one weight gets quantized at export time that no QAT forward ran: a stored MTP head. The training forward never runs the head, so its projections are quantized post-training from the master.

Before writing anything, the export refuses a MoE checkpoint whose experts match none of the roster's spellings (such as Inkling's hub names `experts.w13_weight` and `w2_weight`). It also refuses a 3-D bank under a spelling that no EP layer class declares as fused, such as Step-3.7's per-layer `moe.gate_proj` and `moe.up_proj` stacks. Writing them out as they are would put weights under a `quantization_config` that claims QAT parity.

Gathered saves write those hub spellings. So Inkling composites and Step-3.7 have no low-precision export of their experts.

Halo also excludes the vision tower and projector of a VLM from the quantization, because the dense conversion only happens inside the text backbone, so a quantized tower would run in a format that it was never trained in.

For fused 3-D expert banks, Halo uses the family spec of the text tower's type to get the contraction axis. This way, if you have a multimodal wrapper or a remote-code checkpoint, it is quantized on the right axis, and if you have a dense tower under a MoE family's spelling, it is exported as dense.

For 2-D `*.weight` matrices, the last axis is the one that is blocked. This agrees with the QAT forward, where the contraction axis of an `[out, in]` Linear is `in_features`.

A weight can only be quantized if its contraction axis is divisible by the block size. Otherwise the high-precision value is copied through, so the weight is not silently mis-blocked.

Before writing anything, the export also checks that each layer's fused GLU banks chain along the family's declared axis. That is, if you read along that axis, `gate_up_proj` must accept the width that `down_proj` returns, and must return twice the width that `down_proj` accepts. Swapping the axis breaks this, even if `down_proj` is square, as on gpt-oss where it is 2880×2880. `--verify` does not catch this, because a block-scaled round trip is accurate on any axis.

`--verify` reports the largest relative error of the dequantized round trip and raises if it is above the format's own error (mxfp8 0.08, nvfp4 0.25, mxfp4 0.35), naming the worst tensor. It does this before writing the index and `config.json`, so an export that is rejected does not load. This catches a non-finite weight, and a weight where the blocks pair outliers with elements that round to zero, which matters for a checkpoint that never trained in the format.

Halo refuses to export a source that already contains quantized weights. It does this before anything is written, based on the same claim that is used by every model load ([Checkpoints → Quantized checkpoints](../reference/checkpoints.md#quantized-checkpoints)). The claim is that the source has a `quantization_config` in its `config.json` (either a released model or a previously exported model), a float code below 16 bits, packed tensors next to a ModelOpt `hf_quant_config.json`, or a selected weight that is stored as integer codes. Read as values, those codes are a different model and their scales would be passed through as unknown tensors.

You can use `--include` to reduce the set of weights that are quantized, but not to add to it. `--exclude` replaces the default fence around the vision tower and the norms. `--output_dir` must be different from `--input_dir`.

For each quantized weight `<name>`, the export writes:

- `<name>.weight_packed`, which is `float8_e4m3fn` for mxfp8 and `uint8` holding two `e2m1` nibbles per byte for fp4. Beside it are `<name>.weight_scale`, one scale per block, and `<name>.weight_shape`, the original shape, which is needed because packing the fp4 data halves the contraction axis.
- `<name>.weight_global_scale`, only for nvfp4. It follows the compressed-tensors convention. It has shape `[1]` and holds `E4M3_MAX × E2M1_MAX / amax` rounded to a power of two, so that an element in the tensor is `code × weight_scale / weight_global_scale`. If a loader drops it, the tensor is read rescaled by up to `E4M3_MAX × E2M1_MAX`. If the weight is all zero, the file contains `1.0`, which is what compressed-tensors itself writes for such a tensor, and never the `+inf` that its amax would imply, which vLLM would propagate to every partition of a fused layer by taking the max. If a nonzero weight is too small for the scale to fit in fp32, the export refuses it.
- The contraction axis is per weight. It is taken from the `weight_axes` map in `quantization_config.json`, because fused 3-D experts are different depending on the model family (gpt-oss contracts on axis 1, the others on the last axis). The single `contraction_axis` in the manifest is used only as a fallback for weights that are not in that map.
- `quantization_config.json` carries a `scope` block recording what this export reproduced: `apply_dense_mlp`, `apply_moe_experts`, `keep_first_blocks` and `keep_last_blocks` (the `lowp_` prefix removed), and the resolved `kept_blocks` indices. The block also takes `activation_precision`, `backend` and `moe_backend` from the run's `lowp_training.json`, and each is `null` if there is no such file. Next to the block are `compute_dtype` and `merged_adapter`. For `block_scaled`, the entire manifest is also written into the exported `config.json` under `quantization_config`. For compressed-tensors, `config.json` has compressed-tensors' own config and the manifest only lives in the sidecar file.

The dequantized weight is bit-for-bit the weight the simulated QAT forward used. You can read it with `halo.kernels.lowp.quantization.dequantize`, which is the reference reader (its nvfp4 `global_scale` is the reciprocal of the one stored in the export).

The CPU tier instead decodes the export with readers written from the format definitions. It does this for every family in the tiny roster, at each scope, and it checks the result against the converted model. The tensors the export quantizes are exactly the tensors its conversion quantizes, and each decodes to that quantization (`tests/cpu/checkpoint/test_lowp_export_roster.py`).

Serving engines do not load this manifest as-is.

A merged LoRA adapter is the exception to this bit-for-bit match. During training the math is `Q(W)x + BAx`, where the adapter is kept in bf16 next to the quantized base. A merged checkpoint contains `W + BA`. The export quantizes that sum as a whole, so part of a small adapter delta is lost to rounding.

The export warns on a merged source that also has the adapter kept alongside the weights (`original_adapter_config/` from `merge_peft_adapters.py`, or `resume_adapter/` in a merge-on-save `checkpoint-N`), and it records `merged_adapter: true` with that caveat in the manifest note. The final `save_model()` of a `merge_expert_lora_on_save` run keeps neither, so its export has no such mark.

Instead of a merged checkpoint, export the base checkpoint that the run loaded and keep the adapter. That is the model that was trained. The base is quantized under the run's scope, and the adapter next to it is kept in bf16.

Use `--dequantized` to export a plain checkpoint instead. Each of the weights that would be quantized is then read back from its block-scaled form and stored under its own name, at the dtype of the source, without a manifest or a `quantization_config`. Under `--export_format compressed-tensors`, the read-back includes the gate/up scale sharing described below, so you get the values that vLLM decodes. A bf16 forward over this checkpoint is the same thing as serving the export with bf16 activations, which is what the [loss report](#calibrating-nvfp4-input-scales) scores. A weight whose dtype cannot represent its dequantized values exactly is refused. An fp16 source is refused before that, because every export refuses a weight that is stored narrower than the compute dtype that the QAT forward quantized from.

### Serving the export with vLLM

With `--export_format compressed-tensors`, the same weights are written in the layout that the compressors in compressed-tensors read, which is what vLLM's `compressed-tensors` quantization method loads. This layout refuses fused 3-D expert banks.

The default remains `block_scaled`, so that a checkpoint with such banks doesn't fail by default.

- mxfp8 stores unpacked `e4m3` data under `<name>.weight`. mxfp4 and nvfp4 store packed data under `<name>.weight_packed`. All three formats store `<name>.weight_scale`. nvfp4 also stores `<name>.weight_global_scale`. No format stores `weight_shape`.
- `config.json` contains the `quantization_config` that compressed-tensors writes for its MXFP8, MXFP4 and NVFP4A16 presets. The `re:` targets match exactly the modules that are quantized. MX declares dynamic input activations, because QAT quantizes both operands of the GEMM. nvfp4 is weight-only (NVFP4A16) by default, because an engine's W4A4 requires a calibrated static input scale. When `--calibration` names the directory that [the calibration pass](#calibrating-nvfp4-input-scales) wrote, the config is compressed-tensors' NVFP4 preset with activations quantized under the scales in it (W4A4). In that case, each quantized module also stores `<name>.input_global_scale` ([Exporting the scales](#exporting-the-scales)).
- vLLM treats a MoE expert as a single Linear for each `<experts>.<i>.<proj>`, so the export refuses a fused 3-D bank before writing anything. If your model family's hub checkpoint stores a tensor per expert (its spec's `per_expert_keys`), un-fuse the experts with `scripts/after_training/unfuse_moe_experts.py` first. If your model family's hub checkpoint is fused (gpt-oss, Gemma 4, Mistral 4, ZAYA, a bf16 Muse Spark), there is no compressed-tensors export for its experts, because the un-fuse tool refuses these families. vLLM loads gpt-oss's and Gemma 4's experts only when they are fused, and vLLM 0.32.0 has no registered class for Mistral 4, ZAYA or Muse Spark ([Which families each engine serves](../infrastructure/rollout-servers.md#which-families-each-engine-serves)). gpt-oss can only be served quantized from its release's own MXFP4 `<proj>_blocks` / `<proj>_scales` layout, which this export does not write. For these families, either serve in bf16 or keep `block_scaled` for Halo's own reader. Stock vLLM 0.32.0 has no registered `qwen4_moe` class. However, `halo:vllm-0.32.0` serves Qwen4's composite release through a source edit. A compressed-tensors Qwen4 export is unverified there.
- A gateless MoE (Nemotron-H, where the experts have up and down projections but no gate) has no compressed-tensors expert export either. vLLM 0.32.0 handles compressed-tensors MoE by reading a single quantization scheme from expert 0's gate, up and down projections. It looks up the missing gate as `None` and raises `All MoE projections need to have same quantization scheme`, so the export refuses before it writes anything. You can export the dense projections with `--no-lowp_apply_moe_experts`, but that only matches the run if the experts were left in bf16.
- vLLM applies a single quantization scheme to each fused layer, which is either a dense MLP's `gate_proj` and `up_proj`, or all three projections of an expert. If your `--include` or `--exclude` quantizes only part of a fused layer, the export refuses before it writes anything. A dense `down_proj` is not fused with anything.
- vLLM merges `gate_proj` and `up_proj` (an expert's `w1` and `w3`) into a single layer, and can decode nvfp4 under one global scale for the merged layer. A dense `gate_up_proj` uses the largest stored divisor, and most MoE backends use the gate's. QAT quantizes each projection with its own power-of-two global scale, so it is possible that they differ. The export writes each pair under the larger of the two global scales, and steps down the `e4m3` block scales of the other projection by the same power of two. This is exact, unless a scale that has been stepped down falls below the smallest normal `e4m3` value (2^-6) and is rounded to a subnormal. In that case, a served weight moves by at most half a subnormal step times the `e2m1` max, or about 2e-6 of the largest weight in the layer, which is far inside nvfp4's own error. Those scales are written rounded, the largest change is logged before the write, and the export refuses only if that change passes the `--verify` tolerance.

The layout targets vLLM 0.32.0, the release in `halo:vllm-0.32.0`. On Hopper its kernels for these formats run weight-only, so served logprobs track the quantized weights, not the QAT forward, whose activations are fake-quantized too, unless the run trained with `lowp_activation_precision: bf16` ([Activation precision](#activation-precision)). The CPU tier holds the written `quantization_config` to what that release's compressed-tensors serializes for each preset, recorded by `tests/common/compressed_tensors_presets.py` in the upstream image `Dockerfile.vllm` builds on. Once `Dockerfile.vllm` builds another vLLM release, that check fails until the record is taken again in that release's upstream image.

### Calibrating nvfp4 input scales

An engine that serves nvfp4 with quantized activations (W4A4) loads one static global scale for each quantized input, while the simulated forward takes it from each tensor it receives. `scripts/after_training/calibrate_lowp.py` measures these scales over a fixed draw of dataset rows and writes them to a directory of their own. `quantize_to_lowp.py --calibration` then writes them into a compressed-tensors nvfp4 export ([Exporting the scales](#exporting-the-scales)).

```bash
python scripts/after_training/calibrate_lowp.py <calibration>.yaml                        # one rank
torchrun --nproc_per_node=2 scripts/after_training/calibrate_lowp.py <calibration>.yaml   # two ranks, EP or DP
```

The config is an SFT one. The tool builds the SFT trainer through `build_trainer` of `scripts/training/sft.py` and runs that trainer's evaluation loop over the rows, forward only. So the checkpoint, the dataset rendering, `max_length` and the parallelism layout are loaded the same way an SFT run of the config loads them, and a MoE is calibrated under the expert parallelism that trains it.

The tool's own fields are in [CalibrationArguments](../reference/configuration-reference.md#calibrationarguments): `calibration_rows` is how many rows to draw from the tokenized train split, `calibration_seed` seeds the draw, `calibration_baseline` names an earlier pass to report this one against, and the `calibration_gptq_*` fields set [GPTQ rounding](#gptq-rounding). The result is written to `output_dir`.

- **Observed inputs.** With `lowp_precision: fp4`, this pass observes the input of all the modules in `lowp_computing_modules`, which is the roster that the `lowp_*` scope of your run produced. A converted dense projection is observed through a forward pre-hook. For an EP layer, the input to each projection in its grouped GEMM is handed over by the layer's `set_expert_input_observer`, and this happens before the fake-quant. The EP projections are named the way the layer stores its 3-D expert weights: `gate_proj`, `up_proj` and `down_proj`, or `gate_up_proj` and `down_proj` when they are fused. GptOss uses `gate_proj_gmm` and `up_proj_gmm` beside `down_proj`, whereas Nemotron-H uses `up_proj` and `down_proj`. The kernel warm-up is not observed, and the per-expert loop path refuses an observer. The forward that is run is the simulated W4A4 one, so the deeper layers are measured on the inputs they receive once the layers before them are quantized. With `lowp_precision: bf16`, no input range is recorded. The pass scores, and with `calibration_gptq_format` it also takes each in-scope weight's Hessian from that forward ([GPTQ rounding](#gptq-rounding)).
- **Statistics.** For each site, this pass records the largest absolute input and the number of tokens that reached it. For a dense projection, which is identified by its module name, there is a single value of each, and for an EP layer's `<layer>.<projection>` there is one of each per expert, in global expert order. Each rank fills in the values for its own experts, then one MAX and one SUM reduction are done across the ranks to get the totals. A NaN goes into the MAX as inf, so the non-finite refusal sees it no matter which rank it was on. All ranks derive the scales from the totals, so if a site is refused, all ranks raise.
- **Scale.** The `input_global_scale` is stored in the same way as the `weight_global_scale` in the export, as the reciprocal of `nvfp4_global_scale(amax)`, which is a power of two. With this scale, a block is quantized exactly the same as it would be under the scale the simulated forward would use itself, because the two scales differ by a power of two, which is absorbed by the `e4m3` scale of the block. There are two exceptions: if an input is more than `E4M3_MAX × E2M1_MAX` times that divisor, which is at least the calibrated abs-max, then it is clipped, and if a block is so far under the calibrated abs-max that its `e4m3` scale becomes subnormal, then it loses precision.
- **Unreached experts.** If an expert does not receive any rows, or only receives zeros, then its scale is the same as that of the expert with the largest abs-max in its projection, and never `1.0`, which would correspond to an abs-max of 2,688. The manifest reports how many experts were in this state, per site, and the pass warns you with the total. If there is a projection where no expert received a non-zero input, or if its abs-max is non-finite, then it is refused and no files are written.
- **Files.** The manifest, `lowp_calibration.json`, records the `version` and `lowp_precision`, the `format`, the `lowp_*` `scope`, `model`, `rows`, `layout`, `eval_loss` and, for each site, its `kind` (`dense` or `experts`), `groups` and `unreached` count. The rows entry holds `split`, `count`, `seed`, `tokens`, `max_length` and the `labels` settings that select the scored tokens: `train_on_completions_only`, `train_on_last_assistant_only`, and, under the first, `assistant_message_template`. It also holds a `fingerprint`, taken over every row's token ids, and over its `seq_lengths` for packed rows. The statistics, `lowp_calibration.safetensors`, are written by an observing pass only, and contain `<site>.input_amax`, `<site>.input_tokens` and `<site>.input_global_scale`. Both files are tagged with one `generation`, and a reader refuses statistics that were not produced by the same pass as the manifest beside them. A baseline is refused if it has different rows, `labels` or `per_device_eval_batch_size`, because `eval_loss` is the mean of the per-batch token means, so a `padding_free` pass at a different batch size scores the same rows to a different loss.
- **Refused before any load:**
    - The MX precisions, which use a scale per block for their inputs at run time.
    - A non-default `lowp_backend` under fp4.
    - A non-default `lowp_activation_precision`, whose `bf16` or `fp8` forward is not the W4A4 one the scales are written for.
    - Tensor, context, expert-tensor and pipeline parallelism, `init_from_scratch`, `use_peft` (merge the adapter first) and `token_sources`.
    - Any padding. That is `per_device_eval_batch_size` above 1 without `padding_free`, or any `pad_to_multiple_of`, which is refused next to `padding_free` by the collator. The padded positions go through every observed GEMM, so the statistics would reflect how the rows are padded and batched.
    - `generate_eval_examples`. The generated tokens would be observed, along with the rows.
    - On more than one rank, two settings of `accelerator_config`. `split_batches` gives a rank fewer rows per batch than the eval batch size, which is what the baseline comparison is based on. `dispatch_batches` cannot hold rows of different lengths.
    - `torch_compile`, since the observers would count whatever dynamo leaves them after tracing each hook, and there is nothing to gain from a compile for one evaluation.
    - A dataset that was saved in shards across multiple ranks. Each rank would draw its own rows.
    - A `calibration_rows` that is not a multiple of the number of ranks times `per_device_eval_batch_size`, since the evaluation loader fills a short last batch with repeated rows.
- **Refused after the load**, on every rank before the forward is run: a train split that does not have `input_ids`, one that has images, or one that has fewer than `calibration_rows` rows after tokenization and packing. Raw image rows go to the collator untokenized, so the rows `fingerprint` has nothing to read. It also reads no `pixel_values` of a pre-processed image split. Calibrate on a text dataset.

The loss increase from an export is measured in three steps over the same rows:

```bash
# 1. The source in bf16 (lowp_precision: bf16, output_dir: <calibration>/bf16)
python scripts/after_training/calibrate_lowp.py <bf16>.yaml
# 2. The weights the export serves, as a plain checkpoint
python scripts/after_training/quantize_to_lowp.py \
    --input_dir <checkpoint> --output_dir <checkpoint>-nvfp4-served \
    --format nvfp4 --export_format compressed-tensors --dequantized
# 3. Those weights in bf16 against step 1
#    (model_name_or_path: <checkpoint>-nvfp4-served, calibration_baseline: <calibration>/bf16)
python scripts/after_training/calibrate_lowp.py <a16>.yaml
```

Step 3 logs the loss increase and saves it under `baseline`. The record has `dir`, `model`, `lowp_precision`, `eval_loss` and `loss_increase`. The comparison is bf16 against the export dequantized with bf16 activations, which is what the weight-only export serves. If rank 0 cannot read the baseline, or its rows `fingerprint` differs, every rank refuses it before the forward.

The fp4 pass has its own `eval_loss`, which is the simulated W4A4 loss over the same rows. It uses each tensor's own activation scale. To see what a W4A4 export would cost under its static scales, use an engine's logprobs ([Serving W4A4 on Hopper](#serving-w4a4-on-hopper)).

#### Exporting the scales

```bash
python scripts/after_training/quantize_to_lowp.py \
    --input_dir <checkpoint> --output_dir <checkpoint>-nvfp4-w4a4 \
    --format nvfp4 --export_format compressed-tensors --calibration <calibration>
```

- **What is written.** For every module that the export quantizes, you get a `<module>.input_global_scale` tensor, with shape `[1]` and dtype fp32, holding the `input_global_scale` that the pass stored for its input. The module is found by the name that the loaded model gives it, which is also the name that the pass uses for its sites, and the scale is written under the name that the checkpoint stores the module as. For example, DeepSeek-V4 stores `ffn.shared_experts.w1` and `ffn.experts.<i>.w1`, and loads `mlp.shared_experts.gate_proj` and the EP layer at `mlp`. A dense projection reads the site with its own name. An expert projection `<layer>.<experts>.<i>.<proj>` reads the site of the EP layer it is loaded into, at index `i`, using the position of its projection in the family's per-expert layout: `gate_up_proj` for gate and up when the layer saw them fused (a single input feeds both), otherwise `gate_proj` or `up_proj`, and `down_proj`. Every expert gets a value, and an expert that is not reached gets its projection's largest ([Unreached experts](#calibrating-nvfp4-input-scales)). vLLM loads a dense layer's partitions into one `input_global_scale` per partition, and quantizes under the largest of them. It loads a MoE layer's into `w13_input_global_scale` `[E, 2]` and `w2_input_global_scale` `[E]`.
- **The config** is what compressed-tensors writes for its NVFP4 preset: `input_activations` with `dynamic: "local"` (block scales at run time, under the static global one) and `observer: "static_minmax"`. The preset is recorded by `tests/common/compressed_tensors_presets.py`, which also records the other presets. `quantization_config.json` records the pass under `input_scales` (`dir`, `model`, `rows`, `seed`, `tokens`, `fingerprint`, `eval_loss`), or `null` if the export is weight-only.
- **Refused before any write:**
    - `--calibration` with mxfp8 or mxfp4, which use per-block scales for activations at run time, with Halo's own `block_scaled` layout, which no engine reads, or with `--dequantized`, which is scored with bf16 activations.
    - A checkpoint that holds an [MTP head](mtp-heads.md) (a release, one from a bf16 run that trained a head, or the output of `reattach_vision_tower.py`). The error names the head before the calibration is read. No pass observes the head, since an fp4 run doesn't build one and a forward without one doesn't run its stored weights. Without a keep window, you can't exclude a head stored under `mtp.*` (Qwen3.5, Qwen3-Next) with `--exclude`, because the targets that name the trunk's projections also match the head's modules. So its checkpoint is exported weight-only, which quantizes the head with the trunk. Under a `lowp_keep_*` window that holds the head's index in bf16, the targets no longer reach the head, and you get the calibrated export by adding `mtp\.` to `--exclude`. A head stored as decoder layers past the trunk (GLM-4 MoE Lite) can be excluded by adding its layers to `--exclude`. They are then left in bf16, next to a calibrated trunk. The refusal prints the whole value to pass, since `--exclude` replaces the default.
    - A directory that came out of a scoring-only pass, or out of a pass over a different format or a different `lowp_*` scope than the export restates.
    - A module that the export quantizes, but that no site of its kind covers, or a site that no module of the export reads, or an expert site whose number of experts doesn't match the checkpoint's. In all three cases the pass observed a different model or scope. If the scope covers a module, but `--include` or `--exclude` keeps it in high precision, the export counts that as reading its site, and doesn't give it a scale. vLLM uses `torch.empty` to allocate its input scales, and only fills in the scales that are in the checkpoint. If a scale were missing, it would be loaded as uninitialized memory, without an error.

#### Serving W4A4 on Hopper

vLLM 0.32.0 builds a W4A4 layer from the export (`use_a16=False`). But on Hopper, the default kernels don't quantize the activations. The nvfp4 linear goes to Marlin, and the MoE to Marlin or Humming. Neither of them reads an input scale, so the export is served as W4A16.

With `--linear-backend emulation --moe-backend emulation`, each activation is quantized under the static scale in the checkpoint.

The table below shows the loss of the model relative to bf16 in the same engine, measured on one H200 (vLLM 0.32.0) over 256 held-out UltraChat rows, with the export calibrated on 512 other rows:

| | Qwen3-0.6B | Qwen3-30B-A3B-Instruct-2507 |
|---|---:|---:|
| W4A4 export, emulation | +58.2 mnat | +5.9 mnat |
| W4A4 export, default kernels | +36.7 mnat | +6.3 mnat |
| A16 export, default kernels | +36.7 mnat | +6.3 mnat |

The default kernels serve the W4A4 export the same way they serve the A16 one. Under emulation, the scales that vLLM holds are the ones from the export: 56 of 56 linears, and 48 of 48 MoE layers. The MoE backend keeps one scale per layer, which is the largest input range across its experts.

The emulation MoE backend refuses the A16 scheme, so its W4A4 row is set against Humming's A16, which computes differently. These are bf16 releases that were quantized after training, not QAT checkpoints.

#### GPTQ rounding

Round-to-nearest picks each weight's code alone. GPTQ ([arXiv:2210.17323](https://arxiv.org/abs/2210.17323)) picks a projection's codes column by column along the contraction axis and spreads each column's rounding error over the columns after it, weighted by the Hessian `sum x^T x` of the inputs that projection receives, so the layer's output over those inputs moves less. The block scales and the stored layout stay the format's own. The weights are then no longer the round-to-nearest ones a QAT forward quantized, so this is for quantizing a checkpoint after training, not for reproducing a QAT run.

```bash
# 1. The Hessians and the codes (lowp_precision: bf16, calibration_gptq_format: nvfp4 or mxfp4)
torchrun --nproc_per_node=8 scripts/after_training/calibrate_lowp.py <gptq>.yaml
# 2. The export from those codes
python scripts/after_training/quantize_to_lowp.py \
    --input_dir <checkpoint> --output_dir <checkpoint>-nvfp4-gptq \
    --format nvfp4 --export_format compressed-tensors --rounding gptq --gptq_calibration <gptq-output_dir>
```

- **The pass.** `calibration_gptq_format` runs under `lowp_precision: bf16` only, so the Hessians are the bf16 model's. The weights rounded are those the `lowp_*` scope quantizes, read off the loaded model as the training conversion reads them: each EP layer under `lowp_apply_moe_experts`, and each dense MLP and shared-expert `nn.Linear` under `lowp_apply_dense_mlp`, outside the kept blocks. An EP layer's inputs come through `set_expert_input_observer`, a dense MLP's through a forward pre-hook on its gate and its down projection. Gate and up read one input, so they share a Hessian, and nvfp4 writes them under the larger of their two global scales, as the compressed-tensors export writes a merged layer, so a gate and up pair's nvfp4 codes export to compressed-tensors only. A family whose checkpoints store their experts only as fused banks (Gemma 4, GPT-OSS, Inkling, Inkling 2 and its loop variant, Mistral 4, Muse Spark, Step-3.7, Zaya) is refused before the forward: both export layouts read codes one expert's rows at a time, and `unfuse_moe_experts.py` does not split these families.
- **The rounding.** Columns in order, 1% of the Hessian's mean diagonal added before the Cholesky (tenfold more while it fails), the rest of the weight updated every 128 columns. Each block's scale comes from the weights as updated when GPTQ reaches the block's first column. An input column no row reached keeps its weights to nearest. Under a diagonal Hessian GPTQ is round-to-nearest bit for bit.
- **Where it runs.** An expert is rounded on the one rank that holds it and receives all its tokens, so a MoE pass needs `expert_parallel_size` equal to the world size. A dense projection's Hessian is summed across the ranks and its weight gathered, and the ranks take the dense projections in turn. An expert that received fewer than [`calibration_gptq_min_tokens`](../reference/configuration-reference.md#calibrationarguments) tokens is left out and rounded to nearest by the export. Every rank writes its codes into `output_dir`, so a pass across nodes needs a filesystem they all share.
- **Memory.** Each rounded input keeps a `columns x columns` fp32 Hessian per local expert for the whole pass: 109.5 GiB over Qwen3-30B-A3B's 6,144 expert-layers, 13.7 GiB a rank at expert parallelism 8. A rank whose Hessians would pass [`calibration_gptq_budget_gib`](../reference/configuration-reference.md#calibrationarguments) is refused before the forward, on every rank. Qwen3-235B-A22B's take about 858 GiB, 107 GiB a rank at expert parallelism 8, so it is refused; a pass per block of layers is not built. A dense projection's Hessian sits on every rank, so a dense model's share is set by its config at any rank count: Qwen3-8B's take 22.5 GiB a rank, just under the default.
- **Files.** Each rank writes the codes it rounded to `lowp_gptq/rank-<rank>-of-<world>.safetensors`: per site (a dense module by name, an EP layer's projection as `<layer>.<weight_attr>`) `weight_packed`, `weight_scale`, nvfp4's `weight_global_scale`, the global `experts` it holds and a `weight_sha256` per partition, the digest of the compute-dtype weight it was rounded from. No rank gathers another's experts, and the export reads the files directly. They take about one export's size, 15.2 GB for Qwen3-30B-A3B in mxfp4 and 16.1 GB in nvfp4. `lowp_calibration.json` gains a `gptq` section: `format`, `compute_dtype`, `min_tokens`, `damping`, `lazy_columns`, the `files`, per site its `kind`, `groups`, `rows`, `columns`, `partitions` and `rounded` and `starved` counts, the `clips` (elements whose rounding saturated at e2m1's largest magnitude) of `elements`, `starved_expert_layers` of `expert_layers`, `hessian_gib` on the busiest rank, `forward_seconds`, `seconds` and `peak_gib`, the rounding's peak, which leaves out the forward's. The log repeats the clip and starved counts.
- **Refused.** Before any load: `calibration_gptq_format` under any other `lowp_precision`, under `moe_backend: mok`, whose kernels compute the experts where no observer reads them, with `mtp_loss_weight` set, which builds an MTP head the export would keep to nearest and refuse the codes of, and across nodes with `DIST_OUTPUT_SHARED_FILESYSTEM=0`, where rank 0's directory would miss the other nodes' codes. Before the forward: a scope with nothing to round, an expert held by several ranks, a family whose grouped projections no export spells per expert (GPT-OSS's `*_gmm`), a contraction axis that is no multiple of the block, and Hessians past the budget. Before the rounding: an input no rank's forward reached at all, a dense projection's or every expert of an EP layer's.
- **The export.** `--rounding gptq --gptq_calibration <dir>` writes each module from its codes in place of rounding it to nearest, mxfp4 and nvfp4 only. It reads the modules as `--calibration` does, under the names they load into: a dense one by that name and an expert's projection by its EP layer's site at its index, gate's rows then up's for a fused `gate_up_proj` site. Refused before any write: nvfp4 in Halo's own `block_scaled` layout where the export writes either half of a gate and up pair, the other half selected too or left out by `--include` / `--exclude`, as that layout gives each its own global scale (a pair left out whole writes no codes, and a gateless family such as Nemotron-H exports its up and down there, as compressed-tensors refuses gateless experts), codes of another format, `lowp_*` scope or compute dtype, a module no site of its kind covers, a site no module reads (a module the scope covers and `--include` or `--exclude` keep in high precision counts as reading its site, and keeps its weight), a site counting other experts, a rank file missing or of another pass, a fused 3-D bank, which the pass writes per expert, a weight whose sha256 differs from the one its codes were rounded from (one read of every covered weight), and an nvfp4 pair the pass wrote under another global scale than the export's merged layer. The shared-scale pre-pass plans each pair's scale and rounds no codes of a module the pass covers. `quantization_config.json` records the pass under `rounding` (`method`, `dir`, `rows`, `seed`, `tokens`, `fingerprint`, `min_tokens`, `rounded_modules`, `round_to_nearest_modules`, and `mtp_head_modules` where the checkpoint stores an MTP head; `{"method": "rtn"}` otherwise), and its note says the weights are GPTQ's. A stored [MTP head](mtp-heads.md) has no codes, as a GPTQ pass refuses `mtp_loss_weight`, the setting that builds one, so it keeps round-to-nearest and is counted in `round_to_nearest_modules`. `--dequantized` writes the rounded weights as a plain checkpoint for the loss report, and `--calibration` adds nvfp4's input scales from a separate fp4 pass for W4A4.

The recipe that was measured calibrates on a mix of 4,096 conversations, shuffled with Python's `random.Random(0)`:

- the first 2,048 rows of `HuggingFaceH4/ultrachat_200k`'s `train_sft`, as they are,
- 1,024 of `openai/gsm8k`'s `main` train problems (the list shuffled, then the first 1,024), the user turn the question followed by `\nSolve step by step, then give the final answer as a number on the last line, after '####'.` and the assistant turn the dataset's answer,
- 1,024 of `cais/mmlu`'s `all` validation and dev questions (shuffled on, the same way), the user turn `{question}\n\nA. {choice}\nB. …\nD. {choice}\n\nAnswer with only the letter of the correct option.` and the assistant turn the letter.

The GSM8K and MMLU rows use the prompt wording those evals score with, so the mix leans toward their formats. Over 512 rows of it at seeds 0, 1 and 2, measured as KL(bf16 ‖ export) per scored token on 128 of 256 held-out UltraChat rows, weights only (bf16 activations), on 8x H200 ([issue #370](https://github.com/whitecircle/halo/issues/370)):

| | round-to-nearest | GPTQ, three draws | cut |
|---|---:|---:|---:|
| Qwen3-0.6B mxfp4 | 116.5 mnat | 49.4 to 49.8 | 57% |
| Qwen3-0.6B nvfp4 | 66.9 mnat | 29.7 to 30.4 | 55% |
| Qwen3-30B-A3B-Instruct-2507 mxfp4 | 26.8 mnat | 16.5 to 16.6 | 38% |
| Qwen3-30B-A3B-Instruct-2507 nvfp4 | 18.3 mnat | 10.7 to 11.0 | 41% |

On the MoE, 95 to 99 of 6,144 expert-layers received fewer than 128 tokens and were rounded to nearest, and GSM8K and MMLU through vLLM did not separate GPTQ from round-to-nearest, a tie in the formats the pool calibrates on, so no held-out result. This pass and export reproduce draw 0 within 0.2 mnat (Qwen3-0.6B 49.8 and 30.2, Qwen3-30B-A3B 16.7 and 10.8). On Qwen3-30B-A3B at expert parallelism 8 the pass took 13.7 GiB of Hessians and 38.3 GiB at the rounding's peak a GPU, about 30 s of forward and 60 s of rounding, and wrote 15.2 GB (mxfp4) and 16.1 GB (nvfp4) of codes.

## Usage

```yaml
# Validate fp8/fp4 convergence (simulated fake-quant — any GPU; slower than bf16):
lowp_precision: fp8            # bf16 (off) | fp8 (mxfp8) | fp4 (nvfp4, accurate) | mxfp4 (fast fp4)
lowp_apply_dense_mlp: true     # dense MLP and shared-expert gate/up/down (attention, routers, embeds, norms stay bf16)
lowp_apply_moe_experts: true   # MoE expert grouped GEMMs; needs EP layers (use_grouped_gemm: true)
lowp_activation_precision: match  # match (W8A8/W4A4) | bf16 (weight-only, as a W4A16 server runs) | fp8 (W4A8, fp4 modes)
lowp_keep_first_blocks: 0      # keep the first/last N blocks bf16 (NVFP4 recipe — precision-sensitive ends)
lowp_keep_last_blocks: 0
```

```yaml
# Native DeepGEMM on the MoE experts (Blackwell image), fp8 forward and backward:
lowp_precision: fp8            # or mxfp4 (FP8 activations x MXFP4 weights)
lowp_backend: native
lowp_backward_precision: fp8   # bf16 keeps the backward on F.grouped_mm
lowp_apply_dense_mlp: false
```

```yaml
# Mixture-of-Kittens' MXFP8 kernels on the MoE experts, forward and backward (its one low-precision recipe):
moe_backend: mok
lowp_precision: fp8
lowp_backend: native
lowp_backward_precision: fp8
lowp_apply_dense_mlp: false
```

Low precision runs the simulated path if `lowp_backend: native` is not set. It keeps the master weight as bf16 or fp32 and the checkpoint is not changed.

The following are refused at config or load time:

- Any trainer other than SFT and teacher distillation, which only quantizes the student ([QAD](../training-methods/distillation/teacher-distillation.md#quantization-aware-distillation)).
- `lowp_backend: native` on any trainer other than SFT, because there is no test that trains any other trainer on DeepGEMM's kernels or on MoK's MXFP8 kernels. If you're using `moe_backend: mok`, you can fix this by dropping the `lowp_*` settings and training MoK's bf16 kernels.
- Under `moe_backend: mok`, any low-precision recipe on the experts that isn't MXFP8 forward and backward, the one above ([Mixture-of-Kittens backend](../parallelism/expert-parallelism.md#mixture-of-kittens-backend)).
- A `quantization_config` (QLoRA/bitsandbytes, which has weights that aren't plain `nn.Linear`).
- `fp16: true` masters.
- `lowp_apply_dense_mlp` and `lowp_apply_moe_experts` both set to false, which would apply low precision to nothing.
- `lowp_apply_moe_experts` on a MoE that no EP layer wraps (`use_grouped_gemm: false` with `expert_parallel_size` and `expert_tensor_parallel_size` both set to 1, or a MoE with no family spec). It is refused before any weights are read, because only an EP layer quantizes the routed experts. You can set `lowp_apply_moe_experts: false` to keep the dense scope there.
- An [MTP head](mtp-heads.md#refusals).
- Pipeline parallelism, because the stages re-base the block indices, so the `lowp_keep_*` windows would apply to the ends of each stage ([PP rejected combinations](../parallelism/pipeline-parallelism.md#rejected-combinations)).

When the trainer is set up, `verify_lowp_conversion` checks that the built model matches the config, in both directions. If `lowp_precision` is on, the model must have a module that computes in low precision, and if it is off, the model must not have one. The check counts a module the same way the loader does, so a loop-path EP layer (see below), which stores the format but never applies it, is counted as bf16.

The loader itself keeps to this, so the check is for when you build a model outside the loader and pass it to a trainer, or for when you pass a model id to a trainer that loads it itself (`resolve_trainer_model` does not apply lowp), because otherwise that model would train unquantized.

`lowp_apply_moe_experts` only reaches the experts on the grouped-GEMM path (`EPMoELayerBase._grouped_mm`). If an EP layer runs the per-expert loop instead (`use_grouped_gemm: false`, as in `examples/sft/gptoss/gptoss-20b-multinode-ep.yaml` at ep16), it ignores the precision and its experts stay bf16. To use low precision on the experts, set `use_grouped_gemm: true`. If you have `expert_parallel_size` and `expert_tensor_parallel_size` both set to 1, `use_grouped_gemm: false` results in no EP layer being built, which the load refuses under `lowp_apply_moe_experts`.

The fake quantization blocks both GEMM operands along the contraction axis, so it requires that the format's block size (32 for `fp8` and `mxfp4` and 16 for `fp4`) divides the axis as this rank holds it. `apply_lowp_compute` refuses at load any projection it would convert that does not satisfy this. The axis is the hidden size for a grouped-path gate or up expert weight, the intermediate size for a down expert weight, and the input width for a dense MLP linear. Layers on the loop path never quantize and are not checked.

Two parallel sizes can split the axis. Expert TP splits the intermediate size of the experts. For gpt-oss, the intermediate is 2880, so at `expert_tensor_parallel_size: 4` it is 720 per rank, which only `fp4` divides, and at 8 it is 360, which no format divides. Rowwise TP splits the input of a dense `down_proj` to `intermediate_size / tensor_parallel_size`.

The error names the module, the axis, the precisions that fit, and the opt-out flag (`lowp_apply_moe_experts` or `lowp_apply_dense_mlp`).

`apply_lowp_compute` logs a warning with the number of loop-path layers. It raises if the whole request converted zero modules, because a dense-only scope on a MoE with nothing outside of its routed experts would silently train in bf16.

The error message names that scope as the cause (with or without EP layers) and explains both ways to resolve it: set `lowp_precision: bf16`, or use the expert scope where EP layers can take it. For a MoE that no family spec claims (Mixtral), the error message only says to set `lowp_precision: bf16`. The router and expert linears of a stock MoE block never trigger the warning about MLP projections named outside `MLP_PROJECTIONS`.

Native expert-LoRA adapters always run in bf16 under lowp, because it is not possible to do block-scale quantization along the rank axis for common ranks, and no serving stack quantizes adapters.
