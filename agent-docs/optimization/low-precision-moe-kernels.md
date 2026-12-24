# FP8 and FP4 low-precision compute

Mixed precision here means **bf16/fp32 master weights with low-precision (fp8/fp4) matmul compute**. The parameter, checkpoint, and optimizer state are never stored in low precision; only the GEMM operands are cast to a block-scaled format, for the forward and, on the native path under `lowp_backward_precision: fp8`, for the backward, and the gradient flows back to the bf16/fp32 master (straight-through estimator). This is quantization-aware training (QAT): it answers *"does this model converge in fp8/fp4?"* and pairs with a block-scaled weight export.

**Train in bf16; it stays the default.** No low-precision path Halo ships has beaten it on a whole training step. At ep8 on 8× B300 the simulated fake-quant path (the QAT oracle) ran at 0.10–0.45× bf16 with an eager activation round trip ([Why bf16 is the default](#why-bf16-is-the-default)). mxfp8 and mxfp4 round-trip activations in one fused kernel, and simulated mxfp4 runs at 0.93–0.99× bf16 on 8× H200 (ep8, [The simulated path](#the-simulated-path)). nvfp4 takes a fused round trip too, and no whole step has been measured on it. The opt-in DeepGEMM adapter's MoE layer alone runs at 0.70–1.24× DeepEP bf16 at EP 4 ([DeepGEMM](#deepgemm-the-native-fp8fp4-path)); its whole step is unmeasured. The one faster whole step measured, torchao MXFP8, ran in a test wrapper with its quality unmeasured, and Halo has not adopted it.

`scripts/after_training/quantize_to_lowp.py` writes MLP and expert weights in block-scaled fp8 or fp4: with their scales, a quantized weight takes 0.52 of its bf16 bytes as mxfp8, 0.27 as mxfp4 and 0.28 as nvfp4 (calculated). `halo.kernels.lowp.quantization.dequantize` reads them. Serving engines do not load Halo's manifest as-is, so `--export_format compressed-tensors` writes the layout vLLM loads, for dense models and MoE checkpoints that store one tensor per gated expert ([Serving the export with vLLM](#serving-the-export-with-vllm)). The roofline argument: [GPU Training Theory → When low precision speeds training up](../reference/gpu-training-theory.md#when-low-precision-speeds-training-up).

## The three paths

| Path | What it is | Speed | When used |
|------|-----------|-------|-----------|
| **bf16** | `F.grouped_mm` (MoE) / `F.linear` (dense) | Baseline | Default; all production training |
| **Simulated** (fake-quant) | block-scale quantize→dequantize→bf16 matmul, straight-through gradient | Whole step 0.10–0.45× bf16 with the eager activation round trip (fp8, mxfp4, 8× B300); mxfp4 with the fused round trip 0.93–0.99× (8× H200) | QAT numerics oracle: `lowp_precision: fp8\|fp4\|mxfp4`. Dense MLPs on any GPU; MoE experts on the grouped-GEMM path (SM90+). |
| **DeepGEMM adapter** (fp8, mxfp4) | DeepSeek's on-device-`m_indices` grouped kernel, real fp8/fp4 tensor cores | One MoE layer with the fp8 backward at 0.78–1.24× DeepEP bf16 on fp8 and 0.70–1.15× on mxfp4 (EP 4, B300); whole step unmeasured | `lowp_backend: native`; never auto-selected |

The `lowp_*` keys build one `LowpSpec` (`halo/kernels/lowp/spec.py`), carried as `ParallelismConfig.lowp` and validated there (`LowpSpec.validate`). `LOWP_RECIPES` maps each `lowp_precision` mode to its block-scaled `QuantFormat` and the peak-FLOPS key the MFU callback scores its native path against: `fp8` for both native modes, as native `mxfp4` multiplies an fp8 activation and issues at the fp8 rate. The EP layers, the dense linear and the export tool all read it.

The apply step is `apply_lowp_compute(model, lowp, *, expert_weight_cacheable)` (`halo/model_loading/parallel/lowp_compute.py`), called pre-FSDP in `load_distributed_model`: it sets each EP layer's expert quantization format (`set_lowp_compute`) and converts the dense projections, per `lowp_apply_*`. `lowp_keep_first_blocks` / `lowp_keep_last_blocks` exempt whole blocks, counted over the text backbone only so a vision tower's `layers.N` is not miscounted.

A dense projection is a `gate_proj`, `up_proj` or `down_proj` `nn.Linear` that a feed-forward block or a shared expert holds. A feed-forward block sits at an `mlp`, `feed_forward` or `ffn` attribute, or is Nemotron-H's feed-forward `mixer`; a shared expert sits at any spelling a family spec declares. One rule decides it, `is_dense_mlp_projection` (`halo/kernels/lowp/spec.py`). A projection of the same name under another owner stays bf16, with attention, embeddings, `lm_head` and norms: the attention gate `self_attn.gate_proj` of Muse Spark and Muse Glimmer, Inkling 2's `self_attn.o_proj.gate_proj`, Inkling-2-Mini's message gates, DeepSeek-V4's compressor gates and ZAYA's router `mlp.gate.down_proj`. Of an EP layer's children only the shared expert counts. A shared expert holding raw weights instead of `nn.Linear` projections, as [Inkling-Small's](../models/inkling.md#ep-layer) does, stays bf16, and the load logs a warning naming it.

The dense conversion is in place, not a rebuild. `LowPrecisionLinear.convert_` (`halo/kernels/lowp/linear.py`) retypes the existing `nn.Linear` (`linear.__class__ = cls`) and attaches one attribute, so the module keeps the DTensor parameters and the `_is_hooked` marker tensor parallelism attached to it.

Under TP a projection also carries an instance-level `forward`: the [local-shard forward](../parallelism/tensor-parallelism.md#local-shard-linears) that runs Colwise's and Rowwise's collectives as explicit c10d calls. It would shadow the retyped class's `forward` and keep the module computing in bf16, so `convert_` refuses a module that still carries one, and `apply_lowp_compute` strips it, retypes, and re-installs it around the low-precision matmul (transformers' own forward for a style the local-shard path does not cover). An instance-level `forward` that is not a TP-plan style raises.

## Why bf16 is the default

**Whole steps.** tok/s/GPU on 8× B300 at 4,096-token rows, gradient checkpointing on, uniform token ids, a 1.2.0 development build, with each arm as a ratio to bf16 on its shape. The simulated columns time the eager activation round trip, not the fused one. mxfp8 and mxfp4 take the fused round trip, whose mxfp4 whole step on H200 is under [The simulated path](#the-simulated-path). The native columns time that build's adapter (DeepGEMM's Python casts, a bf16 backward), not the [current one](#deepgemm-the-native-fp8fp4-path):

| Shape | bf16 | simulated fp8 | simulated mxfp4 | native fp8 | native mxfp4 |
|---|---:|---:|---:|---:|---:|
| gpt-oss-20b ep8 b4 | 13,399 | 0.449× | 0.183× | 0.539× | 0.531× |
| Qwen3-30B-A3B ep8 b8 | 14,063 | 0.294× | 0.098× | 0.425× | 0.369× |
| Qwen3.5-35B-A3B ep8 b8 | 16,536 | 0.442× | 0.171× | 0.533× | 0.373× |

![Whole-step tokens/s per GPU as a ratio to bf16 on three EP8 shapes on 8× B300: simulated fp8 and mxfp4 with the eager activation round trip at 0.10–0.45× (simulated mxfp4 with the fused round trip runs at 0.93–0.99× on 8× H200, not charted) and native fp8 and mxfp4 on a 1.2.0 development build at 0.37–0.54×, all left of bf16 at 1.0. torchao MXFP8 reads 1.13× on gpt-oss-20b in a test wrapper, in its own row, quality unmeasured and not adopted](../assets/benchmarks/lowp_whole_step.png)

**Kernels.** A sweep on one B300 timed each expert GEMM alone, forward and with both gradients, at the local expert counts, widths and rows per expert of gpt-oss-20b, Qwen3-30B and Qwen3.5-35B, on uniform and skewed routing: 94 cells, 3 repeats each. An arm counts as faster only when its range is disjoint from bf16's and the gap is at least max(2%, 2× bf16's spread). Halo's simulated path and the 1.2.0 development build's adapter are faster in 0 of the 94. Arms outside Halo's training path, in the same sweep:

- DeepGEMM's fp8 kernel alone beats the bf16 forward in 59 of 94, but that ratio leaves out the casts: at gpt-oss-20b ep8 b4's shape DeepGEMM's Python activation cast takes 2.66 ms against 0.86–0.89 ms for the whole bf16 forward, and Halo's Triton cast 0.10 ms.
- DeepGEMM's bf16 kernels show no net win: their forward and weight-gradient pair reads 0.69–1.01× torch's on uniform routing (median per model and row count).
- torchao MXFP8 as a whole path is faster only at 16,384 rows per expert: 1.08–1.30× on gpt-oss-20b, 0.90–1.07× across Qwen3-30B's GEMM pair, and never on Qwen3.5-35B. `F.scaled_grouped_mm` refuses more than 32 groups, which rules out Qwen3-30B and Qwen3.5-35B at ep2, and its mxfp4 kernel failed to initialize on two wide cells.

**Where native's time goes.** On the 1.2.0 development build's adapter, gpt-oss-20b ep8 b4 s4096, in a run that syncs the GPU around its timers: bf16 takes 1,311 ms a step and native fp8 2,424 ms, +1,113 ms. Activation cast +392, weight cast +63, padding and un-padding +59, kernel −37 and combine wait +309. Of the remaining +327, about +300 sits outside the EP spans, unattributed. The backward's GEMMs stay bf16 at 114 ms either way. So cheaper casts alone do not win: with every cast and copy free, native reaches about 1.08× (calculated).

![Waterfall from the 1,311 ms bf16 step to the 2,424 ms native fp8 step on gpt-oss-20b ep8 b4: activation cast +392, weight cast +63, padding and un-padding +59, expert kernel −37, combine wait +309, the rest +327](../assets/benchmarks/lowp_native_step.png)

**torchao MXFP8 as a whole step.** Through a test wrapper (torchao forward and input gradient, bf16 weight gradient), gpt-oss-20b ep8 b4 s4096 ran 1.133× bf16 over 3 repeats, peak memory +0.9%. The two Qwen shapes above raised a GPU memory fault in that wrapper, at 16 and 32 local experts, and whether the kernel or the wrapper caused it is unresolved. Quality is unmeasured and torchao is not in the lock, so Halo has not adopted it. On the gpt-oss shape, lower EP and GC off, both of which Halo ships, gain more ([tables](throughput-benchmarks.md#gpt-oss-20b-8-b300)).

**Hardware.** `tcgen05` has no native bf16×fp4 mixed-input MMA; the mixed modes are narrow×narrow (fp8×fp4). A weight-only scheme (fp8/fp4 weight × bf16 activation) must upcast the weight and run the MMA at bf16 rate, so its win vanishes above the bf16 ridge. A hand-rolled CuTe-DSL grouped kernel measured 0.03–0.31× of bf16 on Halo 1.1.0 or earlier (overhead-bound: paced by host launches).

## Where the adapter closes on bf16

Rows per expert are `ep_size × tokens_per_rank × top_k / num_experts`. At s4096: gpt-oss-20b (K=N=2880) 512–2048 at ep1 b1–b4, 4096–16384 at ep8 b1–b4; Qwen3.6-35B (gate_up K2048 N1024, down K512 N2048) 256–1024 at ep2 b1–b4, 1024–8192 at ep8 b1–b8. The bf16 ridge, about 210 FLOP/byte on one B300, puts the crossover at 244 rows per expert for gpt-oss-20b and at 301 and 427 rows for Qwen3.6-35B's gate_up and down (computed, [GPU Training Theory → When low precision speeds training up](../reference/gpu-training-theory.md#when-low-precision-speeds-training-up)), so most configurations sit above their crossover in the GEMM.

Forward time, bf16 ÷ adapter fp8, at 8 local experts on uniform routing, each expert GEMM timed alone on one B300 on the current adapter, 3 repeats. A ratio above 1.0 means the adapter is faster:

| K · N | 256 rows | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|-------|----|----|----|----|----|----|----|
| 4096 · 8192  | 1.03× | 0.92× | 1.10× | 1.44× | 1.56× | 1.71× | 1.95× |
| 4096 · 16384 | — | — | — | — | 1.55× | 1.73× | 1.94× |
| 2880 · 2880 (gpt-oss) | 0.99× | 0.83× | 0.79× | 0.81× | 0.88× | — | — |

These ratios include the adapter's Triton activation cast; the weight cast is cached per optimizer step.

The adapter's forward passes bf16 from 1,024 rows per expert at K4096 N8192 (1.10×) and reaches 1.95× at 16,384; with both gradients in fp8 its forward and backward together read 1.40× at 2,048 rows per expert and 1.66–1.70× at 16,384. At gpt-oss-20b's own width the forward reads 0.79–0.88× from 512 rows per expert up, and forward and backward together 1.02× at 2,048 and 1.07× at 4,096.

Pushing sequence length is the throughput lever for bf16 too: it fills the expert GEMMs.

## The simulated path

The simulated path realizes fp8/fp4 by block-scale fake-quant: quantize→dequantize each operand (so the matmul sees the low-precision numerics), run the bf16 matmul, straight-through gradient. It is the exact QAT oracle but does quantization work bf16 never does. Measured (one B300, expert grouped GEMM at 8 local experts, K=N=2880, forward, uniform routing):

| rows per expert | bf16 | simulated mxfp8, weight cached | simulated mxfp8, no cache | simulated mxfp4 |
|-------|------|------|------|------|
| 256 | 80 µs | 322 µs | 2,810 µs | 658 µs |
| 4096 | 368 µs | 2,408 µs | 4,866 µs | 7,976 µs |

Quantizing the weight dominates the cost: eagerly, 2.5 ms for a 133 MB expert weight, about 15 elementwise kernels per call. Two optimizations cut it.

**Per-step weight cache.** The expert weight is invariant within an optimizer step, so it is quantized once per step (keyed on `weight._version`) and reused across gradient-accumulation microbatches. The fixed-shape weight round-trip is also `torch.compile`d, about 6× faster and bit-identical for the power-of-two-scale formats mxfp8/mxfp4.

nvfp4's weight does not compile. Its e4m3 scale is not a power of two, so the compiler's reciprocal-multiply flips about 0.18% of elements at block boundaries, desyncing the QAT forward from the eager checkpoint quantizer (QAT→inference relerr 0 holds only eager). It takes the fused kernel below instead.

The cache covers expert weights the optimizer writes directly: the plain EP parameters at `ep_group_size > 1`, whether from EP, expert TP or both, and the whole copies at `ep_group_size == 1` under `fsdp_shard_ep1_experts: false`. Torch's fused AdamW writes a parameter without advancing `_version`, as do bitsandbytes and `flashoptim`. Over these weights, the fused AdamW is the grouped `fp32_non_ep_params` build of the default `optim: adamw_torch_fused` when AdamWBF16 is off (`bf16_optimizer: false`, or `bf16: false`). So the first cached weight registers a process-wide optimizer step post-hook that advances the counter of each cached weight the stepped optimizer holds, whichever builder made it. DeepGEMM's cast cache below keys on the same counter.

`tests/cpu/kernels/test_weight_cache_invalidation.py` steps both weight caches through the optimizer builds that run on CPU. From the grouped `fp32_non_ep_params` build it steps torch's fused AdamW over bf16 and fp32 expert banks, single-tensor AdamW, and a raw-pointer optimizer standing for bitsandbytes. The other builds are grouped SGD, AdamWBF16's eager path, Muon with torch stores in place of its Triton kernels, and the base Trainer's fused AdamW. It also steps an EP layer, whose cache entries are on the Parameters the optimizer holds.

The test's other cases check that the hook advances the weights of a cache built after it registered, of a second optimizer and of a parameter group added after the first step. On GPU, `tests/gpu/kernels/test_lowp_ep_trainer.py` trains EP2 through the trainer under AdamWBF16 and, with `--optimizer adamw_torch_fused`, under the grouped fused AdamW, on both backends.

FSDP2-managed experts (the `ep_size==1` + `fsdp_shard_ep1_experts` default) quantize every call instead, because FSDP2 pins its unsharded parameter's version counter and a cache keyed on it would serve the step-0 quantization forever. Dense MLP linears and fp32-master `weight.to(bf16)` copies (a fresh non-leaf tensor each call) are uncached for the same reason. A one-GPU run at the `ep_size==1` default quantizes its experts every call too, though FSDP2 wraps nothing there.

`HALO_LOWP_WEIGHT_CACHE=0` disables the simulated path's cache; DeepGEMM's cast cache has no switch. The simulated cache holds a dequantized copy per expert weight for the step, which costs memory under gradient checkpointing.

**Activation quantization.** After EP dispatch the token count varies every step, so a compiled activation round-trip recompiles until it falls back to eager. All three formats quantize activations with the fused kernels below, which need no compile. The eager activation quantization is what made simulated expert GEMMs slow: with the weight cached and compiled and the activation quantization eager, the median over the 94 cells above is 7× a bf16 expert GEMM forward for mxfp8 (21× uncached) and 22–23× for both fp4 formats. The fused kernels below replace that eager quantization.

**Fused round trip.** An mxfp8, mxfp4 or nvfp4 fake-quant of a CUDA tensor (every activation, both operands of a dense lowp linear, the expert weights quantized every call and nvfp4's cached ones) runs through `fake_quant_triton` with the format's kernel from `_FUSED_FAKE_QUANT` instead of the eager chain. The kernel reads the tensor once and writes it once, whatever the token count, so it needs no compile. The fp4 kernels never pack, rounding to e2m1 in registers. nvfp4's global scale needs the whole tensor, so it takes two launches: a tensor abs-max into a device scalar, then the block kernel, which derives the global scale from it with no host sync. A tensor blocked along another axis, or not contiguous, is copied with that axis last, takes the kernel and is moved back, one extra copy at peak. That covers the axis-1 expert weights of the FSDP2-managed ep1 path, quantized every forward, and nvfp4's cached EP expert weights, which go through `_round_trip` because nvfp4 cannot compile bit-identically. mxfp8 and nvfp4 need compute capability 8.9 or newer for Triton's fp8 type and mxfp4 needs 8.0 for the bf16 store, so older GPUs run them eager. The output is bit-identical to the eager quantizer on CUDA (CPU eager divides exactly, so it can differ), NaN, inf, signed zeros and subnormal scales included, so there is no switch. For that, eager MX scales a block by an exact power of two at every exponent, as the kernels do: CUDA's `exp2(-127)` is one ulp below 2^-127, so a tiny block (exponent -127) is multiplied by 2^127 rather than divided by `exp2(-127)`, and a block holding an inf (exponent 127) is halved and multiplied by 2^-126 rather than by `exp2(-127)`.

The block exponent is `ceil(log2(amax / format_max))`. On CUDA, torch divides by the Python-scalar `format_max` as a multiply by its fp32 reciprocal, and the kernels do the same. On CPU, torch divides exactly, so for the few amax values where the two land on either side of a power of two, a CPU run (a CPU `quantize_to_lowp.py` export among them) picks the other exponent for that block.

Whole step, simulated mxfp4 as a ratio to bf16 on 8× H200 (ep8, 4,096-token rows, 3 runs each): gpt-oss-20b at batch 4 0.99×, Qwen3-30B-A3B at batch 8 0.94× (the eager activation quantization runs out of memory there in the first step on 140 GiB), Qwen3.5-35B-A3B at batch 4 0.93×.

The simulated path is a convergence-validation tool, not a production run: run a few hundred steps to confirm the loss tracks bf16. For bf16 throughput leave low precision off (`lowp_precision: bf16`).

## DeepGEMM: the native fp8/fp4 path

Native fp8/mxfp4 calls **DeepGEMM** ([deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)), DeepSeek's GEMM library, here its Blackwell grouped block-scaled kernels, via `halo/kernels/lowp/deepgemm.py`. A fixed-layout grouped kernel rebuilds its per-expert layout on the host every call. DeepGEMM instead resolves each row's expert on device via a single int32 `m_indices[M]` in the tile scheduler and launches one JIT-compiled kernel (cached to disk).

The activation, gradient and both weight casts (FP8 128×128 and MXFP4 1×32) are Triton kernels (`halo/kernels/lowp/deepgemm_cast_triton.py`), bitwise DeepGEMM's reference casts on finite activations and weights. The token casts read through the 128-row expert layout, so no padded bf16 copy is built, and both weight casts read the `[E, K, N]` bank in place. On an EP layer the routing sort has already placed each expert's rows in whole 128-row segments ([Grouped GEMM](grouped-gemm.md)), so every GEMM reads the sorted tokens and writes the next op's input directly, and reads nothing back from the device. The projections of one expert FFN share one row layout, and gate and up one activation cast. The per-step cache holds each bank's cast beside its 2-byte bf16 master: 1.0 byte a parameter for FP8, 0.6 for MXFP4 with its scales, and both under `mxfp4` with the fp8 backward. On one layer of DeepSeek-V3's experts at EP 4 (64 local experts, 5.3 GiB of bf16 banks per rank) that is 2.6 GiB under `fp8` and 4.3 GiB under `mxfp4` with the fp8 backward. A step of that layer peaks at 15.0 GiB under `fp8` and 16.6 GiB under `mxfp4` at 4,096 tokens per GPU against bf16's 12.0, and at 20.4, 22.0 and 16.5 GiB at 16,384.

The MXFP4 cast flags a NaN or inf weight from its own pass, and one host read after each forward of the last converted layer raises, naming the weight. The read sits on that layer because a PEFT wrapper skips the model's own hooks, so a gradient-checkpointed step reads twice: once in its forward and once when the backward recomputes that layer. The raise is local to the rank that holds the weight; its EP peers wait in their next collective until it times out ([DeepEP timeouts](../infrastructure/deepep.md)).

On one MoE layer forward and backward through Halo's EP layer at EP 4 on B300 (DeepEP dispatch, expert weights cast every step), native fp8 with the fp8 backward runs at 0.78–1.24× DeepEP bf16: 1.24× on DeepSeek-V3's 2048-wide experts at 16,384 tokens per GPU, 0.92× on Qwen3-30B-A3B's 768-wide ones. With the weights cast every step it passes bf16 on DeepSeek-V3's shape from 4,096 tokens per GPU (1.06×) and on a 3072-wide shape of 32 experts from 8,192 (1.10×); with the casts cached that shape passes at 4,096 too (1.05×). Native mxfp4 with the fp8 backward is no faster: it matches fp8 once the weight casts are cached and runs at 0.70–1.15× when they are redone every step, as each bank is then cast twice. Its forward is a choice of numerics and of cache memory, not of speed.

It is never auto-selected. With `lowp_backend: native` (under `moe_backend: mok` it runs [Mixture-of-Kittens' MXFP8 kernels](../parallelism/expert-parallelism.md#mixture-of-kittens-backend) instead), every grouped expert GEMM of a converted block runs native (the `lowp_keep_first_blocks` / `lowp_keep_last_blocks` ones stay bf16), and a shape the kernel rejects raises. Dense MLP projections have no native kernel, so the config must set `lowp_apply_dense_mlp: false` and keep `lowp_apply_moe_experts: true`.

`fp8` and `mxfp4` have a native path; `fp4` (nvfp4) and `bf16` have none and are refused at config time. What it gives:

- `fp8` runs DeepGEMM's fp8 grouped kernel on DeepSeek's UE8M0 recipe, 1×128 groups for the activation and 128×128 blocks for the weight, at forward rel ≈ 0.038 against bf16.
- `mxfp4` multiplies an FP8 activation (1×128) by an MXFP4 weight (1×32, UE8M0), at forward rel ≈ 0.12 against bf16. The weight cast rounds e2m1 ties to even, so the native weight equals simulated `mxfp4`'s away from blocks whose largest element is under 1e-4, where DeepGEMM floors the scale. Simulated `mxfp4` is 4-bit on both operands, so the two backends are different numerics. The adapter zero-pads K to a multiple of 256 (2880 to 3072), which leaves the product unchanged.
- The backward runs in bf16 on `F.grouped_mm` unless `lowp_backward_precision: fp8`, which only the native path takes, runs both gradients on DeepGEMM: dgrad on the 128×128 FP8 weight (`m_grouped_fp8_gemm_nt_contiguous`, the forward's `m_grouped_fp8_gemm_nn_contiguous` operand read N-major) over 1×128 gradient tiles, wgrad on 128×1 token tiles of the gradient and the activation (`k_grouped_fp8_gemm_tn_contiguous`, fp32 accumulation, at most 128 experts per call), written without an accumulator into an unfilled output, an expert with no rows getting zeros. Under `fp8` the dgrad reuses the forward's cast when the weight is cached; an uncached one (FSDP2's at `ep_size: 1`, an fp32 master's bf16 copy) is cast again. Under `mxfp4` it casts an FP8 copy, cached per step beside the MXFP4 one, so the forward and the dgrad run on two quantizations of one weight (MXFP4 1×32 and FP8 128×128). The gradient casts scale each group by its own largest element: the reference casts floor it at 1e-4, under which a mean-reduced loss's gradients would round into fp8's subnormals or to zero. DeepGEMM compiles a second weight-gradient kernel once a call's experts average 2,048 rows (4,096 for an fp32 gradient), which the layer warm-up compiles too (`warm_fp8_wgrad`). Under either forward each gradient lands within fp8's error of bf16, rel ≈ 0.038 under the fp8 forward. The master dtype (bf16 or fp32) is preserved.

    Gradients are the precision-sensitive path in the low-bit training literature (NVFP4 applies stochastic rounding to gradients only, [arXiv 2509.25149](https://arxiv.org/abs/2509.25149)), so the fp8 backward is opt-in. Both kernels take e4m3 only; DeepGEMM has no e5m2 operand.

The native path requires the `deep_gemm` wheel, built into the **Blackwell** image only (its kernels are the SM100 block-scaled grouped ones). The load refuses `lowp_backend: native` wherever `deep_gemm` is not installed, the Hopper image included; the check is on the package, not the GPU. It also refuses a `deep_gemm` older than 2.8.2, or one whose version does not read as dotted integers. A repository mounted into an earlier Blackwell image finds such a build: that build leaves part of the fp8 weight gradient unwritten and rounds the MXFP4 cast differently, so rebuild the image with `make build-blackwell`. Expert TP is refused with it at config time, and FSDP2-managed experts (`ep_size: 1`) are cast every call, as on the simulated path. DeepGEMM officially targets SM90 (Hopper) and SM100 (B200/GB200), and JIT-compiles for the device's own family target: `sm_100f` on a B200, `sm_103f` on a **B300**.

## Frozen expert banks

`frozen_quantized_experts: true` keeps each rank's slice of a release's packed NVFP4 or MXFP8 experts in the shipped layout as a frozen base under LoRA. Each expert GEMM dequantizes its bank to bf16, forward and backward (`FrozenExpertBank`, `halo/kernels/lowp/frozen_bank.py`). No bf16 copy persists between GEMMs, and the banks take no gradient. This is the release's own precision, not QAT. The releases it reads: [Inkling 2](../models/inkling2.md#frozen-quantized-experts), Inkling-2-Mini's included, and [Muse Spark's NVFP4 release](../models/muse-spark.md#nvfp4-release).

**Requirements**, enforced at config time:

- `expert_parallel_size` ≥ 2 and `expert_tensor_parallel_size: 1`. A bank is sliced on the expert axis only, so every expert-TP rank would hold the full FFN width.
- `ep_lazy_loading: true` and `merge_expert_lora_on_save: false`.
- `use_peft: true` with a LoRA target outside the routed experts.
- `lowp_precision: bf16` or `lowp_apply_moe_experts: false`. A bank's GEMM reads the packed weights, so the expert fake-quant would never run. Inkling 2, Inkling-2-Mini and Muse Spark hold no dense MLP or shared expert outside their banks, so on them the second leaves nothing to convert and the load refuses it: keep `lowp_precision: bf16`.

`reject_unsupported_model` refuses three more cases off `config.json`, before the process groups:

- `frozen_quantized_experts` on a family whose EP layer holds no banks;
- expert LoRA targets on a family that declares `frozen_expert_lora_refusal` (Muse Spark);
- with the option off, a release only banks can hold: its family declares slots for the `quant_method` its `quantization_config` names, and no transformers conversion for its model types dequantizes the experts. transformers would skip the quantization with a warning and cast the packed codes by value, or fail on their shapes after reading the checkpoint. Inkling-2-Mini's release has such a conversion and loads as bf16.

Every other load of such a release, a frozen reference or teacher, the reward scorer or a checkpoint tool, is refused before it reads a weight; a model load names this option ([Checkpoints → Quantized checkpoints](../reference/checkpoints.md#quantized-checkpoints)).

**Declaring a release layout.** The family spec lists one `FrozenExpertSlot` per projection in `frozen_expert_slots`. A slot names the live weight, the release's stem and the sidecar scheme the release writes:

- Each scheme names the `quant_method` its release declares (`modelopt` for both).
- `AMAX_DENOMINATOR_SIDECARS` (Inkling 2) reads `_scale` block scales into transformers' `_scale_inv` target, and the global scale as `_amax` over a scalar `_outer_scale_denominator`.
- `MODELOPT_SIDECARS` (Muse Spark) reads `_weight_scale` block scales and the global `_weight_scale_2` as stored. It leaves `_input_scale`, a static activation scale, unread: the planner loads it nowhere and reports it nowhere.

The family's EP layer lists `EPFrozenBankMixin` (`halo/distributed/expert_parallel/moe_layer/frozen_banks.py`) before its base. The mixin sets `SUPPORTS_FROZEN_BANKS`, which `frozen_bank_families()` unions for the config gate and the lazy gate.

**Loading.** Before the lazy plan runs, `apply_frozen_bank_slots` (`halo/model_loading/parallel/frozen_experts.py`) swaps each meta expert container's bf16 weights for buffers sized from the safetensors headers. Each rank reads only its expert rows, and every buffer keeps its stored dtype.

- A container whose projections the release stores as floats (BF16, F16 or F32) keeps its parameters and takes the bf16 expert path.
- A container that mixes packed and float projections is refused, and so is a checkpoint with no packed container.
- An NVFP4 bank's global scale is per expert, `[E]`, or per expert and row group, `[E, G]`: `G` equal groups of rows in order. ModelOpt's fused gate/up stores one per half, and each row's block scales multiply its own group's global.

**Gathers and export.** A frozen layer refuses every expert gather: a merged save, weight sync, a gathered export. The verdict reads the layer's kind, which every rank shares, so all ranks raise before a collective. The bank buffers are non-persistent: checkpoints never carry them, and every load reads them from the release.

A run saves its adapters, and they resume a Halo run. `merge_peft_adapters.py` folds an adapter whose rewritten tensors the release stores as floats (attention), and refuses one that rewrites a packed tensor ([Streaming merge](peft.md#streaming-merge)). What serves each family's adapters is on its page. MFU and S-MFU count the banks as frozen expert weights.

On CUDA a bank whose input width `K` is a multiple of 256 dequantizes in one fused Triton kernel, `dequantize_bank_triton` (`halo/kernels/lowp/dequant_triton.py`), bit-identical to the eager `dequantize`, on SM 8.9 or newer: both kernels load e4m3, which Triton does not lower on older GPUs. The kernel reads a row's global scale at `row // (N / G)`, so a per-expert scale is the case `G = 1`. `supports_fused_dequant` is the rule. A CUDA bank at any other `K`, or on an older GPU, takes the eager path and logs one warning per format and `K`, and a CPU bank is always eager. The kernel has one binary per format and `K`, which the load-time warm-up (`warm_attention_kernels`) compiles on every rank behind its barrier, so no rank compiles between a dispatch and its combine. Timing: [Inkling 2 → Measured](../models/inkling2.md#measured) and [Muse Spark → NVFP4 release](../models/muse-spark.md#nvfp4-release).

## Formats — MX vs NV

A block-scaled format is defined by element type, scale type, and block size. MX (OCP Microscaling) uses a power-of-two `e8m0` shared exponent per 32-element block. It is coarse but cheap and exact, so the simulated weight round-trip compiles bit-identically. NV (`nvfp4`) uses a finer `e4m3` scale per 16-element block. It is more accurate, but the non-power-of-two divide does not compile bit-identically, so its weight round-trip takes the fused kernel instead of a compiled one.

A NaN weight stays NaN through every simulated format. An MX block whose amax is NaN takes `e8m0`'s spec `0xFF` NaN code; without it, `e2m1` (which has no NaN encoding) would decode the poison as a finite `format_max × 2^-127` block and a diverged run would be reported as near-zero weights.

nvfp4 propagates NaN through its `e4m3` block scale and fp32 global scale. The native mxfp4 cast has no such code: a NaN element keeps its group's scale and takes a finite non-zero code, and an inf takes one under a 2^127 scale. Its flag is the only guard, so a non-finite expert weight raises after the last converted layer of that forward. `quantize_to_lowp.py --verify` refuses to export a checkpoint holding inf/NaN rather than writing a corrupt one.

`nvfp4` is **two-level**: a per-tensor fp32 global scale brings the tensor's amax up to `e4m3`'s maximum, and each block's `e4m3` scale is relative to it. An absolute `e4m3` block scale would underflow to zero for any block whose amax falls below `E2M1_MAX ×` half of `e4m3`'s smallest subnormal, `5.86e-3`, and quantize that whole block to zeros with no error. The threshold covers residual-scaled `down_proj` init (`0.02/√(2L)`).

The global scale is rounded up to a **power of two**, under which `e4m3` rounding is invariant while the block scale stays in `e4m3`'s normal range. An EP rank quantizing its `[E/ep, …]` expert shard and `quantize_to_lowp` quantizing the gathered `[E, …]` checkpoint then produce bit-identical weights despite their differing tensor amax.

That bit-identity holds for a block whose `e4m3` scale stays at or above `e4m3`'s smallest normal, `2^-6`, under the larger, gathered global scale: a block amax of at least `2^-14.8` to `2^-13.8` of the tensor's, depending on how the global scale rounded. Below it the block scale is subnormal, rounds on an absolute grid, and the shard and the gathered tensor can dequantize the block differently. A shard whose global scale equals the gathered one matches on every block. A tensor-parallel shard of a dense projection quantizes against its own global scale and follows the same rule. MX needs no second level: `e8m0` spans `2^±127`.

| Format | Element | Scale | Block | Accuracy | Weight quant |
|--------|---------|-------|-------|----------|--------------|
| **mxfp8** (OCP MX) | e4m3 | e8m0 (pow-2) | 1×32 | best (fp8) | compiled |
| **mxfp4** (OCP MX) | e2m1 | e8m0 (pow-2) | 1×32 | coarsest fp4 | compiled |
| **nvfp4** (NVIDIA) | e2m1 | e4m3 + per-tensor fp32 | 1×16 | best fp4 | fused kernel |
| DeepGEMM native fp8 | e4m3 | UE8M0 (pow-2) | act 1×128, weight 128×128 | — | (native kernel) |
| DeepGEMM native mxfp4 | e2m1 (act fp8) | UE8M0 | act 1×128, weight 1×32 | — | (native kernel) |
| MoK native mxfp8 (`moe_backend: mok`) | e4m3 | e8m0 (pow-2) | 1×32, both operands and gradients | — | (native kernel) |

`lowp_precision` exposes three formats (`LOWP_RECIPES`): **`fp8`** = mxfp8; **`fp4`** = nvfp4 (the accurate fp4; validate an nvfp4 deployment); **`mxfp4`** = OCP fp4, whose power-of-two scale lets its cached weight quant compile bit-identically. Pick by deployment target.

In the cache-hit steady state all three formats quantize activations with the fused kernels, so none runs the eager activation quantization: a simulated mxfp4 step runs at 0.93–0.99× of bf16 throughput on 8× H200 (the ep8 rows under [The simulated path](#the-simulated-path)). DeepGEMM's native recipes (UE8M0 scales over 1×128 activation groups, and 128×128 blocks for the fp8 weight) are coarser still; use the simulated path when you need exact mx/nv numerics.

Published end-to-end gains over bf16: MXFP8 1.13× on DeepSeek-V3 (256 GB300, Megatron Bridge), 1.22× on DeepSeek-V3 671B (TorchAO #4798) and 1.22× on GPT-OSS 120B (64 B300, across containers); MXFP8 on the attention projections alone 1.19× on DeepSeek-V3 671B (64 GB300, TorchTitan). NVFP4 adds about 3% over MXFP8 on Nemotron 3 Super and reaches 1.34–1.37× on DeepSeek-V3 with MXFP8 attention projections. NVFP4 pretraining keeps about the last 15% of blocks in bf16 ([arXiv 2509.25149](https://arxiv.org/abs/2509.25149)).

The gpt-oss release stores its experts in MXFP4; Halo decodes them to bf16 at load, in the lazy EP and PP loaders, or fine-tunes from the BF16 mirror (`unsloth/gpt-oss-*-BF16`) ([GPT-OSS](../models/gpt-oss.md#configs)). bf16 with stochastic-rounding master weights is the floor ([BF16 Optimizer](bf16-optimizer.md)).

## QAT → low-precision inference

The simulated path is QAT: the bf16 master is quantized to the block-scaled format for every forward, so the trained weights stay accurate under that format at inference. The native path uses other block layouts (fp8: weight 128×128, activation 1×128), so this export does not reproduce it. To export, convert the checkpoint once:

```bash
python scripts/after_training/quantize_to_lowp.py \
    --input_dir  <large-volume>/checkpoints/my-model \
    --output_dir <large-volume>/checkpoints/my-model-mxfp8 \
    --lowp_keep_first_blocks 1 --lowp_keep_last_blocks 1 \
    --format mxfp8            # or mxfp4 / nvfp4
```

Pass the run's **scope** back in; the weights do not carry it. `--lowp_apply_dense_mlp`,
`--lowp_apply_moe_experts`, `--lowp_keep_first_blocks` and `--lowp_keep_last_blocks` are the four
config fields verbatim, at the config's defaults; the bools take the `--no-` form to turn off. A negative
window is refused, as training refuses it.

Pass the run's precision flags too: `--bf16`, or `--no-bf16` for a run that computed in fp32;
`--fp16` is refused, as training refuses `fp16: true` under a low `lowp_precision`. With neither, the export reads
them from the checkpoint's `training_args.bin`. Only the base Trainer save writes that file: Halo's own savers take
every save with EP layers, FSDP2, TP, CP, PP or an MTP head and write none. It is a pickle, so it is read only under
`--trust_remote_code`, and one that does not unpickle (its arguments class changed since the run, or the file is
damaged) stops the export with the flags as the remedy.
With no record either, a selection stored in bf16 exports as bf16, and one stored in fp32 is refused before any write,
as an fp32 master is quantized from its bf16 copy under `bf16: true` and as it is under `bf16: false`. The forward quantizes the master's copy at that compute dtype, the expert GEMMs and FSDP2's
`param_dtype` bf16 copies alike, so the export rounds an fp32 master (a `checkpoint-N` under `fp32_experts` or
`fp32_non_ep_params`) to that dtype before quantizing it. A weight stored narrower than the compute dtype, such
as the bf16 `save_model` export of a run that computed in fp32, is refused before any write: the save rounded
away bits the forward quantized. The manifest records the dtype as `compute_dtype`.

The export builds the model from the checkpoint's `config.json` on the meta device, without weights, and plans
each stored key onto the live name `from_pretrained` loads it into, so a remote-code family needs
`--trust_remote_code` (on by default, as the input is a local checkpoint). A checkpoint whose config does not
build is refused. The kept-block window resolves through the same helper the training conversion uses, over the
block count that model's text decoder holds, as training counts it, so an exempted block exports in bf16
exactly as it trained, whatever blocks hold no quantized weight and whatever `--include` narrows to. A selected
weight at or past that count (a stored MTP head in the trunk's numbering) is refused under a window; pass
`--exclude` to leave it out.

That numbering must be unambiguous. When the selected weights carry two `layers.N` stacks, such as an
MTP/draft head or a vision tower spelled past the exclude fence, the export refuses the keep window and names
both roots, since block `N` would mean two different blocks and the window would hold back whichever one it
hit. Narrow `--include`/`--exclude` to the text backbone, or export without a window.

This writes block-scaled MLP and expert weights under Halo's own `block_scaled` manifest, copying attention/norm/embed/bias unchanged.

What the export quantizes comes from the two rosters that decide what QAT quantized. A dense projection is a 2-D matrix whose live name `is_dense_mlp_projection` accepts, the rule `apply_lowp_compute` converts by. The rule reads the live name `from_pretrained` loads the stored key into, so the hub spelling does not decide. DeepSeek-V4's `ffn.shared_experts.w1` loads into a shared expert's `gate_proj` and exports quantized, while LFM-2's dense `feed_forward.w1` stays `w1` live and exports in bf16. So do an attention gate, a compressor gate and a router projection spelled like an MLP projection (Muse Spark's `self_attn.gate_proj`, Inkling 2's `self_attn.o_proj.gate_proj`, DeepSeek-V4's compressor `gate_proj`, ZAYA's `mlp.gate.down_proj`), as each trained. An expert weight is matched by its hub spelling against the family specs' declared expert layouts: fused (`HF_FUSED_EXPERT_KEYS`, the same names the sharded merge and the un-fuse tool read) and per-expert un-fused (`gate_proj`/`up_proj`/`down_proj`, `w1`/`w3`/`w2`). `--no-lowp_apply_moe_experts` declares the experts out of scope when training left them in bf16, and a 3-D bank never takes the dense branch, so Step-3.7's `moe.gate_proj.weight` banks stay bf16 there too.

A stored MTP head is the one weight the export quantizes that no QAT forward ran: the training forward never runs the head, so its projections are quantized from the master as post-training quantization.

A MoE checkpoint whose experts match none of the roster's spellings (Inkling's hub `experts.w13_weight` / `w2_weight`), or a 3-D bank under a spelling no EP layer class declares as fused (Step-3.7's per-layer `moe.gate_proj` / `moe.up_proj` stacks), is refused before any write rather than copied through under a `quantization_config` that claims QAT parity. Gathered saves write those hub spellings, so an Inkling composite or Step-3.7 has no low-precision export of its experts.

A VLM's vision tower and projector are excluded on top of that: the dense conversion runs inside the text backbone only, so a quantized tower would compute in a format training never saw.

Fused 3-D expert banks take their contraction axis from the family spec of the text tower's type, so a multimodal wrapper or remote-code checkpoint quantizes on the correct axis and a dense tower under a MoE family's spelling exports as dense; 2-D `*.weight` matrices block along the last axis, the `in_features` of an `[out, in]` Linear, as the QAT forward does.

A weight whose contraction axis is not block-divisible is copied through in high precision rather than silently mis-blocked. Before any write, the export checks that each layer's fused GLU banks chain on the family's declared axis: read on it, `gate_up_proj` must take the width `down_proj` returns and return twice the width `down_proj` takes, which a swapped axis breaks even when `down_proj` is square (gpt-oss's 2880×2880). `--verify` cannot see the axis, since a block-scaled round trip is accurate on any axis. It reports the max round-trip dequant relerr and raises past the format's own error (mxfp8 0.08, nvfp4 0.25, mxfp4 0.35), naming the worst tensor, before the index and `config.json` are written, so the rejected export does not load. That catches a non-finite weight and one whose blocks pair outliers with elements that round to zero, which matters for a checkpoint that never trained in the format.

A source that holds quantized weights is refused before any write, on the claim every model load reads ([Checkpoints → Quantized checkpoints](../reference/checkpoints.md#quantized-checkpoints)): a `quantization_config` in its `config.json` (a release, or an earlier export), a float code narrower than 16 bits, packed tensors beside a ModelOpt `hf_quant_config.json`, or a selected weight stored as integer codes. Read as values, those codes are another model, and their scales would ride through as unknown tensors.

`--include` only narrows that set; `--exclude` replaces the vision-tower/norm fence. `--output_dir` must differ from `--input_dir`.

The export writes these per quantized weight `<name>`:

- `<name>.weight_packed` (`float8_e4m3fn` for mxfp8, `uint8` with two `e2m1` nibbles per byte for fp4), `<name>.weight_scale` (one per block), `<name>.weight_shape` (the original shape, since packed fp4 data halves the contraction axis).
- `<name>.weight_global_scale`, for nvfp4 only, follows compressed-tensors' convention: shape `[1]`, `E4M3_MAX × E2M1_MAX / amax` (rounded to a power of two), and an element is `code × weight_scale / weight_global_scale`. A loader that drops it reads the tensor rescaled by up to `E4M3_MAX × E2M1_MAX`. An all-zero weight stores `1.0`, compressed-tensors' own value for it, never the `+inf` its amax implies, which vLLM's max over a fused layer's partitions would spread to every partition; a nonzero weight too small for the scale's fp32 range is refused.
- The contraction axis is per weight, from `quantization_config.json`'s `weight_axes` map, since fused 3-D experts differ by family: gpt-oss contracts on axis 1, the rest on the last. The manifest's single `contraction_axis` is only the fallback for names absent from that map.
- `quantization_config.json` also carries a `scope` block recording what this export reproduced: `apply_dense_mlp`, `apply_moe_experts`, `keep_first_blocks`, `keep_last_blocks` (the flags, minus the `lowp_` prefix) plus the resolved `kept_blocks` indices, beside `compute_dtype` and `merged_adapter`. Under `block_scaled` the whole manifest is also stamped into the output `config.json` under `quantization_config`. Under compressed-tensors `config.json` carries compressed-tensors' own config instead, and the manifest is only in the sidecar.

The dequantized weight is the simulated QAT forward's weight bit for bit; `halo.kernels.lowp.quantization.dequantize` is the reference reader (its nvfp4 `global_scale` is the reciprocal of the stored one). The CPU tier decodes the export with readers written from the format definitions instead, on every family of the tiny roster and each scope, and holds it to the converted model: the tensors the export quantizes are exactly those its conversion quantizes, and each decodes to that quantization (`tests/cpu/checkpoint/test_lowp_export_roster.py`). Serving engines do not load this manifest as-is.

A merged LoRA adapter is the exception. Training computes `Q(W)x + BAx`, the adapter in bf16 beside the quantized base, while a merged checkpoint stores `W + BA`, which the export quantizes whole, rounding away part of a small adapter delta. The export warns on a merged source that keeps the adapter beside the weights (`original_adapter_config/` from `merge_peft_adapters.py`, `resume_adapter/` in a merge-on-save `checkpoint-N`) and records `merged_adapter: true` with that caveat in the manifest note. The final `save_model()` of a `merge_expert_lora_on_save` run keeps neither, so its export carries no such mark. What trained is the base quantized under the run's scope with the bf16 adapter beside it: export the base checkpoint the run loaded and keep the adapter.

`--dequantized` writes a plain checkpoint instead: each weight the export would quantize, read back from its block-scaled form and stored under its own name at the source's dtype, with no manifest and no `quantization_config`. Under `--export_format compressed-tensors` the read-back includes the gate/up scale sharing described below, so the values are the ones vLLM decodes. A bf16 forward over that checkpoint is the export served with bf16 activations, which the [loss report](#calibrating-nvfp4-input-scales) scores. A weight whose dtype cannot hold its dequantized values exactly is refused. An fp16 source stops before that, since every export refuses a weight stored narrower than the compute dtype the QAT forward quantized from.

### Serving the export with vLLM

`--export_format compressed-tensors` writes the same weights in the layout compressed-tensors' compressors read, which vLLM loads through its `compressed-tensors` quantization method. The default stays `block_scaled`, since a checkpoint with fused 3-D expert banks, which this layout refuses, would otherwise fail by default.

- mxfp8 keeps unpacked `e4m3` data under `<name>.weight`. mxfp4 and nvfp4 pack it under `<name>.weight_packed`. Every format stores `<name>.weight_scale`, nvfp4 adds `<name>.weight_global_scale`, and no format writes `weight_shape`.
- `config.json` carries the `quantization_config` compressed-tensors serializes for its MXFP8, MXFP4 and NVFP4A16 presets, with `re:` targets that match exactly the quantized modules. MX declares dynamic input activations, as QAT quantized both GEMM operands. nvfp4 is weight-only (NVFP4A16), since an engine's W4A4 needs a calibrated static input scale, unless `--calibration` names the directory [the calibration pass](#calibrating-nvfp4-input-scales) wrote: then the config is compressed-tensors' NVFP4 preset, activations quantized under those scales (W4A4), and each quantized module also stores `<name>.input_global_scale` ([Exporting the scales](#exporting-the-scales)).
- vLLM reads a MoE expert as one Linear per `<experts>.<i>.<proj>`, so a fused 3-D bank is refused before any write. A family whose hub checkpoint stores one tensor per expert (its spec's `per_expert_keys`) un-fuses first with `scripts/after_training/unfuse_moe_experts.py`. A family whose hub layout is fused (gpt-oss, Gemma 4, Mistral 4, ZAYA, a bf16 Muse Spark) has no compressed-tensors export of its experts, as the un-fuse tool refuses it. vLLM loads gpt-oss's and Gemma 4's experts only fused, and vLLM 0.32.0 registers no class for Mistral 4, ZAYA or Muse Spark ([Which families each engine serves](../infrastructure/rollout-servers.md#which-families-each-engine-serves)). gpt-oss serves quantized only from its release's own MXFP4 `<proj>_blocks` / `<proj>_scales` layout, which this export does not write. Serve those families in bf16, or keep `block_scaled` for Halo's own reader. Stock vLLM 0.32.0 registers no `qwen4_moe` class; `halo:vllm-0.32.0` serves Qwen4's composite release through a source edit, and a compressed-tensors Qwen4 export is unverified there.
- A gateless MoE (Nemotron-H: up and down projections, no gate) has no compressed-tensors expert export either. vLLM 0.32.0's compressed-tensors MoE method reads one scheme off expert 0's gate, up and down projections, looks the missing gate up as `None` and raises `All MoE projections need to have same quantization scheme`, so the export refuses before any write. Its dense projections export with `--no-lowp_apply_moe_experts`, which matches the run only if it left its experts in bf16.
- vLLM takes one scheme per fused layer, a dense MLP's `gate_proj` with its `up_proj` and all three projections of an expert, so an `--include` or `--exclude` that quantizes only part of one is refused before any write. A dense `down_proj` stands alone.
- vLLM loads `gate_proj` and `up_proj` (an expert's `w1` and `w3`) into one merged layer and can decode nvfp4 under one global scale for it: a dense `gate_up_proj` takes the largest stored divisor, and most MoE backends take the gate's. QAT quantizes each projection with its own power-of-two global scale, so the two can differ. The export writes each pair under the larger of its two global scales and steps the other projection's `e4m3` block scales down by the same power of two. That is exact unless a stepped-down scale falls below `e4m3`'s smallest normal (2^-6) and rounds to a subnormal, which moves a served weight by at most half a subnormal step times the `e2m1` max, about 2e-6 of the layer's largest weight, far inside nvfp4's own error. Those scales are written rounded, the largest change is logged before the write, and the export refuses only if it passes the `--verify` tolerance.

The layout targets vLLM 0.32.0, the release in `halo:vllm-0.32.0`. On Hopper its kernels for these formats run weight-only, so served logprobs track the quantized weights, not the QAT forward, whose activations are fake-quantized too. The CPU tier holds the written `quantization_config` to what that release's compressed-tensors serializes for each preset, recorded by `tests/common/compressed_tensors_presets.py` in the upstream image `Dockerfile.vllm` builds on. Once `Dockerfile.vllm` builds another vLLM release, that check fails until the record is taken again in that release's upstream image.

### Calibrating nvfp4 input scales

An engine that serves nvfp4 with quantized activations (W4A4) loads one static global scale per quantized input, where the simulated forward takes it from each tensor it receives. `scripts/after_training/calibrate_lowp.py` measures those scales over a fixed draw of dataset rows and writes them to a directory of their own, and `quantize_to_lowp.py --calibration` writes them into a compressed-tensors nvfp4 export ([Exporting the scales](#exporting-the-scales)).

```bash
python scripts/after_training/calibrate_lowp.py <calibration>.yaml                        # one rank
torchrun --nproc_per_node=2 scripts/after_training/calibrate_lowp.py <calibration>.yaml   # two ranks, EP or DP
```

The config is an SFT config. The tool builds the SFT trainer through `build_trainer` of `scripts/training/sft.py` and runs that trainer's evaluation loop over the rows, forward only, so the checkpoint, the dataset rendering, `max_length` and the parallelism layout load as an SFT run of the config loads them, and a MoE calibrates under the expert parallelism that trains it. Three fields are its own: `calibration_rows` rows (512 unless set) are drawn from the tokenized train split under `calibration_seed`, and `calibration_baseline` names an earlier pass to report against. `output_dir` receives the result.

- **Observed inputs.** Under `lowp_precision: fp4` the pass observes the input of every module `lowp_computing_modules` lists, the roster the run's `lowp_*` scope produced: each converted dense projection (a forward pre-hook), and each projection of an EP layer's grouped GEMM, named as the layer stores its 3-D expert weights (`gate_proj`, `up_proj` and `down_proj`, `gate_up_proj` and `down_proj` where they are fused, GptOss's `gate_proj_gmm` and `up_proj_gmm` beside `down_proj`, or Nemotron-H's `up_proj` and `down_proj`), handed over by the layer's `set_expert_input_observer` ahead of the fake-quant. The kernel warm-up is not observed, and the per-expert loop path refuses an observer. The forward is the simulated W4A4 one, so a deeper layer is measured on what it receives once the layers before it are quantized. Under `lowp_precision: bf16` no input is observed: the pass scores, and with `calibration_gptq_format` it also takes each in-scope weight's Hessian from that forward ([GPTQ rounding](#gptq-rounding)).
- **Statistics.** Per site, the largest absolute input and the number of tokens that reached it: one value for a dense projection, named by its module, and one per expert in global expert order for an EP layer's `<layer>.<projection>`. Each rank fills its own experts' entries, and one MAX and one SUM across the ranks make the totals. A NaN enters the MAX as inf, so the non-finite refusal sees it whichever rank held it. Every rank derives the scales from the totals, so a refused site raises on all of them.
- **Scale.** `input_global_scale` is stored like the export's `weight_global_scale`: the reciprocal of `nvfp4_global_scale(amax)`, a power of two. Under it a block quantizes exactly as under the simulated forward's own scale, since the two differ by a power of two that the block's `e4m3` scale takes up. There are two exceptions: an input past `E4M3_MAX × E2M1_MAX` times that divisor, which is at least the calibrated abs-max, clips, and a block so far under the calibrated abs-max that its `e4m3` scale turns subnormal loses precision.
- **Unreached experts.** An expert no row reached, or one that received only zeros, takes the scale of the largest abs-max among its projection's experts, never `1.0`, which would stand for an abs-max of 2,688. The manifest counts them per site and the pass warns with the total. A projection where no expert received a nonzero input, or a non-finite abs-max, is refused with nothing written.
- **Files.** `lowp_calibration.json` records `version`, `lowp_precision`, `format`, the `lowp_*` `scope`, `model`, `rows` (`split`, `count`, `seed`, `tokens`, `max_length`, the `labels` settings that pick the scored tokens, `train_on_completions_only`, `train_on_last_assistant_only` and, under the first, `assistant_message_template`, and a `fingerprint` over every row's token ids and, for packed rows, its `seq_lengths`), `layout`, `eval_loss`, and per site its `kind` (`dense` or `experts`), `groups` and `unreached` count. `lowp_calibration.safetensors`, written by an observing pass only, holds `<site>.input_amax`, `<site>.input_tokens` and `<site>.input_global_scale`. Both files carry one `generation`, and a reader refuses statistics beside another pass's manifest. A baseline is refused when its rows, its `labels` or its `per_device_eval_batch_size` differ: `eval_loss` is the mean of each batch's token mean, so a `padding_free` pass at another batch size scores the same rows to another loss.
- **Refused before any load.** The MX precisions, whose inputs take a scale per block at run time. A non-default `lowp_backend` under fp4. Tensor, context, expert-tensor and pipeline parallelism, `init_from_scratch`, `use_peft` (merge the adapter first) and `token_sources`. Padding, which is `per_device_eval_batch_size` above 1 without `padding_free`, or any `pad_to_multiple_of` (the collator refuses one beside `padding_free`): padded positions run through every observed GEMM, so the statistics would follow how rows are padded and batched. `generate_eval_examples`, whose generated tokens would be observed beside the rows. On more than one rank, `accelerator_config`'s `split_batches`, which gives a rank fewer rows a batch than the eval batch size the baseline comparison goes by, and `dispatch_batches`, which cannot hold rows of different lengths. `torch_compile`, since the observers would count what dynamo's tracing of each hook leaves them, and one evaluation gains nothing from a compile. A dataset saved in shards across several ranks, where each rank would draw its own rows. A `calibration_rows` that is not a multiple of the rank count times `per_device_eval_batch_size`, since the evaluation loader fills a short last batch with repeated rows.
- **Refused after the load**, on every rank before the forward: a train split without `input_ids` or carrying images, or one holding fewer than `calibration_rows` rows after tokenization and packing. Raw image rows reach the collator untokenized, so the rows `fingerprint` has nothing to read, and it reads no `pixel_values` of a pre-processed image split; calibrate on a text dataset.

The loss an export costs is read in three steps over the same rows:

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

Step 3 logs the loss increase and records it under `baseline` (`dir`, `model`, `lowp_precision`, `eval_loss`, `loss_increase`): bf16 against the export dequantized with bf16 activations, which is what the weight-only export serves. A baseline that rank 0 cannot read, or whose rows `fingerprint` differs, is refused on every rank before the forward. The fp4 pass's own `eval_loss` is the simulated W4A4 loss over those rows, whose activation scale is each tensor's own. What a W4A4 export costs under its static scales is read from an engine's logprobs ([Serving W4A4 on Hopper](#serving-w4a4-on-hopper)).

#### Exporting the scales

```bash
python scripts/after_training/quantize_to_lowp.py \
    --input_dir <checkpoint> --output_dir <checkpoint>-nvfp4-w4a4 \
    --format nvfp4 --export_format compressed-tensors --calibration <calibration>
```

- **What is written.** Each module the export quantizes gets `<module>.input_global_scale`, shape `[1]`, fp32, the pass's `input_global_scale` for its input. Each module is looked up under the name the loaded model gives it, which the pass names its sites by, and written under its stored name: DeepSeek-V4 stores `ffn.shared_experts.w1` and `ffn.experts.<i>.w1` and loads `mlp.shared_experts.gate_proj` and the EP layer at `mlp`. A dense projection reads the site of that name. An expert's projection `<layer>.<experts>.<i>.<proj>` reads the site of the EP layer it loads into at index `i`, by the projection's position in the family's per-expert layout: `gate_up_proj` for gate and up where the layer observed them fused (one input feeds both), else `gate_proj` or `up_proj`, and `down_proj`. Every expert has a value, an unreached one its projection's largest ([Unreached experts](#calibrating-nvfp4-input-scales)). vLLM loads a dense layer's partitions into one `input_global_scale` per partition and quantizes under their largest, and a MoE layer's into `w13_input_global_scale` `[E, 2]` and `w2_input_global_scale` `[E]`.
- **The config** is what compressed-tensors serializes for its NVFP4 preset: `input_activations` with `dynamic: "local"` (block scales at run time under the static global one) and `observer: "static_minmax"`, recorded beside the other presets by `tests/common/compressed_tensors_presets.py`. `quantization_config.json` records the pass under `input_scales` (`dir`, `model`, `rows`, `seed`, `tokens`, `fingerprint`, `eval_loss`), `null` for a weight-only export.
- **Refused before any write.** `--calibration` with mxfp8 or mxfp4, whose activations take a scale per block at run time, with Halo's own `block_scaled` layout, which no engine reads, and with `--dequantized`, scored with bf16 activations. A checkpoint that stores an [MTP head](mtp-heads.md) (a release, a bf16 run that trained one, or `reattach_vision_tower.py`'s output), named before the calibration is read: no pass observes the head, since an fp4 run builds none and a forward without one never runs its stored weights. Without a keep window, a head under `mtp.*` (Qwen3.5, Qwen3-Next) cannot be left out with `--exclude`, as the targets naming the trunk's projections match its modules, so its checkpoint exports weight-only, which quantizes the head with the trunk. Under a `lowp_keep_*` window that holds the head's index in bf16, the targets no longer reach it, and `--exclude` with `mtp\.` added writes the calibrated export. A head stored as decoder layers past the trunk (GLM-4 MoE Lite) can: `--exclude` with its layers added keeps it in bf16 beside a calibrated trunk, and the refusal prints the whole value to pass, since `--exclude` replaces the default. A directory of a scoring-only pass, or of a pass over another format or another `lowp_*` scope than the export restates. A module the export quantizes that no site of its kind covers, a site no module of the export reads (a module the scope covers and `--include` or `--exclude` keep in high precision counts as reading its site, and gets no scale), and an expert site counting other experts than the checkpoint holds: each means the pass observed another model or scope. vLLM allocates its input scales with `torch.empty` and fills only what the checkpoint holds, so a scale left out would load as uninitialized memory with no error.

#### Serving W4A4 on Hopper

vLLM 0.32.0 builds a W4A4 layer from the export (`use_a16=False`), but on Hopper the default kernels never quantize an activation: the nvfp4 linear goes to Marlin and the MoE to Marlin or Humming, which read no input scale, so the export serves as W4A16. `--linear-backend emulation --moe-backend emulation` quantize each activation under the checkpoint's static scale. 

Measured on one H200 (vLLM 0.32.0) over 256 held-out UltraChat rows, the export calibrated on 512 others, loss against bf16 in the same engine:

| | Qwen3-0.6B | Qwen3-30B-A3B-Instruct-2507 |
|---|---:|---:|
| W4A4 export, emulation | +58.2 mnat | +5.9 mnat |
| W4A4 export, default kernels | +36.7 mnat | +6.3 mnat |
| A16 export, default kernels | +36.7 mnat | +6.3 mnat |

The default kernels serve the W4A4 export as the A16 one. Under emulation the scales vLLM holds are the export's (56 of 56 linears, 48 of 48 MoE layers, where the MoE backend keeps one per layer, its experts' largest input range). The emulation MoE backend refuses the A16 scheme, so its W4A4 row is set against Humming's A16, which computes otherwise. These are bf16 releases quantized after training, not QAT checkpoints.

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
- **Where it runs.** An expert is rounded on the one rank that holds it and receives all its tokens, so a MoE pass needs `expert_parallel_size` equal to the world size. A dense projection's Hessian is summed across the ranks and its weight gathered, and the ranks take the dense projections in turn. An expert that received fewer than `calibration_gptq_min_tokens` tokens (128 unless set) is left out and rounded to nearest by the export. Every rank writes its codes into `output_dir`, so a pass across nodes needs a filesystem they all share.
- **Memory.** Each rounded input keeps a `columns x columns` fp32 Hessian per local expert for the whole pass: 109.5 GiB over Qwen3-30B-A3B's 6,144 expert-layers, 13.7 GiB a rank at expert parallelism 8. A rank whose Hessians would pass `calibration_gptq_budget_gib` (24 unless set) is refused before the forward, on every rank. Qwen3-235B-A22B's take about 858 GiB, 107 GiB a rank at expert parallelism 8, so it is refused; a pass per block of layers is not built. A dense projection's Hessian sits on every rank, so a dense model's share is set by its config at any rank count: Qwen3-8B's take 22.5 GiB a rank, just under the default.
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

Without `lowp_backend: native` low precision runs the fake-quant oracle. The master weight stays bf16/fp32 and the checkpoint is unchanged.

These are refused at config or load time:

- any trainer but SFT and teacher distillation, which quantizes only the student ([QAD](../training-methods/distillation/teacher-distillation.md#quantization-aware-distillation));
- `lowp_backend: native` on any trainer but SFT, as no test trains another on DeepGEMM's kernels or on MoK's MXFP8 ones (under `moe_backend: mok` the remedy is to drop the `lowp_*` settings and train MoK's bf16 kernels);
- a `quantization_config` (QLoRA/bitsandbytes, whose weights are not plain `nn.Linear`);
- `fp16: true` masters;
- both `lowp_apply_dense_mlp` and `lowp_apply_moe_experts` false, which would apply low precision to nothing;
- `lowp_apply_moe_experts` on a MoE no EP layer wraps (`use_grouped_gemm: false` with `expert_parallel_size` and `expert_tensor_parallel_size` both 1, or a MoE with no family spec), refused before any weight read, as only an EP layer quantizes routed experts (`lowp_apply_moe_experts: false` keeps the dense scope there);
- an [MTP head](mtp-heads.md#refusals);
- pipeline parallelism, whose stages re-base block indices so the `lowp_keep_*` windows would land on each stage's own ends ([PP rejected combinations](../parallelism/pipeline-parallelism.md#rejected-combinations)).

At trainer setup, `verify_lowp_conversion` checks the built model against the config in both directions: with `lowp_precision` on it must hold a module that computes in low precision, and with it off none. It counts as the loader does, so a loop-path EP layer (below), which stores the format and never applies it, counts as bf16. The loader keeps that, so the check catches a model built outside it, such as a module handed to a trainer or a model id a trainer loads itself (`resolve_trainer_model` applies no lowp), which would otherwise train unquantized.

`lowp_apply_moe_experts` reaches the experts only on the grouped-GEMM path (`EPMoELayerBase._grouped_mm`). Where EP layers exist, a layer running the per-expert loop instead (`use_grouped_gemm: false`, e.g. `examples/sft/gptoss/gptoss-20b-multinode-ep.yaml` at ep16) ignores the precision and stays bf16 on its experts. Set `use_grouped_gemm: true` to apply low precision to the experts. With `expert_parallel_size` and `expert_tensor_parallel_size` both 1 the same flag builds no EP layer at all, which the load refuses under `lowp_apply_moe_experts`.

The fake-quant blocks both GEMM operands along the contraction axis, so `apply_lowp_compute` refuses at load any projection it converts whose contraction, as this rank holds it, the format's block (32 for `fp8`/`mxfp4`, 16 for `fp4`) does not divide: a grouped-path expert weight (the hidden size for gate/up, the intermediate for down) or a dense MLP linear (its input width). Loop-path layers never quantize and are not checked. Two parallel sizes shard such an axis. Expert TP splits the experts' intermediate, so gpt-oss's 2880 leaves 720 per rank at `expert_tensor_parallel_size: 4` (only `fp4` divides it) and 360 at 8 (none does). Rowwise TP splits a dense `down_proj`'s input to `intermediate_size / tensor_parallel_size`. The error names the module, the axis, the precisions that fit and the opt-out flag (`lowp_apply_moe_experts` or `lowp_apply_dense_mlp`).

`apply_lowp_compute` warns with the count of loop-path layers, and raises when the whole request converted zero modules: a dense-only scope on a MoE with nothing outside its routed experts would otherwise train pure bf16 with no signal. The refusal names that scope as the cause with or without EP layers, and both ways out: `lowp_precision: bf16`, or the expert scope where EP layers can take it; a MoE no family spec claims (Mixtral) is told `lowp_precision: bf16` alone. A stock MoE block's router and expert linears never trigger the warning about MLP projections named outside `MLP_PROJECTIONS`.

Native expert-LoRA adapters always compute in bf16 under lowp: block-scale quantization along the rank axis is unrepresentable for common ranks and no serving stack quantizes adapters.
