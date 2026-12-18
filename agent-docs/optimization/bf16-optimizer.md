# BF16 Master Weights with Stochastic Rounding

`AdamWBF16` keeps model weights and optimizer states in bf16, 6 B per parameter, and uses stochastic rounding (SR) so that small updates still move the weights. A fused Triton kernel steps faster than `adamw_torch_fused`. The optimizer is `halo/optimizers/adamw_bf16.py`, and its auto-enable is in `halo/trainers/construction/optimizer_selection.py`. What stays fp32 in a bf16 run, and where master weights fit: [GPU Training Theory → What stays fp32 in a bf16 run](../reference/gpu-training-theory.md#what-stays-fp32-in-a-bf16-run).

## Stale weights in bf16

BF16 has a 7-bit mantissa, about 0.8% relative precision. When the update `lr * adam_step` is less than half the gap to the next bf16 value (1/512 to 1/256 of the weight's magnitude), nearest rounding truncates it to zero and the weight stops moving. The standard fix is fp32 master weights, cast to bf16 for the forward and backward, but it doubles optimizer memory:

| Approach | Weight | States | Total/param |
|---|---|---|---|
| Pure bf16 (small updates lost) | 2B | 4B bf16 | **6B** |
| FP32 master weights | 4B fp32 (+2B bf16 working copy) | 8B fp32 | **12B** (+2B) |
| **bf16 + SR (AdamWBF16)** | **2B bf16** | **4B bf16** | **6B** |

At 20B parameters, that is 120 GB against 240 GB of weights and optimizer state, before the fp32 run's bf16 working copy.

## Stochastic rounding

SR rounds up with probability `dropped_bits / 2^16` and down otherwise, so the rounding error is unbiased and small updates accumulate over many steps.

The two moments round differently:

- `exp_avg`, the first moment, takes nearest rounding. It is a signed EMA with a mean near zero, so truncation is already unbiased and SR would only add noise.
- `exp_avg_sq`, the second moment, takes SR. It is a non-negative accumulator that changes each step by `1 - beta2` (0.1% at 0.999) of the difference between the squared gradient and its value. Once that change is less than half the gap to the next bf16 value, nearest rounding drops it and the accumulator stalls. The running variance is then off by more than 15%, with a sign that depends on the gradient regime (`tests/cpu/optimizers/test_optimizer_sr.py` pins it against fp32). The bias moves `sqrt(v)`, and with it the effective step, away from `lr`. SR keeps it unbiased.

The kernel computes both EMAs and the weight update in fp32 and rounds only on store-back, so the update always sees the exact fp32 second moment.

SR seeds come from no generator. `sr_seed_pair` (`halo/optimizers/stochastic_rounding.py`) hashes the parameter's optimizer step (`state["step"]`) and its name under a per-optimizer key. The name comes from the `param_names` each group carries, and the optimizer refuses groups built without them. Replicas that hold the same parameter and receive the same averaged gradient round it identically and stay bit-for-bit in sync: HSDP `dp_replicate` groups, DDP, EP replica groups and expert-TP partners. That holds even where the ranks' optimizers hold different parameter lists, as GPT-OSS keeps an expert's `down_proj_bias` on expert-TP rank 0 only.

A resumed run restores `step` with the optimizer state, so it rounds exactly as the uninterrupted run would have. No generator state needs checkpointing, and the zero-LR step torch runs to materialize state before a restore consumes nothing. An element's noise is keyed by its offset in the rank's local shard, so it reproduces within one sharding layout, the one an optimizer-shard resume must keep, and not across layouts.

## Fused launch

On sm_100 and sm_103 (B200, B300) one launch steps up to 256 bf16 parameters that share a device, dtypes and launch specialization, so a step costs a few launches whatever the parameter count. A launch goes out as soon as its 256 are collected, while the host builds the rest. On any other GPU, Hopper included, each launch steps one parameter. The optimizer's build line names the step the run's bf16 parameters take: `fused Triton step, up to 256 per launch`, `up to 1 per launch`, or `eager step` off CUDA.

A per-step table, copied to the device pinned and non-blocking, holds one row per tensor: its local-shard offsets, element count, scalars, seed and first program. Each program steps up to 16 consecutive 1024-element blocks of one tensor, which it finds by binary search over the first-program column (8 probes at the cap). The block's index within its tensor keys the Philox counter, so every element draws the noise a launch over its tensor alone would, and the result is bit-identical to stepping each tensor in its own launch.

Every launch on a device searches a table of that device's launch width and leaves its tensor count unspecialized, so the number of tensors in a launch selects no kernel variant. A step whose set of gradient-bearing tensors changes, such as an EP rank whose local experts get no tokens in a layer, compiles a variant mid-run only for a grad dtype, divisibility or clip/skip mode no earlier step launched.

The kernel is capped at a lone launch's 32 registers, so an SM holds as many of its programs as of a lone launch's. Each tensor gets the specialization Triton's launcher would give it alone: whether its element count is a multiple of 16, and which of its four local tensors start 16-byte aligned. It therefore compiles to its lone launch's per-element code, with the same vector widths and register layout.

The compiled FMA association of an element depends on its register, so a launch hinted with any other alignment can change the element's last bit. Most LLM parameters and FSDP2 shards are aligned throughout, and an FSDP2 grad view shifted off the boundary keeps its parameter and moments vectorized. The step refuses a local shard that is not contiguous or not element-aligned, which the kernel's flat indexing would misread.

## Clipping and skipping inside the step

`defer_grad_scale(coef)` hands the step a device scalar that the kernel multiplies into each gradient as it reads it. The EP clip uses it in place of a `_foreach_mul_` over every gradient, whose fp32-scalar-on-bf16 form runs one unvectorized kernel per parameter. It does so whenever the optimizer exposes the hook and the optimizer's parameters with gradients are exactly the clipped ones. The gradients stay unscaled until the step, and `zero_grad` drops a scale no step consumed. So a `TrainerCallback.on_pre_optimizer_step`, which Hugging Face documents as running after clipping, sees the unclipped gradients. The reported `grad_norm` is the pre-clip norm either way.

`skip_next_step_if(flag)` (`halo/optimizers/step_skip.py`) hands the next step a 0-dim device bool. With the flag set, the fused kernel steps no block and the eager bf16 path keeps every old value. The fp32 path carries the flag in its own ops: decay factors of one, an infinite `eps` and the gradient selected to -0.0, one select per parameter. Its weights and moments keep their values, though a -0.0 weight can turn +0.0.

The host bookkeeping (`state["step"]` and first-step state) still moves until `settle_step(skipped)` rolls it back, and `settle_step` drops the copy of the old state either way. With the flag unset, the step writes what a step without the flag does, bit for bit. The [non-finite step guard](../reference/trainer-architecture.md#non-finite-steps) skips this way, so it never waits for its verdict.

## Benchmarks

Measured on Halo 1.1.0 or earlier, except the fused launch.

The fused launch, checked bit for bit against one tensor per launch, gains 4.1% under FSDP2, 2.1% at ep1 and 1.5% at ep8, and changes ep2 by −0.1% (Halo 1.2.0, 8× B300, 4,096-token sequences). The fixed launch table compiles no variant mid-run, which holds the worst ep8 step to 1.01× the median, against 1.44–1.48× on a table that grows.

On GPT-OSS-20B, AdamWBF16 steps in 31.8 ms against 62.0 ms for `adamw_torch_fused` (−49%), at the same 134.2 GB peak and the same bf16 (4B) state dtype. The model has 24 layers, 32 experts and 20.91B parameters, about 14B of them trainable with the first 8 layers frozen, on one B300 (SM103) in the Blackwell image.

The kernel is faster because it fuses the state EMAs, the weight update and SR into one memory pass (14 B/element). Each lane owns four consecutive elements and one `tl.randint4x` Philox call, whose 4 × 32 bits give every element its two independent 16-bit SR draws. That runs at 6.5 TB/s effective against 3.9 TB/s with one Philox call per element, on a 254M-element expert tensor on one B300. This comparison is between two bf16-state optimizers; the 6-vs-12 B/param memory saving is against fp32-state AdamW and does not show here.

In loss, AdamWBF16 with SR on the weight and `exp_avg_sq` ends about 0.00008 from fp32 master weights, about 5× closer than weight-only SR (about 0.0004), because the unbiased second moment keeps the effective learning rate at `lr`. Pure bf16 (fused) lags by 0.27. That run trained a 4-layer FFN of 50M parameters for 200 steps.

## Usage

AdamWBF16 is auto-enabled when `bf16: true` and `optim` is the default AdamW, with no flag of its own:

```bash
torchrun --nproc_per_node=8 \
    scripts/training/sft.py \
    examples/sft/gptoss/gptoss-20b-multinode-ep.yaml \
    --expert_parallel_size=8 --use_grouped_gemm=true
```

```yaml
bf16: true
learning_rate: 1e-4
adam_beta2: 0.999
optim: adamw_torch  # adamw_torch / adamw_torch_fused both auto-enable AdamWBF16 under bf16: true; any other optim (e.g. adamw_bnb_8bit) suppresses it
```

`bf16_optimizer`, a `ParallelismArguments` field that every training script parses, overrides that
resolution. `true` forces AdamWBF16 on where the auto path declines: under replicated DDP, or with an
`optim` other than `adamw_torch` and `adamw_torch_fused`. Combining `true` with `optim: muon` or
`optim: flash_adamw` raises, because both select an optimizer and the bf16 path would silently win.
`false` turns AdamWBF16 off, so the run builds the optimizer `optim` names. With `adamw_torch` or `adamw_torch_fused`, that is the stock AdamW over the parameters as loaded. Under `bf16: true` those are bf16, so
that AdamW keeps bf16 master weights and moments with the round-to-nearest stall of
[Stale weights in bf16](#stale-weights-in-bf16), not fp32 ones. fp32 masters come from
`fp32_non_ep_params` (non-expert parameters), `fp32_router` and `fp32_experts` (EP routers and experts),
or `bf16: false`.

`false` is rejected where the run mixes plain-tensor experts with FSDP2 DTensors: at `ep_group_size` (`ep_size × expert_tp_size`) above 1, or at `ep_group_size == 1` with `fsdp_shard_ep1_experts: false`. Setting `fp32_non_ep_params` lifts the rejection by routing to a per-tensor-type grouped AdamW with fp32 masters on the non-expert parameters. The raise comes when the optimizer is built, still before the first step, not at config time. Dense runs, and MoE at `ep_size == expert_tp_size == 1` with the default `fsdp_shard_ep1_experts: true`, are allowed.

To build it directly, call `AdamWBF16(model.named_parameters(), lr=1e-4, betas=(0.9, 0.999), eps=1e-8)`, or pass the named decay and no-decay groups `decay_groups` builds (`halo/optimizers/param_groups.py`). `use_triton=False` selects the eager PyTorch path, which also runs wherever CUDA is absent. It is functionally equivalent and slower, with several memory passes in place of the fused kernel's one. The eager path seeds its SR noise from the same `sr_seed_pair`, so replica bit-identity and exact resume hold there too.

## Master-weight and grad-reduce options

AdamWBF16 picks the update by each parameter's dtype: bf16 parameters take the fused Triton SR path, and fp32 parameters take standard in-place AdamW (DTensor-aware). So it composes with `fp32_router` and `fp32_experts`, whose parameters stay fp32, and with `fp32_non_ep_params`.

`fp32_non_ep_params: true` moves the non-expert parameters to fp32 storage (12 B/param) for exact updates, while experts stay bf16 with SR. Use it for headroom on a large-vocabulary `lm_head` and embeddings. On a MoE at `ep_size: 1` it needs `fsdp_shard_ep1_experts: false`; otherwise the FSDP-managed experts would stay bf16 inside an fp32 shard group, and the loader's `reject_unsupported_model` refuses the pair ([Precision control](../parallelism/expert-parallelism.md#precision-control)).

These rows were measured on gpt-oss-20b at EP=2 with 4,096-token sequences at batch 4, on 8× B300 with FA4 in the Blackwell image (Halo 1.1.0 or earlier).

| master-weight regime | tok/s/GPU | peak mem | notes |
|----------------------|:---------:|:--------:|-------|
| **full bf16** (AdamWBF16, default) | 20,554 | 85.2 GiB | 6 B/param; production path |
| `fp32_non_ep_params` | 19,993 | 86.6 GiB | non-EP params fp32, experts bf16; +1.3 GiB only (experts dominate, stay bf16) |
| `fp32_non_ep_params` + `fp32_grad_reduce` | 18,741 | 86.5 GiB | fp32 grad reduction on top of the row above (−6%: 2× bandwidth on the grad all-reduce) |
| stock AdamW (`bf16_optimizer=False`) | — | — | rejected here: fused AdamW cannot mix the plain-tensor expert FFN with FSDP2 DTensors (`aten._fused_adamw_ got mixed torch.Tensor and DTensor`); see [Usage](#usage) |

The `fp32_non_ep_params` delta is small for gpt-oss because its non-expert parameters are a minor fraction; large-vocabulary or attention-heavy models cost more.

`fp32_grad_reduce: true` upcasts gradients to fp32 for every cross-rank reduction the mixin owns, then stores the averaged result in bf16. Those are FSDP2's `reduce_dtype` for dense parameters, the EP router grad-sync hooks and deferred sweep, the TP replicated-grad sync and the QLoRA adapter all-reduce. It changes only the reduction and keeps bf16 master weights at 6 B/param, where `fp32_non_ep_params` changes the storage. An fp32 reduction is the TorchTitan, Megatron and DeepSpeed default.

NCCL's bf16 all-reduce accumulates in bf16, so its error grows with world size. On 8× B300 with real bf16 gradients (Halo 1.1.0 or earlier), the fp32 reduction is about 2.2× tighter (0.17% against 0.37% of signal), and the gap widens with scale. It doubles the bytes of that one collective.

The bucketed sweeps (`reduce_grads_bucketed`: the deferred cross-replica EP sweep, the TP replicated and per-head-norm sweep, the QLoRA sweep) hold **3× `HALO_GRAD_BUCKET_MB` per in-flight bucket** under `fp32_grad_reduce`. Each chunk keeps its bf16 flat buffer alive for the scatter-back beside the fp32 upcast it reduces.

At the default bucket size of 256 MB with 2 buckets in flight, that is about 1.5 GB allocated after backward while every gradient is still live, the step's peak memory moment on the multi-node EP path. Halve `HALO_GRAD_BUCKET_MB` there if the step runs out of memory at the sweep.

`fp32_non_ep_params` implies `fp32_grad_reduce` only for the FSDP2 reduce dtype. The EP router hooks, the deferred sweep and the TP and QLoRA sweeps read `fp32_grad_reduce` directly, so set it explicitly to cover them. Enable it for runs over many ranks or nodes. It applies only on the mixin-managed (torchrun) path. An `accelerate launch` that manages FSDP or DDP itself takes its reduce dtype from Accelerate's plugin, and the trainer warns that the knob is unapplied.

## Compatibility

AdamWBF16 auto-enables in every distributed trainer, under FSDP, EP, TP, CP and their combinations, on rank-local experts and per-rank DTensor shards alike.

Accelerate-managed replicated DDP skips the auto-enable because it lies outside the validated FSDP, EP, TP and HSDP matrix, not because of a correctness limit. SR is replica-safe, since the step-and-name seed rounds shared parameters identically, so `bf16_optimizer: true` opts in.

Checkpoints use standard PyTorch `state_dict()` / `load_state_dict()`, round-tripping all state in bf16.

## Tests

```bash
# Unit tests (single GPU)
torchrun --nproc_per_node=1 tests/gpu/optimizers/test_adamw_bf16.py

# Fused launch vs per-tensor launches, bit for bit, incl. FSDP2 shards, resume and Qwen3-8B scale (2 GPUs)
torchrun --nproc_per_node=2 tests/gpu/optimizers/test_adamw_bf16_fused.py

# Launch tables, the kernel comparison under Triton's interpreter, the per-element code compiled for sm_90, sm_100 and sm_103 (CPU)
python tests/cpu/optimizers/test_adamw_bf16_fused_launch.py

# The device skip flag on every path of AdamWBF16 and Muon, interpreted for the Triton ones (CPU)
python tests/cpu/optimizers/test_device_step_skip.py

# EP end-to-end + SR correctness under EP=8 (8 GPUs)
torchrun --nproc_per_node=8 \
    tests/gpu/optimizers/test_bf16_optimizer_ep.py

# Scale benchmark on the 20B MoE (single GPU, about 140 GB; --freeze-layers N trims it)
CUDA_VISIBLE_DEVICES=0 python tests/gpu/optimizers/bench_adamw_bf16.py
```

`test_adamw_bf16.py` covers the single-GPU claims: SR statistics (weight and `exp_avg_sq`, both paths), mixed dtypes, decay groups, state-dict round-trip, a restored AdamWBF16 and Muon rounding bit-identically to the uninterrupted run, that AdamWBF16 and Muon advance `param._version` in their step, and that after a step of AdamWBF16, Muon, FlashAdamW or torch's fused AdamW the low-precision weight cache serves the stepped weight. [Low-Precision MoE](low-precision-moe-kernels.md#the-simulated-path) lists the weight caches' own tests.

`test_bf16_optimizer_ep.py` runs full + LoRA training under EP=8 and asserts the two distributed SR claims: `exp_avg_sq` on a local expert shard tracks an fp32 reference (de-bias), and the SR-rounded weight is bit-identical across the EP replicate group.

## References

- [Stochastic Rounding for BF16 Training](https://arxiv.org/abs/2010.06192)
- [DeepSeek V3 Technical Report](https://arxiv.org/abs/2412.19437), which keeps the AdamW moments in bf16 at 671B scale
