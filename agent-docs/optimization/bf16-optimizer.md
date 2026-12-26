# BF16 Master Weights with Stochastic Rounding

`AdamWBF16` keeps model weights and optimizer states in bf16, 6 B per parameter, and uses stochastic rounding (SR) so that small updates still move the weights. It uses a fused Triton kernel that steps faster than `adamw_torch_fused`. The optimizer is in `halo/optimizers/adamw_bf16.py` and its auto-enable is in `halo/trainers/construction/optimizer_selection.py`. For what stays fp32 and where master weights fit, see [GPU Training Theory → What stays fp32 in a bf16 run](../reference/gpu-training-theory.md#what-stays-fp32-in-a-bf16-run).

## Stale weights in bf16

BF16 has a 7-bit mantissa, so it has about 0.8% relative precision. If the update `lr * adam_step` is smaller than half the gap to the next bf16 value (1/512 to 1/256 of the weight's magnitude), nearest rounding truncates it to zero, so the weight stops moving. The standard fix is to keep fp32 master weights and cast to bf16 for the forward and backward pass, but this doubles the optimizer memory:

| Approach | Weight | States | Total/param |
|---|---|---|---|
| Pure bf16 (small updates lost) | 2B | 4B bf16 | **6B** |
| FP32 master weights | 4B fp32 (+2B bf16 working copy) | 8B fp32 | **12B** (+2B) |
| **bf16 + SR (AdamWBF16)** | **2B bf16** | **4B bf16** | **6B** |

At 20B parameters, that is 120 GB against 240 GB of weights and optimizer state, before the fp32 run's bf16 working copy.

## Stochastic rounding

SR rounds up with probability `dropped_bits / 2^16` and down otherwise, so the rounding error is unbiased and small updates accumulate over many steps.

The two moments round differently:

- `exp_avg`, the first moment, uses nearest rounding: it is a signed EMA with a mean near zero, so truncation is already unbiased and SR would only add noise.
- `exp_avg_sq`, the second moment, takes SR. It is a non-negative accumulator that changes each step by `1 - beta2` (0.1% at 0.999) of the difference between the squared gradient and its current value. Once that change is less than half the gap to the next bf16 value, nearest rounding drops it and the accumulator stops moving. The running variance is then off by more than 15%, in a direction that depends on the gradient regime (`tests/cpu/optimizers/test_optimizer_sr.py` pins this against fp32). This biases `sqrt(v)`, and with it the effective step, away from `lr`. SR keeps the running variance unbiased.

The kernel computes both EMAs and the weight update in fp32, rounding only on store-back, so the update always sees the exact fp32 second moment.

SR seeds do not come from a generator. `sr_seed_pair` (`halo/optimizers/stochastic_rounding.py`) hashes the parameter's optimizer step (`state["step"]`) and its name under a per-optimizer key. The name comes from the `param_names` each group carries, so the optimizer refuses groups built without them. Replicas that hold the same parameter and receive the same averaged gradient therefore round it identically and stay bit-for-bit in sync, including HSDP `dp_replicate` groups, DDP, EP replica groups and expert-TP partners. This holds even when the ranks' optimizers hold different parameter lists, as GPT-OSS keeps an expert's `down_proj_bias` on expert-TP rank 0 only.

A resumed run restores `step` along with the optimizer state, so it rounds exactly as the uninterrupted run would have. No generator state needs to be checkpointed, and the zero-LR step torch runs to materialize state before a restore consumes nothing. Each element's noise is keyed by its offset in the rank's local shard, so it reproduces within one sharding layout, which an optimizer-shard resume must keep, but not across layouts.

## Fused launch

On sm_90, sm_100 and sm_103 (H100, H200, B200, B300), one launch steps up to 256 bf16 parameters that share a device, dtypes and launch specialization, so a step costs a few launches regardless of how many parameters there are. Each launch goes out as soon as its 256 parameters are collected, while the host builds the rest. On any other GPU, each launch steps one parameter. The optimizer's build line names the step the run's bf16 parameters take: `fused Triton step, up to 256 per launch`, `up to 1 per launch`, or `eager step` off CUDA.

Each step copies a table to the device, pinned and non-blocking, with one row per tensor holding its local-shard offsets, element count, scalars, seed and first program. Each program steps up to 16 consecutive 1024-element blocks of one tensor, which it finds by binary search over the first-program column (8 probes at the cap). The block's index within its tensor keys the Philox counter, so every element draws the noise a launch over its tensor alone would, and the result is bit-identical to stepping each tensor in its own launch.

Every launch on a device searches a table of that device's launch width and leaves its tensor count unspecialized, so the number of tensors in a launch does not select a kernel variant. A step whose set of gradient-bearing tensors changes, such as an EP rank that gets no tokens for its local experts in a layer, compiles a variant mid-run only for a grad dtype, divisibility or clip/skip mode that no earlier step launched.

The kernel is capped at a lone launch's 32 registers, so an SM can hold as many of its programs as of a lone launch's. Each tensor gets the specialization Triton's launcher would give it alone, based on whether its element count is a multiple of 16 and which of its four local tensors start 16-byte aligned. It therefore compiles to the same per-element code as its lone launch, with the same vector widths and register layout.

Because the compiled FMA association of an element depends on its register, a launch hinted with any other alignment can change the element's last bit. Most LLM parameters and FSDP2 shards are aligned throughout, and an FSDP2 grad view shifted off the boundary still keeps its parameter and moments vectorized. The step refuses a local shard that is not contiguous or not element-aligned, because the kernel's flat indexing would misread it.

## Clipping and skipping inside the step

`defer_grad_scale(coef)` hands the step a device scalar that the kernel multiplies into each gradient as it reads it. The EP clip uses it in place of a `_foreach_mul_` over every gradient, whose fp32-scalar-on-bf16 form runs one unvectorized kernel per parameter. It does this whenever the optimizer exposes the hook and the optimizer's parameters with gradients are exactly the clipped ones. The gradients stay unscaled until the step, and `zero_grad` drops a scale that no step consumed. A `TrainerCallback.on_pre_optimizer_step`, which Hugging Face documents as running after clipping, therefore sees the unclipped gradients. The reported `grad_norm` is the pre-clip norm either way.

`skip_next_step_if(flag)` (`halo/optimizers/step_skip.py`) hands the next step a 0-dim device bool. When the flag is set, the fused kernel steps no block, and the eager bf16 path keeps every old value. The fp32 path carries the flag through its own ops: decay factors of one, an infinite `eps` and the gradient selected to -0.0, one select per parameter. Its weights and moments keep their values, though a -0.0 weight can become +0.0.

The host bookkeeping (`state["step"]` and first-step state) still moves until `settle_step(skipped)` rolls it back, and `settle_step` drops the copy of the old state either way. With the flag unset, the step writes exactly what a step without the flag writes, bit for bit. The [non-finite step guard](../reference/trainer-architecture.md#non-finite-steps) skips this way, so it never waits for its verdict.

## Benchmarks

Measured on Halo 1.1.0 or earlier, except for the fused launch.

The fused launch matches one tensor per launch bit for bit. It gains 4.1% under FSDP2, 2.1% at ep1 and 1.5% at ep8, and changes ep2 by −0.1% (Halo 1.2.0, 8× B300, 4,096-token sequences). The fixed launch table compiles no variant mid-run, so the worst ep8 step is 1.01× the median, against 1.44–1.48× on a table that grows.

On H200 and H100 (Hopper image, `test_adamw_bf16_fused.py`), 256 per launch cuts `qwen3_8b_fsdp8` GPU time against the scalar-argument per-parameter oracle from 4.69 ms to 4.00 ms on H200 and from 6.14 ms to 5.45 ms on H100. On `qwen3_8b_fsdp64` it cuts GPU time from 1.53 ms to 0.60 ms on H200 and from 1.79 ms to 0.79 ms on H100.

With `defer_grad_scale` and `skip_next_step_if` both active, `AdamWBF16` at 256 per launch runs back to back on GPU in 4.07 ms on H200 and 5.54 ms on H100 for `qwen3_8b_fsdp8`. At `TABLE_SIZE = 1`, staging the two pinned tables once per tensor leaves those steps host-bound at 33.57 ms on H200 and 39.87 ms on H100. On a 2,688-tensor 4.13B-parameter unstacked per-expert shape, 256 per launch takes 16.35 ms on H200 and 22.19 ms on H100, against 231.39 ms and 261.86 ms host-bound at `TABLE_SIZE = 1`.

On GPT-OSS-20B, an AdamWBF16 step takes 31.8 ms against 62.0 ms for `adamw_torch_fused` (−49%), with the same 134.2 GB peak memory and the same bf16 (4B) state dtype. The model has 24 layers, 32 experts and 20.91B parameters, of which about 14B are trainable with the first 8 layers frozen. The run is on one B300 (SM103) in the Blackwell image.

The kernel is faster because it fuses the state EMAs, the weight update and SR into one pass over memory, 14 B per element. Each lane handles four consecutive elements and one `tl.randint4x` Philox call, whose 4 × 32 bits give every element its two independent 16-bit SR draws. This gets 6.5 TB/s effective on a 254M-element expert tensor on one B300, against 3.9 TB/s with one Philox call per element. This comparison is between two bf16-state optimizers, so the memory saving against fp32-state AdamW, 6 against 12 bytes per parameter, does not show here.

In a 200-step run of a 4-layer FFN with 50M parameters, AdamWBF16 with SR on the weight and `exp_avg_sq` ends about 0.00008 in loss from fp32 master weights, about 5× closer than weight-only SR (about 0.0004), because the unbiased second moment keeps the effective learning rate at `lr`. Pure bf16 (fused) lags by 0.27.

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

You can override the auto-enable with `bf16_optimizer`, a `ParallelismArguments` field that every training script parses. `true` forces AdamWBF16 on where the auto path would not use it, either under replicated DDP or with an `optim` other than `adamw_torch` and `adamw_torch_fused`. Combining `true` with `optim: muon` or `optim: flash_adamw` raises, because both select an optimizer and the bf16 path would silently win. `false` turns AdamWBF16 off, so the run builds the optimizer `optim` names. With `adamw_torch` or `adamw_torch_fused`, that is the stock AdamW over the parameters as loaded, which are bf16 under `bf16: true`. Its master weights and moments are then bf16 too, not fp32, with the round-to-nearest stall of [Stale weights in bf16](#stale-weights-in-bf16). fp32 masters come from `fp32_non_ep_params` (non-expert parameters), `fp32_router` and `fp32_experts` (EP routers and experts), or `bf16: false`.

`false` is rejected when the run mixes plain-tensor experts with FSDP2 DTensors, which happens when `ep_group_size` (`ep_size × expert_tp_size`) is above 1, or when `ep_group_size == 1` and `fsdp_shard_ep1_experts: false`. Setting `fp32_non_ep_params` lifts the rejection by using a per-tensor-type grouped AdamW with fp32 masters on the non-expert parameters. The rejection is raised when the optimizer is built, after config time but before the first step. Dense runs, and MoE with `ep_size == expert_tp_size == 1` and the default `fsdp_shard_ep1_experts: true`, are allowed.

To construct it directly, call `AdamWBF16(model.named_parameters(), lr=1e-4, betas=(0.9, 0.999), eps=1e-8)` or pass the named decay and no-decay groups that `decay_groups` builds (`halo/optimizers/param_groups.py`). `use_triton=False` selects the eager PyTorch path, which also runs when CUDA is unavailable. It is functionally equivalent but slower, because it does several memory passes instead of the fused kernel's one. The eager path seeds its SR noise from the same `sr_seed_pair`, so replica bit-identity and exact resume hold there too.

## Master-weight and grad-reduce options

AdamWBF16 chooses the update by each parameter's dtype: bf16 parameters use the fused Triton SR path, and fp32 parameters use standard in-place AdamW (DTensor-aware). It therefore composes with `fp32_router` and `fp32_experts`, which keep their parameters in fp32, and with `fp32_non_ep_params`.

`fp32_non_ep_params: true` stores the non-expert parameters in fp32 (12 bytes per parameter) for exact updates, while the experts stay bf16 with SR. It is useful for headroom on a large-vocabulary `lm_head` and embeddings. On a MoE with `ep_size: 1`, you also need `fsdp_shard_ep1_experts: false`. Otherwise the FSDP-managed experts would stay bf16 inside an fp32 shard group, so the loader's `reject_unsupported_model` refuses the pair ([Precision control](../parallelism/expert-parallelism.md#precision-control)).

These rows were measured on gpt-oss-20b at EP=2 with 4,096-token sequences at batch 4, on 8× B300 with FA4 in the Blackwell image (Halo 1.1.0 or earlier).

| master-weight regime | tok/s/GPU | peak mem | notes |
|----------------------|:---------:|:--------:|-------|
| **full bf16** (AdamWBF16, default) | 20,554 | 85.2 GiB | 6 B/param; production path |
| `fp32_non_ep_params` | 19,993 | 86.6 GiB | non-EP params are fp32 and experts stay bf16, costing only +1.3 GiB as experts dominate |
| `fp32_non_ep_params` + `fp32_grad_reduce` | 18,741 | 86.5 GiB | fp32 grad reduction on top of the row above (−6%: 2× bandwidth on the grad all-reduce) |
| stock AdamW (`bf16_optimizer=False`) | — | — | fused AdamW is rejected here, since it cannot mix the plain-tensor expert FFN with FSDP2 DTensors (`aten._fused_adamw_ got mixed torch.Tensor and DTensor`); see [Usage](#usage) |

The `fp32_non_ep_params` delta is small for gpt-oss because its non-expert parameters are a small fraction. It is larger for large-vocabulary or attention-heavy models.

`fp32_grad_reduce: true` upcasts gradients to fp32 for every cross-rank reduction the mixin owns, and then stores the averaged result in bf16. This covers FSDP2's `reduce_dtype` for dense parameters, the EP router grad-sync hooks and deferred sweep, the TP replicated-grad sync and the QLoRA adapter all-reduce. It changes only the reduction, and the master weights remain bf16 at 6 bytes per parameter, unlike `fp32_non_ep_params`, which changes the storage. An fp32 reduction is the default in TorchTitan, Megatron and DeepSpeed.

NCCL's bf16 all-reduce accumulates in bf16, so its error grows with world size. On 8× B300 with real bf16 gradients (Halo 1.1.0 or earlier), the fp32 reduction is about 2.2× tighter (0.17% against 0.37% of signal), and the gap widens with scale, at the cost of doubling the bytes of that one collective.

Under `fp32_grad_reduce`, the bucketed sweeps hold 3× `HALO_GRAD_BUCKET_MB` per in-flight bucket, because each chunk keeps its bf16 flat buffer alive for the scatter-back while it holds the fp32 upcast it reduces. The sweeps that go through `reduce_grads_bucketed` are the deferred cross-replica EP sweep, the TP replicated and per-head-norm sweep, and the QLoRA sweep.

At the default bucket size of 256 MB with 2 buckets in flight, this is about 1.5 GB. It is allocated after backward, when every gradient is still live, which is when the step's memory peaks on the multi-node EP path. If the step runs out of memory at the sweep there, halve `HALO_GRAD_BUCKET_MB`.

`fp32_non_ep_params` implies `fp32_grad_reduce` only for the FSDP2 reduce dtype. The EP router hooks, the deferred sweep and the TP and QLoRA sweeps read `fp32_grad_reduce` directly, so set it explicitly to cover them. Enable it for runs over many ranks or nodes. It applies only on the mixin-managed (torchrun) path. An `accelerate launch` that manages FSDP or DDP itself takes the reduce dtype from Accelerate's plugin, and the trainer warns that the knob is unapplied.

## Compatibility

AdamWBF16 is auto-enabled in every distributed trainer, under FSDP, EP, TP, CP and their combinations, and works on rank-local experts and on per-rank DTensor shards.

Accelerate-managed replicated DDP skips the auto-enable because it is outside the validated FSDP, EP, TP and HSDP matrix, not because of a correctness limit. SR is replica-safe, as the step-and-name seed rounds shared parameters identically, so you can opt in with `bf16_optimizer: true`.

Checkpoints use standard PyTorch `state_dict()` / `load_state_dict()`, round-tripping all state in bf16.

## Tests

```bash
# Unit tests (single GPU)
torchrun --nproc_per_node=1 tests/gpu/optimizers/test_adamw_bf16.py

# Fused launch vs per-tensor launches, bit for bit, incl. FSDP2 shards, resume and Qwen3-8B scale (2 GPUs)
torchrun --nproc_per_node=2 tests/gpu/optimizers/test_adamw_bf16_fused.py

# Launch tables, the kernel comparison under Triton's interpreter, the per-element code compiled for sm_90, sm_100, sm_103 and sm_120 (CPU)
python tests/cpu/optimizers/test_adamw_bf16_fused_launch.py

# The device skip flag on every path of AdamWBF16 and Muon, interpreted for the Triton ones (CPU)
python tests/cpu/optimizers/test_device_step_skip.py

# EP end-to-end + SR correctness under EP=8 (8 GPUs)
torchrun --nproc_per_node=8 \
    tests/gpu/optimizers/test_bf16_optimizer_ep.py

# Scale benchmark on the 20B MoE (single GPU, about 140 GB; --freeze-layers N trims it)
CUDA_VISIBLE_DEVICES=0 python tests/gpu/optimizers/bench_adamw_bf16.py
```

`test_adamw_bf16.py` covers the single-GPU claims: SR statistics for weight and `exp_avg_sq` (both paths), mixed dtypes, decay groups, state-dict round-trip, and that restored AdamWBF16 and Muon round bit-identically to the uninterrupted run. It also checks that AdamWBF16 and Muon advance `param._version` in their step, and that the low-precision weight cache serves the stepped weight after a step of AdamWBF16, Muon, FlashAdamW or torch's fused AdamW. [Low-Precision MoE](low-precision-moe-kernels.md#the-simulated-path) lists the weight caches' own tests.

`test_bf16_optimizer_ep.py` runs full and LoRA training under EP=8 and asserts the two distributed SR claims: `exp_avg_sq` on a local expert shard tracks an fp32 reference (de-bias), and the SR-rounded weight is bit-identical across the EP replicate group.

## References

- [Stochastic Rounding for BF16 Training](https://arxiv.org/abs/2010.06192)
- [DeepSeek V3 Technical Report](https://arxiv.org/abs/2412.19437), which keeps the AdamW moments in bf16 at 671B scale
