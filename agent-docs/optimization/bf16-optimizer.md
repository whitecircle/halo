# BF16 Master Weights with Stochastic Rounding

`AdamWBF16` uses bf16 for both weights and optimizer states, 6 B per parameter, and relies on stochastic rounding (SR) so that small updates still move the weights. It uses a fused Triton kernel that steps faster than `adamw_torch_fused`.

The optimizer is in `halo/optimizers/adamw_bf16.py`, and its auto-enable is in `halo/trainers/construction/optimizer_selection.py`. For what stays fp32 and how master weights fit in, see [GPU Training Theory → What stays fp32 in a bf16 run](../reference/gpu-training-theory.md#what-stays-fp32-in-a-bf16-run).

## Stale weights in bf16

BF16 has a 7-bit mantissa, and so only has about 0.8% relative precision. That means that if the update, `lr * adam_step`, is smaller than half the gap to the next bf16 value (1/512 to 1/256 of the weight's magnitude), then nearest rounding truncates it to zero and the weight stops moving.

The standard solution is to keep fp32 master weights, and cast to bf16 for the forward and backward pass. But this doubles the memory for the optimizer:

| Approach | Weight | States | Total/param |
|---|---|---|---|
| Pure bf16 (small updates lost) | 2B | 4B bf16 | **6B** |
| FP32 master weights | 4B fp32 (+2B bf16 working copy) | 8B fp32 | **12B** (+2B) |
| **bf16 + SR (AdamWBF16)** | **2B bf16** | **4B bf16** | **6B** |

For a 20B model, that is 120 GB of weights and optimizer state, versus 240 GB with fp32 master weights. That
240 GB does not count the bf16 working copy the fp32 run also keeps.

## Stochastic rounding

SR rounds up with probability `dropped_bits / 2^16` and down otherwise. This makes the rounding error unbiased and allows small updates to accumulate over many steps.

The two moments are rounded differently:

- The first moment, `exp_avg`, is rounded to nearest. It is a signed EMA whose mean is close to zero, so truncation is already unbiased, and SR would only add noise.
- The second moment, `exp_avg_sq`, is rounded with SR. It is a non-negative accumulator. In each step, it changes by `1 - beta2` (0.1% at 0.999) of the difference between the squared gradient and its current value. With nearest rounding, this change is lost as soon as it is smaller than half the gap to the next bf16 value. At that point, the accumulator stops moving. The running variance is then off by more than 15%, in a direction that depends on the gradient regime (`tests/cpu/optimizers/test_optimizer_sr.py` checks this against fp32). This in turn biases `sqrt(v)`, and with it the effective step, away from `lr`. SR keeps the running variance unbiased.

The kernel computes both EMAs and the weight update in fp32, and only rounds when storing back, so the update always sees the exact fp32 second moment.

The stochastic rounding seeds do not come from a generator. They are computed with `sr_seed_pair` (`halo/optimizers/stochastic_rounding.py`), which hashes the optimizer step of the parameter (`state["step"]`) and its name under a per-optimizer key. The name is taken from the `param_names` of the group the parameter is in, so the optimizer refuses groups that were built without them.

Replicas that hold the same parameter and receive the same averaged gradient therefore round it in the same way and stay bit-for-bit in sync. This covers HSDP `dp_replicate` groups, DDP, EP replica groups and expert-TP partners. Even if the ranks' optimizers hold different parameter lists, as with GPT-OSS, which keeps the `down_proj_bias` of an expert only on expert-TP rank 0, the replicas are still in sync.

Resuming a run restores `step` along with the optimizer state, so the run rounds exactly as it would have without the interruption. There is no need to checkpoint any generator state, and the zero-LR step that torch runs to materialize state before a restore consumes nothing.

The noise for each element is keyed by its offset in the rank's local shard. It is reproducible within one sharding layout but not across layouts, and an optimizer-shard resume must keep the layout.

## Fused launch

On sm_90, sm_100 and sm_103 (H100, H200, B200, B300), a step takes only a few launches, no matter how many parameters there are, because one launch steps up to 256 bf16 parameters that share a device, dtypes and launch specialization. Each launch is sent as soon as its 256 parameters are collected, while the host builds the rest. On any other GPU, one launch steps one parameter.

The optimizer's build line says which step the run's bf16 parameters take: `fused Triton step, up to 256 per launch`, `up to 1 per launch`, or `eager step` off CUDA.

Each step copies a table to the device, pinned and non-blocking. The table has one row per tensor, with the tensor's local-shard offsets, element count, scalars, seed and first program. Each program steps up to 16 consecutive 1024-element blocks of one tensor. It finds that tensor by binary search over the first-program column, which takes 8 probes at the cap.

The result is bit-identical to stepping each tensor in its own launch, because the Philox counter is keyed by the block's index within its tensor and every element therefore draws the same noise that a launch over that tensor alone would have used.

The number of tensors in a launch does not select a kernel variant, because every launch on a device searches a table of that device's launch width and leaves the tensor count unspecialized. The set of gradient-bearing tensors can change between steps, for instance on an EP rank that gets no tokens for its local experts in a layer. Such a step only compiles a new variant mid-run if it launches a grad dtype, divisibility or clip/skip mode that no earlier step has launched.

The kernel is also capped at 32 registers, the same as a lone launch, so an SM can hold as many of its programs as it can of a lone launch's. Each tensor is specialized the way Triton's launcher would specialize it alone, based on whether its element count is a multiple of 16 and which of its four local tensors start 16-byte aligned. Its per-element code is therefore the same as in its lone launch, down to the vector widths and register layout.

The FMA association that the compiled kernel uses for an element depends on which register the element is in, so if a launch is hinted with any other alignment, the element's last bit can change. Most LLM parameters and FSDP2 shards are aligned throughout, and even when an FSDP2 grad view is shifted off the boundary, its parameter and moments stay vectorized.

The kernel indexes flat across a local shard and would misread one that is not contiguous or not element-aligned, so the step refuses such a shard.

## Clipping and skipping inside the step

`defer_grad_scale(coef)` passes a device scalar into the step, which the kernel then multiplies into each gradient as it reads it. The EP clip uses this instead of a `_foreach_mul_` over every gradient, which in its fp32-scalar-on-bf16 form launches a single unvectorized kernel per parameter. It does so whenever the optimizer exposes the hook and the optimizer's parameters with gradients are exactly the ones the clip covers.

The gradients are not scaled until the step. A `TrainerCallback.on_pre_optimizer_step`, which Hugging Face documents as running after clipping, therefore sees the unclipped gradients. The reported `grad_norm` is the pre-clip norm either way. If no step consumes a scale, `zero_grad` drops it.

`skip_next_step_if(flag)` (`halo/optimizers/step_skip.py`) is how you hand the next step a 0-dim device bool. When the flag is set, the fused kernel steps no block. In the eager bf16 path, every old value is kept. The fp32 path carries the flag through its own ops, by setting the decay factors to one, setting `eps` to infinity and selecting -0.0 as the gradient, one select per parameter. Its weights and moments are then left alone (except that a -0.0 weight can become +0.0).

The bookkeeping on the host (`state["step"]` and first-step state) still moves until `settle_step(skipped)` rolls it back. `settle_step` also drops the copy of the old state, whether or not the step was skipped. When the flag is not set, the step writes exactly what a step without the flag writes, bit for bit.

The [non-finite step guard](../reference/trainer-architecture.md#non-finite-steps) uses this mechanism, so it never waits for its verdict.

## Benchmarks

All numbers here were measured on Halo 1.1.0 or earlier, except for the fused launch.

The fused launch is bit for bit identical to one tensor per launch. It gains 4.1% under FSDP2, 2.1% at ep1 and 1.5% at ep8. It changes ep2 by −0.1%. Those runs are on 8× B300 with 4,096-token sequences, on Halo 1.2.0.

The fixed launch table does not compile any variant during the run, so the worst step at ep8 is 1.01× the median. On a table that grows during the run, it is 1.44–1.48× the median.

On Hopper, a step over the 399 tensors of a Qwen3-8B FSDP2 rank at 8 GPUs takes 4.07 ms of GPU time on H200 and 5.54 ms on H100, with the clip scale and the skip flag set (Halo 1.3.1 image). At one tensor per launch, the host cannot keep the GPU busy, and the same step takes 33.57 ms and 39.87 ms. A whole training step gains less, because the host does most of that work while backward runs. On 2 H200s it goes from 679.3 ms to 676.0 ms (Qwen3-8B, FSDP2, 4,096-token rows).

On GPT-OSS-20B, an AdamWBF16 step takes 31.8 ms, compared to 62.0 ms for `adamw_torch_fused` (−49%). It uses the same 134.2 GB of peak memory and the same bf16 (4B) state dtype. GPT-OSS-20B has 24 layers, 32 experts and 20.91B parameters, of which about 14B are trainable with the first 8 layers frozen. The step was measured on one B300 (SM103) in the Blackwell image.

The kernel is faster because a single pass over memory, 14 B per element, covers the state EMAs, the weight update and SR. Each lane takes four consecutive elements and makes one `tl.randint4x` Philox call for them. The 4 × 32 bits it generates give each element its own two independent 16-bit SR draws. On a 254M-element expert tensor on one B300, this gets 6.5 TB/s effective, compared to 3.9 TB/s with one Philox call per element.

Both optimizers in this comparison keep bf16 states, so it doesn't show the memory saving over fp32-state AdamW, which is 6 against 12 bytes per parameter.

With SR on the weight and `exp_avg_sq`, AdamWBF16 ends a 200-step run of a 4-layer FFN with 50M parameters about 0.00008 in loss from fp32 master weights, about 5× closer than weight-only SR (about 0.0004), because the second moment is unbiased and keeps the effective learning rate at `lr`. Pure bf16 (fused) is 0.27 behind.

## Usage

AdamWBF16 needs no flag of its own. It is auto-enabled when `bf16: true` and `optim` is the default
AdamW:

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

If you don't want the automatic choice, you can set `bf16_optimizer`, a field in `ParallelismArguments` that all of the training scripts parse.

Setting it to `true` forces AdamWBF16 on in cases where the auto path would not use it, which are replicated DDP and an `optim` other than `adamw_torch` or `adamw_torch_fused`. Setting it to `true` with `optim: muon` or `optim: flash_adamw` raises an error. Both of those select an optimizer, and the bf16 path would silently win.

Setting it to `false` turns AdamWBF16 off, so the run builds the optimizer that `optim` names. For `adamw_torch` and `adamw_torch_fused`, this means the stock AdamW, which operates over the parameters as they were loaded. If you have `bf16: true`, these parameters are bf16, so the master weights of this optimizer, as well as its moments, are also bf16, not fp32. This leads to the round-to-nearest stall described in [Stale weights in bf16](#stale-weights-in-bf16).

To get fp32 master weights, use `fp32_non_ep_params` for the non-expert parameters, `fp32_router` and `fp32_experts` for EP routers and experts, or set `bf16: false`.

`false` is rejected if the run mixes plain-tensor experts and FSDP2 DTensors, which happens when `ep_group_size` (`ep_size × expert_tp_size`) is above 1, or when `ep_group_size == 1` and `fsdp_shard_ep1_experts: false`. You can get around this by setting `fp32_non_ep_params`, which uses a per-tensor-type grouped AdamW with fp32 masters on the non-expert parameters. The rejection is raised when the optimizer is constructed, after config time and before the first step. Dense runs, and MoE with `ep_size == expert_tp_size == 1` and the default `fsdp_shard_ep1_experts: true`, are allowed.

To use the optimizer directly, call `AdamWBF16(model.named_parameters(), lr=1e-4, betas=(0.9, 0.999), eps=1e-8)`, or pass in the named decay and no-decay groups that `decay_groups` builds (`halo/optimizers/param_groups.py`). `use_triton=False` uses the eager PyTorch path, which is also what you get if CUDA is unavailable. The eager path is functionally equivalent, but slower, because it does multiple memory passes, as opposed to one for the fused kernel. The eager path also uses the same `sr_seed_pair` for its SR noise, so you get replica bit-identity and exact resume there too.

## Master-weight and grad-reduce options

AdamWBF16 decides how to update each parameter based on its dtype. It uses the fused Triton SR path for bf16 parameters, and standard in-place AdamW (DTensor-aware) for fp32 parameters. It can therefore be used with `fp32_router` and `fp32_experts`, which keep their parameters in fp32, and with `fp32_non_ep_params`.

`fp32_non_ep_params: true` stores the non-expert parameters in fp32 (12 bytes per parameter), so they are updated exactly, while the experts stay bf16 with SR. It is useful for headroom on a large-vocabulary `lm_head` and embeddings. If you have a MoE with `ep_size: 1`, you also need `fsdp_shard_ep1_experts: false`. Otherwise the FSDP-managed experts would remain bf16 inside an fp32 shard group, so the loader's `reject_unsupported_model` refuses the combination ([Precision control](../parallelism/expert-parallelism.md#precision-control)).

These rows were measured on gpt-oss-20b at EP=2 with 4,096-token sequences at batch 4, on 8× B300 with FA4 in the Blackwell image (Halo 1.1.0 or earlier).

| master-weight regime | tok/s/GPU | peak mem | notes |
|----------------------|:---------:|:--------:|-------|
| **full bf16** (AdamWBF16, default) | 20,554 | 85.2 GiB | 6 B/param; production path |
| `fp32_non_ep_params` | 19,993 | 86.6 GiB | non-EP params are fp32 and experts stay bf16, costing only +1.3 GiB as experts dominate |
| `fp32_non_ep_params` + `fp32_grad_reduce` | 18,741 | 86.5 GiB | fp32 grad reduction on top of the row above (−6%: 2× bandwidth on the grad all-reduce) |
| stock AdamW (`bf16_optimizer=False`) | — | — | fused AdamW is rejected here, since it cannot mix the plain-tensor expert FFN with FSDP2 DTensors (`aten._fused_adamw_ got mixed torch.Tensor and DTensor`); see [Usage](#usage) |

The `fp32_non_ep_params` delta is small for gpt-oss, since its non-expert parameters are a small fraction. It is larger for large-vocabulary or attention-heavy models.

With `fp32_grad_reduce: true`, the gradients are upcast to fp32 for every cross-rank reduction that the mixin owns, and the averaged gradients are then stored in bf16. This covers FSDP2's `reduce_dtype` for dense parameters, the EP router grad-sync hooks and deferred sweep, the TP replicated-grad sync and the QLoRA adapter all-reduce. It only changes the reduction, and the master weights remain bf16, 6 bytes per parameter, unlike with `fp32_non_ep_params`, which changes the storage. TorchTitan, Megatron and DeepSpeed use an fp32 reduction by default.

NCCL does its bf16 all-reduce with bf16 accumulation, so the error grows with world size. A reduction in fp32 is about 2.2× tighter on 8× B300 with real bf16 gradients (0.17% against 0.37% of signal, Halo 1.1.0 or earlier), and the gap widens with scale. The cost is that it doubles the bytes of that one collective.

With `fp32_grad_reduce`, each in-flight bucket of the bucketed sweeps holds 3× `HALO_GRAD_BUCKET_MB`, because each chunk keeps its bf16 flat buffer alive for the scatter-back while it also holds the fp32 copy that it reduces. Three sweeps go through `reduce_grads_bucketed`: the deferred cross-replica EP sweep, the TP replicated and per-head-norm sweep, and the QLoRA sweep.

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

`test_adamw_bf16.py` covers the single-GPU claims: SR statistics for the weight and `exp_avg_sq` through both paths, mixed dtypes, decay groups and the state-dict round-trip. A restored AdamWBF16 or Muon also has to round bit-identically to the uninterrupted run. The same file checks that both optimizers advance `param._version` in their step, and that the low-precision weight cache serves the stepped weight after a step of AdamWBF16, Muon, FlashAdamW or torch's fused AdamW. For the weight caches' own tests, see [Low-Precision MoE](low-precision-moe-kernels.md#the-simulated-path).

`test_bf16_optimizer_ep.py` runs full and LoRA training under EP=8 and asserts both distributed SR claims. One is that `exp_avg_sq` on a local expert shard tracks an fp32 reference (de-bias). The other is that the SR-rounded weight is bit-identical across the EP replicate group.

## References

- [Stochastic Rounding for BF16 Training](https://arxiv.org/abs/2010.06192)
- [DeepSeek V3 Technical Report](https://arxiv.org/abs/2412.19437), which keeps the AdamW moments in bf16 at 671B scale
