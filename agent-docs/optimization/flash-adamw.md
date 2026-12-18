# FlashAdamW (Quantized Optimizer States)

FlashAdamW is a drop-in replacement for AdamW that cuts per-parameter optimizer memory by about 58% with 8-bit quantized Adam moments and a 24-bit master weight, with quantize/dequantize fused into the update by Triton kernels. Convergence matches AdamW.

Per parameter, AdamW keeps 12 B: an fp32 `exp_avg`, `exp_avg_sq` and master weight. FlashAdamW keeps about 5 B: an int8 `exp_avg`, an int8 `exp_avg_sq` and a 3 B master, which is the bf16 parameter as the high bits plus an 8-bit low-bit correction. At 20B parameters that is 240 GB against about 100 GB of optimizer state.

## Usage

```yaml
optim: flash_adamw
learning_rate: 1e-4
weight_decay: 0.01
```

```bash
torchrun --nproc_per_node=8 \
    scripts/training/sft.py examples/sft/qwen3/qwen3-4b-ultrachat.yaml \
    --optim=flash_adamw --learning_rate=1e-4 --weight_decay=0.01
```

Both images install `flashoptim` at its locked version with the rest of `uv.lock` (the image's export carries the `flash-optimizers` extra), so `optim: flash_adamw` works out of the box. On a bare host, install the extra (resolves from PyPI):

```bash
uv pip install -e ".[flash-optimizers]"   # or: pip install flashoptim
```

Without the package, `optim: flash_adamw` raises an import error stating what to install.

The trainer path, `flash_adamw_optimizer_from_args` in `halo/optimizers/flash_adamw.py`, reads `learning_rate`, `weight_decay`, `adam_beta1`, `adam_beta2` and `adam_epsilon`. Only `master_weight_bits` is not read from `TrainingArguments`, so over YAML it stays at its default. To override it, call `build_flash_adamw_optimizer(model, lr=..., weight_decay=..., master_weight_bits=24)` directly. The wrapper splits parameters into weight-decay groups: `decay_parameters` get `weight_decay`, and the rest get `0.0`.

`build_flash_adamw_optimizer` defaults: `lr=1e-3`, `betas=(0.9, 0.999)`, `eps=1e-8`, `weight_decay=0.01`, `master_weight_bits=24` (24 = bf16 + 8-bit correction, 32 = full fp32, `None` = no master weights).

## Benchmark

FlashAdamW's peak memory is 8.6% below that of `torch.optim.AdamW(fused=True)` over the same bf16 parameters with bf16 states, and its optimizer step takes about 5 ms longer to quantize and dequantize the states. The numbers come from the optimizer micro-benchmark on B300, Halo 1.1.0 or earlier, with `tests/gpu/optimizers/bench_muon.py --hidden 4096 --layers 8` on a synthetic FFN. [Muon → Benchmark](muon-optimizer.md#benchmark) compares AdamW, AdamWBF16 and Muon at the same shape.

One long-context run took about 50 s per step on FlashAdamW against about 34 s on the default `optim`, which `bf16: true` resolves to AdamWBF16 (GLM-4.7-Flash `ep8`, 32k-token rows, Halo 1.1.0 or earlier). What makes up the difference was not measured.

A real-model benchmark lives in `tests/gpu/optimizers/bench_muon_qwen3_5.py` (Qwen3.5-2B).

## When to use which optimizer

| Optimizer | Memory | Convergence | Best for |
|---|---|---|---|
| `adamw_torch_fused` under `bf16: false` | 12B/param | Baseline | fp32 runs; refused where plain expert tensors meet FSDP2 DTensors ([AdamWBF16 → Usage](bf16-optimizer.md#usage)) |
| AdamWBF16 (auto: the default `adamw_torch_fused` under `bf16: true`) | 6B/param | Same as FP32 | Standard bf16 training |
| `flash_adamw` | ~5B/param | Same as AdamW | Maximum memory savings |
| `muon` | ~4–6B/param | — | Orthogonalized updates on matrix params — see [Muon](muon-optimizer.md) |

## Compatibility

Every distributed trainer builds `optim: flash_adamw`, and it composes with gradient checkpointing and FSDP2. `flashoptim` steps per parameter and unwraps DTensors to their local shard before the kernel runs, so it accepts a weight-decay group that mixes FSDP2 or TP DTensors with the plain rank-local tensors of EP and `fp32_non_ep_params`. `examples/sft/laguna/laguna-s-2.1-ultrachat-ep.yaml` runs it at `expert_parallel_size: 8`.

Pipeline parallelism refuses it at trainer construction (`reject_pp_named_optimizer`), as no PP run validates it. `bf16_optimizer: true` beside it raises ([AdamWBF16 → Usage](bf16-optimizer.md#usage)). `tests/gpu/optimizers/test_flash_adamw.py` covers one GPU: creation, loss descent, decay filtering, memory savings and a bit-exact state-dict round-trip. `test_flash_adamw_parallel.py` runs two GPUs through the trainer: EP2 with a mixed DTensor and plain group, FSDP2, and the uneven-shard save refusal.

The [non-finite step guard](../reference/trainer-architecture.md#non-finite-steps) reads the gradient norm back before every FlashAdamW step and skips a non-finite one on the host: `flashoptim`'s fused kernel takes no device skip flag, so FlashAdamW keeps the one host sync per step that AdamWBF16 and Muon avoid.

`flashoptim`'s fused Triton update stores through raw pointers ATen never sees, so it leaves each parameter's version counter where it was. After every optimizer step, the low-precision weight caches advance it for the weights they hold ([Low-Precision MoE](low-precision-moe-kernels.md#the-simulated-path)).

**An unevenly sharded parameter fails the first checkpoint.** `flashoptim`'s `state_dict` refuses any FSDP2 DTensor parameter whose sharded dimension does not divide the mesh, so the trainer's all-or-nothing shard save raises at the first checkpoint. Training itself is unaffected. `_warn_if_uneven_shards` (`halo/optimizers/flash_adamw.py`) warns at optimizer build. Set `save_only_model: true` for weights-only checkpoints, or keep optimizer state by picking dimensions divisible by the shard world or another `optim`.

## References

- `flashoptim` is Databricks' implementation. `pyproject.toml` allows `>=0.1.3,<0.2.0`, and `uv.lock`, so the images, pin `0.1.4`.
- [8-Bit Optimizer Paper](https://arxiv.org/abs/2110.02861) on dynamic quantization for Adam states
