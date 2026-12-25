# FlashAdamW (Quantized Optimizer States)

FlashAdamW is a drop-in replacement for AdamW that cuts per-parameter optimizer memory by about 58%, with 8-bit quantized Adam moments and a 24-bit master weight. Its Triton kernels quantize and dequantize within the update, and it matches AdamW's convergence.

AdamW uses 12 bytes per parameter: an fp32 `exp_avg`, an fp32 `exp_avg_sq` and an fp32 master weight. FlashAdamW uses about 5 bytes: an int8 `exp_avg`, an int8 `exp_avg_sq` and a 3-byte master made of the bf16 parameter as the high bits and an 8-bit low-bit correction. At 20B parameters, that is 240 GB against about 100 GB of optimizer state.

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

Both images install `flashoptim` at the locked version with the rest of `uv.lock` (the image's export carries the `flash-optimizers` extra), so `optim: flash_adamw` works there without an extra install. On a bare host, install the extra, which resolves from PyPI:

```bash
uv pip install -e ".[flash-optimizers]"   # or: pip install flashoptim
```

Without the package, `optim: flash_adamw` raises an import error stating what to install.

The trainer path goes through `flash_adamw_optimizer_from_args` in `halo/optimizers/flash_adamw.py`, which reads `learning_rate`, `weight_decay`, `adam_beta1`, `adam_beta2` and `adam_epsilon` from `TrainingArguments`. Only `master_weight_bits` is not read from there, so over YAML it stays at its default. To override it, call `build_flash_adamw_optimizer(model, lr=..., weight_decay=..., master_weight_bits=24)` directly. The wrapper splits the parameters into two weight-decay groups: `decay_parameters` get `weight_decay` and the rest get `0.0`.

The defaults of `build_flash_adamw_optimizer` are `lr=1e-3`, `betas=(0.9, 0.999)`, `eps=1e-8`, `weight_decay=0.01` and `master_weight_bits=24`. A `master_weight_bits` of 24 is bf16 plus an 8-bit correction, 32 is full fp32, and `None` keeps no master weights.

## Benchmark

FlashAdamW uses 8.6% less peak memory than `torch.optim.AdamW(fused=True)` over the same bf16 parameters with bf16 states, but its optimizer step takes about 5 ms longer to quantize and dequantize the states. These numbers come from the optimizer micro-benchmark on B300, Halo 1.1.0 or earlier, with `tests/gpu/optimizers/bench_muon.py --hidden 4096 --layers 8` on a synthetic FFN. [Muon → Benchmark](muon-optimizer.md#benchmark) compares AdamW, AdamWBF16 and Muon at the same shape.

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

Every distributed trainer accepts `optim: flash_adamw`, and it works with gradient checkpointing and FSDP2. `flashoptim` steps each parameter separately and unwraps DTensors to their local shard before running the kernel, so it can handle a weight-decay group that mixes FSDP2 or TP DTensors with the plain rank-local tensors of EP and `fp32_non_ep_params`. `examples/sft/laguna/laguna-s-2.1-ultrachat-ep.yaml` runs it at `expert_parallel_size: 8`.

Pipeline parallelism refuses it at trainer construction (`reject_pp_named_optimizer`), as no PP run validates it. Setting `bf16_optimizer: true` alongside it also raises ([AdamWBF16 → Usage](bf16-optimizer.md#usage)). `tests/gpu/optimizers/test_flash_adamw.py` covers one GPU: creation, loss descent, decay filtering, memory savings and a bit-exact state-dict round-trip. `test_flash_adamw_parallel.py` runs two GPUs through the trainer: EP2 with a mixed DTensor and plain group, FSDP2, and the uneven-shard save refusal.

Because `flashoptim`'s fused kernel takes no device skip flag, the [non-finite step guard](../reference/trainer-architecture.md#non-finite-steps) reads the gradient norm back before every FlashAdamW step and skips a non-finite one on the host. FlashAdamW therefore keeps the one host sync per step that AdamWBF16 and Muon avoid.

`flashoptim`'s fused Triton update writes through raw pointers ATen never sees, so it leaves each parameter's version counter where it was. After every optimizer step, the low-precision weight caches advance the counters of the weights they hold ([Low-Precision MoE](low-precision-moe-kernels.md#the-simulated-path)).

**An unevenly sharded parameter fails the first checkpoint.** `flashoptim`'s `state_dict` refuses any FSDP2 DTensor parameter whose sharded dimension is not divisible by the mesh size, so the trainer's all-or-nothing shard save raises at the first checkpoint, though training itself is unaffected. `_warn_if_uneven_shards` (`halo/optimizers/flash_adamw.py`) warns when the optimizer is built. Set `save_only_model: true` for weights-only checkpoints, or keep optimizer state by picking dimensions divisible by the shard world or another `optim`.

## References

- `flashoptim` is Databricks' implementation. `pyproject.toml` allows `>=0.1.3,<0.2.0`, and `uv.lock`, and so the
  images, pin `0.1.4`.
- [8-Bit Optimizer Paper](https://arxiv.org/abs/2110.02861) on dynamic quantization for Adam states
