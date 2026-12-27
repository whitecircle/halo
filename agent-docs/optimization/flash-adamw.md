# FlashAdamW (Quantized Optimizer States)

FlashAdamW is a drop-in replacement for AdamW that reduces optimizer memory per parameter by about 58%. It uses 8-bit quantized Adam moments and a 24-bit master weight. It also has Triton kernels that perform the quantization and dequantization within the update. Its convergence matches AdamW's.

AdamW uses 12 bytes per parameter (fp32 `exp_avg`, fp32 `exp_avg_sq`, and fp32 master weight). FlashAdamW uses about 5 bytes per parameter (int8 `exp_avg`, int8 `exp_avg_sq`, and 3-byte master weight, with the bf16 parameter as the high bits and an 8-bit low-bit correction). For a 20B parameter model, that is 240 GB against about 100 GB of optimizer state.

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

`flashoptim` is part of both images, at the version pinned in `uv.lock`, like the rest of the lockfile (the image's export carries the `flash-optimizers` extra). So you can use `optim: flash_adamw` in either image without installing anything extra. On a bare host, you need to install the extra, which is resolved from PyPI:

```bash
uv pip install -e ".[flash-optimizers]"   # or: pip install flashoptim
```

If you use `optim: flash_adamw` without the package installed, it raises an import error that says what to install.

When the trainer builds the optimizer, it calls `flash_adamw_optimizer_from_args` in `halo/optimizers/flash_adamw.py`. That function reads `learning_rate`, `weight_decay`, `adam_beta1`, `adam_beta2` and `adam_epsilon` from `TrainingArguments`. The one parameter it does not read from there is `master_weight_bits`, so over YAML that stays at its default. To override it, call `build_flash_adamw_optimizer(model, lr=..., weight_decay=..., master_weight_bits=24)` yourself. The wrapper splits the parameters into two groups with different weight decay: `decay_parameters` get `weight_decay` and the rest get `0.0`.

The defaults of `build_flash_adamw_optimizer` are `lr=1e-3`, `betas=(0.9, 0.999)`, `eps=1e-8`, `weight_decay=0.01` and `master_weight_bits=24`. A `master_weight_bits` of 24 is bf16 plus an 8-bit correction, 32 is full fp32, and `None` keeps no master weights.

## Benchmark

Over the same bf16 parameters with bf16 states, FlashAdamW uses 8.6% less peak memory than `torch.optim.AdamW(fused=True)`, but its optimizer step takes about 5 ms longer, due to the time it takes to quantize and dequantize the states.

These numbers come from the optimizer micro-benchmark on B300, with Halo 1.1.0 or earlier, using `tests/gpu/optimizers/bench_muon.py --hidden 4096 --layers 8` on a synthetic FFN. [Muon → Benchmark](muon-optimizer.md#benchmark) compares AdamW, AdamWBF16 and Muon at the same shape.

In one long-context run, FlashAdamW took about 50 s per step, compared with about 34 s on the default `optim`, which `bf16: true` resolves to AdamWBF16 (GLM-4.7-Flash `ep8`, 32k-token rows, Halo 1.1.0 or earlier). What makes up this difference was not measured.

A real-model benchmark lives in `tests/gpu/optimizers/bench_muon_qwen3_5.py` (Qwen3.5-2B).

## When to use which optimizer

| Optimizer | Memory | Convergence | Best for |
|---|---|---|---|
| `adamw_torch_fused` under `bf16: false` | 12B/param | Baseline | fp32 runs; refused where plain expert tensors meet FSDP2 DTensors ([AdamWBF16 → Usage](bf16-optimizer.md#usage)) |
| AdamWBF16 (auto: the default `adamw_torch_fused` under `bf16: true`) | 6B/param | Same as FP32 | Standard bf16 training |
| `flash_adamw` | ~5B/param | Same as AdamW | Maximum memory savings |
| `muon` | ~4–6B/param | — | Orthogonalized updates on matrix params — see [Muon](muon-optimizer.md) |

## Compatibility

You can use `optim: flash_adamw` on any distributed trainer. It supports gradient checkpointing and FSDP2. `flashoptim` steps each parameter separately and unwraps DTensors down to their local shards before running the kernel, which means it can handle weight-decay groups that mix FSDP2 or TP DTensors with the plain rank-local tensors from EP and `fp32_non_ep_params`. See `examples/sft/laguna/laguna-s-2.1-ultrachat-ep.yaml` for a recipe that runs it with `expert_parallel_size: 8`.

Pipeline parallelism refuses this optimizer when the trainer is created (see `reject_pp_named_optimizer`), as no PP run validates it. Setting `bf16_optimizer: true` in addition also raises (see [AdamWBF16 → Usage](bf16-optimizer.md#usage)).

`tests/gpu/optimizers/test_flash_adamw.py` tests a single GPU. It checks that the optimizer can be created, that the loss goes down, that the decay filtering works, that it saves memory and that the state dict round-trips bit-exactly. `test_flash_adamw_parallel.py` runs on two GPUs through the trainer and tests EP2 with a mixed DTensor and plain group, FSDP2 and the refusal to save uneven shards.

`flashoptim`'s fused kernel has no device skip flag, so the [non-finite step guard](../reference/trainer-architecture.md#non-finite-steps) reads the gradient norm back before every FlashAdamW step and skips a non-finite one on the host. FlashAdamW therefore keeps the one host sync per step that AdamWBF16 and Muon avoid.

The fused Triton update in `flashoptim` writes through raw pointers that ATen never sees, so it doesn't advance the version counters of the parameters. The low-precision weight caches do that for the weights they hold, after each optimizer step ([Low-Precision MoE](low-precision-moe-kernels.md#the-simulated-path)).

**An unevenly sharded parameter fails the first checkpoint.** `flashoptim`'s `state_dict` refuses any FSDP2 DTensor parameter where the sharded dimension is not divisible by the mesh size, so the trainer's all-or-nothing shard save raises at the first checkpoint, even though training is unaffected. `_warn_if_uneven_shards` (`halo/optimizers/flash_adamw.py`) already warns when the optimizer is built. If you only need the weights, set `save_only_model: true`. To keep the optimizer state, either choose dimensions that are divisible by the shard world, or use a different `optim`.

## References

- `flashoptim` is Databricks' implementation. `pyproject.toml` allows `>=0.1.3,<0.2.0`, and `uv.lock`, and so the
  images, pin `0.1.4`.
- [8-Bit Optimizer Paper](https://arxiv.org/abs/2110.02861) on dynamic quantization for Adam states
