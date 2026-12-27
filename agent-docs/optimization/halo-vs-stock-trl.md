# Halo vs stock TRL / transformers

These runs compare Halo 1.2.0 with `trl.SFTTrainer` 1.17.1, measured on Transformers 5.20.2, 8× B300 and the Blackwell
image, in bf16 with FA4, Liger and `grouped_mm` experts. Both sides use the same model, rows and kernels, so the only
difference is the framework, except in TRL's Qwen3.6-35B-A3B 16k row, which ran SDPA. For the rates themselves, with
NeMo AutoModel and Megatron Bridge beside them, and the conditions for reading them, see
[Throughput Benchmarks](throughput-benchmarks.md#full-parameter-sft-framework-comparison).

## Halo 1.2.0 against TRL 1.17.1

The table gives Halo's rate over TRL's on short rows of 16k and 4k tokens, at 131,072 tokens per step.

| Shape | Halo 1.2.0 / TRL | TRL layout |
|---|---:|---|
| Qwen3-8B, 16k | 1.10 | ZeRO-2 (ZeRO-3: 16,166 tok/s/GPU) |
| Qwen3-8B, 4k, batch 4 | 1.13 | ZeRO-2 (ZeRO-3: 19,369) |
| gpt-oss-20b, 16k | 2.77 | ZeRO-2, aux coefficient 0 (ZeRO-3: 9,011) |
| gpt-oss-20b, 16k, checkpointing | 2.47 | ZeRO-2 (ZeRO-3: 8,282) |
| gpt-oss-20b, 4k, batch 4 | 3.06 | ZeRO-2 (ZeRO-3: 9,309) |
| Qwen3.5-35B-A3B, 16k | 1.41 | ZeRO-2, FA4, steady state (1.54 against its 10-step mean of 13,137, which includes two slow steps) |
| Qwen3-30B-A3B, 16k | 1.27 | ZeRO-2 (ZeRO-3: 12,750) |
| Qwen3.6-35B-A3B, 16k | 1.59 | ZeRO-2, SDPA (FA4 not run) |

On packed 64k and 128k rows, Halo runs 1.17× faster than TRL on Qwen3.5-9B, 1.47× on Qwen3.6-35B-A3B and 1.50× on
Qwen3.5-122B-A10B. TRL's rows there use bf16 parameters and Adam moments. Its fp32-master runs are within 3% of
those on the 9B and 35B, and do not fit on the 122B. Halo's rows are the median of 3 runs of a chosen setup, and
TRL's are single runs of its best layouts.

Halo's lead is largest on gpt-oss-20b and smallest on dense Qwen3-8B. The first-step loss on the same batch agrees to three decimals in seven of the eight short shapes. TRL's default adds the
router auxiliary loss (coefficient 0.9 on gpt-oss) to its loss, so every throughput row sets it to 0.

## What differs between the two sides

| | TRL 1.17.1 | Halo |
|---|---|---|
| Trainer | `trl.SFTTrainer` | `DistributedSFTTrainer` |
| Precision | bf16 + FA4 bf16 compute (SDPA on the Qwen3.6-35B-A3B 16k row) | bf16 + FA4 bf16 compute |
| Optimizer | `adamw_torch_fused` over bf16 weights: bf16 moments, nearest rounding, 6 B/param (fp32 master with mixed precision) | AdamWBF16 + stochastic rounding, 6 B/param |
| Sharding | FSDP2 ZeRO-2 or ZeRO-3 (`reshard_after_forward`) | FSDP2 ZeRO-2 default + Expert Parallelism, ZeRO-3 for the 122B |
| Expert kernel | `grouped_mm` (Transformers default) | `grouped_mm` + EP token distribution |
| Liger / loss | Liger on; fused linear CE in the MoE applier | Liger on, plain CE by default; fused linear CE in the comparison rows that name it |
| Packed rows | pre-packed rows with `seq_lengths`, `padding_free`, FA4 varlen | `DataCollatorWithPacking`, FA4 varlen |

## TRL expert parallelism

TRL 1.17.1 has no expert-parallel option of its own. Transformers' expert-parallel path, which is not a TRL trainer
feature and was enabled through a local patch, trains gpt-oss-20b at 16k at 2,184 tok/s/GPU and 117.6 GiB. That is 4.4×
slower than TRL's ZeRO-2 row and 9× slower than Halo's `ep8` row at 19,817. The run used `ep_size` 8 with the experts
as DTensors, 4 of 32 local, and was not tuned.

## Gradient checkpointing on vs off

gpt-oss-20b at 16k, batch 1, Halo `ep1` with fused linear cross-entropy against TRL ZeRO-2:

| | Checkpointing | No checkpointing | Gain | Peak GiB (on → off) |
|---|---:|---:|---:|---|
| Halo 1.2.0 | 21,559 | 26,612 | +23% | 62.1 → 116.3 |
| TRL 1.17.1 | 8,741 | 9,595 | +10% | 76.6 → 163.5 |

Halo's lead grows without checkpointing, from 2.47× to 2.77×, and its peak is lower in both columns. TRL on ZeRO-3
with checkpointing fits in 50.6 GiB (8,282 tok/s/GPU), below Halo's 62.1 GiB.

## Long context on gpt-oss-20b (Halo 1.0.0)

These rows ran on Halo 1.0.0 against the TRL version that release pinned, which was not recorded. Every row used
fused linear cross-entropy at batch 1 with gradient checkpointing, and each cell gives tok/s/GPU · peak GiB. No
1.2.0 run replaces the CP rows.

| config | 128k | 256k |
|---|---|---|
| TRL (ZeRO-3) | 5,961 · 93 | 4,463 · 148 |
| **Halo `ep1` ZeRO-3 (dense)** | **9,566 · 67** | **5,728 · 112** |
| Halo `ep8 × cp4` (`dp2`) | 1,898 · 81 | 2,310 · 142 |
| Halo `ep8 × cp8` (`dp1`) | 3,810 · 47 | 2,395 · 77 |
| Halo dense CP-only (ZeRO-3) | 3,279 · **32** | 1,836 · **56** |
| Halo `ep1` ZeRO-2, `ep8`, `ep8 × cp2`, `ep8 × tp8` | OOM / crash | OOM / crash |

- Dense `ep1` ZeRO-3 has the highest throughput at both lengths and a lower peak than TRL.
- More CP is strictly better past 64k: `ep8 × cp8` beats `ep8 × cp4` on both axes at 128k.
- Dense CP-only ZeRO-3 uses the least memory, 32 GiB at 128k and 56 GiB at 256k, and is the only long-context mode that
  doesn't require DeepEP. You can trade memory for throughput by splitting 4 ways instead of 8. At 256k, `cp4` runs
  2,257 · 98 against `cp8`'s 1,836 · 56.
- `ep1` ZeRO-2 runs out of memory because ZeRO-2 keeps all 41.8 GB of bf16 weights gathered on every rank.
- No transport is validated for `ep8`, `ep8 × cp2` or `ep8 × tp8`, which each put 128k tokens per rank through the
  dispatch. Elastic `ep8` deadlocks from about 64k tokens per rank. `ep_buffer_backend: legacy` has not run an `ep8`
  training step at 128k tokens per rank, although its dispatch alone is bit-exact to 200k
  ([DeepEP → Transport backend](../infrastructure/deepep.md#transport-backend),
  [Dispatch token ceiling](../infrastructure/deepep.md#dispatch-token-ceiling)).

## Convergence (Halo 1.1.0)

TRL on ZeRO-3, Halo dense (`ep1`), `ep2` and `ep8` reach the same loss, 0.002048 to 0.002051 at step 200, and sit
within 0.8% of each other by step 100. Each ran 200 steps on the same seeded data at global batch 16 and a constant
learning rate on 8× B300.

## Reproduce

```bash
# TRL baseline, synthetic fixed-length rows (ZeRO-3 FSDP2; --fsdp_sharding shard_grad_op for ZeRO-2)
torchrun --nproc_per_node=8 tests/gpu/profiling/benchmark_trl_baseline.py \
    --model gpt-oss-20b --seq 4096 --batch_size 1
# Halo EP1 / EP2 / EP8 (add --zero3 for ZeRO-3, --no_gc to drop checkpointing)
torchrun --nproc_per_node=8 tests/gpu/profiling/benchmark_sft_ep.py \
    --model gpt-oss-20b --ep 2 --seq 65536 --batch_size 1
# convergence (--ep 0 = TRL, >=1 = Halo)
torchrun --nproc_per_node=8 tests/gpu/profiling/benchmark_convergence.py \
    --ep 0 --seq 2048 --batch_size 2 --steps 200
```

The benchmark scripts use `create_benchmark_dataset` to create a dataset of 64 rows of exactly `seq` uniform
token ids, with `labels = input_ids`. This shape fixture isolates the framework comparison by holding the
length fixed. The scripts use `learning_rate=2e-5`, seed 42, `gradient_accumulation_steps=1` and a constant
global batch of `8 × per_device_train_batch_size`. For TRL, they use `fsdp="full_shard auto_wrap"` and
`fsdp_config={"version": 2, "reshard_after_forward": …}`, where true is ZeRO-3.
