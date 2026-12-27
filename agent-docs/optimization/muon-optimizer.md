# Muon Optimizer (Newton-Schulz Orthogonalization)

Muon projects each gradient matrix onto the nearest orthogonal matrix via Newton-Schulz iteration and uses that as the update direction on matrix-shaped parameters. Fused Triton kernels do the momentum/nesterov and weight-decay/update math per parameter, and the orthogonalization itself runs the Newton-Schulz kernel (quack/cutlass, or a torch-only fallback). The code is in `halo/optimizers/muon.py`.

## Usage

```yaml
optim: muon
learning_rate: 3e-4
weight_decay: 0.1
```

```bash
torchrun --nproc_per_node=8 \
    scripts/training/sft.py examples/sft/qwen3/qwen3-4b-ultrachat.yaml \
    --optim=muon --learning_rate=3e-4 --weight_decay=0.1
```

`optim: muon` routes through `muon_optimizer_from_args` (`halo/optimizers/muon.py`), which forwards `learning_rate`, `weight_decay`, `adam_epsilon`, and the decay-parameter set.

`adam_beta1` and `adam_beta2` only reach Muon's internal scalar AdamW when the config sets them to something other than the HF default. Otherwise Muon's tuned `DEFAULT_SCALAR_BETAS = (0.9, 0.95)` is used, since HF's `adam_beta2` default of `0.999` would silently retune the scalar optimizer of every Muon config that never mentions betas.

Everything else takes the `build_muon_optimizer` default: `momentum=0.95`, `nesterov=True`, `scalar_lr=lr`, `ns_algorithm="gram_newton_schulz"`, `ns_use_kernels=True`. To change those, call `build_muon_optimizer` directly:

```python
from halo.optimizers.muon import build_muon_optimizer
opt = build_muon_optimizer(model, lr=3e-4, weight_decay=0.1, ns_algorithm="standard_newton_schulz")
```

## Parameter splitting

`build_muon_optimizer` splits parameters by shape and module role:

- Hidden 2D+ weight matrices (Linear, conv) take Muon with Newton-Schulz.
- Everything below 2D (biases, norms), the token embedding and `lm_head` take an internal scalar optimizer at `scalar_lr` with betas `(0.9, 0.95)`.

The embedding and head are excluded, even though they are 2D, because their rows index the vocabulary, where Newton-Schulz is ill-suited and empirically harmful.

They are identified from the module tree the model declares (`get_input_embeddings()` / `get_output_embeddings()` plus a pooled `score`/`classifier` head), so a family spelling its embedding `tok_embeddings` or its head `output` is routed correctly. `_is_embedding_or_head`'s name-marker list is a second, always-active exclusion on top of the accessors, catching models that expose none.

The scalar optimizer is [AdamWBF16](bf16-optimizer.md), not `torch.optim.AdamW`. Muon needs bf16 hidden weights, so the scalar parameters are bf16 too. A nearest-rounding write would truncate every sub-ULP update to zero, and norm weights near 1, where the bf16 spacing is 3.9e-3 below 1.0 and 7.8e-3 above, would never move. AdamWBF16 also steps each parameter's local shard, so it accepts the mix of sharded DTensors and plain tensors under EP and TP that a foreach or fused AdamW rejects.

Memory per parameter is about 4 bytes for 2D (bf16 weight and bf16 momentum) and about 6 bytes for 1D (bf16 weight and bf16 AdamW states), plus transient Newton-Schulz buffers.

Halo stacks parameters with the same shape for the Newton-Schulz kernel in chunks of 32 (`_GNS_CHUNK_SIZE`) and copies each chunk's scaled output straight back into its parameters' update buffers. The step's transient is therefore a bf16 update buffer for every parameter, plus one stacked chunk and its Newton-Schulz output. Leave headroom for the update buffers, which are one bf16 copy of the matrix parameters, and expect the same transient once on resume, when the restore primes state with a zero-LR step.

**Muon-routed weights must be bf16.** Construction raises if any 2D+ parameter it would orthogonalize is not
bf16, naming the offender. This makes the fp32 master-weight knobs (`fp32_non_ep_params`, `fp32_router`,
`fp32_experts`) incompatible with `optim: muon`. It also raises if the model has no 2D+ parameter. Setting
`bf16_optimizer: true` alongside `optim: muon` raises too, because both select an optimizer.

The step raises on a local parameter, momentum or gradient that is not contiguous in memory, because the kernels
index flat storage.

`state_dict` and `load_state_dict` are overridden to merge the scalar optimizer's moments into the
standard per-parameter index space. Upstream Muon saves only its own state, so without this the moments
would be reset on resume.

## Stochastic rounding on the bf16 weight write

`_weight_decay_update_kernel` computes the update in fp32 and rounds the new weight to bf16 with stochastic rounding, the same `sr_round_to_bf16` step as [AdamWBF16](bf16-optimizer.md) (`halo/optimizers/stochastic_rounding.py`). The orthogonalized update has a magnitude of about `lr` after RMS-norm scaling, which is below the bf16 weight ULP at typical fine-tuning learning rates, so nearest rounding would truncate the entire update to zero.

Stochastic rounding (SR) keeps the write unbiased so that small updates can accumulate. Each seed is keyed by the parameter's step count (a `step` entry in Muon's per-parameter state) and its name, under a key separate from the internal AdamWBF16's (see [AdamWBF16](bf16-optimizer.md#stochastic-rounding)), so replicas stay bit-identical and a resume rounds the same way as an uninterrupted run.

The device skip flag (`skip_next_step_if`, as on [AdamWBF16](bf16-optimizer.md#clipping-and-skipping-inside-the-step)) applies to both legs: the momentum and weight kernels write nothing under it, and the internal AdamWBF16 skips with them.

## Newton-Schulz kernel backend

The orthogonalization matmuls can run on the `quack-kernels` / `nvidia-cutlass-dsl` CUDA backend (`ns_use_kernels`, on by default). `build_muon_optimizer` probes the kernel on a tiny tensor at construction. If the call raises on any rank, from a missing package, an import error or an ABI mismatch, every rank warns and falls back to a slower, numerically equivalent torch-only path, so replica updates stay bitwise identical.

The `Dockerfile` force-installs the ABI-compatible pair (`quack-kernels==0.6.4`, `nvidia-cutlass-dsl==4.6.2`) over `uv.lock`'s `0.4.1` / `4.4.2`, so the probe passes and the kernel path is the active one in the images. A bare host on the lockfile versions takes the fallback.

## Benchmark

The optimizer step was timed alone on one B300 in the Blackwell image, on Halo 1.1.0 or earlier, with `tests/gpu/optimizers/bench_muon.py --hidden 4096 --layers 8`. The script builds a synthetic FFN of 8 layers × 4096 × 16384 (1.61B parameters) and reports the median of 20 timed steps.

| Optimizer | Optimizer step | Peak mem vs AdamW |
|---|:---:|:---:|
| AdamW (fused) | 7.7 ms | — |
| AdamWBF16 (SR) | 4.9 ms | −0.0% |
| Muon (Gram–Newton–Schulz) | 82.4 ms | +68% |
| Muon (standard NS) | 113.7 ms | — |

A Muon step costs 11–15× a fused AdamW step here, and the script does not print a memory row for standard NS. This FFN is the worst case: it holds only matrix parameters, so nothing amortizes the Newton-Schulz cost. On a real transformer, Newton-Schulz runs on smaller per-layer matrices alongside a larger forward and backward. No whole-step run is recorded, so measure on your model.

Run `tests/gpu/optimizers/bench_muon.py` or `tests/gpu/optimizers/bench_muon_qwen3_5.py` (real Qwen3.5-2B) for tables on your hardware.

## Compatibility

Muon works with FSDP2, gradient checkpointing and every parallelism mode but PP, because the kernels operate on the local shard after `to_local` (`halo/runtime/dtensor.py`) unwraps DTensors. Pipeline parallelism refuses it at trainer construction (`reject_pp_named_optimizer`), as no PP run validates it.

Because the kernels work on the local shard, Newton-Schulz orthogonalizes each rank's shard, not the full matrix, so the Muon update is an approximation that depends on the sharding layout and world size. Halo accepts this to keep the step free of communication, so re-tune Muon hyperparameters if the world size changes materially. 3D expert tensors are exempt under EP and FSDP2, because they shard on the expert dimension and each expert matrix orthogonalizes whole. The approximation applies to every 2D weight a rank holds only part of:

- dense weights under FSDP2 and TP, on either split dimension;
- 2D expert stacks such as gpt-oss's expert biases (`[E_local, M]` under EP, dim-0 shards under FSDP2);
- every expert matrix under expert-TP (`expert_tp_size > 1`), since each expert's FFN dimension is split across the ETP group.

Because Newton-Schulz normalizes its input, `max_grad_norm` clipping only constrains the scalar and embedding AdamW leg, not the Muon-routed 2D updates.

## References

- [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) adds weight decay and a per-parameter update scale for Muon at scale.
- [gram-newton-schulz](https://github.com/Dao-AILab/gram-newton-schulz) is the upstream implementation, a git dependency whose commit `uv.lock` pins.
