# Muon Optimizer (Newton-Schulz Orthogonalization)

Muon projects each gradient matrix onto the nearest orthogonal matrix using Newton-Schulz iteration, and uses the result as the update direction for matrix-shaped parameters.

The momentum/nesterov and weight-decay/update math is done per parameter with fused Triton kernels. The orthogonalization itself is done with the Newton-Schulz kernel (quack/cutlass, or a torch-only fallback). The code is in `halo/optimizers/muon.py`.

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

With `optim: muon`, the trainer calls `muon_optimizer_from_args` (`halo/optimizers/muon.py`), which passes on `learning_rate`, `weight_decay`, `adam_epsilon` and the decay-parameter set.

`adam_beta1` and `adam_beta2` only reach Muon's internal scalar AdamW when the config sets them to something other than the HF default. Otherwise, Muon uses its own tuned `DEFAULT_SCALAR_BETAS = (0.9, 0.95)`, since HF's default `adam_beta2` of `0.999` would silently retune the scalar optimizer of every Muon config that never mentions betas.

Everything else takes the `build_muon_optimizer` default: `momentum=0.95`, `nesterov=True`, `scalar_lr=lr`, `ns_algorithm="gram_newton_schulz"`, `ns_use_kernels=True`. To change those, call `build_muon_optimizer` directly:

```python
from halo.optimizers.muon import build_muon_optimizer
opt = build_muon_optimizer(model, lr=3e-4, weight_decay=0.1, ns_algorithm="standard_newton_schulz")
```

## Parameter splitting

`build_muon_optimizer` splits the parameters by shape and module role:

- Hidden 2D+ weight matrices (Linear, conv) are optimized with Muon, using Newton-Schulz.
- Anything below 2D (biases, norms), the token embedding and `lm_head` are optimized with an internal scalar optimizer at `scalar_lr` with betas `(0.9, 0.95)`.

The embedding and head are not optimized by Muon, even though they are 2D, because their rows index the vocabulary, where Newton-Schulz is a bad fit and empirically harmful.

They are identified from the module tree the model declares (`get_input_embeddings()` / `get_output_embeddings()` plus a pooled `score`/`classifier` head), so a family that spells its embedding `tok_embeddings` or its head `output` is routed correctly. On top of the accessors, the list of name markers in `_is_embedding_or_head` is a second exclusion that is always active, to catch models that expose none.

The scalar optimizer is [AdamWBF16](bf16-optimizer.md), not `torch.optim.AdamW`. Muon requires bf16 hidden weights, so the scalar parameters are bf16 too. A nearest-rounding write would truncate every sub-ULP update to zero, and norm weights near 1 would never move. The bf16 spacing there is 3.9e-3 below 1.0 and 7.8e-3 above. AdamWBF16 also steps the local shard of each parameter, so it accepts the mix of sharded DTensors and plain tensors that you get under EP and TP, which a foreach or fused AdamW rejects.

Muon takes about 4 bytes per parameter for 2D parameters (bf16 weight and bf16 momentum) and about 6 bytes per parameter for 1D parameters (bf16 weight and bf16 AdamW states). The transient Newton-Schulz buffers come on top of that.

Parameters that have the same shape are stacked together for the Newton-Schulz kernel, in chunks of 32 (`_GNS_CHUNK_SIZE`). The scaled output of each chunk is copied straight back into the update buffers of the parameters it came from. The transient memory for a step is therefore a bf16 update buffer for every parameter, plus one stacked chunk and its Newton-Schulz output.

Leave some headroom for the update buffers, which are one bf16 copy of the matrix parameters. You also see the same transient once on resume, when the restore primes state with a zero-LR step.

**Muon-routed weights must be bf16.** If a 2D+ parameter that Muon would orthogonalize is not bf16,
construction raises an error that names the parameter. The fp32 master-weight knobs (`fp32_non_ep_params`,
`fp32_router`, `fp32_experts`) therefore cannot be used with `optim: muon`.

Construction also raises if the model has no 2D+ parameter. And setting `bf16_optimizer: true` with
`optim: muon` raises, since they both select an optimizer.

The step raises if a local parameter, momentum or gradient is not contiguous in memory, because the kernels
index flat storage.

`state_dict` and `load_state_dict` are overridden to merge the scalar optimizer's moments into the standard
per-parameter index space. Otherwise the moments would be reset on resume, since upstream Muon only saves
its own state.

## Stochastic rounding on the bf16 weight write

`_weight_decay_update_kernel` computes the update in fp32 and rounds the new weight to bf16 with stochastic rounding (SR). It uses the same `sr_round_to_bf16` step as [AdamWBF16](bf16-optimizer.md) (`halo/optimizers/stochastic_rounding.py`).

The orthogonalized update, after the RMS-norm scaling, has a magnitude of about `lr`. For typical fine-tuning learning rates, that is smaller than the ULP of a bf16 weight, so nearest rounding would truncate the entire update to zero.

SR keeps the write unbiased, so that small updates can accumulate. Each seed is a function of the parameter's step count (Muon stores a `step` entry in its per-parameter state) and its name, so replicas stay bit-identical and a resume rounds the same way as an uninterrupted run. The key is separate from the one used by the internal AdamWBF16 (see [AdamWBF16](bf16-optimizer.md#stochastic-rounding)).

Both legs follow the device skip flag (`skip_next_step_if`, as on [AdamWBF16](bf16-optimizer.md#clipping-and-skipping-inside-the-step)). Nothing gets written by the momentum or weight kernels under it, and the internal AdamWBF16 skips with them.

## Newton-Schulz kernel backend

The orthogonalization matmuls can run on a CUDA backend provided by `quack-kernels` / `nvidia-cutlass-dsl`, controlled by `ns_use_kernels`, which is on by default. `build_muon_optimizer` probes the kernel on a tiny tensor at construction. If this call raises on any rank, due to a missing package, an import error or an ABI mismatch, every rank warns and falls back to a torch-only path that is slower but numerically equivalent. This keeps replica updates bitwise identical.

The `Dockerfile` force-installs the ABI-compatible pair, `quack-kernels==0.6.4` and `nvidia-cutlass-dsl==4.6.2`, over the versions in `uv.lock`, which are `0.4.1` and `4.4.2`. This way, the probe passes and the kernel path is the active one in the images. A bare host on the lockfile versions uses the fallback.

## Benchmark

The optimizer step was timed in isolation on a single B300, on the Blackwell image, with Halo 1.1.0 or earlier. The command was `tests/gpu/optimizers/bench_muon.py --hidden 4096 --layers 8`. It builds a synthetic FFN of 8 layers × 4096 × 16384, 1.61B parameters in total, and reports the median of 20 timed steps.

| Optimizer | Optimizer step | Peak mem vs AdamW |
|---|:---:|:---:|
| AdamW (fused) | 7.7 ms | — |
| AdamWBF16 (SR) | 4.9 ms | −0.0% |
| Muon (Gram–Newton–Schulz) | 82.4 ms | +68% |
| Muon (standard NS) | 113.7 ms | — |

One Muon step costs 11–15× one fused AdamW step in this benchmark, and the script does not print a memory row for standard NS. This FFN is the worst case for Muon: it has only matrix parameters, so there is no other work to amortize the Newton-Schulz cost. On a real transformer, Newton-Schulz runs on smaller per-layer matrices, next to a larger forward and backward. No whole-step run is recorded, so you should measure on your own model.

To get tables for your hardware, run `tests/gpu/optimizers/bench_muon.py` or `tests/gpu/optimizers/bench_muon_qwen3_5.py` (real Qwen3.5-2B).

## Compatibility

Muon is compatible with FSDP2, gradient checkpointing and all of the parallelism modes except PP. This works because the Muon kernels operate on the local shard after `to_local` (`halo/runtime/dtensor.py`) unwraps the DTensors.

PP refuses it at trainer construction, via `reject_pp_named_optimizer`, because there is no PP run that validates Muon.

The kernels operate on the local shard of a matrix. That means Newton-Schulz orthogonalizes the shard each rank holds, not the full matrix, so the Muon update is an approximation that depends on the sharding layout and world size. Halo accepts this approximation because it keeps the step free of communication. You should re-tune your Muon hyperparameters if you change the world size materially.

The approximation does not apply to 3D expert tensors under EP and FSDP2, because they are sharded on the expert dimension and each expert matrix is orthogonalized in its entirety. It does apply to every 2D weight that a rank holds only part of:

- dense weights under FSDP2 and TP, on either split dimension
- 2D expert stacks, such as the expert biases in gpt-oss (`[E_local, M]` under EP, dim-0 shards under FSDP2)
- every expert matrix under expert-TP (`expert_tp_size > 1`), as the FFN dimension of each expert is split across the ETP group

Because Newton-Schulz normalizes its input, the Muon-routed 2D updates are not constrained by `max_grad_norm` clipping. Only the scalar and embedding AdamW leg is.

## References

- [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) adds weight decay and a per-parameter update scale for Muon at scale.
- [gram-newton-schulz](https://github.com/Dao-AILab/gram-newton-schulz) is the upstream implementation, a git dependency whose commit `uv.lock` pins.
