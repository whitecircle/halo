# Hyper-connection kernels

Halo runs two hyper-connection blocks on its own kernels: the mHC residual of GLM-5 Next and DeepSeek-V4, and [Flash-Next's gated residual](#flash-next-gated-residual).

On CUDA, GLM-5 Next and DeepSeek-V4 run both hyper-connections of every decoder layer, and DeepSeek-V4 its final `hc_head`, on Triton kernels. They live in `halo/kernels/hyper_connection.py` and are installed over upstream's forwards at load by `halo/models/hyper_connections.py`. Set `HALO_HC_KERNELS=0` to leave upstream's classes untouched for an A/B or a GPU where a kernel fails to build. A kernel that fails otherwise raises. Inputs off CUDA or in fp64 run upstream's forward.

Upstream materializes `[T, N·H]` fp32 temporaries for the normalize, the projection and the collapse of the `[T, N, H]` streams, and then runs the Sinkhorn loop as 39 divisions on `[T, N, N]`. Here, each step that reads the streams is one launch, and the Sinkhorn projection is one more. No temporary of the streams' size exists: the graph holds the inputs, the projection's output and per-token normalizer, the final matrix and one scale per Sinkhorn step.

| Step | Kernel | Backward |
|---|---|---|
| Normalize + project | `project_streams` | `dx = r·dw@fn − x·r²·(dw·w)/(N·H)` for `r = 1/rms(x)`; `dfn` in a second launch only when `fn` trains |
| Sinkhorn | `sinkhorn_knopp` | for `y = x/s`: `dx = (dy − sum(dy·y))/s` and `x = y·s`, from the final matrix and the saved scales |
| Collapse | `collapse_streams` | `dx = pre·dy`, `dpre = sum(x·dy)` |
| Mix | `mix_streams` | each input's own closed form |

The decoder layer's own forward is replaced for the mix, which upstream writes inline. Everything between the kernels (the sigmoids, the softmax, the `post`/`comb` casts to the streams' dtype) is upstream's line by line under autograd.

## Numbers

These calls ran on one B300 in bf16 at `hc_mult` 4, `H` 4096, 20 Sinkhorn iterations and 8192 tokens per call, with frozen hyper-connection weights as under LoRA (`tests/gpu/profiling/benchmark_hyper_connection.py`):

- **Weights** (every step before the mix): 2.26 ms forward and 4.58 ms backward upstream, 0.28 ms and 1.07 ms here; peak 3.31 GiB, 0.56 GiB here. A trained `fn` takes the backward to 1.55 ms against 4.89 ms.
- **Mix:** 1.83 ms forward and 2.71 ms backward upstream, 0.10 ms and 0.48 ms here; peak 1.00 GiB, 0.56 GiB here.
- **Launches:** a hyper-connection and its mix take 143 forward and 306 backward upstream, 16 and 14 here.

Each kernel has a fixed launch cost and a per-token cost, so doubling the tokens costs less than double the time. At 16384 tokens, the weights take 0.44 ms and 1.29 ms, and the mix takes 0.20 ms and 0.81 ms. The first use compiles for about 2 s on a cold `TRITON_CACHE_DIR`, outside any DeepEP dispatch-to-combine window, so no warm-up runs ahead of it.

In a whole step, the weights take 1.31 s against 7.17 s (5.5×) and the mix 0.44 s against 3.39 s (7.7×). The step is GLM-5.3-Flash's LoRA at `ep8` with 8,192 tokens, timed per part ([GLM-5 Next → Throughput](../models/glm5-next.md#throughput)). No DeepSeek-V4 release has run on these kernels, so there is no rate for that family. GPU tests on tiny DeepSeek-V4 and GLM-5 Next models check the kernels against upstream's forwards through reentrant recompute, frozen weights, LoRA, FSDP2 and pipeline stages.

The tile is tuned for bf16 streams, which is what a production run uses. On fp32 streams, the weights forward takes 1.48 ms against upstream's 1.78 ms, and the rest of the gain holds.

## Numerics

Every output and gradient matches upstream's autograd within the rounding of both against an fp64 reference (`tests/gpu/kernels/test_hyper_connection_kernels.py`). At bf16 the kernels compute in fp32 and round once at the store, where upstream rounds the product and the sum separately. Under the bf16 autocast of a LoRA or `fp32_non_ep_params` run the projection stays fp32, where upstream's `F.linear` rounds it to bf16.

## Flash-Next gated residual

The hyper-connection of Qwen3.8-Flash-Next and Qwen4-35B-A3B (`Qwen4ExpTextGatedResidual` and `Qwen4MoeTextGatedResidual`, two per decoder layer) is a different block. It has no Sinkhorn matrix, no projection and no collapse, and it norms each of the four streams on its own. It weights the normed streams with a low-rank gate (`down`, `silu(·/N)`, `up` and a sigmoid in turn) and takes their mean over streams as the block input. It also returns injection gates `2·sigmoid(inject(normed)/N)`, and the block's output re-enters every stream as `x + out·gate`. Only that injection is the mHC mix, at `comb = I`.

It runs on four small Triton kernels, with cuBLAS and autograd doing every linear (`halo/kernels/gated_residual.py`, `inject_streams` in `halo/kernels/hyper_connection.py`, patched over upstream's forward by `halo/models/families/qwen4_exp/gated_residual.py`). `HALO_GATED_RESIDUAL_KERNELS` is on by default, and setting it to `0` restores upstream's forward. `HALO_HC_KERNELS` only applies to GLM-5 Next and DeepSeek-V4.

| Step | Kernel | Backward |
|---|---|---|
| Per-stream norm | `grouped_rms_norm` | `dx = r·dy·(1+w) − x·r³·mean(dy·(1+w)·x)` from the saved `r`; `dw` in fp32 row chunks only when the norm weight trains |
| Gate and mix | `gate_mix` | recomputes `up` from `down`, so the graph holds `normed` and `down`; `dup` and the direct `dnormed` in one launch, `ddown` and `dw_up` as matmuls |
| Injection | `inject_streams` | `dres = dy`, `dblock = sum(dy·gate)`, `dgate = sum(dy·block)` |

Autograd sums the three gradients of `normed` (from the mix, the down projection and the injection logits). Each kernel handles one row per program and uses no atomics, so a run repeats bit for bit and `full_determinism` needs no fallback. The hidden size is a runtime argument, so one compile per stream dtype and count serves every pack length. `finalize_loaded_model` compiles them at load for the weights' dtype, on each rank with no collective.

Modules the kernels can't serve run upstream's saved forward and log the reason once on rank 0. Non-CUDA or empty inputs fall back silently. The logged cases are:

- a stream dtype other than bf16, fp16 or fp32, or other than the active autocast's
- mix weights in another dtype than the streams, as in `fp32_non_ep_params` runs
- a bias or a subclassed `nn.Linear`
- a forward or backward hook on the norm or a projection
- a parameter that is not a plain tensor
- a norm group other than the hidden size

If the block output, gates or streams have different dtypes, the injection falls back to the eager sum and logs once. Frozen and trained weights both use the kernels. A stream count that is not a power of two is padded.

Because the layer is local, EP, ETP, FSDP2 (the layer's pre-forward hook hands it plain parameters), pipeline stages, LoRA, and reentrant and non-reentrant checkpointing run it the way they run upstream's. TP and CP stay refused for the family. With the knob on, a layer without PLE also takes Halo's per-document layer body, so its injection runs on the kernel. A cached call keeps upstream's layer.

`inject_streams` is `mix_streams` at an identity `comb`, with different rounding: it rounds the product and the sum to the streams' dtype separately, as upstream does, so it has its own kernels. A GPU test pins the two together in fp32. The forward matches upstream's bit for bit apart from the reduction order of the norm and the mix. Tests hold every output and gradient to the larger of a dtype floor and 1.5× upstream's own error against fp64 (`tests/gpu/kernels/test_gated_residual_kernels.py`).

## Flash-Next gated residual numbers

These runs compare upstream's forward with the kernels on one B300 in bf16, at `hidden_size` 2560, four streams, `hc_lowrank` 320 and 8192 tokens. Each call is one gated residual plus its injection (`tests/gpu/profiling/benchmark_gated_residual.py`):

- **Frozen weights:** 1.56 ms forward and 3.21 ms backward upstream, 0.50 ms and 1.12 ms here; the graph one call holds 685 MiB against 205 MiB, its peak 1920 MiB against 865 MiB.
- **Trained weights:** The backward takes 3.61 ms upstream and 2.21 ms here, and the graph holds 1010 MiB against 205 MiB. The norm weight's gradient and the two matmuls for the mix weights' gradients account for the difference from the frozen backward.
- **16384 tokens:** 3.00 ms and 6.00 ms upstream, 0.92 ms and 1.77 ms here (frozen); trained backward 6.67 ms against 3.84 ms.

The release runs 96 of these per step, two on each of 48 layers. On the frozen numbers the kernels take about 0.3 s off an 8192-token step, computed as (4.77 − 1.62) ms × 96.

On the release checkpoint the gated residual kernels alone take the LoRA step from 28.95 s to 23.66 s (1.22×) and the peak from 98.71 to 96.52 GB, at 16k packed tokens and on the same loss trajectory ([Flash-Next kernel defaults](../models/qwen4_exp.md#kernel-defaults)).
