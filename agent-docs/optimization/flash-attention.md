# Flash Attention & Attention Backends

`load_distributed_model` (`halo/model_loading/parallel/loader.py`) picks the backend for each GPU and model: `flash_attention_4` on Blackwell, `flash_attention_3` on Hopper, `flash_attention_2` on Ampere and Ada, and `sdpa` on an older GPU, where no FlashAttention build runs. Pass `attn_implementation` only to override it. The detection line names only that GPU default, and the model-level checks below may change it. The run's start log names the backend the policy was built with (`Attention:`).

The detector's last resort is FA2, which it does not probe for, because every shipped image carries it. A host without FA2 raises at model build. The route from FA4 to FA2 for a model FA4 cannot train ([below](#model-specific-handling)) does probe for FA2, and on a host without it refuses the load with an error that names `flex_attention` and `eager`. Context Parallelism requires flash-attn and raises `ImportError` when it is missing.

[GPU Training Theory → Attention](../reference/gpu-training-theory.md#attention) explains why tiling attention is the standard fix for the operation with the largest memory footprint when rows are long.

## Supported backends

| Backend | GPU | CP | GptOss |
|---------|-----|----|--------|
| `flash_attention_4` | Blackwell SM100+ (CuTe DSL) | Yes | Yes — every sink policy (neutralized, live-frozen via `learnable_sink`, trainable via the sink-gradient rescale) |
| `flash_attention_2` | Ampere+ | Yes | Yes (sinks reset; live sinks rejected) |
| `flash_attention_3` | Hopper SM90 only | Yes | Yes (sinks neutralized; live sinks need an `s_aux` build, trainable sinks rejected) |
| `flex_attention` | torch ≥2.5 | No (auto-switched to the arch's flash kernel: FA4 / FA3 / FA2, [below](#model-specific-handling)) | Yes (LSE renorm; FSDP2 NaN fix auto-applied) |
| `sdpa` | all | No | Yes when sinks are reset, because the dropped sink column is `exp(dtype.min)=0` and the loader flips `_supports_sdpa`. Rejected when sinks are kept live. |
| `eager` | all | No | Yes |

An A100 (SM80) runs FA2, flex and SDPA. An H100 or H200 (SM90) also runs FA3, and does not run FA4. A B200 (SM100) or B300 (SM103) runs FA2, FA4, flex and SDPA, and does not run FA3.

The CP column shows what `reject_unsupported_ulysses_model` (`halo/distributed/context_parallel/model_rules.py`) accepts as a config label. The kernel that runs can be different, because CP's attention call goes through `_flash_attn_func` (`halo/distributed/context_parallel/ulysses_attention.py`), which ignores that label and probes in a fixed order. It tries the architecture's `preferred_flash_impl` (`halo/models/attention/selection.py`) first, FA3 on Hopper (SM90) and FA4 on Blackwell (SM100+), and then FA2.

Both architecture probes come before FA2, because every image ships FA2 and an FA2 probe placed first would resolve on every device, leaving the architecture's own kernel unreachable.

The only exception to this order is per model. `_flash_attn_func` takes an `allow_fa4` flag, which each wrapper resolves from `supports_fa4_backward`, so GLM-4.7-Flash runs FA2 on Blackwell under CP in every run, and dense Qwen3.5/3.6 under [hybrid CP](../parallelism/context-parallelism.md#dense-hybrid-sft) runs FA2 in a deterministic run ([Model-specific handling](#model-specific-handling)). Because the probe overrides the configured label, that flag is the only protection there. The MoE GatedDeltaNet families take no CP. The automatic detection and the loader's CP label both read `preferred_flash_impl`, so CP and the config-level choice agree on every device.

The probe order affects speed because CP calls the non-varlen forward, the path FA2 serves worst on both architectures.

On B300 (Halo 1.1.0 or earlier), CP on FA4 is 1.2–3× FA2 at ≥32k tokens with equal peak memory. The advantage grows with sequence length, from +19% at 32k to +63% at 128k on gpt-oss-20b `ep8 × cp8`, and it is +197% at 128k on dense Qwen3-4B `ep1 × cp8`. FA2 is faster only below about 16k, where per-call overhead dominates.

## Automatic detection

`_detect_attention_impl` (`halo/models/attention/selection.py`) takes `preferred_flash_impl`, which reads only the compute-capability major:

1. `major >= 10` (Blackwell SM100/SM103): `flash_attention_4` if `flash_attn.cute` imports, else `flash_attention_2`. A build that is present but unusable warns before degrading.
2. `major == 9` (Hopper): `flash_attention_3` if `flash_attn_interface` (else `flash_attn_3`) provides the varlen kernel, else `flash_attention_2`.
3. `major == 8` (Ampere, Ada), or any exception: `flash_attention_2`.
4. `major < 8`: `sdpa` (`supports_flash_attention`), since FA2 raises on these GPUs in its first forward. The fallback chain of a softcapped or sink-carrying model skips FA2 there too and continues to `flex_attention`. A pinned `flash_attention_2` stays pinned and fails there with FA2's own message.

The detection above, the sink probe and the FA4 warm-up resolve kernels through `flash_kernel(attn_impl, varlen=...)`, which keeps one module table in transformers' dispatch order, FA3 through `flash_attn_interface` first, and imports FA4 only after `ensure_fa4_kernel_cache_env`. A build that lacks the entry point counts as absent. Context parallelism also resolves its kernel through `flash_kernel`, trying `preferred_flash_impl` under its FA4 flag and then FA2 ([above](#supported-backends)). The trainable-sink rescale imports `flash_attn.cute` directly.

`major >= 10` also matches consumer Blackwell (compute capability 12.x, RTX 50-series), which is not a supported target.
`flash_attn.cute`'s SM100 kernels do not run there, and the images are built for B200/B300 and H100/H200.

A flash label runs only the build the image installs. transformers replaces a label whose package does not import (every
label on a CPU host, `flash_attention_3` on Blackwell) with a kernel-hub build that the `kernels` package downloads and
runs at model build. `ensure_local_flash_builds`, which runs when `selection.py` is imported, maps each label to itself,
so any build in the process raises and names the missing package. `resolve_attn_implementation` also refuses an
`org/repo` kernel-hub label before the build.

`resolve_attn_implementation` then applies the model-level overrides below, plus one that depends on precision. Flash
kernels only work in half precision, so in fp32 any `flash_attention*` is redirected to `flex_attention` if the model
has sinks or an attention softcap, and to `sdpa` otherwise. Context Parallelism raises in fp32, since CP runs attention
through FlashAttention unconditionally.

The Blackwell image ships both FA2 (top-level `flash_attn`, inherited from the base image) and FA4
(`flash-attn-4` 4.0.0b37, the `flash_attn.cute` submodule) under one namespace. FA4 is the production
default, and the profiling benchmarks leave `--attn_implementation` unset, so they also run FA4 on
Blackwell. transformers dispatches `flash_attention_4` natively through `flash_attn.cute` (causal,
sliding-window, sinks via `s_aux`, softcap, varlen). FA4 serves a softcap on the dense call only. Its varlen
kernels are not validated with one, so the varlen entry point refuses a softcapped call (Gemma 2 27B,
below). 4.0.0b37 is a beta, so validate accuracy-sensitive runs. The Hopper image ships FA2 and FA3.

## FA4 vs FA2 vs SDPA on Blackwell

The tables in this section and the [backend benchmark](#backend-benchmark) are from Halo 1.1.0 or earlier, before FA4 4.0.0b37. The 4.0.0b37 figures quoted under [Model-specific handling](#model-specific-handling) are from 1.2.0.

FA2 is an SM80-style kernel that is not tuned for Blackwell. FA4 is the Blackwell-native CuTe DSL kernel, and the isolated attention kernel runs 3.6–3.9× faster on it than on FA2. In a microbenchmark at B2×S8192×H32×D128, the forward goes from 2.71 to 0.70 ms (3.9×) and forward plus backward from 10.9 to 3.0 ms (3.6×). Both kernels match an fp32 SDPA reference to about 2e-3, the bf16 floor, across MHA/GQA and head_dim 64/128.

The gain for the whole step depends on attention's share of it, which grows with sequence length, as attention is O(seq²) and the rest is about O(seq). This table shows tok/s/GPU for Qwen3-4B-Instruct-2507 at batch 1 with GC and Liger on, the mean of two runs on the Blackwell image. Every cell ran on the same B300. Runs repeat within 1.1%, except flex at 4,096 (7.9%):

| SeqLen | FA4 | FA2 | SDPA | flex | FA4/FA2 |
|--------|-----|-----|------|------|---------|
| 4,096 | 23,614 | 19,920 | 25,733 | 20,147 | 1.19× |
| 16,384 | 23,139 | 12,282 | 23,112 | 16,167 | 1.88× |
| 32,768 | 17,504 | 7,497 | 17,047 | 10,607 | 2.33× |

At 4k and batch 1, attention is a small share of the step, so FA4 is close to FA2 (1.19×). The gap grows with length, reaching 2.3× at 32k. SDPA runs a Blackwell-tuned cuDNN kernel here, which leads FA4 by 9% at 4k and is within 3% of it from 16k on, so it is a fine fallback for plain dense models. flex trails FA4 and SDPA at every length. It ties FA2 at 4k (within its own 7.9% run spread) and is faster from 16k on.

On a sparse MoE, most of the step is expert work and waiting for the busiest rank, so the faster kernel only adds 17% end-to-end. gpt-oss-20b at `ep8` runs 12,382 tok/s/GPU on FA4 and 10,627 on FA2 (1.17×), each a median of 2 runs on 8× B300 (Blackwell image) with 16,384-token rows, batch 1 and GC on. The FA4 number is the 16,384-token row of the `ep8` sequence sweep in [Throughput Benchmarks](throughput-benchmarks.md). FA4 is the production default for gpt-oss SFT. SDPA also dispatches once sinks are reset, but it lacks FA4's native handling of sinks, sliding windows and softcaps.

The EP and long-context throughput tables are in [Throughput Benchmarks](throughput-benchmarks.md), and their runs use the FA4 default.

## Model-specific handling

`load_distributed_model` applies these automatically.

**Nemotron-H** uses FA4 on both towers on Blackwell, FA3 on Hopper (where the text-only Lightning has run), and FA2 where neither imports. The text tower calls 32 query heads over 2 KV heads at head_dim 128, causal, through the varlen kernel across packed documents and padded rows. The Radio vision tower calls 16 heads at head_dim 80, non-causal, through the varlen kernel across the images of a batch. The warm-up compiles both towers' calls, as it does for any non-causal tower on FA4. At 8,192 text tokens a call costs 2.2 ms on FA4 and 6.3 ms on FA2, and at 13,322 vision tokens a block under checkpointing costs 7.3 ms and 18.8 ms. `kernels/test_nemotron_attention_kernels.py` checks both calls against eager through the real modules.

**Muse Glimmer** uses FA4 on Blackwell, FA3 on Hopper and FA2 where neither imports. It has 32 query heads over 2 KV heads at head_dim 128, causal, with a 2,048-token window on three of every four layers. The weightless q/k norm and the query scale run before the kernel. On a B300, `kernels/test_fa4_gqa_ratio.py --heads 32 --kv-heads 2` checks FA4 at this head geometry against fp64 with no window, and `data/test_family_packing_isolation.py --family muse_glimmer` passes on FA4 and FA2. On the 52 layers of one release row, FA4's dq, dk and dv are as close to fp64 as FA2's, with or without the window. The gradient of a single row is unstable in bf16 on every backend, including exact attention ([Muse Glimmer → Known limits](../models/muse-glimmer.md#known-limits)).

**GptOss** (attention sinks):

1. Disables transformers' auto-fallback to `vllm-flash-attn3`. transformers reroutes GptOss FA2 and FA3 requests to `kernels-community/vllm-flash-attn3`, SM90-only binaries fetched from the Hub through the `kernels` package. `ensure_gpt_oss_local_flash` runs once when `halo/models/attention/gpt_oss_sinks.py` is imported, which every Halo load path does first. This keeps every GptOss build in the process on the local flash build, including a reward-model scorer's or a sentence-transformers backbone's.
2. Applies the run's sink policy (`halo/models/attention/gpt_oss_sinks.py`). [GPT-OSS → Attention sinks](../models/gpt-oss.md#attention-sinks) describes the policies (neutralized, live and frozen, trainable) and what each refuses.
3. Runs variable-length RL (async GRPO) on FA4 through a per-row dense forward (`_dense_last_hidden_state`), so RoPE positions are exact and every rank does the same number of collectives (`rows_forward_densely`).

    The dense kernel is seqlen-invariant, so the path forwards each row on its own, trimmed to its real contiguous span, with `attention_mask=None`. The RoPE positions are then `[0, len)`, and the log-probs are bit-identical to the unpadded forward. The trim is mandatory on FA4 and for the [row-position families](../training-methods/grpo/offline.md#row-positions). `rows_forward_densely` also trims on any attention path at `per_device_train_batch_size: 1`, but only because it is cheaper there ([Chunked log-probs](../training-methods/async-grpo/performance.md#chunked-log-probs)).

    The per-rank forward counts are all-reduced to the maximum, and ranks with fewer rows add tied dummy forwards up to that maximum. Every row, including the padding, stays connected to the loss, so all ranks issue the same sequence of collectives in the forward and the backward. A disconnected row would let autograd prune its backbone backward, desyncing the FSDP/EP gradient collectives across ranks.

For a sinks model `select_supported_attn_implementation` tries the requested backend first, then `flash_attention_4` when the sinks are live, `flash_attention_3` on Hopper where its build imports, `flash_attention_2`, `flex_attention`, SDPA only when the sinks are reset, and `eager`. Under live sinks every candidate that drops the sinks is filtered out.

For SFT with sinks reset, an explicit `attn_implementation='sdpa'` is kept, since the dropped sink column is `exp(dtype.min)=0`. `install_sdpa_for_reset_sinks` flips `_supports_sdpa` for this case.

With live sinks, `select_supported_attn_implementation` admits only the sink-carrying implementations: FA4 (`learnable_sink`), FA3 with `s_aux` (Hopper), `flex_attention` and `eager`. It raises on `flash_attention_2` and `sdpa` ([why](../models/gpt-oss.md#attention-sinks)). The Docker Hopper FA3 build has no `s_aux`, so live-sinks runs on Hopper use `flex_attention` or `eager`.

`_attn_impl_handles_sinks` reads the capability from the signature of the kernel in the module transformers dispatches to (`flash_attn_interface` first, then `flash_attn_3`, for FA3), so a flash-attn upgrade that adds sink support is picked up automatically.

The probe reads the varlen entry point, the default in `flash_kernel`. transformers builds its per-argument capability map from `_flash_varlen_fn` alone and applies it to the dense call as well, so it would never forward an argument that only the dense signature accepts, such as a sink.

The resolver takes the run's `SinksPolicy` and records its reset verdict on the config instance. The nested EP, CP and lazy-loader re-validations pass no policy and read that record, so they enforce the same matrix. A from-scratch build has no pretrained sinks to neutralize, so it resolves as live sinks.

**Gemma4** runs its full-attention layers at `global_head_dim=512`, and FA2, FA3, FA4 and cuDNN SDPA all reject a head_dim above 256. FA2 stops at 256, cuDNN stops at 128 on cu13, and FA4's SM100 kernel overflows tensor memory and asserts in `flash_fwd_sm100`. Math SDPA is not an option either, since it materializes `[B, heads, S, S]`, which is 64 GB per layer at 32k and runs out of memory.

The loader therefore redirects any FlashAttention implementation, auto-detected or caller-supplied, to SDPA for any model whose widest head exceeds 256 (`has_head_dim_beyond_flash`, off the per-layer `head_dim`). On SDPA, `patch_sdpa_for_wide_heads` forces the mem-efficient kernel, the only backend that supports head_dim=512, and sets `transformers.integrations.sdpa_attention.use_gqa_in_sdpa → False` for manual KV repeat. On that path alone (`HALO_FLEX_SLIDING=0`), Gemma4 32k `ep8` peaks at about 155 GB per rank (Halo 1.1.0 or earlier). On CUDA the model itself is built with `sdpa_flex_sliding`, which moves the sliding and short-context global layers off that kernel ([Gemma 4](../models/gemma4.md)).

**A tower that refuses the run's label**: transformers passes a string label to every sub-model and fails the build if any of them refuses it. `Gemma4AudioModel`, the audio tower of Gemma 4 E2B and E4B, only accepts eager. Where a tower's class refuses the run's label, each build (`from_pretrained_verified` and the meta shells) therefore passes a per-sub-config label instead (`resolve_build_attn_implementation`). The refusing tower is left unpinned and builds on its class default, eager for the audio tower, while the text and vision towers take the run's label, including `sdpa_flex_sliding`. A pinned `flex_attention` on LFM2-VL builds its SigLIP2 tower on SDPA the same way. The text sub-model always takes the run's label, so a decoder that refuses it still fails the build. A resolved flash label never meets a refusing tower, because `declares_flash_attention` moves the whole model off flash first (LFM2-VL, below).

**Qwen3.5 / Qwen3.6 / Qwen3-Next** train on FA4's head_dim-256 path in every script. For a 256-wide query/key head, that path is FA4's general SM100 forward kernel and its dedicated head_dim-256 backward. `uses_fa4_dedicated_head_dim` detects that width, and also counts MLA's `qk_nope_head_dim + qk_rope_head_dim`. transformers' flash path pads a narrower value head up to it. Qwen3.5's partial-rotary `torch.cat` hands this path q/k strided, which it reads as they are (below).

The dedicated backward's deterministic mode is not validated here. It is requested with `FLASH_ATTENTION_DETERMINISTIC=1`, which `full_determinism` sets as the config is parsed, before SFT's row plan and the model load. On a head_dim-256 model that FA4 otherwise trains (`supports_fa4_backward`), such a run falls back from FA4 to SDPA. Under Context Parallelism it falls back to FA2, which is the kernel the Ulysses path then runs, and it also falls back to FA2 on SFT rows that hold several documents (below).

SFT rows that hold several documents (`packing`, `padding_free`) load FA2 where FA4 gains little on them or would leave them to SDPA (`default_training_rows_attn_implementation` in `halo/entrypoints/model_setup.py`). The first case is the GatedDeltaNet families, when `attn_implementation` is unset and the GPU's pick is FA4, deterministic run or not (keyed on `uses_fa4_dedicated_head_dim`). FA4 runs their packed rows only 2.9% faster at 16k and 4.6% faster at 32k, below the 5% gain needed to change the default. These figures come from Qwen3.5-35B-A3B `ep8` packed SFT on B300 with FA4 4.0.0b37. Outside `full_determinism` a pinned FA4 keeps such rows, and the request logs the reason and names that pin.

The second case is `full_determinism`, on every model the run demotes off FA4 (`is_fa4_demoted_by_determinism`), including a pinned `attn_implementation: flash_attention_4`. SDPA runs such a row as one dense `[L, L]` mask with K/V repeated per query head, while FA2 consumes the `cu_seq_lens` the collator already emits. A one-step packed Qwen3.5-35B-A3B `ep8` run took 367 s on SDPA and 162 s on FA2. Without `full_determinism`, unpacked rows keep FA4, which runs at 1.18× FA2 at 16k and 1.33× at 32k on the same model and FA4 release (one round). Padded rows of one document keep a deterministic run's SDPA.

FA4's head_dim-256 path takes strided q/k/v as they are (Dao-AILab/flash-attention#2670), and several layouts hand it strided inputs. Qwen3.5's partial-rotary `torch.cat` leaves q/k head-major before the flash transpose, and on every family a forward with the KV cache on leaves k/v head-major. MLA hands FA4 a value sliced off a fused K/V tensor. The Ulysses all-to-all at batch 1 hands it q, k and v each sliced off the one buffer it receives, with their summed width as the token stride. `tests/gpu/kernels/test_fa4_hd256_strided_inputs.py` holds the path's output and gradients to FA2's error against fp64 on those layouts, and `test_fa4_hd256_family_parity.py` does so per head_dim-256 family. The dedicated head_dim-256 backward asserts against softcap and sliding-window attention, so the resolver keeps Gemma 2 and Gemma 3 at head_dim 256 off it. GLM-4.7-Flash is also kept off it (next paragraphs).

**Gemma 2 / Gemma 3 at head_dim 256 (Gemma 2 2B/9B, Gemma 3 1B)** fall back from FA4 to FA2 automatically (`fa4_dedicated_kernel_refusal`). This check runs before the deterministic-backward fallback, so a `full_determinism` run lands on FA2 too. FA4 trains a 256-wide query/key head only through its dedicated SM100 2-CTA backward kernel, which asserts on a softcap (Gemma 2's `attn_logit_softcapping`) and on a window (Gemma 3's sliding layers, once a row is longer than the window). The check reads the query/key width (`uses_fa4_dedicated_head_dim`, including MLA's `qk_nope_head_dim + qk_rope_head_dim`), the softcap and the declared `layer_types`, not the family. Gemma 2 27B, at head_dim 128, keeps FA4, whose general kernel handles both. A head_dim-256 model with neither also keeps FA4.

**Gemma 3 4B, 12B and 27B** are multimodal `Gemma3ForConditionalGeneration` (`model_type: gemma3`). transformers 5.26 declares their classes without flash support, because a flash kernel would drop their bidirectional mask over image tokens, so every row on every GPU resolves to SDPA and a pinned flash label falls back to it with a warning. On CUDA the model is built with [`sdpa_flex_sliding`](#sliding-window-and-wide-head-layers-on-sdpa). `padding_free` is refused, as it requires a varlen kernel, while `packing` is allowed. `text_only_model` is refused for `gemma3`, because transformers' CausalLM mapping names the multimodal class itself. Only the text-only `Gemma3ForCausalLM` checkpoints, such as the 1B, take the flash path of the paragraph above.

**GLM-4.7-Flash (GLM-4 MoE Lite)** is kept on FA2 on Blackwell as a precaution, in every run, including a pinned `flash_attention_4`, a deterministic run and Context Parallelism. Its multi-head latent attention has a 192 + 64 = 256-wide query/key head and a 256-wide value. `fa4_dedicated_kernel_refusal` keys the rule on a `kv_lora_rank` latent at that width (`has_latent_attention`), whatever the family. The precaution is based on a training result on FA4 4.0.0b16, not on a kernel defect. On FA4's dedicated kernel (contiguous q/k/v), a run's step-2 gradient norm measured about 4x FA2's, a heavy tail in about 20 tokens of one document, even though the kernel matched FA2 on that run's own tensors. No run measures the shipped 4.0.0b37 on this model, so the demotion stays. Latent attention at other widths (Mistral4's 128-wide query/key) keeps FA4's general kernel.

**Gemma 2 27B (head_dim 128) on varlen rows**: A softcap keeps the model off FA4's varlen kernels, which are not validated with one (`fa4_varlen_refusal`). Every training batch but one unpadded row reaches those kernels. Packed and padding-free rows hold several documents, and transformers unpads any batch holding a padding token, so more than one row per batch reaches them too (`rows_reach_varlen_kernel` in `halo/data/collators/collator_rules.py`). The resolver does not see the rows, so the scripts decide before the load. When the YAML pins nothing, SFT, self-distillation and the embedding backbone the parallel loader loads request FA2 for a softcapped model on such rows (`default_training_rows_attn_implementation`). A pre-processed corpus is judged as it was baked, and an fp32 run takes `flex_attention` instead. The padded scripts request FA2 as well (Padded workloads, below).

To keep FA4's dense kernel, which takes the softcap, you need one unpadded row per batch (`per_device_train_batch_size: 1` and no packing). `TrainingArguments` defaults that batch size to 8. The SFT collators give a softcapped model's one-document rows no varlen set on FA4 ([One-document batches](../data/collators.md#one-document-batches)). Evaluation batches count the same way, so a run that evaluates (`eval_strategy` other than `no`) at `per_device_eval_batch_size` above 1, which `TrainingArguments` defaults to 8, takes FA2 too. A reference takes the policy's request, so it runs FA2 if the policy was moved there. A softcapped teacher moves the padded scripts' shared request as a softcapped student does.

A pinned FA4 that the load would keep on such rows is refused before any weight loads, with an error that gives the remedy (`reject_fa4_varlen_training`). This applies to SFT, self-distillation (the policy and a separate reference), teacher distillation (the student and the teacher) and the embedding parallel-loader path. Any other softcapped call that reaches FA4's varlen entry point, such as a pinned FA4 on the other padded scripts, raises there in the forward, before the kernel launches. `apply_family_patches` installs that check (`install_fa4_varlen_softcap_refusal`) on every FA4 load of a softcapped model.

**Attention logit softcapping (Gemma 2)**: SDPA is refused for any config that sets `attn_logit_softcapping`, requested or defaulted, because transformers' SDPA path never reads the softcap and would silently train a different model. The validator then falls back to FA3 on Hopper, then FA2, then `flex_attention` (which applies the softcap as a score modifier), and finally `eager`. In fp32 it skips both flash kernels. FA3 comes first on Hopper because it is the architecture's own kernel. A requested FA3 carries the softcap and stays.

**Ling 2.0 and Ring (`bailing_moe`, `bailing_moe_linear`)** run remote code built on transformers v4's Llama flash template. That template's table, its support flag (`_supports_flash_attn_2`, which v5 ignores) and its kernel call only know `flash_attention_2`. `patch_remote_llama_flash_template` (`halo/models/attention/remote_flash_attention.py`) runs on every remote modeling module the remote-class funnel loads, and makes the auto-selected FA4/FA3 build and run varlen over packed documents. The file's own SDPA and eager masks ignore `position_ids`, so packing is refused there ([Bailing → Attention and packing](../models/bailing.md#attention-and-packing)).

**Ling 3.0 (`bailing_hybrid`)**: The model file has the v4 support flag but no flash attention class, so every flash label is refused at model build, as is an unset one outside the padded scripts' default (below). Set `attn_implementation: sdpa`. Its MLA mask ignores `position_ids`, as Ling 2.0's SDPA path does, so packing is refused and Ling 3.0 trains on padded batches.

**DeepSeek-V4 (`deepseek_v4`)** is eager-only. Its `head_dim=512` exceeds the 256 limit of every FlashAttention kernel, SDPA drops the learnable sink column, and the CSA/HCA compressors concatenate KV entries after the mask is built, with no BlockMask resize. transformers therefore marks all non-eager backends unsupported. `resolve_attn_implementation` forces `attn_implementation="eager"` for any requested backend (the family spec's `eager_only_attention`). There is no varlen path under eager, so the collator factory rejects `padding_free` ([Padding-Free Collator](padding-free-collator.md)). [DeepSeek-V4](../models/deepseek-v4.md) has the rest.

**Qwen3.8-Flash-Next (`qwen4_exp`) and Qwen4-35B-A3B (`qwen4_moe`)**: Neither class set declares flash or flex support, so the load uses SDPA. Their sparse (QSA) layers use Halo's [block-sparse kernel](#block-sparse-attention-qwen38-flash-next) under `HALO_QSA_KERNEL=auto` where it can run. Elsewhere, and always under `full_determinism`, they use the tiled path, which is masked SDPA per 128-query tile with memory linear in the row ([Qwen3.8-Flash-Next](../models/qwen4_exp.md#attention-and-rows)).

**PaliGemma / PaliGemma 2 (prefix LM)**: The image and prompt tokens attend bidirectionally and the trained tokens causally, through a mask transformers builds from `token_type_ids` (0 for the prefix, 1 for the suffix). transformers also sets `use_bidirectional_attention` on the text config whenever a checkpoint leaves it unset, as every published one does, so each decoder attention module is built non-causal and attends to every token wherever no mask is materialized. No flash kernel reads `token_type_ids`, so the resolver never selects one for this family, auto-detected or pinned (`has_prefix_lm_attention` in `declares_flash_attention`). PaliGemma uses SDPA, and PaliGemma 2, whose softcap rules SDPA out, uses `flex_attention`. A pinned flex or eager is kept.

The VLM collators write the `token_type_ids` that put each row's trained tokens in the causal suffix ([SFT → Vision-language models](../training-methods/sft.md#vision-language-models)). Every training load also makes the decoder causal where no mask overrides it (`apply_prefix_lm_causal_decoder`), so a batch without them scores causally.

**GPT-Neo and Bark**: Their modeling files list only one flash class, FA2's, so `resolve_attn_implementation` refuses any other flash label, including unset, and names `flash_attention_2`. GPT-J and Falcon run the attention interface on transformers 5.26.

**`attention_dropout`**, or `attn_pdrop` where the config names it that way (GPT-2 at 0.1 by default, GPT-J): transformers passes only FA2 its `dropout_p`, so FA3 and FA4 would train without the dropout and a config with a non-zero value is refused on them. A GPT-2 run at its default needs `attn_implementation: flash_attention_2` or `sdpa`, or `model_init_kwargs: {attn_pdrop: 0}`. The parser refuses `attn_pdrop` as a top-level field.

**Live sinks** are read off the built model, under any family, and `verify_live_sinks_carried` refuses a backend that drops them (Granite SWA on FA2 or FA3).

**Padded workloads**: The scripts that forward right-padded batches (DPO, SMPO, KTO, teacher distillation, reward modeling, classification and the offline, online and environmental GRPO scripts) share one default for an unset `attn_implementation` (`default_padded_attn_implementation`), and a pinned value wins. On Blackwell they do not request anything and take the loader's own pick, which is FA4 unless one of the demotions above applies. At head_dim 256 that gives FA4 for Qwen3.5/3.6, Qwen3-Next and Gemma 1, and FA2 for Gemma 2, Gemma 3 1B and GLM-4.7-Flash. PaliGemma and the multimodal Gemma 3 sizes never use flash (above).

Under this default, a remote-code checkpoint keeps SDPA on Blackwell, since its class is not visible to the validator (Bailing's class refuses every flash label at build). A softcapped checkpoint, either the policy's or a teacher's, at any width, also moves the request off the loader's pick, because its padded batches would reach FA4's varlen kernels. A softcapped policy requests FA2, which trains the softcap, or SDPA where no FA2 build imports. A softcapped teacher beside a policy without a softcap leaves the request at SDPA, which the teacher's softcap turns into FA2 at its load. Every other GPU requests SDPA, which a softcap turns into FA3 on Hopper.

Teacher distillation decides one request on both the student's and the teacher's checkpoint, and the DPO/KTO and GRPO references take the policy's request.

Under `packed_microbatch_tokens`, when the YAML pins nothing, the online and environmental GRPO scripts plan their rows as packed ones instead (`plan_row_attention`, `packing=True`, evaluation batch 1). They take FA2 for GatedDeltaNet decoders on Blackwell and for models that `full_determinism` demotes off FA4, FA3 on Hopper, and the loader's pick otherwise. With `reset_sinks: false` they keep the loader's pick, because FA2 does not carry sinks. A resolved backend that does not keep documents apart (anything but varlen flash and Inkling 2's `inkling2_relative_flex`) is refused at construction ([Packed micro-batches](../training-methods/async-grpo/performance.md#packed-micro-batches)).

Every padded script takes the default only under `reset_sinks: true`. With live gpt-oss sinks (`reset_sinks: false`) the default is not applied and the model config passes through unchanged, since SDPA drops the sink column and would otherwise be rejected. Offline GRPO and SMPO also skip the default under CP, leaving an unset label to the loader's FlashAttention selection, which Ulysses requires. SFT keeps the auto-selected FA4, or FA2 for GLM-4.7-Flash, for a softcapped model and on the head_dim-256 GatedDeltaNet families' multi-document rows (above). A packed batch takes its varlen path on the set the packing collator builds, whose `max_length` is a host int. On FA4 the GRPO scorers forward each row densely, trimmed to its real span (`rows_forward_densely`, under GptOss above).

The table shows the step time speedup of auto (FA4 here) over SDPA. It was measured with `benchmark_smpo_ep.py` on 8× B300 with Halo 1.1.0 or earlier (Blackwell image, mean of 2 runs); the gpt-oss-20b rows are from a separate run set. The benchmark pads rows close to `--seq`, so a batch with heavy padding is not measured. The SMPO collator emits no `input_ids`, so the callback's tokens/s is a padded-length estimate and the table uses step time:

| model | seq | auto vs SDPA |
|---|---|---|
| gpt-oss-20b `ep8` | 4096 | **1.36×** |
| gpt-oss-20b `ep8` | 8192 | **1.42×** |
| qwen3-30b-a3b `ep8` | 4096 | **1.17×** |
| qwen3-30b-a3b `ep8` | 8192 | **1.14×** |
| qwen3-8b `ep1` (dense) | 4096 | **1.26×** |

FA4 is faster on every row, MoE and dense.

**Context Parallelism**: Ulysses cannot dispatch flex, so an explicit `flex_attention` label here switches to the kernel `_flash_attn_func` uses. That is `preferred_flash_impl` under `supports_fa4_backward`, i.e. `flash_attention_4` on Blackwell, `flash_attention_3` on Hopper, and `flash_attention_2` otherwise ([Supported backends](#supported-backends)). SDPA and eager are not supported under CP.

## Installation

Flash Attention is not in `pyproject.toml` and must be built from source against your PyTorch ABI. The
prebuilt images have it, so you only need this on a bare host.

```bash
# FA2 (the Hopper image builds tag v2.8.3.post1; the Blackwell image inherits the base image's): restrict FLASH_ATTN_CUDA_ARCHS to your target arch (the default
# "80;90;100;110;120" builds 5 archs, ~5x compile time).
FLASH_ATTN_CUDA_ARCHS=100 MAX_JOBS=16 NVCC_THREADS=4 \
  pip install --no-cache-dir --no-build-isolation flash-attn

# FA3 (Hopper only)
git clone https://github.com/Dao-AILab/flash-attention.git
git -C flash-attention checkout c46b8144f2d5039d3d3de05da1b668325130bb35   # the images' CUDA 13 build
cd flash-attention/hopper && pip install --no-cache-dir --no-build-isolation .
```

On Hopper (sm_90) with CUDA 13.2, `ptxas` hangs on the 24 `flash_fwd_split_hdim*_*_sm80.cu` kernels. The Docker Hopper build replaces them with throw-stubs (`docker/training/flash_attn_split_stubs_hopper.cpp`). It also rewrites the two `/*num_splits*/ 0` arguments in `flash_api.cpp` to `1` and asserts both rewrites, so the dense and varlen forwards use the one-split kernel. Without the rewrite, the split heuristic behind those arguments picks split-K at dropout 0 whenever `batch*heads*ceil(seq_q/64)` is below about `0.8*2*SMs`. This happens for an unpadded row of a few hundred tokens at batch 1, and for a decode step under GQA, whose varlen call also takes split-K. The backward never uses split-K. If you build FA2 for Hopper outside Docker on CUDA 13.2, you need the same two changes (or CUDA 13.1).

Import FA3 from `flash_attn_interface`, because `import flash_attn_3` succeeds but does not guarantee a functional
build. transformers detects FA3 through `is_flash_attn_3_available()`, which requires `flash_attn_interface` to
belong to a distribution named `flash-attn-3`. The Docker Hopper build writes a `flash_attn_3` dist-info where the
install left none, and a `flash_attn_3` re-export so both import forms work. `flash_kernel` reads
`flash_attn_interface` first, matching transformers' dispatch.

After a PyTorch upgrade the `.so` is ABI-incompatible (`undefined symbol: _ZNK3c106SymInt...`), so rebuild with
`--force-reinstall`. If pip pulls a different torch as a build dependency, reinstall
`torch~=2.11.0` from the cu130 index.

## Usage

A YAML config can pin the backend (`attn_implementation: flash_attention_2`). Omit the field for
auto-detection and the model-specific handling above.

**Mask construction on flash.** Every flash load installs `patch_transformers_packed_sequence_probe`
(`halo/models/attention/backend_setup.py`, from `apply_family_patches`). Without it, transformers' causal and
sliding-window mask builders test `position_ids` for packed documents whenever no padding mask is passed
(`find_packed_sequence_indices`, one device read per mask at the start of every forward), and
`flash_attention_mask` discards the packed mask that test produces. The patch reads the mask interface off the
registry per model, so an SDPA, eager or flex model in the same process keeps the probe its packed mask needs.

**Gradient checkpointing with EP.** EP MoE layers go through `enable_scoped_gradient_checkpointing` in
`halo/models/gradient_checkpointing.py`, which enables GC and installs the recompute scope that lets
recompute replay the DeepEP dispatch. Enabling GC another way leaves EP without that scope and raises.

EP, CP and every MoE force `use_reentrant=True`, overriding a configured `False` with a warning. A MoE routes
inside its recompute, and non-reentrant checkpointing rejects the routing shapes that change when a
nondeterministic attention recompute flips a near-tie pick. Pipeline parallelism is the exception. A
reentrant forward runs under `no_grad`, where FSDP2 registers no pre-backward hooks, so PP stages run
non-reentrant and refuse `use_reentrant: true`
([PP rejected combinations](../parallelism/pipeline-parallelism.md#rejected-combinations)). Under FSDP2, the
trainer completes the post-backward for a layer that the reentrant backward recomputes more than once
([Data Parallelism](../parallelism/data-parallelism.md#layers-recomputed-more-than-once-per-backward)), and a
tower block behind a frozen patch embedding takes an input that carries its gradient
([Tower blocks](../parallelism/data-parallelism.md#tower-blocks-under-reentrant-checkpointing)).

## Backend benchmark

SDPA and FA4 tie for the lead on both models, at about 11,080 tok/s/GPU for Qwen3-8B dense and 9,870 for Qwen3-30B-A3B
MoE. flex takes 1.23–1.33× their step time and FA2 1.42–1.57×. Eager takes 6.55× on the dense model and runs out of
memory on the MoE. These runs are forward and backward on B300 (compute capability 10.3) with 16,384-token rows, GC on
and BF16. Memory is identical across the working backends, since weights and activations dominate it.

```bash
torchrun --nproc_per_node=1 \
    tests/gpu/profiling/benchmark_attention_implementations.py \
    [--model qwen3-30b-a3b --gradient_checkpointing] [--seq 8192] [--backends flash_attention_2 sdpa]
```

## Choosing a backend

Every row is what the loader picks on its own. [Model-specific handling](#model-specific-handling) gives the
reason for each redirect.

| Scenario | Backend |
|----------|---------|
| Blackwell training | `flash_attention_4` |
| Hopper training | `flash_attention_3` (else FA2 when not installed) |
| No flash-attn | FA2 is still requested and the model build raises; set `attn_implementation: sdpa` yourself (CP then unavailable) |
| GptOss | FA4 on Blackwell, FA3 on Hopper |
| Qwen3.5 / Qwen3.6 / Qwen3-Next | FA4 on Blackwell (head_dim-256 path), including padded scripts; SDPA under `full_determinism`; FA2 for SFT `packing` / `padding_free` rows in either case |
| GLM-4.7-Flash | → FA2 on Blackwell in every run, CP included (kept there as a precaution, [above](#model-specific-handling)) |
| Gemma 2 / Gemma 3 1B at head_dim 256 | → FA2 on Blackwell (FA4's head_dim-256 kernel takes no softcap or window); never SDPA under a softcap |
| Gemma 3 4B / 12B / 27B (multimodal) | → SDPA, a pinned flash label included (transformers declares no flash on the composite classes), built as `sdpa_flex_sliding` on CUDA; `padding_free` refused |
| Gemma 2 27B (head_dim 128) | FA4 at one unpadded row per batch, training and evaluation; → FA2 on packed, padding-free or padded rows (a softcap stays off FA4's varlen kernels) |
| Padded scripts (DPO, SMPO, KTO, RM, classification, distillation, GRPO), unpinned | the loader's pick on Blackwell (FA2 for a softcapped policy; SDPA for remote code and for a softcapped teacher, which lands on FA2); SDPA elsewhere, which a softcap turns into FA3 on Hopper |
| Gemma4 | → `sdpa_flex_sliding` on CUDA: FlexAttention on the sliding layers, matmul attention on the head_dim-512 global layers, past a score-memory budget mem-efficient attention per packed document ([Gemma 4](../models/gemma4.md)) |
| Ling 2.0 · Ring | FA4 on Blackwell, FA3 on Hopper (`patch_remote_llama_flash_template`) |
| Ling 3.0 | no fallback: the flash label fails the model build; set `attn_implementation: sdpa` |
| Laguna | through remote code → SDPA with a warning, and a pinned flash label raises: its flash call never receives the sliding window (`remote_code_flash_loses_window`). In-library classes: FA4 on Blackwell, FA3 on Hopper |
| LFM2-VL | → SDPA (its SigLIP2 tower declares no flash support, and `declares_flash_attention` reads each sub-model's class) |
| DeepSeek-V4 | → eager (the family spec's `eager_only_attention`) |
| Inkling 2 | → `inkling2_relative_flex` on CUDA (the family spec's `toolkit_attention`): FlexAttention with the relative logits and sinks, whatever is pinned except `eager`; eager on CPU ([Inkling 2](../models/inkling2.md)) |
| GLM-5 Next · Inkling | → SDPA (upstream declares no flash support) |
| Step-3.7 Flash | → SDPA (upstream declares no flash support), built as `sdpa_flex_sliding` on CUDA: FlexAttention on the sliding layers and on the full layers' packed or padded rows |
| Qwen3.8-Flash-Next · Qwen4-35B-A3B | → SDPA (upstream declares no flash support); their sparse layers run the block-sparse kernel (`HALO_QSA_KERNEL=auto`) where it can run, the tiled QSA elsewhere (`full_determinism`, non-CUDA, unsupported dtype or shape) |
| PaliGemma · PaliGemma 2 | → SDPA · → `flex_attention` (prefix LM: no flash kernel reads its `token_type_ids` mask, [above](#model-specific-handling)) |
| Context Parallelism | FA3 on Hopper, FA4 on Blackwell, FA2 for GLM-4.7-Flash and for dense Qwen3.5/3.6 under `full_determinism` |

## Known issues

**flex_attention + FSDP2 NaN gradients (GptOss).** The loss starts normally, then collapses to 0 with a NaN `grad_norm`. transformers wraps `flex_attention` in `torch.compile(dynamic=False)` (`WrappedFlexAttention`), and the compiled backward produces NaN when GptOss sinks (plain `nn.Parameter`) interact with FSDP2's DTensor-wrapped LSE during post-attention renorm.

`load_distributed_model` calls `patch_flex_attention_compile()` (`halo/models/attention/backend_setup.py`) to bypass the compile wrapper when flex is the resolved backend and either EP is enabled (the compile path also deadlocks with EP's all-to-all on sequence-length recompiles) or the model is a sinks model with `reset_sinks: true`.

The bypassed flex runs uncompiled, and torch's unfused path holds the full fp32 `[B, heads, L, L]`
score matrix for each attention call, about 16 GiB at GPT-OSS's 64 query heads and an 8,192-token row.
Under EP, memory therefore bounds the row length, as it does on `eager` (bf16 scores, about half).

**flex_attention gradient overflow on dense Qwen3.** flex produces gradient norms of about 6e18 on Qwen3-0.6B/8B, even single-GPU without distributed wrapping. Losses are fine, but overflow is a stability risk, so use the auto-detected flash backend for training. The issue is upstream, in PyTorch/transformers.

**FA4 first-use compile under multi-rank parallelism.** FA4 JIT-compiles each kernel on first use during the forward pass. One forward kernel took 2.4 s to compile on one B300 ([GPU Training Theory → The first call is slow](../reference/gpu-training-theory.md#the-first-call-is-slow)). If one rank misses the cache and compiles while the others reach the next collective, such as a TP `o_proj` all-reduce or an EP DeepEP dispatch, the group deadlocks.

`warm_attention_kernels` (`halo/model_loading/parallel/whole_model.py`) runs the rank-local compiles on every rank behind one fence (`barrier_on_exit`), so the training loop only hits warm kernels. It is called at the end of `load_distributed_model`, of the frozen reference and teacher loader, of the embedding SentenceTransformer load and of a trainer's path-string model load (`resolve_trainer_model`). It is a no-op at `world_size == 1`, because no peer waits on a compiling rank and each kernel compiles at its first call. It covers:

- `warm_fa4_kernels` (`halo/models/attention/backend_setup.py`) when FA4 is active, for each attention layer's own call (below; MLA's nope + RoPE query/key width) and each non-causal vision tower's
- `warm_flex_sliding_kernels` when the model runs `sdpa_flex_sliding` ([below](#sliding-window-and-wide-head-layers-on-sdpa))
- `warm_inkling2_relative_flex_kernels` when it runs `inkling2_relative_flex` ([Inkling 2](../models/inkling2.md))
- `warm_masked_matmul_kernels` for GLM-5 Next's DSA layers ([below](#masked-matmul-attention))
- the fused dequant of [frozen expert banks](low-precision-moe-kernels.md#frozen-expert-banks)

[Tree packing](tree-packing.md) warms the kernel variants it adds behind the same fence (`warm_tree_attention_kernels`). The FA4 and tree warm-ups are best-effort, so a failure logs a warning on that rank, which compiles the kernels at first use. Any other warm-up failure reaches the fence and raises on every rank.

The FA4 warm-up covers both entry points, dense `flash_attn_func` and varlen `flash_attn_varlen_func` over a two-document `cu_seqlens`, for each distinct call the model's attention modules make. For each call, it runs every variant FA4 keys a kernel on:

- **Row length.** The warm-up runs one row longer than the longest window (at least 512 tokens) and one row of a single 128-row query tile, because a batch whose longest row fits in one tile takes FA4's single-block backward.
- **Window.** It always runs a windowless call (a row no longer than the window drops it), plus a sliding-window call if the layer has a window.
- **Softcap.** If the layer passes a logit softcap (Gemma 2), the warm-up runs that value, which FA4 hashes into the kernel key, on the dense call only. A softcap stays off FA4's varlen kernels (above), so the warm-up launches no varlen call on a softcapped layer.
- **Sink.** On a model with sinks, it runs without a sink, with a frozen sink and with a trained sink, each sized to the layer's number of heads. FA4 keys its forward on the sink. A trained sink reaches FA4 sink-less through its rescale, whose backward takes the log-sum-exp's gradient, and a Ulysses call passes no sink.
- **Gradient.** It runs one call without grad and then a training call. FA4 only writes the log-sum-exp for inputs that need a gradient, and it keys the forward on that, so evaluation, a frozen reference model, the layers before the first trained one and the first pass of a reentrant checkpoint take a kernel of their own.
- **Backward packing.** The training call runs under each of FA4's packing choices. On SM100 the backward packs the query heads of each KV head into one tile when a per-call heuristic over batch, heads, lengths and SM count says so, and it keys the backward, preprocess and postprocess kernels on that choice. No warm-up shape reaches the choice reliably, so the warm-up pins it through FA4's own override, `FLASH_ATTENTION_BWD_PACK_GQA` (`0`, then `1`), and restores the variable. A run that sets it to `0` or `1` warms that choice alone.
- **Determinism.** Each call passes the `deterministic` flag transformers passes its kernels (`FLASH_ATTENTION_DETERMINISTIC` as set at the load, read by `flash_attention_deterministic`), which FA4's backward keys its kernel on. The Ulysses CP call passes the same flag ([Context Parallelism → Requirements](../parallelism/context-parallelism.md#requirements)).

Both warm-ups read that call off each module (`attention_calls` in `halo/models/attention/layout.py`). The query heads come from the module, so under TP and Ulysses CP each rank warms its own share. The KV heads come from its GQA group count. The query/key width is MLA's `qk_head_dim` where the layer has one, and the value width is MLA's `v_head_dim`. The FA4 warm-up uses the query/key width for the value, since transformers' flash path pads it up to that, and the FlexAttention warm-up uses the value's own width. The window is the one the module passes, or its config's when the module does not keep one (Mistral, Phi-3). The softcap is also read off the module.

FA4 keys a kernel on the query/KV head ratio, and a packed backward on the KV head count as well, so a per-layer head count gives each layer type its own kernel. Step-3.7 uses 64 heads on full layers and 96 on sliding layers, and its global `config.num_attention_heads` raises. Laguna uses 48 on full and 72 on sliding layers, and its global count is the full layers'. Inkling's sliding layers also have a count of their own.

`tests/cpu/models/test_attention_warmup_geometry.py` checks that no roster model that declares flash support dispatches a kernel the warm-up skipped. It runs each one through transformers' flash path after the warm-up: a training step with and without `FLASH_ATTENTION_DETERMINISTIC=1`, a forward under `no_grad` and rows of one tile. GQA models also run a row whose backward packs, a reentrant checkpoint, a trained sink and a Ulysses call.

`tests/gpu/kernels/test_attention_warmup_per_layer_heads.py` trains reduced Step-3.7, Laguna and Gemma 2 models after the warm-up (Gemma 2 on its single-document rows) and checks that no FA4 JIT cache or FlexAttention graph gains an entry and that no FA4 varlen call carrying a softcap, the warm-up's included, reaches the kernel. `tests/gpu/kernels/test_fa4_warmup_variants.py` diffs the FA4 JIT caches on reduced 16-query/8-KV-head models with and without a window. It covers a training step, a `no_grad` forward, a reentrant checkpoint, a frozen first layer, rows whose backward packs and rows of one tile, and a trained-sink step on a reduced gpt-oss.

On one B300, warming up a 16/8-head model without a window compiles 26 kernels in 35 s cold and loads them in 0.2 s from the on-disk cache. Two kinds of calls still compile at first use: forwards whose longest row times the head ratio is at most 256, at a length the warm-up does not run, for which FA4 picks a single-stage or persistent schedule, and varlen calls over more than 256 documents, for which FA4 adds a batch-lookup table to its forward and backward keys.

The on-disk cache (`ensure_fa4_kernel_cache_env` in `halo/kernels/jit_cache.py`, anchored on `HF_HOME`) makes the compile a one-time cost across processes. The same call turns on `CUTE_DSL_ENABLE_TVM_FFI` when the environment leaves it unset, and pins Liger's RoPE to Triton, because Liger's CuTe DSL RoPE kernel is wrong under that flag ([Liger → Kernel implementation](liger-kernels.md#kernel-implementation)). The DeepEP `ElasticBuffer` dispatch/combine timeout is long (100 s), so it absorbs residual skew. FA2 is precompiled and unaffected.

**FA4 varlen `max_seqlen` (packed / masked batches).** A packed or attention-masked batch unpads to a `cu_seqlens` varlen FA4 call. transformers' `_process_flash_attention_kwargs` coerces the 0-dim `max_seqlen` tensor to `int` only under tracing. In eager it passes a fresh CUDA tensor each step. On Blackwell FA4 reads no tensor bound on the host, but it compiles its head_dim-256 varlen kernels differently for a host-int bound (a rectangular grid) and a tensor bound (a flat grid), so the bound's type decides which variant runs.

`patch_transformers_flash_varlen_int_seqlen` (`halo/models/attention/backend_setup.py`, applied by `apply_family_patches` on every FA4 load) coerces `max_seqlen_{q,k}` to `int` at that boundary. Every call then runs the int variant `warm_fa4_kernels` compiles, at one `.item()` per call on a masked batch. A packed flash row arrives with the varlen set already built on the host, by the packing collator ([Collators](../data/collators.md#collator-classes)) or, under pipeline parallelism, by each stage per microbatch ([PP packing](../parallelism/pipeline-parallelism.md#packing)). So does an SFT batch of one unpadded document ([One-document batches](../data/collators.md#one-document-batches)). In both, `max_seqlen` is already an int that no layer reads back, so the coercion only serves the masked batches and the rows that reach attention without the set. `warm_fa4_kernels` warms the varlen backward too, so the first packed step is already compiled.

On any flash backend, a padded batch derives its unpad set (token indices, `cu_seqlens`, max length) once per mask rather than once per layer. `patch_transformers_flash_unpad_memo` (`halo/models/attention/backend_setup.py`, applied by `apply_family_patches` on every flash load) caches the set on the mask tensor, keyed on its version counter, so a forward derives it once per mask kind and the checkpoint recompute does not derive it again.

**cuDNN SDPA backward on Hopper ([pytorch/pytorch#196678](https://github.com/pytorch/pytorch/issues/196678)).** On SM 9.0, cuDNN before 9.26 returns NaN in the query gradient of an SDPA call with an explicit mask when the key length is 64 mod 128 and a query row's logsumexp is below -ln(FLT_MAX), about -88.7. The padded half of the last 128-wide key tile scores 0 instead of -inf, and a padded batch of more than one row can trigger this. The result is a NaN global gradient norm, which the step guard skips. ZAYA1-8B teacher distillation at 3 rows per micro-batch, whose first layer puts padding queries near -90, skipped 489 of 8,520 steps (5.7%) in a full run under `lowp_precision: mxfp4`. torch 2.11.0 ships cuDNN 9.19, and PyTorch's own dispatch guard ([pytorch/pytorch#196861](https://github.com/pytorch/pytorch/pull/196861)) comes with 2.15 and cuDNN 9.26.

`ensure_cudnn_sdpa_off_on_affected_hopper` (`halo/models/attention/backend_setup.py`) disables cuDNN SDPA on SM 9.0 under a cuDNN before 9.26. Flash and mem-efficient are left on, so masked calls use the mem-efficient kernel. `apply_family_patches` calls it on every load regardless of the attention label, because DSA layers, QSA tiles and flex-sliding's fallbacks reach SDPA under other labels, and the padded scripts default to `sdpa` on Hopper. PyTorch's guard refuses cuDNN per affected call, while this flag disables it for every SDPA call on the same device and cuDNN bound. It logs once and names the cuDNN that lifts it. Blackwell keeps cuDNN SDPA because its SM100 backward is finite at these lengths and it leads FA4 at 4k ([FA4 vs FA2 vs SDPA](#fa4-vs-fa2-vs-sdpa-on-blackwell)). `tests/gpu/kernels/test_cudnn_sdpa_hopper_guard.py` checks the guarded dispatch against an fp64 reference at key lengths 640, 704, 768 and 1472, with forced cuDNN as the control. It compares dQ only outside dimension 0, because the construction makes dimension 0's true gradient zero and every bf16 kernel returns rounding noise there.

On H200 (cuDNN 9.19), a 100-step run skipped steps 2, 28, 33, 46, 47, 50, 54, 56, 73, 94 and 100 with cuDNN SDPA on and none under the guard, in 242.9 s against 231.1 s (one run each). The run was ZAYA1-8B teacher distillation at 3 rows per micro-batch, 2 micro-batches, EP=4 on four GPUs. The masked kernel alone (3 right-padded rows, 8 heads of 128, bf16, forward and backward) is 1.1x slower on mem-efficient at 1,000 tokens and 2.2 to 2.3x at 2,000 to 8,100: 0.60 against 0.54 ms, 1.72 against 0.79, 6.45 against 2.85 and 26.35 against 11.40. A step at these lengths does not show that difference.

## Blackwell notes

For vLLM on B200, set `VLLM_ATTENTION_BACKEND=FLASH_ATTN` where FlashInfer JIT-fails on compute capability 10.0 ([Online GRPO](../training-methods/grpo/online.md#vllm-on-blackwell-b200)).

## Masked matmul attention

GLM-5 Next's DSA layers attend over a boolean `[B, 1, S, S]` mask with about 1,900 keys per query, at most 2,051, which flash kernels refuse. Stock SDPA therefore handles these layers. On Blackwell it uses torch's mem-efficient kernel, a general kernel that scores every key in the row. Hopper is the one architecture where cuDNN handles this head width, so stock SDPA uses cuDNN there, or mem-efficient under a cuDNN before 9.26 ([Known issues](#known-issues)).

By default on Blackwell and Hopper, `apply_family_patches` replaces the `sdpa` slot of `modeling_glm5_next`'s own `AttentionInterface` instance, the local override transformers documents, with `masked_matmul_attention` (`halo/models/attention/masked_matmul.py`). This leaves the config's `sdpa` name alone, so the mask, selection, warm-up and layout code that reads it is untouched. A tree registry installed later wraps this instance.

- **The forward** uses SDPA's mem-efficient kernel, `torch._scaled_dot_product_efficient_attention`, called directly with no backend flag. It runs one batch row and one tile of queries at a time, over the tile's keys and its part of the mask as an additive bias. Grad is off inside the autograd function, so it records no backward of its own. It returns the tile's output and log-sum-exp, which are both zero for a query with no key.
- **The backward** replaces that kernel's. It recomputes each tile's fp32 scores and uses the same closed form as FlashAttention and tree sparse attention: `d_scores = probs * (g @ v^T - sum(g * out)) * scale`, `d_q = d_scores @ k`, `d_k += d_scores^T @ q`, `d_v += probs^T @ g`, with `d_k` and `d_v` summed in fp32 by the GEMM itself. One Triton launch per tile (`halo/kernels/masked_softmax.py`) turns the scores, `g @ v^T`, the mask, the saved log-sum-exp and `sum(g * out)` into 16-bit `probs` and `d_scores`, because separate element-wise passes over every score would run at memory bandwidth. `warm_attention_kernels` compiles it at load, so no rank compiles mid-step. A frozen input skips its products. The backward saves `q`, `k`, `v`, the mask, the output and the log-sum-exp, but not the scores.
- **Tiles and keys.** `SCORES_PER_TILE` caps a tile at 2 GiB of fp32 scores, and a tile holds up to 6 GiB in the backward. Each tile scores keys only through the last one any of its queries selected, read off the mask, so no mask can lose a key and a causal one crops to the tile's end. Tile widths and key counts are multiples of 8 (`GEMM_ALIGNMENT`), which adds at most 7 masked keys, because a bf16 GEMM runs [4 to 9 times slower](../reference/gpu-training-theory.md#multiples-of-8) when either dimension of its second operand is not. The keys are `N` in `q @ k^T` and `g @ v^T` and the inner dimension in `d_q`, and the queries are the inner dimension in `d_k` and `d_v`. A row's last tile is not aligned, which costs under 1%.
- **What goes to SDPA**: anything off CUDA, dropout, `output_attentions`, no mask or a non-boolean or per-head one, a KV cache (`q_len != kv_len`), differing query, key and value shapes, a head width off a multiple of 8, a `DTensor` or other tensor subclass, differing dtypes outside autocast, a dtype the kernel has no build for, and calls carrying `position_bias` or a paged `cache`. The vision tower reads the same module name and passes no mask. Under autocast the inputs take its dtype, as SDPA's do.

`HALO_DSA_MATMUL=0` reverts to stock SDPA. `tests/cpu/models/test_masked_matmul_attention.py` checks the backward against SDPA in fp32 and against rounding in fp64, on a stand-in for the CUDA-only forward kernel, over dense, causal, pool-shaped and padded masks at several tile budgets, with negative controls on the normalizer term and the crop. It also checks a tiny GLM-5 Next against stock on loss and every gradient. `tests/gpu/kernels/test_masked_matmul_attention.py` checks the real kernel against stock and against an fp32 reference.

On real masks on one B300, at 64 heads of 256 in bf16, a forward, its recompute and a backward run 4.95× faster than on torch's mem-efficient kernel at 7,678 tokens and 5.13× faster at 15,659 (`scripts/profiling/benchmark_dsa_attention.py`). The forward takes 16.6 ms against 25.4 and 65.9 ms against 105.6, and the backward 15.1 ms against 188.4 and 61.0 ms against 777.8. Against an fp32 reference, the output and `d_v` errors match and the `d_q` and `d_k` errors are about 18% lower. A call's peak above its inputs is 7.34 GiB against 1.54 and 8.65 GiB against 3.36, and a training run's peak is unchanged ([GLM-5 Next → Throughput](../models/glm5-next.md#throughput)).

On Hopper, stock SDPA runs this head on cuDNN, or on the mem-efficient kernel under a cuDNN before 9.26, where the [cuDNN SDPA guard](#known-issues) disables cuDNN. The kernels were timed on one H200 (cuDNN 9.19), at the same shape, with synthetic masks of about 1,800 keys per query. At 8,192 tokens, a forward and a backward take 16.5 and 52.9 ms on cuDNN, 32.4 and 245.6 ms on mem-efficient and 20.1 and 23.5 ms on this kernel. At 16,384, they take 71.0 and 204.6 ms on cuDNN, 135.5 and 966.9 ms on mem-efficient and 73.2 and 96.3 ms on this kernel. The kernel's call peaks at 7.50 and 9.00 GiB, against 1.65 and 3.53 on mem-efficient, about 5.9 GiB more per call at 8,192 tokens.

The kernel is faster than both in a training step, so it is on by default on Hopper too. The table times a LoRA step (r=32) at `ep8` on 8× H200 over GLM-5.3-Flash cut to its first 8 layers at the release's widths: 3 dense and 5 MoE layers of 288 experts, 6 KDA and 2 DSA, 39.74B parameters, random init. The rows are full rows of real text, with reentrant checkpointing and 8 micro-steps of one row. Each figure is the mean of steps 2 to 6, one run per arm, on cuDNN 9.19. The cuDNN arm lifts the guard, which is safe on full rows because no padded key tile reaches the bug it guards:

| `max_length` | Attention | tok/s/GPU | s/step | Peak allocated, GiB |
|---|---|---:|---:|---:|
| 8,192 | this kernel | 10,190 | 6.43 | 30.88 |
| | cuDNN | 9,638 | 6.80 | 29.09 |
| | mem-efficient | 6,322 | 10.37 | 29.09 |
| 16,384 | this kernel | 8,721 | 15.03 | 40.37 |
| | cuDNN | 7,851 | 16.70 | 40.37 |
| | mem-efficient | 4,257 | 30.79 | 40.37 |
| 32,768 | this kernel | 6,270 | 41.81 | 62.92 |
| | cuDNN | 5,583 | 46.96 | 62.92 |
| | mem-efficient | 2,521 | 104.0 | 62.92 |

The step's peak shows the kernel's extra memory at 8,192 tokens (1.79 GiB), but not at 16,384 or 32,768, where another part of the step peaks higher. If memory matters more, set `HALO_DSA_MATMUL=0` to keep stock SDPA.

## Block-sparse attention (Qwen3.8-Flash-Next)

A QSA layer's query attends the `block_topk` compression blocks its indexer picked, each `compress_ratio` consecutive keys of its document, plus the keys after its last complete block. `halo/kernels/block_sparse_attention.py` does this as one Triton program per query token and K/V head, loading the head's whole query group and looping over the selected blocks in key tiles, with the tail as one more iteration of the same loop. Softmax and the output accumulate in fp32, and the backward adds dK and dV into fp32 buffers with atomics, so it is not deterministic. The forward and dQ reproduce bit for bit, but two backwards of the same inputs at the release's layout differ by one bf16 step in 0.02% to 0.05% of the dK and dV elements (at 512 and 4,096 tokens), so no run on the kernel replays itself. On the release cut to four layers, two identical runs diverge at the first step's gradient norm, and a resumed run's losses differ from the unbroken run's by 9e-4 to 2.7e-3 within three steps (three runs). A run that must replay bit for bit keeps QSA on the tiled path, which `full_determinism` chooses alongside the run's other deterministic kernels ([Determinism](../parallelism/expert-parallelism.md#determinism)).

- **What it reads.** The kernel takes the selection's block ids (`[B, N, block_topk]`, with `-1` for unused slots, about 1 KB per token) and `spans`, a `(first, visible)` pair per query (8 B per token) derived from the row's documents: the document's first unpadded key and how many keys the query sees. A query's valid slots are a prefix, `min(visible // compress_ratio, block_topk)` long, so there is no per-query key list. When a checkpointed layer is recomputed, it attends the cached selection, `spans` included.
- **Shapes** (query heads, K/V heads, head width, ratio, top-k) come from the module and its config. The head width must be a power of two of at least 16, and the ratio must divide and stay under the key tile. A K/V head's query group, rounded up to a power of two, times the head width may not exceed 16,384 fp32 accumulator elements (the register budget). The key and value tiles, with the fp32 copy of the value tile, must fit the device's shared memory. If a shape breaks one of these limits, `block_sparse_unsupported` returns the reason.
- **One compile per layout.** The row length, batch, strides and top-k are runtime arguments that Triton does not specialize, so one compile serves every pack length. `finalize_loaded_model` warms the forward and backward for each layer layout, in bf16 and fp16, and for both block-id dtypes, rank-local and without a barrier, through the warm-up the family patch registered (`halo/models/kernel_warmups.py`). A variant the warm-up did not cover logs a warning at its first use. The key tile, warps and stages per SM major are set in the `LAUNCH_CONFIGS` table (Blackwell's row; any other major takes `DEFAULT_LAUNCH_CONFIG`). If a layout's kernel fails to build at warm-up (Triton `OutOfResources` or a compile error), the layout runs the tiled path under `auto` and raises under `on`.
- **`HALO_QSA_KERNEL`.** `auto` uses the kernel where it can run and the tiled path elsewhere. `off` keeps the tiled SDPA path. `on` runs the kernel or raises `ValueError` where it cannot (not CUDA, a dtype other than bf16 or fp16, an unsupported shape, `full_determinism`). The tiled path remains the reference for the kernel's tests. On the real checkpoint, the kernel takes the LoRA step at 16k packed tokens from 28.95 s to 18.38 s (1.57×) at an unchanged peak, and torch's mem-efficient backward, 22% of the off step's kernel time, disappears from the profile ([Flash-Next kernel defaults](../models/qwen4_exp.md#kernel-defaults)).
- **Indexer.** The selection scores many queries per matmul, and `HALO_QSA_INDEXER_MIB` bounds a chunk of whole 128-query tiles by its fp32 scores. The operands stay fp32 as in transformers, and a query whose k-th and next block tie is re-scored alone, so the exactly-tied selection does not depend on the chunk.

The LoRA path on `q_proj`, `k_proj`, `v_proj` and `o_proj` is plain autograd around the kernel's function, which returns dQ, dK and dV. Attention runs inside one stage and issues no collective, so FSDP2, EP, ETP and PP stages see only a different autograd function. Tensor and context parallelism stay refused for the family. `tests/cpu/models/test_qwen4_exp_qsa_kernel_dispatch.py` checks the kernel's key set against the tiled mask and transformers' dense selection, and the fp64 gather reference against the tiled path. `tests/gpu/kernels/test_block_sparse_attention.py` checks the kernel against that reference, against the tiled path and against its own compile count.

## Sliding-window and wide-head layers on SDPA

On CUDA, a model whose run resolves to `sdpa` is built with `sdpa_flex_sliding` (`halo/models/attention/sdpa_flex_sliding.py`) when it has sliding-window layers or a head wider than 256. `has_sliding_window_layers` covers Step-3.7, Gemma 4 and the multimodal Gemma 3 sizes, and Gemma 3 1B, Cohere2 MoE or Laguna's in-library classes on a run that resolves them to `sdpa`. `has_head_dim_beyond_flash` covers Gemma 4. `apply_family_patches` returns the label to every loader it patches: the policy loader, the frozen reference/teacher loader, the reward-model scorer, and a pinned-backend embedding SentenceTransformer load or trainer path-string load. `HALO_FLEX_SLIDING=0` opts out.

Plain `sdpa` is used where every call would carry something the kernels here are not given. This covers sinks models (GptOss), a config with `attn_logit_softcapping` (Gemma 2), and a class that transformers does not declare backend-compatible (`is_backend_compatible()`), such as Inkling, which passes a dense relative bias on every call. It is also used for a class that transformers does not map at all, which is remote code whose attention need not dispatch through the registry.

- **Masked causal layers** run compiled FlexAttention under a `BlockMask` derived from the dense mask transformers built. They are every sliding layer, and any full layer no wider than 256 under a packed or padded mask. A query/key or value head narrower than 16 stays on SDPA, because Inductor's FlexAttention kernel does not take it. Causality, the window, packed-document isolation and padding carry over from the dense mask, and tiles outside the window or across documents are skipped. On SDPA, the same layers would compute every tile of the dense mask.

  Because each query's allowed keys in such a mask are one contiguous run, the mask reduces to the first and last key per query (`key_intervals`, read 256 query rows at a time), and the kernel's mask function compares against those two `[Q]` tensors. It keeps no copy of the dense mask and no index over the `[Q, K]` grid, whose flattened offset outgrows int32 past about 46k tokens. A mask that allows some query a non-contiguous set of keys goes to SDPA. The block masks are built once per mask tensor and freed with it. Every sliding layer of a forward, and its gradient-checkpoint recompute, gets the same mask tensor.
- **One compiled shape family.** Each batch row runs alone, padded to a multiple of 128, always under a mask and with autocast disabled inside the kernel. Under autocast, the inputs take the autocast dtype first, as SDPA's do. So fp32 parameters under bf16 autocast, where the fp32 rotary embedding promotes the queries and keys while the values stay bf16, still run the warmed bf16 graph and the 16-bit tiles. A call either records a graph with every input requiring grad or runs under `no_grad`. An input left frozen, as by a LoRA that adapts `q_proj` only, joins the graph as a detached leaf. The kernel therefore compiles twice, a training graph and a forward-only graph, for any mix of lengths, batch sizes, grad modes and trained projections.

  Dynamo guards on a batch of one, a tile-multiple length, grad mode, each input's dtype and `requires_grad`, the autocast state and whether a block mask carries a mask tensor, so the calls are held to that one shape. A mid-run compile stalls the other ranks in the next collective, and past Dynamo's recompile limit (8) FlexAttention runs unfused over the full score matrix.

  `warm_flex_sliding_kernels` compiles both graphs for each call the model's attention modules make on FlexAttention, so that no rank compiles in the middle of a run. A call is its head count (read off each module, since Step-3.7's and Laguna's vary by layer), its query/key and value widths, its window and its `scaling`, which Dynamo guards on. FlexAttention takes only that call: the module's heads, its query/key and value widths, its `scaling`, and a mask over exactly the call's queries and keys. Any other call falls back to SDPA, with a one-time warning.

  Under tensor parallelism, `install_local_forward` stamps the TP shard count (`TP_OUTPUT_SHARD_SIZE_ATTR`) on ungathered `colwise` projections. `colwise_gather_output` restores full width, so it carries none. `attention_call` therefore reports the rank's share of the heads, and TP runs on `sdpa` (Cohere2 MoE, and dense Mistral, Cohere2 and Gemma 3 on HF-native TP) use FlexAttention on these layers.

  Deterministic-algorithms mode is a guard too, and HF's `Trainer` enables it after the load under `full_determinism`. Each rank would then compile again on its own first long masked call while its peers wait in the next collective. So where the warm-up ran (world size > 1), every trainer refuses `full_determinism` at construction (`reject_full_determinism_after_warmup`). With `HALO_FLEX_SLIDING=0` the model runs plain SDPA and takes `full_determinism`.

  At head_dim 256 with 16-bit inputs, the tiles follow the GPU ([FlexAttention tiles by GPU](#flexattention-tiles-by-gpu)). All other shapes use FlexAttention's defaults.
- **Short masked calls** (a query no longer than the window, or than one 128-token tile) go to SDPA, since no tile would be skipped. A full layer over one unpadded document gets no mask and keeps SDPA's causal kernel.
- **Causal global layers** use matmul attention when SDPA only has its mem-efficient kernel available (head_dim above 256, or the flash backend disabled process-wide, as the Gemma 4 loader does) and the scores saved for backward fit `MATMUL_GLOBAL_BUDGET_BYTES` (2 GiB). The logits stay in fp32, as in mem-efficient SDPA, because the score GEMM takes the 16-bit inputs and writes fp32, at 16-bit GEMM speed. The output's error against fp64 is 1.25x mem-efficient SDPA's, and the query and key gradients' error is half of SDPA's. With bf16 logits the output's error would be 18x. These errors are for Gemma 4's global shape (bf16, `scaling` 1.0, RMS-normed 512-wide heads, unit norm weights, 1,024 tokens). Under autocast the GEMM uses the autocast dtype, as SDPA does. Without a mask the layer attends as SDPA does, causally from the first key, or to every key for a single query or an explicit `is_causal=False`. The budget is per layer, and without gradient checkpointing every global layer holds its share. At 4,096 tokens a Gemma 4 26B-A4B global layer saves 1.5 GiB against 0.13 GiB on mem-efficient SDPA, about 7 GiB more across its 5 global layers.
- **Packed global layers past the budget** with heads wider than 256 use mem-efficient attention per document. The mask must let every query attend to exactly its own document, from the document's first token up to itself, as the mask transformers builds for a packed row does. The documents' boundaries over every batch row (`causal_documents`, read once per mask tensor) are then passed to the varlen form of the kernel SDPA uses for these heads, which visits only each document's own tiles. This form is `_efficient_attention_forward`/`_backward` with `cu_seqlens`, causal from each document's first query and key. The KV heads are repeated per query group, as SDPA repeats them, and nothing compiles. Any other mask (a padded query, a bidirectional span, a window) goes to SDPA, whose mem-efficient kernel computes every tile of the dense mask.
- **Everything else** goes to the implementation registered as `sdpa`: bidirectional modules, dropout, float masks, `output_attentions`, and calls carrying sinks (`s_aux`), a softcap or a position bias.

`tests/gpu/kernels/test_flex_masked_layers.py` checks a tiny Step-3.7 on packed and padded rows, and a tiny Gemma 4 with 512-wide global layers past the budget on packed rows, against the SDPA model on loss and every gradient. It also counts the path each call took (a padded row's global layers stay on SDPA). At Step-3.7's and Gemma 4's real attention shapes it checks that the output and input gradients, measured against a per-document fp64 reference, are within 1.5x mem-efficient SDPA's error on the dense mask. It also checks that packed documents are bitwise isolated from each other and that nothing compiles after the warm-up, including for an unsharded module handed half its heads (left on SDPA).

`tests/cpu/models/test_attention_warmup_geometry.py` holds the warm-up to that contract at Dynamo's level on CPU, leaving Inductor's own guards to the GPU tests. It traces the kernel on Dynamo's eager backend under `error_on_recompile`. On tiny Step-3.7, Laguna and Mistral, no packed or single-document row, trained or forward-only, traces a graph after the warm-up. Each row runs FlexAttention on exactly the layers it masks: every layer of a packed row, the sliding ones of a single document.

`tests/cpu/models/test_flex_sliding_masked_layers.py` checks the resolver over the tiny roster, that the warm-up's calls are the ones a packed forward makes, and that each is the call its module declares. It also checks that FlexAttention refuses any other call: an unsharded module handed half its heads, another value width or scaling, or a mask over other queries or keys. A packed full layer's block masks must hold exactly its tiles, and only a document-causal mask may yield documents. It also checks that every tiny model the kernel serves reproduces the SDPA model's loss and every gradient on a packed row and on a right-padded batch longer than the window. That includes dense Mistral (a window on the config alone), Cohere2 (NoPE full layers) and OLMo 3 (q/k norm). Every layer there runs on uncompiled FlexAttention and reads each block mask as the compiled kernel does.

`tests/gpu/kernels/test_sdpa_flex_sliding.py` checks Gemma 4 and Mistral (a window on every layer) against the SDPA model, loss and every gradient, on packed rows longer than the window, and rows of about 47.5k tokens against SDPA. It also checks that one warm-up leaves no compile for later lengths, batch sizes, masks, grad modes, trained projections and autocast, and no compile for a Gemma 4 forward and backward, including fp32 parameters under bf16 autocast. The block masks must be freed with their mask. At Gemma 4's shape it checks that the global layers' error stays within 1.5x mem-efficient SDPA's, that their saved bytes match the budget's count, that their unmasked calls match SDPA and that the score GEMM follows autocast. `full_determinism` must be refused after the warm-up.

## FlexAttention tiles by GPU

The two FlexAttention kernels Halo compiles, `sdpa_flex_sliding` and Inkling 2's `inkling2_relative_flex`, get their tiles from `resolve_flex_tiles` (`halo/models/attention/flex_tiles.py`), which selects by GPU and never by length, since a length-dependent choice would itself be a recompile guard. Each kernel names a tile set for compute capability 10.x, a larger set for a GPU with more than 99 KiB of shared memory per block, and a compact set for exactly 99 KiB. If some GPU above 99 KiB cannot hold a larger set, that set carries the most shared memory it needs on any GPU. A GPU that allows less takes the compact set, so FlexAttention's defaults are kept wherever they fit. A GPU with less than 99 KiB raises on the first call and names the way around it.

| Shared memory per block | `sdpa_flex_sliding`, 16-bit at head_dim 256 | `inkling2_relative_flex`, 16-bit | `inkling2_relative_flex`, fp32 |
|---|---|---|---|
| 227 KiB, compute capability 10.x | tuned on SM100 | 32- and 64-wide backward tiles | FlexAttention's defaults |
| 227 KiB, SM90 | FlexAttention's defaults | 32- and 64-wide backward tiles | FlexAttention's defaults |
| 163 KiB, SM80 | FlexAttention's defaults | 32- and 64-wide backward tiles | a 64x32 forward tile, two stages |
| 99 KiB, compute capability 8.6, 8.9 and 12.x | torch's SM120 forward tile, a 32-wide backward | the same backward tiles and the forward tile 12.x defaults to (128x64, two stages) | a 64x32 forward tile, two stages |
| Less than 99 KiB | raises, naming `HALO_FLEX_SLIDING=0` | raises, naming `attn_implementation: eager` | raises, naming `attn_implementation: eager` |

Inkling 2's fp32 forward is the only larger set that some GPU above 99 KiB cannot hold. With its `score_mod`, the fp32 forward defaults for FlexAttention need up to 180,992 B on torch's SM8x tile, 172,672 B on SM90 and 10.x, and 131,712 B on 12.x. SM90 can therefore keep them. SM80 allows 166,912 B and the 99 KiB GPUs 101,376 B, so both use the 64x32 tile, which needs 82,304 B.

If a tile set needs more shared memory than the GPU allows, it fails the first time Inductor launches the kernel, with `No valid triton configs. OutOfMemoryError: out of resource: ... Required: ... Hardware limit: ...`. The byte counts here are cross-compiles with the image's Triton for each target at Inkling-2-Mini's attention (24 query and 8 KV heads of 128). In 16-bit, FlexAttention's forward default for `inkling2_relative_flex` needs 131,584 B on 8.6 and 8.9. At 99 KiB its compact set needs 98,560 B (forward) and at most 60,160 B (backward).
