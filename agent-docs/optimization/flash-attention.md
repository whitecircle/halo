# Flash Attention & Attention Backends

`load_distributed_model` (`halo/model_loading/parallel/loader.py`) chooses the attention backend for each GPU and model. For Blackwell it uses `flash_attention_4`, for Hopper `flash_attention_3`, and for Ampere and Ada `flash_attention_2`. For an older GPU, where no FlashAttention build runs, it uses `sdpa`. Pass `attn_implementation` only to override this. The detection line only names the default for that GPU, and the model-level checks below may change it. The log at the start of the run names the backend that the policy was built with (`Attention:`).

The detector's last resort is FA2, which it does not check for, because every shipped image has it. A host without FA2 raises when the model is built. The route from FA4 to FA2 for a model that FA4 cannot train ([below](#model-specific-handling)) does check for FA2, and if it isn't there, it refuses the load with an error that names `flex_attention` and `eager`. Context Parallelism requires flash-attn and raises an `ImportError` if it is missing.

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

An A100 (SM80) can run FA2, flex and SDPA. An H100 or H200 (SM90) can run those three and FA3, but not FA4. A B200 (SM100) or B300 (SM103) can run the same three and FA4, but not FA3.

The CP column shows which config labels `reject_unsupported_ulysses_model` (`halo/distributed/context_parallel/model_rules.py`) accepts. The kernel that ends up running can be a different one, because CP's attention call goes through `_flash_attn_func` (`halo/distributed/context_parallel/ulysses_attention.py`), which ignores the label and probes in a fixed order. The architecture's `preferred_flash_impl` (`halo/models/attention/selection.py`), FA3 on Hopper (SM90) and FA4 on Blackwell (SM100+), comes first, and FA2 comes after it.

The two architecture probes are placed before FA2 because all images have FA2. If an FA2 probe were placed first, it would resolve on every device, and the architecture's own kernel would never be reached.

There is one exception to this order, and it is per model. `_flash_attn_func` has an `allow_fa4` flag, which each wrapper resolves from `supports_fa4_backward`. As a result, GLM-4.7-Flash uses FA2 on Blackwell under CP in every run, and dense Qwen3.5/3.6 uses FA2 under [hybrid CP](../parallelism/context-parallelism.md#dense-hybrid-sft) in a deterministic run ([Model-specific handling](#model-specific-handling)). Because the probe overrides the configured label, this flag is the only protection in these cases. The MoE GatedDeltaNet families take no CP.

CP and the config-level choice are in agreement on every device because the automatic detection and the CP label in the loader both use `preferred_flash_impl`.

The probe order affects speed, because CP calls the non-varlen forward, which is the path FA2 is worst at on both architectures.

On B300 (Halo 1.1.0 or earlier), CP with FA4 runs at 1.2x to 3x the speed of FA2 at 32k tokens and above, with the same peak memory. The advantage increases with sequence length. On gpt-oss-20b at `ep8 × cp8`, FA4 is 19% faster than FA2 at 32k tokens, and the advantage increases to 63% at 128k tokens. On dense Qwen3-4B at `ep1 × cp8`, the advantage is 197% at 128k tokens. FA2 is only faster than FA4 below about 16k tokens (per-call overhead dominates there).

## Automatic detection

`_detect_attention_impl` (`halo/models/attention/selection.py`) takes `preferred_flash_impl`, which only looks at the compute-capability major:

1. On `major >= 10` (Blackwell SM100/SM103), it uses `flash_attention_4` if `flash_attn.cute` can be imported. Otherwise it falls back to `flash_attention_2`. If the build is present but not usable, it warns before falling back.
2. On `major == 9` (Hopper), it uses `flash_attention_3` if `flash_attn_interface` (or else `flash_attn_3`) provides the varlen kernel. Otherwise it falls back to `flash_attention_2`.
3. On `major == 8` (Ampere, Ada), or if an exception is raised, it uses `flash_attention_2`.
4. On `major < 8`, it uses `sdpa` (`supports_flash_attention`), because FA2 raises on these GPUs in its first forward. If the model is softcapped or has sinks, the fallback chain also skips FA2 there and moves on to `flex_attention`. If you pin `flash_attention_2`, it is used and fails there with FA2's own error message.

The detection above, the sink probe and the FA4 warm-up all resolve their kernel through `flash_kernel(attn_impl, varlen=...)`, which keeps one module table, in the dispatch order of transformers. FA3 is imported through `flash_attn_interface` first, and FA4 is only imported after `ensure_fa4_kernel_cache_env`. If a build does not have the entry point, it is considered to be absent.

Context parallelism also uses `flash_kernel` to resolve its kernel, trying `preferred_flash_impl` under its FA4 flag, and then falling back to FA2 ([above](#supported-backends)). The trainable-sink rescale imports `flash_attn.cute` directly.

`major >= 10` also matches consumer Blackwell, which is compute capability 12.x (RTX 50-series). It is not a supported target. The SM100 kernels in `flash_attn.cute` do not run on it, and the images are built for B200/B300 and H100/H200.

A flash label only runs the build that the image installs. If a label's package does not import, transformers
replaces it with a build from the kernel hub, which the `kernels` package downloads and runs when the model is
built. This would happen for every label on a CPU host, and for `flash_attention_3` on Blackwell.
`ensure_local_flash_builds` runs when `selection.py` is imported and maps each label to itself, so any model
build in the process raises instead and tells you which package is missing. An `org/repo` kernel-hub label is
also refused before the build, by `resolve_attn_implementation`.

`resolve_attn_implementation` then applies the model-level overrides below, as well as one that depends on
precision. Flash kernels can only be used in half precision, so in fp32 any `flash_attention*` is replaced
with `flex_attention` if the model has sinks or an attention softcap, and with `sdpa` otherwise. Context
Parallelism raises in fp32, since it uses FlashAttention for attention unconditionally.

The Blackwell image ships both FA2 and FA4, and they share one namespace. FA2 is the top-level `flash_attn`,
inherited from the base image, and FA4 is `flash-attn-4` 4.0.0b37, which is the `flash_attn.cute` submodule.
FA4 is the production default. The profiling benchmarks leave `--attn_implementation` unset, so they also
run FA4 on Blackwell. The Hopper image ships FA2 and FA3.

transformers can natively dispatch `flash_attention_4`, which uses the `flash_attn.cute` submodule. It
supports causal attention, sliding-window attention, sinks passed through `s_aux`, softcap and varlen. FA4
only serves a softcap on the dense call. The varlen kernels are not validated with one, so the varlen entry
point refuses a softcapped call (see Gemma 2 27B below). 4.0.0b37 is a beta release of FA4, so you should
validate accuracy-sensitive runs.

## FA4 vs FA2 vs SDPA on Blackwell

The tables in this section and the [backend benchmark](#backend-benchmark) were measured with Halo 1.1.0 or earlier, that is, before FA4 4.0.0b37. The 4.0.0b37 numbers quoted under [Model-specific handling](#model-specific-handling) are from 1.2.0.

FA2 is an SM80-style kernel that is not tuned for Blackwell. FA4 is the Blackwell-native kernel, which is implemented in the CuTe DSL. The isolated attention kernel runs 3.6 to 3.9x faster on FA4 than on FA2. In a microbenchmark at B2×S8192×H32×D128, the forward went from 2.71 to 0.70 ms (3.9x) and forward plus backward went from 10.9 to 3.0 ms (3.6x). Both kernels match an fp32 SDPA reference to about 2e-3, which is the bf16 floor, for both MHA and GQA and for head_dim 64 and 128.

The improvement to the whole step depends on what fraction of the step is attention, which goes up with sequence length, because attention is O(seq²) and the rest is about O(seq). Here are tok/s/GPU for Qwen3-4B-Instruct-2507 with GC and Liger on and batch size 1, averaged over two runs on the Blackwell image. Every cell ran on the same B300. Across runs, numbers are consistent within 1.1%, except for flex at 4,096 (7.9%):

| SeqLen | FA4 | FA2 | SDPA | flex | FA4/FA2 |
|--------|-----|-----|------|------|---------|
| 4,096 | 23,614 | 19,920 | 25,733 | 20,147 | 1.19× |
| 16,384 | 23,139 | 12,282 | 23,112 | 16,167 | 1.88× |
| 32,768 | 17,504 | 7,497 | 17,047 | 10,607 | 2.33× |

At 4k and batch 1, attention is a small share of the step, so FA4 is close to FA2 (1.19×). The gap grows as the sequence length increases, reaching 2.3× at 32k.

SDPA runs a Blackwell-tuned cuDNN kernel here. It is 9% faster than FA4 at 4k and within 3% of it from 16k on, so it is a fine fallback for plain dense models.

flex is slower than both FA4 and SDPA at every length. It is on par with FA2 at 4k (within its own 7.9% run spread) and faster than FA2 from 16k on.

On a sparse MoE, most of the step is spent on expert work and waiting for the busiest rank, so the faster attention kernel only improves end-to-end throughput by 17%. gpt-oss-20b at `ep8` runs at 12,382 tok/s/GPU on FA4 and 10,627 on FA2 (1.17×), each a median of 2 runs on 8× B300 (Blackwell image) with 16,384-token rows, batch 1 and GC on. The FA4 number is the 16,384-token row of the `ep8` sequence sweep in [Throughput Benchmarks](throughput-benchmarks.md). FA4 is the production default for gpt-oss SFT. SDPA also dispatches once sinks are reset, but it lacks FA4's native handling of sinks, sliding windows and softcaps.

The EP and long-context throughput tables are in [Throughput Benchmarks](throughput-benchmarks.md), and their runs use the FA4 default.

## Model-specific handling

`load_distributed_model` handles all of this automatically.

**Nemotron-H** goes through FA4 on both towers on Blackwell and through FA3 on Hopper, where the text-only Lightning has run. Where neither imports, it uses FA2. Both towers call the varlen kernel. The text tower is causal, with 32 query heads and 2 KV heads at head_dim 128, and runs over packed documents and padded rows. The Radio vision tower is non-causal, with 16 heads at head_dim 80, and runs over the images of a batch. The warm-up compiles the calls of both, as it does for any non-causal tower on FA4.

At 8,192 text tokens, a call takes 2.2 ms on FA4 and 6.3 ms on FA2. A vision block under checkpointing takes 7.3 ms and 18.8 ms at 13,322 vision tokens. Both calls are checked against eager, through the real modules, in `tests/gpu/kernels/test_nemotron_attention_kernels.py`.

**Muse Glimmer** uses FA4 on Blackwell and FA3 on Hopper, or FA2 where neither imports. The attention is causal, with 32 query heads and 2 KV heads at head_dim 128, and 3 of every 4 layers have a 2,048-token window. The weightless q/k norm and the query scale are applied before the kernel is called.

On a B300, `tests/gpu/kernels/test_fa4_gqa_ratio.py --heads 32 --kv-heads 2` runs FA4 at this head geometry, without a window, and compares it against fp64. `tests/gpu/data/test_family_packing_isolation.py --family muse_glimmer` passes on both FA4 and FA2. On one release row, across its 52 layers, the dq, dk and dv from FA4 are as close to fp64 as those from FA2, with and without the window. No backend gives a stable gradient for a single row in bf16, and that includes exact attention ([Muse Glimmer → Known limits](../models/muse-glimmer.md#known-limits)).

**GptOss** (attention sinks):

1. Disables transformers' auto-fallback to `vllm-flash-attn3`. By default, transformers re-routes GptOss FA2 and FA3 requests to `kernels-community/vllm-flash-attn3`, a package of SM90-only binaries that it downloads from the Hub via the `kernels` package. `ensure_gpt_oss_local_flash` runs once when `halo/models/attention/gpt_oss_sinks.py` is imported, which is the first thing every Halo load path does. Every GptOss model built in the process then uses the local flash build, including the one in a reward-model scorer or a sentence-transformers backbone.
2. Applies the run's sink policy (`halo/models/attention/gpt_oss_sinks.py`). See [GPT-OSS → Attention sinks](../models/gpt-oss.md#attention-sinks) for the policies (neutralized, live and frozen, trainable) and what each of them refuses.
3. Runs variable-length RL (async GRPO) on FA4 one row at a time, through a dense forward (`_dense_last_hidden_state`). RoPE positions are therefore exact, and every rank performs the same number of collectives (`rows_forward_densely`).

    The dense kernel is seqlen-invariant, so this path can feed each row to the model on its own, trimmed to its real contiguous span, with `attention_mask=None`. RoPE positions are then `[0, len)`, and the log-probs are bit-identical to the ones on the unpadded forward. The trim is mandatory on FA4 and for the [row-position families](../training-methods/grpo/offline.md#row-positions). At `per_device_train_batch_size: 1`, `rows_forward_densely` trims on any other attention path too, but only because it is cheaper there ([Chunked log-probs](../training-methods/async-grpo/performance.md#chunked-log-probs)).

    Each rank counts the forwards it needs, and the counts are all-reduced to the maximum. A rank with fewer rows adds tied dummy forwards up to that maximum. Every row, including the padding, stays connected to the loss, so all ranks issue the same sequence of collectives in the forward and the backward. Autograd would prune the backbone backward of a disconnected row, and the FSDP/EP gradient collectives would desync across ranks.

For a sinks model, `select_supported_attn_implementation` starts with the requested backend. After that it goes through `flash_attention_4` when the sinks are live, `flash_attention_3` on Hopper if the build imports, `flash_attention_2`, `flex_attention`, SDPA only if the sinks are reset, and `eager`. If the sinks are live, any candidate that would drop them is filtered out.

For SFT with the sinks reset, you can explicitly pass `attn_implementation='sdpa'` and it is kept, since the column that SDPA drops is `exp(dtype.min)=0`. `install_sdpa_for_reset_sinks` makes this work by flipping `_supports_sdpa`.

With the sinks live, `select_supported_attn_implementation` only admits the backends that carry them: FA4 (through `learnable_sink`), FA3 with `s_aux` (Hopper), `flex_attention` and `eager`. If you request `flash_attention_2` or `sdpa`, it raises ([why](../models/gpt-oss.md#attention-sinks)). The FA3 build in the Docker Hopper image does not have `s_aux`, so live-sinks runs on Hopper use `flex_attention` or `eager`.

`_attn_impl_handles_sinks` probes the kernel in the module that transformers dispatches to, `flash_attn_interface` first and then `flash_attn_3` for FA3, and reads the capability off the signature of that function, so a flash-attn upgrade that adds sink support is picked up automatically.

The probe looks at the varlen entry point, which is the default in `flash_kernel`. transformers does the same. It builds its per-argument capability map from `_flash_varlen_fn` alone and applies it to the dense call too, so an argument that is only accepted by the dense signature, such as a sink, would never be passed on.

The resolver reads the `SinksPolicy` of the run and records its reset verdict on the config instance. The nested EP, CP and lazy-loader re-validations don't pass a policy, so they read the record and enforce the same matrix. When you build from scratch, there are no pretrained sinks to neutralize, so the model resolves as live sinks.

**Gemma4** runs its full-attention layers with `global_head_dim=512`, and FA2, FA3, FA4 and cuDNN SDPA all reject a head_dim above 256. The limit is 256 for FA2 and 128 for cuDNN on cu13, and FA4's SM100 kernel overflows tensor memory and asserts in `flash_fwd_sm100`. Math SDPA is not an option either, since it materializes `[B, heads, S, S]`. At 32k that is 64 GB per layer, and you run out of memory.

For that reason, the loader redirects any FlashAttention implementation, whether auto-detected or supplied by the caller, to SDPA if the widest head of the model is over 256 (`has_head_dim_beyond_flash`, based on the per-layer `head_dim`). `patch_sdpa_for_wide_heads` then forces the mem-efficient kernel, the only SDPA backend that supports head_dim=512, and sets `transformers.integrations.sdpa_attention.use_gqa_in_sdpa → False` so that KV is repeated manually.

With only this path (`HALO_FLEX_SLIDING=0`), Gemma4 32k `ep8` peaks at about 155 GB per rank (Halo 1.1.0 or earlier). On CUDA, the model itself is built with `sdpa_flex_sliding`, which moves the sliding and short-context global layers off this kernel ([Gemma 4](../models/gemma4.md)).

**A tower that refuses the run's label**: transformers passes a string label to every sub-model, and if any of them refuses it, the build fails. `Gemma4AudioModel`, the audio tower of Gemma 4 E2B and E4B, is one such tower, because it only accepts eager. To get around this, when a tower's class refuses the run's label, each build (`from_pretrained_verified` and the meta shells) passes a per-sub-config label instead (`resolve_build_attn_implementation`). The text and vision towers get the run's label, including `sdpa_flex_sliding`. The refusing tower is left unpinned and builds on its class default, which is eager for the audio tower. In the same way, a pinned `flex_attention` on LFM2-VL builds its SigLIP2 tower on SDPA.

The text sub-model always gets the run's label, so if a decoder refuses it, the build still fails. A resolved flash label never reaches a refusing tower, because `declares_flash_attention` moves the whole model off flash first (LFM2-VL, below).

**Qwen3.5 / Qwen3.6 / Qwen3-Next** train on FA4 in every script, on its head_dim-256 path. For a 256-wide query/key head, that means FA4's general SM100 forward kernel and a dedicated head_dim-256 backward. `uses_fa4_dedicated_head_dim` detects that width, and also counts MLA's `qk_nope_head_dim + qk_rope_head_dim`. The flash path in transformers pads a narrower value head up to the query/key width. Qwen3.5's partial-rotary `torch.cat` hands over strided q/k, and this path handles them as they are (below).

The deterministic mode of the dedicated backward is not validated here. You request it with `FLASH_ATTENTION_DETERMINISTIC=1`, or through `full_determinism`, which sets the variable when the config is parsed, before SFT's row plan and the model load. If the model has head_dim 256 and FA4 would otherwise train it (`supports_fa4_backward`), such a run falls back from FA4 to SDPA. Under Context Parallelism it falls back to FA2, which is the kernel the Ulysses path then runs. It also falls back to FA2 on SFT rows that hold several documents (below).

SFT rows that hold several documents (`packing` and `padding_free` rows) load FA2 where you would get little gain from FA4 on them, or where you would otherwise end up with SDPA (see `default_training_rows_attn_implementation` in `halo/entrypoints/model_setup.py`).

The first case is the GatedDeltaNet families. If you do not set `attn_implementation` and the GPU would otherwise use FA4, then their multi-document rows use FA2, even in a deterministic run. The rule is keyed on `uses_fa4_dedicated_head_dim`.

FA4 only gives a 2.9% speedup on their packed rows at 16k and 4.6% at 32k, and the threshold for changing the default is 5%. The numbers are from Qwen3.5-35B-A3B `ep8` packed SFT on B300 with FA4 4.0.0b37.

Outside of `full_determinism`, you can still pin FA4 to keep it on these rows. The request for FA2 logs the reason and names that pin.

The second case is `full_determinism`, on every model the run demotes off FA4 (`is_fa4_demoted_by_determinism`), and it applies even when you pin `attn_implementation: flash_attention_4`. SDPA runs such a row as one dense `[L, L]` mask and repeats K/V for each query head, while FA2 consumes the `cu_seq_lens` that the collator already emits. A one-step packed Qwen3.5-35B-A3B `ep8` run took 367 s with SDPA and 162 s with FA2.

If you don't use `full_determinism`, unpacked rows stay on FA4. It runs them at 1.18× FA2 at 16k and 1.33× at 32k, on the same model and FA4 release (one round). In a deterministic run, padded rows of one document stay on SDPA.

FA4's head_dim-256 path accepts strided q/k/v as they are (Dao-AILab/flash-attention#2670), and they come to it in several layouts.

A forward pass with the KV cache on leaves k and v in a head-major layout on every family, and Qwen3.5 leaves q and k in a head-major layout before the flash transpose, through the `torch.cat` of its partial rotary. In MLA, the value is a slice of a fused K/V tensor. With the Ulysses all-to-all at batch size 1, q, k and v are all slices of the one buffer it receives, and their token stride is the sum of their widths.

`tests/gpu/kernels/test_fa4_hd256_strided_inputs.py` holds the output and gradients of this path on the above layouts to the error of FA2 against fp64, and `test_fa4_hd256_family_parity.py` does the same for each head_dim-256 family.

The resolver keeps Gemma 2 and Gemma 3 at head_dim 256 off this path, as the dedicated head_dim-256 backward in FA4 asserts against softcap and sliding-window attention. GLM-4.7-Flash is also kept off it, as described in the next paragraphs.

**Gemma 2 / Gemma 3 at head_dim 256 (Gemma 2 2B/9B, Gemma 3 1B)** fall back from FA4 to FA2 automatically (`fa4_dedicated_kernel_refusal`). This check runs before the deterministic-backward fallback, so a `full_determinism` run also falls back to FA2.

FA4 can only train a 256-wide query/key head with its dedicated SM100 2-CTA backward kernel, which asserts on a softcap (`attn_logit_softcapping` in Gemma 2) and on a window (the sliding layers in Gemma 3, once a row is longer than the window).

The check looks at the query/key width (`uses_fa4_dedicated_head_dim`, including MLA's `qk_nope_head_dim + qk_rope_head_dim`), the softcap and the declared `layer_types`, not the family. Gemma 2 27B, which uses head_dim 128, keeps FA4, because FA4's general kernel handles both a softcap and a window. A head_dim-256 model that has neither also keeps FA4.

**Gemma 3 4B, 12B and 27B** are multimodal `Gemma3ForConditionalGeneration` models, with `model_type: gemma3`. A flash kernel would drop their bidirectional mask over image tokens. That is why transformers 5.26 declares their classes without flash support. Every row on every GPU therefore resolves to SDPA. A pinned flash label also falls back to SDPA, with a warning. On CUDA, the model is built with [`sdpa_flex_sliding`](#sliding-window-and-wide-head-layers-on-sdpa).

You can set `packing`, but `padding_free` is refused, because it requires a varlen kernel. `text_only_model` is also refused for `gemma3`, because the CausalLM mapping in transformers names the multimodal class itself. The flash path described above is only taken by the text-only `Gemma3ForCausalLM` checkpoints, such as the 1B.

**GLM-4.7-Flash (GLM-4 MoE Lite)** is kept on FA2 on Blackwell, as a precaution, in every run. This includes a run that pins `flash_attention_4`, a deterministic run and a run with Context Parallelism.

The model has multi-head latent attention, with a query/key head 192 + 64 = 256 wide and a value head 256 wide. The rule in `fa4_dedicated_kernel_refusal` is keyed on a `kv_lora_rank` latent with a query/key head of that width (`has_latent_attention`), whatever the family.

The precaution is based on a training result on FA4 4.0.0b16, not on a kernel defect. On FA4's dedicated kernel (contiguous q/k/v), the step-2 gradient norm of a run was about 4x that of FA2, with a heavy tail in about 20 tokens of one document, even though the kernel matched FA2 on the run's own tensors.

No run measures the shipped 4.0.0b37 on this model, so the demotion is kept. Latent attention at other widths (Mistral4, with a 128-wide query/key) is not affected and keeps FA4's general kernel.

**Gemma 2 27B (head_dim 128) on varlen rows**: FA4's varlen kernels are not validated with a softcap, so a softcap keeps the model off them (`fa4_varlen_refusal`). Every training batch reaches those kernels unless it is one unpadded row. Packed and padding-free rows hold several documents, and transformers unpads any batch that has a padding token, so a batch of more than one row reaches them too (`rows_reach_varlen_kernel` in `halo/data/collators/collator_rules.py`).

The scripts have to decide this before the model is loaded, because the resolver does not see the rows. When the YAML pins nothing, SFT, self-distillation and the embedding backbone that the parallel loader loads request FA2 for a softcapped model on such rows (`default_training_rows_attn_implementation`). An fp32 run takes `flex_attention` instead. A pre-processed corpus is judged as it was baked. The padded scripts request FA2 too (Padded workloads, below).

FA4's dense kernel does take the softcap, and to keep it you need one unpadded row per batch, i.e. `per_device_train_batch_size: 1` and no packing. `TrainingArguments` uses 8 by default. The SFT collators don't give a softcapped model's one-document rows a varlen set on FA4 (see [One-document batches](../data/collators.md#one-document-batches)).

Evaluation batches count the same way. So if a run evaluates (`eval_strategy` other than `no`) and `per_device_eval_batch_size`, which `TrainingArguments` also defaults to 8, is greater than 1, it uses FA2 too.

A reference takes the policy's request, so it uses FA2 if the policy was moved to FA2. The padded scripts share one request, and a softcapped teacher moves it like a softcapped student would.

SFT, self-distillation (the policy and a separate reference), teacher distillation (the student and the teacher) and the embedding parallel-loader path all refuse a pinned FA4 that the load would keep on such rows. They do this up front, before any weights are loaded, with an error explaining the remedy (`reject_fa4_varlen_training`).

Any other softcapped call that reaches FA4's varlen entry point, for example a pinned FA4 on the other padded scripts, raises in the forward pass, before the kernel is launched. `apply_family_patches` installs this check (`install_fa4_varlen_softcap_refusal`) on every FA4 load of a softcapped model.

**Attention logit softcapping (Gemma 2)**: SDPA is refused for any config that sets `attn_logit_softcapping`, whether it is requested or defaulted to, because the SDPA path in transformers never reads the softcap, which would mean you are silently training a different model. The validator then tries FA3 on Hopper, then FA2, then `flex_attention` (which applies the softcap as a score modifier) and finally `eager`. FA3 comes first on Hopper, because it is the architecture's own kernel, and if you ask for FA3, it stays and applies the softcap. In fp32, the validator skips both flash kernels.

**Ling 2.0 and Ring (`bailing_moe`, `bailing_moe_linear`)** run remote code that is based on the Llama flash template from transformers v4, which only knows about `flash_attention_2`, in its table, in its support flag (`_supports_flash_attn_2`, which is ignored in v5) and in the kernel it calls. `patch_remote_llama_flash_template` (defined in `halo/models/attention/remote_flash_attention.py`) is applied to every remote modeling module that is loaded via the remote-class funnel. It makes the auto-selected FA4 (or FA3) build and run varlen over packed documents. The remote file's own SDPA and eager masks ignore `position_ids`, so packing is refused there ([Bailing → Attention and packing](../models/bailing.md#attention-and-packing)).

**Ling 3.0 (`bailing_hybrid`)** ships with the v4 support flag, but doesn't provide a flash attention class.

Because of this, every flash attention label is refused at model build time. An unset label is also refused, except under the default of the padded scripts (see below). Set `attn_implementation: sdpa`.

The MLA mask in the model also ignores `position_ids`, the same as the SDPA path in Ling 2.0. As a result, packing is refused, and Ling 3.0 is trained on padded batches.

**DeepSeek-V4 (`deepseek_v4`)** is only supported in eager mode.

At `head_dim=512`, the model goes beyond the maximum supported by all FlashAttention kernels, which is 256. SDPA drops the learnable sink column, and the CSA and HCA compressors concatenate KV entries after the mask has been created, with no BlockMask resize. As a result, the model is marked as unsupported for all non-eager attention backends in transformers. `resolve_attn_implementation` overrides any requested attention backend and sets `attn_implementation="eager"` (`eager_only_attention` in the family spec).

There is no varlen path in eager mode, so the collator factory rejects `padding_free` ([Padding-Free Collator](padding-free-collator.md)). See the [DeepSeek-V4](../models/deepseek-v4.md) page for the rest.

**Qwen3.8-Flash-Next (`qwen4_exp`) and Qwen4-35B-A3B (`qwen4_moe`)**: Neither of these model class sets declares support for flash or flex attention, so you get SDPA as the attention implementation. Under `HALO_QSA_KERNEL=auto`, the sparse (QSA) layers use Halo's [block-sparse kernel](#block-sparse-attention-qwen38-flash-next) where it can run. Everywhere else, and always under `full_determinism`, they use the tiled path, which is masked SDPA per 128-query tile and has a memory cost linear in the row (see [Qwen3.8-Flash-Next](../models/qwen4_exp.md#attention-and-rows)).

**PaliGemma / PaliGemma 2 (prefix LM)**: The image and prompt tokens are allowed to attend to each other bidirectionally, and the trained tokens are masked causally. transformers builds the attention mask from `token_type_ids`, where 0 means prefix and 1 means suffix. It also sets `use_bidirectional_attention` on the text config if this is not set in the checkpoint, and no published checkpoint sets it. Because of this, each decoder attention module is built as non-causal, and attends to every token wherever no mask is materialized.

No flash kernel reads `token_type_ids`, so the resolver never selects one for this family, whether auto-detected or pinned (see `has_prefix_lm_attention` in `declares_flash_attention`). PaliGemma uses SDPA, and PaliGemma 2 uses `flex_attention`, because the softcap rules out SDPA. If you pin flex or eager, that is kept.

The collators for VLM training write the `token_type_ids` that put each row's trained tokens in the causal suffix (see [SFT → Vision-language models](../training-methods/sft.md#vision-language-models)). Every training load, though, also applies `apply_prefix_lm_causal_decoder`, which makes the decoder causal unless a mask says otherwise. So a batch without `token_type_ids` is still scored causally.

**GPT-Neo and Bark**: Their modeling files only list one flash class, FA2's. `resolve_attn_implementation` therefore refuses any other flash label, and also refuses an unset one, and tells you to use `flash_attention_2`. GPT-J and Falcon run the attention interface on transformers 5.26.

**`attention_dropout`**, or `attn_pdrop` if that's the name used in the config (GPT-2, which uses 0.1 by default, and GPT-J): transformers only passes `dropout_p` to FA2, so FA3 and FA4 would train without that dropout. Halo refuses to run a config with a non-zero value on those. GPT-2 at its default value needs `attn_implementation: flash_attention_2` or `sdpa`, or `model_init_kwargs: {attn_pdrop: 0}`. The parser refuses `attn_pdrop` as a top-level field.

**Live sinks** are read directly off the built model, regardless of family. If the backend drops them, as FA2 and FA3 do for Granite SWA, `verify_live_sinks_carried` refuses it.

**Padded workloads**: All scripts that forward right-padded batches (DPO, SMPO, KTO, teacher distillation, reward modeling, classification and the offline, online and environmental GRPO scripts) share the same default when `attn_implementation` isn't set (`default_padded_attn_implementation`). A value that you pin overrides it. On Blackwell, these scripts don't request anything, so the model loader makes its own pick, which is FA4 unless one of the demotions above applies. With head_dim 256, this gives FA4 for Qwen3.5/3.6, Qwen3-Next and Gemma 1, and FA2 for Gemma 2, Gemma 3 1B and GLM-4.7-Flash. PaliGemma and the multimodal Gemma 3 sizes never use flash (see above).

On Blackwell, this default keeps SDPA for a remote-code checkpoint, since the validator can't see the class of the checkpoint. (Bailing's class refuses any flash label at build time.)

A softcapped checkpoint of any width, whether it is the policy's or a teacher's, also moves the request off the loader's pick, because its padded batches would end up in FA4's varlen kernels. If the policy is softcapped, the request is FA2, which trains the softcap, or SDPA if no FA2 build imports. If it is a teacher that is softcapped, and the policy is not, the request remains SDPA, which the softcap turns into FA2 when the teacher is loaded.

For any other GPU, the request is SDPA, which a softcap turns into FA3 on Hopper.

Teacher distillation makes one request from both the student's and the teacher's checkpoint, and the DPO/KTO and GRPO references request the same thing as the policy.

If you are using `packed_microbatch_tokens` without setting an attention backend in the YAML, the online and environmental GRPO scripts plan their rows as packed ones instead (`plan_row_attention`, `packing=True`, evaluation batch size 1). They use FA2 for GatedDeltaNet decoders on Blackwell, and for models that `full_determinism` demotes off FA4. On Hopper they use FA3, and otherwise they use the loader's pick. If you set `reset_sinks: false`, they keep the loader's pick, because FA2 does not carry sinks.

The run is refused at construction if the resolved backend does not keep documents separate (i.e. anything other than varlen flash or Inkling 2's `inkling2_relative_flex`). See [Packed micro-batches](../training-methods/async-grpo/performance.md#packed-micro-batches).

Every padded script takes the default only when `reset_sinks: true` is set. With live gpt-oss sinks (`reset_sinks: false`), the model config is passed through untouched, because SDPA drops the sink column and the default would be rejected. Offline GRPO and SMPO also do not apply the default when CP is enabled. They leave an unset label to the loader, which selects FlashAttention, and Ulysses requires that.

SFT uses the auto-selected FA4. It uses FA2 for GLM-4.7-Flash, for a softcapped model and for the multi-document rows on the head_dim-256 GatedDeltaNet families (above). With packing, the batch takes the varlen path on the set that the packing collator builds, whose `max_length` is a host int. On FA4, the GRPO scorers forward each row densely over its real span (`rows_forward_densely`, under GptOss above).

The speedup of auto (FA4 here) over SDPA was measured with `benchmark_smpo_ep.py` on 8× B300 with Halo 1.1.0 or earlier (Blackwell image, mean of 2 runs). The gpt-oss-20b rows were measured in a separate run set. A batch with heavy padding is not measured, because the benchmark pads the rows close to `--seq`. The SMPO collator does not emit `input_ids`, so the tokens/s reported by the callback is a padded-length estimate. That is why the table uses step time:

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

Flash Attention is not included in `pyproject.toml`. It must be built from source against your PyTorch
ABI, but the prebuilt images have it, so you only need to do this on a bare host.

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

On Hopper (sm_90) with CUDA 13.2, `ptxas` hangs while compiling the 24 `flash_fwd_split_hdim*_*_sm80.cu` kernels. The Docker Hopper build works around this by replacing those kernels with throw-stubs (`docker/training/flash_attn_split_stubs_hopper.cpp`). For the dense and varlen forwards to use the one-split kernel, it also rewrites the two `/*num_splits*/ 0` arguments in `flash_api.cpp` to `1` and asserts that both were rewritten.

Without this change, the heuristic behind those two arguments would pick split-K at dropout 0 whenever `batch*heads*ceil(seq_q/64)` is below about `0.8*2*SMs`. That happens for an unpadded row of a few hundred tokens at batch 1, and for a decode step under GQA, which also uses split-K in the varlen call. The backward never uses split-K.

If you are building FA2 for Hopper outside of Docker on CUDA 13.2, you need to make the same two changes, or use CUDA 13.1.

Import FA3 from `flash_attn_interface`. `import flash_attn_3` also succeeds, but that doesn't mean the build
is functional.

transformers detects FA3 with `is_flash_attn_3_available()`, which requires `flash_attn_interface` to be part
of a distribution called `flash-attn-3`. The Docker Hopper build writes a `flash_attn_3` dist-info where the
install left none, and also writes a `flash_attn_3` re-export, so both import forms work. `flash_kernel` also
imports `flash_attn_interface` first, which is the same dispatch transformers uses.

If you upgrade PyTorch, the `.so` file is not ABI compatible with the new version, and you get an error like
`undefined symbol: _ZNK3c106SymInt...`. Rebuild it with `--force-reinstall`. If pip pulls in a different
version of torch as a build dependency, reinstall `torch~=2.11.0` from the cu130 index.

## Usage

You can pin the backend in your YAML config (`attn_implementation: flash_attention_2`). If you omit the field,
you get auto-detection and the model-specific handling above.

**Mask construction on flash.** A patch called `patch_transformers_packed_sequence_probe` (in
`halo/models/attention/backend_setup.py`) is applied by every flash load, in `apply_family_patches`.

Without this patch, transformers' causal and sliding-window mask builders probe `position_ids` for packed
documents whenever no padding mask is passed (`find_packed_sequence_indices`). The probe costs one device read
per mask, at the start of every forward, and `flash_attention_mask` then discards the packed mask that probe
produces.

The patch reads the mask interface off the registry per model, so a model on SDPA, eager or flex in the same
process keeps the probe that its packed mask needs.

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

SDPA and FA4 are tied for the lead on both models. They get about 11,080 tok/s/GPU for Qwen3-8B dense and
9,870 for Qwen3-30B-A3B MoE. flex takes 1.23 to 1.33 times as long as they do to run a step, and FA2 takes
1.42 to 1.57 times as long. Eager takes 6.55 times as long on the dense model and runs out of memory on the
MoE model.

The runs are forward and backward on B300 (compute capability 10.3), with 16,384-token rows, GC enabled and
BF16. Memory is the same across all of the working backends, because it is dominated by weights and
activations.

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

**flex_attention + FSDP2 NaN gradients (GptOss).** The loss starts out normal, but then it goes to 0 and `grad_norm` becomes NaN. This happens because transformers wraps `flex_attention` in `torch.compile(dynamic=False)` (`WrappedFlexAttention`) and the compiled backward produces NaN when GptOss sinks (plain `nn.Parameter`) interact with FSDP2's DTensor-wrapped LSE during the post-attention renorm.

`load_distributed_model` calls `patch_flex_attention_compile()` in `halo/models/attention/backend_setup.py` to bypass the compile wrapper when flex is the resolved backend and either EP is enabled (the compile path also deadlocks with EP's all-to-all on sequence-length recompiles) or the model is a sinks model that has `reset_sinks: true`.

The uncompiled flex uses torch's unfused path, which keeps the full fp32 `[B, heads, L, L]` score matrix for each attention call (about 16 GiB at GPT-OSS's 64 query heads and an 8,192-token row). Under EP, memory therefore limits the row length in the same way as with `eager` (bf16 scores, so about half).

**flex_attention gradient overflow on dense Qwen3.** On Qwen3-0.6B and Qwen3-8B, flex produces gradient norms of about 6e18, even on a single GPU with no distributed wrapping. The losses are fine, but this is a stability risk, so use the auto-detected flash backend for training instead. This is an upstream issue in PyTorch/transformers.

**FA4 first-use compile under multi-rank parallelism.** FA4 JIT-compiles each kernel the first time that it is used in the forward pass. On a single B300, compiling a single forward kernel took 2.4 s ([GPU Training Theory → The first call is slow](../reference/gpu-training-theory.md#the-first-call-is-slow)). When one rank misses the cache and compiles while the rest of the group reaches the next collective, the group deadlocks. That collective can be a TP `o_proj` all-reduce or an EP DeepEP dispatch.

`warm_attention_kernels`, which lives in `halo/model_loading/parallel/whole_model.py`, takes every rank through the rank-local compiles behind a single fence (`barrier_on_exit`), so the training loop only ever calls warm kernels. `load_distributed_model` calls it at the end, and so do the frozen reference and teacher loader, the embedding SentenceTransformer load and the model load that a trainer does from a path string (`resolve_trainer_model`). At `world_size == 1` it is a no-op, because there is no peer waiting on a compiling rank and each kernel compiles at its first call. It covers:

- `warm_fa4_kernels` (`halo/models/attention/backend_setup.py`), if FA4 is active, for each attention layer's own call (below; MLA's nope + RoPE query/key width) and each non-causal vision tower's.
- `warm_flex_sliding_kernels`, if the model runs `sdpa_flex_sliding` ([below](#sliding-window-and-wide-head-layers-on-sdpa)).
- `warm_inkling2_relative_flex_kernels`, if the model runs `inkling2_relative_flex` ([Inkling 2](../models/inkling2.md)).
- `warm_masked_matmul_kernels`, for the DSA layers of GLM-5 Next ([below](#masked-matmul-attention)).
- The fused dequant of [frozen expert banks](low-precision-moe-kernels.md#frozen-expert-banks).

[Tree packing](tree-packing.md) adds kernel variants, and it warms them behind the same fence (`warm_tree_attention_kernels`). The FA4 and tree warm-ups are best-effort: on failure, they log a warning on that rank, which then compiles the kernels as they are first used. A failure in any other warm-up reaches the fence, and is raised on every rank.

The FA4 warm-up runs for both entry points, the dense `flash_attn_func` and the varlen `flash_attn_varlen_func` over a two-document `cu_seqlens`. For each distinct call made by the model's attention modules, it runs every variant that FA4 keys a kernel on:

- **Row length.** The warm-up runs a row longer than the longest window (at least 512 tokens) and a row that is a single 128-row query tile, since a batch whose longest row fits in a single tile takes FA4's single-block backward.
- **Window.** The warm-up always runs a call with no window, since any row no longer than the window drops it. If the layer has a window, it also runs a sliding-window call.
- **Softcap.** If the layer passes a logit softcap (Gemma 2), the warm-up runs a call with that value, since FA4 hashes it into the kernel key. It only does this on the dense call, as a softcap stays off FA4's varlen kernels (see above). A softcapped layer therefore gets no varlen call from the warm-up.
- **Sink.** If the model has sinks, the warm-up runs without a sink, with a frozen sink and with a trained sink. Each sink is sized to the layer's number of heads. FA4 keys its forward on the sink. A trained sink reaches FA4 sink-less through its rescale, whose backward takes the log-sum-exp's gradient, and a Ulysses call passes no sink.
- **Gradient.** The warm-up makes one call without grad and then a training call. FA4 only writes the log-sum-exp for inputs that require a gradient, and keys the forward on that, so evaluation, a frozen reference model, the layers before the first trained layer and the first pass of a reentrant checkpoint all take a kernel of their own.
- **Backward packing.** The training call is run under each of the packing options FA4 supports for the backward. On SM100, FA4 packs the query heads of each KV head into a single tile in the backward pass when a per-call heuristic over batch, heads, lengths and SM count says so (and keys the backward, preprocess and postprocess kernels on that choice). No warm-up shape reliably triggers the choice, so the warm-up sets FA4's own override, `FLASH_ATTENTION_BWD_PACK_GQA`, to `0` and then `1` and restores the variable afterwards. A run that sets `FLASH_ATTENTION_BWD_PACK_GQA` to `0` or `1` warms only that choice.
- **Determinism.** Each call passes the `deterministic` flag that transformers passes to its kernels, which is `FLASH_ATTENTION_DETERMINISTIC` as set at the load (and read by `flash_attention_deterministic`), and which FA4's backward keys its kernel on. The Ulysses CP call passes the same flag ([Context Parallelism → Requirements](../parallelism/context-parallelism.md#requirements)).

The warm-ups both read that call from the module itself (`attention_calls` in `halo/models/attention/layout.py`). The number of query heads is whatever the module has, so under TP and Ulysses CP, each rank warms its own share of them. The number of KV heads is the module's GQA group count. The query/key width is MLA's `qk_head_dim` if the layer has one, and the value width is MLA's `v_head_dim`.

For the value, the FA4 warm-up uses the query/key width, as that is what the flash path in transformers pads it up to. The FlexAttention warm-up uses the value's own width. The window is what the module passes. If the module does not keep one (Mistral, Phi-3), it is read from the module's config. The softcap is also read from the module.

FA4 kernels are keyed on the query/KV head ratio, and a packed backward is also keyed on the number of KV heads. So if a model has different head counts per layer, each layer type gets a separate kernel. Step-3.7 has 64 heads on the full layers and 96 on the sliding layers, and its global `config.num_attention_heads` raises. Laguna has 48 heads on the full layers and 72 on the sliding layers, and its global count is the full layers'. Inkling also has a head count of its own for the sliding layers.

`tests/cpu/models/test_attention_warmup_geometry.py` checks that no model in the roster that declares flash support ends up dispatching a kernel that the warm-up skipped. After the warm-up, each model goes through transformers' flash path, doing a training step with and without `FLASH_ATTENTION_DETERMINISTIC=1`, a forward under `no_grad` and rows of one tile. For GQA models it also runs a row whose backward packs, a reentrant checkpoint, a trained sink and a Ulysses call.

`tests/gpu/kernels/test_attention_warmup_per_layer_heads.py` trains reduced models of Step-3.7, Laguna and Gemma 2 (Gemma 2 on its single-document rows) after the warm-up. No FA4 JIT cache or FlexAttention graph may gain an entry in that run, and no FA4 varlen call with a softcap may reach the kernel, including one from the warm-up.

`tests/gpu/kernels/test_fa4_warmup_variants.py` diffs the FA4 JIT caches on reduced 16-query/8-KV-head models with and without a window. It covers a training step, a `no_grad` forward, a reentrant checkpoint, a frozen first layer, rows whose backward packs and rows that take up a single tile, and a step with a trained sink on a reduced gpt-oss.

On one B300, warming up a 16/8-head model without a window takes 35 s cold, to compile 26 kernels, and 0.2 s when they load from the on-disk cache.

Two kinds of calls still compile at first use. The first is a forward whose longest row times the head ratio is at most 256, at a length the warm-up doesn't run. FA4 picks a single-stage or persistent schedule for those. The second is a varlen call over more than 256 documents. There, FA4 adds a batch-lookup table to its forward and backward keys.

The on-disk cache, which `ensure_fa4_kernel_cache_env` in `halo/kernels/jit_cache.py` anchors on `HF_HOME`, makes the compile a one-time cost across processes.

The same call turns on `CUTE_DSL_ENABLE_TVM_FFI` when the environment doesn't set it, and pins Liger's RoPE to Triton, because Liger's CuTe DSL RoPE kernel is wrong when that flag is on ([Liger → Kernel implementation](liger-kernels.md#kernel-implementation)).

The DeepEP `ElasticBuffer` dispatch/combine timeout is long (100 s), so it absorbs residual skew. FA2 is precompiled and unaffected.

**FA4 varlen `max_seqlen` (packed / masked batches).** A packed or attention-masked batch is unpadded into a `cu_seqlens` varlen FA4 call. transformers' `_process_flash_attention_kwargs` converts the 0-dim `max_seqlen` tensor to an `int` only under tracing. In eager mode, it passes a new CUDA tensor each step. On Blackwell, FA4 does not read any tensor bound on the host. However, it compiles its head_dim-256 varlen kernels differently for a host-int bound (a rectangular grid) and a tensor bound (a flat grid). The type of the bound determines the variant of the kernel that is used.

`patch_transformers_flash_varlen_int_seqlen` (`halo/models/attention/backend_setup.py`, applied by `apply_family_patches` on every FA4 load) converts `max_seqlen_{q,k}` to `int` at this boundary. Every call then uses the int variant that `warm_fa4_kernels` compiles, at the cost of one `.item()` per call on a masked batch. A packed flash row arrives with its varlen set already built on the host, by the packing collator ([Collators](../data/collators.md#collator-classes)) or, under pipeline parallelism, by each stage per microbatch ([PP packing](../parallelism/pipeline-parallelism.md#packing)). An SFT batch of a single unpadded document ([One-document batches](../data/collators.md#one-document-batches)) arrives that way too. In both cases, `max_seqlen` is already an int and is never read back by any layer, so the conversion only matters for the masked batches and the rows that arrive at attention without the set. `warm_fa4_kernels` also warms the varlen backward, so the first packed step is already compiled.

On any of the flash attention backends, the unpad set that the backend needs for a padded batch (the token indices, the `cu_seqlens`, the max length) is computed only once per mask, not once per layer. `patch_transformers_flash_unpad_memo` in `halo/models/attention/backend_setup.py`, which `apply_family_patches` installs on every flash-backend load, caches the set on the mask tensor itself, keyed on the mask's version counter, so a forward pass only computes the set once per mask kind, and the checkpoint recompute doesn't compute it again.

**cuDNN SDPA backward on Hopper ([pytorch/pytorch#196678](https://github.com/pytorch/pytorch/issues/196678)).** On SM 9.0, cuDNN versions before 9.26 produce a NaN in the query gradient of an SDPA call that passes an explicit mask, provided the key length is 64 mod 128 and the logsumexp of a query row is less than -ln(FLT_MAX) (about -88.7). The padded half of the last 128-wide tile of keys gets a score of 0 rather than -inf. A padded batch with more than one row can trigger this. You then see a NaN global gradient norm, and the step guard skips the step.

In a full run of ZAYA1-8B teacher distillation at 3 rows per micro-batch, under `lowp_precision: mxfp4`, this caused 489 out of 8,520 steps (5.7%) to be skipped. The first layer of that model places the padding queries near -90. torch 2.11.0 ships cuDNN 9.19. PyTorch has its own dispatch guard for this ([pytorch/pytorch#196861](https://github.com/pytorch/pytorch/pull/196861)), which comes with 2.15 and cuDNN 9.26.

`ensure_cudnn_sdpa_off_on_affected_hopper` (`halo/models/attention/backend_setup.py`) turns off cuDNN SDPA on SM 9.0 when the cuDNN version is older than 9.26. Flash and mem-efficient are left on, so masked calls use the mem-efficient kernel.

It is called by `apply_family_patches` on every model load, regardless of the attention label on the model. That's because DSA layers, QSA tiles and flex-sliding's fallbacks all end up calling SDPA under other labels, and the padded scripts default to `sdpa` on Hopper.

The PyTorch guard refuses cuDNN on each affected call, while this flag disables cuDNN for all SDPA calls on the same device and cuDNN bound. It logs once and says which cuDNN lifts it.

Blackwell keeps cuDNN SDPA, because its SM100 backward is finite at these lengths and it is faster than FA4 at 4k ([FA4 vs FA2 vs SDPA](#fa4-vs-fa2-vs-sdpa-on-blackwell)).

`tests/gpu/kernels/test_cudnn_sdpa_hopper_guard.py` tests the guarded dispatch against an fp64 reference at key lengths 640, 704, 768 and 1472, with forced cuDNN as the control. It only compares dQ outside of dimension 0, because the construction makes the true gradient in dimension 0 zero and every bf16 kernel returns rounding noise there.

On H200 (cuDNN 9.19), a 100-step run with cuDNN SDPA on skipped steps 2, 28, 33, 46, 47, 50, 54, 56, 73, 94 and 100 and took 242.9 s. The same run under the guard skipped nothing and took 231.1 s (one run each). The run was ZAYA1-8B teacher distillation at 3 rows per micro-batch, 2 micro-batches, EP=4 on four GPUs.

The masked kernel alone is slower on mem-efficient. At 3 right-padded rows, 8 heads of 128, bf16, forward and backward, it is 1.1x slower at 1,000 tokens (0.60 against 0.54 ms). At 2,000 to 8,100 tokens it is 2.2 to 2.3x slower (1.72 against 0.79 ms, 6.45 against 2.85 ms and 26.35 against 11.40 ms). A step at these lengths does not show that difference.

## Blackwell notes

For vLLM on B200, set `VLLM_ATTENTION_BACKEND=FLASH_ATTN` where FlashInfer JIT-fails on compute capability 10.0 ([Online GRPO](../training-methods/grpo/online.md#vllm-on-blackwell-b200)).

## Masked matmul attention

The DSA layers in GLM-5 Next use a boolean `[B, 1, S, S]` mask, and each query attends to about 1,900 keys, at most 2,051. Flash kernels refuse this mask, so stock SDPA is used for these layers.

On Blackwell, stock SDPA uses torch's mem-efficient kernel, which is a general kernel that computes a score for every key in the row. Hopper is the only architecture where cuDNN handles this head width, so stock SDPA uses cuDNN there, or mem-efficient if you're on a cuDNN before 9.26 ([Known issues](#known-issues)).

By default on Blackwell and Hopper, `apply_family_patches` replaces the `sdpa` slot on `modeling_glm5_next`'s own `AttentionInterface` instance, which is the local override transformers documents, with `masked_matmul_attention` (`halo/models/attention/masked_matmul.py`). The name in the config stays `sdpa`, so this leaves the mask, selection, warm-up and layout code that reads it untouched. A tree registry installed later wraps this instance.

- **The forward** calls the mem-efficient kernel of SDPA, `torch._scaled_dot_product_efficient_attention`, directly without any flag to select a backend. It runs on one batch row and one tile of queries at a time, over the keys for that tile and the tile's part of the mask, passed as an additive bias. It runs with gradients disabled inside the autograd function, so it does not record its own backward. It returns the output and the log-sum-exp for the tile, both of which are zero for a query that has no keys.
- **The backward** replaces the one that kernel would use. It recomputes the fp32 scores for each tile, and it uses the closed form that FlashAttention and tree sparse attention also use, `d_scores = probs * (g @ v^T - sum(g * out)) * scale`, `d_q = d_scores @ k`, `d_k += d_scores^T @ q`, `d_v += probs^T @ g`. The GEMM itself accumulates `d_k` and `d_v` in fp32. If an input is frozen, the products that only its own gradient needs are skipped. The backward saves `q`, `k`, `v`, the mask, the output and the log-sum-exp, but not the scores. A single Triton launch per tile, in `halo/kernels/masked_softmax.py`, converts the scores, `g @ v^T`, the mask, the saved log-sum-exp and `sum(g * out)` into 16-bit `probs` and `d_scores`, because separate element-wise passes over every score would run at memory bandwidth. `warm_attention_kernels` compiles this kernel at load time, so no rank compiles it mid-step.
- **Tiles and keys.** `SCORES_PER_TILE` caps a tile at 2 GiB of fp32 scores. In the backward, a tile holds up to 6 GiB. A tile only scores keys up to the last key that any of its queries selected, which is read off the mask. So a mask can never make a tile lose a key, and a causal mask makes a tile only look at keys up to the end of the tile. A bf16 GEMM runs [4 to 9 times slower](../reference/gpu-training-theory.md#multiples-of-8) when either dimension of its second operand is not a multiple of 8, so tile widths and key counts are multiples of 8 (`GEMM_ALIGNMENT`), which adds at most 7 masked keys. The keys are the `N` dimension in `q @ k^T` and `g @ v^T`, and the inner dimension in `d_q`. The queries are the inner dimension in `d_k` and `d_v`. The last tile of a row is not aligned to 8, which costs less than 1%.
- **What goes to SDPA**: anything that isn't on CUDA, dropout, `output_attentions`, no mask, a non-boolean mask, a per-head mask, a KV cache (`q_len != kv_len`), differing query, key and value shapes, a head width that isn't a multiple of 8, a `DTensor` or other tensor subclass, differing dtypes outside of autocast, a dtype that the kernel doesn't have a build for, and calls that pass `position_bias` or a paged `cache`. The vision tower reads the same module name, but it doesn't pass a mask. Under autocast, the inputs are cast to its dtype, as they are in SDPA.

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

At 8,192 tokens, the step's peak shows the kernel's extra memory (1.79 GiB). It does not at 16,384 or 32,768, where another part of the step uses more memory. If memory matters more to you than speed, set `HALO_DSA_MATMUL=0` to keep stock SDPA.

## Block-sparse attention (Qwen3.8-Flash-Next)

A query in a QSA layer attends to the `block_topk` compression blocks that its indexer selected, which are each `compress_ratio` consecutive keys in its document, plus the keys after its last complete block.

`halo/kernels/block_sparse_attention.py` implements this as one Triton program per query token and K/V head. It loads the head's whole query group and loops over the selected blocks in tiles of keys, with the tail as one more iteration of the same loop. The softmax and the output accumulate in fp32.

In the backward, dK and dV are added into fp32 buffers using atomics, so the kernel is not deterministic. The forward and dQ are bitwise reproducible, but two backwards on the same inputs at the release's layout differ by one bf16 step in 0.02% to 0.05% of the dK and dV elements (at 512 and 4,096 tokens), so no run on this kernel replays itself. On the release cut down to four layers, two identical runs diverge at the first step's gradient norm, and a resumed run has losses that differ from the unbroken run by 9e-4 to 2.7e-3 within three steps (three runs).

If you need a run to replay bit for bit, keep QSA on the tiled path. `full_determinism` does this, along with the other deterministic kernels of the run ([Determinism](../parallelism/expert-parallelism.md#determinism)).

- **What it reads.** The kernel gets the block ids of the selection, a `[B, N, block_topk]` tensor with `-1` marking the unused slots, which is about 1 KB per token. It also gets `spans`, a pair of `(first, visible)` numbers for each query, which is another 8 B per token. The spans are derived from the documents in the query's row. The first number is the document's first unpadded key, and the second is how many keys the query sees. A query's valid slots form a prefix, the first `min(visible // compress_ratio, block_topk)` slots, so there is no need to store a list of keys per query. If a checkpointed layer is recomputed, it attends the cached selection, including the spans.
- **Shapes.** The kernel gets the number of query heads, number of K/V heads, head width, ratio and top-k from the module and its config. The head width needs to be a power of two, and be at least 16. The ratio also needs to divide the key tile and be less than it. The query group of a K/V head, rounded up to a power of two, times the head width, must not exceed 16,384 fp32 accumulator elements, which is the register budget. The key and value tiles, along with the fp32 copy of the value tile, have to fit in the device's shared memory. If a shape breaks any of these limits, `block_sparse_unsupported` returns the reason.
- **One compile per layout.** The kernel takes the row length, batch, strides and top-k as runtime arguments that Triton does not specialize, so it compiles once and serves every pack length. The warm-up is the one the family patch registered (`halo/models/kernel_warmups.py`). `finalize_loaded_model` runs it for the forward and backward of each layer layout, in bf16 and fp16, and for both block-id dtypes, rank-local and without a barrier. If a variant is not covered by the warm-up, it logs a warning the first time it is used. If the kernel fails to build for a layout at warm-up (Triton `OutOfResources` or a compile error), the layout runs the tiled path under `auto` and raises under `on`. The key tile, warps and stages per SM major are set in the `LAUNCH_CONFIGS` table (Blackwell's row; any other major uses `DEFAULT_LAUNCH_CONFIG`).
- **`HALO_QSA_KERNEL`.** `auto` uses the kernel where it can run and the tiled path elsewhere. `off` keeps the tiled SDPA path. `on` uses the kernel or raises a `ValueError` where it cannot run (not on CUDA, not bf16 or fp16, an unsupported shape, `full_determinism`). The tiled path is still the reference in the kernel's tests. On the real checkpoint, the kernel reduces the LoRA step time at 16k packed tokens from 28.95 s to 18.38 s (1.57×) at an unchanged peak. It also removes torch's mem-efficient backward, which is 22% of the off step's kernel time, from the profile ([Flash-Next kernel defaults](../models/qwen4_exp.md#kernel-defaults)).
- **Indexer.** The indexer scores many queries per matmul. `HALO_QSA_INDEXER_MIB` bounds a chunk of whole 128-query tiles by its fp32 scores. The operands are kept in fp32, as in transformers. If a query's k-th and next block have the same score, it is re-scored alone, so the exactly-tied selection does not depend on the chunk.

The LoRA path on `q_proj`, `k_proj`, `v_proj` and `o_proj` is plain autograd over the kernel's function, which returns dQ, dK and dV. Attention stays inside one stage and does not run any collective, so all that FSDP2, EP, ETP and PP stages see is a different autograd function. Tensor and context parallelism are still refused for this family.

`tests/cpu/models/test_qwen4_exp_qsa_kernel_dispatch.py` checks that the kernel's set of keys matches the tiled mask and the dense selection from transformers, and that the fp64 gather reference matches the tiled path. `tests/gpu/kernels/test_block_sparse_attention.py` checks the kernel against that reference, against the tiled path and against its own compile count.

## Sliding-window and wide-head layers on SDPA

If a model has sliding-window layers or a head wider than 256, and its run resolves to `sdpa` on CUDA, it is built with `sdpa_flex_sliding` (`halo/models/attention/sdpa_flex_sliding.py`). `has_sliding_window_layers` covers Step-3.7, Gemma 4 and the multimodal Gemma 3 sizes. It also covers Gemma 3 1B, Cohere2 MoE and Laguna's in-library classes, on a run that resolves them to `sdpa`. `has_head_dim_beyond_flash` covers Gemma 4.

`apply_family_patches` returns the label to every loader it patches. These are the policy loader, the frozen reference/teacher loader, the reward-model scorer and, with a pinned backend, an embedding SentenceTransformer load or a trainer's path-string load. Set `HALO_FLEX_SLIDING=0` to turn this off.

Plain `sdpa` stays in use for a class that transformers does not map at all. That is remote code, whose attention need not dispatch through the registry.

It is also used when every call would carry something the kernels here are not given. That is the case for sinks models (GptOss), for a config with `attn_logit_softcapping` (Gemma 2), and for a class that transformers does not declare backend-compatible (`is_backend_compatible()`), such as Inkling, which passes a dense relative bias on every call.

- **Masked causal layers** run compiled FlexAttention under a `BlockMask` built from the dense mask that transformers constructed. This applies to all sliding layers, and to any full layer no wider than 256 under a packed or padded mask. The layer stays on SDPA if a query/key or value head is narrower than 16, since Inductor's FlexAttention kernel does not take it. On SDPA, a layer computes every tile of the dense mask. Here, tiles that are outside the window or across documents are skipped, and causality, the window, packed-document isolation and padding all carry over from the dense mask.

  The keys allowed for each query in such a mask form one contiguous run, so the mask is reduced to two `[Q]` tensors, which hold the first and last key for each query (`key_intervals`, which reads it 256 query rows at a time). The kernel's mask function compares against those two tensors. It does not keep a copy of the dense mask, nor an index over the `[Q, K]` grid, whose flattened offset outgrows int32 past about 46k tokens. A mask in which some query can attend to a non-contiguous set of keys goes to SDPA.

  The block masks are created once per mask tensor and freed with it. All sliding layers in a forward, and their gradient-checkpoint recomputes, get the same mask tensor.
- **One compiled shape family.** Each batch row is run on its own, padded to a multiple of 128, always with a mask and with autocast disabled inside the kernel (under autocast, the inputs take the autocast dtype first, as SDPA's do). So fp32 parameters under bf16 autocast, where the fp32 rotary embedding promotes the queries and keys while the values remain bf16, still run the warmed bf16 graph and the 16-bit tiles. A call either records a graph with every input requiring grad, or runs under `no_grad`. If an input is left frozen, as by a LoRA that only adapts `q_proj`, it joins the graph as a detached leaf. Whatever the combination of lengths, batch sizes, grad modes and trained projections, the kernel therefore only compiles twice, once for a training graph and once for a forward-only graph.

  Dynamo guards on a batch of one, a tile-multiple length, grad mode, the dtype and `requires_grad` of each input, the autocast state and whether a block mask carries a mask tensor, so the calls are held to that one shape. If a rank compiles in the middle of a run, it stalls the other ranks in the next collective. Past Dynamo's recompile limit (8), FlexAttention runs unfused over the full score matrix.

  `warm_flex_sliding_kernels` compiles both graphs for each call that the model's attention modules make on FlexAttention, so no rank has to compile in the middle of a run. A call is determined by the number of heads (read off each module, since Step-3.7 and Laguna have different numbers of heads per layer), the query/key and value widths, the window and the `scaling` argument, which Dynamo also guards on. FlexAttention only takes that call, with the module's heads, its widths, its `scaling` and a mask over exactly the call's queries and keys. Any other call falls back to SDPA, with a one-time warning.

  Under tensor parallelism, `install_local_forward` stamps the TP shard count (`TP_OUTPUT_SHARD_SIZE_ATTR`) on each ungathered `colwise` projection. `colwise_gather_output` restores the full width, so it doesn't get the attribute.

  Because of this, `attention_call` reports the rank's share of the heads, and TP runs on `sdpa` (Cohere2 MoE, and dense Mistral, Cohere2 and Gemma 3 on HF-native TP) use FlexAttention on these layers.

  Dynamo also guards on deterministic-algorithms mode, and HF's `Trainer` enables that after the load when `full_determinism` is set. Each rank would then compile again the first time it runs a long masked call, and the other ranks would wait for it in the next collective.

  So if the warm-up ran (world size > 1), every trainer refuses `full_determinism` at construction (`reject_full_determinism_after_warmup`). You can set `HALO_FLEX_SLIDING=0` to run the model on plain SDPA instead, and then you can set `full_determinism`.

  For head_dim 256 with 16-bit inputs the tiles are chosen based on the GPU ([FlexAttention tiles by GPU](#flexattention-tiles-by-gpu)). For all other shapes, FlexAttention's default tiles are used.
- **Short masked calls.** If the query is no longer than the window, or no longer than one 128-token tile, the call goes to SDPA, since no tiles would be skipped. For a full layer over one unpadded document, there is no mask, and the layer keeps SDPA's causal kernel.
- **Causal global layers.** Matmul attention is used when SDPA only has its mem-efficient kernel available (head_dim above 256, or the flash backend is disabled process-wide, as the Gemma 4 loader does) and the scores saved for backward fit `MATMUL_GLOBAL_BUDGET_BYTES` (2 GiB). The logits are kept in fp32, as in mem-efficient SDPA, because the score GEMM takes the 16-bit inputs and writes fp32, at 16-bit GEMM speed. The output error against fp64 is 1.25x that of mem-efficient SDPA, and the query and key gradient error is half that of SDPA. With bf16 logits the output error would be 18x. These errors are for Gemma 4's global shape (bf16, `scaling` 1.0, RMS-normed 512-wide heads, unit norm weights, 1,024 tokens). Under autocast the GEMM uses the autocast dtype, as SDPA does. Without a mask the layer attends as SDPA does, causally from the first key, or to every key for a single query or an explicit `is_causal=False`. The budget is per layer, and without gradient checkpointing every global layer holds its share. At 4,096 tokens a Gemma 4 26B-A4B global layer saves 1.5 GiB against 0.13 GiB on mem-efficient SDPA, or about 7 GiB more across its 5 global layers.
- **Packed global layers past the budget** with heads wider than 256 use mem-efficient attention per document. The mask must allow every query to attend to exactly its own document, starting at the document's first token and going up to the query, like the mask transformers builds for a packed row. The documents' boundaries over all batch rows (`causal_documents`, read once per mask tensor) are then passed to the varlen form of the kernel SDPA uses for these heads. That form is `_efficient_attention_forward`/`_backward` with `cu_seqlens`, causal from each document's first query and key, and it visits only the tiles of each document. The KV heads are repeated for the query groups, the same way SDPA repeats them, and nothing is compiled. If the mask is anything else (a padded query, a bidirectional span, a window), the layer goes to SDPA, whose mem-efficient kernel computes all the tiles of the dense mask.
- **Everything else** goes to the implementation registered as `sdpa`. That includes bidirectional modules, dropout, float masks, `output_attentions`, and calls with sinks (`s_aux`), a softcap or a position bias.

`tests/gpu/kernels/test_flex_masked_layers.py` runs a tiny Step-3.7 on packed and padded rows, and a tiny Gemma 4 with 512-wide global layers past the budget on packed rows, and checks the loss and every gradient against the SDPA model. It also counts the path each call took (a padded row still uses SDPA for its global layers).

At the real attention shapes of Step-3.7 and Gemma 4, it checks that the output and input gradients, measured against a per-document fp64 reference, are within 1.5x the error of mem-efficient SDPA on the dense mask. The test also checks that packed documents are bitwise isolated from each other, and that nothing is compiled after the warm-up, including when an unsharded module is given half of its heads (it stays on SDPA).

`tests/cpu/models/test_attention_warmup_geometry.py` pins that contract down at Dynamo's level on CPU, and Inductor's own guards are left to the GPU tests. It traces the kernel on Dynamo's eager backend under `error_on_recompile`. On tiny Step-3.7, Laguna and Mistral, neither a packed row nor a single-document row traces a graph after the warm-up, whether it is trained or forward-only. Each row runs FlexAttention on exactly the layers it masks. For a packed row that is every layer, and for a single-document row only the sliding ones.

`tests/cpu/models/test_flex_sliding_masked_layers.py` checks the resolver over the tiny roster. It checks that the warm-up's calls are the ones a packed forward makes, and that each one is the call its module declares. It also checks that FlexAttention refuses any other call. That includes an unsharded module being given half its heads, another value width or scaling, or a mask over other queries or keys. A packed full layer's block masks must hold exactly its tiles, and only a document-causal mask may yield documents.

The same test checks that all the tiny models that the kernel serves produce the same loss and the same gradients as the SDPA model, on a packed row and on a right-padded batch longer than the window. That includes dense Mistral, which has a window from its config alone, Cohere2, which has NoPE full layers, and OLMo 3, which has q/k norm. Every layer in these models runs on uncompiled FlexAttention and reads each block mask the same way the compiled kernel does.

`tests/gpu/kernels/test_sdpa_flex_sliding.py` checks Gemma 4 and Mistral (a sliding window on every layer) against the SDPA model, on their loss and all their gradients, on packed rows longer than the window. It also checks rows of about 47.5k tokens against SDPA.

The test also checks that one warm-up is enough, so that nothing is compiled for later lengths, batch sizes, masks, grad modes, trained projections and autocast. It checks that no compile happens on a Gemma 4 forward and backward either, including with fp32 parameters under bf16 autocast. The block masks must be freed with their mask.

At Gemma 4's shape, the test also checks that the global layers' error stays within 1.5x mem-efficient SDPA's, that their saved bytes match the budget's count, that their unmasked calls match SDPA and that their score GEMM follows autocast. `full_determinism` must be refused after the warm-up.

## FlexAttention tiles by GPU

The two FlexAttention kernels that Halo compiles, `sdpa_flex_sliding` and Inkling 2's `inkling2_relative_flex`, take their tiles from `resolve_flex_tiles` (`halo/models/attention/flex_tiles.py`). It picks based on the GPU, never on the length, because a length-dependent choice would itself be a recompile guard.

Each kernel provides a set of tiles for compute capability 10.x, a larger set for any GPU with more than 99 KiB of shared memory per block, and a compact set for exactly 99 KiB. If there is some GPU above 99 KiB that cannot hold the larger set, that set also states the most shared memory it needs on any GPU. Any GPU that allows less uses the compact set. This way, FlexAttention's defaults are kept wherever they fit. If a GPU has less than 99 KiB, the first call raises and names the way around it.

| Shared memory per block | `sdpa_flex_sliding`, 16-bit at head_dim 256 | `inkling2_relative_flex`, 16-bit | `inkling2_relative_flex`, fp32 |
|---|---|---|---|
| 227 KiB, compute capability 10.x | tuned on SM100 | 32- and 64-wide backward tiles | FlexAttention's defaults |
| 227 KiB, SM90 | FlexAttention's defaults | 32- and 64-wide backward tiles | FlexAttention's defaults |
| 163 KiB, SM80 | FlexAttention's defaults | 32- and 64-wide backward tiles | a 64x32 forward tile, two stages |
| 99 KiB, compute capability 8.6, 8.9 and 12.x | torch's SM120 forward tile, a 32-wide backward | the same backward tiles and the forward tile 12.x defaults to (128x64, two stages) | a 64x32 forward tile, two stages |
| Less than 99 KiB | raises, naming `HALO_FLEX_SLIDING=0` | raises, naming `attn_implementation: eager` | raises, naming `attn_implementation: eager` |

Inkling 2's fp32 forward is the only larger set that some GPU above 99 KiB cannot hold. With its `score_mod`, the fp32 forward defaults for FlexAttention need up to 180,992 B on torch's SM8x tile, 172,672 B on SM90 and 10.x, and 131,712 B on 12.x. SM90 can therefore keep them. SM80 allows 166,912 B and the 99 KiB GPUs 101,376 B, so both use the 64x32 tile, which needs 82,304 B.

If a tile set needs more shared memory than the GPU allows, it fails the first time Inductor launches the kernel, with `No valid triton configs. OutOfMemoryError: out of resource: ... Required: ... Hardware limit: ...`. The byte counts here are cross-compiles with the image's Triton for each target at Inkling-2-Mini's attention (24 query and 8 KV heads of 128). In 16-bit, FlexAttention's forward default for `inkling2_relative_flex` needs 131,584 B on 8.6 and 8.9. At 99 KiB its compact set needs 98,560 B (forward) and at most 60,160 B (backward).
