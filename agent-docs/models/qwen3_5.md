# Qwen3.5 / Qwen3.6 MoE

Qwen3.5 and Qwen3.6 use their own class hierarchy, separate from Qwen3's (`Qwen3_5MoeForCausalLM`, `Qwen3_5MoeSparseMoeBlock`, `Qwen3_5MoeAttention`). Three things matter for parallelism: a sigmoid-gated shared expert, a double-width `q_proj` that fuses the query with a sigmoid gate, and a hybrid `layer_types` scheme that interleaves full attention with `Qwen3_5MoeGatedDeltaNet` linear-attention layers.

The [compatibility matrix](README.md#compatibility-matrix) lists support for each axis in its MoE and dense rows. Dense text towers have an [unpacked CP2 SFT path](../parallelism/context-parallelism.md#dense-hybrid-sft), while MoE hybrid CP is refused. Pipeline parallelism applies to the text towers only, with `text_only_model: true` on the multimodal checkpoints and `moe_balancing: none` ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

## Architecture

Each decoder layer is either full softmax attention or a linear-attention block, chosen by config, and both use the same MoE MLP path (`Qwen3_5MoeSparseMoeBlock`), with 256 routed experts at top-k 8 and one sigmoid-gated shared expert.

`Qwen3_5MoeTextConfig` builds `layer_types` from `full_attention_interval` (default 4), which makes every fourth layer full attention, so Qwen3.6-35B-A3B (40 layers) gets 10 full and 30 linear.

### Full attention (`Qwen3_5MoeAttention`)

| Feature | Detail |
|---|---|
| `q_proj` | Double-width `num_q_heads * head_dim * 2`, chunked into `(query, gate)`; output becomes `attn_output * sigmoid(gate)` before `o_proj` |
| RoPE | Only the first `head_dim * partial_rotary_factor` channels (default `0.25`) are rotated |
| Heads | 2 KV heads on every Qwen3.5 and Qwen3.6 MoE release (16 Q heads on 35B-A3B), which caps TP at `tp_size=2`; the dense 4B, 9B and 27B have 4 |

FlashAttention-4 trains this family on Blackwell through its head_dim-256 path, which takes the partial-rotary q/k as they are. A `full_determinism` run falls back to SDPA, and SFT multi-document rows use FA2 ([Flash Attention → Model-specific handling](../optimization/flash-attention.md#model-specific-handling)). The padded scripts (preference, reward, classification, teacher distillation, GRPO) use FA4 when attention is not pinned. Their shipped recipes pin `sdpa`, and the GRPO recipes pin `flash_attention_2`. The self-distillation recipe trains one row per batch, which FA4's dense kernel handles, so it leaves attention unset. The choice is based on the head widths, so Qwen3.6 and [Qwen3-Next](qwen3-next.md) resolve the same way. Qwen3.6 reuses the 3.5 classes and types (`Qwen/Qwen3.6-35B-A3B` declares `qwen3_5_moe` with a `qwen3_5_moe_text` tower).

On Hopper the standard detector picks FA3 when installed, else FA2.

### Linear attention (`Qwen3_5MoeGatedDeltaNet`)

Each of these layers is gated delta-rule recurrent attention, with a causal Conv1d along the sequence axis on the input. The fast path is gated on the `fla` and `causal-conv1d` imports, which are both pinned in `pyproject.toml` and installed in the images, so it is on by default.

The imports reach the layer through transformers' hub-kernel funnel, which resolves the package by attribute-walking a bare package import. `fla` exports nothing at its root, so upstream alone would silently capture the torch scan, which is much slower than the kernel.

`halo/kernels/hub_kernel_dispatch.py` imports the mapped submodule chain before decoration so the real kernel is captured, and warns when a capture still lands on the torch body with its package installed. That warning in a training log means the layer runs the slow torch scan.

transformers sends a CPU call to the torch body but refuses one that carries packed documents (`seq_idx`, `cu_seqlens`), so the dispatch handles such a call of the causal conv and of fla's chunked scans one document at a time. The `halo` package init re-decorates through the dispatch whatever a modeling module imported before `halo` already bound, so the order of imports does not decide which path a forward takes. GLM-5 Next's fla-backed KDA ops go through the same funnel and repair. With `USE_HUB_KERNELS` off, as the image sets it, the same init gives the modeling modules imported after it plain decorators, and a module imported before it keeps `kernels`' own. The `kernels` decorators turn each decorated function into a module and wrap each listed layer's forward, which makes every layer forward do extra host work. Only `kernelize` reads the wrappers, and that setting refuses it.

transformers 5.26 passes the gated delta rule the model's `linear_num_key_heads` query/key heads for `linear_num_value_heads` value heads and leaves the grouping to the kernel, which fla does from 0.5.0. fla 0.4 indexes key and decay by the value head and reads past them, so its forward is off by orders of magnitude and its gradients on key, decay and beta are NaN. The pin's floor is therefore 0.6.0.

On Blackwell, fla autotunes the delta rule's state kernel (`chunk_gated_delta_rule_fwd_kernel_h_blockdim64`, used by both the gated delta rule and KDA) only over its `num_warps=2` configs. This applies whether the kernel is reached through this funnel or through a remote-code module's own `fla` import. Under the image's Triton 3.6, the `num_warps=4` configs produce outputs and gradients that vary between runs and are incorrect at some positions, on packed (`cu_seqlens`) rows. On B300, they also do this on larger unpacked batches. `tests/gpu/kernels/test_fla_blackwell_autotune.py` pins this restriction, with a `num_warps=4` control that must still miss.

On Hopper, fla refuses its Triton kernel for the gated chunk backward (`chunk_bwd_kernel_dqkwg`) under Triton 3.4.0 to 3.7.0, including the image's 3.6, because Triton's SM90 codegen corrupts that kernel's `dk` and decay gradient. Triton 3.7.1 fixes it ([fla #640](https://github.com/fla-org/flash-linear-attention/issues/640)). The forward is not affected. fla tries its TileLang kernel first, which takes the call only when the `tilelang` package and a usable `nvcc` are present, the state is in the query's dtype and value heads are a multiple of key heads (the images do not install `tilelang`). Otherwise, it raises `Triton >= 3.4.0 and < 3.7.1 on Hopper GPUs produces incorrect results for gated chunk_bwd_dqkwg` at the first backward.

`apply_fla_launch_options` therefore registers a torch implementation of that one kernel as an fla backend (`halo/kernels/gated_delta_backward.py`), which fla tries after TileLang. It takes a call only where fla's own check would refuse the kernel, by reading the flags that check reads (fla sets these once at import, from device 0), so every other device keeps fla's Triton kernel. It keeps the kernel's casts and accumulates in fp32, one slice of 64 chunks at a time, and is slower than the kernel. Forced on a B300, where fla's kernel is correct, it ran a Qwen3.5-4B LoRA step on packed rows of 4,095 tokens in 0.435 s against 0.323 s for the kernel, 1.34 times as long, at the same peak memory. Over 30 steps it tracked the kernel's run within the spread of two kernel runs (one run each).

Rank 0 logs the substitution once per run when a model with GatedDeltaNet layers, or Ring's Lightning Attention-2 layers ([Bailing](bailing.md#remote-code-compatibility)), loads on such a device. `FLA_DISABLE_BACKEND_DISPATCH=1` bypasses every fla backend, this one included, so fla raises again, and the load warning then says the backward will raise. `tests/cpu/kernels/test_gated_delta_backward.py` checks it against autograd of the chunk forward and of the token-by-token rule, and `tests/gpu/kernels/test_gated_delta_torch_backward.py` against fla's kernel and the fp32 recurrence at Qwen3.5-9B's head shapes.

fla 0.6 computes the gradient of the decay `g` as the difference of two separately rounded dot products, so the gradient carries their rounding error, which is significant when the two nearly cancel. This happens under strong decay, which a tiny model at random init has throughout (`g` goes down to -21). In this case, the fp32 `A_log` and `dt_bias` gradients are 1 to 4 times their own norm away from an fp64 recurrence, and they change by percents when the input is changed by 1e-7. The rounding comes from Triton's default fp32 dot precision (TF32, 10 mantissa bits). With `TRITON_F32_DEFAULT=ieee`, the same `A_log` gradient is 5.0e-4 away from fp64 on fla 0.6.0 and 3.6e-4 on 0.4.2 (upstream report: [fla #1802](https://github.com/fla-org/flash-linear-attention/issues/1802)).

On released weights the effect is within the rounding of the dtype in bf16, but not in fp32. In fp32 the `A_log` and `dt_bias` gradients are up to 4.4e-2 and 3.5e-2 from fp64, while `q`/`k`/`v` stay within 2.2e-3. For an fp32 run set `TRITON_F32_DEFAULT=ieee`, under which the two stay within 4.5e-3 and 4.8e-3. The table shows the worst layer of one Qwen3.5-4B step on 2,048 tokens of text, with the calls of each of its 24 linear-attention layers replayed on a B300 against the fp64 recurrence:

| Gradient | bf16 | fp32 |
|---|---|---|
| decay `g` | 2.4e-2 | 2.0e-3 |
| `A_log` | 1.2e-2 | 4.4e-2 |
| `dt_bias` | 1.6e-2 | 3.5e-2 |
| `q` / `k` / `v` | 6.5e-3 / 8.4e-3 / 6.2e-3 | 1.4e-3 / 2.2e-3 / 1.6e-3 |

A test that compares fp32 gradients of two runs of a tiny model bounds `A_log`, `dt_bias` and `in_proj_a` apart from the rest (`tests/gpu/kernels/test_gated_residual_kernels.py`).

FLA's kernels for the q/k l2norm inside the delta rule and for the gated output norm (which the Liger spec installs) take `NB = cdiv(tokens × heads, 65536)` as an autotune-key constexpr their bodies never read. Each new value compiles and benchmarks every autotune config, and a new value comes every 2,048 tokens at Qwen3.5-35B-A3B's 32 value heads, to which q/k are repeated. The binaries and FLA's autotune picks persist in the Triton disk cache anchored on `HF_HOME`, so each value compiles once per volume, as for [Bailing's KDA kernels](bailing.md#remote-code-compatibility). Picks differ across fresh caches, and so does bf16 rounding ([Docker](../infrastructure/docker.md#baked-in-environment-variables)).

`HALO_FLA_L2NORM_FIXED_NB=1` ([Configuration Reference](../reference/configuration-reference.md#environment-variables)) keeps `NB` out of the l2norm kernels' key and launches them with a constant one, so one binary and one tuned config per width and dtype serve every row count. `finalize_loaded_model` then compiles and tunes it at the `head_k_dim` of each gated-delta-rule module of the model, on 65,536 rows. It leaves the gated output norm alone. A launch can then reduce in a different order than the per-bucket pick, moving its value by no more than fp32 rounding.

The torch fallback only matches the kernels on single-document rows: it takes neither `seq_idx` nor `cu_seq_lens_q`, so a multi-document row mixes through both the conv and the delta-rule scan, while attention stays isolated. The collator factory therefore refuses `packing` and `padding_free` for this family when either wheel is missing, and SMPO refuses its own `padding_free` the same way ([Document isolation](../data/collators.md#document-isolation-under-packing)).

The linear-attention layers do not need CP for memory: the recurrent state does not depend on `S`, per-layer activations are `O(B·S·d)`, and the Conv1d left-context is a 3-token state. The 10 full-attention layers (`num_heads=16, head_dim=256, num_kv_heads=2`) set the long-context limit. The 35B recipe trains on rows of 33K tokens, and rows of 65,536 at EP8 and 128k packed have trained on one node ([Throughput Benchmarks](../optimization/throughput-benchmarks.md)).

## Model loading

Qwen3.5 and Qwen3.6 ship as multimodal models. Their `model_type` is `qwen3_5_moe` (or `qwen3_5` for dense), and their top-level class, `Qwen3_5MoeForConditionalGeneration`, is registered under `AutoModelForImageTextToText`. `resolve_auto_model_class()` keeps the vision tower intact, and the config detection routes the load through `load_distributed_model`, which adds the processor on top (`halo/entrypoints/model_setup.py`). This gives the MoE VLM the same EP and TP support as a standalone causal LM, since `has_routed_experts` finds the experts in the nested `text_config`.

The class does not determine the data path. A text-only dataset on these checkpoints is still a text run, so you can use `packing` with the text SFT recipes below ([SFT — VLMs](../training-methods/sft.md#vision-language-models)).

The resolver looks up `model_type` alone, not `architectures`, so a `*-patched` checkpoint whose `config.json` declares the text-only `model_type` `qwen3_5_moe_text` is not in the mapping and falls back to `AutoModelForCausalLM`, which drops the vision tower. Regenerate it through the resolver.

## EP layer

`EPQwen3_5MoELayer` (`halo/distributed/expert_parallel/families/qwen3_5.py`) replaces `Qwen3_5MoeSparseMoeBlock`. It uses `Qwen3_5MoeTopKRouter` for softmax top-k routing. The shared expert (`Qwen3_5MoeMLP`, sigmoid-gated output) runs locally on every rank and is combined with the routed-expert output after the DeepEP combine. The routed experts use the fused `gate_up_proj [E, 2M, H]` and `down_proj [E, H, M]` layout, sharded along the expert dimension, with SwiGLU and, on SM90+, grouped GEMM. On B300, `moe_backend: mok` runs the routed experts and their exchange on Mixture-of-Kittens' fused kernels instead of DeepEP and the grouped GEMMs, leaving the shared expert on this path ([Mixture-of-Kittens backend](../parallelism/expert-parallelism.md#mixture-of-kittens-backend)).

The EP layer re-derives selection from the router's own logits. It takes the top-k of the bias-adjusted probabilities and the gate weights from the unbiased renormalized softmax, so a zero bias changes nothing.

The architecture has no bias slot (the gate is a bare weight), so a trained bias stays in the trainer. `moe_balancing: bias_update` raises, and `bias_update_transient` is the explicit opt-in. Balancing works during training and resumes exactly, but every exported checkpoint serves without the bias, so near-tied top-k picks flip relative to training.

`aux_loss` balances through the trained gate weights, so every export carries it. Both `Qwen3_5MoeForConditionalGeneration` and the text-only `Qwen3_5MoeForCausalLM` declare `output_router_logits`, so `auto` resolves to `aux_loss` ([Callbacks](../training-methods/callbacks.md#moe-balancing-modes)).

`text_only_model: true` loads a VLM checkpoint through that CausalLM class on purpose. It drops the vision tower from the build and the export, so the artifact has the tokenizer but no processor files (`processor_config.json`, `preprocessor_config.json`, `video_preprocessor_config.json`) and no vision token ids. The shipped 122B recipe keeps the multimodal class and sets `bias_update_transient`. A LoRA trained text-only addresses `model.layers`, and `merge_peft_adapters.py` reads that off the adapter's keys and loads the base through the same CausalLM class. The merged checkpoint is therefore this text-only export, with the run's tokenizer saved beside the adapter (its chat template and added tokens) and no processor files.

Image-bearing datasets are refused, because the text path would otherwise prune the column silently.

Both pinned engines, vLLM 0.32.0 and SGLang 0.5.22, register the text-only `Qwen3_5MoeForCausalLM` / `Qwen3_5ForCausalLM` alongside the multimodal classes, and their loaders accept the export unchanged. This comes from reading the loaders, and Halo has not served it end to end. To rebuild the multimodal artifact, use `scripts/after_training/reattach_vision_tower.py`, which re-prefixes the trained text weights to `model.language_model.*`, streams the base's untrained vision tower back in, and copies the base's processor files alongside the export's tokenizer.

Both classes drop the `mtp.*` MTP head of the Hub checkpoints at load, so a run's exports have none unless the run [trains it](../optimization/mtp-heads.md). `reattach_vision_tower.py` streams the base's head back at the base's weights, which lowers acceptance but leaves the output distribution unchanged. `merge_models.py` leaves a Hub base's `mtp.*` out of a `task_arithmetic`/`ties` merge when the fine-tunes lack it ([Model Merging](../reference/model-merging.md#memory-and-output)).

## CP wrapper

`Qwen3_5MoeUlyssesAttention` (`halo/distributed/context_parallel/families.py`) replaces `Qwen3_5MoeAttention` and `Qwen3_5Attention`, and handles two quirks:

- **Double-width `q_proj`.** The output is viewed as `[..., num_q_heads, head_dim * 2]` and split into query and gate. The query goes through Ulysses (q_norm, RoPE, all-to-all, flash attention, all-to-all back). The output is then `attn_output * sigmoid(gate)` before `o_proj`.

    The gate stays on the local sequence shard, so it adds no communication.

- **Partial RoPE.** Only the first `rotary_dim` channels of Q/K rotate, and the rest is concatenated unrotated.

`tests/gpu/parallelism/cp/test_cp_family_vs_reference.py --family qwen3_5_moe_text` checks correctness against a synthetic all-full-attention config.

Dense `Qwen3_5GatedDeltaNet` is covered by `ULYSSES_GATED_DELTA_MAP` through `Qwen3_5UlyssesGatedDelta`
(`halo/distributed/context_parallel/gated_delta.py`), which redistributes projected head groups before the causal
convolution and delta recurrence, then returns each rank's sequence chunk. Its scope is
[dense hybrid CP2 SFT](../parallelism/context-parallelism.md#dense-hybrid-sft).

## Why MoE hybrid CP is refused

MoE checkpoints ship hybrid `layer_types`, and both of `Qwen3_5MoeGatedDeltaNet`'s sequence-axis ops cross Ulysses chunk boundaries:

- **`causal_conv1d_fn`** has kernel width 4, so output `t` depends on `t-3..t`, which means each rank needs the previous rank's last 3 input tokens for its first 3 positions. Without a halo exchange the kernel sees zero-padding.
- **`chunk_gated_delta_rule`** is a recurrent scan: chunk `c+1` must start from chunk `c`'s final state, which a CP rank cannot recover.

The validator refuses MoE GatedDeltaNet and unclaimed linear-attention layers. Dense CP2 SFT redistributes heads before these sequence operations ([Dense hybrid SFT](../parallelism/context-parallelism.md#dense-hybrid-sft)) and does not use FLA's CP context. For MoE, train without CP, since the linear-attention layers do not need it for memory, or pretrain from random weights (`init_from_scratch: true` with `text_only_model: true`, [Pretraining](../training-methods/pretraining.md#random-initialization)) from a config with `full_attention` for every layer in `layer_types`.

## TP and ETP

TP on the MoE is selective (attention-only). `Qwen3_5MoeAttention` is in the TP accept-list and the MoE block is skipped because EP handles it. The double-width `q_proj` is sharded colwise, and the split is per head, so each head keeps its full `head_dim * 2` (query and gate) on one rank.

In the MoE only the full-attention layers shard. The linear-attention layers stay replicated on every rank, so the per-rank footprint falls by much less than `1/tp_size` (the TP path warns). A dense checkpoint uses HF-native `tp_plan="auto"`, which also shards the MLP ([Tensor Parallelism](../parallelism/tensor-parallelism.md#supported-models)). Its five linear-attention projections are `colwise_gather_output` (transformers 5.26.0), so their matmuls shard, but every rank all-gathers each output. On the linear-attention layers (3 of every 4), the causal conv and the delta rule, with their activations, therefore run full-width on every rank, behind five all-gathers per layer. If a dense Qwen3.5/3.6 model fits under FSDP2, prefer FSDP2 to TP.

ETP is supported. The routed experts use the fused-GLU contiguous-halves layout, so `_init_fused_glu_params` splits the halves before sharding and stores `gate_proj`, `up_proj` and `down_proj` separately when `expert_tp_size > 1`. The sigmoid-gated shared expert stays replicated. See the [ETP guide](../parallelism/expert-tensor-parallelism.md#limitations).

## Configs

The shipped EP config trains Qwen3.5/3.6 35B-A3B at 33K max length under EP=8 (32 experts per rank). For stable long context, set `fp32_non_ep_params: true`.

With `packing: true`, SFT loads `flash_attention_2` on Blackwell when `attn_implementation` is unset. Only a pinned `flash_attention_4` keeps packed rows on FA4, and under `full_determinism` that pin loads FA2 too ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)). Unpacked rows still use FA4, and the shipped recipes pin FA2. SDPA matches FA2 at `b=1` on unpacked rows only.

Packing isolates the full-attention layers through the packed mask. `Qwen3_5MoeGatedDeltaNet` gets its boundaries from the collators and SMPO's padding-free forward, which emit `seq_idx` (for its causal conv) and `cu_seq_lens_q` (for its chunked delta rule). Upstream reads those two kwargs and does not derive them in the model ([Document isolation](../data/collators.md#document-isolation-under-packing)). Qwen3-Next works the same way.

[Tree packing](../optimization/tree-packing.md) (`tree_packing: true`) is supported on Qwen3.5/3.6 with `flash_attention_2`, where an unset `tree_full_attention` resolves to `gather`, so a branch's conv context and recurrent state come from its own path.

Examples under `examples/sft/qwen3_5/`:

- `qwen3.5-35b-a3b-ultrachat-ep.yaml` runs at [17,225 tok/s/GPU on real conversations](../optimization/throughput-benchmarks.md#recipes-and-real-text).
- `qwen3.5-122b-a10b-ep.yaml` is the same shape scaled up to 122B-A10B at EP=8 on one node. On two nodes you need `--expert_parallel_size=16 --ep_scope=global --max_length=8192`, since the cross-node dispatch gate refuses its 16,384 tokens per rank. It also keeps the experts in bf16 (`fp32_experts` off), since the fp32 expert masters that fit the 35B shape OOM at 122B.
- `qwen3.5-9b-vl-ocr-olmocr.yaml` and `qwen3.5-9b-vl-docvqa.yaml` run VLM SFT on Qwen3.5-9B.

For an online GRPO smoke, see `examples/grpo/online/qwen3_5/online-grpo-qwen3.6-35b-a3b-smoke.yaml`. For async GRPO with Environments, see `examples/grpo/environmental/qwen3_5/vllm/` (code contests, and the `-aime-`, `-exam-qa-` and `-react-math-` ep4 task recipes) and the `sglang/` ep1 siblings. Both pinned engines read the fused expert pair the gather emits, so either `rollout_backend` takes the weight sync ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

The ultrachat SFT configs pin `jinja-templates/qwen3/qwen3-multiturn.jinja`, since ultrachat is multi-turn. The Qwen3.6 MTP recipes pin `jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja`, because a reply with no think block scores far worse ([MTP heads](../optimization/mtp-heads.md#recipes)). A first-step loss near 3.3 on `qwen3-multiturn.jinja` comes from that missing block, and Qwen3.6-35B goes from 3.3 at step 0 to 0.83 after two optimizer steps. Train and serve under the same render. `jinja-templates/qwen3/qwen3.5-native.jinja` is the verbatim upstream `Qwen/Qwen3.5-35B-A3B` template, with system messages, XML-form tools, thinking and the VLM vision placeholders. Use it when the run must match the served render exactly ([Tool-call arguments](../data/dataset-formats.md#tool-call-arguments) covers a call's `arguments`). Qwen3's own upstream template ships as `qwen3/qwen3-native.jinja`.

The family also has the canonical example of each method: Qwen3.5-9B (dense) has DPO, SMPO and KTO (`examples/preference/qwen3_5/`), reward, classification and distillation, and Qwen3.6-35B-A3B has the GRPO task configs.

## Qwen3.8-27B

`Qwen/Qwen3.8-27B` is a dense `qwen3_5` checkpoint (`Qwen3_5ForConditionalGeneration`: 64 layers, hidden 5120, one MTP layer), so it loads through the dense Qwen3.5 path unchanged. Its `output_gate_type: swish` is the SiLU gate the Qwen3.5 classes hard-code. No SFT recipe ships for it. Env GRPO runs `examples/grpo/environmental/qwen3_5/vllm/qwen3.8-27b-code-contests-notes-full-ep1-codeforces.yaml` with six trainer GPUs against two MTP-drafting servers, because the dense 27B's update, not its generation, is what limits the step.

Its hub chat template, which Qwen3.8-Flash-Next shares, behaves as follows:

- With thinking on (the default), `reasoning_effort` must be `xhigh` (the default), `medium` or `low`. Anything else raises `TemplateError`, so online GRPO's `reasoning_effort: high` fails the render, as does `random`, which can draw it. `xhigh` and `low` add a reasoning-effort system turn.
- `preserve_thinking` defaults to true, so every assistant turn renders a `<think>` block, empty when the message carries no `reasoning_content`.

Pin a Halo template with `force_chat_template` where those renders are not the training target, as the Qwen3.8-27B env GRPO recipe does.

## Qwen3.8-2.4T-A95B

`Qwen/Qwen3.8-2.4T-A95B` is a text-only `Qwen3_5MoeForCausalLM` with `model_type` `qwen3_5_moe_text`, which the family spec accepts. It has 92 layers (23 full, 69 linear), 512 routed experts with top-10 routing plus the shared expert, hidden size 8192 and 4 KV heads. The hub stores the experts fused, which is also the layout the spec writes. Its 4.9 TB of bf16 weights are about 610 GB per GPU at EP=8 (calculated), more than a B300 holds. No recipe ships for it, and no GPU run has trained it.

## RL chat template

The Qwen3.6 code-contests async GRPO recipes pin `jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja` with
`force_chat_template: true`, and the servers run `--chat-template` on the same file (`VLLM_CHAT_TEMPLATE` in
the compose file). It is the hub template reduced to text-only tool use, with the vision branch dropped and
carried reasoning always rendered. An extra line in the system block states the episode's
`reasoning_effort`, which the hub template has no variable for
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)).

The file keeps the hub's `enable_thinking` switch. Setting it to `false` closes the reasoning block in the
generation prompt ([Thinking off](../training-methods/async-grpo/reasoning.md#thinking-off)). An assistant turn that
carries no reasoning renders an empty think block, matching the hub's `preserve_thinking: true` form. With thinking
on, `preserve_thinking: false` renders no think block on such a turn. With thinking off, the closed empty block
stays, since each turn was sampled after it. The recipes that sample reasoning and carry none (the thinking notes
recipe and the SGLang recipes, as `carry_reasoning` is vLLM-only) set
`rollout_chat_template_kwargs: {preserve_thinking: false}`
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)).

A Qwen3.5 run pins `jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja`, the same cut of the Qwen3.5 hub template,
with the same line, switch and `preserve_thinking: false`. It keeps two hub renders the Qwen3.6 file does not. A turn
before the last user query renders no reasoning while a turn after it renders its own, an empty block if it has none,
and a boolean or null tool argument is written as `True` or `None`. A code-contests nudge or a ReAct observation is a
user turn, so every turn before it loses its block. On every size, the file turns thinking on unless `enable_thinking`
is false. This includes Qwen3.5-2B, whose hub template turns thinking on only when the switch is true. vLLM derives the
switch from the request's level ([Thinking off](../training-methods/async-grpo/reasoning.md#thinking-off)), so the
trainer's render must have thinking on too.

A Qwen3.8-27B run pins `jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja`, the hub template cut to text-only tool
use, with the hub's own effort lines and levels ([Qwen3.8-27B](#qwen38-27b)), `enable_thinking` and `preserve_thinking`.
It differs from the hub template in two ways: `high` renders as the hub's `xhigh`, and under `preserve_thinking: false`
a turn with no reasoning renders no block, where the hub renders an empty one after the last user query. Every
environment level runs, `random` included. With thinking off the template states no level, so a thinking-off run takes a
single one.

Both are served the same way as the Qwen3.6 file, with the family's tool parser
([Rollout Servers](../infrastructure/rollout-servers.md#running-it)).
