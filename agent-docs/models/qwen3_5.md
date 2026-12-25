# Qwen3.5 / Qwen3.6 MoE

A separate class hierarchy from Qwen3 (`Qwen3_5MoeForCausalLM`, `Qwen3_5MoeSparseMoeBlock`, `Qwen3_5MoeAttention`). Three traits drive parallelism: a sigmoid-gated shared expert, a double-width `q_proj` fusing query with a sigmoid gate, and a hybrid `layer_types` scheme interleaving full attention with `Qwen3_5MoeGatedDeltaNet` linear-attention layers.

Per-axis support (MoE and dense rows): [Compatibility matrix](README.md#compatibility-matrix). Dense text towers have an [unpacked CP2 SFT path](../parallelism/context-parallelism.md#dense-hybrid-sft); MoE hybrid CP is refused. Pipeline parallelism takes the text towers only, with `text_only_model: true` on the multimodal checkpoints and `moe_balancing: none` ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

## Architecture

Each decoder layer is either full softmax attention or a linear-attention block, interleaved by config. Both share the same MoE MLP path (`Qwen3_5MoeSparseMoeBlock`): 256 routed experts and one sigmoid-gated shared expert, top-k 8.

`Qwen3_5MoeTextConfig` builds `layer_types` from `full_attention_interval` (default 4), which makes every fourth layer full attention, so Qwen3.6-35B-A3B (40 layers) gets 10 full and 30 linear.

### Full attention (`Qwen3_5MoeAttention`)

| Feature | Detail |
|---|---|
| `q_proj` | Double-width `num_q_heads * head_dim * 2`, chunked into `(query, gate)`; output becomes `attn_output * sigmoid(gate)` before `o_proj` |
| RoPE | Partial — only the first `head_dim * partial_rotary_factor` channels rotate (default `0.25`) |
| Heads | 2 KV heads on every MoE release (16 Q heads on 35B-A3B), which caps TP at `tp_size=2`; the dense 4B, 9B and 27B have 4 |

FlashAttention-4 trains this family on Blackwell on its head_dim-256 path, which reads the partial-rotary q/k as they are. A `full_determinism` run demotes FA4 to SDPA, and SFT multi-document rows take FA2 ([Flash Attention → Model-specific handling](../optimization/flash-attention.md#model-specific-handling)). The padded scripts (preference, reward, classification, teacher distillation, GRPO) take FA4 when unpinned; their shipped recipes pin `sdpa`, the GRPO ones `flash_attention_2`. The self-distillation recipe trains one row per batch, which FA4's dense kernel runs, so it leaves attention unset. The verdict reads the head widths, so Qwen3.6 and [Qwen3-Next](qwen3-next.md) resolve alike; Qwen3.6 reuses the 3.5 classes and types (`Qwen/Qwen3.6-35B-A3B` declares `qwen3_5_moe` with a `qwen3_5_moe_text` tower).

On Hopper the standard detector picks FA3 when installed, else FA2.

### Linear attention (`Qwen3_5MoeGatedDeltaNet`)

A gated delta-rule recurrent attention with a sequence-axis causal Conv1d on the input. The fast path is gated on the `fla` / `causal-conv1d` imports (both pinned in `pyproject.toml` and installed in the images, so it is on by default).

The imports reach the layer through transformers' hub-kernel funnel, whose package resolution attribute-walks a bare package import. `fla` exports nothing at root, so upstream alone silently captures the torch scan, far slower than the kernel.

`halo/kernels/hub_kernel_dispatch.py` imports the mapped submodule chain before decoration so the real kernel is captured, and warns when a capture still lands on the torch body with its package installed. That warning in a training log means the layer runs the slow torch scan. transformers sends a CPU call to the torch body but refuses one that carries packed documents (`seq_idx`, `cu_seqlens`), so the dispatch runs such a call of the causal conv and of fla's chunked scans per document, and the `halo` package init re-decorates through it whatever a modeling module imported before `halo` already bound. So import order does not decide which path a forward takes. GLM-5-Next's fla-backed KDA ops go through the same funnel and repair. With `USE_HUB_KERNELS` off, as the image sets it, the same init gives the modeling modules imported after it plain decorators, and a module imported before it keeps `kernels`' own. Those turn each decorated function into a module and wrap each listed layer's forward, so every layer forward does extra host work. Only `kernelize` reads the wrappers, and that setting refuses it.

transformers 5.26 passes the gated delta rule the model's `linear_num_key_heads` query/key heads for `linear_num_value_heads` value heads and leaves the grouping to the kernel, which fla does from 0.5.0. fla 0.4 indexes key and decay by the value head and reads past them (a forward off by orders of magnitude, NaN gradients on key, decay and beta), so the pin's floor is 0.6.0.

On Blackwell fla autotunes the delta rule's state kernel (`chunk_gated_delta_rule_fwd_kernel_h_blockdim64`, shared by the gated delta rule and KDA) only over its `num_warps=2` configs. That holds whether the kernel is reached through this funnel or through a remote-code module's own `fla` import. Under the image's Triton 3.6 its `num_warps=4` configs give run-to-run different, at some positions wrong, outputs and gradients on packed (`cu_seqlens`) rows, and on B300 also on larger unpacked batches. `tests/gpu/kernels/test_fla_blackwell_autotune.py` pins the restriction, with a `num_warps=4` control that must still miss.

On Hopper, fla refuses its Triton kernel for the gated chunk backward (`chunk_bwd_kernel_dqkwg`) under Triton 3.4.0 to 3.7.0, the image's 3.6 included: Triton's SM90 codegen corrupts that kernel's `dk` and decay gradient, and Triton 3.7.1 fixes it ([fla #640](https://github.com/fla-org/flash-linear-attention/issues/640)). The forward is not affected. fla first tries its TileLang kernel, which takes the call only with the `tilelang` package and a usable `nvcc` present, the state in the query's dtype and value heads a multiple of key heads (the images do not install `tilelang`), and otherwise raises `Triton >= 3.4.0 and < 3.7.1 on Hopper GPUs produces incorrect results for gated chunk_bwd_dqkwg` at the first backward. `apply_fla_launch_options` therefore registers a torch implementation of that one kernel as an fla backend (`halo/kernels/gated_delta_backward.py`). fla tries it after TileLang, and it takes a call only where fla's own check would refuse it, read off the flags that check reads (fla sets them once at import, from device 0), so every other device keeps fla's Triton kernel. It keeps the kernel's casts and accumulates in fp32, one slice of 64 chunks at a time, and is slower than the kernel. Forced on a B300, where fla's kernel is correct, a Qwen3.5-4B LoRA step on packed rows of 4,095 tokens took 0.435 s against 0.323 s, 1.34 times as long, at the same peak memory, and 30 steps tracked the kernel's run within the spread of two kernel runs (one run each). Rank 0 says so once per run when a model with GatedDeltaNet layers, or Ring's Lightning Attention-2 layers ([Bailing](bailing.md#remote-code-compatibility)), loads on such a device. `FLA_DISABLE_BACKEND_DISPATCH=1` bypasses every fla backend, this one included, so fla raises again, and the load warning then says the backward will raise. `tests/cpu/kernels/test_gated_delta_backward.py` checks it against autograd of the chunk forward and of the token-by-token rule, and `tests/gpu/kernels/test_gated_delta_torch_backward.py` against fla's kernel and the fp32 recurrence at Qwen3.5-9B's head shapes.

fla 0.6 forms the gradient of the decay `g` as the difference of two separately rounded dot products, so the gradient carries their rounding where the two nearly cancel. They cancel under strong decay, which a random-init tiny model has throughout (`g` down to -21). There the fp32 `A_log` and `dt_bias` gradients sit 1 to 4 times their own norm from an fp64 recurrence and move by percents for a 1e-7 change of the input. The rounding comes from Triton's default fp32 dot precision (TF32, 10 mantissa bits): with `TRITON_F32_DEFAULT=ieee` the same `A_log` gradient is 5.0e-4 from fp64 on fla 0.6.0 and 3.6e-4 on 0.4.2 (upstream report: [fla #1802](https://github.com/fla-org/flash-linear-attention/issues/1802)).

On released weights the effect is inside the dtype's rounding in bf16. In fp32 it is not: the `A_log` and `dt_bias` gradients sit up to 4.4e-2 and 3.5e-2 from fp64, where `q`/`k`/`v` stay within 2.2e-3. For an fp32 run set `TRITON_F32_DEFAULT=ieee`, under which the two sit within 4.5e-3 and 4.8e-3. One step of Qwen3.5-4B on 2,048 tokens of text, each of its 24 linear-attention layers' calls replayed on a B300 against the fp64 recurrence, worst layer:

| Gradient | bf16 | fp32 |
|---|---|---|
| decay `g` | 2.4e-2 | 2.0e-3 |
| `A_log` | 1.2e-2 | 4.4e-2 |
| `dt_bias` | 1.6e-2 | 3.5e-2 |
| `q` / `k` / `v` | 6.5e-3 / 8.4e-3 / 6.2e-3 | 1.4e-3 / 2.2e-3 / 1.6e-3 |

A test that compares fp32 gradients of two runs of a tiny model bounds `A_log`, `dt_bias` and `in_proj_a` apart from the rest (`tests/gpu/kernels/test_gated_residual_kernels.py`).

FLA's kernels for the q/k l2norm inside the delta rule and for the gated output norm (which the Liger spec installs) take `NB = cdiv(tokens × heads, 65536)` as an autotune-key constexpr their bodies never read. Each new value compiles and benchmarks every autotune config, and a new value comes every 2,048 tokens at Qwen3.5-35B-A3B's 32 value heads, to which q/k are repeated. The binaries and FLA's autotune picks persist in the Triton disk cache anchored on `HF_HOME`, so each value compiles once per volume, as for [Bailing's KDA kernels](bailing.md#remote-code-compatibility). Picks differ across fresh caches, and so does bf16 rounding ([Docker](../infrastructure/docker.md#baked-in-environment-variables)).

`HALO_FLA_L2NORM_FIXED_NB=1` ([Configuration Reference](../reference/configuration-reference.md#environment-variables)) holds `NB` out of the l2norm kernels' key and launches them with a constant one, so one binary and one tuned config per width and dtype serve every row count. `finalize_loaded_model` then compiles and tunes it at the `head_k_dim` of each gated-delta-rule module of the model, on 65,536 rows. It leaves the gated output norm as it is, and a launch's reduction order can differ from the per-bucket pick, not its value beyond fp32 rounding.

The torch fallback matches the kernels only on single-document rows: it takes neither `seq_idx` nor `cu_seq_lens_q`, so a multi-document row mixes through both the conv and the delta-rule scan while attention stays isolated. The collator factory therefore refuses `packing` and `padding_free` for this family when either wheel is missing, and SMPO refuses its own `padding_free` likewise ([Document isolation](../data/collators.md#document-isolation-under-packing)).

These layers need no CP for memory: the recurrent state is independent of `S`, per-layer activations are `O(B·S·d)`, and the Conv1d left-context is a 3-token state. The long-context ceiling comes from the 10 full-attention layers (`num_heads=16, head_dim=256, num_kv_heads=2`): the 35B recipe trains 33K rows, and rows of 65,536 at EP8 and 128k packed have trained on one node ([Throughput Benchmarks](../optimization/throughput-benchmarks.md)).

## Model loading

Qwen3.5/3.6 ship as multimodal: `model_type` `qwen3_5_moe` (or `qwen3_5` dense), top-level class `Qwen3_5MoeForConditionalGeneration`, registered under `AutoModelForImageTextToText`. `resolve_auto_model_class()` keeps the vision tower intact, and the config detection routes the load through `load_distributed_model`, adding the processor on top (`halo/entrypoints/model_setup.py`). The MoE VLM therefore gets the same EP and TP support as a standalone causal LM, since `has_routed_experts` finds the experts on the nested `text_config`.

That verdict does not decide the data path: a text-only dataset on these checkpoints is a text run, which is what lets the text SFT recipes below use `packing` ([SFT — VLMs](../training-methods/sft.md#vision-language-models)).

The resolver keys on `model_type` alone, not `architectures`. A `*-patched` checkpoint whose `config.json` carries the text-only `model_type` `qwen3_5_moe_text` is absent from the mapping, falls back to `AutoModelForCausalLM`, and drops the vision tower. Regenerate it through the resolver.

## EP layer

`EPQwen3_5MoELayer` (`halo/distributed/expert_parallel/families/qwen3_5.py`) replaces `Qwen3_5MoeSparseMoeBlock`. Softmax top-k routing via `Qwen3_5MoeTopKRouter`. The shared expert (`Qwen3_5MoeMLP`, sigmoid-gated output) stays local on every rank and is combined with routed-expert output after DeepEP combine. Routed experts use the fused `gate_up_proj [E, 2M, H]` + `down_proj [E, H, M]` layout, sharded along the expert dimension, SwiGLU, grouped GEMM on SM90+. On B300, `moe_backend: mok` runs the routed experts and their exchange on Mixture-of-Kittens' fused kernels in place of DeepEP and the grouped GEMMs, and the shared expert stays on this path ([Mixture-of-Kittens backend](../parallelism/expert-parallelism.md#mixture-of-kittens-backend)).

The EP layer re-derives selection from the router's own logits. It takes the top-k of the bias-adjusted probabilities and the gate weights from the unbiased renormalized softmax, so a zero bias changes nothing.

The architecture has no bias slot (the gate is a bare weight), so the trained bias can only be trainer-side: `moe_balancing: bias_update` raises, and the explicit `bias_update_transient` is the opt-in. Balancing works during training and resumes exactly, while every exported checkpoint serves without the bias (near-tied top-k picks flip vs training).

`aux_loss` is the exported-by-construction balancing on both classes: `Qwen3_5MoeForConditionalGeneration` and the text-only `Qwen3_5MoeForCausalLM` declare `output_router_logits`, so `auto` resolves to `aux_loss` ([Callbacks](../training-methods/callbacks.md#moe-balancing-modes)).

`text_only_model: true` loads a VLM checkpoint through that CausalLM class deliberately. The vision tower is dropped from the build and from the export: the artifact carries the tokenizer but no processor files (`processor_config.json`, `preprocessor_config.json`, `video_preprocessor_config.json`) and no vision token ids. The shipped 122B recipe keeps the multimodal class and sets `bias_update_transient`. A LoRA trained this way addresses `model.layers`. `merge_peft_adapters.py` reads that off the adapter's keys and loads the base through the same CausalLM class, so the merged checkpoint is this text-only export: the run's tokenizer saved beside the adapter (its chat template and added tokens) and no processor files.

Image-bearing datasets are refused loudly (the text path would otherwise prune the column silently).

Both pinned engines, vLLM 0.32.0 and SGLang 0.5.22, register the text-only `Qwen3_5MoeForCausalLM` / `Qwen3_5ForCausalLM` beside the multimodal classes, and their loaders take the export unchanged. Halo read this from the loaders and has not served it end to end. `scripts/after_training/reattach_vision_tower.py` rebuilds the multimodal artifact. It re-prefixes the trained text weights to `model.language_model.*`, streams the base's untrained vision tower back in, and copies the base's processor files beside the export's tokenizer.

Both classes drop the Hub checkpoints' `mtp.*` MTP head at load, so a run's exports carry none unless it [trains the head](../optimization/mtp-heads.md). `reattach_vision_tower.py` streams the base's back at the base's weights, which lowers acceptance and leaves the output distribution unchanged. `merge_models.py` leaves a Hub base's `mtp.*` out of a `task_arithmetic`/`ties` merge whose fine-tunes lack it ([Model Merging](../reference/model-merging.md#memory-and-output)).

## CP wrapper

`Qwen3_5MoeUlyssesAttention` (`halo/distributed/context_parallel/families.py`) replaces `Qwen3_5MoeAttention` / `Qwen3_5Attention` and handles two quirks:

- **Double-width `q_proj`.** The output is viewed as `[..., num_q_heads, head_dim * 2]` and chunked into query + gate. The query goes through Ulysses (q_norm + RoPE + all-to-all + flash-attn + all-to-all back), then `attn_output * sigmoid(gate)` before `o_proj`.

    The gate stays on the local sequence shard, so it adds no communication.

- **Partial RoPE.** Only the first `rotary_dim` channels of Q/K rotate; the rest is concatenated unrotated.

Correctness coverage against a synthetic all-full-attention config: `tests/gpu/parallelism/cp/test_cp_family_vs_reference.py --family qwen3_5_moe_text`.

Dense `Qwen3_5GatedDeltaNet` is claimed by `ULYSSES_GATED_DELTA_MAP` through
`Qwen3_5UlyssesGatedDelta` in `halo/distributed/context_parallel/gated_delta.py`. It redistributes
projected head groups before the causal convolution and delta recurrence, then returns each rank's
sequence chunk. Its admitted scope is [dense hybrid CP2 SFT](../parallelism/context-parallelism.md#dense-hybrid-sft).

## Why MoE hybrid CP is refused

MoE checkpoints ship hybrid `layer_types`, and both of `Qwen3_5MoeGatedDeltaNet`'s sequence-axis ops cross Ulysses chunk boundaries:

- **`causal_conv1d_fn`** has kernel width 4: output `t` depends on `t-3..t`, so each rank's first 3 positions need the previous rank's last 3 input tokens. Without a halo exchange the kernel sees zero-padding.
- **`chunk_gated_delta_rule`** is a recurrent scan: chunk `c+1` must start from chunk `c`'s final state, which a CP rank cannot recover.

The validator refuses MoE GatedDeltaNet and unclaimed linear-attention layers. Dense CP2 SFT instead redistributes heads before these sequence operations ([Dense hybrid SFT](../parallelism/context-parallelism.md#dense-hybrid-sft)); it does not use FLA's CP context. For MoE, train without CP, since the linear-attention layers need none for memory, or pretrain from random weights (`init_from_scratch: true` with `text_only_model: true`, [Pretraining](../training-methods/pretraining.md#random-initialization)) from a config whose `layer_types` lists `full_attention` for every layer.

## TP and ETP

Attention-only TP covers the MoE: `Qwen3_5MoeAttention` is in the TP accept-list, and the MoE block is skipped because EP owns it. The double-width `q_proj` shards colwise: the split is per head, so each head keeps its full `head_dim * 2` (query + gate) on one rank.

Only the full-attention layers shard there: the linear-attention layers stay replicated on every rank, so the per-rank footprint falls by far less than `1/tp_size` (the TP path warns). A dense checkpoint takes HF-native `tp_plan="auto"`, whose plan also shards the MLP ([Tensor Parallelism](../parallelism/tensor-parallelism.md#supported-models)). Its five linear-attention projections are `colwise_gather_output` (transformers 5.26.0): their matmuls shard, but every rank all-gathers each output, so on the linear-attention layers (3 of every 4) the causal conv and the delta rule, with their activations, run full-width on every rank, behind five all-gathers per layer. Where a dense Qwen3.5/3.6 model fits under FSDP2, prefer FSDP2 to TP.

ETP is supported: the routed experts use the fused-GLU contiguous-halves layout, so `_init_fused_glu_params` splits the halves before sharding and stores `gate_proj` / `up_proj` / `down_proj` separately when `expert_tp_size > 1`. The sigmoid-gated shared expert stays replicated. See the [ETP guide](../parallelism/expert-tensor-parallelism.md#limitations).

## Configs

The shipped EP config trains Qwen3.5/3.6 35B-A3B at 33K max length under EP=8, 32 experts per rank; set `fp32_non_ep_params: true` for stable long context.

SFT with `packing: true` loads `flash_attention_2` on Blackwell when `attn_implementation` is unset, and only a pinned `flash_attention_4` keeps packed rows on FA4; under `full_determinism` that pin loads FA2 too ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)). Unpacked rows keep FA4; the shipped recipes pin FA2. SDPA matches FA2 at `b=1` on unpacked rows only.

Packing isolates the full-attention layers through the packed mask. `Qwen3_5MoeGatedDeltaNet` receives its boundaries from the collators and SMPO's padding-free forward, which emit `seq_idx` (its causal conv) and `cu_seq_lens_q` (its chunked delta rule) for the family. Upstream reads those two kwargs and derives neither model-side ([Document isolation](../data/collators.md#document-isolation-under-packing)). The same holds for Qwen3-Next.

[Tree packing](../optimization/tree-packing.md) (`tree_packing: true`) runs on Qwen3.5/3.6 on `flash_attention_2`, where an unset `tree_full_attention` resolves to `gather`: a branch's conv context and recurrent state come from its own path.

Examples under `examples/sft/qwen3_5/`:

- `qwen3.5-35b-a3b-ultrachat-ep.yaml`: [17,225 tok/s/GPU on real conversations](../optimization/throughput-benchmarks.md#recipes-and-real-text).
- `qwen3.5-122b-a10b-ep.yaml` scales the same shape to 122B-A10B at EP=8 on one node. Across two nodes it takes `--expert_parallel_size=16 --ep_scope=global --max_length=8192`: the cross-node dispatch gate refuses its 16,384 tokens per rank. It keeps the experts bf16 (`fp32_experts` off), since fp32 expert masters fit the 35B shape but OOM at 122B.
- VLM SFT on Qwen3.5-9B: `qwen3.5-9b-vl-ocr-olmocr.yaml`, `qwen3.5-9b-vl-docvqa.yaml`.

Online GRPO smoke: `examples/grpo/online/qwen3_5/online-grpo-qwen3.6-35b-a3b-smoke.yaml`. Async GRPO with Environments: `examples/grpo/environmental/qwen3_5/vllm/` (code contests, plus the `-aime-`, `-exam-qa-` and `-react-math-` ep4 task recipes) and the `sglang/` ep1 siblings; both pinned engines read the fused expert pair the gather emits, so either `rollout_backend` takes the weight sync ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

Chat templates: the ultrachat SFT configs pin `jinja-templates/qwen3/qwen3-multiturn.jinja` (ultrachat is multi-turn), and the Qwen3.6 MTP recipes `jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja`, as a reply with no think block reads far worse ([MTP heads](../optimization/mtp-heads.md#recipes)). On `qwen3-multiturn.jinja` a first-step loss near 3.3 is that missing block: Qwen3.6-35B reads 3.3 at step 0 and 0.83 after two optimizer steps. Train and serve under one render. `jinja-templates/qwen3/qwen3.5-native.jinja` is the verbatim upstream `Qwen/Qwen3.5-35B-A3B` template, with system messages, XML-form tools, thinking and the VLM vision placeholders, for runs that must match the served render exactly (a call's `arguments`: [Tool-call arguments](../data/dataset-formats.md#tool-call-arguments)). Qwen3's own upstream template ships as `qwen3/qwen3-native.jinja`.

The family also carries the per-method canonical examples: Qwen3.5-9B (dense) for DPO/SMPO/KTO (`examples/preference/qwen3_5/`), reward, classification, and distillation; Qwen3.6-35B-A3B for the GRPO task configs.

## Qwen3.8-27B

`Qwen/Qwen3.8-27B` is a dense `qwen3_5` checkpoint (`Qwen3_5ForConditionalGeneration`: 64 layers, hidden 5120, one MTP layer) and loads through the dense Qwen3.5 path unchanged; its `output_gate_type: swish` is the SiLU gate the Qwen3.5 classes hard-code. No SFT recipe ships for it; env GRPO runs `examples/grpo/environmental/qwen3_5/vllm/qwen3.8-27b-code-contests-notes-full-ep1-codeforces.yaml`, six trainer GPUs against two MTP-drafting servers, since the dense 27B's update, not its generation, bounds the step.

Its hub chat template, which Qwen3.8-Flash-Next shares:

- With thinking on (the default), `reasoning_effort` must be `xhigh` (the default), `medium` or `low`; any other value raises `TemplateError`, so online GRPO's `reasoning_effort: high`, or `random`, which can draw it, fails the render. `xhigh` and `low` add a reasoning-effort system turn.
- `preserve_thinking` defaults to true: every assistant turn renders a `<think>` block, empty when the message carries no `reasoning_content`.

Pin a Halo template with `force_chat_template` where those renders are not the training target, as the Qwen3.8-27B env GRPO recipe does.

## Qwen3.8-2.4T-A95B

`Qwen/Qwen3.8-2.4T-A95B` is a text-only `Qwen3_5MoeForCausalLM`, `model_type` `qwen3_5_moe_text`, which the family spec admits. It has 92 layers (23 full, 69 linear), 512 routed experts at top-10 plus the shared expert, hidden 8192 and 4 KV heads, and the hub stores the experts fused, the layout the spec writes. Its 4.9 TB of bf16 weights come to about 610 GB per GPU at EP=8 (calculated), more than a B300 holds. No recipe ships for it, and no GPU run has trained it.

## RL chat template

The Qwen3.6 code-contests async GRPO recipes pin `jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja` with
`force_chat_template: true`, and the servers run `--chat-template` on the same file
(`VLLM_CHAT_TEMPLATE` in the compose file). It is the hub template reduced to text-only tool use,
with carried reasoning always rendered and the vision branch dropped, plus a system-block line stating the
episode's `reasoning_effort`, which the hub template has no variable for
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)).

The file keeps the hub's
`enable_thinking` switch: `false` closes the reasoning block in the generation prompt
([Thinking off](../training-methods/async-grpo/reasoning.md#thinking-off)). An assistant turn that carries no
reasoning renders an empty think block, the hub's `preserve_thinking: true` form, unless `preserve_thinking` is
`false` with thinking on: then it renders none (with thinking off, the closed empty block is what each turn was
sampled after, so it stays). The recipes that sample reasoning and carry none (the thinking notes recipe and the
SGLang recipes, where `carry_reasoning` is vLLM-only) set `rollout_chat_template_kwargs: {preserve_thinking: false}`
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)).

A Qwen3.5 run pins `jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja`: the same cut of the Qwen3.5 hub template, with
the same line, switch and `preserve_thinking: false`. It keeps two hub renders the Qwen3.6 file does not. A turn
before the last user query renders no reasoning, and a turn after it renders its own, an empty block when it carries
none; a code-contests nudge or a ReAct observation is a user turn, so every turn before it loses its block. A boolean
or null tool argument is written `True` or `None`. The file thinks unless `enable_thinking` is false on every size,
Qwen3.5-2B included, whose hub template thinks only when it is true: vLLM derives the switch from the request's level
([Thinking off](../training-methods/async-grpo/reasoning.md#thinking-off)), so the trainer's render must think too.

A Qwen3.8-27B run pins `jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja`: its hub template cut to text-only tool use,
with the hub's own effort lines and levels ([Qwen3.8-27B](#qwen38-27b)), `enable_thinking` and `preserve_thinking`,
except that `high` renders as the hub's `xhigh`, and under `preserve_thinking: false` a turn carrying no reasoning
renders no block, where the hub renders an empty one after the last user query. Every environment level runs,
`random` included. With thinking off the template states no level, so a thinking-off run takes a single one.

Both serve like the Qwen3.6 file, with the family's tool parser
([Rollout Servers](../infrastructure/rollout-servers.md#running-it)).
