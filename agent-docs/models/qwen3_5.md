# Qwen3.5 / Qwen3.6 MoE

Qwen3.5 and Qwen3.6 have their own class hierarchy, separate from Qwen3's. The relevant classes are `Qwen3_5MoeForCausalLM`, `Qwen3_5MoeSparseMoeBlock` and `Qwen3_5MoeAttention`.

Three things matter for parallelism. First, there is a sigmoid-gated shared expert. Second, `q_proj` is twice as wide, because it fuses the query with a sigmoid gate. Third, `layer_types` is a hybrid scheme, interleaving full attention with `Qwen3_5MoeGatedDeltaNet` layers, which are linear attention.

The [compatibility matrix](README.md#compatibility-matrix) tells you what is supported on each axis, in its MoE and dense rows.

Dense text towers have an [unpacked CP2 SFT path](../parallelism/context-parallelism.md#dense-hybrid-sft), while MoE hybrid CP is refused.

Pipeline parallelism only applies to the text towers. It needs `moe_balancing: none` and, on the multimodal checkpoints, `text_only_model: true` ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

## Architecture

Each decoder layer is either full softmax attention or a linear-attention block. The config decides which you get, and both use the same MoE MLP path (`Qwen3_5MoeSparseMoeBlock`) with 256 routed experts at top-k 8 and one shared expert that is gated with a sigmoid.

`Qwen3_5MoeTextConfig` creates `layer_types` from `full_attention_interval`, which defaults to 4 and makes every fourth layer full attention. For Qwen3.6-35B-A3B, which has 40 layers, you get 10 full and 30 linear.

### Full attention (`Qwen3_5MoeAttention`)

| Feature | Detail |
|---|---|
| `q_proj` | Double-width `num_q_heads * head_dim * 2`, chunked into `(query, gate)`; output becomes `attn_output * sigmoid(gate)` before `o_proj` |
| RoPE | Only the first `head_dim * partial_rotary_factor` channels (default `0.25`) are rotated |
| Heads | 2 KV heads on every Qwen3.5 and Qwen3.6 MoE release (16 Q heads on 35B-A3B), which caps TP at `tp_size=2`; the dense 4B, 9B and 27B have 4 |

On Blackwell, this family trains with FlashAttention-4 through its head_dim-256 path, which takes the partial-rotary q/k as they are. SFT rows that hold several documents use FA2 instead, and a `full_determinism` run falls back to SDPA ([Flash Attention → Model-specific handling](../optimization/flash-attention.md#model-specific-handling)).

When attention is not pinned, the padded scripts (preference, reward, classification, teacher distillation, GRPO) use FA4 as well. Their shipped recipes pin `sdpa`, though, and the GRPO recipes pin `flash_attention_2`. The self-distillation recipe leaves attention unset, because it trains one row per batch and FA4's dense kernel handles that.

Qwen3.6 and [Qwen3-Next](qwen3-next.md) resolve the same way, since the choice is based on the head widths. Qwen3.6 reuses the 3.5 classes and types (`Qwen/Qwen3.6-35B-A3B` declares `qwen3_5_moe` with a `qwen3_5_moe_text` tower).

On Hopper the standard detector picks FA3 when installed, else FA2.

### Linear attention (`Qwen3_5MoeGatedDeltaNet`)

Each of these layers is gated delta-rule recurrent attention with a causal Conv1d over the sequence axis on the input. The fast path is gated on the `fla` and `causal-conv1d` imports. Both are pinned in `pyproject.toml` and installed in the images, so it is on by default.

Those imports reach the layer through transformers' hub-kernel funnel, which resolves the package by attribute-walking a bare package import. Upstream alone would silently capture the torch scan there, because `fla` exports nothing at its root, and the torch scan is much slower than the kernel.

To capture the real kernel, `halo/kernels/hub_kernel_dispatch.py` imports the mapped submodule chain before decoration. It also warns if a capture still lands on the torch body with its package installed. If you see this warning in your training log, the layer is running the slow torch scan.

transformers calls the torch body of the causal conv and of fla's chunked scans on the CPU, but it refuses a CPU call that carries packed documents (`seq_idx`, `cu_seqlens`). So the dispatch handles such a call one document at a time.

The `halo` package init re-decorates through the dispatch whatever a modeling module imported before `halo` already bound, so the order of imports does not decide which path a forward takes. GLM-5 Next's fla-backed KDA ops go through the same funnel and get the same repair.

With `USE_HUB_KERNELS` off, as the image sets it, the same init gives the modeling modules imported after it plain decorators. A module imported before it keeps `kernels`' own decorators. The `kernels` decorators turn each decorated function into a module and wrap each listed layer's forward, which makes every layer forward do extra host work. Only `kernelize` reads the wrappers, and that setting refuses it.

transformers 5.26 passes the gated delta rule the model's `linear_num_key_heads` query/key heads for `linear_num_value_heads` value heads and leaves the grouping to the kernel, which fla does from 0.5.0. fla 0.4 indexes key and decay by the value head and reads past them, so its forward is off by orders of magnitude and its gradients on key, decay and beta are NaN. The pin's floor is therefore 0.6.0.

On Blackwell, fla autotunes the delta rule's state kernel (`chunk_gated_delta_rule_fwd_kernel_h_blockdim64`, used by both the gated delta rule and KDA) only over its `num_warps=2` configs. This applies whether the kernel is reached through this funnel or through a remote-code module's own `fla` import. Under the image's Triton 3.6, the `num_warps=4` configs produce outputs and gradients that vary between runs and are incorrect at some positions, on packed (`cu_seqlens`) rows. On B300, they also do this on larger unpacked batches. `tests/gpu/kernels/test_fla_blackwell_autotune.py` pins this restriction, with a `num_warps=4` control that must still miss.

On Hopper, fla refuses its Triton kernel for the gated chunk backward (`chunk_bwd_kernel_dqkwg`) under Triton 3.4.0 to 3.7.0, including the image's 3.6, because Triton's SM90 codegen corrupts that kernel's `dk` and decay gradient. Triton 3.7.1 fixes it ([fla #640](https://github.com/fla-org/flash-linear-attention/issues/640)). The forward is not affected. fla tries its TileLang kernel first, which takes the call only when the `tilelang` package and a usable `nvcc` are present, the state is in the query's dtype and value heads are a multiple of key heads (the images do not install `tilelang`). Otherwise, it raises `Triton >= 3.4.0 and < 3.7.1 on Hopper GPUs produces incorrect results for gated chunk_bwd_dqkwg` at the first backward.

`apply_fla_launch_options` therefore registers a torch implementation of that one kernel as an fla backend (`halo/kernels/gated_delta_backward.py`), and fla tries it after TileLang. It only takes the calls where fla's own check would refuse the kernel, so every other device keeps fla's Triton kernel. To know which calls those are, it reads the same flags as that check, and fla sets these once at import, from device 0.

The torch implementation keeps the kernel's casts and accumulates in fp32, one slice of 64 chunks at a time, and it is slower than the kernel. When it was forced on a B300, where fla's kernel is correct, a Qwen3.5-4B LoRA step on packed rows of 4,095 tokens took 0.435 s, and the same step took 0.323 s with the kernel. That is 1.34 times as long, at the same peak memory. Over 30 steps, the torch run tracked the kernel's run within the spread of two kernel runs (one run each).

Rank 0 logs the substitution once per run when a model with GatedDeltaNet layers, or Ring's Lightning Attention-2 layers ([Bailing](bailing.md#remote-code-compatibility)), loads on such a device. `FLA_DISABLE_BACKEND_DISPATCH=1` bypasses every fla backend, this one included, so fla raises again, and the load warning then says the backward will raise. `tests/cpu/kernels/test_gated_delta_backward.py` checks it against autograd of the chunk forward and of the token-by-token rule, and `tests/gpu/kernels/test_gated_delta_torch_backward.py` against fla's kernel and the fp32 recurrence at Qwen3.5-9B's head shapes.

fla 0.6 computes the gradient of the decay `g` as the difference of two separately rounded dot products, so the gradient carries their rounding error, which is significant when the two nearly cancel. This happens under strong decay, which a tiny model at random init has throughout (`g` goes down to -21). In this case, the fp32 `A_log` and `dt_bias` gradients are 1 to 4 times their own norm away from an fp64 recurrence, and they change by percents when the input is changed by 1e-7. The rounding comes from Triton's default fp32 dot precision (TF32, 10 mantissa bits). With `TRITON_F32_DEFAULT=ieee`, the same `A_log` gradient is 5.0e-4 away from fp64 on fla 0.6.0 and 3.6e-4 on 0.4.2 (upstream report: [fla #1802](https://github.com/fla-org/flash-linear-attention/issues/1802)).

On released weights the effect is within the rounding of the dtype in bf16, but not in fp32. In fp32 the `A_log` and `dt_bias` gradients are up to 4.4e-2 and 3.5e-2 from fp64, while `q`/`k`/`v` stay within 2.2e-3. For an fp32 run set `TRITON_F32_DEFAULT=ieee`, under which the two stay within 4.5e-3 and 4.8e-3. The table shows the worst layer of one Qwen3.5-4B step on 2,048 tokens of text, with the calls of each of its 24 linear-attention layers replayed on a B300 against the fp64 recurrence:

| Gradient | bf16 | fp32 |
|---|---|---|
| decay `g` | 2.4e-2 | 2.0e-3 |
| `A_log` | 1.2e-2 | 4.4e-2 |
| `dt_bias` | 1.6e-2 | 3.5e-2 |
| `q` / `k` / `v` | 6.5e-3 / 8.4e-3 / 6.2e-3 | 1.4e-3 / 2.2e-3 / 1.6e-3 |

When a test compares the fp32 gradients of two runs of a tiny model, it bounds `A_log`, `dt_bias` and `in_proj_a` separately from the rest, as `tests/gpu/kernels/test_gated_residual_kernels.py` does.

The FLA kernels for the q/k l2norm inside the delta rule and for the gated output norm (which the Liger spec installs) carry `NB = cdiv(tokens × heads, 65536)` as a constexpr in their autotune key, although their bodies never read it. Each new value triggers a compile and a benchmark of every autotune config. At Qwen3.5-35B-A3B's 32 value heads, to which q/k are repeated, that happens every 2,048 tokens.

Each value compiles once per volume, because the binaries and FLA's autotune picks persist in the Triton disk cache anchored on `HF_HOME`, the same way as for [Bailing's KDA kernels](bailing.md#remote-code-compatibility). Picks differ across fresh caches, and so does bf16 rounding ([Docker](../infrastructure/docker.md#baked-in-environment-variables)).

With `HALO_FLA_L2NORM_FIXED_NB=1` ([Configuration Reference](../reference/configuration-reference.md#environment-variables)), the l2norm kernels are launched with a constant `NB`, and `NB` is kept out of their key. One binary and one tuned config per width and dtype then serve every row count.

`finalize_loaded_model` then compiles and tunes the l2norm kernel on 65,536 rows, at the `head_k_dim` of each gated-delta-rule module of the model. The gated output norm is left alone. A launch can then reduce in a different order than the per-bucket pick would, and that moves its value by no more than fp32 rounding.

The torch fallback only matches the kernels for single-document rows. It does not take `seq_idx` or `cu_seq_lens_q`, so a multi-document row is mixed through both the conv and the delta-rule scan, while attention is kept isolated. This is why the collator factory refuses `packing` and `padding_free` for this family if either of the two wheels is missing. SMPO refuses its own `padding_free` in the same way ([Document isolation](../data/collators.md#document-isolation-under-packing)).

You do not need CP to fit the linear-attention layers in memory. Their recurrent state does not depend on `S`, the per-layer activations are `O(B·S·d)`, and the Conv1d left context is a 3-token state. The limit for long context comes from the 10 full-attention layers (`num_heads=16, head_dim=256, num_kv_heads=2`). The 35B recipe trains on rows of 33K tokens, and on one node, rows of 65,536 at EP8 and 128k packed have trained too ([Throughput Benchmarks](../optimization/throughput-benchmarks.md)).

## Model loading

Qwen3.5 and Qwen3.6 ship as multimodal models. Their `model_type` is `qwen3_5_moe` (or `qwen3_5` for dense) and they are registered with `AutoModelForImageTextToText` under their top-level class `Qwen3_5MoeForConditionalGeneration`.

`resolve_auto_model_class()` keeps the vision tower intact, and the config detection routes the load through `load_distributed_model`, which also adds the processor (see `halo/entrypoints/model_setup.py`). This gives the MoE VLM the same EP and TP support as a standalone causal LM, because `has_routed_experts` looks in the nested `text_config` to find the experts.

The model class does not determine the data path. With a text-only dataset on these checkpoints you are still doing a text run, so you can use `packing` with the text SFT recipes below ([SFT — VLMs](../training-methods/sft.md#vision-language-models)).

The resolver only looks at `model_type`, not `architectures`. So if a `*-patched` checkpoint has a `config.json` that declares the text-only `model_type` `qwen3_5_moe_text`, the resolver does not find it in the mapping and falls back to `AutoModelForCausalLM`, which drops the vision tower. Regenerate the checkpoint through the resolver.

## EP layer

`EPQwen3_5MoELayer`, in `halo/distributed/expert_parallel/families/qwen3_5.py`, replaces `Qwen3_5MoeSparseMoeBlock`. It uses `Qwen3_5MoeTopKRouter`, which does softmax top-k routing. The routed experts use the fused `gate_up_proj [E, 2M, H]` and `down_proj [E, H, M]` layout, sharded along the expert dimension, with SwiGLU and, on SM90+, grouped GEMM. The shared expert (`Qwen3_5MoeMLP`, which has sigmoid gating on the output) runs on every rank, locally, and is combined with the output of the routed experts after the DeepEP combine.

On B300, `moe_backend: mok` runs the routed experts and their exchange on Mixture-of-Kittens' fused kernels instead of DeepEP and the grouped GEMMs, but continues to use the path above for the shared expert ([Mixture-of-Kittens backend](../parallelism/expert-parallelism.md#mixture-of-kittens-backend)).

The EP layer re-derives top-k selection from the router's own logits. It takes the top-k of the bias-adjusted probabilities, and uses the gate weights from the unbiased renormalized softmax, so a zero bias changes nothing.

A trained bias stays in the trainer, since the architecture has no bias slot (the gate is a bare weight). `moe_balancing: bias_update` raises, and you explicitly opt in with `bias_update_transient`. Balancing works during training and resumes exactly, but every checkpoint that is exported serves without the bias, so near-tied top-k picks flip relative to training.

`aux_loss` balances through the trained gate weights, so every export carries it. `auto` resolves to `aux_loss`, because both `Qwen3_5MoeForConditionalGeneration` and the text-only `Qwen3_5MoeForCausalLM` declare `output_router_logits` ([Callbacks](../training-methods/callbacks.md#moe-balancing-modes)).

`text_only_model: true` is a deliberate choice to load a VLM checkpoint through that CausalLM class. It drops the vision tower from the build and from the export. The resulting artifact has the tokenizer, but no processor files (`processor_config.json`, `preprocessor_config.json`, `video_preprocessor_config.json`) and no vision token ids. The shipped 122B recipe keeps the multimodal class and sets `bias_update_transient`.

A LoRA that is trained text-only addresses `model.layers`. `merge_peft_adapters.py` reads that off the adapter's keys and uses the same CausalLM class to load the base. The merged checkpoint is therefore a text-only export like this one. It has the tokenizer that the run saved next to the adapter, including its chat template and added tokens, but no processor files.

Image-bearing datasets are refused, because otherwise the text path would silently prune the image column.

Both of the pinned engines, vLLM 0.32.0 and SGLang 0.5.22, can load this export without any changes, and both register the text-only `Qwen3_5MoeForCausalLM` and `Qwen3_5ForCausalLM` classes along with the multimodal ones. This comes from reading their loaders. Halo has not served the export end to end.

To get the multimodal artifact back, use `scripts/after_training/reattach_vision_tower.py`. It re-prefixes the trained text weights to `model.language_model.*`, streams in the untrained vision tower from the base, and copies the processor files from the base, along with the tokenizer from the export.

When either class loads a Hub checkpoint, it drops the `mtp.*` MTP head, so none of a run's exports has one unless the run [trains it](../optimization/mtp-heads.md). `reattach_vision_tower.py` streams the head back in from the base, but at the base's weights. That reduces acceptance, but leaves the output distribution unchanged. In a `task_arithmetic` or `ties` merge, `merge_models.py` omits the `mtp.*` of a Hub base if the fine-tunes do not have it ([Model Merging](../reference/model-merging.md#memory-and-output)).

## CP wrapper

`Qwen3_5MoeUlyssesAttention` (`halo/distributed/context_parallel/families.py`) replaces `Qwen3_5MoeAttention` and `Qwen3_5Attention`, and handles two quirks:

- **Double-width `q_proj`.** The output is viewed as `[..., num_q_heads, head_dim * 2]` and split into query and gate. The query goes through Ulysses (q_norm, RoPE, all-to-all, flash attention, all-to-all back). The output is then `attn_output * sigmoid(gate)` before `o_proj`.

    The gate stays on the local sequence shard, so it adds no communication.

- **Partial RoPE.** Only the first `rotary_dim` channels of Q/K rotate, and the rest is concatenated unrotated.

The script `tests/gpu/parallelism/cp/test_cp_family_vs_reference.py --family qwen3_5_moe_text` tests correctness against a synthetic all-full-attention config.

For dense `Qwen3_5GatedDeltaNet`, `ULYSSES_GATED_DELTA_MAP` maps to `Qwen3_5UlyssesGatedDelta` (`halo/distributed/context_parallel/gated_delta.py`). That class redistributes projected head groups before the causal convolution and delta recurrence, then returns each rank's sequence chunk. Its scope is [dense hybrid CP2 SFT](../parallelism/context-parallelism.md#dense-hybrid-sft).

## Why MoE hybrid CP is refused

MoE checkpoints have hybrid `layer_types`, and both of the sequence-axis ops in `Qwen3_5MoeGatedDeltaNet` cross Ulysses chunk boundaries:

- **`causal_conv1d_fn`** has a kernel width of 4. Output `t` depends on `t-3..t`, so for its first 3 positions each rank needs the last 3 input tokens from the previous rank. Without a halo exchange, the kernel sees zero-padding.
- **`chunk_gated_delta_rule`** is a recurrent scan. It has to start chunk `c+1` from the final state of chunk `c`, and a CP rank cannot recover that state.

MoE GatedDeltaNet and unclaimed linear-attention layers are refused by the validator. Dense CP2 SFT has its own path, where the heads are redistributed before these sequence operations ([Dense hybrid SFT](../parallelism/context-parallelism.md#dense-hybrid-sft)) and FLA's CP context is not used.

For MoE, the options are to train without CP, since the linear-attention layers do not need it for memory, or to pretrain from random weights (`init_from_scratch: true` with `text_only_model: true`, [Pretraining](../training-methods/pretraining.md#random-initialization)) from a config in which `layer_types` is `full_attention` for every layer.

## TP and ETP

TP on the MoE is selective. Only the attention is sharded. `Qwen3_5MoeAttention` is in the TP accept-list. The MoE block is skipped, because EP handles it.

The double-width `q_proj` is sharded colwise. The split is per head, so each head keeps its full `head_dim * 2` (query and gate) on one rank.

In the MoE, only the full-attention layers are sharded. The linear-attention layers are replicated on every rank, so the per-rank memory footprint goes down by much less than `1/tp_size`. The TP path warns about this.

With a dense checkpoint, you get the HF-native `tp_plan="auto"`. This shards the MLP too ([Tensor Parallelism](../parallelism/tensor-parallelism.md#supported-models)). The five linear-attention projections are `colwise_gather_output` in transformers 5.26.0, so their matmuls are sharded, but every rank all-gathers the output of each. On the linear-attention layers (3 of every 4), the causal conv and the delta rule, along with their activations, therefore run full-width on every rank, behind five all-gathers per layer. If you can fit a dense Qwen3.5/3.6 model under FSDP2, you should use FSDP2 instead of TP.

ETP is supported. When `expert_tp_size > 1`, `_init_fused_glu_params` splits the halves of the routed experts' fused-GLU contiguous-halves layout before sharding, and stores `gate_proj`, `up_proj` and `down_proj` as separate parameters. The sigmoid-gated shared expert stays replicated. See the [ETP guide](../parallelism/expert-tensor-parallelism.md#limitations).

## Configs

The shipped EP config is for Qwen3.5/3.6 35B-A3B and trains at EP=8, which means 32 experts per rank, with a max length of 33K. Set `fp32_non_ep_params: true` for stable long context.

With `packing: true` and no `attn_implementation` set, SFT loads `flash_attention_2` on Blackwell. The only way to keep packed rows on FA4 is to pin `flash_attention_4`, and under `full_determinism` even that pin loads FA2 ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)). Unpacked rows still use FA4, and the shipped recipes pin FA2. SDPA matches FA2 at `b=1` on unpacked rows only.

Packing isolates the full-attention layers, using the packed mask. `Qwen3_5MoeGatedDeltaNet` gets its boundaries from the collators and from SMPO's padding-free forward, which emit `seq_idx` for the causal conv and `cu_seq_lens_q` for the chunked delta rule. Those are kwargs that upstream reads but does not derive in the model ([Document isolation](../data/collators.md#document-isolation-under-packing)). The same goes for Qwen3-Next.

You can use [tree packing](../optimization/tree-packing.md) (`tree_packing: true`) on Qwen3.5/3.6 with `flash_attention_2`. If you do not set `tree_full_attention`, it resolves to `gather`, so the conv context and recurrent state of a branch come from its own path.

Examples are in `examples/sft/qwen3_5/`:

- `qwen3.5-35b-a3b-ultrachat-ep.yaml`, which gets [17,225 tok/s/GPU on real conversations](../optimization/throughput-benchmarks.md#recipes-and-real-text).
- `qwen3.5-122b-a10b-ep.yaml`, which is the same shape scaled up to 122B-A10B at EP=8 on one node. On two nodes you have to use `--expert_parallel_size=16 --ep_scope=global --max_length=8192`, because the cross-node dispatch gate refuses the recipe's 16,384 tokens per rank. The recipe also keeps the experts in bf16 (`fp32_experts` off), because the fp32 expert masters that fit in memory in the 35B shape would OOM at 122B.
- `qwen3.5-9b-vl-ocr-olmocr.yaml` and `qwen3.5-9b-vl-docvqa.yaml`, which are VLM SFT recipes for Qwen3.5-9B.

The online GRPO smoke is `examples/grpo/online/qwen3_5/online-grpo-qwen3.6-35b-a3b-smoke.yaml`. The async GRPO recipes with Environments are in `examples/grpo/environmental/qwen3_5/vllm/` (code contests, and the `-aime-`, `-exam-qa-` and `-react-math-` ep4 task recipes), and their ep1 siblings are in `sglang/`. You can sync weights with either `rollout_backend`, because both pinned engines read the fused expert pair that the gather emits ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

Ultrachat is multi-turn, so its SFT configs pin `jinja-templates/qwen3/qwen3-multiturn.jinja`. The Qwen3.6 MTP recipes pin `jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja`, as a reply without a think block scores far worse ([MTP heads](../optimization/mtp-heads.md#recipes)). If you see a first-step loss near 3.3 on `qwen3-multiturn.jinja`, it comes from that missing block. Qwen3.6-35B goes from 3.3 at step 0 to 0.83 after two optimizer steps. Train and serve under the same render.

When the run must match the served render exactly, use `jinja-templates/qwen3/qwen3.5-native.jinja`. It is the upstream `Qwen/Qwen3.5-35B-A3B` template used verbatim, with system messages, XML-form tools, thinking and the VLM vision placeholders ([Tool-call arguments](../data/dataset-formats.md#tool-call-arguments) covers a call's `arguments`). Qwen3's own upstream template ships as `qwen3/qwen3-native.jinja`.

The family also has the canonical example of each method. Qwen3.5-9B (dense) has DPO, SMPO and KTO in `examples/preference/qwen3_5/`, plus reward, classification and distillation, and Qwen3.6-35B-A3B has the GRPO task configs.

## Qwen3.8-27B

`Qwen/Qwen3.8-27B` is a dense `qwen3_5` checkpoint, so it loads through the dense Qwen3.5 path with no changes. It is a `Qwen3_5ForConditionalGeneration` with 64 layers, a hidden size of 5120 and one MTP layer, and `output_gate_type: swish` is the SiLU gate the Qwen3.5 classes already hard-code.

No SFT recipe is provided, but for env GRPO you can use `examples/grpo/environmental/qwen3_5/vllm/qwen3.8-27b-code-contests-notes-full-ep1-codeforces.yaml`. It runs six trainer GPUs against two MTP-drafting servers, since the step of the dense 27B is limited by the update rather than the generation.

The hub chat template is the same one used by Qwen3.8-Flash-Next. It behaves as follows:

- When thinking is on (the default), you can only use `xhigh` (the default), `medium` or `low` for `reasoning_effort`. Any other value raises a `TemplateError`, so online GRPO with `reasoning_effort: high` fails to render, and so does `random`, which can draw it. `xhigh` and `low` both add a system turn for the reasoning effort.
- `preserve_thinking` is true by default, so every assistant turn has a `<think>` block, which is empty when the message has no `reasoning_content`.

If those renders are not the training target you want, pin a Halo template with `force_chat_template`, like the Qwen3.8-27B env GRPO recipe does.

## Qwen3.8-2.4T-A95B

`Qwen/Qwen3.8-2.4T-A95B` is a text-only `Qwen3_5MoeForCausalLM`. Its `model_type` is `qwen3_5_moe_text`, which the family spec accepts.

It has 92 layers, 23 of which are full attention layers and 69 of which are linear attention layers. There are 512 routed experts with top-10 routing, and one shared expert. The hidden size is 8192, and there are 4 KV heads.

On the hub, the experts are stored fused, and that is also the format that the spec writes them in.

At 4.9 TB of bf16 weights, this model is about 610 GB per GPU at EP=8 (calculated), which is more than a B300 can hold. There is no recipe for it, and no GPU run has trained it.

## RL chat template

The Qwen3.6 code-contests async GRPO recipes pin `jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja` and
set `force_chat_template: true`. The servers run `--chat-template` on the same file (`VLLM_CHAT_TEMPLATE` in
the compose file). It is the hub template with the vision branch removed and carried reasoning always
rendered, for text-only tool use. It also has an extra line in the system block that states the
`reasoning_effort` for the episode. The hub template has no variable for that
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)).

The file keeps the hub's `enable_thinking` switch. If you set it to `false`, the reasoning block is closed in
the generation prompt ([Thinking off](../training-methods/async-grpo/reasoning.md#thinking-off)). If an
assistant turn carries no reasoning, the template renders an empty think block, the same as when you use the
hub template with `preserve_thinking: true`. With thinking on, `preserve_thinking: false` renders no think
block on such a turn. With thinking off, the closed empty block stays, because each turn was sampled after it.

The recipes that sample reasoning and then do not carry it (the thinking notes recipe and the SGLang recipes,
as `carry_reasoning` is only supported in vLLM) set `rollout_chat_template_kwargs: {preserve_thinking: false}`
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)).

A Qwen3.5 run pins `jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja`. It is the same cut of the Qwen3.5
hub template, with the same line, the same switch and `preserve_thinking: false`. It keeps two hub renders
that the Qwen3.6 file does not. One is that only the turns after the last user query render their reasoning,
or an empty block if they have none, and a turn before that query renders no reasoning. A code-contests nudge
or a ReAct observation is a user turn, so every turn before it loses its block. The other is that a boolean or
null tool argument is written as `True` or `None`.

Thinking is on in this file unless `enable_thinking` is false, on every size. That includes Qwen3.5-2B, where
the hub template turns thinking on only when the switch is true. vLLM derives the switch from the request's
level ([Thinking off](../training-methods/async-grpo/reasoning.md#thinking-off)), so the trainer must render
with thinking on too.

A Qwen3.8-27B run pins the `jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja` template. It is the hub
template cut to text-only tool use, with the hub's own effort lines and levels (see
[Qwen3.8-27B](#qwen38-27b)), `enable_thinking` and `preserve_thinking`.

It differs from the hub's in two ways. For `high` it renders the same text as the hub template does for
`xhigh`. And with `preserve_thinking: false`, a turn without any reasoning renders no block, whereas the hub
template renders an empty block after the last user query.

You can run every environment level, including `random`. If you turn thinking off, the template does not state
any level, so a run with thinking off takes a single one.

You serve both files the same way as the Qwen3.6 file, with the family's tool parser (see
[Rollout Servers](../infrastructure/rollout-servers.md#running-it)).
