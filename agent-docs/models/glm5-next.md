# GLM-5 Next

`Glm5NextForConditionalGeneration` (`zai-org/GLM-5.3-Flash`) is a composite VLM with 321B total and 18B active parameters. It is native in transformers (`model_type` `glm5_next`, text tower `glm5_next_text`), so no remote code is needed. Its 45 text layers mix KDA linear attention with DeepSeek sparse attention. Hyper-connections widen the cross-layer residual 4×, and a 288-expert sigmoid-routed MoE holds most of the parameters.

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support. Pipeline parallelism takes the text tower only (`GLM5_NEXT_PP`), and no stage may begin on a `shared` DSA indexer layer ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

## Architecture

- **Attention interleave.** The model has 34 `Glm5NextTextLinearAttention` layers, which are KDA (depthwise conv1d k=4 and a delta-rule scan), and 11 `Glm5NextTextAttention` layers, which are DSA (`indexed_attention`), an MLA with `q_lora_rank` 1536, `kv_lora_rank` 512 and qk 256 NoPE. A DSA layer comes every fourth layer, starting at index 3.

    No text layer applies a position encoding. The config refuses a non-zero `qk_rope_head_dim`, and the top-2048 `Glm5NextTextIndexer` applies no rotary either, so position reaches a DSA layer only through the indexer's pool boundaries. The CP gate reads `layer_types`, which spells `"linear_attention"`.

- **Hyper-connections** (`hc_mult: 4`, `hc_sinkhorn_iters: 20`, `hc_eps: 1e-6`). The per-layer `hc_attn_*` and `hc_ffn_*` tensors route the 4×-widened residual state across layers. The mHC mapping (a Sinkhorn-projected combine matrix) is computed in fp32 by upcasting its inputs and `fn` in the forward. On CUDA, the mapping and the mix run on the [hyper-connection kernels](../optimization/hyper-connection-kernels.md), and together they take about a sixth of the time they take on upstream's forwards ([Throughput](#throughput)).
- **MoE.** There are 288 routed experts and 1 shared expert at `moe_intermediate_size` 2048, and the first 3 layers are dense. Routing is sigmoid top-8 `noaux_tc` (`n_group` 1, so plain top-k) with `norm_topk_prob: true` and `routed_scaling_factor: 2.5`.

    `swiglu_limit: 10.0` clamps the GLU. The EP layer uses its own fused Triton clamped SwiGLU (`GluCombine.clamped_silu`, with the bound as a runtime kernel argument), latched into the generic fused-GLU seam the same way DeepSeek-V4 does ([GLM-4 → Fused SwiGLU](glm4.md#fused-swiglu)).

- **MTP.** The checkpoint has one MTP layer (index 45). Transformers drops it on load (`_keys_to_ignore_on_load_unexpected`), so every export ships without it. `mtp_loss_weight` [refuses the family](../optimization/mtp-heads.md), because its decoder class builds `attn_hc` and `ffn_hc` layers that the release's tail does not have, and the release stores the tail in fp8.

## Checkpoint conversion

The only release is fp8-e4m3 block-quantized: its `quantization_config` uses 128×128 blocks with fp32 per-block `*_scale_inv` sidecars. The KDA stack, norms, router, hyper-connection tensors and vision tower are not quantized. EP requires plain BF16 experts, so convert once:

```bash
D=/path/to/large/volume   # verified with df -h / findmnt
HF_HOME=$D/hf python scripts/before_training/convert_glm5_bf16.py \
    --model_id zai-org/GLM-5.3-Flash --output_dir $D/models/GLM-5.3-Flash-BF16
```

The conversion needs about 330 GB of download cache and 650 GB of output. It streams shard by shard, so host RAM stays bounded by `--max_shard_size`. Unquantized tensors keep their stored dtype, and the emitted `config.json` drops the `quantization_config`.

The family's fp32 pins are transformers' `_keep_in_fp32_modules_strict`: `e_score_correction_bias`, the router's `gate.weight`, `conv1d`, `dt_bias`, `A_log`, and each hyper-connection's `base` and `scale` (`attn_hc.*` and `ffn_hc.*`, the hub's `hc_attn_*` and `hc_ffn_*`). The hyper-connections' `fn` matrices are not among them. Every training loader casts the pinned parameters to the run dtype unless `fp32_non_ep_params` keeps them as fp32 masters ([Load precision](README.md#load-precision)). The `e_score_correction_bias` buffer stays fp32, and every Halo save keeps each at its trained dtype (`save_dtype_caster`).

## Model loading

The checkpoint is a composite VLM with no text-only CausalLM sibling in transformers, so `text_only_model` is refused for this family. The composite class loads through the shared VLM path, and a text-only dataset still takes the text data path ([SFT — VLMs](../training-methods/sft.md#vision-language-models)).

## EP layer

`EPGlm5NextMoELayer` (`halo/distributed/expert_parallel/families/glm5_next.py`) replaces `Glm5NextTextMoE`.

- Routing takes sigmoid scores, adds the fp32 `gate.e_score_correction_bias` for selection only, and uses the unbiased scores for the routed weight. It selects the top-8, then applies `norm_topk_prob` and `routed_scaling_factor`. The top-k weights are fp32, and the expert load is recorded for balancing.
- In the module, the experts are the fused `Glm5NextTextExperts.gate_up_proj [E, 2M, H]` and `down_proj [E, H, M]`, while the hub spells them per expert (`experts.{i}.gate_proj/up_proj/down_proj`). Transformers' weight converter restores the fused layout on load, and a `save_pretrained` with no EP layer puts them back in the per-expert spelling.

    An EP-gathered save writes the hub's vendor namespace (`hc_attn_*`, the KDA `f_a_proj`/`A_log` family, the split `q/k/v_conv1d`) and the experts per expert (`FUSED_SPLIT_PER_EXPERT`), so it matches the hub checkpoint's own layout and needs no un-fuse step. `unfuse_moe_experts.py` converts a checkpoint that carries the fused pair, and the lazy loaders and `from_pretrained` read either layout.

- The shared expert is one `Glm5NextTextMLP`, replicated per rank and added after the DeepEP combine.
- The 3 dense leading layers keep their plain MLP, since EP swaps MoE blocks only.

ETP uses the shared fused-GLU helper, which stores the gate and up halves as separate shards at `expert_tp_size > 1` ([ETP](../parallelism/expert-tensor-parallelism.md#limitations)).

EP loads take the lazy safetensors path. The hub checkpoint keeps a vendor namespace: hc tensors, the KDA `forget_gate` family, a three-source `q/k/v_conv1d → conv1d` merge and per-expert projections. The lazy loaders plan their keys on transformers' `glm5_next` conversion, the same way `from_pretrained` does, and fuse only this rank's experts. They are bit-exact against `from_pretrained` (`tests/gpu/parallelism/ep/test_lazy_load_converted.py`).

No rank holds the full 321B model in host memory ([host RAM under the lazy path](../parallelism/large-scale-scenarios.md#other-300b-class-checkpoints)). At ep8 the page cache takes about 628 GB node-wide (the bf16 conversion minus the MTP tail, shared by the 8 ranks). Each rank's host RSS peaks at 73–75 GiB while its shard handles are open and falls to 2.3 GiB after. The 2× transient from the per-expert gate+up fusion (about 1.2 GB per layer) is on the GPU.

## RL weight sync

Online and environmental GRPO sync the family into both pinned engines, vLLM 0.32.0 and SGLang 0.5.22, each as `Glm5NextForConditionalGeneration`. The push sends the hub spelling, covering the per-expert `gate_proj`/`up_proj`/`down_proj` and the shared expert, the KDA `q`/`k`/`v` projections, `b`/`f_a`/`g_a`/`f_b`/`g_b`, the split `q_conv1d`/`k_conv1d`/`v_conv1d` that the reverse of transformers' `conv1d` merge produces, the DSA indexer, the `hc_attn_*`/`hc_ffn_*` tensors, the router weight and the vision tower. `gate.e_score_correction_bias` is not pushed while `moe_balancing: none`: vLLM skips it on reload and SGLang keeps the launch value. `tests/cpu/grpo/test_glm5_next_engine_loader_names.py` checks the push against the names both loaders map, recorded from the images.

SGLang's hyper-connection path reads `hc_attn_fn`/`hc_ffn_fn` live on every forward (`hc_norm_weight=None`), so it has no cached padded copy of the mix weight to go stale, unlike [Qwen3.8-Flash-Next](qwen4_exp.md#rl-weight-sync).

The rows of `tests/gpu/trainers/grpo/test_weight_push_exact.py --family glm5_next` use a tiny random checkpoint written by `--write-checkpoint`. They check that an unchanged push is bit-identical, along with a scaled control and one real optimizer step. None has run against a live server. The checkpoint's config carries the release keys both engines read and transformers' class does not declare, such as `mhc` and `index_kpool_compress`. It also carries the release's attention, indexer and KDA head dims, which the engines' sparse-MLA and indexer kernels gate, and the release's vision patch, merge, image and head sizes, which the engines' processors and vision rotary gate. Layers, experts, hidden size, vision depth and vocabulary stay tiny. The name-for-name `--reach` rows leave the family out, since scaling an indexer weight cannot move the log-probs.

The two engines take these serving flags, set through `SGLANG_EXTRA_ARGS` and `VLLM_EXTRA_ARGS` in [Rollout Servers](../infrastructure/rollout-servers.md):

- **SGLang: `--mamba-track-interval 1024`** is for an `index_kpool` of 8 or 16. The engine's DSA page is 64 x `index_kpool` tokens, and the hybrid-linear radix cache the family resolves to (`extra_buffer`) asserts that `mamba_track_interval` (default 256) is a multiple of the page size, so such a launch without the flag exits at argument resolution. The release's `index_kpool` of 4 gives a 256-token page, which the default tiles. Transformers' default of 16, which the tiny `--write-checkpoint` checkpoint keeps, gives a page of 1,024 tokens, the flag's value. A larger `index_kpool` needs a multiple of its own page (2,048 tokens at 32).
- **SGLang: `--skip-server-warmup`** is optional. For any model it advertises as image-capable, the server's startup warmup is a chat request with a 32x32 PNG, so a text-only launch still runs the vision tower once. A vision config the engine cannot run kills the scheduler there, in the prefill graph path. The tiny checkpoint's vision tower carries the release's patch, merge, image and head sizes, so the warmup passes. Use the flag to skip it for a checkpoint whose vision tower is not release-sized.
- **vLLM: `--limit-mm-per-prompt.image 0 --limit-mm-per-prompt.video 0`** is optional, and the same as `--limit-mm-per-prompt '{"image":0,"video":0}'`. RL feeds the text tower only, and the flag skips the vision-encoder profiling, which fails on a vision tower whose patch size differs from the 14 px the processor cuts (`shape '[32000, -1, 2, 4, 4]'`).

## RL chat template

An env-GRPO run pins `jinja-templates/glm/glm5.3-reasoning-effort.jinja` with `force_chat_template: true` and serves
that same file ([Chat template](../training-methods/async-grpo/episodes.md#chat-template)). It is the hub template,
except that its effort turn (`<|system|>Reasoning effort: <level>.`, ahead of the tools) states the episode's
`reasoning_effort` as every effort template writes it
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)). The hub's own turn reads `low` and
`high` and states `Max` for any other level, so it would rank `medium` above `high`. With no level, this template
renders no effort turn, where the hub's states `Max`. Everything else renders as the hub copy in
`tests/common/hub_templates/` (`tests/cpu/config/test_glm53_effort_template.py`):

- Thinking is always on. The hub template has no `enable_thinking` switch, so
  [thinking off](../training-methods/async-grpo/reasoning.md#thinking-off) refuses this one.
- `clear_thinking` keeps its hub default, `false`, so every turn renders the reasoning it carries.
- A turn with no reasoning renders the hub's empty `<think></think>`, or no block when `preserve_thinking` is
  `false`. If a run samples reasoning and carries none, set
  `rollout_chat_template_kwargs: {preserve_thinking: false}`, as the
  [Qwen3.6 recipes](qwen3_5.md#rl-chat-template) do.

See [Rollout Servers](../infrastructure/rollout-servers.md#running-it) for the tool and reasoning parsers,
and [RL weight sync](#rl-weight-sync) for the rest of the family's flags.

## Router balancing

The router carries a native fp32 `e_score_correction_bias` buffer, the slot GLM-4 uses. The forward honors `output_router_logits`, so `moe_balancing: auto` resolves to `aux_loss`, as on Laguna. The switch-style aux loss softmaxes the raw router logits, so it balances the unbiased routing, not the selection `e_score_correction_bias` shifts. Explicit `bias_update` uses the native buffer instead. [BalancingBiasCallback](../training-methods/callbacks.md#balancingbiascallback) sign-updates it, and it exports with every checkpoint, so a served copy routes on it.

## Attention

Upstream declares `_supports_flash_attn = False`, so SDPA is the only fast backend. Pin `attn_implementation: sdpa`, though the resolver diverts any flash request there itself. The KDA layers use their own linear-attention kernels regardless of the backend choice, and their autotune choices can change a run's logits across fresh caches ([Docker](../infrastructure/docker.md#baked-in-environment-variables)). They reach `fla` through the hub-kernel funnel, which would silently capture the torch scan if Halo did not repair it. On Blackwell they share the delta-rule state kernel, which fla autotunes only over its `num_warps=2` configs there ([Qwen3.5 → Linear attention](qwen3_5.md#linear-attention-qwen3_5moegateddeltanet)).

The 11 DSA layers keep `config._attn_implementation == "sdpa"` and its boolean `[B, 1, S, S]` mask, but on Blackwell and Hopper the `sdpa` slot of `modeling_glm5_next` is `masked_matmul_attention` (`halo/models/attention/masked_matmul.py`, [how it works](../optimization/flash-attention.md#masked-matmul-attention)). Any call it does not serve falls through to the library's SDPA. `HALO_DSA_MATMUL` switches it on or off ([Configuration Reference](../reference/configuration-reference.md#environment-variables)), and `0` keeps stock SDPA throughout. On Hopper, stock SDPA would run these layers on cuDNN. Under a cuDNN before 9.26, the cuDNN SDPA guard turns cuDNN off, and the layers would run on the mem-efficient kernel, whose backward is about 4.7 times slower than cuDNN's on H200 ([timings](../optimization/flash-attention.md#masked-matmul-attention)). A [tree](#tree-packing) forward that carries a plan attends inside its own forward and never reaches this slot.

A DSA query reads about 1,900 keys, at most 2,051, under a mask as wide as the row. Torch's mem-efficient kernel is a general one that scores every key of the row, and its backward costs about 7.4× its forward. The matmul kernel runs a forward, its recompute and a backward 4.95× faster at 8k and 5.13× at 16k ([numbers](../optimization/flash-attention.md#masked-matmul-attention)).

On a 7-layer cut at `ep1` and 32,752 tokens, the per-token gap to an fp32 reference is 0.0195 with both kernels on and 0.0232 with neither, and top-k disagreement is 1.00% against 1.34%. With the hyper-connection kernels off, the DSA kernel's forward is bit-identical to SDPA's.

On a padded batch, the DSA indexer scores a bounded number of one row's queries per call (`patch_glm5_next_indexer`, `halo/models/attention/dsa_indexer.py`), where upstream scores every query against every key pool at once. At the release's 32 indexer heads and 4-token pools, upstream's call makes three `[B, S, 32, S / 4]` score tensors, which take 96 bytes a squared token in fp32, as an SFT step runs them (no autocast), and 48 in bf16 under bf16 autocast. Past one row it also broadcasts the pool keys across the queries, another 128 bytes a squared token in fp32. On CPU in fp32 at the release's indexer sizes, upstream's call holds up to 24.3 GiB of tensors for one row of 16,384 tokens, against up to 1.5 GiB for the chunked call at that length and 1.9 GiB at 32,768.

The chunked selection runs upstream's grouping and selection on each chunk of queries, reading the valid-token counts the model passes the indexer, so it returns upstream's keys bit for bit. `tests/cpu/models/test_glm5_next_dsa_indexer.py` pins this on CPU for one-row, right-padded and left-padded batches on a shrunk indexer (8 heads, `index_topk` 8, `index_kpool` 4). At the release's sizes (32 heads, `index_topk` 2,048) a single CPU check on those batches at 8,192 and 16,384 tokens matched, but no test pins this. The mask the attention reads remains, and it also grows with the square of the row, at 5 bytes a squared token. A forward with a cache keeps upstream's indexer, as do packed documents, whose counts come as one row.

## Throughput

The figures are with both kernels on, and those in parentheses are with torch's general kernel and upstream's hyper-connections. Each arm is one run on B300 with padded rows of real text and reentrant checkpointing, except `pp2 × ep8`, which uses non-reentrant because it refuses reentrant.

| Run | Layout, `max_length` | tok/s/GPU | s/step | Peak allocated, GiB |
|---|---|---:|---:|---:|
| LoRA, one 8-GPU machine | `ep8`, 8,192 | 2,840 (1,282) | 21.89 (48.52) | 133.0–133.5 (132.3–134.4) |
| | `ep8`, 16,384 | 2,390 (893) | 51.93 (138.89) | 175.6–176.8 (176.6–177.8) |
| Full fine-tune, two 8-GPU machines | `ep16` global, 8,192 | 1,504 (913) | 20.63 (33.99) | 212.7–214.1 |
| | `pp2 × ep8`, 8,192 | 2,423 (about 1,060) | 12.82 (29.29) | 218.0–218.7 / 197.5–197.9 |

- The PP rate counts attended tokens ([how a PP rate is counted](../parallelism/pipeline-parallelism.md#measured-throughput)). PP leads `ep16` by 1.61×, and by 1.16× on the general kernels.
- A LoRA run at `ep8` with r=64 on every adaptable linear, `fsdp_reshard_after_backward: false` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` fits rows of 32,760 tokens with one row a GPU. It peaks at 243 GiB of 267.7 there and runs 1,561 tok/s/GPU, while the default allocator runs out of memory at that length. Its micro-steps hold rows of one length on every rank, because a micro-step runs at its longest row.
- `ep8` with DP runs out of memory in the first optimizer step, about 3 minutes in, and no gate refuses it beforehand. At 40.2B trainable parameters per rank, AdamWBF16's state takes the allocation to 243–250 GiB of 267.7.
- The LoRA rows are long real-text rows, averaging about 7,760 and 15,520 tokens, rendered with `glm-chat.jinja`. The shipped recipe reads `ultrachat_200k` at about 1,140 tokens a row under `glm5-chat.jinja`. It ran 5 steps on a cold cache, which gives no steady rate, and its loss and rate are not comparable to these rows.
- Raising `max_length` still lowers tok/s, but less than on the general kernels: 16% from 8k to 16k against 30%. A query's keys are capped at 2,051, but each tile's forward still scores its crop up to its last selected key.
- MFU charges a DSA layer `index_topk`, 2,048 keys, plus the pooled indexer.

![One LoRA step at EP8 and 8,192 tokens by part, sorted by what each takes with both kernels on: DSA attention 21.91 s to 4.63 s, MoE compute 4.50 s on both, MoE router, dispatch and combine 3.99 s to 3.67 s, KDA conv, projections, gate and output 3.28 s to 3.27 s, KDA scan 3.06 s on both, DSA projections, indexer and mask 1.84 s to 1.83 s, everything else 1.97 s to 1.78 s, hyper-connection weights 7.17 s to 1.31 s, hyper-connection mix 3.39 s to 0.44 s](../assets/benchmarks/glm_step_split.png)

On a per-part clock, which adds about 2.6 s, that step takes 24.5 s against 51.1. DSA attention (18.9%) and MoE compute (18.4%) are its largest parts, then MoE router, dispatch and combine (15.0%), KDA conv, projections, gate and output (13.4%) and the KDA scan (12.5%). Every expert call runs grouped GEMM, with no per-expert loop.

## Limitations

- **CP.** It is refused, because 34 of 45 layers are a KDA linear recurrence over the sequence axis. Validation rejects both the `Glm5NextTextLinearAttention` module and any `layer_types` containing `"linear_attention"` ([Context Parallelism](../parallelism/context-parallelism.md#supported-model-architectures)).
- **TP.** There is no shard plan for this model, because the DSA indexer and the KDA projections have no sound sharding. A `tensor_parallel_size > 1` run is therefore rejected (zero shardable layers).
- **Packing.** Flat packing does not isolate either layer type: both get only the 2D padding mask, so the DSA layers attend across the documents in a packed row and the KDA conv/scan carries state across them ([Collators](../data/collators.md#document-isolation-under-packing)). This family has no varlen backend, so `dense_packing_leaks` on its spec refuses flat `packing` regardless of `allow_cross_document_linear_attention`. `padding_free` is also refused on SDPA, and packing is refused under pipeline parallelism ([PP packing](../parallelism/pipeline-parallelism.md#packing)). [Tree packing](#tree-packing) isolates both layer types. Otherwise use padded rows.

## Tree packing

`tree_packing: true` ([Tree Packing](../optimization/tree-packing.md)) leaves the resolved backend (SDPA) in place for plan-less forwards. Under a plan neither layer type reaches the attention interface, so `tree_full_attention` is refused.

- **KDA layers** follow the same pattern as GatedDeltaNet: the conv runs each node behind the last 3 tokens on its path, and the KDA scan (fla `chunk_kda`) runs one tree depth at a time, starting from the parent's final state.
- **DSA layers** select along each token's own path. The indexer's 4-token pools are a token and its path predecessors, and a query's candidates are the pools whose last token precedes it on its path, plus its incomplete tail pool. Attention over the selected keys runs on the 512-wide MLA latent with `kv_b_proj` folded in, not on a dense `[T, T]` mask. Under autocast it reads the folded query and the latent in the autocast dtype. An adapter on `kv_b_proj`, a quantized load (`load_in_4bit`/`load_in_8bit`, or the fp8 release before [conversion](#checkpoint-conversion)) and a training-time `attention_dropout` are refused before the model loads (a regex target at the first tree batch). Drop `kv_b_proj` from the [LoRA example](#configs)'s `lora_target_modules`.

The plan comes with every batch, so plain documents packed into one row are isolated too, in both layer types. `jinja-templates/glm/glm5-chat.jinja` renders every turn byte for byte as the hub template renders GLM-5's own non-thinking turn (`<|assistant|><think></think>` and the answer), without the hub's `Reasoning Effort` system line and with `<|endoftext|>` on the final turn (`tests/cpu/data/test_glm5_chat_template.py`, against the hub template vendored at one revision). Its generation prompt closes the empty block, so a model served with it answers directly, while the hub template's opens `<think>`. `glm5-chat.jinja` refuses tool definitions, tool calls and tool results instead of dropping them, because it does not render the hub's tool format. On top of the options tree packing requires (`packing`, `tree_share_markers`, `train_on_completions_only`), a GLM-5 run sets:

```yaml
attn_implementation: sdpa
tree_packing: true
chat_template: jinja-templates/glm/glm5-chat.jinja
force_chat_template: true
assistant_message_template: "<|assistant|>"
```

## Configs

`examples/sft/glm5_next/glm-5.3-flash-ultrachat-ep-lora.yaml` trains LoRA and expert LoRA at EP=8 on one 8-GPU
machine. It holds 105.6 GiB allocated and 109.4 GiB on the device after a load of about 45 s. Saving with
`merge_expert_lora_on_save` takes about 8 minutes and 612 GiB on disk. It renders with `glm5-chat.jinja`,
GLM-5's own non-thinking turn ([Tree packing](#tree-packing)), while GLM-4's `glm-chat.jinja` writes a lone
`</think>` that GLM-5 never does.

For tool-use data, use the hub template (leave `chat_template` unset and set
`assistant_message_template: "<|assistant|>"`). It keeps the `Reasoning Effort` line and each turn's `<think>` block as
served, and its generation prompt is the engines' own. The row maps close the last assistant turn it leaves open with
the role marker the template writes after such a turn
([Collators](../data/collators.md#eos-pad-and-the-response-template)).

The config points `model_name_or_path` at the BF16 conversion output above. Full fine-tuning takes two 8-GPU machines ([rates](#throughput)). It runs either as `pp2 × ep8` on padded rows or as cross-node EP (`ep_scope: global`, such as EP=16 across two machines), where the Gin dispatch ceiling caps `per_device_train_batch_size × max_length` at 8192 tokens per rank ([DeepEP](../infrastructure/deepep.md#expert-parallelism-over-aws-efa)).
