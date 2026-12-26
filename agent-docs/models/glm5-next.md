# GLM-5 Next

`Glm5NextForConditionalGeneration` (`zai-org/GLM-5.3-Flash`) is a composite VLM with 321B total parameters and 18B active. Most of the parameters are in a 288-expert sigmoid-routed MoE. Its 45 text layers use a mix of KDA linear attention and DeepSeek sparse attention, and hyper-connections widen the cross-layer residual by 4×. You don't need remote code, because the model is native in transformers (`model_type` `glm5_next`, text tower `glm5_next_text`).

See the [compatibility matrix](README.md#compatibility-matrix) for per-axis support. For pipeline parallelism only the text tower is supported (`GLM5_NEXT_PP`), and no stage may start on a `shared` DSA indexer layer ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

## Architecture

- **Attention interleave.** The model has 34 `Glm5NextTextLinearAttention` layers and 11 `Glm5NextTextAttention` layers. The linear ones are KDA, which is a depthwise conv1d with k=4 and a delta-rule scan. The other 11 are DSA (`indexed_attention`), an MLA with `q_lora_rank` 1536, `kv_lora_rank` 512 and qk 256 NoPE. A DSA layer comes every fourth layer, starting at index 3.

    No text layer applies a position encoding. The config refuses a non-zero `qk_rope_head_dim`, and the top-2048 `Glm5NextTextIndexer` doesn't use rotary either, so position can only reach a DSA layer through the pool boundaries in the indexer. The CP gate reads `layer_types`, which spells the linear-attention layers `"linear_attention"`.

- **Hyper-connections** (`hc_mult: 4`, `hc_sinkhorn_iters: 20`, `hc_eps: 1e-6`). The residual state is widened 4×, and the per-layer `hc_attn_*` and `hc_ffn_*` tensors route it across layers. The mHC mapping is a Sinkhorn-projected combine matrix. It's computed in fp32, by upcasting its inputs and `fn` in the forward. The [hyper-connection kernels](../optimization/hyper-connection-kernels.md) run both the mapping and the mix on CUDA, and the two together take about a sixth of the time they take on upstream's forwards ([Throughput](#throughput)).
- **MoE.** The first 3 layers are dense. The rest have 288 routed experts and 1 shared expert, at `moe_intermediate_size` 2048. Routing is sigmoid top-8 `noaux_tc`, and with `n_group` 1 it's plain top-k. The config also has `norm_topk_prob: true` and `routed_scaling_factor: 2.5`.

    The GLU is clamped by `swiglu_limit: 10.0`. The EP layer has its own fused Triton kernel for the clamped SwiGLU, `GluCombine.clamped_silu`, which gets the bound as a runtime argument. It is latched into the generic fused-GLU seam the same way DeepSeek-V4 does it ([GLM-4 → Fused SwiGLU](glm4.md#fused-swiglu)).

- **MTP.** The checkpoint has a single MTP layer (index 45). Transformers drops it on load (`_keys_to_ignore_on_load_unexpected`), so every export ships without it. `mtp_loss_weight` [refuses the family](../optimization/mtp-heads.md), because the family's decoder class creates `attn_hc` and `ffn_hc` layers which the release does not have in its tail, and the release stores its tail in fp8.

## Checkpoint conversion

EP requires plain BF16 experts, and the only release is fp8-e4m3 block-quantized. It has a `quantization_config` with 128×128 blocks, and it stores the `*_scale_inv` sidecars as fp32 per block. The KDA stack, the norms, the router, the hyper-connection tensors and the vision tower are not quantized. You therefore need to convert the release once:

```bash
D=/path/to/large/volume   # verified with df -h / findmnt
HF_HOME=$D/hf python scripts/before_training/convert_glm5_bf16.py \
    --model_id zai-org/GLM-5.3-Flash --output_dir $D/models/GLM-5.3-Flash-BF16
```

The conversion streams shard by shard, so the amount of host RAM it uses is bounded by `--max_shard_size`. It needs about 330 GB of download cache and 650 GB of output. The emitted `config.json` drops the `quantization_config`, and unquantized tensors keep the dtype that they were stored in.

For this model family, the fp32 pins are what transformers puts in `_keep_in_fp32_modules_strict`: `e_score_correction_bias`, the router's `gate.weight`, `conv1d`, `dt_bias`, `A_log`, and each hyper-connection's `base` and `scale` (`attn_hc.*` and `ffn_hc.*`, the hub's `hc_attn_*` and `hc_ffn_*`). The hyper-connections' `fn` matrices are not pinned. When you load a checkpoint for training, every loader casts the pinned parameters to the dtype of the run, unless `fp32_non_ep_params` keeps them as fp32 masters ([Load precision](README.md#load-precision)). `e_score_correction_bias` is a buffer and remains fp32, and every Halo save keeps each of them in its trained dtype (`save_dtype_caster`).

## Model loading

You can't use `text_only_model` with this family. It is refused, because the checkpoint is a composite VLM and transformers has no text-only CausalLM sibling for it. The composite class loads through the shared VLM path, and a text-only dataset still takes the text data path ([SFT — VLMs](../training-methods/sft.md#vision-language-models)).

## EP layer

`EPGlm5NextMoELayer` (`halo/distributed/expert_parallel/families/glm5_next.py`) replaces `Glm5NextTextMoE`.

- Routing is sigmoid. The fp32 `gate.e_score_correction_bias` is added for selection only, and the unbiased scores are used for the routed weight. Once the top-8 experts are selected, `norm_topk_prob` and `routed_scaling_factor` are applied. The top-k weights are fp32, and the expert load is recorded for balancing.
- On the hub, the experts are spelled one by one (`experts.{i}.gate_proj/up_proj/down_proj`). In the module they are the fused `Glm5NextTextExperts.gate_up_proj [E, 2M, H]` and `down_proj [E, H, M]`. Transformers' weight converter restores the fused layout on load, but a `save_pretrained` without an EP layer puts them back in the per-expert spelling.

    An EP-gathered save is written in the same layout as the hub checkpoint, with the hub's vendor namespace (`hc_attn_*`, the KDA `f_a_proj`/`A_log` family, the split `q/k/v_conv1d`) and the experts saved per expert (`FUSED_SPLIT_PER_EXPERT`). It therefore needs no un-fuse step.

    The `unfuse_moe_experts.py` script converts a checkpoint that carries the fused pair. The lazy loaders and `from_pretrained` can read either layout.

- The shared expert is a single `Glm5NextTextMLP`, replicated on each rank and added after the DeepEP
  combine.
- The 3 leading layers are dense and keep their plain MLP, because EP only swaps out MoE blocks.

When `expert_tp_size > 1`, ETP stores the gate and up halves as separate shards, using the shared fused-GLU helper ([ETP](../parallelism/expert-tensor-parallelism.md#limitations)).

EP loads use the lazy safetensors path. The hub checkpoint uses a vendor namespace, so the lazy loaders have to handle hc tensors, the KDA `forget_gate` family, a `q/k/v_conv1d → conv1d` merge with three sources, and per-expert projections. They plan their keys on the same transformers `glm5_next` conversion that `from_pretrained` uses, fuse only the experts that live on this rank, and are bit-exact against `from_pretrained` (`tests/gpu/parallelism/ep/test_lazy_load_converted.py`).

The full 321B model is never in host memory on any one rank ([host RAM under the lazy path](../parallelism/large-scale-scenarios.md#other-300b-class-checkpoints)). At ep8, each rank's host RSS peaks at 73–75 GiB while its shard handles are open, and falls to 2.3 GiB after. The 8 ranks share a page cache that takes about 628 GB node-wide, which is the bf16 conversion minus the MTP tail. Fusing gate and up per expert has a 2× transient (about 1.2 GB per layer), and that is on the GPU.

## RL weight sync

You can sync the family into both pinned engines, vLLM 0.32.0 and SGLang 0.5.22, with online and environmental GRPO. Each engine runs it as `Glm5NextForConditionalGeneration`.

The push sends the hub spelling. It covers the router weight, the shared expert, the per-expert `gate_proj`/`up_proj`/`down_proj`, the `hc_attn_*`/`hc_ffn_*` tensors, the DSA indexer and the vision tower. For KDA it covers the `q`/`k`/`v` projections, `b`/`f_a`/`g_a`/`f_b`/`g_b`, and the split `q_conv1d`/`k_conv1d`/`v_conv1d` that the reverse of transformers' `conv1d` merge produces. While `moe_balancing: none`, `gate.e_score_correction_bias` is not pushed. vLLM skips it on reload, and SGLang keeps the value from launch.

The names that both loaders map were recorded from the images, and `tests/cpu/grpo/test_glm5_next_engine_loader_names.py` checks the push against them.

Unlike with [Qwen3.8-Flash-Next](qwen4_exp.md#rl-weight-sync), SGLang has no cached padded copy of the mix weight here that could go stale, because its hyper-connection path reads `hc_attn_fn`/`hc_ffn_fn` live on every forward (`hc_norm_weight=None`).

The rows in `tests/gpu/trainers/grpo/test_weight_push_exact.py --family glm5_next` check that an unchanged push is bit-identical, and also check a scaled control and one real optimizer step. They use a tiny random checkpoint that was created with `--write-checkpoint`. None of these have been run against a live server.

The checkpoint's layers, experts, hidden size, vision depth and vocabulary are all tiny. It uses the release's attention, indexer and KDA head dims, because the engines' sparse-MLA and indexer kernels gate them, and the release's vision patch, merge, image and head sizes, because the engines' processors and vision rotary gate those. Its config also has the release keys that both engines read but the transformers class does not declare, such as `mhc` and `index_kpool_compress`.

The name-for-name `--reach` rows do not include the family, since scaling an indexer weight cannot move the log-probs.

The two engines accept these serving flags, which you set through `SGLANG_EXTRA_ARGS` and `VLLM_EXTRA_ARGS` in [Rollout Servers](../infrastructure/rollout-servers.md):

- **SGLang: `--mamba-track-interval 1024`** is for an `index_kpool` of 8 or 16. The engine's DSA page size is 64 x `index_kpool` tokens, and the hybrid-linear radix cache that the family resolves to (`extra_buffer`) asserts that `mamba_track_interval` (default 256) is a multiple of the page size. If you launch with such an `index_kpool` and without this flag, the engine exits when it resolves the arguments. The release's `index_kpool` of 4 gives a page size of 256 tokens, which the default tiles. Transformers' default of 16, which the tiny `--write-checkpoint` checkpoint keeps, gives a page size of 1,024 tokens, which is the value of the flag. A larger `index_kpool` needs a multiple of its own page size (2,048 tokens for an `index_kpool` of 32).
- **SGLang: `--skip-server-warmup`** is optional. For any model that it advertises as image-capable, the server's startup warmup is a chat request with a 32x32 PNG, so even a text-only launch runs the vision tower once. If the engine cannot run the vision config, the scheduler dies there, in the prefill graph path. The tiny checkpoint's vision tower has the same patch, merge, image and head sizes as the release, so the warmup passes. Use this flag to skip the warmup if you have a checkpoint whose vision tower is not release-sized.
- **vLLM: `--limit-mm-per-prompt.image 0 --limit-mm-per-prompt.video 0`** is optional, and the same as `--limit-mm-per-prompt '{"image":0,"video":0}'`. RL only feeds the text tower, and the flag skips the profiling of the vision encoder, which fails if the vision tower uses a patch size other than the 14 px that the processor cuts (`shape '[32000, -1, 2, 4, 4]'`).

## RL chat template

An env-GRPO run pins `jinja-templates/glm/glm5.3-reasoning-effort.jinja` with `force_chat_template: true` and
serves that same file ([Chat template](../training-methods/async-grpo/episodes.md#chat-template)). This is the
hub template with one change, in the turn for the reasoning effort, `<|system|>Reasoning effort: <level>.`,
which comes before the tools. This template writes the episode's `reasoning_effort` there the way every effort
template does ([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)).

The hub's own turn reads `low` and `high`, and states `Max` for any other level, so it would rank `medium`
above `high`. With no level, this template doesn't render an effort turn, while the hub template states `Max`.

Everything else renders the same as the hub copy in `tests/common/hub_templates/`
(`tests/cpu/config/test_glm53_effort_template.py`):

- Thinking is always on. The hub template has no `enable_thinking` switch, so
  [thinking off](../training-methods/async-grpo/reasoning.md#thinking-off) refuses this one.
- `clear_thinking` keeps its hub default of `false`, so every turn renders the reasoning it carries.
- A turn with no reasoning renders the hub's empty `<think></think>`, or no block if `preserve_thinking` is
  `false`. If a run samples reasoning but doesn't carry any, set
  `rollout_chat_template_kwargs: {preserve_thinking: false}`, as the
  [Qwen3.6 recipes](qwen3_5.md#rl-chat-template) do.

See [Rollout Servers](../infrastructure/rollout-servers.md#running-it) for the tool and reasoning parsers,
and [RL weight sync](#rl-weight-sync) for the rest of the family's flags.

## Router balancing

The router has a native fp32 `e_score_correction_bias` buffer, which is the slot that GLM-4 uses. With `moe_balancing: auto` you get `aux_loss`, the same as on Laguna, because the forward honors `output_router_logits`. That loss is the switch-style one. It takes a softmax over the raw router logits, so what it balances is the unbiased routing, not the selection that `e_score_correction_bias` shifts.

If you set `bias_update` explicitly, Halo uses the native buffer instead. [BalancingBiasCallback](../training-methods/callbacks.md#balancingbiascallback) applies sign updates to it, and since the buffer is exported with every checkpoint, a served copy of the model routes on it too.

## Attention

Upstream declares `_supports_flash_attn = False`, so SDPA is the only fast attention backend. Pin `attn_implementation: sdpa`, even though the resolver would send any flash request there anyway.

The KDA layers use their own linear-attention kernels whatever backend you choose. The autotune choices of those kernels can change the logits of a run across fresh caches ([Docker](../infrastructure/docker.md#baked-in-environment-variables)). The layers call into `fla` through the hub-kernel funnel, which would silently capture the torch scan if Halo did not repair it. On Blackwell, they share the delta-rule state kernel, which fla only autotunes over its `num_warps=2` configs there ([Qwen3.5 → Linear attention](qwen3_5.md#linear-attention-qwen3_5moegateddeltanet)).

On Blackwell and Hopper, the `sdpa` slot of `modeling_glm5_next` is `masked_matmul_attention` (`halo/models/attention/masked_matmul.py`, [how it works](../optimization/flash-attention.md#masked-matmul-attention)), and the 11 DSA layers run on it. They keep their `config._attn_implementation == "sdpa"` and the boolean `[B, 1, S, S]` mask. Whatever call this function doesn't serve falls through to the library's SDPA. A [tree](#tree-packing) forward that carries a plan does its attention inside its own forward and never reaches this slot.

You can turn the function on or off with `HALO_DSA_MATMUL` ([Configuration Reference](../reference/configuration-reference.md#environment-variables)). With `0`, you keep stock SDPA everywhere. On Hopper that would mean running these layers with cuDNN. However, under a cuDNN before 9.26, the cuDNN SDPA guard turns cuDNN off, so the layers would run on the mem-efficient kernel, which is about 4.7 times slower in the backward than cuDNN on H200 ([timings](../optimization/flash-attention.md#masked-matmul-attention)).

The mask of a DSA query is as wide as the row, but the query only reads about 1,900 keys, at most 2,051. Torch's mem-efficient kernel is a general kernel. It scores every key in the row, and its backward costs about 7.4× its forward. Compared to it, the matmul kernel runs a forward, its recompute and a backward 4.95× faster at 8k and 5.13× faster at 16k ([numbers](../optimization/flash-attention.md#masked-matmul-attention)).

With the hyper-connection kernels off, the DSA kernel's forward is bit-identical to SDPA's. With both kernels on, the per-token gap to an fp32 reference is 0.0195, and with neither it is 0.0232, on a 7-layer cut at `ep1` and 32,752 tokens. The top-k disagreement is 1.00% with both on and 1.34% with neither.

Upstream's DSA indexer scores every query against every key pool at once. On a padded batch, Halo's version scores a bounded number of one row's queries per call instead (`patch_glm5_next_indexer`, `halo/models/attention/dsa_indexer.py`).

At the release's 32 indexer heads and 4-token pools, upstream's call creates three `[B, S, 32, S / 4]` score tensors. An SFT step runs them in fp32 (no autocast), where they take 96 bytes a squared token. Under bf16 autocast they are in bf16 and take 48. Past one row, upstream also broadcasts the pool keys across the queries, which is another 128 bytes a squared token in fp32.

For one row of 16,384 tokens, upstream's call holds up to 24.3 GiB of tensors, and the chunked call holds up to 1.5 GiB. At 32,768 tokens, the chunked call holds up to 1.9 GiB. These numbers are on CPU in fp32, at the release's indexer sizes.

On each chunk of queries, the chunked selection runs the same grouping and selection as upstream, reading the valid-token counts that the model passes to the indexer, so it returns the same keys as upstream, bit for bit. `tests/cpu/models/test_glm5_next_dsa_indexer.py` pins this on the CPU, for one-row, right-padded and left-padded batches, using a smaller indexer (8 heads, `index_topk` 8, `index_kpool` 4). At the release's sizes (32 heads, `index_topk` 2,048), a single CPU check on those batches at 8,192 and 16,384 tokens matched, but no test pins this.

The mask that the attention reads remains. It also grows with the square of the row, at 5 bytes a squared token. A forward with a cache uses upstream's indexer, as do packed documents, whose counts come as one row.

## Throughput

Each of these arms is one run on B300, using padded rows of real text. The figures are with both kernels on, and the ones in parentheses are with torch's general kernel and upstream's hyper-connections. Checkpointing is reentrant, except for `pp2 × ep8`, which refuses reentrant and uses non-reentrant.

| Run | Layout, `max_length` | tok/s/GPU | s/step | Peak allocated, GiB |
|---|---|---:|---:|---:|
| LoRA, one 8-GPU machine | `ep8`, 8,192 | 2,840 (1,282) | 21.89 (48.52) | 133.0–133.5 (132.3–134.4) |
| | `ep8`, 16,384 | 2,390 (893) | 51.93 (138.89) | 175.6–176.8 (176.6–177.8) |
| Full fine-tune, two 8-GPU machines | `ep16` global, 8,192 | 1,504 (913) | 20.63 (33.99) | 212.7–214.1 |
| | `pp2 × ep8`, 8,192 | 2,423 (about 1,060) | 12.82 (29.29) | 218.0–218.7 / 197.5–197.9 |

- PP is 1.61× as fast as `ep16`, and 1.16× as fast on the general kernels. The PP rate counts attended tokens ([how a PP rate is counted](../parallelism/pipeline-parallelism.md#measured-throughput)).
- With one row per GPU, rows of 32,760 tokens fit in a LoRA run at `ep8` with r=64 on every adaptable linear, `fsdp_reshard_after_backward: false` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. The run peaks at 243 GiB of 267.7 and does 1,561 tok/s/GPU. With the default allocator, it runs out of memory at that length. The run's micro-steps hold rows of one length on every rank, because a micro-step runs at the length of its longest row.
- `ep8` with DP runs out of memory in the first optimizer step, about 3 minutes in. The cause is AdamWBF16's state, which takes the allocation to 243–250 GiB of 267.7 at 40.2B trainable parameters per rank. There is no gate that refuses the run beforehand.
- The LoRA rows are long real-text rows, rendered with `glm-chat.jinja`, and they average about 7,760 and 15,520 tokens. The loss and rate of the shipped recipe are not comparable to these rows. It reads `ultrachat_200k`, at about 1,140 tokens per row, under `glm5-chat.jinja`, and it ran 5 steps on a cold cache, so it does not give a steady rate.
- Increasing `max_length` still reduces tok/s, but less than with the general kernels. Going from 8k to 16k costs 16%, compared to 30%. The number of keys per query is capped at 2,051, but the forward for each tile still scores its crop up to its last selected key.
- MFU charges a DSA layer `index_topk`, 2,048 keys, plus the pooled indexer.

![One LoRA step at EP8 and 8,192 tokens by part, sorted by what each takes with both kernels on: DSA attention 21.91 s to 4.63 s, MoE compute 4.50 s on both, MoE router, dispatch and combine 3.99 s to 3.67 s, KDA conv, projections, gate and output 3.28 s to 3.27 s, KDA scan 3.06 s on both, DSA projections, indexer and mask 1.84 s to 1.83 s, everything else 1.97 s to 1.78 s, hyper-connection weights 7.17 s to 1.31 s, hyper-connection mix 3.39 s to 0.44 s](../assets/benchmarks/glm_step_split.png)

On a per-part clock, which adds about 2.6 s, that step takes 24.5 s against 51.1. DSA attention (18.9%) and MoE compute (18.4%) are its largest parts, then MoE router, dispatch and combine (15.0%), KDA conv, projections, gate and output (13.4%) and the KDA scan (12.5%). Every expert call runs grouped GEMM, with no per-expert loop.

## Limitations

- **CP.** It is refused, because 34 of 45 layers are a KDA linear recurrence over the sequence axis. Validation rejects both the `Glm5NextTextLinearAttention` module and any `layer_types` containing `"linear_attention"` ([Context Parallelism](../parallelism/context-parallelism.md#supported-model-architectures)).
- **TP.** There is no shard plan for this model, because the DSA indexer and the KDA projections have no sound sharding. A `tensor_parallel_size > 1` run is therefore rejected (zero shardable layers).
- **Packing.** Flat packing does not isolate either layer type: both get only the 2D padding mask, so the DSA layers attend across the documents in a packed row and the KDA conv/scan carries state across them ([Collators](../data/collators.md#document-isolation-under-packing)). This family has no varlen backend, so `dense_packing_leaks` on its spec refuses flat `packing` regardless of `allow_cross_document_linear_attention`. `padding_free` is also refused on SDPA, and packing is refused under pipeline parallelism ([PP packing](../parallelism/pipeline-parallelism.md#packing)). [Tree packing](#tree-packing) isolates both layer types. Otherwise use padded rows.

## Tree packing

`tree_packing: true` ([Tree Packing](../optimization/tree-packing.md)) leaves the resolved backend (SDPA) in place for plan-less forwards. Under a plan neither layer type reaches the attention interface, so `tree_full_attention` is refused.

- **KDA layers** follow the same pattern as GatedDeltaNet. The conv runs each node behind the last 3 tokens on its path, and the KDA scan (fla `chunk_kda`) runs one tree depth at a time, starting from the parent's final state.
- **DSA layers** select along each token's own path. The indexer's 4-token pools consist of a token and its path predecessors, and a query's candidates are the pools whose last token precedes the query on its path, plus its incomplete tail pool. Attention over the selected keys runs on the 512-wide MLA latent with `kv_b_proj` folded in, instead of on a dense `[T, T]` mask. Under autocast, it reads the folded query and the latent in the autocast dtype. An adapter on `kv_b_proj`, a quantized load (`load_in_4bit`/`load_in_8bit`, or the fp8 release before [conversion](#checkpoint-conversion)) and a training-time `attention_dropout` are refused before the model is loaded (a regex target is refused at the first tree batch). Drop `kv_b_proj` from the [LoRA example](#configs)'s `lora_target_modules`.

The plan comes with every batch, so it also isolates plain documents that are packed into a single row, in both layer types.

`jinja-templates/glm/glm5-chat.jinja` renders each turn byte for byte as the hub template renders GLM-5's own non-thinking turn (`<|assistant|><think></think>` and the answer), without the hub's `Reasoning Effort` system line and with `<|endoftext|>` on the last turn (`tests/cpu/data/test_glm5_chat_template.py`, against the hub template vendored at one revision). Its generation prompt closes the empty block, so a model served with it answers directly, while the hub template's generation prompt opens `<think>`. `glm5-chat.jinja` refuses tool definitions, tool calls and tool results rather than dropping them, because it does not render the hub's format for tools.

On top of the options tree packing requires (`packing`, `tree_share_markers`, `train_on_completions_only`), a GLM-5 run sets:

```yaml
attn_implementation: sdpa
tree_packing: true
chat_template: jinja-templates/glm/glm5-chat.jinja
force_chat_template: true
assistant_message_template: "<|assistant|>"
```

## Configs

Use `examples/sft/glm5_next/glm-5.3-flash-ultrachat-ep-lora.yaml` to train LoRA and expert LoRA with EP=8 on
one 8-GPU machine. The load takes about 45 s, and after it the run holds 105.6 GiB allocated and 109.4 GiB on
the device. With `merge_expert_lora_on_save`, saving takes about 8 minutes and 612 GiB on disk. The recipe
renders with `glm5-chat.jinja`, which is GLM-5's own non-thinking turn ([Tree packing](#tree-packing)).
GLM-4's `glm-chat.jinja` writes a lone `</think>` that GLM-5 never does.

If you are training on tool-use data, use the hub template. Leave `chat_template` unset and set
`assistant_message_template: "<|assistant|>"`. The generation prompt is then the engines' own, and the
template keeps the `Reasoning Effort` line and the `<think>` block from each turn as served. It leaves the
last assistant turn open. The row maps close that turn with the same role marker that the template writes
after a turn like that ([Collators](../data/collators.md#eos-pad-and-the-response-template)).

In the config, `model_name_or_path` points at the output of the BF16 conversion above.

For full fine-tuning you need two 8-GPU machines ([rates](#throughput)). It can run either as `pp2 × ep8` on padded rows or with cross-node EP (`ep_scope: global`, such as EP=16 across two machines). In the latter case, `per_device_train_batch_size × max_length` is capped at 8192 tokens per rank by the Gin dispatch ceiling ([DeepEP](../infrastructure/deepep.md#expert-parallelism-over-aws-efa)).
