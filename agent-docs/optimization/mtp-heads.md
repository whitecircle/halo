# MTP heads

`mtp_loss_weight` trains the multi-token-prediction head that ships with a family's release. The head keeps the architecture it has in that release, which is the family's own decoder layers plus its projection and norms, and it is placed at the release's key path.

Only the SFT script has the knobs ([fields](../reference/configuration-reference.md#sftscriptarguments)). If you set the weight to 0, nothing is built and no hook is installed.

## Families

| Family | Placement | Head |
|---|---|---|
| Qwen3.5/3.6 dense and MoE, text and composite; Qwen3.8-27B; Qwen3-Next | `mtp.*`, beside the backbone | `fc`, `pre_fc_norm_embedding`, `pre_fc_norm_hidden`, `layers.0`, `norm` |
| GLM-4 MoE Lite | decoder list entry at `num_hidden_layers` | `eh_proj`, `enorm`, `hnorm`, `shared_head.norm` beside the layer's own children; the release's `embed_tokens` and `shared_head.head` copies are the trunk's in training |
| Nemotron-H: Lightning, and Super VL on its text and composite routes | `mtp.*` beside the output embedding it shares, so `language_model.mtp.*` on the composite | `layers.0`, an attention block with `eh_proj`, `enorm` and `hnorm`; `layers.1`, a MoE block with `final_layernorm` |

Every other tail is refused by name (`MTP_REFUSALS`, `halo/models/mtp/spec.py`).

Flash-Next is refused because its draft layer reads hyper-connection streams. GLM-5.3's tail lacks layers its class builds and is stored in fp8.

Step-3.7 has a separate head per draft layer, and Inkling needs renames. Inkling 2 has a five-layer draft head of its own configuration that transformers' class does not build. Inkling-2-Mini has a three-layer one the same way, in an `mtp.safetensors` outside its weight index. DeepSeek-V4 stores vendor names and quantized experts.

A family outside the supported roster whose release ships a tail (DeepSeek-V3, for example) is also refused, because no release of that family has had its tail checked against its decoder layer. A family with no tail gets a plain refusal.

`tests/cpu/models/test_mtp_head_spec.py` checks that every class that declares a tail has either a spec or a refusal.

Ling-3.0-flash's remote forward runs its own head ([Bailing](../models/bailing.md#mtp-tail)).

A Nemotron-H head is the chain that both engines use for drafting. It starts with the norms and the projection, then an attention block, a MoE block and the final norm, and finally the trunk's output embedding. The residual of each block is folded before the norm of the next one. The embedding at position 0 is not zeroed.

The class of each block is taken from the last layer of that kind in the trunk. The attention block also takes the call of that layer, which keeps the documents of a packed row apart. If the config declares a different `mtp_layers_block_type` or a depth cut leaves the trunk without a layer of a block's kind, the run is refused before the load. On its text route, Super VL reads `language_model.mtp.*` and writes `mtp.*`.

## Objective

Index `t` uses the embedding of token `t+1` and the trunk's hidden state at position `t`, and predicts token `t+2`. The term is the cross-entropy at these targets, divided by the same count as the next-token loss. It is added inside the model's forward, so when HF applies its scale later, it multiplies both losses in the same way.

A draft that would cross the start of a document is not scored under packing or padding-free rows.

- `mtp_loss_type: hard` fits the gold token.
- `mtp_loss_type: soft` is [Soft-MTP](https://arxiv.org/abs/2610.38331). It keeps the loss value and the gradient of the output embedding, and routes the head's gradient to the trunk's next-token distribution, as a KL at the same step. The scale of the routed term is exactly `mtp_loss_weight` at any batch.
- `mtp_train_scope: joint` lets the term reach head, trunk, embedding and output embedding.
- With `mtp_train_scope: detached`, the head is trained alone, while the trunk receives the next-token gradient. The global clip norm still applies to both.
- `mtp_train_scope: head_only` is `detached` over a frozen trunk, which runs with no graph, and `moe_balancing: auto` resolves to `none` there.

When you use a bias balancing mode with `joint` or `detached`, the head's gate is balanced as well, so `moe/*` counts one layer more. The slot of that gate keeps the release's key. The router aux loss is still the trunk's, since the head's gate runs outside the backbone forward that records it.

A run logs `ntp_ce` and `mtp_ce`, each the cross-entropy per target across all ranks, next to `loss`, which combines both terms using the next-token count. Under `detached` with `max_grad_norm: 0`, the trunk's weights match a run with no head byte for byte, and `ntp_ce` is the same under a hard and a soft head.

For one step with token averaging across devices, `ntp_ce` matches the `loss` of a run with no head, without the router aux loss. Over a logging window, `ntp_ce` weights targets equally, while `loss` weights steps equally. With `average_tokens_across_devices: false`, the `loss` of a run with no head is the mean of the rank-local losses.

## Hard and soft

The table shows `eval_mtp_acceptance_tv` from `test_sft_mtp_head_real.py` on Qwen3.6-35B at EP8, over 24 held-out first-turn rows of 256 tokens, at steps 0, 30, 60, 90, 120 and 150. A stale start uses the Qwen3.5-35B head on the Qwen3.6 trunk, and an own start uses the release's head.

| Start, loss | `learning_rate` | Acceptance | Gate |
|---|---|---|---|
| Stale, `soft` | 1e-5 | 0.7760, 0.8154, 0.8240, 0.8238, 0.8247, 0.8252 | Passes |
| Stale, `hard` | 1e-5 | 0.7760, 0.8009, 0.7985, 0.7896, 0.7845, 0.7643 | Stops |
| Stale, `hard` | 3.33e-6 | 0.7760, 0.7992, 0.8060, 0.8054, 0.8038, 0.7983 | Passes |
| Stale, `hard` | 1e-6 | 0.7760, 0.8051, 0.8056, 0.8071, 0.8072, 0.8070 | Passes |
| Own, `soft` | 1e-5 | 0.8187, 0.8223, 0.8232, 0.8238, 0.8248, 0.8245 | Passes |
| Own, `soft` | 3.33e-6 | 0.8187, 0.8210, 0.8230, 0.8255, 0.8251, 0.8260 | Passes |
| Own, `soft` | 1e-6 | 0.8187, 0.8206, 0.8214, 0.8226, 0.8232, 0.8241 | Passes |
| Own, `hard` | 1e-5 | 0.8187, 0.8015, 0.8005, 0.7905, 0.7869, 0.7638 | Stops |
| Own, `hard` | 3.33e-6 | 0.8187, 0.8094, 0.8082, 0.8075, 0.8057, 0.8004 | Stops |
| Own, `hard` | 1e-6 | 0.8187, 0.8172, 0.8129, 0.8119, 0.8109, 0.8106 | Stops |

![Held-out acceptance of Qwen3.6-35B heads at EP8 over 150 steps, one panel per start and one line per loss and learning rate. From the stale start, soft at 1e-5 climbs from 0.776 to 0.825, and hard climbs, then falls at 1e-5 to 0.764, where the gate stops it. From the release's head, soft climbs slightly at all three rates and hard falls at all three, each stopped by the gate](../assets/benchmarks/mtp_acceptance.png)

From a stale start, `hard` rises and then falls at 1e-5, and it holds at 1e-6. From the release's own head, it falls at all three rates. Only `soft` fits have been served, so this page does not pick a winner.

On first-turn rows through `--release`, Nemotron-H's own head scores 0.8124 on Lightning and 0.8876 on Super VL before any fit. A `soft` fit at 1e-5 lowers the score, and the gate stops the run (0.8076 and 0.8854). At 1e-6, Lightning holds at 0.8126 and the gate passes. Super VL was not run at that rate.

With Liger's fused linear cross-entropy, the same stale `soft` row ends at 0.8253, and with FA4 it ends at 0.8256. At EP2, it ends at 0.8185 with FA2 and 0.8189 with FA4. On the trunk's own samples at temperature 1, an own start reads 0.8704, 0.8877, 0.8919, 0.8916, 0.8902 and 0.8901. Under `detached` at 5e-6, acceptance moves with the trunk over 200 steps, from 0.8187 to 0.8158 on `soft` and from 0.8187 to 0.8136 on `hard`.

## Parallel axes

| Axis | Head |
|---|---|
| FSDP2 | The head is its own shard group on either placement, cut the same way as a decoder layer, with a router of another dtype split off and unsharded along with it. `head_only` leaves the frozen trunk out of the wrap, so no trunk parameter is gathered and a step reduces the head's group alone. Every GPU then holds the whole trunk. At `ep_group_size: 1`, this includes the expert banks that a sharded wrap would split, about 244 GB at bf16 on Qwen3.5-122B by its parameter count. |
| EP, ETP, EP+ETP | The head's MoE block uses the family's EP layer, and each rank streams in its own slice of the tail. There is no extra capacity all-reduce, because the head dispatches the token count that the first MoE layer sized for. The ops run on every rank, even for a row that has no target. |
| Long rows | The term uses Liger's fused linear cross-entropy when the family's fused loss is enabled. Otherwise it computes fp32 logits in checkpointed chunks. Either way, no `[T, V]` plane is kept for backward. |
| Gradient checkpointing | It follows the run. `detached` passes the head grad-requiring leaves, so a reentrant checkpoint around a list head keeps its gradient. |
| Several nodes | The EP groups replicate each other, with the head's experts in the deferred sweep like the trunk's. Plain FSDP2 spans the nodes. Under per-node output storage, a save writes the head on every node's disk. Node-local EP and plain FSDP2 ran on two machines, both at 2 and at 4 GPUs each, with each machine on its own disk. |

## Step cost

`joint` and `detached` both add the head's forward and backward, and a second cross-entropy, to each step. `head_only` drops the trunk's graph and its gradient checkpointing, but still runs the next-token cross-entropy to get the metric. `soft` takes a gradient through that cross-entropy, so it is more expensive than `hard` there, but not where the trunk already trains on that loss.

MFU's attention term walks the decoder list, so it counts a GLM-4 head's layer, but not a `mtp.*` head's.

`test_sft_mtp_head_cost.py` trains Qwen3.6-35B at EP8 on FA2 over packed random tokens, 32,992 per rank per step. The head runs at weight 0.3, and gradient checkpointing is on except for `head_only`. Step times are the median of 49 steps.

| Arm | Seconds per step (quartiles) | Against no head | Tokens/s per rank | Peak allocated | Peak reserved |
|---|---|---|---|---|---|
| No head | 2.062 (1.962, 2.093) | 1.00 | 16,001 | 85.8 GiB | 255.2 GiB |
| `joint`, `hard` | 2.189 (2.126, 2.263) | 1.06 | 15,069 | 86.2 GiB | 256.9 GiB |
| `joint`, `soft` | 2.209 (2.143, 2.260) | 1.07 | 14,933 | 87.0 GiB | 255.7 GiB |
| `head_only`, `soft` | 0.762 (0.761, 0.763) | 0.37 | 43,303 | 25.3 GiB | 58.2 GiB |

![Seconds per step and peak allocated memory on Qwen3.6-35B at EP8: no head at 2.06 s and 85.8 GiB, joint hard at 1.06× and 86.2 GiB, joint soft at 1.07× and 87.0 GiB, head_only soft at 0.37× and 25.3 GiB](../assets/benchmarks/mtp_step_cost.png)

The test's bars hold on these arms: `joint` may cost at most 1.30x, `soft` must stay within 2% of `hard` (it read 0.9%, inside the quartiles), and `head_only` may cost at most 0.60x. Reserved memory is the allocator's cache filling a 268 GiB card, so look at allocated for what a head adds. `detached`, `head_only` with `hard`, and the repeat of the no-head arm are not measured.

## Loading

`halo/model_loading/parallel/mtp_head.py` runs once after the per-mode load. It builds the head on meta in a head-only shell and streams the tail through the lazy planner. This way, a per-expert and a fused tail both load, each rank reads its expert slice, and the fp32 masters are applied the same way as on the trunk.

The tail is taken from a resumed checkpoint first, then from `mtp_head_source`, then from the model itself. A missing, partial or extra tail is refused, and so is a quantized source.

`init_from_scratch` draws the head with the family's own init, keyed under the trunk's seed and the head's path in the model. Every rank and every layout therefore draws the same head.

## Checkpoints

The head is saved the same way as the trunk, so a checkpoint has the head at the release's key path on every saver, and also on the disk of each node if you use per-node output storage.

The expert bank of the head is saved in the family's gathered layout, which both engines read. For a GLM-4 head, the trained embeddings are used to write `embed_tokens` and `shared_head.head`. This also happens on a single process, where the save uses the gathered writer, because `save_pretrained` only writes the state dict.

A stock load, however, ignores the head.

For a Nemotron-H head, the expert bank is saved per expert, so if you have not trained the tail, you get back a byte-identical copy, with its router bias in fp32.

A resumed run writes the same bytes as a run that never stopped. It uses the head that's in the checkpoint and ignores `mtp_head_source`. If the resume is built from the base (`use_grouped_gemm: false`), it does read the usual source, but the FSDP2 restore then overwrites the head it loaded.

You can't add a head to a run partway through. If there's no head in the checkpoint, the resume refuses at the load or, over a base load, at the optimizer gate (`have no saved optimizer state`). Switching from `head_only` to `joint` raises at the same gate. You can switch from `joint` to `head_only`, in which case the head's moments are restored and the trunk's are not read.

If you resume at `mtp_loss_weight: 0`, no head is built, and the checkpoint that run saves doesn't have a head either. In that case, keep the last checkpoint that has a head.

| Tool | A stored head |
|---|---|
| `convert_to_bf16`, `patch_vocab` | Written back at the output's dtype on a family with a head, in the expert layout of the class's save. GLM-4's copies come off the live embeddings a patch grew, and a router bias keeps its stored width (Nemotron-H's fp32 pin, or a slot `bias_update` trained). Any other family's tail is dropped, with a warning naming the config field its output keeps. |
| `merge_ep_shards` | Merged with the trunk's experts into the gathered save's bytes. A family whose export writes trunk copies refuses `save_sharded_ep`, and Nemotron-H refuses it for its trunk's names. |
| `merge_models` | Merged when every input carries it, refused when only some do. The exception is a base's head under `task_arithmetic` or `ties` that no fine-tune stores, which the merge leaves out. |
| `reattach_vision_tower` | The export's head replaces the base's whole, at the composite's level. If the export has none, the base's is carried with a warning, which offers a `head_only` fit only when the family has a head spec. |
| `unfuse_moe_experts`, `quantize_to_lowp` | The head is streamed with the trunk. `quantize_to_lowp` quantizes its projections like the trunk's, as post-training quantization, since no QAT forward runs the head. It also refuses the head under a keep window and with `--calibration`, since no calibration pass observes it ([Exporting the scales](low-precision-moe-kernels.md#exporting-the-scales)). Under `--rounding gptq`, the head keeps round-to-nearest and is counted in the manifest's `round_to_nearest_modules` ([GPTQ rounding](low-precision-moe-kernels.md#gptq-rounding)). |

## Serving

On vLLM, the head is read under `--speculative-config` (`VLLM_SPECULATIVE_CONFIG` in the compose file), with prefix caching off. On SGLang, it is read from `--speculative-draft-model-path`. The server drafts with the head of the checkpoint it was launched from ([Rollout servers](../infrastructure/rollout-servers.md)), because the rollout weight sync does not carry one: the knobs are only on the SFT script, every trainer that syncs refuses a head at construction, and a load through the stock class does not hold one.

You can also train a head on top of a policy that came from another trainer. To do this, run a `head_only` fit with `mtp_head_source` over the export of that trainer. This was checked on tiny rows, from SMPO and offline GRPO exports on Qwen3.5 MoE, GLM-4 Lite and Nemotron-H. The fits keep the trunk's bytes and move the head. A stock reload loads the result, although it reports GLM-4 Lite's head keys as unexpected, since its class builds no layer past `num_hidden_layers`.

`test_sft_mtp_head_serving.py` reads acceptance off the engine's own counters. It runs 64 first-turn prompts at temperature 1 with one draft token and compares each fit against the release head on the same prompts:

| Engine, head | Acceptance | Release head |
|---|---|---|
| vLLM, Qwen3.6 stale `soft` fit | 0.8215 | 0.8284 |
| SGLang, the same fit | 0.8295 | 0.8415 |
| vLLM, the same fit from an EP8 export | 0.8223 | 0.8371 |
| SGLang, the same fit from an EP8 export | 0.8285 | 0.8374 |
| vLLM, the same fit at EP2, reattached to the composite | 0.8252 | 0.8438 |
| SGLang, the same fit at EP2, reattached to the composite | 0.8217 | 0.8357 |
| vLLM, GLM-4.7 Flash `own_soft` fit the gate stopped | 0.7317 | 0.7450 |
| vLLM, Lightning `own_soft` fit the gate stopped | 0.8282 | 0.8372 |
| SGLang, the same fit | 0.8366 | 0.8407 |
| vLLM, Super VL `own_soft` fit the gate stopped, reattached | 0.8335 | 0.8262 |
| SGLang, the same fit | 0.8337 | 0.8385 |

The Qwen3.6 release head alone varies from 0.83 to 0.84 across launches (0.8284, 0.8311, 0.8394, 0.8438 and 0.8371 on vLLM). The Nemotron-H rows are a single launch each. No fit here shows a served gain.

- **SGLang one draft token:** `--speculative-algorithm EAGLE --speculative-draft-model-path <checkpoint> --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 2`. The multi-step defaults read 0.62 on the same fit and are not comparable.
- **A checkpoint with no head:** vLLM exits non-zero at load with `Following weights were not initialized from checkpoint`. SGLang starts, but every draft misses (0.0000), so check its counters before you trust a server.
- **Greedy output:** a draft changes the batch shape of a forward, and so its rounding in bf16. Greedy output therefore differs from a plain server's on about half of the prompts, and that is also true of the release head. Each first split is a near-tie. The widest measured is 0.5 logprob, and the test holds it to 1.0. vLLM does not serve either model at fp32, so there is no bf16-free reading.

## Acceptance

Every evaluation of a run with a head scores each held-out draft against the trunk's own distribution over the same token, on every rank, and leaves `eval_loss` as the next-token loss.

| Metric | Holds |
|---|---|
| `eval_mtp_acceptance_tv` | `sum(min(p, q))`, the acceptance of a draft sampled from the head |
| `eval_mtp_acceptance_greedy` | `p(argmax q)`, the acceptance of a greedy draft, vLLM's default |
| `eval_mtp_top1` | Drafts naming the gold token |
| `eval_mtp_scored_positions` | The positions scored, over the world |

With `head_only`, the run gates on these, unless you set `mtp_min_acceptance_gain` to `null`. The run scores before its first step and then again at its last. If either acceptance ends below its first logged reading plus the gain, the run exits non-zero, on all ranks, after its teardown. A resumed run keeps that first reading. The save at the last step already contains the head that was judged, and the error message names that checkpoint. Do not serve it.

You can't use the loss as a substitute for the gate. With a released head and `learning_rate: 1e-4`, without any warmup, the head lost acceptance, but its loss still went down. The fit warns you if you go above `learning_rate: 1e-5` or use fewer than 20 warmup steps. If you fit on rows other than the ones you serve, the fit can pass its gate and leave served acceptance where it was, which is what the Qwen3.6 recipe does below.

## Recipes

| Recipe | Fits |
|---|---|
| `examples/sft/qwen3_5/qwen3.6-35b-a3b-mtp-head-only.yaml` | The head over a frozen trunk, at the learning rate and warmup the gate does not warn off |
| `examples/sft/glm4/glm-4.7-flash-mtp-head-only.yaml` | The same fit at the same rate, which the gate stopped on GLM-4's first-turn rows, so this recipe's run may exit non-zero |
| `examples/sft/nemotron_h/nemotron-3.5-lightning-mtp-head-only.yaml` | The same fit, at the lower learning rate whose fit passed the gate on first-turn rows |
| `examples/sft/qwen3_5/qwen3.6-35b-a3b-mtp-joint.yaml` | The head inside the SFT recipe's objective, at the weight DeepSeek-V3 published for pretraining |

The two Qwen3.6 recipes both render `qwen3.6-reasoning-effort.jinja`. This template puts an empty think block in front of every reply. Without the block, the same reply tokens score a next-token cross-entropy of 3.03 and a top-1 of 0.27. With it, they get 0.85 and 0.77. Halo, stock transformers and vLLM agree on this.

A run on `qwen3-multiturn.jinja` therefore has an `eval_loss` near 3.3, and a frozen trunk keeps it there.

A no-head SFT run gets down to 0.83 after its first two real optimizer steps at 1e-5, and `grad_norm` goes from 244 to 4.5.

| `head_only` recipe, 150 steps, `soft` | Acceptance on its rows | `eval_loss` | `eval_mtp_top1` | vLLM on its checkpoint | Release head, same launch |
|---|---|---|---|---|---|
| `qwen3.6-reasoning-effort.jinja` | 0.8376 to 0.8494 | 0.899 | 0.704 to 0.712 | 0.8339 | 0.8311 |
| `qwen3-multiturn.jinja` | 0.3076 to 0.8656 | 3.286 | 0.662 to 0.193 | 0.8372 | 0.8394 |

The Qwen3.5-35B-A3B, Qwen3.5-122B-A10B, Qwen3-Next and two Qwen3.8-Flash-Next recipes also render `qwen3-multiturn.jinja`. The loss the recipes start at is different for each model (1.12 for Qwen3.5-35B-A3B's, on rows packed to 33,000 tokens). Train and serve with the same render.

Neither render shows a gain when served. The rows in each recipe are ultrachat replies, not a server's own samples after an open think block, so the gate's reading here does not predict the served one. The template only keeps the gate's reading meaningful. What the `joint` recipe does to a trunk or a served head over a fine-tune is not measured. The cost of the `joint` recipe is under [Step cost](#step-cost). On first-turn rows, at its own learning rate, the acceptance of the GLM-4.7 Flash recipe goes from 0.7685 down to 0.7649, which the gate stops. Its served reading is under [Serving](#serving).

## GPU rows

`tests/gpu/trainers/sft/`:

| Script | Holds |
|---|---|
| `test_sft_mtp_head.py` | Per family and shard layout: the head's gradient against a plain model at the run's dtype, one dispatch and one capacity generation per forward, equal first loss hard and soft, accumulated forwards, packed rows on flash, a rank with no head token. `--mode mok` runs every EP layer, the head's too, on MoK, and has no manifest row: on a B300 its hard-loss whole-head gradient sat 1.34 times as far from fp32 as the plain bf16 model's, over the script's bar of 1.1 (one run) |
| `test_sft_mtp_head_checkpoint.py` | Exact resume, fp32 masters included, export, shard merge, a scope change and the gate; two EP groups as replicas of a head that moved, on two simulated domains or two machines |
| `test_sft_mtp_head_real.py` | Qwen3.6-35B at EP8: acceptance hard and soft from a stale and from its own head, at the safe learning rate; the fit on the trunk's own samples; the gate on an oversized rate and an off-by-one target; a `detached` trunk against a run with no head. `--release` runs an own-head row on a Nemotron-H release through its knob, recording only |
| `test_sft_mtp_head_cost.py` | Seconds per step and peak memory of each scope, hard and soft, against no head at 32,992 tokens per rank; `--arms` picks a subset, which leaves out the bars needing every arm |
| `test_sft_mtp_head_serving.py` | The acceptance a live engine reads off a checkpoint's head, against a control head on the same prompts, and on vLLM that greedy output parts from a server with no draft only within 1.0 logprob. `--release` reads a Nemotron-H server's tokenizer through that release's knob |

## Refusals

`reject_unsupported_mtp_options` in `halo/trainers/sft_rules.py` refuses a run before the load if you use context, tensor or pipeline parallelism, HSDP, an accelerate launch, adapters or quantized loads, `lowp_precision`, `torch_compile`, `tree_packing`, image rows, label smoothing, a `loss_type` other than `nll` or `chunked_nll`, `save_sharded_ep` where the export writes trunk copies, or `mtp_head_source` with `init_from_scratch`.

`head_only` also refuses gradient checkpointing and `gradient_checkpointing_plan`, freeze patterns, `init_from_scratch`, a balancing mode that updates off the trunk, `fp32_non_ep_params`, `fp32_experts`, and a gate with no eval split.

The trainer itself raises when it is constructed if its forward takes no labels, or if the freeze patterns freeze the head completely.

`added_special_tokens` beyond the checkpoint's rows raises when the tokenizer is set up, because the resize replaces the output embedding that the head's term holds. Use `patch_vocab.py` to grow the vocabulary first. That script carries the head.

If the run was trained under context or tensor parallelism, you can get a head for it with a `head_only` fit on its export, using rows short enough to run without either.
