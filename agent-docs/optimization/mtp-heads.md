# MTP heads

`mtp_loss_weight` trains the multi-token-prediction head that a family's release ships. The head keeps that release's architecture, the family's own decoder layers plus its projection and norms, at the release's key path. Only the SFT script has the knobs ([fields](../reference/configuration-reference.md#sftscriptarguments)). At weight 0, nothing is built and no hook is installed.

## Families

| Family | Placement | Head |
|---|---|---|
| Qwen3.5/3.6 dense and MoE, text and composite; Qwen3.8-27B; Qwen3-Next | `mtp.*`, beside the backbone | `fc`, `pre_fc_norm_embedding`, `pre_fc_norm_hidden`, `layers.0`, `norm` |
| GLM-4 MoE Lite | decoder list entry at `num_hidden_layers` | `eh_proj`, `enorm`, `hnorm`, `shared_head.norm` beside the layer's own children; the release's `embed_tokens` and `shared_head.head` copies are the trunk's in training |
| Nemotron-H: Lightning, and Super VL on its text and composite routes | `mtp.*` beside the output embedding it shares, so `language_model.mtp.*` on the composite | `layers.0`, an attention block with `eh_proj`, `enorm` and `hnorm`; `layers.1`, a MoE block with `final_layernorm` |

Every other tail is refused by name (`MTP_REFUSALS`, `halo/models/mtp/spec.py`). Flash-Next's draft layer reads hyper-connection streams, and GLM-5.3's tail lacks layers its class builds and is stored in fp8. Step-3.7 has its own head per draft layer, and Inkling needs renames. Inkling 2 has a five-layer draft head of its own configuration that transformers' class does not build, and Inkling-2-Mini has a three-layer one the same way, in an `mtp.safetensors` outside its weight index. DeepSeek-V4 stores vendor names and quantized experts. A family outside the supported roster whose release ships a tail, DeepSeek-V3 among them, is refused because no release of it had its tail checked against its decoder layer. A family with no tail gets a plain refusal. `tests/cpu/models/test_mtp_head_spec.py` holds every class declaring a tail to a spec or a refusal.

Ling-3.0-flash's remote forward runs its own head ([Bailing](../models/bailing.md#mtp-tail)).

A Nemotron-H head is the chain both engines draft with: the norms and the projection, the attention block, the MoE block, the final norm, then the trunk's output embedding. Each block's residual is folded before the next block's norm, and the embedding at position 0 is not zeroed. Each block takes its class from the trunk's last layer of that kind, and the attention block takes that layer's call, so packed rows keep their documents apart. A config that declares another `mtp_layers_block_type`, or a depth cut whose trunk has no layer of a block's kind, is refused before the load. Super VL's text route reads `language_model.mtp.*` and writes `mtp.*`.

## Objective

Index `t` uses the embedding of token `t+1` and the trunk's hidden `t` to predict token `t+2`. The term is the cross-entropy at those targets, divided by the same count as the next-token loss. It is added inside the model's forward, so HF's later scale multiplies both alike. No draft is scored across a document start under packing or padding-free rows.

- `mtp_loss_type: hard` fits the gold token.
- `mtp_loss_type: soft` is [Soft-MTP](https://arxiv.org/abs/2610.38331). It keeps the loss value and the gradient of the output embedding, and routes the head's gradient to the trunk's next-token distribution, as a KL at the same step. The scale of the routed term is exactly `mtp_loss_weight` at any batch.
- `mtp_train_scope: joint` lets the term reach head, trunk, embedding and output embedding.
- With `mtp_train_scope: detached`, the head is trained alone, while the trunk receives the next-token gradient. The global clip norm still applies to both.
- `mtp_train_scope: head_only` is `detached` over a frozen trunk, which runs with no graph, and `moe_balancing: auto` resolves to `none` there.

With a bias balancing mode on `joint` or `detached`, the head's gate is also balanced, so `moe/*` counts one layer more, and its slot keeps the release's key. The router aux loss is still the trunk's, since the head's gate runs outside the backbone forward that records it.

`ntp_ce` and `mtp_ce` report cross-entropy per target across all ranks. `loss` combines both terms using the next-token count. With `detached` and `max_grad_norm: 0`, hard and soft heads give the same `ntp_ce`. Both reproduce the trunk weights of a run without a head byte for byte.

For one step with token averaging across devices, `ntp_ce` matches `loss` without a head, excluding router aux loss. Over a logging window, `ntp_ce` weights targets equally, while `loss` weights steps equally. With `average_tokens_across_devices: false`, the loss without a head is the mean of the rank-local losses.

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

From a stale start `hard` rises then falls at 1e-5 and holds at 1e-6, and from the release's own head it falls at all three rates. Only `soft` fits have been served, so this page does not pick a winner.

On first-turn rows through `--release`, Nemotron-H's own head scores 0.8124 on Lightning and 0.8876 on Super VL before any fit. A `soft` fit at 1e-5 lowers the score and the gate stops the run (0.8076 and 0.8854). At 1e-6 Lightning holds at 0.8126 and the gate passes. Super VL was not run at that rate.

The same stale `soft` row ends at 0.8253 with Liger's fused linear cross-entropy and 0.8256 with FA4, and at EP2 at 0.8185 with FA2 and 0.8189 with FA4. On the trunk's own samples at temperature 1, an own start reads 0.8704, 0.8877, 0.8919, 0.8916, 0.8902 and 0.8901. Under `detached` at 5e-6, acceptance moves with the trunk over 200 steps, from 0.8187 to 0.8158 on `soft` and from 0.8187 to 0.8136 on `hard`.

## Parallel axes

| Axis | Head |
|---|---|
| FSDP2 | The head is its own shard group on either placement, cut the way a decoder layer is, with a router of another dtype split off and unsharded with it. `head_only` leaves the frozen trunk out of the wrap, so no trunk parameter gathers and a step reduces the head's group alone. Every GPU then holds that trunk whole, and at `ep_group_size: 1` that includes the expert banks a sharded wrap would split, about 244 GB at bf16 on Qwen3.5-122B by its parameter count. |
| EP, ETP, EP+ETP | The head's MoE block uses the family's EP layer, and each rank streams its slice of the tail. It dispatches the token count the first MoE layer sized for, so it adds no capacity all-reduce, and a row with no target still runs its ops on every rank. |
| Long rows | The term uses Liger's fused linear cross-entropy when the family's fused loss is enabled, otherwise it computes fp32 logits in checkpointed chunks, so no `[T, V]` plane is retained through backward. |
| Gradient checkpointing | It follows the run. `detached` passes the head grad-requiring leaves, so a reentrant checkpoint around a list head keeps its gradient. |
| Several nodes | EP groups replicate each other, with the head's experts in the deferred sweep as the trunk's are, and plain FSDP2 spans the nodes. A save writes the head on every node's disk under per-node output storage. Node-local EP and plain FSDP2 ran on two machines at 2 and at 4 GPUs each, each on its own disk. |

## Step cost

`joint` and `detached` add the head's forward and backward and a second cross-entropy to each step. `head_only` drops the trunk's graph and its gradient checkpointing, but still runs the next-token cross-entropy to get the metric. `soft` takes a gradient through that cross-entropy, so it costs more than `hard` there, but not where the trunk already trains on that loss. MFU's attention term walks the decoder list, so it counts a GLM-4 head's layer but not a `mtp.*` head's.

`test_sft_mtp_head_cost.py` trains Qwen3.6-35B at EP8 on FA2 over packed random tokens, 32,992 per rank per step, at weight 0.3 and with gradient checkpointing except on `head_only`. Step times are the median of 49 steps.

| Arm | Seconds per step (quartiles) | Against no head | Tokens/s per rank | Peak allocated | Peak reserved |
|---|---|---|---|---|---|
| No head | 2.062 (1.962, 2.093) | 1.00 | 16,001 | 85.8 GiB | 255.2 GiB |
| `joint`, `hard` | 2.189 (2.126, 2.263) | 1.06 | 15,069 | 86.2 GiB | 256.9 GiB |
| `joint`, `soft` | 2.209 (2.143, 2.260) | 1.07 | 14,933 | 87.0 GiB | 255.7 GiB |
| `head_only`, `soft` | 0.762 (0.761, 0.763) | 0.37 | 43,303 | 25.3 GiB | 58.2 GiB |

![Seconds per step and peak allocated memory on Qwen3.6-35B at EP8: no head at 2.06 s and 85.8 GiB, joint hard at 1.06× and 86.2 GiB, joint soft at 1.07× and 87.0 GiB, head_only soft at 0.37× and 25.3 GiB](../assets/benchmarks/mtp_step_cost.png)

The test's bars hold on these arms: `joint` may cost at most 1.30x, `soft` must stay within 2% of `hard` (it read 0.9%, inside the quartiles), and `head_only` may cost at most 0.60x. Reserved memory is the allocator's cache filling a 268 GiB card, so look at allocated for what a head adds. `detached`, `head_only` with `hard`, and the repeat of the no-head arm are not measured.

## Loading

`halo/model_loading/parallel/mtp_head.py` runs once after the per-mode load, building the head on meta in a head-only shell and streaming the tail through the lazy planner. This way a per-expert and a fused tail both load, each rank reads its expert slice, and fp32 masters are applied the same way as on the trunk. The tail is taken from a resumed checkpoint first, then from `mtp_head_source`, then from the model itself. A missing, partial or extra tail is refused, and so is a quantized source. `init_from_scratch` draws the head with the family's own init, keyed under the trunk's seed and the head's path in the model, so every rank and layout draws the same head.

## Checkpoints

The head is saved the way the trunk is, so a checkpoint holds it at the release's key path on every saver, and on every node's disk under per-node output storage. Its expert bank is saved in the family's gathered layout, which both engines read. For a GLM-4 head, `embed_tokens` and `shared_head.head` are written from the trained embeddings. This is also true on a single process, where the save uses the gathered writer because `save_pretrained` writes the state dict alone. A stock load ignores the head. A Nemotron-H head's expert bank is per expert, so an untrained tail comes back byte for byte, with its router bias in fp32.

A resume writes the bytes of a run that never stopped. It reads the checkpoint's head and ignores `mtp_head_source`. A resume built from the base (`use_grouped_gemm: false`) reads the usual source, and the FSDP2 restore overwrites it. You cannot add a head to a run partway through: a checkpoint that has none refuses at the load, or over a base load at the optimizer gate (`have no saved optimizer state`). Changing from `head_only` to `joint` also raises at that gate. Changing from `joint` to `head_only` is allowed, and the head's moments are restored while the trunk's are not read. A resume at `mtp_loss_weight: 0` does not build a head, so the checkpoint it saves has none. Keep the last checkpoint that has one.

| Tool | A stored head |
|---|---|
| `convert_to_bf16`, `patch_vocab` | Written back at the output's dtype on a family with a head, in the expert layout of the class's save. GLM-4's copies come off the live embeddings a patch grew, and a router bias keeps its stored width (Nemotron-H's fp32 pin, or a slot `bias_update` trained). Any other family's tail is dropped, with a warning naming the config field its output keeps. |
| `merge_ep_shards` | Merged with the trunk's experts into the gathered save's bytes. A family whose export writes trunk copies refuses `save_sharded_ep`, and Nemotron-H refuses it for its trunk's names. |
| `merge_models` | Merged when every input carries it, refused when only some do, except for a base's under `task_arithmetic` or `ties` that no fine-tune stores, which the merge leaves out. |
| `reattach_vision_tower` | The export's head replaces the base's whole, at the composite's level. If it has none, the base's is carried with a warning, which offers a `head_only` fit only when the family has a head spec. |
| `unfuse_moe_experts`, `quantize_to_lowp` | The head is streamed with the trunk, and `quantize_to_lowp` quantizes its projections like the trunk's, as post-training quantization, since no QAT forward runs the head. It also refuses the head under a keep window and with `--calibration`, since no calibration pass observes it ([Exporting the scales](low-precision-moe-kernels.md#exporting-the-scales)). Under `--rounding gptq` the head keeps round-to-nearest, counted in the manifest's `round_to_nearest_modules` ([GPTQ rounding](low-precision-moe-kernels.md#gptq-rounding)). |

## Serving

vLLM reads the head under `--speculative-config` (`VLLM_SPECULATIVE_CONFIG` in the compose file), with prefix caching off, and SGLang from `--speculative-draft-model-path`. The rollout weight sync does not carry it, since the knobs live on the SFT script alone, every trainer that syncs refuses a head at construction, and a load through the stock class does not hold one. The server therefore drafts with the head of the checkpoint it was launched from ([Rollout servers](../infrastructure/rollout-servers.md)).

A head can be trained on top of a policy from another trainer, by running a `head_only` fit with `mtp_head_source` over that trainer's export. This was checked on tiny rows from SMPO and offline GRPO exports on Qwen3.5 MoE, GLM-4 Lite and Nemotron-H, which keep the trunk's bytes and move the head. A stock reload loads the result, though it reports GLM-4 Lite's head keys as unexpected, because its class builds no layer past `num_hidden_layers`.

`test_sft_mtp_head_serving.py` reads acceptance off the engine's own counters, on 64 first-turn prompts at temperature 1 with one draft token, and compares each fit against the release head on the same prompts:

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

- **SGLang one draft token:** `--speculative-algorithm EAGLE --speculative-draft-model-path <checkpoint> --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 2`. Its multi-step defaults read 0.62 on the same fit and are not comparable.
- **A checkpoint with no head:** vLLM exits non-zero at load with `Following weights were not initialized from checkpoint`. SGLang starts, but every draft misses (0.0000), so check its counters before trusting a server.
- **Greedy output:** a draft changes the batch shape of a forward and so its bf16 rounding, so greedy output differs from a plain server's on about half of the prompts, and the release head's does too. Each first split is a near-tie. The widest measured is 0.5 logprob, and the test holds it to 1.0. vLLM does not serve either model at fp32, so there is no bf16-free reading.

## Acceptance

Every evaluation of a run with a head scores each held-out draft against the trunk's own distribution over the same token, on every rank, and leaves `eval_loss` as the next-token loss.

| Metric | Holds |
|---|---|
| `eval_mtp_acceptance_tv` | `sum(min(p, q))`, the acceptance of a draft sampled from the head |
| `eval_mtp_acceptance_greedy` | `p(argmax q)`, the acceptance of a greedy draft, vLLM's default |
| `eval_mtp_top1` | Drafts naming the gold token |
| `eval_mtp_scored_positions` | The positions scored, over the world |

`head_only` gates on these unless `mtp_min_acceptance_gain` is `null`. The run scores before its first step and at its last, and exits non-zero on every rank, after its teardown, if either acceptance ends below its first logged reading plus the gain. A resume keeps that first reading. The last step's save already holds the head that was judged, and the error names that checkpoint, which is not one to serve.

The loss cannot stand in for the gate: a released head at `learning_rate: 1e-4` with no warmup lost acceptance while its loss went down. The fit warns above `learning_rate: 1e-5` or under 20 warmup steps. If you fit on rows other than the ones you serve, the fit can pass its gate and leave served acceptance where it was, as the Qwen3.6 recipe does below.

## Recipes

| Recipe | Fits |
|---|---|
| `examples/sft/qwen3_5/qwen3.6-35b-a3b-mtp-head-only.yaml` | The head over a frozen trunk, at the learning rate and warmup the gate does not warn off |
| `examples/sft/glm4/glm-4.7-flash-mtp-head-only.yaml` | The same fit at the same rate, which the gate stopped on GLM-4's first-turn rows, so this recipe's run may exit non-zero |
| `examples/sft/nemotron_h/nemotron-3.5-lightning-mtp-head-only.yaml` | The same fit, at the lower learning rate whose fit passed the gate on first-turn rows |
| `examples/sft/qwen3_5/qwen3.6-35b-a3b-mtp-joint.yaml` | The head inside the SFT recipe's objective, at the weight DeepSeek-V3 published for pretraining |

Both Qwen3.6 recipes render `qwen3.6-reasoning-effort.jinja`, which puts an empty think block before every reply. Without the block, the same reply tokens score a next-token cross-entropy of 3.03 and top-1 of 0.27, against 0.85 and 0.77 with it, on Halo, stock transformers and vLLM alike. So `qwen3-multiturn.jinja` gives a run an `eval_loss` near 3.3 that a frozen trunk keeps. A no-head SFT run reaches 0.83 after its first two real optimizer steps at 1e-5, with `grad_norm` falling from 244 to 4.5.

| `head_only` recipe, 150 steps, `soft` | Acceptance on its rows | `eval_loss` | `eval_mtp_top1` | vLLM on its checkpoint | Release head, same launch |
|---|---|---|---|---|---|
| `qwen3.6-reasoning-effort.jinja` | 0.8376 to 0.8494 | 0.899 | 0.704 to 0.712 | 0.8339 | 0.8311 |
| `qwen3-multiturn.jinja` | 0.3076 to 0.8656 | 3.286 | 0.662 to 0.193 | 0.8372 | 0.8394 |

The Qwen3.5-35B-A3B, Qwen3.5-122B-A10B, Qwen3-Next and two Qwen3.8-Flash-Next recipes also render `qwen3-multiturn.jinja`. The loss it starts at differs by model: Qwen3.5-35B-A3B's recipe starts at 1.12, on rows packed to 33,000 tokens. Train and serve under the same render.

Neither render shows a served gain. Each recipe's rows are ultrachat replies, not a server's own samples after an open think block, so the gate's reading here does not predict the served one, and the template only keeps that reading meaningful. The `joint` recipe's cost is under [Step cost](#step-cost), and what it does to a trunk or a served head over a fine-tune is not measured. On first-turn rows at its learning rate the GLM-4.7 Flash recipe's acceptance goes from 0.7685 to 0.7649, which the gate stops. Its served reading is under [Serving](#serving).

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

`reject_unsupported_mtp_options` (`halo/trainers/sft_rules.py`) refuses these before the load: context, tensor and pipeline parallelism, HSDP, an accelerate launch, adapters and quantized loads, `lowp_precision`, `torch_compile`, `tree_packing`, image rows, label smoothing, `loss_type` other than `nll` or `chunked_nll`, `save_sharded_ep` where the export writes trunk copies, and `mtp_head_source` under `init_from_scratch`. `head_only` also refuses gradient checkpointing and `gradient_checkpointing_plan`, freeze patterns, `init_from_scratch`, a balancing mode that updates off the trunk, `fp32_non_ep_params`, `fp32_experts`, and a gate with no eval split. The trainer raises at construction if its forward takes no labels, or if the head is frozen entirely by the freeze patterns. `added_special_tokens` past the checkpoint's rows raises at tokenizer setup, because the resize replaces the output embedding the head's term holds. Grow the vocabulary first with `patch_vocab.py`, which carries the head.

If the run was trained under context or tensor parallelism, you can get a head for it with a `head_only` fit on its export, using rows short enough to run without either.
