# Qwen3-Next

The Qwen3-Next-80B-A3B Instruct and Thinking releases run on `Qwen3NextForCausalLM` (`model_type: qwen3_next`), a text-only causal LM built from the same parts as Qwen3.5-MoE. The MoE block (`Qwen3NextSparseMoeBlock`) has routed experts plus a sigmoid-gated shared expert. The layers interleave full attention with `Qwen3NextGatedDeltaNet` linear attention on a period of 4, and the gated `q_proj` is double-width, with partial RoPE.

80B-A3B has 48 layers, of which 12 are full attention and 36 are linear attention. It routes each token to the top-10 of 512 experts, and the routed experts hold 97% of the model's parameters. The 2 KV heads have a width of 256.

EP and ETP work, while CP, TP and PP are refused at load. The status of each axis is in the [compatibility matrix](README.md#compatibility-matrix). The tiny-model GPU tests pass for EP and ETP. They cover EP against the reference model, deterministic expert gradients, export and LoRA merged-save round trips, and preference resume at ep2, etp2 and ep2 × etp2. No full-scale checkpoint is trained here.

## EP layer

`EPQwen3NextMoELayer` (`halo/distributed/expert_parallel/families/qwen3_next.py`) is a subclass of `EPQwen3_5MoELayer` and inherits its whole contract: fused routed experts, grouped GEMM, the fused-GLU split under ETP and the replicated shared expert ([Qwen3.5](qwen3_5.md#ep-layer)).

The only difference is the router. The Qwen3.5 router always renormalizes the top-k weights, while `Qwen3NextTopKRouter` renormalizes them only when its `norm_topk_prob` is `true`, as it is on the released checkpoints. The layer reads that flag live in every gate weight it re-derives, both in routing replay (`_gate_weights_at`) and in the balancing-biased route (`_biased_route`, which takes the top-k on the biased probabilities and then applies the router's own gating at those indices). A zero bias reproduces the router for either value of the flag.

At `expert_parallel_size: 1`, a load with `use_grouped_gemm` on installs the layer. The experts then run Halo's grouped GEMM instead of transformers' `grouped_mm` experts, and FSDP2 shards them (`fsdp_shard_ep1_experts`). `accelerate launch` refuses that load ([Standalone grouped GEMM mode](../optimization/grouped-gemm.md#standalone-grouped-gemm-mode)).

## Checkpoint layout

The hub checkpoints store the experts as one tensor per expert, named `mlp.experts.{i}.{gate,up,down}_proj.weight`. Transformers fuses these on load. The spec declares this layout via `FUSED_SPLIT_PER_EXPERT` over the GLU projection names, and every writer applies it.

The gathered EP save and `merge_ep_shards.py` both write the hub's per-expert keys, and `from_pretrained` and the loaders in both pinned engines read them. The lazy EP loader also reads the per-expert keys, and fuses the expert slice for each rank directly.

`from_pretrained` drops the `mtp.*` multi-token-prediction head from the hub checkpoint, so your exports have none unless the run [trains it](#mtp-head).

## Attention and packing

Attention is resolved as on [Qwen3.5](qwen3_5.md#full-attention-qwen3_5moeattention), from the 256-wide heads. It uses FA4's head_dim-256 path on Blackwell, including the padded scripts, and SDPA under `full_determinism`. For SFT rows that hold several documents, it uses FA2 when `attn_implementation` is not set ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)). The shipped recipe pins FA2 for its packed rows, including on Hopper.

Packed rows are isolated as on Qwen3.5. The collators emit `seq_idx` and `cu_seq_lens_q` for the GatedDeltaNet layers, and packing is refused without the `fla` and `causal-conv1d` kernels that read them ([Document isolation](../data/collators.md#document-isolation-under-packing)). On Hopper, the gated chunk backward runs as on Qwen3.5 ([Linear attention](qwen3_5.md#linear-attention-qwen3_5moegateddeltanet)).

## Balancing

The router is a bare weight with no bias slot. `moe_balancing: auto` resolves to `aux_loss`, and since the layer calls the real router, the forward's `output_router_logits` capture still works under EP.

`bias_update` raises. The opt-in is `bias_update_transient`, which is trainer-only, and its bias is not exported ([Callbacks](../training-methods/callbacks.md#moe-balancing-modes)).

## Refused modes

- CP would split the 36 of 48 layers that are `linear_attention`, whose conv and recurrent scan run along the sequence axis ([Qwen3.5](qwen3_5.md#why-moe-hybrid-cp-is-refused)).
- TP would shard no layer, since `Qwen3NextAttention` is not in `TP_SHARDABLE_ATTENTION_CLASSES`.
- PP is refused by name, since `Qwen3NextModel` has no `PPFamilySpec`.

## RL weight sync

The spec's `weight_sync_refusal` stops online and async GRPO right after the script reads the config. Both pinned engines register `Qwen3NextForCausalLM`, and both loaders map the per-expert names the gather produces one key at a time without asserting per-call coverage. Neither client has the family in `UNSERVABLE_MODEL_TYPES`, but no sync into either has been validated end to end ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

## Liger

The Liger spec for this family keeps upstream's RMSNorm and FLCE, and uses `fla` for the GatedDeltaNet gated norm. It also takes over `swiglu` for `Qwen3NextMLP`, the class used for the dense MLP and for the shared expert, which the EP layer adopts unchanged ([Liger Kernels](../optimization/liger-kernels.md#upstream-covered-families-halo-extends)).

## MTP head

`mtp_loss_weight` trains the release's `mtp.*` head ([MTP heads](../optimization/mtp-heads.md)). The config does not declare a tail count, so Halo assumes one layer, like both engines.

## Configs

The SFT recipe for 80B-A3B is `examples/sft/qwen3_next/qwen3-next-80b-a3b-ultrachat-ep.yaml`. It trains packed rows with FA2 and `qwen3-multiturn.jinja` ([its first-step loss on Qwen3.6](qwen3_5.md#configs)), at EP=8, with 64 experts per rank. Each rank holds about 9.7B expert parameters, and their weights, gradients and AdamWBF16 moments come to 8 bytes per parameter. That is about 77 GB (72 GiB) per GPU before any activation, so the recipe fits B200/B300 but not an 80 GB H100.
