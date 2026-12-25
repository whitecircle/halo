# Qwen3-Next

`Qwen3NextForCausalLM` (`model_type: qwen3_next`) runs the Qwen3-Next-80B-A3B Instruct and Thinking releases. It is a text-only causal LM built from the same parts as Qwen3.5-MoE: the MoE block (`Qwen3NextSparseMoeBlock`: routed experts plus a sigmoid-gated shared expert), the period-4 interleave of full attention with `Qwen3NextGatedDeltaNet` linear-attention layers, and the double-width gated `q_proj` with partial RoPE. 80B-A3B has 48 layers (12 full attention, 36 linear attention), 512 routed experts with top-10 routing, and 2 KV heads of width 256. The routed experts hold 97% of the model's parameters.

The [compatibility matrix](README.md#compatibility-matrix) has the per-axis status. EP and ETP work, and CP, TP and PP are refused at load. EP and ETP pass the tiny-model GPU tests, which cover EP against the reference model, deterministic expert gradients, export and LoRA merged-save round trips, and preference resume at ep2, etp2 and ep2 × etp2. No full-scale checkpoint is trained here.

## EP layer

`EPQwen3NextMoELayer` (`halo/distributed/expert_parallel/families/qwen3_next.py`) subclasses `EPQwen3_5MoELayer` and inherits its whole contract: fused routed experts, grouped GEMM, the fused-GLU split under ETP and the replicated shared expert ([Qwen3.5](qwen3_5.md#ep-layer)).

The only difference is the router: `Qwen3NextTopKRouter` renormalizes the top-k weights only under its `norm_topk_prob`, which is `true` on the released checkpoints, while Qwen3.5's router always renormalizes. Every gate weight the layer re-derives reads that flag live, in routing replay (`_gate_weights_at`) and in the balancing-biased route (`_biased_route`, which takes top-k on the biased probabilities and then applies the router's own gating at those indices). A zero bias reproduces the router for either value of the flag.

At `expert_parallel_size: 1` a load with `use_grouped_gemm` on installs the layer, so the experts run Halo's grouped GEMM and FSDP2 shards them (`fsdp_shard_ep1_experts`) instead of running transformers' `grouped_mm` experts. `accelerate launch` refuses that load ([Standalone grouped GEMM mode](../optimization/grouped-gemm.md#standalone-grouped-gemm-mode)).

## Checkpoint layout

The hub checkpoints store the experts one tensor per expert (`mlp.experts.{i}.{gate,up,down}_proj.weight`), which transformers fuses on load. The spec declares that layout (`FUSED_SPLIT_PER_EXPERT` over the GLU projection names), and every writer applies it. The gathered EP save and `merge_ep_shards.py` both emit the hub's per-expert keys, which `from_pretrained` and both pinned engines' loaders read. The lazy EP loader reads the per-expert keys and fuses each rank's expert slice directly.

`from_pretrained` drops the hub's `mtp.*` multi-token-prediction head, so exports carry none unless the run [trains it](#mtp-head).

## Attention and packing

Attention is resolved as on [Qwen3.5](qwen3_5.md#full-attention-qwen3_5moeattention), from the 256-wide heads. It uses FA4's head_dim-256 path on Blackwell, including the padded scripts, and SDPA under `full_determinism`. For SFT rows that hold several documents, it uses FA2 when `attn_implementation` is not set ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)). The shipped recipe pins FA2 for its packed rows, including on Hopper.

Packed rows are isolated as on Qwen3.5. The collators emit `seq_idx` and `cu_seq_lens_q` for the GatedDeltaNet layers, and packing is refused without the `fla` and `causal-conv1d` kernels that read them ([Document isolation](../data/collators.md#document-isolation-under-packing)). On Hopper, the gated chunk backward runs as on Qwen3.5 ([Linear attention](qwen3_5.md#linear-attention-qwen3_5moegateddeltanet)).

## Balancing

The router is a bare weight with no bias slot, and `moe_balancing: auto` resolves to `aux_loss`. The layer calls the real router, so the forward's `output_router_logits` capture still works under EP. `bias_update` raises, and `bias_update_transient` is the trainer-only opt-in, whose bias is not exported ([Callbacks](../training-methods/callbacks.md#moe-balancing-modes)).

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

`examples/sft/qwen3_next/qwen3-next-80b-a3b-ultrachat-ep.yaml` runs 80B-A3B SFT at EP=8, 64 experts per rank, on packed rows with FA2 and `qwen3-multiturn.jinja` ([its first-step loss on Qwen3.6](qwen3_5.md#configs)). Each rank holds about 9.7B expert parameters, so their weights, gradients and AdamWBF16 moments, 8 bytes per parameter, take about 77 GB (72 GiB) per GPU before any activation. The recipe fits B200/B300 but not an 80 GB H100.
