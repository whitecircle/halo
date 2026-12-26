# Qwen3 Family

The family includes the dense model (`Qwen3ForCausalLM`), the MoE model (`Qwen3MoeForCausalLM`), and the text branch of
the VL model.

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support, in its Qwen3 rows.

Qwen3.5 and Qwen3.6 share the name prefix but use a different `Qwen3_5*` class hierarchy, documented on [their own page](qwen3_5.md).

## Qwen3 dense

Dense Qwen3 is a standard transformer with GQA, RoPE and a SwiGLU MLP, and it runs as the stock `Qwen3ForCausalLM` with
no patching.

- FSDP2 is the default when launching with torchrun, and under `accelerate launch` it depends on the
  `--config_file`.
- TP runs HF's native `tp_plan="auto"`, which shards attention and MLP.
- CP wraps `Qwen3Attention` in the same `Qwen3MoeUlyssesAttention` as Qwen3 MoE and Qwen3-VL.
- PP is registered for the dense family, but the tie gate refuses the tied 0.6B, 1.7B and 4B checkpoints. The
  checkpoints from 8B up can be split
  ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).
- LoRA works with FSDP/DP and CP. Native PEFT LoRA also works under pure TP with DP=1, but only for dense SFT ([PEFT](../optimization/peft.md#parallelism-compatibility)).

### Configs

| Config | Method | Base model |
|---|---|---|
| `examples/sft/qwen3/qwen3-4b-ultrachat.yaml` | SFT (full), 4K seq | `Qwen/Qwen3-4B-Instruct-2507` |
| `examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml` | SFT (LoRA) | `Qwen/Qwen3-4B-Instruct-2507` |
| `examples/sft/qwen3/qwen3-4b-ultrachat-qlora.yaml` | SFT (QLoRA) | `Qwen/Qwen3-4B-Instruct-2507` |
| `examples/sft/qwen3/qwen3-8b-multinode-pp2.yaml` | SFT (full), `pp2` across two 8-GPU nodes | `Qwen/Qwen3-8B` |
| `examples/embedding/qwen3/embedding-qwen3-4b-nq.yaml` | Embedding | `Qwen/Qwen3-Embedding-4B` |
| `examples/grpo/online/qwen3/online-grpo-qwen3-{4b,8b}-smoke.yaml` | Online GRPO smoke | `Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3-8B` |
| `examples/grpo/online/qwen3/online-grpo-qwen3-8b-rlrr-math.yaml` | Online GRPO (RLVR + RLRR) | `Qwen/Qwen3-8B` |
| `examples/grpo/{online/rlvr-online-grpo,environmental/environmental-grpo}-template.yaml` | RLVR / env GRPO templates | `Qwen/Qwen3-4B-Instruct-2507` |

The full fine-tune trains without gradient checkpointing. Each micro-batch, two packed 4,096-token rows, takes about 37 GiB of activations (18.6 GiB per 4,096 tokens with Halo's default Liger kernels, measured on one B300), which fit under FSDP2 on several GPUs. On a single GPU the whole model, its accumulated gradient and AdamWBF16 state add about another 30 GiB (measured on the same B300), for about 67 GiB in total before transients. A one-GPU launch on an 80 GB Hopper GPU therefore passes `--gradient_checkpointing=true`.

The per-method canonical examples (DPO, SMPO, KTO, reward, classification, distillation, GRPO task configs) are built on Qwen3.5/3.6 and listed on [Qwen3.5 / Qwen3.6](qwen3_5.md).

## Qwen3 MoE

`EPQwen3MoELayer` (`halo/distributed/expert_parallel/families/qwen3.py`) replaces `Qwen3MoeSparseMoeBlock`.

- Routing is softmax with top-k, and the gate returns `(logits, weights, experts)`.
- The activation is `down(act(gate(x)) * up(x))`, where `act` is read off `Qwen3MoeExperts.act_fn` (the resolved `hidden_act`, SiLU on every released checkpoint).
- Storage is a pre-fused `gate_up_proj [E, 2M, H]` and `down_proj [E, H, M]`, split at EP layer construction into separate `gate_proj`, `up_proj` and `down_proj` for sharding.
- Compute is Grouped GEMM on SM90+, falling back to a per-expert loop with `index_add_`. On B300,
  `moe_backend: mok` runs the exchange and the experts on Mixture-of-Kittens' fused kernels instead
  ([Mixture-of-Kittens backend](../parallelism/expert-parallelism.md#mixture-of-kittens-backend)).
- For RL weight sync, `gather_expert_state_dict` emits the per-expert hub layout, which both pinned
  engines read: vLLM 0.32.0 via `RoutedExperts` and SGLang 0.5.22 via the `qwen3_moe` loader
  (`make_expert_params_mapping`). Either `rollout_backend` works for the sync
  ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

To balance the router, the EP layer recomputes selection from the router's own logits, adding the DeepSeek-V3 bias to the selection scores. The gate weights use the unbiased softmax and follow the family's `norm_topk_prob`.

The architecture has no bias slot (the gate is a bare weight), so a trained bias stays in the trainer. `moe_balancing: bias_update` raises, and `bias_update_transient` is the explicit opt-in. Exported checkpoints serve without the trained bias. `auto` stays on `aux_loss`, since `Qwen3MoeForCausalLM.forward` declares `output_router_logits` ([Callbacks](../training-methods/callbacks.md#moe-balancing-modes)).

CP wraps `Qwen3MoeAttention` in `Qwen3MoeUlyssesAttention` (`halo/distributed/context_parallel/families.py`), with RoPE before the all-to-all and native GQA.

Selective TP shards attention only (`q/k/v_proj` colwise, `o_proj` rowwise). Embeddings and `lm_head` stay replicated, and expert layers belong to EP. ETP shards `gate_proj`, `up_proj` and `down_proj` along the intermediate dimension. Because Qwen3 already stores gate and up separately, the same compute path is used with and without ETP, with a smaller `M` under ETP.

PP is registered at any split offset. With no exportable bias slot and the aux-loss path severed by the split, a PP run sets `moe_balancing: none` ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

Expert LoRA works under EP through native grouped adapters (`_init_expert_lora`), but is rejected under TP and EP+TP. With `expert_tp_size > 1`, expert targets are refused too and only attention LoRA runs, since the replicated expert adapter half would receive partial gradients.

Dense and MoE Qwen3 take `tree_packing: true` ([Tree Packing](../optimization/tree-packing.md)). A run pinned to `flash_attention_2` with `tree_full_attention` unset resolves to the `gather` form.

No Qwen3 MoE recipe ships, but the EP benchmarks and GPU suites run
`Qwen/Qwen3-30B-A3B-Instruct-2507`.

## Qwen3-VL

`Qwen3VLTextAttention` reuses `Qwen3MoeUlyssesAttention` for CP.

Under TP, a dense Qwen3-VL goes through HF-native `tp_plan="auto"`, but its text config's `base_model_tp_plan` only names `embed_tokens`, so no decoder parameter is sharded and the load raises rather than running `tp_size` full replicas at `1/tp_size` throughput. Use plain FSDP2 for dense VLM runs. CP covers only text-only rows, since the CP wrapper refuses `pixel_values`. The MoE variants get no EP, because no EP layer claims `Qwen3VLMoeTextSparseMoeBlock`, and `Qwen3VLMoeTextAttention` is in neither the CP nor the selective-TP registry.

No dedicated SFT configs ship, but `tests/gpu/trainers/sft/test_sft_vlm.py` loads `Qwen/Qwen3-VL-2B-Instruct` on text rows, and `test_dpo_vlm.py`, `test_smpo_vlm.py` and `test_self_distillation_vlm.py` train it on images ([Vision-language models](../training-methods/sft.md#vision-language-models)).

## RL chat template

The stock Qwen3 templates state no effort level, so an env-GRPO run that draws levels pins one that does
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)) with `force_chat_template: true`
and serves the same file ([Chat template](../training-methods/async-grpo/episodes.md#chat-template)). Each file is its
hub template plus the level line after the system text:

- `jinja-templates/qwen3/qwen3-reasoning-effort.jinja` is for the hybrid-thinking releases (Qwen3-0.6B, Qwen3-8B). It
  reads `enable_thinking` the way the hub does. If `enable_thinking` is `false`, it writes a closed think block into
  the generation prompt. Otherwise, the model opens its own. The hub renders no think block on a past turn that
  carries no reasoning, so the file does not read `preserve_thinking`.
- `jinja-templates/qwen3/qwen3-instruct-2507-reasoning-effort.jinja` is for the Instruct-2507 releases, which have no
  reasoning block. A level changes the line and the non-reasoning keys in its profile, such as code contests' tool
  budgets. The [reasoning length terms](../training-methods/async-grpo/reasoning.md#reasoning-length-reward) have no
  reasoning to read, so do not set any. `rollout_thinking: false` is refused, because there is no block to close. A
  run at one level can serve the stock template.

Serve each with the family's tool parser ([Rollout Servers](../infrastructure/rollout-servers.md#running-it)).
