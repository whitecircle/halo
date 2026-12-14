# Qwen3 Family

Three variants: dense (`Qwen3ForCausalLM`), MoE (`Qwen3MoeForCausalLM`), and the text branch of the VL model.

Per-axis support: the Qwen3 rows of the [compatibility matrix](README.md#compatibility-matrix).

Qwen3.5 / Qwen3.6 share the name prefix but use a different `Qwen3_5*` class hierarchy, documented on [their own page](qwen3_5.md).

## Qwen3 dense

Standard transformer with GQA, RoPE, SwiGLU MLP. Stock `Qwen3ForCausalLM`, no patching.

- FSDP2 is the default under torchrun; under `accelerate launch` the `--config_file` decides.
- TP runs HF's native `tp_plan="auto"`, which shards attention and MLP.
- CP wraps `Qwen3Attention` in the same `Qwen3MoeUlyssesAttention` as Qwen3 MoE and Qwen3-VL.
- PP is registered for the dense family; the tie gate refuses the tied 0.6B, 1.7B and 4B checkpoints, and 8B and
  up split ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).
- LoRA runs under FSDP/DP and CP; native PEFT LoRA also runs under pure TP with DP=1 for dense SFT only ([PEFT](../optimization/peft.md#parallelism-compatibility)).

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

The full fine-tune trains without gradient checkpointing. Each micro-batch, two packed 4,096-token rows, holds about 37 GiB of activations (18.6 GiB per 4,096 tokens with Halo's default Liger kernels, measured on one B300), which fit under FSDP2 on several GPUs. On a single GPU the whole model, its accumulated gradient and AdamWBF16 state add about 30 GiB (measured on the same B300), about 67 GiB in all before transients, so a one-GPU launch on an 80 GB Hopper GPU passes `--gradient_checkpointing=true`.

The per-method canonical examples (DPO, SMPO, KTO, reward, classification, distillation, GRPO task configs) are built on Qwen3.5/3.6 and listed on [Qwen3.5 / Qwen3.6](qwen3_5.md).

## Qwen3 MoE

`EPQwen3MoELayer` (`halo/distributed/expert_parallel/families/qwen3.py`) replaces `Qwen3MoeSparseMoeBlock`.

- Routing: the gate returns `(logits, weights, experts)`; softmax + top-k.
- Activation: `down(act(gate(x)) * up(x))`, where `act` is read off `Qwen3MoeExperts.act_fn` (the resolved `hidden_act`, SiLU on every released checkpoint) rather than assumed.
- Storage: pre-fused `gate_up_proj [E, 2M, H]` + `down_proj [E, H, M]`, split at EP layer construction into separate `gate_proj` / `up_proj` / `down_proj` for sharding.
- Compute: Grouped GEMM on SM90+, falling back to a per-expert loop with `index_add_`. On B300,
  `moe_backend: mok` runs the exchange and the experts on Mixture-of-Kittens' fused kernels instead
  ([Mixture-of-Kittens backend](../parallelism/expert-parallelism.md#mixture-of-kittens-backend)).
- RL weight sync: `gather_expert_state_dict` emits the per-expert hub layout, which both pinned
  engines read: vLLM 0.32.0's `RoutedExperts` and SGLang 0.5.22's `qwen3_moe` loader
  (`make_expert_params_mapping`). Either `rollout_backend` takes the sync
  ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

For router balancing the EP layer re-derives selection from the router's own logits. It adds the DeepSeek-V3 bias to the selection scores, while the gate weights stay on the unbiased softmax and honor the family's `norm_topk_prob`.

The architecture has no bias slot (the gate is a bare weight), so the bias is trainer-only: `moe_balancing: bias_update` raises and the explicit `bias_update_transient` is the opt-in, with exported checkpoints serving without the trained bias. `auto` stays on `aux_loss`, since `Qwen3MoeForCausalLM.forward` declares `output_router_logits` ([Callbacks](../training-methods/callbacks.md#moe-balancing-modes)).

CP wraps `Qwen3MoeAttention` in `Qwen3MoeUlyssesAttention` (`halo/distributed/context_parallel/families.py`), with RoPE before the all-to-all and native GQA.

Selective TP shards attention only, `q/k/v_proj` colwise and `o_proj` rowwise; embeddings and `lm_head` stay replicated, and expert layers belong to EP. ETP shards `gate_proj` / `up_proj` / `down_proj` along the intermediate dim; because Qwen3 already stores gate and up separately, the same compute path runs under both ETP and non-ETP with a smaller `M`.

PP is registered at any split offset. With no exportable bias slot and the aux-loss path severed by the split, a PP run sets `moe_balancing: none` ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

Expert LoRA works under EP through native grouped adapters (`_init_expert_lora`). It is rejected under TP and EP+TP. At `expert_tp_size > 1` only attention LoRA runs, as the replicated expert adapter half would take partial gradients.

Dense and MoE Qwen3 take `tree_packing: true` ([Tree Packing](../optimization/tree-packing.md)). A run pinned to `flash_attention_2` with `tree_full_attention` unset resolves to the `gather` form.

No Qwen3 MoE recipe ships; the EP benchmarks and GPU suites run `Qwen/Qwen3-30B-A3B-Instruct-2507`.

## Qwen3-VL

`Qwen3VLTextAttention` reuses `Qwen3MoeUlyssesAttention` for CP.

Under TP a dense Qwen3-VL goes through HF-native `tp_plan="auto"`, and its text config's `base_model_tp_plan` names only `embed_tokens`. No decoder parameter shards, so the load raises rather than running `tp_size` full replicas at `1/tp_size` throughput. Use plain FSDP2 for dense VLM runs; CP covers only text-only rows, since the CP wrapper refuses `pixel_values`. The MoE variants get no EP: no EP layer claims `Qwen3VLMoeTextSparseMoeBlock`, and `Qwen3VLMoeTextAttention` is in neither the CP nor the selective-TP registry.

No dedicated SFT configs ship; `tests/gpu/trainers/sft/test_sft_vlm.py` loads `Qwen/Qwen3-VL-2B-Instruct` on text rows, and `test_dpo_vlm.py`, `test_smpo_vlm.py` and `test_self_distillation_vlm.py` train it on images. See [Vision-language models](../training-methods/sft.md#vision-language-models).

## RL chat template

The stock Qwen3 templates state no effort level, so an env-GRPO run that draws levels pins one that does
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)) with `force_chat_template: true`
and serves the same file ([Chat template](../training-methods/async-grpo/episodes.md#chat-template)). Each file is its
hub template plus the level line after the system text:

- `jinja-templates/qwen3/qwen3-reasoning-effort.jinja` for the hybrid-thinking releases (Qwen3-0.6B, Qwen3-8B). It
  reads `enable_thinking` as the hub does: `false` writes a closed think block into the generation prompt, and
  otherwise the model opens its own. The hub renders no think block on a past turn that carries no reasoning, so the
  file reads no `preserve_thinking`.
- `jinja-templates/qwen3/qwen3-instruct-2507-reasoning-effort.jinja` for the Instruct-2507 releases, which have no
  reasoning block. A level changes the line and its profile's non-reasoning keys, such as code contests' tool
  budgets; the [reasoning length terms](../training-methods/async-grpo/reasoning.md#reasoning-length-reward) have no
  reasoning to read, so set none. `rollout_thinking: false` is refused, as there is no block to close. A run at one
  level can serve the stock template.

Serve each with the family's tool parser ([Rollout Servers](../infrastructure/rollout-servers.md#running-it)).
