# Qwen3 Family

The family covers the dense model (`Qwen3ForCausalLM`), the MoE model (`Qwen3MoeForCausalLM`) and the text branch of the VL model.

Per-axis support is listed in the Qwen3 rows of the [compatibility matrix](README.md#compatibility-matrix).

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

The full fine-tune trains without gradient checkpointing. Its micro-batch is two packed 4,096-token rows, and their activations take about 37 GiB, which fits under FSDP2 on several GPUs. That is 18.6 GiB per 4,096 tokens with Halo's default Liger kernels, measured on one B300.

A single GPU also holds the whole model, its accumulated gradient and the AdamWBF16 state. Those add about another 30 GiB (measured on the same B300), for about 67 GiB in total before transients, so a one-GPU launch on an 80 GB Hopper GPU passes `--gradient_checkpointing=true`.

The canonical examples for each method (DPO, SMPO, KTO, reward, classification, distillation, GRPO task configs) are built on Qwen3.5/3.6 and listed on [Qwen3.5 / Qwen3.6](qwen3_5.md).

## Qwen3 MoE

`EPQwen3MoELayer` (`halo/distributed/expert_parallel/families/qwen3.py`) replaces `Qwen3MoeSparseMoeBlock`.

- Routing takes the top-k of a softmax, and the gate returns `(logits, weights, experts)`.
- Each expert computes `down(act(gate(x)) * up(x))`. The activation `act` is read off `Qwen3MoeExperts.act_fn`, which is the resolved `hidden_act` (SiLU on every released checkpoint).
- The experts are stored pre-fused, as `gate_up_proj [E, 2M, H]` and `down_proj [E, H, M]`. When the EP layer is constructed, they are split into separate `gate_proj`, `up_proj` and `down_proj` for sharding.
- On SM90+, the experts run on Grouped GEMM, and the fallback is a per-expert loop with `index_add_`. On B300, you can set `moe_backend: mok` to run the exchange and the experts on Mixture-of-Kittens' fused kernels instead ([Mixture-of-Kittens backend](../parallelism/expert-parallelism.md#mixture-of-kittens-backend)).
- `gather_expert_state_dict` emits the per-expert hub layout for RL weight sync. Both pinned engines read that layout, vLLM 0.32.0 via `RoutedExperts` and SGLang 0.5.22 via the `qwen3_moe` loader (`make_expert_params_mapping`), so you can sync with either `rollout_backend` ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

To balance the router, the EP layer recomputes which experts are selected using the router's own logits, and adds the DeepSeek-V3 bias to the scores used for selection. The weights for the gate are the softmax of the raw logits, without the bias, and follow the family's `norm_topk_prob`.

The architecture doesn't have a slot for a bias (the gate is a bare weight), so if you train a bias it stays in the trainer. `moe_balancing: bias_update` raises, and you opt in explicitly with `bias_update_transient`. Exported checkpoints do not serve with the trained bias. `auto` stays on `aux_loss`, since `Qwen3MoeForCausalLM.forward` declares `output_router_logits` ([Callbacks](../training-methods/callbacks.md#moe-balancing-modes)).

CP wraps `Qwen3MoeAttention` in `Qwen3MoeUlyssesAttention` (`halo/distributed/context_parallel/families.py`), with RoPE applied before the all-to-all and native GQA.

With selective TP, only the attention is sharded, with `q/k/v_proj` sharded colwise and `o_proj` rowwise. The embeddings and `lm_head` stay replicated, and the expert layers belong to EP. With ETP, `gate_proj`, `up_proj` and `down_proj` are sharded along the intermediate dimension. Because Qwen3 already stores the gate and up separately, the same compute path is used with and without ETP, and `M` is smaller with ETP.

PP is registered at any split offset. Because there is no exportable bias slot and the aux-loss path is severed by the split, a PP run sets `moe_balancing: none` ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

Expert LoRA works under EP, using native grouped adapters (`_init_expert_lora`), but it is rejected under TP and EP+TP. If `expert_tp_size > 1`, expert targets are also refused and only attention LoRA runs, because the replicated half of the expert adapter would receive partial gradients.

Both dense and MoE Qwen3 models work with `tree_packing: true` ([Tree Packing](../optimization/tree-packing.md)). A run that pins `flash_attention_2` and leaves `tree_full_attention` unset uses the `gather` form.

There is no Qwen3 MoE recipe, but the EP benchmarks and GPU suites run `Qwen/Qwen3-30B-A3B-Instruct-2507`.

## Qwen3-VL

For CP, `Qwen3VLTextAttention` uses `Qwen3MoeUlyssesAttention`.

Under TP, a dense Qwen3-VL is handled by HF-native `tp_plan="auto"`. But the text config's `base_model_tp_plan` only has `embed_tokens` in it, so none of the decoder parameters are sharded, and the load raises, rather than run `tp_size` full replicas at `1/tp_size` of the throughput. Use plain FSDP2 for dense VLM training.

CP only covers text-only rows, since the CP wrapper refuses `pixel_values`. The MoE variants get no EP, because no EP layer claims `Qwen3VLMoeTextSparseMoeBlock`. Also, `Qwen3VLMoeTextAttention` is not in the CP or the selective-TP registry.

No dedicated SFT configs are provided, but `tests/gpu/trainers/sft/test_sft_vlm.py` loads `Qwen/Qwen3-VL-2B-Instruct` on text rows. Three other tests train this model on images: `test_dpo_vlm.py`, `test_smpo_vlm.py` and `test_self_distillation_vlm.py` ([Vision-language models](../training-methods/sft.md#vision-language-models)).

## RL chat template

The stock Qwen3 templates don't specify an effort level, so if your env-GRPO run samples effort levels, you
need to use one of the templates that do specify one
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)) and set
`force_chat_template: true`. You also need to serve the same file
([Chat template](../training-methods/async-grpo/episodes.md#chat-template)).

Each of these templates is its hub template plus the level line after the system text:

- `jinja-templates/qwen3/qwen3-reasoning-effort.jinja` is for the hybrid-thinking releases (Qwen3-0.6B,
  Qwen3-8B). It honors `enable_thinking` the same way the hub template does. If `enable_thinking` is `false`,
  it writes a closed think block into the generation prompt. Otherwise, the model opens its own think block.
  The hub template does not write a think block on a past turn without reasoning, so this template does not
  read `preserve_thinking`.
- `jinja-templates/qwen3/qwen3-instruct-2507-reasoning-effort.jinja` is for the Instruct-2507 releases, which
  do not have a reasoning block. The effort level changes the line and the non-reasoning keys in its profile,
  such as the tool budgets in code contests. Do not set any of the
  [reasoning length terms](../training-methods/async-grpo/reasoning.md#reasoning-length-reward), because there
  is no reasoning block for them to read. `rollout_thinking: false` is refused, because there is no think
  block to close. If your run uses a single effort level, you can serve the stock template.

Serve each with the family's tool parser ([Rollout Servers](../infrastructure/rollout-servers.md#running-it)).
