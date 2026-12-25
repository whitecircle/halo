# GPT-OSS

GPT-OSS is a MoE in two sizes, 20B and 120B, with **attention sinks** (per-head learnable scalars) and an interleaved expert layout. The grouped-GEMM and ETP paths de-interleave the experts at load and re-interleave them on save.

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support, and every axis runs on both sizes. As with every MoE, TP goes through Halo's selective-TP path, on attention only ([Tensor Parallelism](../parallelism/tensor-parallelism.md#the-selective-tp-plan)). Under pipeline parallelism, set `moe_balancing` to `bias_update` or `none`, because the split severs `aux_loss`. The two-node recipe is `examples/sft/gptoss/gptoss-20b-multinode-pp2-ep8.yaml` ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

## EP layer

`EPGptOssMoELayer` (`halo/distributed/expert_parallel/families/gpt_oss.py`) replaces `GptOssMLP`.

- Routing is softmax top-k with FP32 weights for DeepEP. The custom router returns `(logits, weights, experts)`.
- Storage is an interleaved `gate_up_proj [E, H, 2M]` (`[g0, u0, g1, u1, …]`) and `down_proj [E, M, H]`, plus the optional expert biases `gate_up_proj_bias [E, 2M]` (interleaved the same way) and `down_proj_bias [E, H]`.
- For compute, **Grouped GEMM** (default on SM90+) reads de-interleaved `gate_proj_gmm` and `up_proj_gmm`, which are stored as separate contiguous tensors at init because torch's grouped GEMM raises on a stride-2 operand. Under ETP it reads the sharded pair ETP stores as `gate_proj` and `up_proj`. The **loop fallback** iterates per expert with `index_add_`.
- The activation is a clamped SwiGLU, `(clamp(up) + 1) * clamp(gate) * sigmoid(alpha * clamp(gate))`. Every path (grouped GEMM, ETP and the per-expert loop) runs the same fused Triton kernel forward and backward with fp32 accumulation, `GluCombine.gptoss` in `halo/kernels/fused_glu.py`, latched once per layer and logged as `glu_combine=gptoss`.

    A fixed kernel runs in place of `torch.compile`, which would recompile on the per-step routed-token count and whose float arguments go stale once shapes are dynamic. The loop path splits the halves out of its interleaved projection output first.

    All three paths read `alpha`/`limit` off `GptOssExperts` and reproduce its one fixed formula, so none needs the activation probe that arms the plain-SwiGLU kernel ([GLM-4](glm4.md#fused-swiglu)). GptOss owns these compute paths and never reaches the base `_glu_combine` seam.

## Packing needs a flash backend

`select_data_collator` refuses `packing: true` on eager, SDPA and flex attention for this family.
GPT-OSS builds its attention mask from kwargs that omit `position_ids`, so a packed row runs as one
dense causal sequence and the documents inside it attend across each other silently. The flash
interfaces do receive `position_ids` and isolate correctly, so pin `flash_attention_2` (or a later
FA) whenever packing is on, and use padded batches otherwise
([Document isolation](../data/collators.md#document-isolation-under-packing)).

[Tree packing](../optimization/tree-packing.md) (`tree_packing: true`) runs on this family, so rows that
share a prefix store it once.

## Attention sinks

GptOss attention adds a per-head learnable scalar to the attention logits before softmax.

**TP sharding.** `shard_sinks_param()` (`halo/distributed/tensor_parallel/parallelize_attention.py`) shards sinks per rank as plain tensors, because the forward concatenates sinks with locally sharded logits and a DTensor would mismatch in dimension on the concat. The slice is recorded through `register_hand_sliced` so `gather_hand_sliced_params()` all-gathers it at save time.

**Sink handling** (`halo/models/attention/gpt_oss_sinks.py`). Each run resolves one `SinksPolicy` from `reset_sinks` and `train_sinks` at load and stamps it on the model for the trainer gates. A LoRA run records it in `training_provenance.json` so the merge tools re-apply it, since a merge rebuilds the base from the hub, whose sinks are always live.

- **Neutralized** (`reset_sinks: true`): the sinks are `None` under FA2, since its kernel takes no sink argument. Everywhere else they are `dtype.min` and frozen, so they carry no softmax mass and get zero gradient. Every checkpoint writer re-emits the FA2-removed sinks as `dtype.min`.
- **Live, frozen** (`reset_sinks: false`): the pretrained sinks are kept in every softmax, with `requires_grad=False`. This is the RL setting, because the trainer scores with the sinks the rollout engine serves. It is also the only live policy an adapter run or weight-sync trainer accepts.

    Only sink-carrying implementations are accepted for live sinks: FA4, `flex_attention`, `eager`, and FA3 with an `s_aux` build. A sink-dropping implementation shifts every log-prob by about −3 nats against the served policy (gpt-oss-20b). The resolver refuses one before the load, and `verify_live_sinks_carried` then checks the model every loader builds, including the builds no resolver picks a backend for: a sentence-transformers backbone on a pinned label, and the reward-model scorer, whose checkpoint's own sinks decide. Live sinks are refused under Context Parallelism, because its kernels never see the sink column. On Hopper no fused kernel carries them. `flex_attention` under EP runs uncompiled ([Known issues](../optimization/flash-attention.md#known-issues)) and `eager` runs everywhere, but both hold the full score matrix, so memory bounds the row length.

- **Trainable** (`reset_sinks: false` with `train_sinks: true`): the sinks are live with gradients on, for full fine-tuning under FA4 or `eager` only. Other families refuse `train_sinks` at load.

    The loader patches both `flash_attn.cute` entry points (varlen and dense) with a rescale, so a sink trains without the kernel's own sink backward, which is not validated here. A grad-requiring sink uses the sink-less kernel with `return_lse=True` and applies `out * sigmoid(lse - sink)` outside it. This is algebraically the same as the fused sink, with `d_sink` from the gate and complete `dq/dk/dv` through `dout` and the kernel's `dlse` path.

    `tests/gpu/kernels/test_fa4_trainable_sink_rescale.py` checks all four gradients against an eager reference on both entry points. Frozen sinks and no-grad calls pass through untouched.

    Trainable sinks are refused with:

    - `reset_sinks: true`, because a dtype-min sink has zero gradient
    - `flex_attention`, whose compiled backward gives NaN sink gradients
    - FA3, which has no sink gradient
    - adapter runs, because the adapter artifact has no sink slot
    - weight-sync RL, because no end-to-end sync of a moving sink is validated (frozen live sinks stay equal on both sides)
    - tree packing, because the rescale is unverified under tree attention

## CP, TP, ETP

- **CP.** `GptOssUlyssesAttention` replaces `GptOssAttention` (`halo/distributed/context_parallel/families.py`). It applies RoPE before the all-to-all and uses native GQA. It requires `reset_sinks: true`, because the CP kernels drop the sink column. With live sinks, the wrapper raises at the first forward rather than normalizing every softmax wrongly.
- **TP.** A DTensor plan shards attention only. `embed_tokens` and `lm_head` stay replicated, because sharding them faults with a cuBLAS illegal-memory error under EP+TP, and the MoE experts are handled by EP ([the selective-TP plan](../parallelism/tensor-parallelism.md#the-selective-tp-plan)).
- **ETP.** The interleaved-GLU layout needs re-interleaving back to `[g0, u0, g1, u1, …]` before the checkpoint write. Each rank stores its slice of the de-interleaved pair as `gate_proj` and `up_proj` (biases likewise, `down_proj_bias` on expert-TP rank 0). Grouped GEMM and the per-expert loop both read that pair, so the storage and its checkpoints do not depend on `use_grouped_gemm`.

    See [ETP weight sharding](../parallelism/expert-tensor-parallelism.md#weight-sharding).

## Precision and kernels

- `fp32_non_ep_params: true` is safe, because the router lives inside the EP layer (unlike Gemma 4).
- **Blackwell** auto-selects FA4 under every sink policy. At head_dim 64 GPT-OSS takes none of the head_dim-256 demotions ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)).
- **SFT alternatives.** With sinks reset, `flash_attention_2` (`sinks = None`) and `sdpa` (the `dtype.min` column contributes `exp(dtype.min)=0`) also run end to end, both JIT-free. RL cannot use them ([why](#attention-sinks)). [Flash Attention](../optimization/flash-attention.md#model-specific-handling) says which kernel carries a sink and how the resolver reads it.
- **Sink-free trainer, live engine.** `reject_unsyncable_model` refuses on-policy RL when the FA2 reset removed the sinks Parameter (`reset_sinks: true` under FA2). The sync sends the trainer's named parameters, so the engine would keep serving the pretrained sinks while the trainer is sink-free, and the run would be off-policy throughout with no error at sync time.
- **Hopper FA2** runs the image's build, whose split-K kernels are stubbed and never picked by a forward Halo runs ([Docker → Building](../infrastructure/docker.md#building)).
- **Variable-length RL** (async GRPO) runs FA4 through a per-row dense forward ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)).

## Configs

`examples/sft/gptoss/gptoss-20b-multinode-ep.yaml` is the infra-agnostic EP example for GPT-OSS 20B and the multi-node reference. `gptoss-120b-multinode-ep.yaml` is the same for 120B.

The DPO, SMPO, reward, classification and offline GRPO configs pin `flash_attention_4`, which only the Blackwell image carries. Their scripts also pick FA4 on Blackwell when the label is unset. On other hardware the default for an unset label is SDPA ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)), so on Hopper pass `--attn_implementation=flash_attention_3`. The self-distillation and embedding configs leave the label unset, and their scripts resolve it to FA4 on Blackwell and FA3 on Hopper.

The DPO, SMPO, reward, classification, offline GRPO, self-distillation and 20B multi-node SFT configs train without gradient checkpointing, because at EP8 the activations fit to 32k tokens per rank (159 GiB, [Throughput Benchmarks](../optimization/throughput-benchmarks.md#maximizing-throughput-with-sequence-length-and-batch)). The 120B multi-node config keeps it, since it targets 80 GB parts.

A continuation run keeps the sink policy of the export it starts from, so a multi-stage fine-tune must agree on `reset_sinks` across stages.

The SFT recipes train from the releases as OpenAI ships them, `openai/gpt-oss-20b` and `openai/gpt-oss-120b`, which store their experts in MXFP4 (`gate_up_proj_blocks` / `_scales`, `down_proj_blocks` / `_scales`). The lazy EP and PP loaders decode these to bf16 as they read them, through transformers' `convert_moe_packed_tensors`, and each rank decodes only its own experts, one at a time.

The loaded config drops `quantization_config`, so every full-model save is plain bf16. Stock `from_pretrained` can then load it back once it is whole: a gathered save as written, a sharded save after `merge_ep_shards.py` merges it, and a pipeline-parallel save on per-node storage after `merge_pp_stages.py` merges every node's directory. An adapter save holds only the adapter weights. The BF16 mirrors `unsloth/gpt-oss-{20b,120b}-BF16` still load, at about three times the download.

A whole-model load (tensor or context parallelism without an EP group, ep1, or EP with `ep_lazy_loading: false`) passes `Mxfp4Config(dequantize=True)` to `from_pretrained`. `from_pretrained_verified` does this for any checkpoint that declares MXFP4, because on a GPU host where `kernels` imports, as in the Halo images, transformers would otherwise keep the experts in MXFP4. Every rank stages the whole decoded model: gpt-oss-20b at EP8 on 8× H200 takes about 855 s this way against 5 s lazily, and its worst rank peaks at 50.5 GB of host memory against 6.44 GB (two runs each, warm page cache). The recipes that load a frozen reference or teacher alongside the policy (preference, distillation, KL-regularized) keep the BF16 mirror.

MXFP4 still serves on vLLM, but not under weight sync. Its expert loader has no branch for a bf16 expert tensor, so a synced update would drop every expert weight while the biases land. The [startup preflight](../infrastructure/rollout-servers.md#startup-preflight) refuses a quantized server under a bf16 run. On-policy RL serves a BF16 checkpoint, whichever checkpoint the trainer loaded, since the sync pushes bf16 expert tensors.

Async GRPO with Environments runs from `examples/grpo/environmental/gptoss/vllm/` and the ep1 recipes beside it under `sglang/`. Both pinned engines read the interleaved expert pair the gather emits, so either `rollout_backend` takes the weight sync ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

`gptoss-20b-multinode-ep.yaml` sets `use_grouped_gemm: false` because at its EP=16 the 20B has 2 experts per rank, so there are few launches for grouped GEMM to save. Grouped GEMM is the default and is faster in every measured cell through ep8 at batch 4 ([Grouped GEMM](../optimization/grouped-gemm.md#grouped-vs-the-loop-path)).

## Chat template

There are two templates for GPT-OSS under `jinja-templates/gpt-oss/`, selected with `chat_template:`. `gpt-oss-harmony.jinja` is the upstream OpenAI-harmony template from `unsloth/gpt-oss-20b-BF16`, passed to vLLM too, so the training render is byte-identical to the server-side one. Unlike upstream, it guards tool and parameter `description` with `is defined`, so a tool without descriptions does not crash the render (the checkpoint's built-in template renders `param_spec.description` unconditionally and raises without it). It also renders a tool call's string `arguments`, the OpenAI schema rollouts store, verbatim, where the built-in `tojson` double-encodes them. Restoring the upstream file would train on quoted, escaped arguments no harmony parser reads.

For SFT and self-distillation, the examples pin `gpt-oss-multiturn.jinja` with `force_chat_template: true` and `assistant_message_template: <|start|>assistant<|channel|>final<|message|>`. The template renders every assistant turn as an empty `analysis` channel followed by the `final` channel the served model emits, and ends it with `<|return|>`, so completion-only masking trains each assistant turn of a multi-turn row. Under harmony, a plain assistant message renders channel-less as `<|start|>assistant<|message|>…`, and only the final turn ends in `<|return|>`. Earlier turns end in `<|end|>`, which is not an eos id. Under harmony, then, that marker matches no turn and every row is masked. Its channel-less spelling would train only the last assistant turn.

A tool call ends at `<|call|>`, which the checkpoint's `generation_config.json` lists among the stops a served turn halts at, so it is a turn terminator in training as well ([Collators](../data/collators.md#eos-pad-and-the-response-template)). Under `gpt-oss-harmony.jinja` a row ending on a call trains through `<|call|>`, and there is no `<|return|>` after it. With `assistant_message_template: <|start|>assistant` a call turn inside a row also trains through its `<|call|>`, while the `…<|channel|>final<|message|>` marker trains only a final turn ending in `<|return|>`. An earlier answer ends at `<|end|>`, and a span ends before the next turn opens at `<|start|>`, so it trains nothing rather than running on through a user turn to a later call's `<|call|>` ([Collators](../data/collators.md#eos-pad-and-the-response-template)). `gpt-oss-multiturn.jinja` does not render tool calls.

With `<|start|>assistant`, Halo also treats `<|end|>` as a segment closer. The hub template and `gpt-oss-harmony.jinja` both close the last turn's analysis channel with `<|end|>` and open its final channel at the marker, so the analysis is trained with the final answer, as in `<|start|>assistant<|channel|>analysis<|message|>…<|end|><|start|>assistant<|channel|>final<|message|>…<|return|>`. Both templates drop the analysis of earlier turns. `gpt-oss-multiturn.jinja` writes an empty analysis segment before each turn's answer, so under this marker that segment is also trained. The `…<|channel|>final<|message|>` marker used in the shipped recipes opens a single segment per turn, so it finds no closer and still trains the final channel alone ([Collators → EOS, pad, and the response template](../data/collators.md#eos-pad-and-the-response-template)).

For RL the training and serving templates must match, since log-probs are computed on the served prompt. GPT-OSS ships a built-in template, so overriding it needs both `chat_template: jinja-templates/gpt-oss/gpt-oss-harmony.jinja` and `force_chat_template: true`. Pass the same file to vLLM via `VLLM_CHAT_TEMPLATE`.

## Serving for GRPO (vLLM)

Serve from Halo's `halo:vllm-0.32.0` image. The stock `vllm/vllm-openai` image produces garbage GPT-OSS output on B300, with harmony on or off, while Halo's image (`Dockerfile.vllm` plus `docker/vllm/patches/patch_vllm_source.py`) forces vLLM's harmony pipeline off and generates coherently.

With harmony off, there are five settings you need to get right:

- **Text tool parser.** GPT-OSS emits tool calls as plain text (`commentary to=functions.<name> json{...}`), unreadable by the stock `openai` (needs harmony token IDs) and `seed_oss` parsers. Serve with `--enable-auto-tool-choice --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text` (`docker/vllm/plugins/gpt_oss_text_tool_parser.py`).

    The plugin brace-balances the JSON, returns the `final`-channel text as `content` (dropping the CoT), rewrites a name-glued token like `submit_solutionjson` to the longest declared tool name it starts with, and coerces malformed arguments into valid JSON, so a bad call never 400s the next turn.

    Only the first call is extracted, because without `<|call|>` as an eos the model keeps writing `to=functions.*` text and hallucinates its own tool result. A header with no brace-balanced JSON after it is dropped, so the turn scores as a no-tool turn and the policy is pushed toward valid JSON. Non-tool RLVR needs no tool parser.

- **Reasoning budget.** `--reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss` re-registers the stock harmony-only parser for the harmony-disabled path, where it separates the CoT from the answer and lets a request carry `thinking_token_budget`. Without it, every such request 400s. When an analysis channel overruns the budget, it forces the move into the final channel, `<|end|><|start|>assistant<|channel|>final<|message|>`, which the vLLM recipes name as `rollout_reasoning_end_token` so the loss drops those forced tokens ([Objective](../training-methods/async-grpo/objective.md#importance-sampling-correction)).

    The budget applies only inside an analysis channel. It counts from an analysis opening (`analysis<|message|>`, the parser's `reasoning_start_str`) to any channel header (`<|channel|>`, its `reasoning_end_str`), so tool calls, commentary preambles and final answers are never counted or cut. It is per analysis message, and counts up to the three closing tokens (`<|end|><|start|>assistant`) before the next header, so an analysis ending on its own within three tokens of the budget is turned into final.

    vLLM forces the parser's `reasoning_end_str` unless told otherwise, and stops forcing at the first natural end marker, so two image patches make the gpt-oss cut whole. `vllm_reasoning_forced_end_patch` forces the parser's `reasoning_forced_end_str` (the six-token move) instead, and `vllm_thinking_budget_completion_patch` finishes that sequence past the `<|channel|>` it contains, so the model cannot choose the channel and reopen an analysis that would count afresh. The forced cut includes the role tokens, so it decodes byte-identical to the ending the model writes itself and the split finds the answer behind it.

    `docker/vllm/plugins/verify_gptoss_plugins.py` runs Model Runner V2's own budget kernels (on the Triton interpreter) over simulated harmony-disabled streams at build time. It checks that a cut lands right after the budget, that a cut model cannot reopen analysis, that tool calls, preambles and straight-to-final turns are never cut, and that a recycled slot forgets a previous cut. A render or marker drift fails the image build rather than a run.

    The parser keeps the commentary tool call and the `final` answer in `content`. vLLM extracts tool calls from `content` only, so a call left in `reasoning` would be dropped and the turn mis-scored as a giveup.

- **`--return-tokens-as-token-ids`.** It is required whenever `train_on_sampled_tokens` is on, and the compose file passes it ([Rollout Servers](../infrastructure/rollout-servers.md#vllm)).
- **`rollout_stop_tokens: ["<|call|>"]`.** `<|call|>` is not an eos of the tokenizer, so with harmony off a turn only stops at it through a stop list: either the `generation_config.json` the server loads, which lists it in the released checkpoints ([Collators](../data/collators.md#eos-pad-and-the-response-template)), or this knob, which sends it with every request whatever that file holds. Without either, the model keeps generating past its tool call and hallucinates the result for most of the turn. A tool-bearing environment is refused at trainer construction on a checkpoint whose generation config omits it. A server-side `--override-generation-config` eos does not add a stop ([Async GRPO with Environments](../training-methods/async-grpo/episodes.md#tool-calls)).
- **Full padded vocab.** GPT-OSS has 201088 embedding rows but `len(tokenizer)` is 200019, so rows 200019–201087 are unassigned padding. Every harmony special is below that line (`<|return|>` and EOS at 200002, `<|call|>` at 200012, the highest added id at 200018), so a resize to `len(tokenizer)` keeps them all.

    Do not shrink to `tokenizer.vocab_size` (199998), or the checkpoint loses EOS and emits garbage. `scripts/before_training/patch_vocab.py` only grows the embedding, so a patched checkpoint keeps every special and serves like the base. Patching with `--reset_sinks` leaves it sinks-off, which does not serve, as described in the next paragraph.

Sinks stay on at serving, which is the default. With sinks off, the pretrained model degenerates into repetitive garbage with zero tool calls. The trainer freezes the same sinks, so both sides score with them, and what remains between the two bf16 forwards is routing and rounding noise ([Engine reference](../training-methods/async-grpo/objective.md#engine-reference)).

GPT-OSS is served from SGLang for async GRPO with `rollout_backend: sglang`, where SGLang's own built-in detectors replace both vLLM plugins. The compose default `--tool-call-parser auto` resolves gpt-oss off the chat template, and `SGLANG_REASONING_PARSER=gpt-oss` separates the analysis channel (both are registered in 0.5.22). Thinking budgets are rejected at config time for this backend, and the server container needs `NCCL_CUMEM_ENABLE=1` (the compose default). See [Rollout Servers](../infrastructure/rollout-servers.md#sglang) for the flags and constraints.

## Router balancing

GPT-OSS defaults to switch-style aux-loss balancing. `moe_balancing: auto` resolves to `aux_loss`, and that mode turns `output_router_logits` on itself.

The coefficient a run uses is the one in the checkpoint, not the class default. `GptOssConfig` declares `router_aux_loss_coef: 0.001`, but every released `config.json` (`openai/gpt-oss-*` and the `unsloth/*-BF16` mirrors) sets it to 0.9, which is large enough to dominate both the SFT loss and the router gradient.

The shipped SFT examples that stay on `aux_loss` override it back down to `0.001` in `model_init_kwargs`. Do the same on any aux-loss run rather than inheriting 0.9, including DPO and KTO, since their TRL loss scales the term by the model config's coefficient ([Callbacks](../training-methods/callbacks.md#moe-balancing-modes)). A `bias_update` run needs no override, since that mode zeroes the coefficient itself.

The DeepSeek-V3 aux-loss-free bias update is opt-in on the EP path (`moe_balancing: bias_update`). It adopts the hub router's own `router.bias` as the balancing state, re-registering the Parameter as a persistent buffer under the same key. It takes no gradient, is sign-updated each optimizer step by [`BalancingBiasCallback`](../training-methods/callbacks.md#balancingbiascallback), and is exported by every checkpoint.

vLLM and SGLang load `router.bias` and route with it (top-k on bias-inclusive logits, then combine weights from a softmax over the selected values). `_route_with_bias` computes that arithmetic, so both read the trained bias the same way. bf16 near-ties can still pick differently ([Engine reference](../training-methods/async-grpo/objective.md#engine-reference)).

`router_aux_loss_coef` is forced to 0 for the run to avoid double-balancing, and restored in the exported config. The bias is in logit space, where the default γ is small, so size `router_balancing_rate` per [BalancingBiasCallback](../training-methods/callbacks.md#balancingbiascallback).

**Not for on-policy RL.** Online and environmental GRPO must run with `moe_balancing: none`, and `configure_moe_balancing` downgrades a bias update to that. Adoption re-registers `router.bias` as a buffer, and the weight sync only ships buffers the family declares in `engine_loaded_buffers`, so a synced engine would route on the pretrained bias. Bias-update requires the EP layers (`ep_size > 1`, or the default `use_grouped_gemm`) and raises at setup without them.
