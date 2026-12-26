# GPT-OSS

GPT-OSS is a MoE in two sizes, 20B and 120B, with **attention sinks** (per-head learnable scalars) and an interleaved expert layout. The grouped-GEMM and ETP paths de-interleave the experts at load and re-interleave them on save.

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support, and every axis runs on both sizes. As with every MoE, TP goes through Halo's selective-TP path, on attention only ([Tensor Parallelism](../parallelism/tensor-parallelism.md#the-selective-tp-plan)). Under pipeline parallelism, set `moe_balancing` to `bias_update` or `none`, because the split severs `aux_loss`. The two-node recipe is `examples/sft/gptoss/gptoss-20b-multinode-pp2-ep8.yaml` ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

## EP layer

`EPGptOssMoELayer` (`halo/distributed/expert_parallel/families/gpt_oss.py`) replaces `GptOssMLP`.

- Routing is softmax top-k with FP32 weights for DeepEP. The custom router returns `(logits, weights, experts)`.
- Storage is an interleaved `gate_up_proj [E, H, 2M]` (`[g0, u0, g1, u1, …]`) and `down_proj [E, M, H]`, plus the optional expert biases `gate_up_proj_bias [E, 2M]` (interleaved the same way) and `down_proj_bias [E, H]`.
- For compute, **Grouped GEMM** (default on SM90+) reads de-interleaved `gate_proj_gmm` and `up_proj_gmm`, which are stored as separate contiguous tensors at init because torch's grouped GEMM raises on a stride-2 operand. Under ETP it reads the sharded pair ETP stores as `gate_proj` and `up_proj`. The **loop fallback** iterates over the experts and uses `index_add_`.
- The activation is a clamped SwiGLU, `(clamp(up) + 1) * clamp(gate) * sigmoid(alpha * clamp(gate))`. All three paths (grouped GEMM, ETP and the per-expert loop) run the same fused Triton kernel forward and backward with fp32 accumulation, `GluCombine.gptoss` in `halo/kernels/fused_glu.py`, latched once per layer and logged as `glu_combine=gptoss`.

    A fixed kernel runs in place of `torch.compile`, which would recompile on the per-step routed-token count and whose float arguments go stale once shapes are dynamic. The loop path splits the halves out of its interleaved projection output first.

    All three paths read `alpha`/`limit` off `GptOssExperts` and reproduce its one fixed formula, so none needs the activation probe that arms the plain-SwiGLU kernel ([GLM-4](glm4.md#fused-swiglu)). GptOss owns these compute paths and never reaches the base `_glu_combine` seam.

## Packing needs a flash backend

`select_data_collator` refuses `packing: true` on eager, SDPA and flex attention for this family. The
attention mask that GPT-OSS builds comes from kwargs that don't include `position_ids`, so a packed row
is treated as a single dense causal sequence, and the documents within it attend to each other,
silently.

The flash interfaces do receive `position_ids`, so they isolate the documents correctly. When you use
packing, pin `flash_attention_2` (or a later FA). Use padded batches otherwise
([Document isolation](../data/collators.md#document-isolation-under-packing)).

[Tree packing](../optimization/tree-packing.md) (`tree_packing: true`) does work for this family. With
it, rows that share a prefix store the prefix once.

## Attention sinks

GptOss attention adds a learnable scalar, one per head, to the attention logits before the softmax.

**TP sharding.** The forward concatenates the sinks with the logits, which are already sharded locally, so a DTensor would mismatch in dimension on the concat. That is why `shard_sinks_param()` (`halo/distributed/tensor_parallel/parallelize_attention.py`) shards the sinks per rank as plain tensors. The slice is recorded through `register_hand_sliced`, so that `gather_hand_sliced_params()` all-gathers it at save time.

**Sink handling** (`halo/models/attention/gpt_oss_sinks.py`). At load time, each run resolves one `SinksPolicy` from `reset_sinks` and `train_sinks`, and the policy is stamped on the model for the trainer gates. A merge rebuilds the base model from the hub, where the sinks are always live, so a LoRA run also records the policy in `training_provenance.json` and the merge tools re-apply it.

- **Neutralized** (`reset_sinks: true`): under FA2 the sinks are `None`, because its kernel does not accept a sink argument. Everywhere else they are `dtype.min` and frozen, so they do not get any softmax mass and have zero gradient. Every checkpoint writer re-emits the FA2-removed sinks as `dtype.min`.
- **Live, frozen** (`reset_sinks: false`): the pretrained sinks are kept in every softmax, and they have `requires_grad=False`. RL uses this setting, because the trainer scores with the same sinks that the rollout engine serves. It is also the only live policy that an adapter run or weight-sync trainer accepts.

    Live sinks are only accepted with implementations that carry them: FA4, `flex_attention`, `eager`, and FA3 when built with `s_aux` support.

    Using an implementation that drops sinks shifts every log-prob by about −3 nats relative to the served policy (gpt-oss-20b). The resolver refuses such an implementation before loading, and `verify_live_sinks_carried` then checks every model produced by a loader, including those where no resolver picks a backend: a sentence-transformers backbone on a pinned label, and the reward-model scorer, where the sinks in the checkpoint decide.

    Live sinks are refused with Context Parallelism because its kernels never see the sink column.

    On Hopper, no fused kernel carries sinks. `flex_attention` works with EP but runs uncompiled ([Known issues](../optimization/flash-attention.md#known-issues)), and `eager` works on any hardware, but both require the full score matrix in memory, so the row length is limited by memory.

- **Trainable** (`reset_sinks: false` with `train_sinks: true`): for full fine-tuning, and only with FA4 or `eager`. The sinks are live and have gradients. All the other families refuse `train_sinks` at load.

    The kernel's own sink backward is not validated here. Because of this, the loader patches the two `flash_attn.cute` entry points, varlen and dense, with a rescale that trains the sink without it.

    If a sink requires gradients, the patch uses the sink-less kernel with `return_lse=True`, and applies `out * sigmoid(lse - sink)` afterwards. Algebraically it is the same thing as the fused sink, and it gives you `d_sink` from the gate, and complete `dq/dk/dv` through `dout` and the kernel's `dlse` path.

    If the sinks are frozen, or the call is made without grad, it passes through untouched.

    All four gradients are checked in `tests/gpu/kernels/test_fa4_trainable_sink_rescale.py` against an eager reference on both entry points.

    Training the sinks is refused with:

    - `reset_sinks: true`, because the gradient of a dtype-min sink is zero
    - `flex_attention`, because it produces NaN gradients for the sinks in the compiled backward
    - FA3, which does not have a gradient for the sinks
    - adapter runs, because there is no slot for the sinks in the adapter artifact
    - weight-sync RL, because no end-to-end sync of a moving sink has been validated (live sinks that are
      frozen stay equal on both sides)
    - tree packing, because the rescale has not been verified with tree attention

## CP, TP, ETP

- **CP.** The CP kernels drop the sink column, so CP requires `reset_sinks: true`. If you have live sinks, the wrapper raises on the first forward pass, rather than incorrectly normalizing every softmax. The wrapper is `GptOssUlyssesAttention`, which is set in place of `GptOssAttention` (see `halo/distributed/context_parallel/families.py`). It applies RoPE before the all-to-all and uses native GQA.
- **TP.** The DTensor plan only shards the attention. The MoE experts are handled by EP ([the selective-TP plan](../parallelism/tensor-parallelism.md#the-selective-tp-plan)). `embed_tokens` and `lm_head` stay replicated, because sharding them results in a cuBLAS illegal-memory error under EP+TP.
- **ETP.** Each rank stores its slice of the de-interleaved pair as `gate_proj` and `up_proj` (and the biases in the same fashion, with `down_proj_bias` on expert-TP rank 0). Both grouped GEMM and the per-expert loop read this pair, so the storage and checkpoints do not depend on `use_grouped_gemm`. Before the checkpoint is written, the interleaved-GLU layout has to be re-interleaved back into `[g0, u0, g1, u1, …]`.

    See [ETP weight sharding](../parallelism/expert-tensor-parallelism.md#weight-sharding).

## Precision and kernels

- `fp32_non_ep_params: true` is safe, because the router is part of the EP layer (unlike on Gemma 4).
- **Blackwell** chooses FA4 automatically, regardless of the sink policy. GPT-OSS is also not subject to any of the head_dim-256 demotions, since it runs at head_dim 64 ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)).
- **SFT alternatives.** With the sinks reset, you can also do SFT end-to-end with `flash_attention_2` (`sinks = None`) or with `sdpa` (where the `dtype.min` column contributes `exp(dtype.min)=0`). Neither requires any JIT, but they can't be used for RL ([why](#attention-sinks)). See [Flash Attention](../optimization/flash-attention.md#model-specific-handling) for which kernel carries a sink, and how the resolver reads it.
- **Sink-free trainer, live engine.** On-policy RL is refused by `reject_unsyncable_model` if you use `reset_sinks: true` under FA2, which removes the sinks Parameter. The sync sends the trainer's named parameters to the engine, so the engine would keep serving the pretrained sinks and the trainer would run without them. This would make the run off-policy the whole time, but it wouldn't error at sync time.
- **Hopper FA2** uses the build from the image. Its split-K kernels are stubbed, and none of the forwards Halo runs invoke them ([Docker → Building](../infrastructure/docker.md#building)).
- **Variable-length RL** (async GRPO) runs FA4 through a per-row dense forward ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)).

## Configs

The reference for running GPT-OSS 20B on multiple nodes is `examples/sft/gptoss/gptoss-20b-multinode-ep.yaml`, which is also the infra-agnostic EP example. `gptoss-120b-multinode-ep.yaml` is the same for 120B.

`flash_attention_4` is only available in the Blackwell image, and the DPO, SMPO, reward, classification and offline GRPO configs all pin it. Their scripts also use FA4 on Blackwell if you don't set the label. On other hardware, the default when the label is not set is SDPA ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)), so on Hopper pass `--attn_implementation=flash_attention_3`. The self-distillation and embedding configs do not set the label, and their scripts use FA4 on Blackwell and FA3 on Hopper.

At EP8 the activations fit to 32k tokens per rank, using 159 GiB ([Throughput Benchmarks](../optimization/throughput-benchmarks.md#maximizing-throughput-with-sequence-length-and-batch)). For that reason the DPO, SMPO, reward, classification, offline GRPO, self-distillation and 20B multi-node SFT configs all train without gradient checkpointing. The 120B multi-node config keeps it, since it is intended for 80 GB parts.

Keep `reset_sinks` the same across the stages of a multi-stage fine-tune, because a continuation run keeps the sink policy of the export it starts from.

The SFT recipes use the releases as OpenAI publishes them, `openai/gpt-oss-20b` and `openai/gpt-oss-120b`. The experts are stored in MXFP4, as `gate_up_proj_blocks` / `_scales` and `down_proj_blocks` / `_scales`. The lazy EP and PP loaders decode them to bf16 as they read them, using transformers' `convert_moe_packed_tensors`. Each rank only decodes its own experts, and it does this one at a time. The BF16 mirrors `unsloth/gpt-oss-{20b,120b}-BF16` still load, but they are about three times the download.

Every save of the full model is a plain bf16 model, because the loaded config drops `quantization_config`. You can use stock `from_pretrained` to load it back, but only once it is whole. A gathered save is whole as is. A sharded save is whole once you run `merge_ep_shards.py` on it. A pipeline-parallel save on per-node storage is whole once you merge the directories of all nodes with `merge_pp_stages.py`. If you save an adapter, the output only contains the adapter weights.

On a GPU host where `kernels` imports, as is the case in the Halo images, transformers would keep the experts in MXFP4. So for any checkpoint that declares MXFP4, `from_pretrained_verified` passes `Mxfp4Config(dequantize=True)` to `from_pretrained`. That applies to all whole-model loads, so anywhere you use tensor or context parallelism without an EP group, ep1, or EP with `ep_lazy_loading: false`.

Every rank then has to stage the whole decoded model. Loading gpt-oss-20b at EP8 on 8× H200 takes about 855 s this way, and 5 s with lazy loading. The worst rank uses 50.5 GB of host memory at the peak, and 6.44 GB with lazy loading. These are two runs each, with a warm page cache.

Recipes that load a frozen reference or teacher model together with the policy, so preference, distillation or KL-regularized, keep the BF16 mirror.

MXFP4 is still supported by vLLM for serving, but not with weight sync. The expert loader for MXFP4 has no branch for a bf16 expert tensor, so if you tried a weight sync, it would drop all of the expert weights, and only apply the biases. The [startup preflight](../infrastructure/rollout-servers.md#startup-preflight) refuses a quantized server for a bf16 run.

For on-policy RL, you have to serve a BF16 checkpoint, whatever checkpoint the trainer loaded, because the weight sync pushes bf16 expert tensors.

Async GRPO with Environments runs from `examples/grpo/environmental/gptoss/vllm/` and the ep1 recipes next to it in `sglang/`. Both pinned engines can read the interleaved expert pair that the gather emits, so you can use either `rollout_backend` with the weight sync ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

The 20B at EP=16 has 2 experts per rank, so there are only a few launches for grouped GEMM to save. For that reason, `gptoss-20b-multinode-ep.yaml` sets `use_grouped_gemm: false`. In every measured cell through ep8 at batch 4, grouped GEMM is faster, and it is the default ([Grouped GEMM](../optimization/grouped-gemm.md#grouped-vs-the-loop-path)).

## Chat template

There are two templates for GPT-OSS under `jinja-templates/gpt-oss/`, which you select with `chat_template:`.

`gpt-oss-harmony.jinja` is the upstream OpenAI-harmony template from `unsloth/gpt-oss-20b-BF16`. vLLM gets the same file, so the training render is byte-identical to the server-side render. It differs from upstream in the tool rendering. It adds `is defined` guards to the tool and parameter `description`, so a tool without descriptions does not crash the render. The template built into the checkpoint renders `param_spec.description` unconditionally, which raises if it's not present.

A tool call's `arguments` are a string in the OpenAI schema that rollouts store, and this template renders that string verbatim. The built-in template uses `tojson`, which double-encodes it. If you restored the upstream file, the model would be trained on quoted and escaped arguments, which no harmony parser reads.

For SFT and self-distillation, the examples pin `gpt-oss-multiturn.jinja` with `force_chat_template: true` and `assistant_message_template: <|start|>assistant<|channel|>final<|message|>`. With this template, completion-only masking trains each assistant turn in a multi-turn row. The template renders each turn as an empty `analysis` channel followed by the `final` channel that the served model emits, and ends the turn with `<|return|>`.

Under harmony, this marker matches no turn, and every row is masked, because a plain assistant message is rendered channel-less as `<|start|>assistant<|message|>…`. The marker's channel-less spelling would train only the last assistant turn, because only that turn ends with `<|return|>` there. Earlier turns end with `<|end|>`, which is not an eos id.

`<|call|>` ends a tool call, and it is listed in the checkpoint's `generation_config.json` as a stop token for a served turn, so it is a turn terminator for training as well ([Collators](../data/collators.md#eos-pad-and-the-response-template)). Under `gpt-oss-harmony.jinja`, a row that ends on a tool call is trained up to and including `<|call|>`. There is no `<|return|>` after it.

With `assistant_message_template: <|start|>assistant`, a tool call turn in the middle of a row is also trained up to and including its `<|call|>`. The `…<|channel|>final<|message|>` marker only trains a final turn that ends with `<|return|>`. An earlier answer ends with `<|end|>`. A span ends before the next turn starts at `<|start|>`, so this answer trains nothing, and the span does not run on through a user turn to a later call's `<|call|>` ([Collators](../data/collators.md#eos-pad-and-the-response-template)).

`gpt-oss-multiturn.jinja` does not render tool calls.

If you use `<|start|>assistant`, Halo also treats `<|end|>` as a segment closer. You then get the analysis trained together with the final answer, as in `<|start|>assistant<|channel|>analysis<|message|>…<|end|><|start|>assistant<|channel|>final<|message|>…<|return|>`. The reason is that both the hub template and `gpt-oss-harmony.jinja` close the last turn's analysis channel with `<|end|>` and open its final channel at the marker. The analysis of earlier turns is dropped by both templates. `gpt-oss-multiturn.jinja` writes an empty analysis segment before each turn's answer, so under this marker that segment is trained too.

The `…<|channel|>final<|message|>` marker used in the shipped recipes opens a single segment per turn. There is no closer to find, so it still trains the final channel alone ([Collators → EOS, pad, and the response template](../data/collators.md#eos-pad-and-the-response-template)).

For RL you need the template used in training to match the template used for serving, because the log-probs are computed on the prompt that is served.

GPT-OSS has a built-in template, so if you want to use a different template you need to set both `chat_template: jinja-templates/gpt-oss/gpt-oss-harmony.jinja` and `force_chat_template: true`. You then also need to pass the same template file to vLLM via `VLLM_CHAT_TEMPLATE`.

## Serving for GRPO (vLLM)

The stock `vllm/vllm-openai` image produces garbage on B300 for GPT-OSS, both with and without harmony. Serve from Halo's `halo:vllm-0.32.0` image. It is built from `Dockerfile.vllm` plus `docker/vllm/patches/patch_vllm_source.py`, which force vLLM's harmony pipeline off, and the model then generates coherently.

There are five settings to get right when harmony is off:

- **Text tool parser.** GPT-OSS writes its tool calls as plain text, like `commentary to=functions.<name> json{...}`. The stock `openai` and `seed_oss` parsers can't read that (`openai` needs harmony token IDs). Serve with `--enable-auto-tool-choice --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text` (`docker/vllm/plugins/gpt_oss_text_tool_parser.py`).

    The plugin brace-balances the JSON, extracts the `final` channel's text as `content` (dropping the CoT), and rewrites a name-glued token, like `submit_solutionjson`, to the longest declared tool name that is a prefix of it. It also coerces malformed arguments into valid JSON, so a bad tool call never causes a 400 error on the next turn.

    Only the first tool call is extracted, because without `<|call|>` as an eos the model continues to write `to=functions.*` text and hallucinates its own tool result. If there is a header with no brace-balanced JSON after it, the header is dropped and the turn scores as a no-tool turn. That pushes the policy toward valid JSON.

    No tool parser is needed for non-tool RLVR.

- **Reasoning budget.** Every request that has a `thinking_token_budget` set 400s unless you add `--reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss`. This re-registers the stock parser, which only works for harmony, for the path where harmony is disabled. There the parser separates the CoT from the answer and lets a request carry the budget. If an analysis channel overruns its budget, the parser forces the move into the final channel, `<|end|><|start|>assistant<|channel|>final<|message|>`. The vLLM recipes name this sequence as `rollout_reasoning_end_token`, so the loss drops those forced tokens ([Objective](../training-methods/async-grpo/objective.md#importance-sampling-correction)).

    The budget is only enforced inside an analysis channel. It counts from the opening of an analysis (`analysis<|message|>`, the parser's `reasoning_start_str`) to any channel header (`<|channel|>`, its `reasoning_end_str`), so tool calls, commentary preambles and final answers are never counted toward the budget, and never cut off. Every analysis message has its own budget, which counts up to the three closing tokens (`<|end|><|start|>assistant`) before the next header. An analysis that ends on its own within three tokens of the budget is therefore turned into final.

    Two image patches are needed for the gpt-oss cut to be whole, because vLLM forces the parser's `reasoning_end_str` unless told otherwise, and stops forcing at the first natural end marker. `vllm_reasoning_forced_end_patch` forces the parser's `reasoning_forced_end_str` (the six-token move) instead. `vllm_thinking_budget_completion_patch` finishes this sequence past the `<|channel|>` it contains, so that the model is unable to choose the channel and reopen an analysis that would count from scratch.

    The forced cut includes the role tokens, so it decodes to the same bytes as the ending that the model writes itself, and the split finds the answer after it.

    `docker/vllm/plugins/verify_gptoss_plugins.py` is run when the image is being built. If the render or the markers drift, the build fails instead of a run. It runs the same budget kernels that Model Runner V2 uses (on the Triton interpreter) on simulated harmony-disabled streams. It checks that a cut happens immediately after the budget is reached, that a model that was cut cannot start a new analysis, that tool calls, preambles and straight-to-final turns are never cut, and that a slot that is recycled does not remember that it was cut before.

    The parser keeps the commentary tool call and the `final` answer in `content`. vLLM only parses tool calls out of `content`, so if the tool call were left in `reasoning`, it would be dropped and the turn would be mis-scored as a giveup.

- **`--return-tokens-as-token-ids`.** It is required whenever `train_on_sampled_tokens` is on, and the compose file passes it ([Rollout Servers](../infrastructure/rollout-servers.md#vllm)).
- **`rollout_stop_tokens: ["<|call|>"]`.** `<|call|>` is not an eos in the tokenizer, so with harmony off, the only way a turn stops at it is through a stop list: either the `generation_config.json` that the server loads, which lists it in the released checkpoints ([Collators](../data/collators.md#eos-pad-and-the-response-template)), or this knob, which sends it with every request no matter what that file says. Without either of these, the model keeps generating past its tool call and hallucinates the result for most of the turn. If you have a tool-bearing environment, a checkpoint whose generation config doesn't list that token is refused at trainer construction. Setting a server-side `--override-generation-config` eos doesn't add a stop ([Async GRPO with Environments](../training-methods/async-grpo/episodes.md#tool-calls)).
- **Full padded vocab.** GPT-OSS has 201088 embedding rows, but `len(tokenizer)` is 200019. The rows from 200019 to 201087 are unassigned padding. All of the harmony special tokens are below that line (`<|return|>` and EOS are at 200002, `<|call|>` is at 200012, and the highest added id is 200018), so if you resize to `len(tokenizer)` you keep them all.

    Do not shrink the checkpoint to `tokenizer.vocab_size` (199998), or it loses EOS and emits garbage. `scripts/before_training/patch_vocab.py` only grows the embedding, so a checkpoint patched with it keeps all of the special tokens and serves the same way as the base model. If you patch the model with `--reset_sinks`, it is sinks-off, and that does not serve, as described in the next paragraph.

The sinks need to stay on while the model is being served, which is the default. If you disable them, the pretrained model degenerates into repetitive garbage and does not make any tool calls. The trainer freezes the same sinks, so both sides score with them. All that remains between the two bf16 forwards is routing and rounding noise (see [Engine reference](../training-methods/async-grpo/objective.md#engine-reference)).

In async GRPO you can also serve GPT-OSS from SGLang with `rollout_backend: sglang`. The detectors built into SGLang then replace the two vLLM plugins. The server container needs `NCCL_CUMEM_ENABLE=1`, which is the compose default. The compose default `--tool-call-parser auto` recognizes gpt-oss from the chat template, and `SGLANG_REASONING_PARSER=gpt-oss` splits off the analysis channel. Both of these are registered in 0.5.22. Thinking budgets are rejected at config time for this backend. See [Rollout Servers](../infrastructure/rollout-servers.md#sglang) for the flags and constraints.

## Router balancing

With `moe_balancing: auto` you get `aux_loss`, because GPT-OSS defaults to the switch-style aux loss for router balancing. That mode switches on `output_router_logits` by itself.

`GptOssConfig` declares `router_aux_loss_coef: 0.001`, but the coefficient that a run uses is the one in the checkpoint, not the class default. Every released `config.json` (`openai/gpt-oss-*` and the `unsloth/*-BF16` mirrors) sets it to 0.9, which is large enough to dominate both the SFT loss and the router gradient.

You should not inherit 0.9 on any aux-loss run. The shipped SFT examples that stay on `aux_loss` override it back down to `0.001` in `model_init_kwargs`. Do the same for DPO and KTO, because the TRL loss for those two scales the term by the coefficient in the model config ([Callbacks](../training-methods/callbacks.md#moe-balancing-modes)). You don't need to do this on a `bias_update` run, because that mode zeroes the coefficient itself.

The DeepSeek-V3 aux-loss-free bias update is not enabled by default on the EP path. You can turn it on with `moe_balancing: bias_update`.

In that case Halo uses the hub router's own `router.bias` as the balancing state. It re-registers the Parameter as a persistent buffer under the same key, and that buffer takes no gradient. Each optimizer step [`BalancingBiasCallback`](../training-methods/callbacks.md#balancingbiascallback) applies a sign update to it, and every checkpoint exports it.

vLLM and SGLang load `router.bias` and route with it. They use top-k on the bias-inclusive logits, and then compute the combine weights from a softmax over the selected values. `_route_with_bias` computes this arithmetic, so both use the trained bias in the same way. bf16 near-ties can still pick differently ([Engine reference](../training-methods/async-grpo/objective.md#engine-reference)).

To avoid double-balancing, `router_aux_loss_coef` is set to 0 for the duration of the run, and it is restored in the exported config. The bias is in logit space, where the default γ is small. See [BalancingBiasCallback](../training-methods/callbacks.md#balancingbiascallback) for how to size `router_balancing_rate`.

**Not for on-policy RL.** Adoption re-registers `router.bias` as a buffer, and the weight sync only ships buffers that the family declares in `engine_loaded_buffers`. A synced engine would therefore route on the pretrained bias. Online and environmental GRPO must be run with `moe_balancing: none`, and `configure_moe_balancing` downgrades a bias update to that. A bias update also requires the EP layers (`ep_size > 1`, or the default `use_grouped_gemm`), and raises at setup without them.
