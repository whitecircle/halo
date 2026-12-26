# Gemma 4 MoE

`Gemma4ForConditionalGeneration` is Google's MoE with the router outside the EP-wrapped module, as well as KV-shared layers and `attention_k_eq_v` patterns. EP and ETP (either pure at `ep_size=1` or with EP) are supported, but TP and CP wrappers are not implemented because of the attention quirks described below.

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support.

## EP layer

`EPGemma4MoELayer` (`halo/distributed/expert_parallel/families/gemma4.py`) replaces `Gemma4TextExperts`.

- The router is a sibling of the experts. In `Gemma4TextDecoderLayer`, the router is a `Gemma4TextRouter`, sitting next to the experts. The EP wrapper only replaces the experts, so the router stays FSDP-managed.
- The routing input is the pre-normalized weights of the sibling router, scaled per expert, not raw logits.
- The activation is tanh-GeGLU on the fused gate_up. It uses the fused Triton kernel, which is in `halo/kernels/fused_glu.py`. That kernel only runs when the activation is the genuine `gelu_pytorch_tanh`, in which case the log says `glu_combine=gelu_tanh`.
- `Gemma4RMSNorm`, both scaled and weightless, uses torch's fused `F.rms_norm` kernel, which normalizes and multiplies the weight in fp32, then casts once. It does this in Gemma's own order. The Liger spec takes the norm role from upstream with `rms_norm_kernel="native"` and `rms_norm_casting_mode="gemma"`.
- Every decoder layer also has a dense `Gemma4TextMLP` next to the experts. It is not touched by the EP layer. Halo's delegating Liger spec fuses it (`geglu`, probing the activation in the same way), so it stays fused under EP, and takes the norms as described above. The fused loss uses upstream's `gemma4_text` applier.

    The fused loss is forced off for `Gemma4ForConditionalGeneration` checkpoints, which use their own head ([Liger Kernels](../optimization/liger-kernels.md#fused-loss-under-a-multimodal-wrapper)).

- Weights are stored in matmul convention as `gate_up_proj [E, H, 2M]` and `down_proj [E, M, H]`. They are transposed when loading from the HF checkpoint, which stores them as `[E, 2M, H]` and `[E, H, M]`. The computation is done with Grouped GEMM.

### Precision flags

Because the router of Gemma 4 is not part of the EP layer, the precision flags are handled differently here:

- `fp32_router` only affects the router that is part of the EP layer. Gemma 4 does not use it, so the flag has no effect. The shipped configs do not set it.
- The SFT and the full-weight ep4 RL recipes set `fp32_experts: true`, which upcasts the expert weights that are sensitive to precision.
- Under EP, you cannot set `fp32_non_ep_params: true`. It is refused at model load, based on `config.json` and before the process groups are created. The check is done by `reject_unsupported_model` in `halo/model_loading/parallel/load_rules.py`, which uses `supports_fp32_non_ep_params` from the family spec. If you are using distributed experts, train Gemma 4 in plain bf16.

    Without this check, you'd get a raw C++ assert at the first dispatch, after the whole multi-GPU load. Gemma 4's norms re-emit activations in the same dtype as the weights, so the upcast would feed fp32 tokens into DeepEP, which has a 2-byte transport. See [Precision control](../parallelism/expert-parallelism.md#precision-control).

Gemma 4 has no load balancing. Its softmax router has no native aux-loss term (there is no `router_aux_loss_coef` field in its config and no aux term in its loss), and its EP layer has no bias-update path.

`auto` resolves to `none` and emits a warning. Set `moe_balancing: none` if you want to make that choice explicitly.

An explicit `aux_loss` stays off too. There is no coefficient for it to read, and it also stamps the config so that `MoEMetricsCallback` does not wire itself.

When the resolved mode is `none`, nothing is stamped. But you still can't use `output_router_logits: true` in `model_init_kwargs` to get the `moe/*` load metrics back. No Gemma 4 config level declares that field, so `apply_config_overrides` rejects the override at load. See [Gemma 4 has no balancing path](../training-methods/callbacks.md#gemma-4-has-no-balancing-path).

The router's top-k field is called `top_k_experts`, not `num_experts_per_tok`. It lives on the text sub-config, next to `num_experts`. Halo's shared detection reads both of these, so the `moe/*` metrics and the sparsity factor in S-MFU use the real top-k.

## Why TP and CP aren't supported

Gemma 4 has two attention patterns that need custom wrappers:

- The last `num_kv_shared_layers` decoder layers (the KV-shared layers) reuse the K and V of an earlier layer. Naively sharding these layers with TP would result in cloning the cache, and a CP wrapper would need to track the sequence slice of the layer that they share from.
- When `attention_k_eq_v` is set, the K projection is reused as V (one linear layer), which the standard colwise plan for Q/K/V cannot shard.

None of the attention classes from Gemma 4 are in the CP wrapper registry (`halo/distributed/context_parallel/families.py`) or in `TP_SHARDABLE_ATTENTION_CLASSES` (`halo/distributed/tensor_parallel/parallelize_attention.py`), so neither CP nor TP patches them.

PP also refuses Gemma 4 (`GEMMA4_PP`). The KV-shared layers read K/V from an earlier layer, out of a dict that is passed through the forward, so a stage boundary would break this. The per-layer embeddings are also sliced by position in an enumerate, and a sliced list of layers would re-base those positions ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

ETP can be applied, but it only shards the expert FFN weights (gate, up and down). At init, it splits the fused-GLU `gate_up_proj` into separate `gate_proj` and `up_proj` shards, so that each rank has the same positions for gate and up along the intermediate dimension ([Expert Tensor Parallelism](../parallelism/expert-tensor-parallelism.md)). Attention is not touched.

The sibling `Gemma4TextRouter` stays FSDP-managed and is replicated across ETP ranks. `apply_ep_layers` hooks the router's input, so all expert-TP partners route on the copy of the first rank in the group ([Expert Tensor Parallelism → Forward path](../parallelism/expert-tensor-parallelism.md#forward-path)). This agreement comes at a cost to every step, even though there is no autotuned split to guard against, since Gemma 4 does not run a fla kernel before its router.

## Buffer fixes

Meta-device init drops two buffers, and `finalize_loaded_model()` (`halo/model_loading/finalization.py`) restores them on every load path.

The first is `embed_scale`, the `sqrt(hidden_dim)` scaled-word-embedding factor. A `_NON_PERSISTENT_FIXERS` fixer (`halo/model_loading/buffer_repair.py`) restores it from the `scalar_embed_scale` that the embedding keeps alongside it. The second is the per-layer-type RoPE `inv_freq`, which the `_ROTARY_FIXERS` chain recomputes in FP32 as `full_attention_inv_freq` and `sliding_attention_inv_freq`.

## Export

The exported `config.json` is what both pinned engines read, and it describes the geometry of the
full-attention layers using `per_layer_config` in the style of transformers 5.26, not the flat
`global_head_dim` and `num_global_key_value_heads` that are on the hub
([Exported `config.json`](../reference/checkpoints.md#exported-configjson)).

RL weight sync works with either `rollout_backend`, since both pinned engines read the fused expert
pair that the gather emits. For SGLang, you need to use this repo's image. SGLang's router folds
`scale` into its norm once, behind a latch, so a synced router weight would never reach routing
without the patch that `Dockerfile.sglang` applies (`docker/sglang/patches/`). Neither engine has
routing replay for Gemma 4
([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

## Audio rows

Gemma 4 12B doesn't have an audio tower. It does have an `audio_config`, which sets up `embed_audio`, the module that projects raw waveform frames directly into the language model. Raw VLM SFT and distillation accept its bare audio parts alongside an `audios` column of mono 16-bit PCM WAV clips at 16 kHz. Its `audio_seq_length=750` and `audio_ms_per_token=40` mean that each clip can't exceed 480,000 samples, or 30 seconds. A longer clip is refused before training starts. The processor's audio tokens and the `<|audio>` and `<audio|>` markers around them aren't trained ([Dataset formats](../data/dataset-formats.md#sft-vlm)).

A model with `audio_config=None` refuses audio rows. This is true even if its processor ships a feature extractor. The dense E2B and E4B checkpoints refuse them too. Their processor does accept audio, but their `audio_config` builds a conformer audio tower that the clips would go through before reaching `embed_audio`, and the audio row path only covers Gemma 4 12B's projection. Train these models on image and text rows. You can mix audio and text ranks in the same run, and `embed_audio` is then reduced in the same way that a vision tower is with mixed image ranks ([Data Parallelism → Shard groups](../parallelism/data-parallelism.md#shard-groups)).

## Configs

`examples/sft/gemma4/gemma4-26b-a4b-ultrachat-ep.yaml` trains Gemma-4 26B-A4B (30 EP layers, `Gemma4ForConditionalGeneration`) text-only with EP=8 at 32,768 max length. The multimodal class is loaded either way, but with a text-only dataset you get the text data path, which makes `packing` legal ([SFT — VLMs](../training-methods/sft.md#vision-language-models)).

For `gemma4` you can't use `text_only_model`. It is refused, because transformers' CausalLM mapping names `Gemma4ForConditionalGeneration` itself, so there is no text-only sibling to load without the vision tower (`resolve_auto_model_class`).

The dense E2B and E4B checkpoints also have an audio tower, in addition to the vision tower. The audio tower only supports eager attention, so it is built with eager attention while the rest of the model uses the run's attention ([Flash Attention → Model-specific handling](../optimization/flash-attention.md#model-specific-handling)). It only runs on `input_features`, so text rows don't touch it, and audio rows are refused ([Audio rows](#audio-rows)).

The DPO and SMPO configs in `examples/preference/gemma4/` run with gradient checkpointing on, at EP=8 and 4,096 tokens. Over three steps with a full-length chosen and rejected pair they reserved 47 and 62 GiB per GPU, respectively, compared to 98 and 111 GiB without gradient checkpointing. The reward config in `examples/reward/gemma4/` trains without gradient checkpointing and reserved 96 GiB, so it requires a B200 or B300. To run on 80 GB parts, pass `--gradient_checkpointing=true`. The 32k SFT config also uses gradient checkpointing.

For online GRPO, use `examples/grpo/online/gemma4/online-grpo-gemma4-26b-a4b-dapo-math.yaml`. For async GRPO with Environments, use the configs in `examples/grpo/environmental/gemma4/vllm/` and their `sglang/` ep1 siblings. Both sets of async configs need `use_chunked_grpo_logprobs` because of the 262k vocabulary, and the chunked sweep applies the head's `final_logit_softcapping` ([Memory and Throughput](../training-methods/async-grpo/performance.md#chunked-log-probs)). Either `rollout_backend` is fine for the weight sync ([Export](#export)).

All of the bf16 paths (engines and trainer) have log-probs on Gemma 4 that are noisy by several nats at low-probability tokens, while fp32 agrees to 0.001.

Since this noise enters the importance ratios, the startup probe of the engine only compares the positions where the model is confident ([Engine reference](../training-methods/async-grpo/objective.md#engine-reference)). Exact ties are common, and top-k margins are thin, since the router logits are in the 0.02 to 0.06 range.

vLLM keeps router logits in fp32, while the trainer and SGLang round them to bf16. On fixed text, this causes routing to change on about half of the (layer, token) pairs (48.9% for stock bf16 against fp32).

Forcing routing alone would not close the gap, and the family does not have routing replay. On CPU kernels against fp32, the gap goes from 0.68 nats to 0.62 with routing forced, to 0.59 with attention in fp32, and to 0.21 with both.

Only the language model is adapted by attention LoRA (the `-lora-` recipes). In the vision tower the same `q_proj`…`o_proj` names belong to `Gemma4ClippableLinear`, a wrapper that holds its weight in a child `nn.Linear` and that PEFT cannot decompose. These projections are excluded from injection with a warning that names the count ([PEFT](../optimization/peft.md#targets-peft-cannot-adapt)). The `gate_proj`/`up_proj`/`down_proj` names collect exclusions there too, because the vision MLP uses them as well (under EP, the expert peel takes them first). `all-linear` does adapt the vision tower, since it resolves to the inner `nn.Linear`.

FlashAttention and cuDNN SDPA are not an option for Gemma 4's full-attention layers, which run at `global_head_dim=512`. Every one of those kernels rejects it (FA2 caps at 256, and FA4's SM100 kernel overflows tensor memory).

When you load Gemma 4 with `load_distributed_model`, any FlashAttention implementation is redirected to SDPA, and then `patch_sdpa_for_wide_heads()` is called. The latter forces the mem-efficient SDPA kernel, the only one that handles this head dim, with manual KV repeat (`use_gqa_in_sdpa → False`). This avoids the math kernel, which allocates a `[B, heads, S, S]` score matrix and OOMs at 32k tokens. You can set `attn_implementation: sdpa` to skip the warning.

On CUDA, the model is then built with `sdpa_flex_sliding`, which is also the attention implementation used by the frozen reference and teacher loader ([Flash Attention](../optimization/flash-attention.md#sliding-window-and-wide-head-layers-on-sdpa) explains how it works). The numbers below are for Gemma 4 26B-A4B on a single B300 using the Blackwell image, per layer, forward plus backward (`tests/gpu/profiling/benchmark_gemma4_attention.py`):

- Compiled FlexAttention is used for the sliding layers (head_dim 256, window 1,024). At 2,048, 8,192 and 32,768 tokens it takes 0.55, 1.91 and 7.86 ms, compared to 4.65, 61.8 and 941 ms for mem-efficient SDPA with its dense mask.
- Matmul attention is used for the global layers (head_dim 512) when the saved scores for the layer fit in the 2 GiB budget (16 heads at 4,096 tokens per row). It takes 1.86 and 6.73 ms at 2,048 and 4,096 tokens, compared to 6.53 and 19.7 ms for mem-efficient SDPA. For packed rows that go beyond the budget, the global layers use mem-efficient attention on each document's own tiles. Any other row beyond it uses mem-efficient SDPA. At head_dim 512, FlexAttention only fits in shared memory with its smallest tiles, and SDPA is faster than those.
- The vision tower (bidirectional) keeps SDPA. `HALO_FLEX_SLIDING=0` keeps plain SDPA for every layer.

In the [framework comparison](../optimization/throughput-benchmarks.md#full-parameter-sft-framework-comparison), Gemma 4 26B-A4B full SFT at EP2 on 2× B300, without gradient checkpointing, reaches 14,980 cluster tok/s end to end at 2,048 tokens and 16,204 at 16,384. That is 1.34× and 3.93× as fast as plain SDPA, which reached 11,152 and 4,124 in a separate run set. At 16,384 tokens the peak is 225.0 GiB, against 237.6 with plain SDPA.

The SDPA path in transformers (`use_gqa_in_sdpa`) turns off GQA above head_dim 256 on its own, so the global layers would be legal without the KV-repeat override. The override is kept because the patch pins mem-efficient as the only enabled backend process-wide, and native `enable_gqa` on the 256-dim sliding layers has not been verified there. Only the manual repeat has been measured ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)).

Gemma 4 never reaches a varlen kernel, so `select_data_collator` rejects `padding_free` for it. The check is on the resolved `_attn_implementation`, and only `flash_attention_2/_3/_4` pass.

With `packing: true`, as in the example config, documents are still isolated by their per-document `position_ids`. But instead of `cu_seqlens`, a dense mask is built over the flattened batch, with a side of up to `per_device_train_batch_size * max_length` ([Collators](../data/collators.md)).

## Training chat template

When thinking is off, which is the hub default, the chat template of the 26B-A4B and 31B opens every reply
with a closed thought channel in the generation prompt: `<|turn>model\n<|channel>thought\n<channel|>`. The
released 26B-A4B itself writes this channel after a bare `<|turn>model\n`, on 24 of 24 UltraChat prompts, at
probability 1.0. The hub template only writes the channel in the generation prompt, though, so a turn that it
renders for training follows a prefix that the model never answers after.

In bf16 on one B300, the 26B-A4B scores 24 UltraChat reference answers (up to 384 tokens) at 7.73 nats a token
when they follow the bare turn, versus 1.91 when they follow the channel.

The E2B and E4B checkpoints keep their stock template. Its generation prompt has no channel, so a turn it
renders for training already starts with that prompt, and `gemma4-chat.jinja` would add a channel that these
models never write.

Every SFT, DPO, SMPO, self-distillation and offline GRPO recipe uses the 26B-A4B and pins
`jinja-templates/gemma4/gemma4-chat.jinja` with `force_chat_template: true`. With thinking on, it is
byte-for-byte the same as the hub template, except for two tool-row forms ([Tool-call rows](#tool-call-rows)).
With thinking off, it writes the closed channel at the start of every model turn that has no reasoning,
because each of those turns was sampled after one. Past turns get it too, where the hub template writes no
channel, and a single render of a multi-turn row trains its earlier turns as well. A turn that a tool reply
continues gets no channel, because the generation prompt after a tool reply writes none.

A server on the exported checkpoint writes history the same way training did, because the checkpoint exports
this template.

For SFT and preference training, Halo does not pass `enable_thinking` to the template, so the default in the
template decides. If you use the `gemma4-chat.jinja` template, a turn that contains reasoning is rendered with
thinking off, which is a form that no generation prompt opens.

If you are training on rows that contain reasoning, use the `gemma4-reasoning-effort.jinja` template. It
thinks by default, and renders text only.

Halo warns you once if you are training on rows that are rendered through a template whose reply does not
start with its generation prompt
([Dataset Formats → Chat templates](../data/dataset-formats.md#chat-templates)). The 26B-A4B and 31B hub
template is such a template.

`tests/cpu/data/test_gemma4_chat_template.py` tests both shipped templates against their generation prompts on
every row shape, and `gemma4-chat.jinja` against the hub render, except for the closed channels and the open
turn.

## Tool-call rows

A served turn stops right after a tool call, because Gemma 4's `generation_config.json` lists
`<|tool_response>` along with `<eos>` and `<turn|>`. For training, the span of a tool call is ended in the
same place. A row that ends on a tool call therefore trains `<|tool_call>…<tool_call|><|tool_response>`,
with no `<eos>` after it.

The span starts again after `<tool_response|>`, because both the hub template and
`gemma4-reasoning-effort.jinja` put the tool's response in the same model turn as the call, with the answer
after it and no new `<|turn>model` in between. A tool round therefore trains the call and its stop, then
the answer and `<turn|>`, and never the tool's response
([Collators](../data/collators.md#eos-pad-and-the-response-template)).

Text that a turn writes beside its calls is rendered after their replies. If nothing follows the replies, the hub
template then closes the model turn with `<turn|>` and writes its generation prompt with no new `<|turn>model\n`. A
server's prompt after such a turn therefore opens no turn and is not a prefix of the turn trained after it. Both
shipped templates leave that turn open, because the turn after the replies continues it. `gemma4-chat.jinja` still
closes a Gemma-native turn that holds its own `tool_responses` and an answer.

With thinking on, the generation prompt after a tool reply opens the thought channel, `<|channel>thought\n`.
The hub template does not write a channel for a turn in this position that carries no reasoning. Both shipped
templates do, writing `<|channel>thought\n<channel|>`, when the turn is the last assistant turn of the render
and nothing but the replies to its calls follows it. A training row whose last assistant turn has no reasoning
therefore starts with the prompt that a server sends.

In history, the same turn is rendered with no channel, the way the hub template does it, so a prompt sent to a
server contains no empty block. An earlier turn of a row trained whole is rendered in this way too. So is such
a turn at the end of a preference or offline GRPO prompt, under the `turns_follow` variable, which the split
sets when it renders the prompt
([Dataset Formats → Preference](../data/dataset-formats.md#preference-dposmpo)). That way the completions of
that prompt are trained after the prompt a server sends.

TRL renders KTO's rows and the image rows of DPO and KTO without this variable. KTO's text rows render a prompt ending
in such a turn with a generation prompt after it, and both templates render the turn as history in that case too.
TRL's image collators render that prompt with `continue_final_message` instead, which no template can tell from a
training row that ends on the turn. The collators cut the texts where they diverge. With thinking on, an unreasoned
call after a tool reply, at the end of the prompt or at the start of the completions, puts that cut inside its
`<|tool_call>`. Both halves of the token are then tokenized as plain text, and a call that ended the prompt is trained
in each completion, with no warning.

## RL chat template

The async GRPO recipes pin `jinja-templates/gemma4/gemma4-reasoning-effort.jinja` with
`force_chat_template: true`, and the servers run the same file, through `VLLM_CHAT_TEMPLATE` or
`SGLANG_CHAT_TEMPLATE` in the compose files.

It is the 26B-A4B and 31B hub template, trimmed down to text-only tool use. It has no media placeholders and
no Gemma-native `tool_responses` branch, and an assistant turn renders whatever reasoning it carries. The
system turn also gets an extra line that states the episode's `reasoning_effort`, which the hub template has
no variable for ([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)).

- Thinking is on unless you set `enable_thinking` to `false`, while the hub defaults it to off. The vLLM
  server sets it based on `reasoning_effort` when the request doesn't, and the trainer's renders only set it
  to turn it off. With this default, the two prompts are identical.
- When `enable_thinking` is `false`, the template renders as the hub does with thinking off. There is no
  `<|think|>` marker, the model turn opens with an empty, closed `<|channel>thought\n<channel|>`, there is
  nothing after a tool response, and there is no system turn that would be empty
  ([Thinking off](../training-methods/async-grpo/reasoning.md#thinking-off)). Every past model turn opens with
  that channel too, as in `gemma4-chat.jinja` ([Training chat template](#training-chat-template)), where the
  hub only writes it in the generation prompt.
- With thinking on, a turn that carries no reasoning renders no thought channel, like in the hub template. A
  history without carried reasoning therefore has no empty block, and `preserve_thinking` changes nothing. The
  exception is the last turn of a render after a tool response ([Tool-call rows](#tool-call-rows)).

`tests/cpu/config/test_gemma4_effort_template.py` checks each switch value against the hub render, apart from the
closed channels and the open turn after a call with text.
