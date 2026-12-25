# Gemma 4 MoE

`Gemma4ForConditionalGeneration` is Google's MoE with the router outside the EP-wrapped module, plus KV-shared layers and `attention_k_eq_v` patterns. EP and ETP (pure at `ep_size=1`, or with EP) are supported; TP / CP wrappers are not implemented because of the attention quirks described below.

Per-axis support: [Compatibility matrix](README.md#compatibility-matrix).

## EP layer

`EPGemma4MoELayer` (`halo/distributed/expert_parallel/families/gemma4.py`) replaces `Gemma4TextExperts`.

- The router is a sibling of the experts, not a child: `Gemma4TextRouter` lives in `Gemma4TextDecoderLayer` next to them. The wrapper only replaces the experts; the router stays FSDP-managed.
- Routing input: pre-normalized weights from the sibling router (per-expert-scaled, not raw logits).
- Activation: tanh-GeGLU (fused gate_up), run through the fused Triton kernel (`halo/kernels/fused_glu.py`) when the activation is the genuine `gelu_pytorch_tanh`; logged as `glu_combine=gelu_tanh`.
- Norms: `Gemma4RMSNorm` (scaled and weightless) runs torch's fused `F.rms_norm`, which normalizes and multiplies the weight in fp32 and casts once, in Gemma's own order. The Liger spec takes the norm role from upstream with `rms_norm_kernel="native"` and `rms_norm_casting_mode="gemma"`.
- Liger: every decoder layer keeps a dense `Gemma4TextMLP` beside its experts, which the EP layer never touches. Halo's delegating spec fuses it (`geglu`, probing the activation the same way) so it stays fused under EP, and takes the norms as above; upstream's `gemma4_text` applier serves the fused loss.

    The fused loss is forced off for `Gemma4ForConditionalGeneration` checkpoints, whose own head runs ([Liger Kernels](../optimization/liger-kernels.md#fused-loss-under-a-multimodal-wrapper)).

- Storage: `gate_up_proj [E, H, 2M]`, `down_proj [E, M, H]` (matmul convention; the HF checkpoint is `[E, 2M, H]` / `[E, H, M]`, transposed on load). Compute via Grouped GEMM.

### Precision flags

Gemma 4's router sitting outside the EP layer changes how the precision flags behave:

- `fp32_router` is a no-op, because it controls the EP layer's internal router and Gemma 4's lives outside it. The shipped configs leave it unset.
- `fp32_experts: true` upcasts the precision-sensitive expert weights; the SFT recipe and the full-weight ep4 RL recipe set it.
- `fp32_non_ep_params: true` is **refused at model load** under EP, off `config.json` and before the process groups (`reject_unsupported_model` in `halo/model_loading/parallel/load_rules.py`, driven by the family spec's `supports_fp32_non_ep_params`). Train Gemma 4 experts-distributed in plain bf16.

    Gemma 4's norms re-emit activations at weight dtype, so the upcast feeds fp32 tokens into DeepEP's 2-byte transport. Without the gate it surfaces as a raw C++ assert at the first dispatch, after the whole multi-GPU load. See [Precision control](../parallelism/expert-parallelism.md#precision-control).

Gemma 4's softmax router has no native aux-loss term (no `router_aux_loss_coef` field, no aux term in the loss) and the EP layer has no bias-update path, so no load balancing is available. `auto` resolves to `none` with a warning; set `moe_balancing: none` explicitly to state that deliberately. An explicit `aux_loss` finds no coefficient, stays off, and stamps the config so `MoEMetricsCallback` declines to wire itself.

Under `none` nothing is stamped, but `output_router_logits: true` in `model_init_kwargs` cannot bring the `moe/*` load metrics back either: no Gemma 4 config level declares that field, so `apply_config_overrides` rejects the override at load. See [Gemma 4 has no balancing path](../training-methods/callbacks.md#gemma-4-has-no-balancing-path).

The router's top-k field is spelled `top_k_experts` (not `num_experts_per_tok`) and lives on the text sub-config, along with `num_experts`. Halo's shared detection reads both, so `moe/*` metrics and the S-MFU sparsity factor use the real top-k.

## Why TP and CP aren't supported

Gemma 4 attention uses two patterns that need bespoke wrappers:

- The trailing `num_kv_shared_layers` decoder layers (KV-shared layers) reuse an earlier layer's K/V. Naive TP would clone the cache; a CP wrapper would have to track the shared-from layer's sequence slice.
- With `attention_k_eq_v` set, the K projection is reused as V (one linear), which the standard colwise Q/K/V plan cannot shard.

No Gemma 4 attention class appears in `TP_SHARDABLE_ATTENTION_CLASSES` (`halo/distributed/tensor_parallel/parallelize_attention.py`) or in the CP wrapper registry (`halo/distributed/context_parallel/families.py`), so neither mode patches Gemma 4 attention.

Pipeline parallelism refuses Gemma 4 (`GEMMA4_PP`): the per-layer embeddings are sliced by enumerate position, which a sliced layer list re-bases, and the KV-shared layers read an earlier layer's K/V through a forward-threaded dict a stage boundary breaks ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

ETP only shards the expert FFN weights (gate/up/down), leaving attention untouched and the sibling `Gemma4TextRouter` FSDP-managed and replicated across ETP ranks. `apply_ep_layers` hooks that router's input, so every expert-TP partner routes on the group's first rank's copy ([Expert Tensor Parallelism → Forward path](../parallelism/expert-tensor-parallelism.md#forward-path)). Gemma 4 runs no fla kernel ahead of its router, so that agreement costs it a share of each step and guards no autotuned split. The fused-GLU `gate_up_proj` is split into separate `gate_proj`/`up_proj` shards at init so each rank holds matching gate/up positions on the intermediate dim. See [Expert Tensor Parallelism](../parallelism/expert-tensor-parallelism.md).

## Buffer fixes

`finalize_loaded_model()` (`halo/model_loading/finalization.py`), run by every load path, restores two buffers that meta-device init drops. A `_NON_PERSISTENT_FIXERS` fixer (`halo/model_loading/buffer_repair.py`) restores `embed_scale`, the `sqrt(hidden_dim)` scaled-word-embedding factor, from the `scalar_embed_scale` the embedding keeps beside it. The `_ROTARY_FIXERS` chain recomputes the per-layer-type RoPE `inv_freq` buffers, `full_attention_inv_freq` and `sliding_attention_inv_freq`, in FP32.

## Export

An exported `config.json` states the full-attention layers' geometry as transformers 5.26's
`per_layer_config` rather than the hub's flat `global_head_dim` / `num_global_key_value_heads`; both
pinned engines read it ([Exported `config.json`](../reference/checkpoints.md#exported-configjson)).

Both pinned engines read the fused expert pair the gather emits, so RL weight sync runs on either
`rollout_backend`. On SGLang it needs this repo's image: the router folds `scale` into its norm once
behind a latch, so a synced router weight would never reach routing, and `Dockerfile.sglang` patches
that (`docker/sglang/patches/`). Gemma 4 has no routing replay on either engine
([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

## Audio rows

Gemma 4 12B has no audio tower: its `audio_config` builds `embed_audio`, which projects raw waveform frames straight into the language model. Raw VLM SFT and distillation accept its bare audio parts beside an `audios` column of mono 16-bit PCM WAV clips at 16 kHz. Its `audio_seq_length=750` and `audio_ms_per_token=40` bound each clip to 480,000 samples (30 seconds); a longer clip is refused before training starts. The processor's audio tokens and the `<|audio>` / `<audio|>` markers around them do not train ([Dataset formats](../data/dataset-formats.md#sft-vlm)).

A model with `audio_config=None` refuses audio rows even if its processor ships a feature extractor. So do the dense E2B and E4B checkpoints: their processor takes audio, but their `audio_config` builds a conformer audio tower that the clips would pass through before `embed_audio`, and the audio row path covers only 12B's projection. Train them on image and text rows. Mixed audio and text ranks reduce `embed_audio` as mixed image ranks reduce a vision tower ([Data Parallelism → Shard groups](../parallelism/data-parallelism.md#shard-groups)).

## Configs

Gemma-4 26B-A4B (30 EP layers, `Gemma4ForConditionalGeneration`) trains text-only under EP=8 at 32,768 max length. Example: `examples/sft/gemma4/gemma4-26b-a4b-ultrachat-ep.yaml`. The multimodal class loads either way, but a text-only dataset takes the **text** data path, which is what makes `packing` legal here ([SFT — VLMs](../training-methods/sft.md#vision-language-models)).

`text_only_model` is refused for `gemma4`: transformers' CausalLM mapping names `Gemma4ForConditionalGeneration` itself, so no text-only sibling exists to drop the vision tower into (`resolve_auto_model_class`).

The dense E2B and E4B checkpoints carry an audio tower beside the vision tower. Its class takes eager attention alone, so it builds on eager while the rest of the model takes the run's attention ([Flash Attention → Model-specific handling](../optimization/flash-attention.md#model-specific-handling)). The tower runs only on `input_features`, so text rows leave it idle, and audio rows are refused ([Audio rows](#audio-rows)).

The DPO and SMPO configs (`examples/preference/gemma4/`, EP=8 at 4,096 tokens) keep gradient checkpointing and reserved 47 and 62 GiB per GPU over three steps at a full-length chosen/rejected pair; without it they reserved 98 and 111 GiB. The reward config (`examples/reward/gemma4/`) trains without it, reserved 96 GiB and so needs B200/B300; on 80 GB parts pass `--gradient_checkpointing=true`. The 32k SFT config keeps it.

Online GRPO: `examples/grpo/online/gemma4/online-grpo-gemma4-26b-a4b-dapo-math.yaml`. Async GRPO with Environments: `examples/grpo/environmental/gemma4/vllm/` plus the `sglang/` ep1 siblings; both async sets need `use_chunked_grpo_logprobs` for the 262k vocabulary, and the chunked sweep applies the head's `final_logit_softcapping` ([Memory and Throughput](../training-methods/async-grpo/performance.md#chunked-log-probs)). Either `rollout_backend` takes the weight sync ([Export](#export)).

Gemma 4's bf16 log-probs carry several nats of noise at low-probability tokens on every bf16 path, the engines and the trainer alike, while fp32 agrees to 0.001. That noise enters the importance ratios, so the engine startup probe compares only the positions the model scores confidently ([Engine reference](../training-methods/async-grpo/objective.md#engine-reference)). Router logits sit near 0.02 to 0.06, so top-k margins are thin and exact ties common. vLLM keeps fp32 router logits where the trainer and SGLang round to bf16, so routing differs on about half of the (layer, token) pairs of fixed text (48.9%, stock bf16 against fp32). The family has no routing replay, and forcing routing alone would not close the gap: on CPU kernels against fp32 it moves 0.68 nats to 0.62, attention at fp32 to 0.59, and both to 0.21.

Attention LoRA (the `-lora-` recipes) adapts the language model alone. The vision tower's
projections carry the same `q_proj`…`o_proj` names but are `Gemma4ClippableLinear`, a wrapper holding
its weight in a child `nn.Linear` that PEFT cannot decompose, so they are excluded from injection with
a warning naming the count ([PEFT](../optimization/peft.md#targets-peft-cannot-adapt)); the vision
MLP spells `gate_proj`/`up_proj`/`down_proj` the same way, so those names collect exclusions there too
(under EP the expert peel takes them first). `all-linear` resolves to the inner `nn.Linear` and adapts
the tower too.

Gemma 4's full-attention layers run at `global_head_dim=512`, which every FlashAttention kernel and cuDNN SDPA reject (FA2 caps at 256; FA4's SM100 kernel overflows tensor memory).

`load_distributed_model` redirects any FlashAttention impl to SDPA for Gemma 4, then `patch_sdpa_for_wide_heads()` forces the mem-efficient SDPA kernel, the only backend handling this head dim, with manual KV repeat (`use_gqa_in_sdpa → False`). That avoids the math kernel's `[B, heads, S, S]` score matrix, which OOMs at seq 32k. Set `attn_implementation: sdpa` to skip the warning.

On CUDA the model is then built with the attention implementation `sdpa_flex_sliding`, which the frozen reference and teacher loader picks too; how it works is in [Flash Attention](../optimization/flash-attention.md#sliding-window-and-wide-head-layers-on-sdpa). On Gemma 4 26B-A4B (one B300, `tests/gpu/profiling/benchmark_gemma4_attention.py`, fwd+bwd per layer, Blackwell image):

- Sliding layers (head_dim 256, window 1,024) run compiled FlexAttention: 0.55 / 1.91 / 7.86 ms at 2,048 / 8,192 / 32,768 tokens, against 4.65 / 61.8 / 941 ms for mem-efficient SDPA with its dense mask.
- Global layers (head_dim 512) run matmul attention while the layer's saved scores fit the 2 GiB budget (16 heads at 4,096 tokens per row): 1.86 / 6.73 ms at 2,048 / 4,096 tokens against 6.53 / 19.7 ms for mem-efficient SDPA. Past it, a packed row's global layers run mem-efficient attention over each document's own tiles, and any other row runs mem-efficient SDPA. FlexAttention only fits shared memory at head_dim 512 with its smallest tiles, and those are slower than SDPA.
- The vision tower (bidirectional) keeps SDPA. `HALO_FLEX_SLIDING=0` keeps plain SDPA for every layer.

End to end, Gemma 4 26B-A4B full SFT at EP2 on 2× B300 without gradient checkpointing runs 14,980 cluster tok/s at 2,048 tokens and 16,204 at 16,384 in the [framework comparison](../optimization/throughput-benchmarks.md#full-parameter-sft-framework-comparison). Plain SDPA, measured in a separate run set, runs 11,152 and 4,124 (1.34× and 3.93× across the two sets), at 237.6 against 225.0 GiB peak at 16,384.

The KV-repeat override is not what makes the global layers legal, since transformers' SDPA path (`use_gqa_in_sdpa`) disables GQA above head_dim 256 itself. It stays because the patch pins mem-efficient as the *only* enabled backend process-wide, where native `enable_gqa` for the 256-dim sliding layers is unverified; the manual repeat is the one measured path. See [Flash Attention](../optimization/flash-attention.md#model-specific-handling).

Gemma 4 never reaches a varlen kernel, so `select_data_collator` rejects `padding_free` for it. The gate is the resolved `_attn_implementation`, and only `flash_attention_2/_3/_4` qualify. `packing: true` (what the example config uses) still isolates documents through per-document `position_ids`, at the cost of a dense mask over the flattened batch (side up to `per_device_train_batch_size * max_length`) instead of `cu_seqlens` ([Collators](../data/collators.md)).

## Training chat template

With thinking off, the hub's default, the generation prompt of the 26B-A4B and 31B opens every reply with a closed
thought channel: `<|turn>model\n<|channel>thought\n<channel|>`. The released 26B-A4B writes that channel itself after a
bare `<|turn>model\n`, on 24 of 24 UltraChat prompts at probability 1.0. Their hub template writes it in the generation
prompt only, so a turn it renders for training follows a prefix the model never answers after. On one B300, the
26B-A4B in bf16 scores 24 UltraChat reference answers (up to 384 tokens) at 7.73 nats a token after the bare turn,
against 1.91 after the channel.

The E2B and E4B hub templates write no channel in the generation prompt, so a turn they render for training already
starts with it. Those checkpoints keep their stock template: `gemma4-chat.jinja` would add a channel they never write.

The SFT, DPO, SMPO, self-distillation and offline GRPO recipes, all on the 26B-A4B, pin
`jinja-templates/gemma4/gemma4-chat.jinja` with `force_chat_template: true`. With thinking on it is the hub template
byte for byte, but for two tool-row forms ([Tool-call rows](#tool-call-rows)). With thinking off, every model turn
that carries no reasoning opens with the closed channel, since each was sampled after it. That includes past turns,
where the hub writes none: one render of a multi-turn row trains its earlier turns too, and the checkpoint exports this
template, so a server on it writes history as training did. A turn that a tool reply continues gets no channel, as the
generation prompt after a reply writes none.

SFT and preference runs pass no `enable_thinking`, so the template's default decides. Under `gemma4-chat.jinja` a turn
carrying reasoning renders it with thinking off, a form no generation prompt opens. Rows carrying reasoning train under
`gemma4-reasoning-effort.jinja`, which thinks by default and renders text only.

A run rendering training rows through a template whose reply does not start with its generation prompt warns once
([Dataset Formats → Chat templates](../data/dataset-formats.md#chat-templates)), and the 26B-A4B and 31B hub template
is one. `tests/cpu/data/test_gemma4_chat_template.py` holds both shipped templates to their generation prompts on every
row shape, and `gemma4-chat.jinja` to the hub render apart from the closed channels and the open turn.

## Tool-call rows

Gemma 4's `generation_config.json` lists `<|tool_response>` beside `<eos>` and `<turn|>`, so a served turn
stops right after a call, and training ends a call's span there: a row ending on a call trains
`<|tool_call>…<tool_call|><|tool_response>` with no `<eos>` after it. Both the hub template and
`gemma4-reasoning-effort.jinja` write the tool's reply inside the same model turn and the answer after it
with no new `<|turn>model`, so the span restarts after `<tool_response|>`: a tool round trains the call and
its stop, then the answer and `<turn|>`, never the reply
([Collators](../data/collators.md#eos-pad-and-the-response-template)).

Text a turn writes beside its calls renders after their replies. Where nothing follows the replies, the hub template
then closes the model turn with `<turn|>` and writes its generation prompt with no new `<|turn>model\n`, so a server's
prompt after such a turn opens no turn and is no prefix of the turn trained after it. Both shipped templates leave
that turn open, as the turn after the replies continues it. `gemma4-chat.jinja` still closes a Gemma-native turn
holding its own `tool_responses` and an answer.

With thinking on, the generation prompt after a tool reply opens the thought channel, `<|channel>thought\n`, while the
hub template renders a turn there that carries no reasoning with no channel. Both shipped templates open the last
assistant turn of a render after a tool reply, followed by nothing or by its calls' replies alone, with
`<|channel>thought\n<channel|>` where it carries no reasoning, so a training row whose last assistant turn has none
starts with the prompt a server sends. The same turn in history renders no channel, as the hub's, so a served prompt
holds no empty block; an earlier turn of a row trained whole follows that history form. A preference or offline GRPO
prompt that ends in such a turn renders it in that history form too, under the
`turns_follow` variable the split sets on the prompt's render
([Dataset Formats → Preference](../data/dataset-formats.md#preference-dposmpo)), so its completions train after the
prompt a server sends.

TRL renders KTO's rows and the image rows of DPO and KTO with no such variable. KTO's text rows render a prompt
ending in such a turn with a generation prompt after it, and both templates render the turn as history there too.
TRL's image collators render that prompt with `continue_final_message` instead, which no template can tell from a
training row ending on the turn, and cut the texts where they part. With thinking on, an unreasoned call after a tool
reply, at the end of the prompt or at the start of the completions, puts that cut inside its `<|tool_call>`: both
halves of the token then tokenize as plain text, and a call that ended the prompt trains in each completion. Nothing
warns.

## RL chat template

The async GRPO recipes pin `jinja-templates/gemma4/gemma4-reasoning-effort.jinja` with `force_chat_template: true`,
and the servers run the same file (`VLLM_CHAT_TEMPLATE` / `SGLANG_CHAT_TEMPLATE` in the compose files). It
is the 26B-A4B and 31B hub template reduced to text-only tool use, with the media placeholders and the Gemma-native
`tool_responses` branch dropped and an assistant turn rendering whatever reasoning it carries. It adds a
system-turn line stating the episode's `reasoning_effort`, which the hub template has no variable for
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)).

- Thinking is on unless `enable_thinking` is `false`. The hub defaults it off; the vLLM server sets it from
  `reasoning_effort` where the request does not, and the trainer's renders set it only to turn it off, so this
  default keeps the two prompts identical.
- `false` renders the hub's thinking-off form: no `<|think|>` marker, a model turn opened with an empty, closed
  `<|channel>thought\n<channel|>`, nothing after a tool response, and no system turn with nothing to say
  ([Thinking off](../training-methods/async-grpo/reasoning.md#thinking-off)). Every past model turn opens with that
  channel too, as in `gemma4-chat.jinja` ([Training chat template](#training-chat-template)), where the hub writes it
  in the generation prompt only.
- With thinking on, a turn carrying no reasoning renders no thought channel, as in the hub template, so a history
  without carried reasoning holds no empty block and `preserve_thinking` changes nothing. The last turn of a render
  after a tool response is the exception ([Tool-call rows](#tool-call-rows)).

`tests/cpu/config/test_gemma4_effort_template.py` holds each switch value to the hub render, the closed channels and
the open turn after a call with text aside.
