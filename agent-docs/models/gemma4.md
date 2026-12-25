# Gemma 4 MoE

`Gemma4ForConditionalGeneration` is Google's MoE with the router outside the EP-wrapped module, as well as KV-shared layers and `attention_k_eq_v` patterns. EP and ETP (either pure at `ep_size=1` or with EP) are supported, but TP and CP wrappers are not implemented because of the attention quirks described below.

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support.

## EP layer

`EPGemma4MoELayer` (`halo/distributed/expert_parallel/families/gemma4.py`) replaces `Gemma4TextExperts`.

- The router is a sibling of the experts: `Gemma4TextRouter` lives in `Gemma4TextDecoderLayer` next to them. The wrapper only replaces the experts, so the router stays FSDP-managed.
- The routing input is the sibling router's pre-normalized weights, scaled per expert, not raw logits.
- The activation is tanh-GeGLU on the fused gate_up. It runs through the fused Triton kernel (`halo/kernels/fused_glu.py`) when it is the genuine `gelu_pytorch_tanh`, logged as `glu_combine=gelu_tanh`.
- `Gemma4RMSNorm` (scaled and weightless) runs torch's fused `F.rms_norm`, which normalizes and multiplies the weight in fp32 and casts once, in Gemma's own order. The Liger spec takes the norm role from upstream with `rms_norm_kernel="native"` and `rms_norm_casting_mode="gemma"`.
- Every decoder layer also has a dense `Gemma4TextMLP` beside its experts, which the EP layer never touches. Halo's delegating Liger spec fuses it (`geglu`, probing the activation the same way) so it stays fused under EP, and takes the norms as described above. The fused loss uses upstream's `gemma4_text` applier.

    The fused loss is forced off for `Gemma4ForConditionalGeneration` checkpoints, which use their own head ([Liger Kernels](../optimization/liger-kernels.md#fused-loss-under-a-multimodal-wrapper)).

- The weights are stored as `gate_up_proj [E, H, 2M]` and `down_proj [E, M, H]` in matmul convention. The HF checkpoint stores them as `[E, 2M, H]` and `[E, H, M]`, which are transposed on load. Compute runs on Grouped GEMM.

### Precision flags

The precision flags work differently for Gemma 4 because its router lives outside the EP layer:

- `fp32_router` has no effect here, because it controls the EP layer's internal router, which Gemma 4 does not use. The shipped configs leave it unset.
- `fp32_experts: true` upcasts the precision-sensitive expert weights. The SFT recipe and the full-weight ep4 RL recipe set it.
- `fp32_non_ep_params: true` is refused at model load under EP, based on `config.json` and before the process groups are created (`reject_unsupported_model` in `halo/model_loading/parallel/load_rules.py`, driven by the family spec's `supports_fp32_non_ep_params`). Train Gemma 4 with distributed experts in plain bf16.

    Gemma 4's norms re-emit activations at weight dtype, so the upcast feeds fp32 tokens into DeepEP's 2-byte transport. Without the gate, you get a raw C++ assert at the first dispatch, after the whole multi-GPU load (see [Precision control](../parallelism/expert-parallelism.md#precision-control)).

Gemma 4 has no load balancing: its softmax router has no native aux-loss term (no `router_aux_loss_coef` field and no aux term in the loss) and its EP layer has no bias-update path. `auto` resolves to `none` with a warning. Set `moe_balancing: none` to make the choice explicit. An explicit `aux_loss` also stays off, because it finds no coefficient, and stamps the config so `MoEMetricsCallback` does not wire itself.

Under `none` nothing is stamped, and `output_router_logits: true` in `model_init_kwargs` cannot bring the `moe/*` load metrics back either, since no Gemma 4 config level declares that field and `apply_config_overrides` rejects the override at load. See [Gemma 4 has no balancing path](../training-methods/callbacks.md#gemma-4-has-no-balancing-path).

The router's top-k field is spelled `top_k_experts` (not `num_experts_per_tok`) and lives on the text sub-config, along with `num_experts`. Halo's shared detection reads both, so `moe/*` metrics and the S-MFU sparsity factor use the real top-k.

## Why TP and CP aren't supported

Gemma 4 attention uses two patterns that need bespoke wrappers:

- The trailing `num_kv_shared_layers` decoder layers (KV-shared layers) reuse an earlier layer's K/V. Naive TP would clone the cache, and a CP wrapper would have to track the shared-from layer's sequence slice.
- With `attention_k_eq_v` set, the K projection is reused as V (one linear), which the standard colwise Q/K/V plan cannot shard.

No Gemma 4 attention class appears in `TP_SHARDABLE_ATTENTION_CLASSES` (`halo/distributed/tensor_parallel/parallelize_attention.py`) or in the CP wrapper registry (`halo/distributed/context_parallel/families.py`), so neither mode patches Gemma 4 attention.

Pipeline parallelism refuses Gemma 4 (`GEMMA4_PP`). The per-layer embeddings are sliced by enumerate position, which a sliced layer list would re-base, and the KV-shared layers read an earlier layer's K/V from a dict passed through the forward, which a stage boundary would break ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

ETP shards only the expert FFN weights (gate, up and down). Attention is untouched, and the sibling `Gemma4TextRouter` stays FSDP-managed and replicated across ETP ranks. `apply_ep_layers` hooks that router's input, so every expert-TP partner routes on the group's first rank's copy ([Expert Tensor Parallelism → Forward path](../parallelism/expert-tensor-parallelism.md#forward-path)). Gemma 4 runs no fla kernel ahead of its router, so there is no autotuned split to guard against, but this agreement still costs a share of each step. The fused-GLU `gate_up_proj` is split into separate `gate_proj` and `up_proj` shards at init, so each rank holds matching gate and up positions on the intermediate dim ([Expert Tensor Parallelism](../parallelism/expert-tensor-parallelism.md)).

## Buffer fixes

Every load path runs `finalize_loaded_model()` (`halo/model_loading/finalization.py`), which restores two buffers that meta-device init drops. A `_NON_PERSISTENT_FIXERS` fixer (`halo/model_loading/buffer_repair.py`) restores `embed_scale`, the `sqrt(hidden_dim)` scaled-word-embedding factor, from the `scalar_embed_scale` the embedding keeps beside it. The `_ROTARY_FIXERS` chain recomputes the per-layer-type RoPE `inv_freq` buffers, `full_attention_inv_freq` and `sliding_attention_inv_freq`, in FP32.

## Export

An exported `config.json` states the full-attention layers' geometry as transformers 5.26's
`per_layer_config`, not the hub's flat `global_head_dim` and `num_global_key_value_heads`, and both
pinned engines read it ([Exported `config.json`](../reference/checkpoints.md#exported-configjson)).

Both pinned engines read the fused expert pair the gather emits, so RL weight sync works with either
`rollout_backend`. On SGLang it requires this repo's image, because SGLang's router folds `scale` into
its norm once behind a latch, so a synced router weight would never reach routing. `Dockerfile.sglang`
patches this (`docker/sglang/patches/`). Gemma 4 has no routing replay on either engine
([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

## Audio rows

Gemma 4 12B has no audio tower. Its `audio_config` builds `embed_audio`, which projects raw waveform frames straight into the language model. Raw VLM SFT and distillation accept its bare audio parts alongside an `audios` column of mono 16-bit PCM WAV clips at 16 kHz. Its `audio_seq_length=750` and `audio_ms_per_token=40` bound each clip to 480,000 samples (30 seconds), and a longer clip is refused before training starts. The processor's audio tokens and the `<|audio>` / `<audio|>` markers around them are not trained ([Dataset formats](../data/dataset-formats.md#sft-vlm)).

A model with `audio_config=None` refuses audio rows even if its processor ships a feature extractor, and so do the dense E2B and E4B checkpoints. Their processor accepts audio, but their `audio_config` builds a conformer audio tower that the clips would go through before `embed_audio`, and the audio row path only covers 12B's projection. Train them on image and text rows. Mixed audio and text ranks reduce `embed_audio` the same way mixed image ranks reduce a vision tower ([Data Parallelism → Shard groups](../parallelism/data-parallelism.md#shard-groups)).

## Configs

`examples/sft/gemma4/gemma4-26b-a4b-ultrachat-ep.yaml` trains Gemma-4 26B-A4B (30 EP layers, `Gemma4ForConditionalGeneration`) text-only under EP=8 at 32,768 max length. The multimodal class loads either way, but a text-only dataset takes the text data path, so `packing` is legal here ([SFT — VLMs](../training-methods/sft.md#vision-language-models)).

`text_only_model` is refused for `gemma4` because transformers' CausalLM mapping names `Gemma4ForConditionalGeneration` itself, so there is no text-only sibling to load without the vision tower (`resolve_auto_model_class`).

The dense E2B and E4B checkpoints carry an audio tower alongside the vision tower. The audio tower only supports eager attention, so it is built with eager attention while the rest of the model uses the run's attention ([Flash Attention → Model-specific handling](../optimization/flash-attention.md#model-specific-handling)). It only runs on `input_features`, so text rows leave it idle, and audio rows are refused ([Audio rows](#audio-rows)).

The DPO and SMPO configs (`examples/preference/gemma4/`, EP=8 at 4,096 tokens) keep gradient checkpointing on. Over three steps at a full-length chosen/rejected pair they reserved 47 and 62 GiB per GPU, against 98 and 111 GiB without it. The reward config (`examples/reward/gemma4/`) trains without it and reserved 96 GiB, so it needs a B200 or B300. On 80 GB parts, pass `--gradient_checkpointing=true`. The 32k SFT config also keeps it on.

For online GRPO, use `examples/grpo/online/gemma4/online-grpo-gemma4-26b-a4b-dapo-math.yaml`. For async GRPO with Environments, use `examples/grpo/environmental/gemma4/vllm/` and its `sglang/` ep1 siblings. Both async sets need `use_chunked_grpo_logprobs` because of the 262k vocabulary, and the chunked sweep applies the head's `final_logit_softcapping` ([Memory and Throughput](../training-methods/async-grpo/performance.md#chunked-log-probs)). Either `rollout_backend` works for the weight sync ([Export](#export)).

Gemma 4's bf16 log-probs are noisy by several nats at low-probability tokens, on every bf16 path, engines and trainer alike, while fp32 agrees to 0.001. This noise enters the importance ratios, so the engine startup probe only compares the positions the model scores confidently ([Engine reference](../training-methods/async-grpo/objective.md#engine-reference)). Router logits sit near 0.02 to 0.06, so top-k margins are thin and exact ties are common.

vLLM keeps the router logits in fp32, while the trainer and SGLang round them to bf16. This changes routing on about half of the (layer, token) pairs of fixed text (48.9%, stock bf16 against fp32). The family has no routing replay, and forcing routing alone would not close the gap. On CPU kernels against fp32, forced routing takes 0.68 nats to 0.62, attention at fp32 takes it to 0.59, and both together take it to 0.21.

Attention LoRA (the `-lora-` recipes) adapts the language model only. The vision tower's projections
use the same `q_proj`…`o_proj` names, but they are `Gemma4ClippableLinear`, a wrapper that holds its
weight in a child `nn.Linear` that PEFT cannot decompose. They are excluded from injection with a
warning that names the count ([PEFT](../optimization/peft.md#targets-peft-cannot-adapt)). The vision
MLP also uses the `gate_proj`/`up_proj`/`down_proj` names, so those names collect exclusions there too
(under EP, the expert peel takes them first). `all-linear` resolves to the inner `nn.Linear` and
adapts the tower as well.

Gemma 4's full-attention layers run at `global_head_dim=512`, which every FlashAttention kernel and cuDNN SDPA reject (FA2 caps at 256; FA4's SM100 kernel overflows tensor memory).

`load_distributed_model` redirects any FlashAttention implementation to SDPA for Gemma 4, and `patch_sdpa_for_wide_heads()` then forces the mem-efficient SDPA kernel, the only one that handles this head dim, with manual KV repeat (`use_gqa_in_sdpa → False`). This avoids the math kernel's `[B, heads, S, S]` score matrix, which OOMs at 32k tokens. Set `attn_implementation: sdpa` to skip the warning.

On CUDA, the model is then built with the attention implementation `sdpa_flex_sliding`, which the frozen reference and teacher loader also uses (see [Flash Attention](../optimization/flash-attention.md#sliding-window-and-wide-head-layers-on-sdpa) for how this works). The timings below are per layer, forward plus backward, for Gemma 4 26B-A4B on one B300 with the Blackwell image (`tests/gpu/profiling/benchmark_gemma4_attention.py`):

- Sliding layers (head_dim 256, window 1,024) run compiled FlexAttention. They take 0.55, 1.91 and 7.86 ms at 2,048, 8,192 and 32,768 tokens, against 4.65, 61.8 and 941 ms for mem-efficient SDPA with its dense mask.
- Global layers (head_dim 512) use matmul attention when the layer's saved scores fit the 2 GiB budget (16 heads at 4,096 tokens per row). At 2,048 and 4,096 tokens they take 1.86 and 6.73 ms, against 6.53 and 19.7 ms for mem-efficient SDPA. Past the budget, a packed row's global layers use mem-efficient attention over each document's own tiles, and any other row uses mem-efficient SDPA. FlexAttention only fits shared memory at head_dim 512 with its smallest tiles, and those are slower than SDPA.
- The vision tower (bidirectional) keeps SDPA. `HALO_FLEX_SLIDING=0` keeps plain SDPA for every layer.

Gemma 4 26B-A4B full SFT at EP2 on 2× B300 without gradient checkpointing reaches 14,980 cluster tok/s at 2,048 tokens and 16,204 at 16,384 end to end in the [framework comparison](../optimization/throughput-benchmarks.md#full-parameter-sft-framework-comparison). Plain SDPA, measured in a separate run set, reaches 11,152 and 4,124 (1.34× and 3.93× across the two sets), at 237.6 against 225.0 GiB peak at 16,384.

The global layers would be legal without the KV-repeat override, since transformers' SDPA path (`use_gqa_in_sdpa`) disables GQA above head_dim 256 on its own. The override is kept because the patch pins mem-efficient as the only enabled backend process-wide, and native `enable_gqa` for the 256-dim sliding layers has not been verified there. Only the manual repeat has been measured ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)).

Gemma 4 never reaches a varlen kernel, so `select_data_collator` rejects `padding_free` for it. The gate is the resolved `_attn_implementation`, and only `flash_attention_2/_3/_4` qualify. `packing: true` (used by the example config) still isolates documents through per-document `position_ids`, but it builds a dense mask over the flattened batch (side up to `per_device_train_batch_size * max_length`) instead of `cu_seqlens` ([Collators](../data/collators.md)).

## Training chat template

With thinking off, which is the hub default, the generation prompt of the 26B-A4B and 31B opens every reply with a
closed thought channel: `<|turn>model\n<|channel>thought\n<channel|>`. The released 26B-A4B writes that channel itself
after a bare `<|turn>model\n`, on 24 of 24 UltraChat prompts at probability 1.0. Their hub template writes the channel
in the generation prompt only, so a turn it renders for training follows a prefix the model never answers after. On one
B300, the 26B-A4B in bf16 scores 24 UltraChat reference answers (up to 384 tokens) at 7.73 nats a token after the bare
turn, against 1.91 after the channel.

The E2B and E4B hub templates write no channel in the generation prompt, so a turn they render for training already
starts with it. Those checkpoints keep their stock template: `gemma4-chat.jinja` would add a channel they never write.

The SFT, DPO, SMPO, self-distillation and offline GRPO recipes all use the 26B-A4B and pin
`jinja-templates/gemma4/gemma4-chat.jinja` with `force_chat_template: true`. With thinking on, it matches the hub
template byte for byte, except for two tool-row forms ([Tool-call rows](#tool-call-rows)). With thinking off, it opens
every model turn that carries no reasoning with the closed channel, since each was sampled after one. That includes
past turns, where the hub writes none, and one render of a multi-turn row trains its earlier turns too. The checkpoint
exports this template, so a server on it writes history the way training did. A turn that a tool reply continues gets
no channel, as the generation prompt after a reply writes none.

SFT and preference runs pass no `enable_thinking`, so the template default decides. Under `gemma4-chat.jinja`, a turn
with reasoning is rendered with thinking off, which is a form no generation prompt opens. Rows with reasoning train
under `gemma4-reasoning-effort.jinja`, which thinks by default and renders text only.

A run that renders training rows through a template whose reply does not start with its generation prompt warns once
([Dataset Formats → Chat templates](../data/dataset-formats.md#chat-templates)), and the 26B-A4B and 31B hub template
is one such template. `tests/cpu/data/test_gemma4_chat_template.py` checks both shipped templates against their
generation prompts on every row shape, and `gemma4-chat.jinja` against the hub render, apart from the closed channels
and the open turn.

## Tool-call rows

Gemma 4's `generation_config.json` lists `<|tool_response>` alongside `<eos>` and `<turn|>`, so a served
turn stops right after a tool call. Training ends the span of a tool call there too, so a row that ends on
a tool call trains `<|tool_call>…<tool_call|><|tool_response>` with no `<eos>` after it. Both the hub
template and `gemma4-reasoning-effort.jinja` put the tool's response inside the same model turn as the
call, and the answer after it, with no new `<|turn>model`, so the span restarts after `<tool_response|>`. A
tool round therefore trains the call and its stop, then the answer and `<turn|>`, and never the tool's
response ([Collators](../data/collators.md#eos-pad-and-the-response-template)).

Text that a turn writes beside its calls is rendered after their replies. If nothing follows the replies, the hub
template then closes the model turn with `<turn|>` and writes its generation prompt with no new `<|turn>model\n`. A
server's prompt after such a turn therefore opens no turn and is not a prefix of the turn trained after it. Both
shipped templates leave that turn open, because the turn after the replies continues it. `gemma4-chat.jinja` still
closes a Gemma-native turn that holds its own `tool_responses` and an answer.

With thinking on, the generation prompt after a tool reply opens the thought channel, `<|channel>thought\n`. The hub
template writes no channel for a turn in that position that carries no reasoning, while both shipped templates open
such a turn with `<|channel>thought\n<channel|>` when it is the last assistant turn of the render and nothing but its
calls' replies follows it. A training row whose last assistant turn carries no reasoning therefore begins with the
prompt a server sends. The same turn in history renders with no channel, as in the hub template, so a served prompt
contains no empty block. An earlier turn of a row trained whole follows this history form. A preference or offline
GRPO prompt that ends in such a turn renders it in this history form as well, under the `turns_follow` variable that
the split sets on the prompt's render ([Dataset Formats → Preference](../data/dataset-formats.md#preference-dposmpo)),
so its completions train after the prompt a server sends.

TRL renders KTO's rows and the image rows of DPO and KTO without this variable. KTO's text rows render a prompt ending
in such a turn with a generation prompt after it, and both templates render the turn as history in that case too.
TRL's image collators render that prompt with `continue_final_message` instead, which no template can tell from a
training row that ends on the turn. The collators cut the texts where they diverge. With thinking on, an unreasoned
call after a tool reply, at the end of the prompt or at the start of the completions, puts that cut inside its
`<|tool_call>`. Both halves of the token are then tokenized as plain text, and a call that ended the prompt is trained
in each completion, with no warning.

## RL chat template

The async GRPO recipes pin `jinja-templates/gemma4/gemma4-reasoning-effort.jinja` with `force_chat_template: true`,
and the servers run the same file (`VLLM_CHAT_TEMPLATE` or `SGLANG_CHAT_TEMPLATE` in the compose files). It is the
26B-A4B and 31B hub template, cut down to text-only tool use, with the media placeholders and the Gemma-native
`tool_responses` branch dropped and an assistant turn rendering whatever reasoning it carries. It also adds a line
to the system turn stating the episode's `reasoning_effort`, which the hub template has no variable for
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)).

- Thinking is on unless `enable_thinking` is `false`, while the hub defaults it off. The vLLM server sets it
  from `reasoning_effort` when the request does not, and the trainer's renders only set it to turn it off, so
  this default keeps the two prompts identical.
- `false` renders the hub's thinking-off form: no `<|think|>` marker, a model turn opened with an empty, closed
  `<|channel>thought\n<channel|>`, nothing after a tool response, and no system turn that would be empty
  ([Thinking off](../training-methods/async-grpo/reasoning.md#thinking-off)). Every past model turn opens with that
  channel too, as in `gemma4-chat.jinja` ([Training chat template](#training-chat-template)), where the hub writes it
  in the generation prompt only.
- With thinking on, a turn carrying no reasoning renders no thought channel, as in the hub template, so a history
  without carried reasoning holds no empty block and `preserve_thinking` changes nothing. The last turn of a render
  after a tool response is the exception ([Tool-call rows](#tool-call-rows)).

`tests/cpu/config/test_gemma4_effort_template.py` checks each switch value against the hub render, apart from the
closed channels and the open turn after a call with text.
