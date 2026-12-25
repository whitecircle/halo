# Liger Kernels

[Liger Kernel](https://github.com/linkedin/Liger-Kernel) provides Triton replacements for RMSNorm, cross-entropy, SwiGLU, and RoPE. `use_liger_kernel` controls its use ([default](../reference/configuration-reference.md#trl-trainer-configs)). It is a required dependency, pinned `liger-kernel>=0.8.4,<0.9.0` (`uv.lock` resolves 0.8.4). If a model type has no applier, Halo warns that the run trains unfused, and an explicit `liger_kernel_config` key on such a model raises rather than being dropped.

[GPU Training Theory → Memory-bound kernels and fusion](../reference/gpu-training-theory.md#memory-bound-kernels-and-fusion)
explains why fusion is faster, counted in HBM round trips.

## Supported models

The dispatch (`halo/model_loading/liger/dispatch.py`) resolves one applier per `model_type`, trying Halo's
registry first for the `model_type` or the wrapper's `text_config.model_type`, then upstream Liger's
`MODEL_TYPE_TO_APPLY_LIGER_FN` in the same order. A multimodal wrapper whose text tower a Halo spec covers
resolves to that spec even where upstream registers the wrapper (`gemma4`), so upstream's wrapper applier
never runs its own text-tower swaps over the roles the spec takes over.

Halo's registry is built from one declarative spec per family, in `halo/model_loading/liger/family_specs.py`. A spec names the classes that fill each role (RMSNorm, GLU MLP, causal-LM head), and only where the kernel computes the family's function exactly. The applier, in `halo/model_loading/liger/applier.py`, patches a role by subclassing the family's own class, so the constructor signature and class name are preserved.

Upstream Liger 0.8 covers Llama, Qwen2/3, Qwen3 MoE, Qwen3.5/3.6, Mistral, Mixtral, Gemma 2/3/4, GLM-4
(incl. 4V MoE), OLMo 2/3, GptOss, Qwen3-Next, DeepSeek-V3/V4 and VLM wrappers. A
[delegating spec](#upstream-covered-families-halo-extends) extends or corrects `qwen3_moe`, `qwen3_5*`,
`qwen3_next`, `gpt_oss` and `gemma4_text`.

Halo covers the families below. Upstream has none of these, except DeepSeek-V4 and Muse Glimmer, where Halo's specs
replace the upstream entries outright, since the upstream appliers swap roles the specs leave eager. In the table, a
check mark means the role is patched, and a dash means it is left unfused, with the reason.

| Model | model_type | RMSNorm | GLU MLP | RoPE | CE | FLCE |
|---|---|:--:|:--:|:--:|:--:|:--:|
| Mistral 4 | `mistral4` (a `mistral3` wrapper resolves through its text tower: `mistral4` here, `mistral` upstream) | ✅ | ✅ | — interleaved YARN; the llama-4 log scale follows it | ✅ | ✅ text-only checkpoints; [forced off under the wrapper](#fused-loss-under-a-multimodal-wrapper) |
| Zaya | `zaya` | ✅ | — EP layer owns the experts | — partial rotary | ✅ | ✅ **default** |
| DeepSeek-V4 | `deepseek_v4` | — no parity test covers the swap; the loaders cast the fp32-pinned weights to the run dtype, where the eager norm matches the kernel's output dtype | — clamped SwiGLU | — interleaved partial | ✅ | ✅ **default** |
| Muse Glimmer | `muse_glimmer`, `muse_glimmer_text` | — no GPU row has compared upstream's swap of the `1 + w` norms with the eager forward | — not compared either | — not compared either | ✅ | — no `*ForCausalLM`; the composite's head scales and softcaps |
| GLM-4.7-Flash | `glm4_moe_lite` | ✅ torch's fused `F.rms_norm` in the llama casting mode (`rms_norm_kernel="native"`) | ✅ | — dual interleave/plain MLA | ✅ | ✅ **default** |
| Laguna | `laguna` | ✅ | ✅ | — half-width on full-attention layers, full on sliding | ✅ | ✅ |
| Qwen3.8-Flash-Next, Qwen4 | `qwen4_exp_text`, `qwen4_moe_text` (the `qwen4_exp` and `qwen4_moe` wrappers resolve here) | — one class also runs the hyper-connection norms grouped per stream | — the EP layer owns the experts; the shared expert stays eager | — interleaved mrope | ✅ | ✅ text-only; [forced off under the wrapper](#fused-loss-under-a-multimodal-wrapper) |
| Nemotron-H | `nemotron_h` (the `nemotron_h_omni` composite resolves here) | ✅ torch's fused `F.rms_norm` in the Gemma casting mode (`rms_norm_kernel="native"`); not `NemotronHRMSNormGated`, grouped per Mamba group | — no gate half on the experts or `NemotronHMLP` | — its attention takes no rotary | ✅ | ✅ **default**, text-only; [forced off under the composite](#fused-loss-under-a-multimodal-wrapper) |
| GLM-5.3-Flash | `glm5_next`, `glm5_next_text` | ✅ the two plain norms **+ the GDN gated norm** (fla) | — clamped at `swiglu_limit` | — NoPE text tower | ✅ | — no `*ForCausalLM`; the `*ForConditionalGeneration` head adds the router aux loss after the projection |
| Inkling | `inkling_text`, `inkling_mm_model` | ✅ | — trained `global_scale` on the MLP output | — no rotary (learned relative bias) | ✅ | — head divides by `logits_mup_width_multiplier` and truncates to `unpadded_vocab_size` |
| Inkling 2, Inkling-2-Mini | `inkling2_text`, `inkling2`, `inkling2_loop_text`, `inkling2_loop` | ✅ torch's fused `F.rms_norm` in the Gemma casting mode (`rms_norm_kernel="native"`); not the weightless `Inkling2UnweightedRMSNorm` | — softcapped SwiGLU (`Inkling2SoftcappedSwiGLU`) | — no rotary (learned relative logits) | ✅ | — head softcaps the logits at `final_logit_softcapping` and truncates to `unpadded_vocab_size` |
| LFM-2 / LFM-2 MoE | `lfm2`, `lfm2_moe` | ✅ | — `w1`/`w3`/`w2`, no `act_fn` | ✅ **the only family whose rotary is Liger's** | ✅ | ✅ text-only; [forced off under `lfm2_vl`](#fused-loss-under-a-multimodal-wrapper) |
| Cohere 2 / Cohere 2 MoE | `cohere2`, `cohere2_moe` | — dense: a mean-subtracting `LayerNorm` with no bias parameter; ✅ MoE `Cohere2MoeRMSNorm`, the live class when `rms_norm_eps` is set (`null` builds the LayerNorm) | ✅ | — GPT-J interleaved, on the sliding and `force_rope` layers | ✅ | ✅ text-only (`logit_scale` folded onto the hidden states); [forced off under `cohere2_vision`](#fused-loss-under-a-multimodal-wrapper) |
| Step-3.7 Flash | `step3p7`, `step3p5` | ✅ Gemma-style (`offset=1.0`, fp32 weight) | — clamps the activated gate | — partial rotary + llama3 scaling | ✅ | — no `*ForCausalLM`; the `*ForConditionalGeneration` head is the only one |
| Muse Spark | `muse_spark`, `muse_spark_text` | ✅ `MuseSparkRMSNorm` on torch's fused `F.rms_norm` in the Gemma casting mode (`rms_norm_kernel="native"`), weightless instances included; not the centered norm, which adds `1 + w` in the weight's dtype, nor the post-FFN and post-expert norms, which scale before normalizing | — no released dense layer; the EP layer owns the experts | — RoPE on the sliding layers only | ✅ | — no `*ForCausalLM`; the head scales the logits before its softcap |
| Ling / Ring 2.0 | `bailing_moe`, `bailing_moe_linear` | ✅ | ✅ dense and shared expert, and the [routed experts](#routed-experts) wherever no EP layer replaces them | — partial rotary | ✅ | — the head computes an MTP term whenever `num_nextn_predict_layers > 0`, weighted by `mtp_loss_scaling_factor`, which a spec cannot gate on |
| Ling 3.0 | `bailing_hybrid` | ✅ | ✅ dense and shared expert, and the [routed experts](#routed-experts) wherever no EP layer replaces them | — interleaved MLA + YARN | ✅ | — same MTP term |

The Bailing families are `trust_remote_code`, so their modeling module does not exist when Liger is applied.
Their patch is registered on the shared hook over `transformers.dynamic_module_utils.get_class_in_module`
(`halo/model_loading/remote_code.py`, wrapped once for every registrant), the funnel every remote
class loads through, and fires on the module defining the declared classes
(`halo/model_loading/liger/applier.py`). Laguna is native to transformers, but its released repos also ship
their own modeling file through `auto_map`, which the shipped recipes load. Its spec names that file's
classes too, so either load takes the same swaps.

Ling 3.0's KDA layers already run `fla`'s fused gated norm, short convolutions and delta-rule recurrence,
so only the attention and MoE norms and the GLU MLPs are left to fuse.

Gated norms go through `fla`, not Liger. A linear-attention (GDN) block applies
`norm(x) * weight * act(gate)` to its attention output, per head. GLM-5.3-Flash does this in 34 of its 45
layers with a sigmoid gate, while Qwen3.5/3.6 and Qwen3-Next do it in three out of every four layers with
a SiLU gate.

Liger has no kernel for this, and the `@use_kernel_forward_from_hub("RMSNormGated")` route the classes
advertise is inert here. So the spec's `gated_rms_norm` role binds `flash-linear-attention`'s
`FusedRMSNormGated`, which is already a hard dependency for this roster's delta-rule and short-convolution
kernels. It takes the same `rms_norm` flag, so one knob turns both norm kernels off.

The fused norm is 2.7–6.3× faster than eager for forward and backward, 0.32–0.66 ms against 1.79–1.98 ms, on a
`[1, 8192, 32, 128]` shape (262144 rows of 128) on one B300 with the Blackwell image at Halo 1.1.0 or earlier.

Like GLM-5's module, the kernel keeps the reduction, weight multiply and gate in fp32. The Qwen modules
round the normalized activation to storage dtype before the weight multiply, so the fused path is the more
accurate of the two. Its worst error on `dx` against an fp64 oracle is 3.3e-3, which is 0.37–1.00× the eager
module's own, a ratio that `tests/gpu/kernels/test_liger_family_kernels.py` pins.

The gate activation string is the family's own and is refused unless `fla` implements it. Its kernel
dispatches on the string and has no else branch, so an unknown gate would apply no gate.

A grouped gated norm is a different function and stays uncovered. Bailing's `*GroupRMSNorm`
reduces over `hidden_size // group_norm_size`, where a last-dim kernel would normalize the wrong axis and
still return the right shape.

Cross-entropy is scoped, not process-wide, for every family. Halo's CE patch overrides
`transformers.loss.loss_utils`' view of `nn`, the single place that module calls CE, so `F.cross_entropy` and
every 3-D or soft-target caller are unaffected. The classification trainer's focal loss calls
`F.cross_entropy` twice on the same logits tensor, which Liger's in-place kernel would corrupt.

Upstream Liger's own appliers install CE by rebinding `F.cross_entropy` globally, so the dispatch never
asks them for it. An upstream-resolved family is applied with `cross_entropy=False` and gets the scoped
patch instead, and a delegating spec withholds the flag from upstream the same way. The effective config
still records `cross_entropy: true`, since it is the same fused kernel at the same call site.

`layer_norm` is forced off for the same reason on every upstream applier that declares it, and an explicit `true` is
overridden with a warning. Called before the model is built, upstream's VLM appliers (Gemma 3, PaliGemma, Mllama,
InternVL, SmolVLM) install it by rebinding `torch.nn.LayerNorm`, which would make every model the process builds
afterwards construct that rebound class. Their vision towers keep torch's LayerNorm, the effective config records
`layer_norm: false`, and an application that still leaves `torch.nn.LayerNorm` rebound raises. No Halo spec declares the
key.

Every family that declares a fused loss installs the same forward (`halo/model_loading/liger/cross_entropy.py`), which
applies the head transform that family's `HeadTransformSpec` declares
([Adding a Model](../models/adding-a-model.md#declare-the-head-transform)). A logit scale (Cohere's `logit_scale`) is
folded onto the hidden states. The forward refuses the shapes it cannot reproduce: a softcap or a vocabulary cut, an
`lm_head` bias, and `output_router_logits` on a family whose head adds the router aux loss after the projection the
fused loss replaces (DeepSeek-V4, Laguna, Qwen3.8-Flash-Next and Qwen4, which declare `router_aux_loss_in_head`). A head
that casts its logits to fp32 (Nemotron-H, declared `fp32_logits`) keeps the cast on a forward with no labels, so a
log-softmax over them runs in the dtype it does unfused.

On the families that declare `router_aux_loss_in_head` the aux loss would silently leave the objective, so use
`moe_balancing: bias_update`, or `bias_update_transient` on Qwen3.8-Flash-Next and Qwen4, which have no bias slot
([MoE balancing modes](../training-methods/callbacks.md#moe-balancing-modes)).
A head that only forwards the flag (Zaya, Mistral 4, LFM-2, Cohere 2) passes it through to the backbone, whose
router logits reach the output as they do unfused.

### Fused loss under a multimodal wrapper

A checkpoint with a multimodal wrapper `model_type` loads as its `*ForConditionalGeneration` class, which runs `lm_head` and the loss in its own forward. The wrappers are `gemma4`, `lfm2_vl`, `cohere2_vision`, `mistral3` (every Mistral Small 3.x / 4 checkpoint), `qwen4_exp` and `qwen4_moe`. The applier resolved through `text_config.model_type` patches the text tower's `*ForCausalLM`, which that model never instantiates. `nemotron_h_omni` does instantiate it, but it calls it with no labels and scores the loss itself, so the fused path never runs there either.

A fused loss there would report as applied while the logits plane is still materialized, and it would give
up the CE kernel that does reach the decoder. So the dispatch forces `fused_linear_cross_entropy` off
whenever it resolved through the text config, warning if the config requested it, and keeps `cross_entropy`
on.

RMSNorm, the fused GLU, RoPE and CE all reach the decoder as usual. For the fused head, train a text-only
checkpoint (`model_type` = the text tower's), or load a wrapper checkpoint that admits it text-only
(`text_only_model: true`, as `qwen4_exp` and `qwen4_moe` do). `AutoModelForCausalLM` then builds the text tower's `*ForCausalLM`
on the text sub-config, which is the config Liger is applied to, so the fused loss engages.

A prefix LM (PaliGemma, PaliGemma 2) resolves upstream's own `paligemma` applier, whose fused loss replaces
`PaliGemmaForConditionalGeneration.forward` with one that calls the decoder directly. The prefix-LM mask
transformers builds from `token_type_ids` is therefore never built, and the replacement raises at its first forward,
as measured against transformers 5.23. `liger_prefix_lm_overrides` forces `fused_linear_cross_entropy` off there at
both application sites, warning when it was requested, and `cross_entropy` serves the loss.

`glm4_moe` (full GLM-4.5/4.7) has no EP layer, doc page or example in Halo, so it has no spec either.

### Upstream-covered families Halo extends

Qwen3 MoE, Qwen3.5 / 3.6, Qwen3-Next, GptOss and Gemma 4 resolve to a Halo applier that delegates. Upstream
Liger's applier runs first with every flag it declares, and the spec adds the roles it leaves eager, or takes
over (`upstream_off`) a role upstream gets wrong for the family.

| Model | model_type | Upstream applier patches | Halo's spec adds or takes over |
|---|---|---|---|
| Qwen3 MoE | `qwen3_moe` | RoPE, SwiGLU (`Qwen3MoeMLP`, `Qwen3MoeExperts`), FLCE | takes over RMSNorm with torch's fused `F.rms_norm` in the llama casting mode (`rms_norm_kernel="native"`: fp32 normalize, cast back, weight multiply in the activation dtype, as `Qwen3MoeRMSNorm` does) |
| Qwen3.5 / 3.6 dense | `qwen3_5`, `qwen3_5_text` | RMSNorm, `Qwen3_5MLP`, FLCE | GDN gated norm → `fla` |
| Qwen3.5 / 3.6 MoE | `qwen3_5_moe`, `qwen3_5_moe_text` | RMSNorm, FLCE | GDN gated norm → `fla`; takes over `swiglu`: shared-expert `Qwen3_5MoeMLP`, withholding upstream's [routed-expert swap](#routed-experts) |
| Qwen3-Next | `qwen3_next` | RMSNorm, FLCE | GDN gated norm → `fla`; takes over `swiglu`: dense + shared-expert `Qwen3NextMLP`, withholding upstream's [routed-expert swap](#routed-experts) |
| GptOss | `gpt_oss` | RoPE, FLCE | takes over RMSNorm with torch's fused `F.rms_norm` (`rms_norm_kernel="native"`): `GptOssRMSNorm` multiplies its weight in fp32 before the cast back (Gemma's casting mode); upstream applies the llama-cast `LigerRMSNorm`, a bf16-ULP deviation on every norm |
| Gemma 4 | `gemma4_text` (the `gemma4` wrapper resolves here) | FLCE | takes over RMSNorm with torch's fused `F.rms_norm` (`rms_norm_kernel="native"`: fp32 normalize and weight multiply, one cast; covers the weightless `with_scale=False` norms too). At [2048, 2816] bf16 on one B300 it runs fwd+bwd in 51 µs against LigerRMSNorm's gemma mode at 203 µs, and launches in 75 µs against 218 µs, with the same error against fp64. Takes over GeGLU too: `Gemma4TextMLP` is the dense MLP every decoder layer keeps beside its experts, so the EP layer never replaces it. Halo's fused GLU probes its activation and survives EP, where upstream's swap is forced off |

`delegates_to_upstream` makes this a build-time contract: the upstream applier is looked up in liger-kernel's own
registry (so a family it stops covering fails at import), and the delegating applier re-exports upstream's exact
knob surface. A withheld flag must name a role the spec fills, and a role naming a class upstream has already
replaced raises at patch time rather than stacking two swaps.

Everything else the dispatch derives follows the applier that runs, including the `rope` and
`swiglu` defaults, which come from its signature, and the EP fused-GLU decision below.

The shared expert is Halo's, and the routed experts never run Liger's fused MoE kernel. Upstream's
`swiglu` would swap the routed-experts class (`Qwen3_5MoeExperts` / `Qwen3NextExperts`) for `LigerExperts`, so
both MoE specs withhold it. The flag fuses the dense and shared-expert MLPs they name in `glu_mlp`, which every
EP layer adopts unchanged, so `swiglu` is not forced off under EP for them.

On a 4-layer Qwen3.5-MoE under the EP layer, the loss is 6.95971 unfused and 6.95981 fused (1.4e-5
relative), and the shared-expert gradients agree at cosine 0.99947 and norm ratio 1.0065
(`tests/gpu/kernels/test_liger_family_kernels.py`).

### Routed experts

Liger's fused MoE kernel, `LigerExperts`, never runs a MoE's routed experts. The EP layer runs them if one is
installed ([below](#fused-glu-under-an-ep-layer)), otherwise the model's own experts implementation does
(transformers' `grouped_mm` by default).

Ling's implementation is fused too, but by Halo and not by Liger. Its remote code builds the routed experts as an
`nn.ModuleList` of `BailingMoeV2MLP` / `BailingMoeV3MLP`, the class its spec names in `glu_mlp`. When there is no
EP layer, Halo's class swap therefore runs these on Halo's own SwiGLU kernel (`GluCombine.silu()`), the same
kernel the EP layer uses.

Upstream's MoE appliers (Qwen3 MoE, Mixtral, Qwen3-VL MoE, GLM-4V MoE, HunYuan MoE, Qwen3.5 MoE, Qwen3-Next) swap
the routed-experts class for `LigerExperts` under `swiglu`. No GPU test here checks that kernel's Blackwell input
gradient, which [Liger-Kernel#1413](https://github.com/linkedin/Liger-Kernel/pull/1413) fixed, against fp32 eager
experts, so two rules prevent the swap:

- The Qwen3.5-MoE and Qwen3-Next specs withhold `swiglu` from upstream and serve it on their own MLPs.
- When Halo does not wrap a MoE's experts and the resolved applier would hand `swiglu` to upstream, the
  dispatch forces it off at load (`liger_routed_expert_overrides`), even if you set `swiglu: true`
  explicitly (a warning is logged). This covers MoE at `ep_size: 1` with `use_grouped_gemm: false`, and a
  family with no EP layer class (Mixtral) under any configuration.

Under the force-off, the experts run transformers' `grouped_mm`, which as an op is 18% slower than
`LigerExperts` at Qwen3-30B-A3B's expert shape (8192 tokens, 128 experts) on B300, though it is faster at small
shapes (Halo 1.1.0 or earlier). The default grouped path is unaffected.

The force-off keys on the config having experts, not on what the upstream flag patches. It drops the flag whole,
so Llama 4 loses upstream's `swiglu`, which fuses only its dense and shared-expert MLP, and GLM-4V MoE loses
upstream's dense, shared-expert and vision-MLP SwiGLU as well as its `LigerExperts` swap. An applier whose own
`swiglu` default is off (GptOss, whose upstream flag patches nothing) is left alone. Under an EP layer the
upstream swap is inert and the [soft EP gate](#ep--cp--tp--pp-behavior) decides instead.

Both rules hold at both application sites, the trainer's re-application included
([below](#ep--cp--tp--pp-behavior)).

`tests/gpu/kernels/test_liger_routed_experts.py` checks the unwrapped path against fp32 eager experts.

### Fused GLU under an EP layer

When the EP layer owns the routed experts, Halo uses its own fused Triton GLU for the activation, not Liger's. It
is SwiGLU (`GluCombine.silu()`) or tanh-GeGLU (`GluCombine.gelu_tanh()`), chosen by probing the layer's `act_fn`
and falling back to the family's eager combine when neither kernel computes it. It runs on the grouped-GEMM,
per-expert-loop and ETP paths alike.

One row-strided kernel pair (`halo/kernels/fused_glu.py`) serves every combine, each a `GluCombine`
(`silu`, `gelu_tanh`, `clamped_silu`, `silu_then_clamp`, `gptoss`). The activation, the clamp placement and
GptOss's `up + 1` are `tl.constexpr`, and `alpha` and the bound are runtime arguments. On a layer storing one fused
`[gate | up]` projection, a latched `GluCombine` runs its packed form (`GluCombine.packed`), which reads
both halves in place and writes one `[..., 2M]` gradient.

Each wrapped layer logs the executed path at construction (`grouped_mm=True, glu_combine=silu`, or
`glu_combine=eager`, as every layer reads under `HALO_FUSED_GLU=0`). `tests/gpu/kernels/test_fused_glu.py`
checks BF16 and FP32 forward and backward numerics.

## Configuration

Override individual kernels via `liger_kernel_config`:

```yaml
liger_kernel_config:
  cross_entropy: false
  fused_linear_cross_entropy: true
```

The keys are `rope`, `cross_entropy`, `fused_linear_cross_entropy`, `rms_norm`, `swiglu`, `geglu` and `layer_norm`. If
the resolved applier's signature doesn't accept a key, it is dropped with a warning naming it, and the path runs eager.
`layer_norm` is never applied, because it is [forced off](#supported-models) wherever an applier declares it.

| Kernel | Default | Notes |
|---|---|---|
| `rope` | On | Fused rotary embedding. Automatically disabled when the resolved applier's own `rope` parameter defaults to `False`, since the family's rotary (partial, mrope, YARN) has no Liger kernel. The check is read off the signature rather than a model_type list, so it covers families added upstream later. An explicit `rope: true` overrides the auto-off: a Halo-spec family whose rotary Liger does not compute refuses it with `NotImplementedError` (`halo/model_loading/liger/applier.py`), while an upstream-only applier receives the flag as-is |
| `rms_norm` | On | Fused RMS normalization, including a family's gated (GDN) norm where its spec declares one, so one knob turns both norm kernels on or off |
| `swiglu` | On | It is auto-off when the applier's own default is `False` (GptOss, which has no SwiGLU patch block in its upstream applier, and Qwen3-VL), and when an upstream applier's expert-FFN swap is replaced by an EP layer, which runs Halo's own fused GLU combine. A Halo spec patches the dense and shared-expert MLPs, which survive EP ([EP behavior](#ep--cp--tp--pp-behavior)). It is forced off, even when requested, when upstream's swap would reach [routed experts Halo does not wrap](#routed-experts). |
| `geglu` | On | Gemma 4. Served by Halo's spec on the always-on dense `Gemma4TextMLP`, which survives the EP layer, so it is not forced off under EP |
| `cross_entropy` | On | Keeps logits for metrics. Always Halo's scoped patch. Forced off under TP, CP and PP, and defaulted off when the config explicitly requests `fused_linear_cross_entropy` (the two are mutually exclusive; setting both explicitly raises) |
| `fused_linear_cross_entropy` | Off (On for Zaya, DeepSeek-V4, GLM-4.7-Flash and text-only Nemotron-H) | Fuses lm_head and CE so no logits are materialized. Mutually exclusive with `cross_entropy`. Forced off under TP and PP, [under a multimodal wrapper](#fused-loss-under-a-multimodal-wrapper) and on a prefix LM (PaliGemma, same section). Under CP the [Ulysses wrapper](../parallelism/context-parallelism.md#fused-head-loss) runs it instead of the model's head |

Precedence is generic defaults < per-model defaults < user keys, and user keys win except over the TP/CP
force-offs ([below](#ep--cp--tp--pp-behavior)), the wrapper and prefix-LM force-offs, the
[routed-experts](#routed-experts) force-off and the `layer_norm` force-off, which overwrite an explicit `true`.

Per-model defaults come from each applier's own signature (`_PER_MODEL_DEFAULTS`), derived from the spec's
`flce_default`, which only the four large-vocabulary families above set.

Halo overrides two library defaults. It flips TRL's `use_liger_kernel=False` to `True` through
`_TOOLKIT_DEFAULTS` in `halo/configs/parser.py`, and it reverses Liger's
`fused_linear_cross_entropy=True, cross_entropy=False`, because CE preserves logits for metrics and
works with every trainer.

With `use_liger_kernel: false`, SFT's TRL `chunked_nll` loss type becomes `nll` ([SFT → Configuration](../training-methods/sft.md#configuration)).

### Kernel implementation

Liger's dispatcher ranks a CuTe DSL kernel ahead of Triton for most ops on sm_90+ wherever `cutlass.cute` imports,
which it does in both images. Of the Liger entry points Halo binds, only the rotary goes through it to a CuTe
kernel. RMSNorm, the GLU MLPs and the fused loss call Triton directly, and cross-entropy's CuTe kernel ranks behind
Triton. RoPE is pinned to Triton, because Liger's CuTe DSL RoPE serves grad-carrying 2-byte calls with
`bsz × heads × seq ≥ 131072` and `head_dim ≥ 128`, and under `CUTE_DSL_ENABLE_TVM_FFI`, which the images set for
FA4, it rotates a stale buffer from the second launch of a shape at the latest, backward included.
`pin_liger_impls` (`halo/kernels/jit_cache.py`) sets `LIGER_KERNEL_IMPL_ROPE=nvidia-triton` where Halo turns
`CUTE_DSL_ENABLE_TVM_FFI` on and at both Liger application sites, and another explicit value, in that variable or
the legacy `LIGER_KERNEL_BACKEND_ROPE`, raises. `tests/gpu/kernels/test_liger_rope_repeated_calls.py` checks the
bound rotary over repeated calls at Qwen3-8B's 4096-token shape, against a control that runs the CuTe DSL kernel
directly.

Liger's multimodal fused forwards import per-family output classes that transformers folds into its generic outputs,
and read `rope_deltas` off the model output, where transformers puts it on the model. `ensure_folded_output_classes`
in `halo/model_loading/liger/upstream_outputs.py` runs before an upstream applier and fixes both: it binds each
missing name to Liger's generic output with a `rope_deltas` field, and gives the generic model outputs a `None` one.

## CrossEntropy vs FusedLinearCrossEntropy

**CrossEntropy** (default) replaces only the loss function, so the model still materializes the
`[batch, seq, vocab]` logits. Logits stay available for metrics (entropy, token accuracy), and it works with
every trainer.

**FusedLinearCrossEntropy** fuses `lm_head` with the loss so logits are never materialized ([measured saving](#benchmarks)). On Halo 1.2.0 it runs at equal speed or faster. Qwen3-8B and Qwen3-30B-A3B at 16k are within 0.2% and peak 12.5–13.2 GiB lower, gpt-oss-20b at 4k–16k is 2.4–3.4% faster and peaks 15–16.5 GiB lower, and Qwen3.5-9B at 64k is 4.4% faster and peaks at 54 GiB against 133 GiB. The Qwen3.5-9B pair runs at batch 1 with full checkpointing and FA2 on both sides, on the packed rows of the [framework comparison](throughput-benchmarks.md#levers-on-packed-64k-and-128k-rows), whose own Halo cells pin FA4. The other pairs are A/B runs of its [short-context setups](throughput-benchmarks.md#short-context-at-16k-and-4k), on FA4. Under FLCE `outputs.logits` is `None`, which disables entropy logging, and it only works with SFT, since the other trainers need logits for log-probs.

In eval, Liger's `lce_forward` defaults `skip_logits` to `self.training and labels is not None`, so a plain
`model.eval()` forward with labels materializes full fp32 logits. At 75k eval tokens × 155k vocabulary
(GLM-4.7-Flash) that allocates about 43 GiB, which the training step never does.

`DistributedSFTTrainer.prediction_step` injects `skip_logits=True` on a loss-only eval batch carrying labels,
unless something still needs real logits: CP mode, a subclass loss that reads `outputs.logits`, or a forward
with no `skip_logits` parameter.

Halo's two FLCE call sites in `halo/model_loading/liger/cross_entropy.py`, `_fused_causal_lm_loss` and
`fused_head_ce_sum`, size `chunk_mem_const` via `resolve_flce_chunk_mem_const`. The helper picks a value
whose post-rounding logits chunk stays within Halo's 512 MiB budget (`LOGIT_CHUNK_ELEMENTS * 4`, measured in
the chunk logits' dtype). When Liger's default `chunk_mem_const = 1` chunk is already larger (for example,
Nemotron-H at 131,072 tokens in bf16 is 1,024 MiB), it returns `1` and Liger's default chunk stays. It leaves
an explicit caller `chunk_mem_const` untouched. Outside CP, families whose causal-LM forward comes from
upstream Liger keep upstream's own chunking; under CP, the Ulysses wrapper scores through `fused_head_ce_sum`
and uses the 512 MiB budget.

### fp32 logits under the CE kernel

Liger's cross-entropy kernel writes into its input: the gradient on a training step
([Liger-Kernel#272](https://github.com/linkedin/Liger-Kernel/issues/272)), and zeros over the rows labeled -100 when
no gradient is needed ([Liger-Kernel#1594](https://github.com/linkedin/Liger-Kernel/issues/1594)). transformers' loss
calls `logits.float()` first, so with bf16 logits the kernel gets a copy, but with fp32 logits it gets the model's
own tensor. The CE patch therefore also wraps `PreTrainedModel.loss_function`, and the scoped CE scores a copy of any
input that shares storage with a tensor the model passed to its loss, in training and eval forwards alike. This way,
a forward with labels returns the same logits as a forward without labels, so SFT's `mean_token_accuracy` and
`entropy`, and a `compute_metrics` or `preprocess_logits_for_metrics` that reads the eval logits, see the model's own
values.

The copy is one fp32 `[tokens, vocab]` plane, 6.1 GiB at 8,192 tokens of Inkling-2-Mini's 200,058-token vocabulary
(computed). It is taken by any forward with labels that returns fp32 logits: Inkling 2, Inkling-2-Mini, the Ling and
Ring families, the [Nemotron-H composite](../models/nemotron-h.md#images) and Nemotron-H with the fused loss off. It is
also taken by every family in an fp32 run, while bf16 logits take none. On a training step it sits beside the logits
until the trainer drops the outputs, then replaces them until the backward. In an eval forward it lives for the loss
alone. On one B300, tiny configs ran one row of 8,192 tokens of a 200,058-token vocabulary, twice on each side with
equal values. The step's peak stayed at 54.93 GiB on Inkling-2-Mini, whose softcap already holds three planes. It rose
from 9.58 to 12.63 GiB on Ling 2.0 (half a plane) and from 14.88 to 20.88 GiB on Qwen3 in fp32 (one plane).

## EP / CP / TP / PP behavior

For SwiGLU and GeGLU on a MoE under EP layers, Liger's MoE appliers set a class-level fused expert FFN (e.g.
`Qwen3MoeExperts = LigerExperts`) holding every expert on one rank, while `apply_ep_layers`
(`halo/distributed/expert_parallel/parallelize.py`) swaps each layer's sparse-MoE block for an `EPMoELayerBase`
subclass holding only the local shard.

The dispatch therefore sets `swiglu=False` / `geglu=False` when all four of these are true:
`ParallelismConfig.needs_ep_layers`, `has_routed_experts(model_config)`, an EP layer class is registered
for the family, and the GLU patch is upstream's.

All four are needed: `needs_ep_layers` is `ep_group_size > 1 or use_grouped_gemm`, and `use_grouped_gemm`
defaults on, so `needs_ep_layers` alone would strip fused SwiGLU from every dense run. A MoE family with no
EP layer class is never wrapped, so the [routed-experts rules](#routed-experts) apply instead, and
Mixtral's upstream `swiglu` is forced off. A Halo spec names the dense and shared-expert MLPs, which
survive the wrap (Qwen3.5-MoE, Qwen3-Next).

The gate is soft: an explicit `swiglu` or `geglu` in `liger_kernel_config` is kept, since the swap is inert
under the EP layer. RoPE, RMSNorm and CE/FLCE stay on under EP, because FLCE only touches `lm_head` and the
loss, which EP does not wrap.

TP, CP and PP force `cross_entropy` and `fused_linear_cross_entropy` off on the model. The decision is made in
one place, `liger_parallelism_overrides`, which logs a warning when either was explicitly enabled. Under CP, a
resolved `fused_linear_cross_entropy` is routed to the Ulysses wrapper instead. It is removed from the patch
request before the force-offs are applied, so it does not trigger the warning.

Under TP, the `lm_head` weight is sharded over the vocabulary dimension, so a fused CE computing from it would
softmax a partial vocabulary slice and produce a wrong loss.

CP and PP compute the loss outside the model's forward, so the model is never called with labels. The Ulysses wrapper calls the model with `labels=None` and computes a boundary-aware loss itself, and PP's last stage chunks its own fp32 CE ([PP fused head](../parallelism/pipeline-parallelism.md#fused-head-and-loss-on-the-last-stage)). This means a patched head's `skip_logits` gate never fires, and FLCE would report as applied while the full logits plane materializes anyway. Under CP the dispatch instead stamps whether FLCE resolves on for the family (`LIGER_CP_FUSED_LOSS_ATTR`: requested, or the family default, and offered by its applier), and the wrapper then scores its sequence chunk's hidden states through Liger's chunked fused linear cross-entropy itself ([CP fused head loss](../parallelism/context-parallelism.md#fused-head-loss)). The stamp, like the applied config, is run state that no [exported `config.json`](../reference/checkpoints.md#exported-configjson) carries.

`cross_entropy` is also forced off, because upstream's appliers rebind `torch.nn.functional.cross_entropy` process-wide
and the external loss calls that function. Halo's [scoped patch](#supported-models) is forced off the same way.

The GRPO trainers only get a warning, not a force-off. Their objectives compute per-token log-probs outside the model's
forward and never pass `labels` to it, so an applied FLCE (explicit, or a [per-model default](#configuration)) is
numerically neutral but saves nothing.

The load-time patch cannot know the trainer, and re-applying at construction would not unpatch
`lce_forward`, so trainers declaring `POLICY_GRADIENT_LOSS` warn at construction and point at
`use_chunked_grpo_logprobs`, which removes the plane there
([Online GRPO](../training-methods/grpo/online.md#chunked-log-probs),
[Offline GRPO](../training-methods/grpo/offline.md#chunked-log-probs)).

Liger is applied twice: once at model load and again by `DistributedTrainerMixin`
(`halo/trainers/distributed_trainer.py`), which re-sanitizes the train-time `liger_kernel_config` before HF Trainer can
re-apply it on the wrapped model. A filter present at only one site would be undone by whichever runs second, so both
call the same sanitizer, `sanitize_liger_config`.

The dispatch records the effective applied config on `model.config`, and `finalize_liger_after_direct_load`
(`halo/model_loading/liger/dispatch.py`) reads it after a `load_distributed_model` load, or after a direct
`from_pretrained` whose config went through `apply_liger_kernel` (the GPU benchmarks). If FLCE is applied,
it leaves `use_liger_kernel` on and pins `liger_kernel_config` to the applied dict, so TRL re-applies the
same patch and its entropy guard knows logits are `None`. Otherwise it turns the flag off.

HF Trainer then applies Liger again through liger-kernel's own registry, running only the applier registered
for the model's own `model_type`, with its defaults filling in every omitted flag. Every config it re-applies
(this pinned dict and the trainer mixin's re-sanitized one) therefore turns off each flag of that applier that
the Halo applier does not hand upstream (`trl_reapplication_config`). Otherwise upstream's instance patch
would put its llama-cast norm over GptOss's Gemma-cast one, its GeGLU over Gemma 4's Halo-fused dense MLP,
`LigerExperts` over the Qwen MoE families' routed experts, or its norm swap and fused head over DeepSeek-V4's.
A model loaded outside Halo's loaders runs those roles eager.

DPO and KTO turn TRL's `use_liger_kernel` off at construction in every mode, because TRL's chunked log-prob path
refuses the router aux loss, and DPO's also skips the family's head transform
([DPO](../training-methods/preference/dpo.md)). The model-level kernels stay, but single-process DPO loses that
loss path's memory saving.

## GptOss

Upstream Liger's `gpt_oss` applier accepts a `swiglu` flag, but it has no patch block for it. GptOss uses a
custom clamped and interleaved expert FFN, which has no standard-SwiGLU equivalent, so `swiglu` is a no-op at
any value and defaults off. FLCE is supported ([measured](#crossentropy-vs-fusedlinearcrossentropy)).

The effective options are `rope`, `cross_entropy`, `fused_linear_cross_entropy` and `rms_norm`. Halo's spec
serves the last with Gemma's casting mode (`GptOssRMSNorm` multiplies its weight in fp32 before the cast
back). Upstream's llama-cast swap does the rounding before the multiply, which moves every norm by a bf16
ULP, and this is the family that the on-policy RL trainers score against a vLLM copy running the eager
norm.

The EP MoE layer's own clamped SwiGLU does not depend on Liger. The per-expert loop,
[grouped GEMM](grouped-gemm.md) and ETP all use the same fused Triton kernel `GluCombine.gptoss`
(`halo/kernels/fused_glu.py`), with the loop path splitting its halves out of one interleaved `gate_up`
projection.

## Benchmarks

The dense and MoE rows were measured on the Blackwell image, Halo 1.1.0 or earlier. The host-time number below is from
1.2.0 on Liger 0.8.4.

On dense Qwen3-8B, Liger with CE gives 15,966 against 11,746 tokens/s/GPU (+36%) at 64.6 against 78.6 GiB peak
(−14 GiB). The run used one B300 (compute capability 10.3) with gradient checkpointing and 16,384-token rows at batch 1.

The MoE rows are Qwen3-30B-A3B (128 experts, top_k=8) at `ep2` on two B300s (compute capability 10.3), with
gradient checkpointing, 8,192-token rows at batch 4, and Halo's torch fused norm on `qwen3_moe`'s norms
([above](#upstream-covered-families-halo-extends)):

| Configuration | tokens/s/GPU | Peak memory | vs baseline |
|---|:---:|:---:|---|
| No Liger | 13,650 | 168.9 GiB | baseline |
| Liger + CrossEntropy | 18,956 | 141.0 GiB | +39%, −28 GiB |
| Liger + FusedLinearCE | 17,927 | 139.5 GiB | +31%, −29 GiB |

At this shape, FLCE saves only 1.5 GiB more than CE and costs 5% throughput (Halo 1.1.0 or earlier). In 1.2.0, at 16k on EP1, the two are within 0.2%.

FLCE saves the logits plane, which scales with the number of tokens in the batch. Against transformers' loss with no Liger kernel, on Qwen3-4B at 32k tokens on one B300, it cuts the peak from 78.7 to 21.8 GiB with gradient checkpointing on. Without gradient checkpointing, 32k tokens only fit with FLCE ([GPU Training Theory → The fused loss](../reference/gpu-training-theory.md#the-fused-loss)). Use plain CE when a model's FLCE patch is unavailable.

Liger 0.8.4 adds host time around each RMSNorm and SwiGLU launch. This adds at most about 1.5% per step on
the most host-bound row measured (dense Qwen3-8B at CP2 on 8× B300, 4,096-token rows), and GPU kernel time
is unchanged.

Measure MoE throughput at batch 4 or higher. At batch 1, DeepEP time varies between runs for an EP MoE, so a batch-1 delta is directional (Liger measures +27% there at 16,384-token rows, [torch.compile](torch-compile.md#benchmark-results)). Memory numbers are deterministic at any batch.

```bash
# Dense (Qwen3-8B), with and without Liger
torchrun --nproc_per_node=1 \
    tests/gpu/profiling/benchmark_sft_dense.py --model qwen3-8b --seq 16384 [--no_liger]

# MoE (Qwen3-30B-A3B), with/without Liger and FLCE
torchrun --nproc_per_node=2 \
    tests/gpu/profiling/benchmark_sft_ep.py --model qwen3-30b-a3b --ep 2 --seq 8192 --batch_size 4 \
    [--no_liger | --fused_linear_ce]
```

## Related pages

- [PEFT (LoRA)](peft.md#fusedlinearcrossentropy-for-long-sequences): FLCE with QLoRA
- [Padding-Free Collator](padding-free-collator.md) · [BF16 Optimizer](bf16-optimizer.md) · [Throughput Benchmarks](throughput-benchmarks.md)
- [Configuration Reference](../reference/configuration-reference.md#trl-trainer-configs): `use_liger_kernel`
