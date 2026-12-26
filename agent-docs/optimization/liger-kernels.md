# Liger Kernels

[Liger Kernel](https://github.com/linkedin/Liger-Kernel) provides Triton replacements for RMSNorm, cross-entropy, SwiGLU, and RoPE. `use_liger_kernel` controls its use ([default](../reference/configuration-reference.md#trl-trainer-configs)). It is a required dependency, pinned `liger-kernel>=0.8.4,<0.9.0` (`uv.lock` resolves 0.8.4). If a model type has no applier, Halo warns that the run trains unfused, and an explicit `liger_kernel_config` key on such a model raises rather than being dropped.

[GPU Training Theory → Memory-bound kernels and fusion](../reference/gpu-training-theory.md#memory-bound-kernels-and-fusion)
explains why fusion is faster, counted in HBM round trips.

## Supported models

The dispatch in `halo/model_loading/liger/dispatch.py` resolves one applier per `model_type`. It looks in Halo's registry first, under the `model_type` itself or the wrapper's `text_config.model_type`, and then in upstream Liger's `MODEL_TYPE_TO_APPLY_LIGER_FN`, in the same order.

So a multimodal wrapper whose text tower is covered by a Halo spec uses that spec, even if upstream registers the wrapper itself, as it does for `gemma4`. This way, upstream's applier for the wrapper never puts its own text-tower swaps over the roles that the spec takes over.

Each family in Halo's registry has one declarative spec, defined in `halo/model_loading/liger/family_specs.py`. The spec names the classes that fill each role (RMSNorm, GLU MLP, causal-LM head), and only where the kernel computes the family's function exactly. The applier in `halo/model_loading/liger/applier.py` patches a role by subclassing the family's own class, which keeps the constructor signature and the class name.

Upstream Liger 0.8 supports Llama, Qwen2/3, Qwen3 MoE, Qwen3.5/3.6, Mistral, Mixtral, Gemma 2/3/4, GLM-4
(including 4V MoE), OLMo 2/3, GptOss, Qwen3-Next, DeepSeek-V3/V4 and VLM wrappers. Halo uses a
[delegating spec](#upstream-covered-families-halo-extends) to extend or correct `qwen3_moe`, `qwen3_5*`,
`qwen3_next`, `gpt_oss` and `gemma4_text`.

Halo covers the families in the table below. Upstream has none of these, except for DeepSeek-V4 and Muse
Glimmer, where Halo's specs replace the upstream entries entirely, because the upstream appliers swap roles
that the specs leave eager. A check mark means that the role is patched, and a dash means that it is left
unfused, with the reason.

| Model | model_type | RMSNorm | GLU MLP | RoPE | CE | FLCE |
|---|---|:--:|:--:|:--:|:--:|:--:|
| Mistral 4 | `mistral4` (a `mistral3` wrapper resolves through its text tower: `mistral4` here, `mistral` upstream) | ✅ | ✅ | — interleaved YARN; the llama-4 log scale follows it | ✅ | ✅ text-only checkpoints; [forced off under the wrapper](#fused-loss-under-a-multimodal-wrapper) |
| Zaya | `zaya` | ✅ | — EP layer owns the experts | — partial rotary | ✅ | ✅ **default** |
| DeepSeek-V4 | `deepseek_v4` | — the swap is not covered by a parity test. The loaders cast the fp32-pinned weights to the run dtype, where the output dtype of the eager norm matches the kernel's | — clamped SwiGLU | — interleaved partial | ✅ | ✅ **default** |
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
| Muse Spark | `muse_spark`, `muse_spark_text` | ✅ `MuseSparkRMSNorm` on torch's fused `F.rms_norm` in the Gemma casting mode (`rms_norm_kernel="native"`), weightless instances included. Not covered are the centered norm, which adds `1 + w` in the weight's dtype, and the post-FFN and post-expert norms, which scale before normalizing | — no released dense layer; the EP layer owns the experts | — RoPE on the sliding layers only | ✅ | — no `*ForCausalLM`; the head scales the logits before its softcap |
| Ling / Ring 2.0 | `bailing_moe`, `bailing_moe_linear` | ✅ | ✅ dense and shared expert, and the [routed experts](#routed-experts) wherever no EP layer replaces them | — partial rotary | ✅ | — the head computes an MTP term whenever `num_nextn_predict_layers > 0`, weighted by `mtp_loss_scaling_factor`, which a spec cannot gate on |
| Ling 3.0 | `bailing_hybrid` | ✅ | ✅ dense and shared expert, and the [routed experts](#routed-experts) wherever no EP layer replaces them | — interleaved MLA + YARN | ✅ | — same MTP term |

The Bailing families are `trust_remote_code` models, so when Liger is applied there is no modeling module
yet. Instead, Halo registers their patch on the shared hook over
`transformers.dynamic_module_utils.get_class_in_module` (`halo/model_loading/remote_code.py`, wrapped once
for every registrant), which is the path that every remote class is loaded through. The patch fires on the
module that defines the declared classes (`halo/model_loading/liger/applier.py`).

Laguna is native to transformers, but its released repos also include their own modeling file through
`auto_map`, and the recipes that ship with Halo load that file. The spec also names the classes in that
file, so you get the same swaps regardless of how you load the model.

In Ling 3.0, the KDA layers already use the fused gated norm, short convolutions and delta-rule recurrence
from `fla`, so only the attention and MoE norms and the GLU MLPs are left to fuse.

Gated norms are handled by `fla`, not Liger. A linear-attention (GDN) block applies
`norm(x) * weight * act(gate)` to its attention output, per head. GLM-5.3-Flash does this in 34 of its 45
layers with a sigmoid gate. Qwen3.5/3.6 and Qwen3-Next do this in three of every four layers with a SiLU
gate.

Liger has no kernel for this, and the `@use_kernel_forward_from_hub("RMSNormGated")` route that the
classes advertise is inert here. Therefore the `gated_rms_norm` role of the spec is bound to
`FusedRMSNormGated` from `flash-linear-attention`. That package is already a hard dependency for the
delta-rule and short-convolution kernels of this roster. The role takes the same `rms_norm` flag, so you
can turn off both norm kernels with one knob.

The fused norm is 2.7–6.3× faster than eager for forward and backward, taking 0.32–0.66 ms versus 1.79–1.98 ms
on a `[1, 8192, 32, 128]` shape (262144 rows of 128) on a single B300, using the Blackwell image at Halo 1.1.0
or earlier.

Like GLM-5's module, the kernel keeps the reduction, weight multiply and gate in fp32. In the Qwen modules,
the normalized activation is rounded to the storage dtype before the weight multiply, so the fused path is the
more accurate of the two. It has a worst error of 3.3e-3 on `dx` when compared to an fp64 oracle, and this is
0.37–1.00× the eager module's own error. `tests/gpu/kernels/test_liger_family_kernels.py` pins this ratio.

The gate activation string is the one that the family uses, and Halo refuses it if `fla` doesn't implement
it. The kernel dispatches on the string and has no else branch, so an unknown activation would otherwise run
without any gate.

A grouped gated norm is a different function and is not fused. Bailing's `*GroupRMSNorm` normalizes over
`hidden_size // group_norm_size`, so a last-dim kernel would normalize over the wrong axis and still give you
the right shape.

Halo's CE patch is scoped for all families, not process-wide. It overrides the view of `nn` in
`transformers.loss.loss_utils`, the only place in that module that calls CE. `F.cross_entropy` itself and all
its 3-D or soft-target callers are untouched. The classification trainer's focal loss calls `F.cross_entropy`
twice on the same logits tensor, which Liger's in-place kernel would corrupt.

Liger's own appliers install CE by rebinding `F.cross_entropy` globally. For that reason the dispatch never
asks them for it. If a family resolves to an upstream applier, it is applied with `cross_entropy=False`, and
the scoped patch is installed instead. A spec that delegates to upstream withholds the flag in the same way.
The effective config still records `cross_entropy: true`, because it is the same fused kernel at the same call
site.

`layer_norm` is also forced off, for the same reason, on every upstream applier that declares it. If you set
it explicitly to `true`, it is overridden with a warning. When upstream's VLM appliers (Gemma 3, PaliGemma,
Mllama, InternVL, SmolVLM) are called before the model is built, they install it by rebinding
`torch.nn.LayerNorm`, and every model constructed afterwards in the same process would use the rebound class.
With the flag off, their vision towers keep torch's LayerNorm, and the effective config records
`layer_norm: false`. An application of Liger that still leaves `torch.nn.LayerNorm` rebound raises. No Halo
spec declares the key.

Every family that declares a fused loss gets the same forward (`halo/model_loading/liger/cross_entropy.py`),
and it applies whatever head transform the family's `HeadTransformSpec` declares
([Adding a Model](../models/adding-a-model.md#declare-the-head-transform)). A logit scale (Cohere's
`logit_scale`) is folded onto the hidden states.

The forward refuses the shapes that it cannot reproduce: a softcap or a vocabulary cut, an `lm_head` bias, and
`output_router_logits` on a family whose head adds the router aux loss after the projection that the fused
loss replaces (DeepSeek-V4, Laguna, Qwen3.8-Flash-Next and Qwen4, which declare `router_aux_loss_in_head`).

If the head casts its logits to fp32 (Nemotron-H, which declares `fp32_logits`), the forward keeps that cast
when there are no labels. That way a log-softmax over the logits runs in the same dtype as it does without the
fused loss.

On the families that declare `router_aux_loss_in_head`, the aux loss would silently leave the objective, so
use `moe_balancing: bias_update` there. On Qwen3.8-Flash-Next and Qwen4, which do not have a bias slot, use
`bias_update_transient` ([MoE balancing modes](../training-methods/callbacks.md#moe-balancing-modes)).

For the families where the head only forwards `output_router_logits` (Zaya, Mistral 4, LFM-2, Cohere 2), the
flag is passed through to the backbone, and the backbone's router logits reach the output as they do unfused.

### Fused loss under a multimodal wrapper

A checkpoint with a multimodal wrapper as its `model_type` loads as its `*ForConditionalGeneration` class, and that class runs `lm_head` and the loss in its own forward. The wrappers are `gemma4`, `lfm2_vl`, `cohere2_vision`, `mistral3` (every Mistral Small 3.x / 4 checkpoint), `qwen4_exp` and `qwen4_moe`.

The applier is resolved through `text_config.model_type`, so what it patches is the `*ForCausalLM` class of the text tower. The loaded model never instantiates that class. `nemotron_h_omni` does instantiate it, but it calls it without labels and computes the loss itself, so the fused path never runs there either.

If the fused loss stayed on here, it would report as applied, but the logits plane would still be materialized. You would also give up the CE kernel that does reach the decoder. So whenever the dispatch resolved through the text config, it forces `fused_linear_cross_entropy` off, warns if the config asked for it and keeps `cross_entropy` on.

The other kernels (RMSNorm, the fused GLU, RoPE and CE) reach the decoder as usual. For the fused head, you
either train a text-only checkpoint, whose `model_type` is the text tower's, or load a wrapper checkpoint that
can be used as text-only (`text_only_model: true`, as with `qwen4_exp` and `qwen4_moe`).
`AutoModelForCausalLM` then builds the text tower's `*ForCausalLM` on the text sub-config. As that is the
config Liger is applied to, the fused loss engages.

Prefix LMs (PaliGemma, PaliGemma 2) resolve to upstream's own `paligemma` applier. The fused loss there
replaces `PaliGemmaForConditionalGeneration.forward` with one that calls the decoder directly, so the
prefix-LM mask that transformers builds from `token_type_ids` is never constructed. This replacement raises at
its first forward, as measured against transformers 5.23. `liger_prefix_lm_overrides` forces
`fused_linear_cross_entropy` off there at both application sites and warns if it was requested, and
`cross_entropy` is used for the loss.

`glm4_moe` (full GLM-4.5/4.7) has no EP layer, doc page or example in Halo, so it has no spec either.

### Upstream-covered families Halo extends

For Qwen3 MoE, Qwen3.5 / 3.6, Qwen3-Next, GptOss and Gemma 4, the model resolves to a Halo applier that
delegates. It first runs upstream Liger's applier with every flag that applier declares. The spec then adds
the roles that are still eager, or takes over a role (`upstream_off`) that upstream gets wrong for the
family.

| Model | model_type | Upstream applier patches | Halo's spec adds or takes over |
|---|---|---|---|
| Qwen3 MoE | `qwen3_moe` | RoPE, SwiGLU (`Qwen3MoeMLP`, `Qwen3MoeExperts`), FLCE | takes over RMSNorm with torch's fused `F.rms_norm` in the llama casting mode (`rms_norm_kernel="native"`: fp32 normalize, cast back, weight multiply in the activation dtype, as `Qwen3MoeRMSNorm` does) |
| Qwen3.5 / 3.6 dense | `qwen3_5`, `qwen3_5_text` | RMSNorm, `Qwen3_5MLP`, FLCE | GDN gated norm → `fla` |
| Qwen3.5 / 3.6 MoE | `qwen3_5_moe`, `qwen3_5_moe_text` | RMSNorm, FLCE | GDN gated norm → `fla`; takes over `swiglu`: shared-expert `Qwen3_5MoeMLP`, withholding upstream's [routed-expert swap](#routed-experts) |
| Qwen3-Next | `qwen3_next` | RMSNorm, FLCE | GDN gated norm → `fla`; takes over `swiglu`: dense + shared-expert `Qwen3NextMLP`, withholding upstream's [routed-expert swap](#routed-experts) |
| GptOss | `gpt_oss` | RoPE, FLCE | takes over RMSNorm with torch's fused `F.rms_norm` (`rms_norm_kernel="native"`): `GptOssRMSNorm` multiplies its weight in fp32 before the cast back (Gemma's casting mode); upstream applies the llama-cast `LigerRMSNorm`, a bf16-ULP deviation on every norm |
| Gemma 4 | `gemma4_text` (the `gemma4` wrapper resolves here) | FLCE | takes over RMSNorm with torch's fused `F.rms_norm` (`rms_norm_kernel="native"`: fp32 normalize and weight multiply, one cast; covers the weightless `with_scale=False` norms too). At [2048, 2816] bf16 on one B300 it runs fwd+bwd in 51 µs against LigerRMSNorm's gemma mode at 203 µs, and launches in 75 µs against 218 µs, with the same error against fp64. Takes over GeGLU too: `Gemma4TextMLP` is the dense MLP every decoder layer keeps beside its experts, so the EP layer never replaces it. Halo's fused GLU probes its activation and survives EP, where upstream's swap is forced off |

`delegates_to_upstream` makes this a build-time contract. Halo looks up the upstream applier in liger-kernel's
own registry, so if a family is ever dropped upstream, the import fails. The delegating applier re-exports
exactly the same knobs as upstream's. A withheld flag must name a role that the spec fills. If a role names a
class that upstream has already replaced, it raises at patch time instead of stacking two swaps.

Everything else the dispatch derives follows the applier that runs. That includes the `rope` and `swiglu`
defaults, which are read from its signature, and the EP fused-GLU decision below.

The shared expert is Halo's, and the routed experts never use Liger's fused MoE kernel. If upstream's `swiglu`
were let through, it would replace the routed-experts class (`Qwen3_5MoeExperts` / `Qwen3NextExperts`) with
`LigerExperts`, and for that reason both MoE specs withhold it. The flag does fuse the dense and shared-expert
MLPs that they name in `glu_mlp`. Those are adopted by every EP layer without modification, so `swiglu` is not
forced off under EP for these models.

On a 4-layer Qwen3.5-MoE with the EP layer, the loss is 6.95971 unfused and 6.95981 fused (1.4e-5 relative).
The shared-expert gradients agree at cosine 0.99947 and norm ratio 1.0065
(`tests/gpu/kernels/test_liger_family_kernels.py`).

### Routed experts

The routed experts of a MoE are never run on Liger's fused MoE kernel, `LigerExperts`.

If you have an EP layer installed, that is what they are run on ([below](#fused-glu-under-an-ep-layer)).
Otherwise, they are run on the model's own experts implementation, which is transformers' `grouped_mm` by
default.

Ling's routed experts are also fused, but by Halo and not by Liger. The model's remote code constructs them as
an `nn.ModuleList` of `BailingMoeV2MLP` / `BailingMoeV3MLP`, which is also the class that Ling's spec names in
`glu_mlp`. So when you don't have an EP layer, Halo's class swap puts them on Halo's own SwiGLU kernel
(`GluCombine.silu()`), the same kernel that the EP layer runs them on.

The MoE appliers in upstream (Qwen3 MoE, Mixtral, Qwen3-VL MoE, GLM-4V MoE, HunYuan MoE, Qwen3.5 MoE,
Qwen3-Next) replace the routed experts with `LigerExperts` when `swiglu` is enabled. Halo does not have a GPU
test that compares this kernel's input gradient on Blackwell, which was fixed in
[Liger-Kernel#1413](https://github.com/linkedin/Liger-Kernel/pull/1413), to fp32 eager experts, so it has two
rules to prevent this swap:

- The Qwen3.5-MoE and Qwen3-Next specs don't pass `swiglu` to upstream, and instead apply it to their own
  MLPs.
- If Halo doesn't wrap the MoE's experts, and the resolved applier would pass `swiglu` to upstream, then the
  dispatch forces it off at load time (`liger_routed_expert_overrides`), even if you explicitly set
  `swiglu: true` (this logs a warning). This applies to MoE at `ep_size: 1` with `use_grouped_gemm: false`,
  and to a family that doesn't have an EP layer class (Mixtral) in any configuration.

With `swiglu` forced off, the experts run transformers' `grouped_mm`. On B300, at Qwen3-30B-A3B's expert shape
(8192 tokens, 128 experts), it is 18% slower as an op than `LigerExperts`, although it is faster at small
shapes (Halo 1.1.0 or earlier). The default grouped path is not affected.

The force-off is keyed on the config having experts, not on what the upstream flag patches, and it drops the
whole flag. Llama 4 therefore loses upstream's `swiglu`, which fuses only its dense and shared-expert MLP.
GLM-4V MoE loses its `LigerExperts` swap, and with it upstream's dense, shared-expert and vision-MLP SwiGLU.
An applier is left alone if its own `swiglu` default is off (GptOss, whose upstream flag patches nothing).
When there is an EP layer, the upstream swap is inert, and the [soft EP gate](#ep--cp--tp--pp-behavior)
decides instead.

Both rules apply at both of the sites where Liger is applied, including the trainer's re-application
([below](#ep--cp--tp--pp-behavior)). `tests/gpu/kernels/test_liger_routed_experts.py` compares the
unwrapped path against eager experts in fp32.

### Fused GLU under an EP layer

When the EP layer owns the routed experts, Halo does not use Liger for their fused GLU. It uses its own fused
Triton GLU.

That is SwiGLU (`GluCombine.silu()`) or tanh-GeGLU (`GluCombine.gelu_tanh()`). Halo probes the layer's
`act_fn` to figure out which one to use, and if neither of those two kernels computes it, it falls back to the
family's eager combine. The GLU runs on the grouped-GEMM, per-expert-loop and ETP paths alike.

A single row-strided kernel pair (`halo/kernels/fused_glu.py`) serves all the combines, each of them a
`GluCombine` (`silu`, `gelu_tanh`, `clamped_silu`, `silu_then_clamp`, `gptoss`). The activation, the clamp
placement and GptOss's `up + 1` are all compile-time constants (`tl.constexpr`), and `alpha` and the bound are
runtime arguments.

If a layer stores a single fused `[gate | up]` projection, a latched `GluCombine` uses its packed form
(`GluCombine.packed`). It reads both halves in place and writes one `[..., 2M]` gradient.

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

The keys are `rope`, `cross_entropy`, `fused_linear_cross_entropy`, `rms_norm`, `swiglu`, `geglu` and
`layer_norm`. If the resolved applier doesn't have one of these in its signature, it is dropped and a warning
that names it is logged. That path then runs eager. `layer_norm` is never applied, because it is
[forced off](#supported-models) on every applier that has it in its signature.

| Kernel | Default | Notes |
|---|---|---|
| `rope` | On | Fused rotary embedding. Automatically turned off when the resolved applier's own `rope` parameter defaults to `False`, since the family's rotary (partial, mrope, YARN) then has no Liger kernel. The check is done by reading the signature of the applier, rather than a model_type list, so it also works for families that are added upstream later. Setting `rope: true` overrides the auto-off. If you do that on a Halo-spec family whose rotary Liger does not compute, it is refused with a `NotImplementedError` (`halo/model_loading/liger/applier.py`). If the applier is upstream-only, the flag is passed to it as-is |
| `rms_norm` | On | Fused RMS normalization, including a family's gated (GDN) norm where its spec declares one, so one knob turns both norm kernels on or off |
| `swiglu` | On | It is auto-off when the applier's own default is `False` (GptOss, which has no SwiGLU patch block in its upstream applier, and Qwen3-VL), and when an upstream applier's expert-FFN swap is replaced by an EP layer, which runs Halo's own fused GLU combine. A Halo spec patches the dense and shared-expert MLPs, which survive EP ([EP behavior](#ep--cp--tp--pp-behavior)). It is forced off, even when requested, when upstream's swap would reach [routed experts Halo does not wrap](#routed-experts). |
| `geglu` | On | Gemma 4. Served by Halo's spec on the always-on dense `Gemma4TextMLP`, which survives the EP layer, so it is not forced off under EP |
| `cross_entropy` | On | Keeps logits for metrics. Always Halo's scoped patch. Forced off under TP, CP and PP, and defaulted off when the config explicitly requests `fused_linear_cross_entropy` (the two are mutually exclusive; setting both explicitly raises) |
| `fused_linear_cross_entropy` | Off (On for Zaya, DeepSeek-V4, GLM-4.7-Flash and text-only Nemotron-H) | Fuses lm_head and CE so no logits are materialized. Mutually exclusive with `cross_entropy`. Forced off under TP and PP, [under a multimodal wrapper](#fused-loss-under-a-multimodal-wrapper) and on a prefix LM (PaliGemma, same section). Under CP the [Ulysses wrapper](../parallelism/context-parallelism.md#fused-head-loss) runs it instead of the model's head |

The precedence is generic defaults < per-model defaults < user keys. The only cases where the user keys lose
are the TP/CP force-offs ([below](#ep--cp--tp--pp-behavior)), the wrapper and prefix-LM force-offs, the
[routed-experts](#routed-experts) force-off and the `layer_norm` force-off, which overwrite an explicit
`true`.

The per-model defaults come from the signatures of the appliers themselves (`_PER_MODEL_DEFAULTS`). They are
derived from the spec's `flce_default`, which is only set for the four large-vocabulary families above.

Halo makes two overrides to the library defaults. It changes TRL's default `use_liger_kernel=False` to `True`
through `_TOOLKIT_DEFAULTS` in `halo/configs/parser.py`. It also reverses Liger's
`fused_linear_cross_entropy=True, cross_entropy=False`, because CE preserves the logits for metrics and works
with every trainer.

With `use_liger_kernel: false`, SFT's TRL `chunked_nll` loss type becomes `nll` ([SFT → Configuration](../training-methods/sft.md#configuration)).

### Kernel implementation

Liger's dispatcher prefers a CuTe DSL kernel over Triton for most ops on sm_90+, provided `cutlass.cute` is
importable, which it is in both images. Of the Liger entry points Halo binds, only the rotary reaches a CuTe
kernel through it. RMSNorm, the GLU MLPs and the fused loss go directly to Triton, and cross-entropy has a
CuTe kernel too, but it ranks behind Triton.

RoPE is pinned to Triton, because under `CUTE_DSL_ENABLE_TVM_FFI`, which the images set for FA4, Liger's CuTe
DSL RoPE rotates a stale buffer from the second launch of a shape at the latest, including backward. That
kernel is used for grad-carrying 2-byte calls where `bsz × heads × seq ≥ 131072` and `head_dim ≥ 128`.
`pin_liger_impls` in `halo/kernels/jit_cache.py` sets `LIGER_KERNEL_IMPL_ROPE=nvidia-triton` where Halo turns
`CUTE_DSL_ENABLE_TVM_FFI` on and at both Liger application sites, and it raises if you explicitly set another
value, either in that variable or in the legacy `LIGER_KERNEL_BACKEND_ROPE`.
`tests/gpu/kernels/test_liger_rope_repeated_calls.py` tests the bound rotary over repeated calls at Qwen3-8B's
4096-token shape, comparing against a control that runs the CuTe DSL kernel directly.

Liger's multimodal fused forwards import per-family output classes, which transformers folds into its generic
output classes. They also read `rope_deltas` off the model output, while transformers puts it on the model.

`ensure_folded_output_classes` in `halo/model_loading/liger/upstream_outputs.py` fixes both. It runs before an
upstream applier, binds each missing name to Liger's generic output class with a `rope_deltas` field, and
gives the generic model outputs a `rope_deltas` field that is `None`.

## CrossEntropy vs FusedLinearCrossEntropy

**CrossEntropy** is the default. It only swaps out the loss function, so the model still materializes the `[batch, seq, vocab]` logits, and you can still use them for your metrics (entropy, token accuracy). It works with all trainers.

**FusedLinearCrossEntropy** fuses `lm_head` with the loss, so the logits are never materialized ([measured saving](#benchmarks)). On Halo 1.2.0, it is at the same speed as CE or faster.

Qwen3-8B and Qwen3-30B-A3B at 16k are within 0.2% of CE speed, but FLCE peaks 12.5–13.2 GiB lower. gpt-oss-20b at 4k–16k is 2.4–3.4% faster with FLCE, and peaks 15–16.5 GiB lower. Qwen3.5-9B at 64k is 4.4% faster with FLCE, and peaks at 54 GiB, compared to 133 GiB with CE.

The Qwen3.5-9B pair is batch size 1 with full checkpointing and FA2 on both sides, and uses the packed rows from the [framework comparison](throughput-benchmarks.md#levers-on-packed-64k-and-128k-rows), where Halo's own cells pin FA4. The other pairs are A/B runs of the [short-context setups](throughput-benchmarks.md#short-context-at-16k-and-4k) in that comparison, and they use FA4.

With FLCE, `outputs.logits` is `None`, which disables entropy logging. It also only works with SFT, because the other trainers need the logits to calculate log-probs.

Liger's `lce_forward` defaults `skip_logits` to `self.training and labels is not None`. In eval, that means a
plain `model.eval()` forward with labels materializes the full logits in fp32. With 75k eval tokens and a
155k vocabulary (GLM-4.7-Flash), this allocates about 43 GiB, which the training step never does.

`DistributedSFTTrainer.prediction_step` handles this by injecting `skip_logits=True` when it detects a
loss-only eval batch (with labels), unless something still needs the logits to be materialized (under CP
mode, or if a subclass loss reads `outputs.logits`, or if the forward does not have a `skip_logits`
parameter).

Halo's two FLCE call sites in `halo/model_loading/liger/cross_entropy.py`, `_fused_causal_lm_loss` and
`fused_head_ce_sum`, use `resolve_flce_chunk_mem_const` to set `chunk_mem_const`. This helper picks a value
such that the post-rounding logits chunk stays within Halo's budget of 512 MiB (`LOGIT_CHUNK_ELEMENTS * 4`,
measured in the dtype of the chunk logits). If Liger's default `chunk_mem_const = 1` chunk is already larger
(for example, Nemotron-H at 131,072 tokens in bf16 is 1,024 MiB), it returns `1` and Liger's default chunk
stays. It leaves an explicit `chunk_mem_const` passed by the caller untouched.

Outside of CP, families whose causal-LM forward is provided by upstream Liger keep upstream's own chunking.
Under CP, the Ulysses wrapper scores through `fused_head_ce_sum`, which uses the 512 MiB budget.

### fp32 logits under the CE kernel

Liger's CE kernel writes into its input. On a training step it writes the gradient there
([Liger-Kernel#272](https://github.com/linkedin/Liger-Kernel/issues/272)), and when no gradient is needed it
zeroes out the rows that are labeled -100
([Liger-Kernel#1594](https://github.com/linkedin/Liger-Kernel/issues/1594)). If the logits are bf16 the kernel
gets a copy, because transformers' loss first calls `logits.float()`. If they are fp32, it gets the model's
own tensor.

The CE patch therefore also wraps `PreTrainedModel.loss_function`. When an input shares storage with a tensor
the model passed to its loss, the scoped CE scores a copy of it, in training and eval forwards alike. A
forward with labels then returns the same logits as a forward without them, so SFT's `mean_token_accuracy` and
`entropy` see the model's own values, and so does any `compute_metrics` or `preprocess_logits_for_metrics`
that reads the eval logits.

The copy is one fp32 `[tokens, vocab]` plane, which is 6.1 GiB at 8,192 tokens of Inkling-2-Mini's
200,058-token vocabulary (computed). Any forward with labels that returns fp32 logits takes it: Inkling 2,
Inkling-2-Mini, the Ling and Ring families, the [Nemotron-H composite](../models/nemotron-h.md#images) and
Nemotron-H with the fused loss off. In an fp32 run every family takes it, while bf16 logits take none.

In a training step, the copy is allocated next to the logits. Once the trainer drops the outputs it takes
their place, until the backward. In an eval forward it lives for the loss alone.

The step's peak was measured on one B300, with tiny configs that ran one row of 8,192 tokens of a
200,058-token vocabulary, twice on each side with equal values. It stayed at 54.93 GiB on Inkling-2-Mini,
whose softcap already holds three planes. It increased from 9.58 to 12.63 GiB (half a plane) on Ling 2.0, and
from 14.88 to 20.88 GiB (one plane) on Qwen3 in fp32.

## EP / CP / TP / PP behavior

For SwiGLU and GeGLU on a MoE model, Liger's MoE appliers set a fused expert FFN at class level (e.g.
`Qwen3MoeExperts = LigerExperts`), and it holds all of the experts on a single rank. But under EP layers,
`apply_ep_layers` (`halo/distributed/expert_parallel/parallelize.py`) replaces the sparse MoE block in each
layer with an `EPMoELayerBase` subclass that only contains the local shard.

The dispatch therefore sets `swiglu=False` / `geglu=False` when all four of these are true:
`ParallelismConfig.needs_ep_layers`, `has_routed_experts(model_config)`, an EP layer class is registered for
the family, and the GLU patch is upstream's.

All four are needed. `needs_ep_layers` is `ep_group_size > 1 or use_grouped_gemm`, and `use_grouped_gemm` is
on by default, so `needs_ep_layers` alone would turn off fused SwiGLU for all dense runs. There are also MoE
families that have no EP layer class, and so never get wrapped. The [routed-experts rules](#routed-experts)
apply to them instead, and for Mixtral, that means upstream's `swiglu` is forced off. Finally, a Halo spec
names the dense MLPs and the shared-expert MLPs, which are not removed when the EP layers are applied
(Qwen3.5-MoE, Qwen3-Next).

The gate is soft, so if you set `swiglu` or `geglu` explicitly in `liger_kernel_config`, it is kept, because
the swap is inert under the EP layer.

FLCE only touches `lm_head` and the loss, and neither is wrapped by EP, so RoPE, RMSNorm and CE/FLCE also stay
on under EP.

For TP, CP and PP, `cross_entropy` and `fused_linear_cross_entropy` are forced off on the model. One place
decides this, `liger_parallelism_overrides`. It also logs a warning if you explicitly enabled either one.
Under CP, a resolved `fused_linear_cross_entropy` goes to the Ulysses wrapper instead. That does not trigger
the warning, because it is removed from the patch request before the force-offs are applied.

The `lm_head` weight is sharded over the vocabulary dimension if you use TP. If you were to compute a fused CE from it, you would get a softmax over a slice of the vocabulary, and that would give you a wrong loss.

With CP and PP, the loss is not computed in the model's forward, so the model is never called with labels. The Ulysses wrapper passes `labels=None` and computes the loss itself, in a boundary-aware manner. The last PP stage does its own fp32 CE in chunks ([PP fused head](../parallelism/pipeline-parallelism.md#fused-head-and-loss-on-the-last-stage)).

That means the `skip_logits` gate on a patched head never fires, and FLCE would be reported as applied even though the full logits plane would be materialized.

Under CP, the dispatch sets a stamp instead, telling the wrapper whether FLCE resolves on for the family (`LIGER_CP_FUSED_LOSS_ATTR`: requested, or the family default, and offered by its applier). The wrapper then computes the loss using Liger's chunked fused linear cross-entropy, on the hidden states of its sequence chunk ([CP fused head loss](../parallelism/context-parallelism.md#fused-head-loss)).

This stamp is run state, like the applied config, and no [exported `config.json`](../reference/checkpoints.md#exported-configjson) carries either.

`cross_entropy` is also forced off, since the upstream appliers patch `torch.nn.functional.cross_entropy`
process-wide, and the external loss calls that function.

Halo's own [scoped patch](#supported-models) is forced off in the same way.

The GRPO trainers only get a warning, not a force-off. They calculate the per-token log-probs for the
objective outside of the model's forward, and they never pass `labels` to the forward, so applying FLCE
(either explicitly, or via a [per-model default](#configuration)) is numerically neutral, but doesn't save
anything.

The load-time patch doesn't know which trainer will be used. Re-applying it at construction time wouldn't
unpatch `lce_forward`. For that reason, trainers that declare `POLICY_GRADIENT_LOSS` warn at construction
time, and point you to `use_chunked_grpo_logprobs`, which removes the plane there. See
[Online GRPO](../training-methods/grpo/online.md#chunked-log-probs) and
[Offline GRPO](../training-methods/grpo/offline.md#chunked-log-probs).

Liger is applied in two places: once at model loading, and again by `DistributedTrainerMixin`
(`halo/trainers/distributed_trainer.py`), which re-sanitizes the train-time `liger_kernel_config` before HF
Trainer can re-apply it on the wrapped model. A filter in only one of these places would get undone by
whichever runs second, so both use the same sanitizer, `sanitize_liger_config`.

The dispatch records the effective applied config on `model.config`. After a `load_distributed_model` load,
and after a direct `from_pretrained` whose config went through `apply_liger_kernel` (the GPU benchmarks),
`finalize_liger_after_direct_load` (`halo/model_loading/liger/dispatch.py`) reads that config. If FLCE is
applied, it leaves `use_liger_kernel` on and pins `liger_kernel_config` to the applied dict, so TRL re-applies
the same patch and its entropy guard knows that the logits are `None`. Otherwise, it turns the flag off.

After that, HF Trainer applies Liger again, this time through liger-kernel's own registry. It runs only the
applier registered for the model's own `model_type`, and that applier's defaults fill in every flag that is
omitted. For that reason, every config that gets re-applied (this pinned dict and the trainer mixin's
re-sanitized one) turns off each flag of that applier that the Halo applier does not hand upstream
(`trl_reapplication_config`).

Otherwise, the instance patch from upstream would put its llama-cast norm over GptOss's Gemma-cast one, its
GeGLU over Gemma 4's Halo-fused dense MLP, `LigerExperts` over the routed experts of the Qwen MoE families, or
its norm swap and fused head over DeepSeek-V4's. If a model is loaded outside of Halo's loaders, it runs those
roles eager.

In every mode, DPO and KTO turn off TRL's `use_liger_kernel` when they are constructed, because TRL's chunked
log-prob path refuses the router aux loss, and the DPO one also skips the family's head transform
([DPO](../training-methods/preference/dpo.md)). The model-level kernels stay on, but in single-process DPO you
lose the memory saving of that loss path.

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
