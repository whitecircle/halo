# PEFT (LoRA) Fine-Tuning

LoRA trains small rank-decomposed adapter matrices while the base model stays frozen, so the frozen parameters
need no optimizer states.

It works with DDP/FSDP, EP, attention-only CP, pure ETP and dense SFT with pure TP (DP=1), while EP+TP and PP reject it. QLoRA works only with DDP/FSDP and attention-only CP on dense models. See [Parallelism compatibility](#parallelism-compatibility) for the full matrix and the reasons. Dense Qwen3.5/3.6 hybrid CP2 SFT rejects adapters and quantized weights ([dense hybrid SFT](../parallelism/context-parallelism.md#dense-hybrid-sft)). Under EP, LoRA is applied to both attention (via PEFT) and the MoE experts (via native grouped adapters).

Offline GRPO under CP is full fine-tuning only and rejects every adapter shape, but SFT and SMPO keep
their CP adapter support. Most other configurations accept adapters, except for a random-weight SFT run
(`init_from_scratch`) ([Pre-training](../training-methods/pretraining.md#random-initialization)). The
embedding trainer accepts LoRA and DoRA, but not QLoRA
([Embedding — PEFT / LoRA](../training-methods/embedding.md#peft--lora)).

## Supported methods

Halo uses the [PEFT library](https://github.com/huggingface/peft) (pinned 0.22.0). LoRA is the only method with tested
parallelism support. Other PEFT methods (AdaLoRA, Prompt Tuning, (IA)3) are reachable through a custom `peft_config`
but are untested with parallelism. AdaLoRA and (IA)3 layers are refused at construction wherever an out-of-place fold
runs (the weight-sync trainers, embedding LoRA, `merge_expert_lora_on_save`), because the fold only handles plain LoRA
and DoRA ([Online RL](#weight-sync-to-the-rollout-server-in-online-rl)).

| Method | Enable | Notes |
|---|---|---|
| LoRA | `use_peft: true` | Default low-rank adaptation |
| QLoRA | LoRA + BitsAndBytes 4-bit/8-bit base | LoRA on a quantized base |
| DoRA | `use_dora: true` | Weight-decomposed (magnitude + direction). Attention only — **rejected** alongside expert projections, which have no grouped DoRA |
| rsLoRA | `use_rslora: true` | `alpha/sqrt(r)` scaling, for high ranks. Applies to attention *and* native expert adapters |

## Configuration

Fields come from TRL's `ModelConfig` and are converted to a `LoraConfig` via `get_peft_config()`:

```yaml
use_peft: true
lora_r: 64                    # Rank (TRL default 16)
lora_alpha: 128               # Scaling factor (alpha/r applied to adapter output)
lora_dropout: 0.05
lora_task_type: CAUSAL_LM     # CAUSAL_LM | SEQ_CLS | FEATURE_EXTRACTION
lora_target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
```

`lora_target_modules` is tri-state. Unset (`None`) uses PEFT's own per-architecture table, which the exclusion below
does not scan. That table adapts only `q_proj`/`v_proj` on most families it lists (Qwen3, Llama, Mistral), the language
model's `q_proj`/`v_proj` on Gemma 4, and the four attention projections on Nemotron-H. PEFT raises
`Please specify target_modules` on a family it does not list, so name the modules there. A populated list selects those
modules. To train expert LoRA alone, list only expert projections. Halo removes those names from the list before PEFT
sees it ([MoE models](#expert-targets-and-fully-trained-modules-on-moe-models)), and the emptied list disables attention
PEFT. Writing `lora_target_modules: []` yourself names no modules and is rejected, because with no adapter to create the
run would full-finetune at the LoRA learning rate.

The spelling decides how a target matches. A list matches modules at any depth: `[o_proj]` adapts every module
whose path is `o_proj` or ends in `.o_proj` (whole trailing segments, so `[proj]` does not reach `o_proj`). A
bare YAML string is PEFT's own spelling, `all-linear` or a regex fullmatched against each full module path
(`'.*\.0\.self_attn\.o_proj'`), so a bare `o_proj` matches nothing. The command line always gives a list
(`--lora_target_modules=o_proj` names the module), so a regex has to go in the YAML. A list entry that spells a
regex (`\ * + ? ( ) [ ] { } | ^ $`) is refused at parse time, `use_peft: false` included. PEFT compares list
entries to paths verbatim, so it would match nothing, which is easy to miss beside an entry that does match.
TRL's `ModelConfig` collapses a one-entry list to its bare entry, but `ModelArguments`
(`halo/configs/script_arguments.py`) keeps it a list. `build_peft_config` converts `[all-linear]` to PEFT's
bare-string sentinel. A lone expert projection (`[experts]`, or a bare `experts`) still goes to the expert peel.

### Targets PEFT cannot adapt

A stock LoRA adapter decomposes the matched module's own weight and adds the delta to that module's
output, so it can't be applied to two module shapes:

| Shape | Example | Without the exclusion |
|---|---|---|
| A wrapper holding its weight in a child module | Gemma 4's `Gemma4ClippableLinear`, the vision and audio towers' projections; Inkling 2's decoder attention projections (`Inkling2QueryProjection`, `Inkling2KeyValueProjection`, `Inkling2GatedOutputProjection`), which keep it in `linear` | injection raises `Target module ... is not supported` |
| A layer subclass computing something other than its base layer's affine map | DeepSeek-V4's grouped `o_a_proj`, whose block-diagonal output is one group wide | the delta has the wrong width and the first forward raises |

You can reach both with an ordinary target list, since target names are matched by suffix over the whole module
tree and a multimodal tower is matched by the language model's `q_proj`…`o_proj` spelling. `all-linear` also
reaches the second, since it covers every `nn.Linear` subclass a family defines, and it adapts a wrapper's inner
`linear` directly.

`build_peft_config` (`halo/model_loading/parallel/peft_setup.py`) scans the live model with PEFT's own matcher and
puts those modules in the `LoraConfig`'s `exclude_modules`. It lists them by full path, so an identically named
leaf elsewhere keeps its adapter. PEFT also matches an entry as a dotted suffix. A warning gives the count and one
example path per reason. For a wrapper it also names the child to target, when that child is `linear` or the
wrapper's only weight holder (`o_proj.linear` on Inkling 2). A container of several projections, such as `mlp`,
gets no child named. If the exclusion leaves no adaptable target at all, the run is rejected, since it would train
nothing or, when native expert adapters are live, train without the attention half. The verdict is agreed across
ranks, because a rank whose probe faulted would otherwise adapt a different parameter set and surface only as a
hang.

The two shapes are told apart structurally. A wrapper has no parameters of its own, and a subclass that overrides
`nn.Linear.forward` is measured once per class and geometry against `F.linear`'s output shape. The low-precision
compute drop-in and a quantized base change only how the map is computed, so they keep their adapters. A module
of a type PEFT has no adapter layer for at all (Inkling's `rel_logits_proj`) is matched by no recipe's names and
still raises PEFT's own `Target module ... is not supported` when named. The exclusion is saved into
`adapter_config.json`, so reloading the adapter onto the same base loaded through the same class reproduces the
same injection. The merge tools pick that class off the adapter's keys ([Merging adapters](#merging-adapters)).
Resume rebuilds the exclusion from the live model and reads that file only for its scaling check. An exclusion
found on the context-parallel wrapped tree is written in the plain module spelling, as the adapter's tensor keys
already are, so a plain reload and the merge tool honor it. The live config keeps the wrapper's spelling for the
wrapped model.

A tower whose projections are plain `nn.Linear` (CLIP, SigLIP or Pixtral style) is not affected and keeps its
adapters. On text-only data those adapters receive no gradient and stay at their zero initialization, so they
cost optimizer state and nothing else. On an image row they train under
either checkpointing mode, at the cost of recomputing the tower in the backward
([Tower blocks](../parallelism/data-parallelism.md#tower-blocks-under-reentrant-checkpointing)).

A mistyped target that matches a container rather than a leaf (`mlp` on Qwen3) drops out of the injection
with that warning, so the run trains the targets that did match. Check the excluded count in the warning.

### Hyperparameters

- **Rank (`lora_r`):** 8–32 for 1B–3B, 32–96 for 7B–14B, 64–384 for 27B+. With a tuned learning rate,
  performance is largely rank-independent; rank matters most when the learning rate is off.
- **Alpha:** `alpha = rank` (conservative) or `2 * rank` (aggressive). For rank ≥ 64, prefer `use_rslora`.
- **Target modules:** all-linear on a dense model or on stock experts (`use_grouped_gemm: false`). On EP layers it
  never reaches the expert banks, which are parameters. A linear layer inside an EP layer, such as a shared expert
  built of linear layers, would get a PEFT layer, and the trainer refuses that at construction
  (`reject_peft_lora_in_ep_layers`). On a model with EP layers, name attention and expert projections explicitly
  (see [MoE models](#expert-targets-and-fully-trained-modules-on-moe-models)).
- **Learning rate:** higher than the same run's full fine-tune on SFT and GRPO. The shipped SFT recipes start at `1e-4`, and the
  code-contests recipes run `3e-6` against `2e-7`.
- **Dropout:** honored on SFT. The preference, reward and offline-GRPO trainers run TRL's
  `disable_dropout_in_model` after the adapter wrap under `disable_dropout`, which zeroes PEFT's
  `lora_dropout` along with the model's own, for reference-vs-policy determinism. A warning fires if a
  configured dropout was zeroed. Set `disable_dropout: false` to keep it. Online and async GRPO zero
  dropout, `lora_dropout` included, regardless of `disable_dropout`. If you leave `lora_dropout` out,
  TRL's 0.05 default applies, so set `lora_dropout: 0.0` for no dropout.

| Trainer | Full-FT band | LoRA start |
|---|---|---|
| SFT | `2e-6` – `2e-5` | `1e-4` |
| SMPO / DPO | `5e-7` – `5e-6` | `5e-7` (the two shipped DPO LoRA recipes) |
| GRPO | `1e-6` – `5e-6` | `3e-6` (the shipped LoRA code-contests recipes under `examples/grpo/environmental/`; the two Inkling 2 exam-QA LoRA recipes run `2e-5`, the Qwen4 and Muse Spark LoRA recipes `1e-5`) |

LoRA does not change the effective-batch formula
([SFT](../training-methods/sft.md#learning-rate-and-global-batch-size)).

`examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml` is a ready config. Its `-qlora` counterpart adds
`load_in_4bit: true` and `use_bnb_nested_quant: true` over TRL's default `bnb_4bit_quant_type: nf4`.

## Expert targets and fully trained modules on MoE models

MoE experts are fused `nn.Parameter` tensors (`GptOssExperts.gate_up_proj` / `down_proj`, and the equivalents on
other families), not `nn.Linear`, so PEFT's `all-linear` cannot reach them. On gpt-oss it resolves to the
attention `q/k/v/o_proj` only. Name the expert projections explicitly instead. `split_expert_lora_targets`
(`halo/model_loading/parallel/peft_setup.py`) pulls those entries out of the list and passes them to native
grouped-LoRA built inside each EP layer (`_init_expert_lora` in
`halo/distributed/expert_parallel/moe_layer/expert_lora.py`), while the remaining attention names stay on stock
PEFT.

| `lora_target_modules` entry | Requests |
|---|---|
| `gate_proj` / `up_proj` / `down_proj` | that logical projection |
| `gate_proj_gmm` / `up_proj_gmm` | the same, in the grouped-GEMM storage spelling |
| `gate_up_proj` | the fused gate+up projection |
| `experts` / `mlp.experts` | all three expert projections |

Each entry names a logical projection, and the family's storage decides which adapters to build, one per
stored 3-D expert tensor that any requested projection touches.

Every family except Qwen3, Bailing, Nemotron-H and grouped-GEMM GptOss (below) stores the fused `gate_up_proj`.
Asking for `gate_proj` alone there adapts the whole `[E, H, 2M]` tensor, so gate and up share one rank-`r`
subspace. On the separate-storage layouts, it adapts gate alone, with its own rank `r`. Nemotron-H's experts
store only `up_proj` and `down_proj`, so a gate-only request builds no adapter and raises
(`reject_unrealized_expert_lora`).

`lora_r` must be a multiple of 8. The grouped GEMM reads the adapter's rank dimension as a stride, which must
span a multiple of 16 bytes (`GROUPED_MM_STRIDE_ALIGNMENT_BYTES`). The adapter GEMMs run at the activation
dtype, bf16 at the narrowest, whatever the experts are stored in. The EP layer refuses any other rank as it
builds the adapters, since otherwise the first expert matmul would fail with
`strides should be multiple of 16 bytes`.

GptOss picks its layout at runtime. With grouped-GEMM (SM90+, the default) it stores
`gate_proj_gmm` and `up_proj_gmm` separately, and without it one fused interleaved tensor. The same YAML therefore
yields a different adapter on each, and resume across that switch is refused.

The peel is by name, not by module type, so `gate_proj`, `up_proj` and `down_proj` also match the plain
`nn.Linear` MLPs of a hybrid MoE, including its dense prefix layers (`first_k_dense_replace`) and shared
experts, which neither half adapts once the name is peeled. A warning names what was peeled.

There is no supported route for shared-expert LoRA under EP. If you use a generic name it is peeled, and if
you use an explicit one (`shared_experts.down_proj`), PEFT wraps a Linear inside the EP layer and
`reject_peft_lora_in_ep_layers` rejects it.

Do not set TRL's `lora_target_parameters` on an MoE model. It is rejected on any model with EP layers
(`ep_size > 1` or the default `use_grouped_gemm`), no matter what it targets, so even an attention-only run
is rejected. It is PEFT's own mechanism for fused `nn.Parameter` experts, and it wraps the module owning
the parameter, which sits above the EP layer and so escapes both EP validators.

PEFT also adds such parameters on its own, on a family whose checkpoints transformers v5 converts (Qwen3 MoE,
Qwen3-Next, GLM-4 MoE Lite and Cohere2 MoE in the roster). There, its wrap rewrites a regex or `all-linear` target into
`target_parameters` on the fused experts and the router, and it resolves a regex to bare leaf names, which reach every
layer. `build_peft_config` runs that rewrite on a copy. Where the rewrite would change what the target adapts, it gives
PEFT the module paths the target matches as written (`resolve_lora_target_modules`), so the wrap adapts the modules the
target names and no parameter. A list that names one projection of a fused pair (`gate_proj` without `up_proj`), which
PEFT refuses, adapts the modules it names the same way. A list that names no module, only the fused experts, is refused
with an error that gives the routes that train them. A target that names the router or a fused-expert module itself is
refused, because PEFT turns it into a parameter even as a path. Train the router through `lora_modules_to_save` and the
experts through their projection names. Under EP, `reject_peft_lora_in_ep_layers` also refuses a tuner layer wrapped
around an EP layer.

PEFT shortens a list of 20 or more targets to the shortest suffixes that no other module shares, so on a full-size
model the saved `adapter_config.json` holds leaf names again. PEFT's own load (`PeftModel.from_pretrained`) rewrites
those, and it also widens a saved pattern to its leaf names. On Qwen3-Next, GLM-4 MoE Lite and Cohere2 MoE these can
include a shared expert's or dense layer's `gate_proj`, `up_proj` or `down_proj`. The load then raises for
`gate_proj` or `up_proj` named alone, and otherwise also wraps the fused experts at zero
([peft#4253](https://github.com/huggingface/peft/issues/4253)). Halo's merges and a resume load only the adapters the
run trained ([Merging adapters](#merging-adapters)).

Weights PEFT can't LoRA are **full-trained** through `lora_modules_to_save`, which trains a copy of the whole weight.
These are `embed_tokens` (an `nn.Embedding`), `lm_head` (excluded by `all-linear`) and the MoE `router` / `gate`.
PEFT matches each entry against whole module names, so `gate` takes the router alone. On Qwen3-Next, Qwen3.5 MoE and
Qwen3.8-Flash-Next, list `shared_expert_gate` as well to train it. An adapter whose saved `gate` entry also matched
`shared_expert_gate` by suffix holds copies of both. The layout check refuses its resume until the run names
`shared_expert_gate` too, and the in-memory merge refuses it until `adapter_config.json` does
([Merging adapters](#merging-adapters)). An expert-only run builds no `PeftModel`, which would leave those modules
frozen, so `lora_modules_to_save` raises there. Add an attention target, or drop the field.
`unfreeze_layers_patterns` and `freeze_layers_patterns` (`halo/model_loading/parallel/freeze_patterns.py`) are also
refused on any adapter run (attention LoRA or native expert LoRA). Such a run freezes every base parameter and trains
only the adapters, so a pattern would select nothing. Use `lora_modules_to_save` for a fully trained module.

### Router training under EP

Every family absorbs its router/gate into the EP module except Gemma4, whose router is a sibling module the
wrapper never owns. EP modules are FSDP-ignored, so gradients are DP-averaged by a hook that the EP layer
registers at construction on the original router parameter. The hook never sees the trainable copy that
`modules_to_save` creates.

`EPMoELayerBase.reattach_dp_average_grad_hooks` re-attaches the hook to the live copy automatically, so
`router` in `lora_modules_to_save` stays DP-consistent in every EP mode. The ep1 FSDP-sharded path
(`fsdp_shard_ep1_experts`) and the multi-node deferred sweep already cover it.

`modules_to_save` on any other EP-internal submodule is unsupported.
`reject_unsynced_trainable_params` raises and names any trainable parameter left inside an EP module with
no gradient sync, which would otherwise drift across DP ranks. Its sibling
`reject_peft_lora_in_ep_layers` (`halo/trainers/parallelism/adapter_rules.py`) rejects stock-PEFT LoRA layers placed
inside EP modules.

### gpt-oss LoRA under EP

```yaml
lora_target_modules:            # attention → PEFT; expert projections → native grouped-LoRA
- q_proj
- k_proj
- v_proj
- o_proj
- gate_up_proj                  # fused gate+up expert projection
- down_proj
lora_modules_to_save:           # full-trained (PEFT can't LoRA these)
- embed_tokens
- lm_head
- router                        #   DP-sync hook re-attached automatically under EP
```

`examples/grpo/environmental/gptoss/vllm/gptoss-20b-code-contests-lora-ep4.yaml` is a full
Environmental-GRPO version, with the router left frozen.

Under FSDP, `get_peft_model` upcasts adapters (and `modules_to_save` copies) to fp32. FSDP2 requires a uniform dtype
per shard group, so `_cast_peft_params_to_compute_dtype` casts trainable fp32 PEFT parameters to the compute dtype
before wrapping (to fp32 instead under `fp32_non_ep_params`). EP parameters are excluded by identity, before the
dtype test, so a deliberately-fp32 router or expert is not downcast (which would negate `fp32_router` /
`fp32_experts`). They are FSDP-ignored unless FSDP2 manages the ep1 experts (`fsdp_shard_ep1_experts` at
`ep_group_size == 1`), in which case an fp32 router copy takes a shard group of its own
([Data Parallelism](../parallelism/data-parallelism.md#fsdp2-strategy-by-mode)).

## Parallelism compatibility

| Mode | LoRA | QLoRA | Target restriction | Notes |
|---|---|---|---|---|
| DDP / FSDP | Yes | Yes | None | Standard path; QLoRA on a MoE needs `use_grouped_gemm: false` ([QLoRA](#quantized-training-qlora)) |
| HSDP | Yes | No | None | Pure DP or CP only, so expert adapters train at `ep_size: 1`; every replica starts from the first one's adapters ([HSDP](../parallelism/data-parallelism.md#hsdp-hybrid-sharded-data-parallel)). QLoRA rejected: `use_hsdp` is refused under QLoRA, which skips FSDP2 ([QLoRA](#quantized-training-qlora)) |
| EP | Yes | No | Attention + experts | Attention via PEFT; expert FFNs via native grouped adapters. QLoRA rejected: EP loaders materialize plain de-quantized weights, losing `Params4bit` |
| CP | Yes* | Yes* | None | *Attention-only CP supports adapters, but [dense Qwen3.5/3.6 hybrid CP2 SFT](../parallelism/context-parallelism.md#dense-hybrid-sft) rejects both LoRA and QLoRA. CP shards the sequence, not the weights, so supported adapters stay replicated, and standard `from_pretrained` preserves `Params4bit`. QLoRA is only for attention-only CP on a **dense** model: an MoE takes the grouped-GEMM loader, which rejects a quantized base |
| TP | Dense SFT only | No | Ordinary colwise/rowwise linear adapters | Native PEFT TP factors on a pure TP mesh with DP=1 require `lora_dropout: 0.0` (omitting it uses TRL's rejected 0.05 default); other trainers, MoE, and quantized bases remain rejected |
| EP+CP | Yes | No | Attention + experts | Both active |
| EP+TP | **No** | No | — | Both adapter kinds rejected; native TP LoRA is dense SFT with DP=1 only |
| ETP | Yes | No | Attention only | Expert adapters rejected at config time by `ParallelismConfig` (`expert_tp_size > 1` gives the replicated adapter half a partial, never-synced gradient) |
| EP+ETP | Yes | No | Attention only | Expert adapters rejected at config time, as under ETP |
| PP | **No** | No | — | Rejected, as a `peft_config` or an already PEFT-wrapped model, since the adapter save and resume are not stage-aware ([PP rejected combinations](../parallelism/pipeline-parallelism.md#rejected-combinations)) |

**EP.** The expert names [above](#expert-targets-and-fully-trained-modules-on-moe-models) use **native grouped
LoRA**, which stores grouped `[E_local, K, r]`/`[E_local, r, N]` adapters next to each expert weight. These are
applied in the grouped-GEMM compute and are gradient-synced across the EP group like the experts themselves. `lora_B`
is zero-initialized so the initial delta is zero. The frozen base experts remain bf16.

By default, the save writes a standalone adapter. Set `merge_expert_lora_on_save: true` to instead write
a servable HF checkpoint with the delta merged into the base, keeping the unmerged adapter next to it
for resume ([Merging adapters](#merging-adapters)).

**TP / EP+TP.** Native PEFT LoRA runs for dense SFT only, on a pure TP mesh with DP=1. Colwise and rowwise linear
adapters use PEFT's TP-aware factors and forward path. Halo validates the live layout before training and keeps
DTensor and plain adapter parameters in separate optimizer groups. Adapter-only checkpoints can be restored under
the same TP layout, and saved adapters remain portable to an unsharded base. Non-default initializers, quantized
bases, unsupported adapter options, MoE, EP+TP and every non-SFT trainer are rejected by `reject_lora_under_tp`
(`halo/trainers/parallelism/adapter_rules.py`). Native grouped expert adapters are also rejected under TP, and
expert adapters with `expert_tp_size > 1` are rejected at config time.

### Adapters must train

`verify_adapters_trainable` (`halo/model_loading/parallel/peft_setup.py`) runs at trainer construction on the PEFT
wrap, before any mode wraps the model, so it covers every mode. It raises when a tuner layer holds no trainable
parameter for an adapter that is meant to train (an active adapter whose config is not `inference_mode`). It counts
every tensor in the layer's `adapter_layer_names` (`lora_A`/`lora_B`, `lora_embedding_*`, `lora_magnitude_vector`,
other tuners' own). It reads live `requires_grad` and holds no collective, since every rank builds the same wrap and
raises alike.

PEFT's wrap only leaves trainable the parameters whose `named_parameters()` name is under a tuner layer's
`named_modules()` name. `UlyssesModel`'s names omit the `original_attention` level, so under CP the wrap leaves every
adapter frozen ([peft#4181](https://github.com/huggingface/peft/issues/4181)). The native expert adapters sit in no
tuner layer, so a mixed run's wrap freezes them too. Before the check, construction marks the native expert adapters
trainable again (`apply_expert_lora_trainability`). Under `UlyssesModel` it does the same, through PEFT's own
`set_requires_grad`, for every tensor held by an active adapter that trains, except the weights its variant keeps
frozen (`apply_cp_adapter_trainability`).

## Measured cost

Both tables were measured on the Blackwell image, Halo 1.1.0 or earlier.

The dense runs train Qwen3-8B on 1× B300 (SM103) with `DistributedSFTTrainer`, AdamWBF16, Liger, FA4 and gradient
checkpointing. They run at sequence length 16384 and batch 1, for 10 steps with 3 warmup.
[Liger → Benchmarks](liger-kernels.md#benchmarks) has full fine-tuning at this shape.

| Config | Trainable | tokens/s/GPU | Peak memory |
|---|---|---|---|
| LoRA r=64, attn only | 61M (0.7%) | 18,897 | 34.3 GiB |
| LoRA r=64, all linear | 175M (2.1%) | 16,203 | 35.0 GiB |
| QLoRA r=64, all linear (NF4 base) | 175M (2.1%) | 15,410 | 25.3 GiB |

Attention-only is 18% faster than full fine-tuning (15,966) and uses about half the memory. All-linear is about 14%
slower than attention-only, since adapter matmuls run on every MLP layer. Throughput does not change with rank
within a variant (attention-only is about 18.8k and all-linear is about 16.0k at r=16, 64 and 128), because the
frozen base's forward and backward dominate the step. Only memory grows with rank.

QLoRA saves about 10 GiB more than bf16 all-linear LoRA, at a cost of about 5% lower throughput. It is useful if
you need to fit onto a smaller GPU, since plain LoRA at this shape needs about 34 GiB even at the minimum rank.

The MoE runs use the same setup on 8× B300 with `gpt-oss-20b` (32 experts, top_k=4) at `ep2`, sequence length 4096
and r=64. [Throughput Benchmarks → 1.2.0 against 1.1.0](throughput-benchmarks.md#120-against-110) has full fine-tuning
at this shape on Halo 1.1.0.

| Config | Trainable | tokens/s/GPU | Peak memory |
|---|---|---|---|
| LoRA r=64, attn only (PEFT) | 32M (0.28%) | 16,166 | 29.6 GiB |
| LoRA r=64, experts only (grouped) | 425M (3.60%) | 17,002 | 31.9 GiB |
| LoRA r=64, attn + experts | 457M (3.86%) | 14,316 | 32.0 GiB |

Under EP, every LoRA variant peaks at 30–32 GiB, against 79.0 GiB for full fine-tuning at this shape (batch 1),
because the frozen base needs no gradients or optimizer state. Every variant also runs faster than full
fine-tuning's 12,121 tok/s/GPU. Experts-only is 5% faster than attention-only, because the grouped expert adapters
fold into the grouped-GEMM compute. Attention and experts together are slower than either alone.

On `qwen3-30b-a3b` (128 experts) at `ep2`, experts-only r=64 is 9.39% trainable at 9,894 tok/s/GPU and
46.7 GiB. At batch 1, throughput (tok/s/GPU) varies by ±10% from run to run.

## Reference model handling

Non-CP offline GRPO and Async GRPO with Environments both call `disable_adapter()` to get reference log-probs from the
frozen base, avoiding a second model copy. Under EP, the mixin patches this context (`install_ep_aware_disable_adapter`)
so that the native EP expert adapters are also reverted, giving the frozen base for both adapter halves. The patch also
covers TRL's `use_adapter(None)` for online GRPO, DPO and KTO.

PEFT clears `requires_grad` on the adapters when `disable_adapter()` enters and restores it at exit. If a reference pass
is the first forward after an FSDP2 reshard (online GRPO at `beta > 0` with no old-logps recompute), it enters on the
sharded parameters and exits on the unsharded copies the forward registered. PEFT compares the registered parameters
across the context, and where they changed, it reshards every FSDP2 module inside the `PeftModel` and re-enables the
adapters, so the flags land on the sharded parameters (huggingface/peft#3839, #3938). The trainer shards the `PeftModel`
itself as the FSDP2 root, so this reaches every group. A wrapper applied above the `PeftModel` becomes the root instead.
PEFT does not reshard that root, and ZeRO-2 leaves it gathered after a forward, so under ZeRO-2 construction refuses
that layout when an adapter tensor sits in the root group (`reject_peft_model_below_fsdp2_root`). Such a tensor is a
LoRA or `modules_to_save` copy on `lm_head`, or the token delta a tied embedding and head share. The wrap keeps that
delta in the root group, like every tensor reachable under two names. Attention adapters sit in the decoder layers'
groups, and an untied embedding's adapters in the backbone's. Both are inside the `PeftModel`, so they pass. ZeRO-3
passes as well, because it reshards the root after its forward.

An explicit reference model (DPO, KTO, self-distillation's KL `reference_model`) is never parallelized. Under EP or TP
it is a whole dense replica on every rank, and Halo warns about this without refusing it. LoRA with the adapter
disabled, or precomputed reference log-probs, avoids it. An expert-only LoRA run does not build a `PeftModel`, so
nothing switches its adapters off. In that case, DPO and KTO need `precompute_ref_log_probs`, and offline GRPO loads a
frozen base `ref_model`. See [DPO → Reference model](../training-methods/preference/dpo.md#reference-model) and
[Offline GRPO → Reference model](../training-methods/grpo/offline.md#reference-model) for the details per trainer. SMPO
does not use a reference model.

On online and async GRPO, `beta != 0` holds a frozen reference when no adapter wraps the model, as in a full fine-tune
or an expert-only LoRA run, which builds no `PeftModel`. The script loads the base the same way the policy loads, and
the trainer passes it to TRL instead of the fp32 copy TRL would build
([Online GRPO](../training-methods/grpo/online.md#grpo-objective-for-verifiable-rewards)). This is an unparallelized
replica per rank, and it is refused before it loads if it exceeds half the free GPU memory or 80% of the node's
available host RAM across its ranks. Add an attention LoRA target (it wraps the model, and the disabled adapter is the
reference) or set `beta: 0` to hold no reference.

## Weight sync to the rollout server in online RL

Online GRPO uses a separate vLLM [rollout server](../infrastructure/rollout-servers.md#weight-sync).
Async GRPO with Environments can also use SGLang. In environmental GRPO,
[`rollout_adapter_sync`](../infrastructure/rollout-servers.md#adapter-sync) serves LoRA adapters on SGLang.
On vLLM it supports Inkling-2-Small and Inkling-2-Mini. Mini takes attention adapters only.

Otherwise each NCCL weight sync forwards every base weight with its adapter folded in, under base-model parameter
names (PEFT prefixes stripped, `lora_*` parameters skipped). Without the fold, the server would generate from the
un-adapted base.

The fold is out of place, one tensor at a time, as the sync sends it (`lora_folded` in `halo/models/peft_adapters.py`,
`lora_folded_data` in `halo/distributed/lora_fold.py`). It adds the delta PEFT computes to the base at fp32, for Linear,
Embedding, Conv and `target_parameters` layers, with `lora_bias` and DoRA, then rounds the sum to the base's dtype
([Rounding a merge](#rounding-a-merge)). DoRA's row scale, magnitude over norm, is taken in the dtype the training
forward takes it in, the adapter's: at bf16 an untrained adapter scales by exactly 1, where an fp32 norm would rescale
the base. An `fp32_non_ep_params` run's exported adapter stores its magnitude at bf16, so a merge of the export takes
the norm at bf16 too. A row's scale then differs from the run's by about 0.25% on average and up to 0.9% (simulated on
CPU).

The frozen base is never written. PEFT's in-place merge followed by its unmerge would not give it back, since in bf16
`(w + d) - d` misses `w` by a rounding step wherever the two roundings do not cancel.

Under FSDP2 every rank gathers the base and the adapter and folds whole tensors, since a delta summed across shards
would round with the rank layout. The fold holds one tensor's temporaries at a time. On a GPU they peak at about 3 times
its bf16 size, or 10 with DoRA: 3.5 and 11.6 GiB for a LoRA on a 1.16 GiB head. On the CPU a plain fold peaks at about 5
times. A push of a policy of Qwen3-8B's shape with LoRA on every linear layer takes 1.2 s, or 1.4 s with DoRA (two
B300s, no server).

A PEFT layer the fold does not cover (LoRA on `nn.MultiheadAttention`, trainable tokens, quantized LoRA, a variant other
than DoRA, a grouped conv, `lora_bias` on a layer with no bias) is refused when the trainer is built. So is a LoRA on
either half of a tied embedding pair ([Tied embedding pairs](#tied-embedding-pairs)). A PEFT adapter on a tensor the
sync's dense push does not send is also refused, as only that push folds PEFT adapters. Such a tensor is an EP layer's
expert weight, which takes native expert LoRA. Each sync checks the layers again before it streams, and the targets as
its dense push ends.

Both trainers share this path (`gather_and_send_weights` in `halo/trainers/grpo/rollout/weight_push.py`),
which also folds in the EP / FSDP2 / TP gathers; the fold is a collective on all ranks under FSDP2.

### Rounding a merge

Early in a run a LoRA update is smaller than half a bf16 step for most weights, so rounding `base + delta` to the
nearest value gives back the base there, and a GRPO server samples from a policy that lags the trained one. A merge of
the layers the fold covers therefore rounds to bf16 stochastically (`round_by_position` in
`halo/optimizers/stochastic_rounding.py`): up or down with odds that keep the value on average. The noise depends only
on the weight's name and its position in the whole tensor. Repeated pushes, every rank layout, the merge-on-save and
both modes of `merge_peft_adapters.py` therefore round alike, and a plain LoRA whose delta is zero keeps the base bit
for bit, as an untrained bf16 DoRA does. An fp32 or fp16 target takes the nearest value.

Both roundings against the exact merge, for a rank-64 LoRA on Qwen3-0.6B (supervised, GSM8K answers, learning rate 3e-6,
one B300). The first column is how much of the update the nearest rounding keeps: the merged change projected on the
exact one. Stochastic rounding keeps all of it. The KL is from the exact merge's next-token distribution on held-out
answers:

| Updates | Update kept, nearest | KL, nearest | KL, stochastic |
|---|---|---|---|
| 1 | 2% | 0.00029 | 0.000003 |
| 5 | 7% | 0.0039 | 0.000007 |
| 30 | 29% | 0.020 | 0.000016 |
| 100 | 57% | 0.012 | 0.000020 |
| 300 | 73% | 0.0044 | 0.000017 |

- **Noise.** A single weight lands further from its exact value than with nearest rounding: about 1.4 times as far (root
  mean square) once the update is half a bf16 step or wider, and more on smaller updates, where the noise exceeds the
  update itself (11 times after the first update above). It averages out in the matrix products.
- **Push against export.** A plain merge on a B300 and one on the CPU gave the same weights (4096 x 4096, rank 64, four
  update sizes). Another order of the fp32 sum moves fewer than 1 in 1,000,000 weights by one step where the typical
  update is about one bf16 step, and about 5 where it is 14 steps. With DoRA a row's bf16 norm can land one step apart
  between the two devices, which rescales that row: 1 row in 32,768 in the same comparison. The served gap that leaves
  on Qwen4, whose bf16 router logits tie at the top-8 cutoff ([Qwen4](../models/qwen4_exp.md#environment-grpo-on-vllm)),
  is not measured.
- **What still rounds to the nearest.** Native expert LoRA, which folds at fp32 on every path. A base held at fp32
  (`fp32_non_ep_params`), whose merge a save or the engine casts to bf16 afterwards. An adapter merged at construction,
  when a `PeftModel` is passed with a new `peft_config`. In the in-memory merge, a layer the fold does not cover and any
  adapter other than LoRA, which PEFT merges itself.

## Tied embedding pairs

Some models tie their output head to their input embedding (`tie_word_embeddings: true`), like Qwen3-0.6B and
Gemma 4. Applying an adapter to `lm_head` or `embed_tokens` on such a model makes training use different weights
for the two halves: a LoRA on the head computes the input with `W` and the head with `W + s·B·A`, and a
`modules_to_save` copy of one half replaces only that half. Training, saving and resuming such a run work as for
any adapter.

PEFT's `ensure_weight_tying` gives both halves one `modules_to_save` copy, so they still compute with one weight. Only
a `LoraConfig` handed to the trainer sets it; the `lora_*` fields never do. Every adapter save writes that copy under
each half's key, which PEFT's load requires, and the resume restores it as one tensor. The shared tensor matters where
the trained policy is written out as one model:

- The in-memory merge (`merge_peft_adapters.py`) writes the policy untied. It gives the head its own copy of `W`
  before the fold, writes `tie_word_embeddings: false` on every config level that declares it, saves both tensors
  and logs that it did so. The merged checkpoint reloads in transformers with the trained logits. An adapter that
  leaves the pair alone merges tied, and so does one copy both halves share.
- The weight sync of online and async GRPO refuses any adapter on either half at construction, a `modules_to_save`
  copy included, since a server launched from the checkpoint holds the pair as one tensor
  ([Rollout Servers → Construction gates](../infrastructure/rollout-servers.md#construction-gates)).
- The out-of-place fold (`lora_fold_targets`) refuses a LoRA on either half, because it writes the shared tensor once
  and both halves would carry the delta. So neither the merged save nor the weight sync writes such an adapter. A
  `modules_to_save` copy of either half needs no fold: the merged save writes each half under its own key and writes the
  config untied ([Checkpoints](../reference/checkpoints.md#exported-configjson)). A copy both halves share is written
  once, under `embed_tokens.weight`, with the config tied.
- The [streaming merge](#streaming-merge) refuses an adapter on either half, including one copy both halves share,
  because it keeps the base's key set and config. The tie is read the same way `from_pretrained` reads it: the config
  ties the pair, and the base does not store both halves under keys of their own with different values. On a
  composite, the flag is read at the root, which transformers reads, and at the text level, which vLLM reads, not on
  a vision tower. A config that says tied over two different stored tensors loads untied, and an adapter on either
  half merges there. If the meta device cannot build the base's class, there is no shell to show which tensors the
  tie joins. If the config then ties the pair, the merge refuses any adapter that rewrites a dense tensor. A dense
  adapter merges in memory instead.
- A run with native expert LoRA and a LoRA on either half has no export path: the in-memory merge refuses expert LoRA,
  and the streaming merge and the merged save refuse the LoRA on the tied half. Construction refuses the run too,
  regardless of `merge_expert_lora_on_save` (`reject_unexportable_tied_embedding_lora`). When a full copy splits the
  pair (`lora_modules_to_save: [lm_head]` or `[embed_tokens]`), construction requires `merge_expert_lora_on_save: true`.
  The merged save writes the pair untied. When one copy is shared by both halves (`ensure_weight_tying`), construction
  also requires the flag, and the merged save writes the pair tied.
- SMPO, offline GRPO and teacher distillation, handed a `PeftModel` together with a new `peft_config`, merge the
  held adapter before the new wrap (`build_peft_model`). A held adapter on either half, a `modules_to_save` copy
  included, raises there, since `merge_and_unload` would fold it into the shared tensor. Merge it with
  `merge_peft_adapters.py` first, which writes the pair untied, and train from that checkpoint, or pass no
  `peft_config` to keep training it.
- vLLM's LFM2 and LFM2-MoE classes tie the pair whatever the config says, so they serve an untied LFM2 export with
  its input embedding as the head.

## Embedding models

The embedding trainer injects LoRA into its backbone in place, on data parallelism only. On a MoE whose family has an EP layer it also needs `use_grouped_gemm: false`, which keeps the stock experts ([Embedding — PEFT / LoRA](../training-methods/embedding.md#peft--lora)).

## Quantized training (QLoRA)

QLoRA is LoRA on a 4-bit or 8-bit quantized base, trained under DDP/FSDP (a MoE base whose family has an EP layer class
also needs `use_grouped_gemm: false`), or under CP on a dense model. CP keeps the standard `from_pretrained` loader,
which preserves `Params4bit`. The GPU rows train dense Qwen3-0.6B, and gpt-oss-20b with stock experts through a save and
reload. AdamWBF16 optimizes only the bf16 adapter parameters and skips the frozen quantized base.

`load_distributed_model` raises for EP, TP, PP and the grouped-GEMM MoE loader. Pure ETP raises too, since
the gate reads `ep_group_size = ep_size × expert_tp_size`. Those loaders materialize plain de-quantized
weights, so `Params4bit` are lost and PEFT's 4-bit adapter dispatch fails.

The 4-bit compute dtype follows the run's precision (`bf16`/`fp16` on the training config), not
TRL's `ModelConfig.dtype`, whose `"float32"` default would dequantize and run every 4-bit matmul in
fp32. Nothing else in Halo reads that field.

QLoRA is for SFT and the offline trainers, but offline GRPO rejects it under CP. The online and async GRPO trainers
reject a quantized base at construction (`reject_unsyncable_model`). The NCCL weight sync forwards raw parameter
storage under base-weight names, so a bnb-packed 4-bit base would ship non-floating-point tensors that corrupt the
served policy. Plain LoRA is the supported RL adapter path ([Online GRPO](../training-methods/grpo/online.md#lora)).

Under `torchrun` data parallelism the 4-bit base cannot be FSDP2-sharded, because `fully_shard` rejects the non-float
`Params4bit`. The trainer skips FSDP2 and all-reduces the small adapter gradients across ranks, and every rank holds
a replica of the frozen base.

Because nothing wraps the model, the FSDP2 sharding knobs cannot take effect. A non-default `use_hsdp`, `fsdp_reshard_after_forward`, `fsdp_reshard_after_backward` or `fsdp_defer_grad_sync` is rejected at trainer construction by an error naming the offending flags. QLoRA under CP takes the same gate. Under `accelerate launch` with the DDP config (`multigpu_dp_config.yaml`), the other QLoRA launcher, accelerate owns the wrap and those knobs only warn. Its FSDP2 configs cannot flatten the 4-bit tensors.

Pass a `BitsAndBytesConfig` through `load_distributed_model(..., quantization_config=bnb_config)`, or pass a
pre-loaded quantized model plus `peft_config` to the trainer. For 8-bit optimizer states without a 4-bit
base, set `optim: adamw_8bit`.

### FusedLinearCrossEntropy for long sequences

[Liger FLCE](liger-kernels.md) avoids materializing the `batch × seq × vocab` logits by fusing `lm_head` with the
loss. Qwen3-8B QLoRA r=32 all-linear at 32k peaks at 43.5 GiB with plain CE and 20.9 GiB with FLCE, so by peak it only
fits a 24 GB GPU with FLCE. Both ran at batch 1 with gradient checkpointing, Liger and FA4 on one B300, on Halo 1.1.0
or earlier. FLCE is SFT-only and disables entropy logging.

## Checkpoint saving

`save_model()` saves only adapter weights, a few MB, unless `merge_expert_lora_on_save` writes the merged checkpoint.
[Checkpoints](../reference/checkpoints.md#peft-lora-saving) says which saver writes them, from which rank and with which
collective under each mode. Three layouts are specific to LoRA:

- An **expert-only** run has no PEFT model, so `save_expert_lora_adapters` writes the adapter with a synthesized
  config that holds `peft_type: EXPERT_LORA`, the base model path and its Hub commit, and every field the delta
  depends on (`r`, `lora_alpha`, `lora_dropout`, `use_rslora`, `expert_projections`).
- A run that **grew its vocabulary** (`added_special_tokens` past the checkpoint's padded rows) saves the grown
  embedding and an untied head with the adapters, offline included, and resumes them. Accelerate-managed FSDP and
  LoRA on one layer of an untied embedding pair are refused for such a run
  ([Checkpoints](../reference/checkpoints.md#peft-lora-saving)). An expert-only run has no adapter to carry them:
  its resume grows the frozen rows again, and `merge_expert_lora_on_save` exports them whole. The merge grows the
  base to match ([Merging adapters](#merging-adapters)).
- Under **CP** the adapter keys drop the wrapper's path segments (`.original_attention.`, extra `.model.`) so
  they load onto a non-CP model. The module paths in the written `adapter_config.json` (`exclude_modules`,
  and `target_modules` wherever it holds module paths) are respelled the same way,
  while the live config keeps the wrapper's spelling.

**Reloading elsewhere.** Attention adapters carry standard PEFT keys and load onto a stock
`PeftModel.from_pretrained`, with two exceptions. PEFT's load respells adapter keys through the base's checkpoint
renames, which turn Laguna's `shared_experts` and Inkling 2's short-convolution `weight_proj` keys into paths no
module has, so it drops those tensors with a warning. It also refuses `out_proj` on Nemotron-H, which only
`apply_nemotron_h_patches` accepts. The merge tools load both whole ([Merging adapters](#merging-adapters)).
Native expert adapters do not load, as grouped `[E, K, r]` tensors have no PEFT representation. PEFT only warns
about adapter keys it does not recognize unless the load passes `strict_adapter_check="error"`.

Every directory that carries native expert adapters is therefore labeled with a `peft_type` that PEFT does not
know, `EXPERT_LORA` for an expert-only save and `LORA_WITH_EP_EXPERT_LORA` for a mixed attention+expert save. An
external load raises on the label rather than returning a half-adapted model.

The mixed label keeps every `LoraConfig` field beside it, plus an `ep_expert_lora` block recording the expert
half's `r`/`lora_alpha`/`lora_dropout`/`use_rslora`/`expert_projections`. Resume reads the tensors directly, and
the file only for its scaling check.

The in-memory merge and convert paths check those markers (`reject_expert_lora_adapter`) and fall back to scanning the
tensor keys when the config is absent or carries a stock `peft_type`, so an unmarked directory with
`.experts.<attr>.lora_{A,B}` keys is refused too. `merge_peft_adapters.py` routes such an adapter to the
[streaming merge](#streaming-merge).

**Resume:** `restore_adapters` (`halo/checkpoint/parallel/adapters.py`) restores the trained adapters onto the
rebuilt base after every rank has matched the file to the live adapters key for key and shape
([Checkpoints → Resume by parallelism mode](../reference/checkpoints.md#resume-by-parallelism-mode)). A changed LoRA
scaling raises too, since names and shapes would still match and the delta would rescale. Resume compares the
scaling inputs the saved `adapter_config.json` records (`lora_alpha`, `use_rslora`, `use_dora`, `alpha_pattern`,
and the expert half's `lora_alpha` and `use_rslora`) with the live run's, and raises when that file is missing.

Under CP, `remap_adapter_keys_to_live` maps the saved, normalized keys back onto the live wrapper spelling, read off the
same PEFT selection the save made. This covers every adapter-name spelling PEFT writes (`lora_A.default.weight`,
`modules_to_save.default.weight`, `lora_embedding_A.default`, a DoRA magnitude), and a key it does not produce fails the
check above. A mixed run's expert keys keep the CP wrapper's `model.` level when saved under CP, and the restore matches
them to the live adapters by `plain_module_name`, so a mixed adapter resumes at any `cp_size`. See
[Checkpoints](../reference/checkpoints.md#resume-by-parallelism-mode).

## Merging adapters

```bash
python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir path/to/adapter/checkpoint \
    --output_dir path/to/merged/model
```

Add `--task classification --num_labels N` for classification models. The tool handles causal LM, sequence
classification, multimodal/VLM, and trust_remote_code architectures. `--trust_remote_code` defaults to on for a local
base and off for a Hub base ([Scripts](../reference/scripts-reference.md#post-training-scripts)). For large models, use
`--device_map auto`. A map that places modules on disk is refused before PEFT loads the adapter. PEFT's load over
disk-offloaded modules writes a copy of each shard holding them, at the shard's path relative to the working directory,
and from `/` that is the base's own file. Use `--streaming` to merge such a base.

The base is loaded through the class the adapter's tensor keys address: an adapter from a
`text_only_model: true` run (keys under `model.layers`) loads the text-only `*ForCausalLM`, not the multimodal
wrapper. Keys that name no module of either class are refused, because applied to the wrong class PEFT matches
nothing and only warns, and the tool would write the bare base as a finished model. `--fp32_norms` writes
every normalization leaf in fp32, the layout `convert_to_bf16.py` writes.

The family patches run before PEFT loads the adapter, because Nemotron-H's `out_proj` passes PEFT's target check only
under them. The merged `config.json` is written inside `config_export_ready`, so the run-scoped stamps the patches put
on the config do not end up in it. PEFT's load takes the saved targets as the module paths they match on the base
(`lora_target_paths`, `halo/models/peft_targets.py`), which its transformers v5 rewrite of a fused-expert MoE leaves as
they are ([MoE models](#expert-targets-and-fully-trained-modules-on-moe-models)). After `PeftModel.from_pretrained`,
every tensor of the adapter file whose live value differs is copied onto the tensor a PEFT save writes under its key,
with a log line. This repairs PEFT's load, which respells adapter keys through the base's checkpoint renames and drops
the ones it turns into paths no module has (Laguna's `shared_experts`, Inkling 2's `*_sconv.weight_proj`). A tensor of
a module the map placed on `cpu` beside a GPU is a `meta` placeholder whose value is held by accelerate's offload hook,
so it is read and repaired there, and the merge onloads the repaired value. A tensor the wrap builds nothing for, or
builds at another shape, raises before anything is written, because the merged model would go without it
(`apply_adapter`, `halo/checkpoint/tools/adapter_merge.py`). This happens when `adapter_config.json` resolves to other
modules on this base than the file holds, such as a saved `shared_expert_gate` copy the config does not name.
`--streaming` folds the file by its saved names instead. `convert_to_bf16.py --check_inference` loads an adapter the
same way as the in-memory merge.

The in-memory merge, the streaming merge and `convert_to_bf16.py --check_inference` all read the Hub base at the
commit recorded in `adapter_config.json` ([Checkpoints](../reference/checkpoints.md#peft-lora-saving)), so a default
branch that moves after the run does not change what the adapter is folded into, or the config schema and remote-code
modules a source-schema family's merge carries. An adapter that records no commit (stock PEFT writes none unless
asked) merges into the default branch with a warning. `--base_revision` names the commit for it, overriding a recorded
one with a warning. It takes a commit hash, not a branch name, since a branch name would be re-resolved by each read
of the base.

A run whose `added_special_tokens` outgrew the checkpoint's embedding trained on rows no base holds. So before PEFT
loads the adapter, the merge (and `convert_to_bf16.py --check_inference`'s adapter load) grows the base to the adapter
directory's tokenizer under the run's own rule, since the adapter carries those rows
([Checkpoint saving](#checkpoint-saving)). It only grows the base when the adapter directory's tokenizer has more ids
than the base has rows and the base's own tokenizer fits those rows. A checkpoint whose tokenizer already outruns its
rows loads unchanged. The added rows start as NaN, so none is served from uninitialized memory. If the adapter does not
carry those rows, some are left unset (the input embedding's, or an untied head's), and these are rebuilt as the mean of
the checkpoint's rows with a warning. The run drew them by transformers' mean resizing and an adapter run keeps them
frozen, so the rebuilt rows match the run's to within that draw (`apply_adapter`,
`halo/checkpoint/tools/adapter_merge.py`).

The merge re-applies the run's two training sidecars to the merged model and copies both into the output.
`training_provenance.json` records the GptOss sinks policy. The biases in `router_balancing_biases.pt` are written
into the family's native routing-bias slots at fp32, so the merged model routes on the trained bias. A router whose
family has no slot trained a transient bias that no checkpoint carries, and the merge drops it, naming those routers
in its log.

The in-memory merge refuses native EP expert-LoRA adapters (`peft_type` of `EXPERT_LORA` or
`LORA_WITH_EP_EXPERT_LORA`, or tensor keys ending at `.experts.<attr>.lora_{A,B}`), because
`PeftModel.merge_and_unload` silently drops the grouped expert deltas. `convert_to_bf16.py --peft` has the same
refusal. Only the grouped namespace is refused. A stock PEFT adapter on a per-expert `nn.Linear` MoE, whose keys
look like `.experts.<i>.<proj>.lora_A.default.weight`, merges normally.

`merge_peft_adapters.py` routes such an adapter, expert-only or mixed, to its [streaming merge](#streaming-merge), which
folds both halves and the balancing sidecar except on the families and adapters it refuses. You can also set
`merge_expert_lora_on_save: true` to produce the merged servable checkpoint at training time, for expert-only and mixed
runs alike. This is the only fold for an expert adapter the stream refuses. A run under `frozen_quantized_experts`
refuses `merge_expert_lora_on_save`, and `halo run export-engine-adapter` writes its saved adapter as the one vLLM loads
([Inkling 2 → Serving a saved adapter](../models/inkling2.md#serving-a-saved-adapter)). An Inkling 2 adapter saved on
1.3.0rc2 is refused by name ([Inkling 2 → LoRA](../models/inkling2.md#lora)). Each merged training checkpoint also keeps
the unmerged adapter in `resume_adapter/`, which resume restores onto the base, so the run continues from its trained
adapters rather than the fold ([Merge-on-save checkpoints](../reference/checkpoints.md#merge-on-save-checkpoints)).

`merge_expert_lora_on_save` needs native grouped expert adapters, so `lora_target_modules` must name at least one
expert projection. Otherwise `reject_unmergeable_expert_lora_save` raises.

The save folds both halves. Expert deltas are folded inside each layer's `gather_expert_state_dict`, and PEFT
(attention) deltas are folded out of place into each tensor as it is written, with the
[weight sync's fold](#weight-sync-to-the-rollout-server-in-online-rl). The frozen base is never written, so training
continues unchanged. The fold happens in the gathered EP save under mixin-managed FSDP2 (torchrun). It is rejected
under accelerate-managed FSDP and with `save_sharded_ep: true`.


### Streaming merge

`merge_peft_adapters.py --streaming` (automatic for an adapter holding native expert LoRA, whose in-memory merge is
refused) does not load any weights into a model. It reads each tensor of the base's safetensors shards, folds the
adapter into the ones it targets and writes the result through the streaming shard writer. Host memory therefore holds
the adapter, one tensor, the fp32 expert deltas of the layer being folded and the writer's parts, which is about one
expert layer's fp32 delta times a small factor (the preflight budgets 3x). At 397B scale this is tens of GB per layer.
Linear LoRA (rslora, rank and alpha patterns, a LoRA bias) and DoRA fold through PEFT's own layer and [round by
position](#rounding-a-merge), so each tensor equals the in-memory merge's. Native expert LoRA folds
`scaling * bmm(A.float(), B.float())` through the family's `ExpertLayout`, on any projection subset, with the same
arithmetic as the weight sync and the merge-on-save. `modules_to_save` tensors replace the base's, and the balancing
sidecar's biases land in their native slots at fp32, as the [in-memory merge](#merging-adapters) writes them. A
`training_provenance.json` recording neutralized GptOss sinks is re-applied: the merge writes every sink tensor at its
dtype minimum, as `reset_sinks.py` does.

A linear adapter's module path, a `modules_to_save` name and a balancing slot are each translated to the key the base
stores them under, by the renames `from_pretrained` applies. The renames are planned on a weightless shell of the
class the base's config names, so a module the hub layout spells differently folds into its hub key. GLM-5 Next stores
`forget_gate.f_a_proj` as `f_a_proj`, and Laguna stores `gate.e_score_correction_bias` as
`experts.e_score_correction_bias`. The meta device cannot build Ling-3.0's remote code on the hub's
`rope_scaling: null`. For such a class, each tensor folds under the key spelling its module path, provided the base
stores every one that way and its config ties no embedding pair. Expert tensors are matched under the layer's module
path. Tensors keep the base's stored dtype and key spelling, balancing slots aside, so `--dtype` is ignored (logged)
and `--device_map`, `--fp32_norms` and `--task classification` are refused. The shell's class comes from the base's
config, so a remote-code base needs `--trust_remote_code`, which is off by default for an adapter on a Hub base.

The tool resolves everything it rewrites against the base before the first write and raises, with no output, on:

- a tensor with no stored key of its own: a `text_only_model` adapter over a multimodal base, a tensor the load fuses
  or splits out of other keys, a module path the base respells when the shell cannot be built;
- a LoRA or a `modules_to_save` tensor on either half of a tied embedding pair, and any dense rewrite of a base
  whose config ties the pair when the shell cannot be built ([Tied embedding pairs](#tied-embedding-pairs));
- expert tensors of a family whose hub layout respells the layer path: DeepSeek-V4, Nemotron-H, Step-3.7 Flash and
  the multimodal classes of Inkling and Mistral Small 4;
- base experts outside the family's export layout, or a stored tensor the run resized (a grown vocabulary);
- embedding LoRA, or a `training_provenance.json` recording neutralized GptOss sinks over a base that stores no
  sink tensor;
- a tensor the base stores packed (a non-float stored dtype, such as NVFP4 nibbles or MXFP8 bytes), because a delta
  folded into the stored values gives no weight
  ([Frozen expert banks](low-precision-moe-kernels.md#frozen-expert-banks)). An adapter over a quantized base merges
  when every tensor it rewrites is stored as a float, as an attention adapter over gpt-oss's MXFP4 release or Muse
  Spark's NVFP4 release is. A static-FP8 release the lazy loaders decode (Mistral Small 4 as published,
  `lazy_decodes_static_fp8`) is not a packed base here. The merge decodes it before folding, as
  `convert_mistral4_bf16.py` does, and writes what a merge over that converted copy writes: bf16 with no `_scale_inv`
  or activation scale and no `quantization_config`;
- a balancing sidecar naming a module the base lacks, at another expert count, or in a config-gated slot the base
  does not build (LFM-2 under `use_expert_bias: false`).

A dense adapter it refuses is merged in memory, but one holding expert LoRA can only be merged through
`merge_expert_lora_on_save: true`. The base's `config.json` and tokenizer files are copied, then the adapter's
tokenizer replaces the base's. The adapter's config is saved to `original_adapter_config/`.

## Tests and benchmarks

```bash
# LoRA SFT under one shape (ep / ep_cp / etp / cp / fsdp / dp_stock_experts / pure dense tp,
# --qlora for a 4-bit base), the save reloaded on a fresh base; unsupported TP LoRA layouts are
# refused at construction (tests/cpu/trainers/test_expert_lora_tp_gate.py),
# adapters that left the wrap frozen likewise (tests/cpu/peft/test_adapters_trainable_check.py)
torchrun --nproc_per_node=2 tests/gpu/trainers/lora/test_lora_sft_modes.py --model gpt_oss_20b --mode ep --save-reload
torchrun --nproc_per_node=2 tests/gpu/trainers/lora/test_lora_sft_modes.py --model qwen3_0_6b --mode cp --save-reload --resume
torchrun --nproc_per_node=2 tests/gpu/trainers/lora/test_lora_sft_modes.py --model qwen3_0_6b --mode tp --save-reload --resume
# merge_expert_lora_on_save checkpoint: servable, and resumed exactly against an uninterrupted run
torchrun --nproc_per_node=2 tests/gpu/trainers/lora/test_lora_merged_save_resume.py \
    --family gpt_oss --adapters mixed
# weight syncs leave the frozen base bit-identical (no server), on every family the sync serves
# under each mode (fsdp dense; ep1 / ep2 / etp2 MoE)
torchrun --nproc_per_node=2 tests/gpu/trainers/lora/test_lora_weight_sync_exact.py \
    --family qwen3_moe --mode ep2 --adapters mixed

# Adapters on an on-policy run, asserted on the SERVED policy (needs a live vLLM server):
# attention LoRA under EP and pure ETP, native grouped expert LoRA under EP
torchrun --nproc_per_node=2 tests/gpu/trainers/grpo/test_online_grpo_vllm_e2e.py \
    --trainer online --mode expert_lora_ep2
# attention LoRA under FSDP2 DP, and the TP refusal at trainer construction
torchrun --nproc_per_node=2 tests/gpu/trainers/grpo/test_online_grpo_vllm_e2e.py \
    --trainer online --mode lora_tp2_rejected

# Dense LoRA/QLoRA benchmark
torchrun --nproc_per_node=1 tests/gpu/profiling/benchmark_sft_dense.py \
    --model qwen3-8b --seq 16384 --lora_r 64 --lora_all_linear --qlora
# Expert-targeting LoRA under EP
torchrun --nproc_per_node=8 tests/gpu/profiling/benchmark_sft_ep.py \
    --ep 2 --seq 4096 --lora_r 64 --lora_experts
```

Omit `--lora_all_linear` for attention-only; on the EP benchmark it means attention + experts, while
`--lora_experts` is the native grouped adapters alone.

## Related pages

- [Expert Parallelism](../parallelism/expert-parallelism.md) · [Tensor Parallelism](../parallelism/tensor-parallelism.md)
- [BF16 Optimizer](bf16-optimizer.md), which composes with LoRA
- [LoRA](https://arxiv.org/abs/2106.09685) · [QLoRA](https://arxiv.org/abs/2305.14314) · [DoRA](https://arxiv.org/abs/2402.09353)
