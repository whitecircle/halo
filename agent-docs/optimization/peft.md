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

Halo uses the [PEFT library](https://github.com/huggingface/peft) (pinned 0.22.0). Only LoRA is tested with
parallelism. You can still pass a custom `peft_config` for other PEFT methods (AdaLoRA, Prompt Tuning, (IA)3),
but they are untested with parallelism.

AdaLoRA and (IA)3 layers are refused at construction in every case where an out-of-place fold runs, which
means the weight-sync trainers, embedding LoRA and `merge_expert_lora_on_save`, because the fold only handles
plain LoRA and DoRA ([Online RL](#weight-sync-to-the-rollout-server-in-online-rl)).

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

`lora_target_modules` is tri-state. If you leave it unset (`None`), PEFT uses its own per-architecture table.
This table is not scanned for the exclusion below. It adapts only `q_proj`/`v_proj` for most families it lists
(Qwen3, Llama, Mistral). For Gemma 4 it adapts the `q_proj`/`v_proj` of the language model, and for Nemotron-H
the four attention projections. PEFT raises `Please specify target_modules` on a family it does not list, so
name the modules yourself there.

If you provide a populated list, it selects those modules. To train expert LoRA alone, list only expert
projections. Halo removes those names from the list before PEFT sees it
([MoE models](#expert-targets-and-fully-trained-modules-on-moe-models)), and the emptied list disables
attention PEFT. Writing `lora_target_modules: []` yourself names no modules. It is rejected, because with no
adapter to create the run would full-finetune at the LoRA learning rate.

How you spell a target decides what it matches.

A list matches modules at any depth. `[o_proj]` adapts every module whose path is `o_proj` or ends in
`.o_proj` (whole trailing segments, so `[proj]` does not match `o_proj`). A bare YAML string is PEFT's own
spelling, either `all-linear` or a regex that is fullmatched against each full module path, as in
`'.*\.0\.self_attn\.o_proj'`. In that form a bare `o_proj` matches nothing. The command line always gives a
list, so `--lora_target_modules=o_proj` names the module, and a regex has to go in the YAML.

A list entry that spells a regex (`\ * + ? ( ) [ ] { } | ^ $`) is refused at parse time, even when you set
`use_peft: false`. PEFT compares list entries to paths verbatim, so it would match nothing, which is easy to
miss when another entry in the same list does match.

TRL's `ModelConfig` collapses a one-entry list to the bare entry, but `ModelArguments`
(`halo/configs/script_arguments.py`) keeps it a list. `build_peft_config` converts `[all-linear]` to PEFT's
bare-string sentinel.

A lone expert projection (`[experts]`, or a bare `experts`) still goes to the expert peel.

### Targets PEFT cannot adapt

Stock LoRA works by decomposing the matched module's own weight and adding the delta to the output
of that module. This does not work for two module shapes:

| Shape | Example | Without the exclusion |
|---|---|---|
| A wrapper holding its weight in a child module | Gemma 4's `Gemma4ClippableLinear`, the vision and audio towers' projections; Inkling 2's decoder attention projections (`Inkling2QueryProjection`, `Inkling2KeyValueProjection`, `Inkling2GatedOutputProjection`), which keep it in `linear` | injection raises `Target module ... is not supported` |
| A layer subclass computing something other than its base layer's affine map | DeepSeek-V4's grouped `o_a_proj`, whose block-diagonal output is one group wide | the delta has the wrong width and the first forward raises |

You can reach both of these with ordinary target lists. Names are matched by suffix over the whole module
tree, so a multimodal tower is matched by the same `q_proj`…`o_proj` names as the language model. `all-linear`
also reaches the second case, since it covers every `nn.Linear` subclass that a family defines, and it adapts
the inner `linear` of a wrapper directly.

`build_peft_config` (`halo/model_loading/parallel/peft_setup.py`) finds these modules by running PEFT's own
matcher over the live model, and puts them in the `LoraConfig`'s `exclude_modules`. It names them by their
full path, so a leaf with the same name elsewhere keeps its adapter. PEFT also matches an entry as a dotted
suffix. Halo logs a warning with the count and one example path per reason. For a wrapper it also names the
child to target, when that child is named `linear` or is the only child that holds a weight (`o_proj.linear`
on Inkling 2). A container that holds several projections, such as `mlp`, gets no child named.

If the exclusion leaves no adaptable target at all, the run is rejected, since it would train nothing, or,
when native expert adapters are live, it would train without the attention half. The verdict is agreed across
ranks, since a rank whose probe faulted would otherwise adapt a different parameter set, and only show up as a
hang.

Halo works out which shape a module has from its structure. A wrapper has no parameters of its own. For a
subclass that overrides `nn.Linear.forward`, the output shape is measured against `F.linear`'s, once per class
and geometry. The low-precision compute drop-in and a quantized base only change how the map is computed, so
their adapters stay.

PEFT has no adapter layer at all for some module types, such as Inkling's `rel_logits_proj`. No recipe's names
match such a module, and if you name it yourself, PEFT still raises its own
`Target module ... is not supported`.

Because the exclusion is saved in `adapter_config.json`, you get the same injection when you reload the
adapter onto the same base, loaded through the same class. The merge tools find out which class that is from
the adapter's keys ([Merging adapters](#merging-adapters)). Resume does not take the exclusion from the file.
It rebuilds it from the live model and reads the file only for its scaling check.

If the exclusion is found on the context-parallel wrapped tree, it is written in the plain module spelling,
which the adapter's tensor keys already use. That way a plain reload and the merge tool both honor it. The
live config keeps the wrapper's spelling for the wrapped model.

If your tower is of the CLIP, SigLIP or Pixtral type, where the projections are ordinary `nn.Linear`s, then
it is not affected and it keeps its adapters.

On text-only data, the adapters on the tower do not get any gradients and stay at their zero initialization,
so all they cost is optimizer state. On an image row, they do get trained under either checkpointing mode, at
the cost of recomputing the tower in the backward pass
([Tower blocks](../parallelism/data-parallelism.md#tower-blocks-under-reentrant-checkpointing)).

If you mistype a target and it matches a container instead of a leaf (`mlp` on Qwen3), it is left out of the
injection and you get the warning above. The targets that did match are still trained. Check the number of
excluded targets in the warning.

### Hyperparameters

- **Rank (`lora_r`):** Use 8–32 for 1B–3B models, 32–96 for 7B–14B and 64–384 for 27B+. If the learning rate
  is tuned, performance is largely independent of the rank, which matters most when the learning rate is off.
- **Alpha:** Use `alpha = rank` for a conservative setting or `2 * rank` for an aggressive one. For rank ≥ 64,
  prefer `use_rslora`.
- **Target modules:** Use all-linear on a dense model or on stock experts (`use_grouped_gemm: false`). In EP
  layers, the expert banks are parameters, so all-linear never reaches them. If you have a linear layer inside
  an EP layer, like a shared expert that is built of linear layers, it would get a PEFT layer, and the trainer
  refuses that at construction (`reject_peft_lora_in_ep_layers`). For models with EP layers, name the
  attention and expert projections explicitly (see
  [MoE models](#expert-targets-and-fully-trained-modules-on-moe-models)).
- **Learning rate:** Use a higher learning rate than you would for the same run as a full fine-tune, for SFT
  and GRPO. The shipped SFT recipes start at `1e-4`, and the code-contests recipes use `3e-6` against `2e-7`.
- **Dropout:** Dropout is honored for SFT. The preference, reward and offline-GRPO trainers run TRL's
  `disable_dropout_in_model` after the adapter wrap, under `disable_dropout`, which zeroes PEFT's
  `lora_dropout` as well as the model's own dropout, for reference-vs-policy determinism. You get a warning if
  a configured dropout was zeroed. Set `disable_dropout: false` if you want to keep it. Online and async GRPO
  zero dropout, including `lora_dropout`, regardless of `disable_dropout`. If you don't set `lora_dropout`,
  you get TRL's default of 0.05, so set `lora_dropout: 0.0` if you want no dropout.

| Trainer | Full-FT band | LoRA start |
|---|---|---|
| SFT | `2e-6` – `2e-5` | `1e-4` |
| SMPO / DPO | `5e-7` – `5e-6` | `5e-7` (the two shipped DPO LoRA recipes) |
| GRPO | `1e-6` – `5e-6` | `3e-6` (the shipped LoRA code-contests recipes under `examples/grpo/environmental/`; the two Inkling 2 exam-QA LoRA recipes run `2e-5`, the Qwen4 and Muse Spark LoRA recipes `1e-5`) |

LoRA does not change the effective batch formula
([SFT](../training-methods/sft.md#learning-rate-and-global-batch-size)).

`examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml` is a ready-made config. The `-qlora` version of
this config also has `load_in_4bit: true` and `use_bnb_nested_quant: true` on top of TRL's default
`bnb_4bit_quant_type: nf4`.

## Expert targets and fully trained modules on MoE models

The experts of an MoE model are not `nn.Linear` modules. They are fused `nn.Parameter` tensors
(`GptOssExperts.gate_up_proj` / `down_proj`, and the equivalents on other families), so PEFT's `all-linear`
cannot reach them. On gpt-oss it would only hit the attention `q/k/v/o_proj`.

You have to name the expert projections explicitly. `split_expert_lora_targets`
(`halo/model_loading/parallel/peft_setup.py`) removes those entries from the list and hands them to the native
grouped-LoRA that is built inside each EP layer (see `_init_expert_lora` in
`halo/distributed/expert_parallel/moe_layer/expert_lora.py`). The attention names that remain stay on stock
PEFT.

| `lora_target_modules` entry | Requests |
|---|---|
| `gate_proj` / `up_proj` / `down_proj` | that logical projection |
| `gate_proj_gmm` / `up_proj_gmm` | the same, in the grouped-GEMM storage spelling |
| `gate_up_proj` | the fused gate+up projection |
| `experts` / `mlp.experts` | all three expert projections |

Each entry names a logical projection, and the family's storage decides which adapters to build, one per
stored 3-D expert tensor that any requested projection touches.

Every family except Qwen3, Bailing, Nemotron-H and grouped-GEMM GptOss (below) stores the fused
`gate_up_proj`. Asking for `gate_proj` alone there adapts the whole `[E, H, 2M]` tensor, so gate and up share
one rank-`r` subspace. On the separate-storage layouts, it adapts gate alone, with its own rank `r`.
Nemotron-H's experts store only `up_proj` and `down_proj`, so asking for the gate alone builds no adapter and
raises (`reject_unrealized_expert_lora`).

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

On some families PEFT adds such parameters on its own. These are the ones whose checkpoints transformers v5
converts, which are Qwen3 MoE, Qwen3-Next, GLM-4 MoE Lite and Cohere2 MoE in the roster. There, PEFT's wrap
turns a regex or `all-linear` target into `target_parameters` on the fused experts and the router, and it
resolves a regex to bare leaf names, which reach every layer.

`build_peft_config` therefore runs that rewrite on a copy. If it would change what the target adapts, PEFT is
given the module paths that the target matches as written (`resolve_lora_target_modules`), so the wrap adapts
the modules the target names and no parameter. The same goes for a list that names one projection of a fused
pair (`gate_proj` without `up_proj`), which PEFT itself refuses.

If a list names no module, only the fused experts, it is refused, and the error gives the routes that train
them. A target that names the router or a fused-expert module itself is refused too, because PEFT turns it
into a parameter even as a path. Use `lora_modules_to_save` to train the router, and the projection names to
train the experts. Under EP, `reject_peft_lora_in_ep_layers` also refuses a tuner layer wrapped around an EP
layer.

PEFT shortens a list of 20 or more targets to the shortest suffixes that no other module shares, so on a full-size
model the saved `adapter_config.json` holds leaf names again. PEFT's own load (`PeftModel.from_pretrained`) rewrites
those, and it also widens a saved pattern to its leaf names. On Qwen3-Next, GLM-4 MoE Lite and Cohere2 MoE these can
include a shared expert's or dense layer's `gate_proj`, `up_proj` or `down_proj`. The load then raises for
`gate_proj` or `up_proj` named alone, and otherwise also wraps the fused experts at zero
([peft#4253](https://github.com/huggingface/peft/issues/4253)). Halo's merges and a resume load only the adapters the
run trained ([Merging adapters](#merging-adapters)).

PEFT can't LoRA-adapt some weights. These are **full-trained** instead, through `lora_modules_to_save`, which
trains a copy of the entire weight. They are `embed_tokens` (an `nn.Embedding`), `lm_head` (excluded by
`all-linear`), and the MoE `router` or `gate`.

PEFT matches each entry against full module names, so if you put `gate` in the list, you train only the
router. On Qwen3-Next, Qwen3.5 MoE and Qwen3.8-Flash-Next, you also have to list `shared_expert_gate` if you
want to train it. If your adapter's saved `gate` entry also matched `shared_expert_gate` by suffix, it holds
copies of both. The layout check refuses to resume this adapter until your run also names
`shared_expert_gate`, and the in-memory merge refuses it until your `adapter_config.json` also names it
([Merging adapters](#merging-adapters)).

On an expert-only run, no `PeftModel` is built, so if you asked to train any of these weights, they would stay
frozen. `lora_modules_to_save` therefore raises there. Add an attention target, or remove the field.

`unfreeze_layers_patterns` and `freeze_layers_patterns` (`halo/model_loading/parallel/freeze_patterns.py`) are
also refused on any adapter run, be it attention LoRA or native expert LoRA. Such a run freezes every base
parameter and trains only the adapters, so a pattern would select nothing. Use `lora_modules_to_save` to train
a module fully.

### Router training under EP

All of the families except Gemma4 absorb the router/gate into the EP module. Gemma4 has the router as a
sibling module that the wrapper does not own.

The EP modules are FSDP-ignored, so gradients are DP-averaged by a hook that the EP layer attaches at
construction to the original router parameter. The hook does not see the trainable copy of the parameter that
`modules_to_save` creates.

`EPMoELayerBase.reattach_dp_average_grad_hooks` re-attaches the hook to the live copy automatically, so
`router` in `lora_modules_to_save` stays DP-consistent in all EP modes. The ep1 FSDP-sharded path
(`fsdp_shard_ep1_experts`) and the multi-node deferred sweep already cover it.

`modules_to_save` on any other EP-internal submodule is not supported. `reject_unsynced_trainable_params`
raises and names any trainable parameters left inside an EP module with no gradient sync, which would
otherwise drift across DP ranks. The sibling `reject_peft_lora_in_ep_layers`
(`halo/trainers/parallelism/adapter_rules.py`) rejects the use of stock-PEFT LoRA layers inside EP modules.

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

`examples/grpo/environmental/gptoss/vllm/gptoss-20b-code-contests-lora-ep4.yaml` is a full Environmental-GRPO
version of this that leaves the router frozen.

Under FSDP, `get_peft_model` upcasts adapters and `modules_to_save` copies to fp32. FSDP2 requires a uniform
dtype per shard group, so `_cast_peft_params_to_compute_dtype` casts trainable fp32 PEFT parameters to the
compute dtype before wrapping (to fp32 instead under `fp32_non_ep_params`). EP parameters are excluded by
identity, before the dtype test, so a deliberately-fp32 router or expert is not downcast (which would negate
`fp32_router` / `fp32_experts`).

EP parameters are FSDP-ignored, unless FSDP2 is managing the ep1 experts (`fsdp_shard_ep1_experts` at
`ep_group_size == 1`), in which case an fp32 router copy has its own shard group (see
[Data Parallelism](../parallelism/data-parallelism.md#fsdp2-strategy-by-mode)).

## Parallelism compatibility

| Mode | LoRA | QLoRA | Target restriction | Notes |
|---|---|---|---|---|
| DDP / FSDP | Yes | Yes | None | Standard path; QLoRA on a MoE needs `use_grouped_gemm: false` ([QLoRA](#quantized-training-qlora)) |
| HSDP | Yes | No | None | Pure DP or CP only, so expert adapters train at `ep_size: 1`. All replicas start from the first one's adapters ([HSDP](../parallelism/data-parallelism.md#hsdp-hybrid-sharded-data-parallel)). QLoRA is rejected, because `use_hsdp` is refused under QLoRA, which skips FSDP2 ([QLoRA](#quantized-training-qlora)) |
| EP | Yes | No | Attention + experts | Attention via PEFT; expert FFNs via native grouped adapters. QLoRA rejected: EP loaders materialize plain de-quantized weights, losing `Params4bit` |
| CP | Yes* | Yes* | None | *Attention-only CP supports adapters, but [dense Qwen3.5/3.6 hybrid CP2 SFT](../parallelism/context-parallelism.md#dense-hybrid-sft) rejects both LoRA and QLoRA. CP shards the sequence rather than the weights, so supported adapters are replicated, and the standard `from_pretrained` path preserves `Params4bit`. For QLoRA you need attention-only CP and a **dense** model, since an MoE goes through the grouped-GEMM loader, which rejects a quantized base |
| TP | Dense SFT only | No | Ordinary colwise/rowwise linear adapters | Native PEFT TP needs a pure TP mesh with DP=1 and `lora_dropout: 0.0` (omitting it gives you TRL's rejected 0.05 default). Other trainers, MoE and quantized bases remain rejected |
| EP+CP | Yes | No | Attention + experts | Both active |
| EP+TP | **No** | No | — | Both adapter kinds rejected; native TP LoRA is dense SFT with DP=1 only |
| ETP | Yes | No | Attention only | Expert adapters rejected at config time by `ParallelismConfig` (`expert_tp_size > 1` gives the replicated adapter half a partial, never-synced gradient) |
| EP+ETP | Yes | No | Attention only | Expert adapters rejected at config time, as under ETP |
| PP | **No** | No | — | Rejected, as a `peft_config` or an already PEFT-wrapped model, since the adapter save and resume are not stage-aware ([PP rejected combinations](../parallelism/pipeline-parallelism.md#rejected-combinations)) |

**EP.** The expert names [above](#expert-targets-and-fully-trained-modules-on-moe-models) use **native grouped
LoRA**. The adapters are stored in a grouped format as `[E_local, K, r]` and `[E_local, r, N]`, next to each
expert weight, and they are applied in the grouped-GEMM compute. They are also gradient-synced across the EP
group, like the experts. `lora_B` is zero-initialized, so the initial delta is zero. The frozen base experts
stay in bf16.

By default, a save writes a standalone adapter. If you need a servable HF checkpoint instead, set
`merge_expert_lora_on_save: true` to write one with the delta merged into the base. The unmerged adapter is
still written next to it, so you can resume from it. See [Merging adapters](#merging-adapters).

**TP / EP+TP.** The one TP configuration that supports native PEFT LoRA is dense SFT on a pure TP mesh, DP=1.
Colwise and rowwise linear adapters use PEFT's TP-aware factors and forward path. Halo validates the live
layout before training starts and puts DTensor and plain adapter parameters into separate optimizer groups.
You can restore an adapter-only checkpoint under the same TP layout, and the adapters you save are still
portable to an unsharded base.

`reject_lora_under_tp` in `halo/trainers/parallelism/adapter_rules.py` rejects everything else, including
non-default initializers, quantized bases, unsupported adapter options, MoE, EP+TP and every trainer other
than SFT. TP also rejects native grouped expert adapters, and with `expert_tp_size > 1` expert adapters are
rejected at config time.

### Adapters must train

`verify_adapters_trainable` (`halo/model_loading/parallel/peft_setup.py`) runs on the PEFT wrap when the
trainer is constructed. At that point no mode has wrapped the model yet, so it covers every mode. It raises if
there is a tuner layer without any trainable parameter for an adapter that is meant to train, that is, an
active adapter whose config is not `inference_mode`. It looks at every tensor in the layer's
`adapter_layer_names` (`lora_A`/`lora_B`, `lora_embedding_*`, `lora_magnitude_vector`, other tuners' own). It
reads the live `requires_grad`, and it holds no collective, since every rank builds the same wrap and would
raise the same way.

PEFT's wrap only leaves a parameter trainable if its `named_parameters()` name is under the `named_modules()`
name of a tuner layer. `UlyssesModel` omits the `original_attention` level from its names, so under CP the
wrap leaves every adapter frozen ([peft#4181](https://github.com/huggingface/peft/issues/4181)). In a mixed
run the wrap also freezes the native expert adapters, because they are not part of any tuner layer.

Construction undoes both before the check runs. The native expert adapters are marked trainable again
(`apply_expert_lora_trainability`). Under `UlyssesModel`, the same is done for every tensor held by an active
adapter that trains, except the weights its variant keeps frozen, through PEFT's own `set_requires_grad`
(`apply_cp_adapter_trainability`).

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

Every LoRA variant peaks at 30–32 GiB under EP, while full fine-tuning at this shape (batch 1) needs 79.0 GiB.
The difference comes from the frozen base, which has no gradients or optimizer state. All of the variants are
also faster than full fine-tuning, which reaches 12,121 tok/s/GPU. Training the experts alone is 5% faster
than training attention alone, because the grouped expert adapters fold into the grouped-GEMM compute.
Combining attention and experts is slower than either one on its own.

On `qwen3-30b-a3b` (128 experts) at `ep2`, experts-only r=64 makes 9.39% of the parameters trainable and runs
at 9,894 tok/s/GPU and 46.7 GiB. Expect throughput (tok/s/GPU) at batch 1 to vary by ±10% from run to run.

## Reference model handling

To get reference log-probs from the frozen base without a second copy of the model, non-CP offline GRPO and
Async GRPO with Environments both call `disable_adapter()`. Under EP, the mixin patches that context so that
it also reverts the native EP expert adapters (`install_ep_aware_disable_adapter`), which gives you the frozen
base for both adapter halves. The patch also covers TRL's `use_adapter(None)`, which online GRPO, DPO and KTO
use.

When `disable_adapter()` is entered, PEFT clears `requires_grad` on the adapters, and it restores the flag
when the context exits. If a reference pass is the first forward after an FSDP2 reshard, as in online GRPO at
`beta > 0` with no old-logps recompute, the context is entered on the sharded parameters and exits on the
unsharded copies that the forward registered. PEFT compares the registered parameters across the context to
catch this. Where they changed, it reshards every FSDP2 module inside the `PeftModel` and re-enables the
adapters, so that the flags are set on the sharded parameters (huggingface/peft#3839, #3938).

This reaches every group, because the trainer shards the `PeftModel` itself as the FSDP2 root. If you put a
wrapper above the `PeftModel`, the wrapper becomes the root, and PEFT does not reshard that. Under ZeRO-2 the
root stays gathered after a forward, so construction refuses this layout when an adapter tensor is in the root
group (`reject_peft_model_below_fsdp2_root`). ZeRO-3 reshards the root after its forward, so it passes.

An adapter tensor ends up in the root group if it is a LoRA or `modules_to_save` copy on `lm_head`, or the
token delta that a tied embedding and head share. The wrap keeps that delta in the root group, like every
tensor that is reachable under two names. Attention adapters are in the groups of the decoder layers, and an
untied embedding's adapters are in the backbone's. Both are inside the `PeftModel`, so they pass.

Explicit reference models (DPO, KTO, and the KL `reference_model` in self-distillation) are never
parallelized. Under EP or TP, you get a whole dense replica on every rank. Halo warns you about this, but does
not refuse the run.

You can avoid this by using LoRA with the adapter disabled, or by precomputing the reference log-probs.

If you are doing an expert-only LoRA run, Halo does not construct a `PeftModel`, so nothing switches its
adapters off. For these runs, DPO and KTO require `precompute_ref_log_probs`, and offline GRPO loads a frozen
base `ref_model`. The exact behavior per trainer is documented in
[DPO → Reference model](../training-methods/preference/dpo.md#reference-model) and
[Offline GRPO → Reference model](../training-methods/grpo/offline.md#reference-model). SMPO does not use a
reference model.

Online and async GRPO with `beta != 0` need a reference. If an adapter wraps the model, the disabled adapter
is the reference. If none does, as in a full fine-tune or an expert-only LoRA run (which builds no
`PeftModel`), they hold a frozen reference model. The script loads that base the same way it loads the policy,
and the trainer passes it to TRL, which would otherwise build an fp32 copy
([Online GRPO](../training-methods/grpo/online.md#grpo-objective-for-verifiable-rewards)).

This is an unparallelized replica per rank. If it exceeds half the free GPU memory, or 80% of the node's
available host RAM across its ranks, it is refused before it loads. You can avoid holding a reference by
adding an attention LoRA target or by setting `beta: 0`.

## Weight sync to the rollout server in online RL

Online and Async GRPO with Environments generate rollouts from a separate rollout server, vLLM or SGLang
([Rollout Servers](../infrastructure/rollout-servers.md#weight-sync)). The server loads no adapter unless
`rollout_adapter_sync` serves the policy as one, which works on SGLang and, for Inkling 2, on vLLM
([Adapter sync](../infrastructure/rollout-servers.md#adapter-sync)).

Otherwise each NCCL weight sync forwards every base weight with its adapter folded in, under base-model parameter
names (PEFT prefixes stripped, `lora_*` parameters skipped). Without the fold, the server would generate from the
un-adapted base.

The sync folds the adapters in as it sends the weights, one tensor at a time and out of place (`lora_folded`
in `halo/models/peft_adapters.py`, `lora_folded_data` in `halo/distributed/lora_fold.py`). For Linear,
Embedding, Conv and `target_parameters` layers, with `lora_bias` and DoRA, you get the value that PEFT's
`merge_adapter` would write on the same placement, bit for bit.

On FSDP2 shards, the fold can differ from a single-device merge by rounding, because the delta's contraction
is summed across shards. A Conv adapter there is folded on whole tensors and the result is resharded, since a
DTensor convolution would run on each rank's slice of the adapter rank. Every rank then holds the whole base
and adapter tensors, so this suits small convolutions like those of a patch embedding.

The fold never writes the frozen base. If PEFT merged in place and then unmerged, you would not get the base
back, because in bf16 `(w + d) - d` misses `w` by a rounding step wherever the two roundings do not cancel.
The fold only holds one tensor's temporaries at a time, so the most it adds to the sync's peak is one local
shard of the largest adapted tensor (a full copy on one device).

When the trainer is built, it refuses any PEFT layer that the fold does not cover (LoRA on
`nn.MultiheadAttention`, trainable tokens, quantized LoRA, a variant other than DoRA, a grouped conv). It also
refuses a LoRA on either half of a tied embedding pair ([Tied embedding pairs](#tied-embedding-pairs)), and a
PEFT adapter on a tensor that the sync's dense push does not send, because only that push folds PEFT adapters.
Such a tensor is an EP layer's expert weight, which takes native expert LoRA. Each sync checks the layers
again before it streams, and the targets as its dense push ends.

Both trainers share this path (`gather_and_send_weights` in `halo/trainers/grpo/rollout/weight_push.py`),
which also folds in the EP / FSDP2 / TP gathers; the fold is a collective on all ranks under FSDP2.

If you merge an export with `merge_peft_adapters.py`, it does not match the pushed values bit for bit, because
the two round differently. A bf16 run keeps its PEFT adapters in bf16 (fp32 only under `fp32_non_ep_params`).
The push computes each delta in bf16 and rounds it before adding it to the bf16 base, and
`merge_expert_lora_on_save` does the same for its PEFT adapters. `merge_peft_adapters.py` loads the saved
adapter through PEFT, which upcasts it to fp32, and adds the fp32 delta once, as `--streaming` does. With only
that single rounding, it is the more exact fold. Native expert LoRA folds at fp32 on every path.

On Qwen4-35B-A3B, the two folds were compared on the 130 attention and GatedDeltaNet tensors under a synthetic
trained adapter. They land one bf16 step apart on about 2e-4 of the adapted weights (measured on CPU). The
policy is the same, but Qwen4's bf16 router logits tie at the top-8 cutoff
([Qwen4](../models/qwen4_exp.md#environment-grpo-on-vllm)), so those steps reach the routing of every row.
When a LoRA trained four steps on the release is merged and served, its prompt log-probs are a mean 0.058 to
0.059 nats per token away from those of the server the run pushed to. This held on 29 rows of 16 to 8,000
tokens, on vLLM and SGLang alike, with two runs on each. At learning rate 0, the export and the push both
equal the release (vLLM).

## Tied embedding pairs

In some models, like Qwen3-0.6B and Gemma 4, the output head is tied to the input embedding
(`tie_word_embeddings: true`). If you put an adapter on `lm_head` or `embed_tokens` there, the two halves
train with different weights. A LoRA on the head leaves the input at `W` but gives the head `W + s·B·A`, and a
`modules_to_save` copy of one half replaces only that half. You can still train, save and resume such a run as
you would with any adapter.

PEFT's `ensure_weight_tying` makes the two halves share a single `modules_to_save` copy, so they still compute
with the same weight. It can only be set in a `LoraConfig` that you pass to the trainer, and the `lora_*`
fields never set it.

When you save an adapter, the copy is written under the keys of both halves, which PEFT's load requires. When
you resume from a save, Halo restores it as a single tensor.

The shared tensor matters when you want to write out the trained policy as a single model:

- The in-memory merge in `merge_peft_adapters.py` writes out the policy with the pair untied. It gives the
  head its own copy of `W` before folding. It also sets `tie_word_embeddings: false` on every config level
  that declares it, writes out both tensors and logs that it did this. The merged checkpoint can be loaded in
  transformers and gives you the trained logits. If the adapter does not touch the pair, or if both halves
  share one copy, then the pair stays tied in the merged checkpoint.
- The weight sync of online and async GRPO refuses any adapter on either half at construction, including a
  `modules_to_save` copy, because a server that is launched from the checkpoint holds the pair as a single
  tensor ([Rollout Servers → Construction gates](../infrastructure/rollout-servers.md#construction-gates)).
- The out-of-place fold (`lora_fold_targets`) refuses a LoRA on either half, because it writes the shared
  tensor once and both halves would get the delta. Because of this, neither the merged save nor the weight
  sync writes this kind of adapter. A `modules_to_save` copy of either half needs no fold. The merged save
  writes each half under its own key and the config untied
  ([Checkpoints](../reference/checkpoints.md#exported-configjson)). If the copy is shared by both halves, the
  merged save writes it once, under `embed_tokens.weight`, and writes the config as tied.
- The [streaming merge](#streaming-merge) also refuses an adapter on either half, including a single copy that
  is shared by both halves, because it keeps the key set and config of the base. It reads the tie the same way
  `from_pretrained` does: the config ties the pair, and the base does not store both halves under keys of
  their own with different values. On a composite, the flag is read from the root, which transformers reads,
  and from the text level, which vLLM reads, but not from a vision tower. If the config says that the pair is
  tied, but the base stores two different tensors, then the base loads untied, and an adapter on either half
  can be merged. If the meta device cannot build the base's class, then there is no shell to show which
  tensors the tie joins. If the config then says that the pair is tied, the merge refuses any adapter that
  rewrites a dense tensor. You can merge a dense adapter in memory instead.
- Native expert LoRA doesn't mix with a LoRA on either half, because there is no way to export such a run. The
  in-memory merge refuses the expert LoRA, and the streaming merge and the merged save refuse the LoRA on the
  tied half. Halo also refuses to construct the run, no matter what you set `merge_expert_lora_on_save` to
  (`reject_unexportable_tied_embedding_lora`). If you split the pair with a full copy instead
  (`lora_modules_to_save: [lm_head]` or `[embed_tokens]`), then construction requires
  `merge_expert_lora_on_save: true`, and the merged save writes the pair untied. If you have one copy that is
  shared between both halves (`ensure_weight_tying`), then construction also requires the flag, and the merged
  save writes the pair tied.
- When you pass a `PeftModel` and a new `peft_config` to SMPO, offline GRPO or teacher distillation, the
  trainer first merges the adapter that the model holds, and then applies the new wrap (`build_peft_model`).
  This raises if the adapter is on either half, even if it is a `modules_to_save` copy, because
  `merge_and_unload` would fold it into the shared tensor. You can merge it with `merge_peft_adapters.py`
  first, which writes the pair untied, and then train from that checkpoint. You can also leave out
  `peft_config` and continue training the adapter you have.
- vLLM's LFM2 and LFM2-MoE classes tie the pair whatever the config says, so they serve an untied LFM2 export with
  its input embedding as the head.

## Embedding models

In the embedding trainer, LoRA goes into the backbone in place and works on data parallelism only. If you train a MoE whose family has an EP layer, you also need to set `use_grouped_gemm: false`, which keeps the stock experts ([Embedding — PEFT / LoRA](../training-methods/embedding.md#peft--lora)).

## Quantized training (QLoRA)

With QLoRA you fine-tune with LoRA on a base that is quantized either to 4-bit or to 8-bit.

This works with DDP or FSDP, and if you have a MoE base that belongs to a family with an EP layer class, you
also need to set `use_grouped_gemm: false`. It also works under CP on a dense model, because CP keeps the
standard `from_pretrained` loader, which preserves `Params4bit`. The GPU test rows train dense Qwen3-0.6B, and
gpt-oss-20b with the stock experts through a save and reload.

AdamWBF16 optimizes only the bf16 adapter parameters and skips the frozen quantized base.

For EP, TP, PP and the grouped-GEMM MoE loader, `load_distributed_model` raises. Those loaders materialize
plain de-quantized weights, so the `Params4bit` are lost, and PEFT's 4-bit adapter dispatch fails. Pure ETP
also raises, because the gate reads `ep_group_size = ep_size × expert_tp_size`.

The dtype used for the base's 4-bit compute is taken from the precision of your run, so `bf16` or `fp16` on
the training config. It is not taken from TRL's `ModelConfig.dtype`. That field defaults to `"float32"`, which
would dequantize the weights and do all of the 4-bit matmuls in fp32. Nothing else in Halo reads this field.

QLoRA works for SFT and for the offline trainers, except that offline GRPO rejects it under CP. The online and
async GRPO trainers reject a quantized base at construction (`reject_unsyncable_model`), because the NCCL
weight sync sends the raw parameter storage under the base weight names, and a bnb-packed 4-bit base would
send non-floating-point tensors that corrupt the served policy. For RL, the supported adapter path is plain
LoRA ([Online GRPO](../training-methods/grpo/online.md#lora)).

When you run with `torchrun` and data parallelism, the 4-bit base cannot be sharded with FSDP2 because `fully_shard` rejects the non-float `Params4bit`. So the trainer skips FSDP2 and instead all-reduces the gradients of the small adapters across the ranks. Every rank holds a replica of the frozen base.

Because nothing wraps the model, the FSDP2 sharding knobs cannot take effect. If you set a non-default `use_hsdp`, `fsdp_reshard_after_forward`, `fsdp_reshard_after_backward` or `fsdp_defer_grad_sync`, the trainer rejects it at construction with an error that names the flags. The same gate applies to QLoRA under CP.

The other QLoRA launcher is `accelerate launch` with the DDP config (`multigpu_dp_config.yaml`). In that case accelerate is the one that wraps the model, and the sharding knobs only warn. Accelerate's FSDP2 configs cannot flatten the 4-bit tensors.

You can either pass a `BitsAndBytesConfig` to `load_distributed_model(..., quantization_config=bnb_config)`,
or load the quantized model yourself and pass it to the trainer along with a `peft_config`. If you want
8-bit optimizer states without a 4-bit base, set `optim: adamw_8bit`.

### FusedLinearCrossEntropy for long sequences

[Liger FLCE](liger-kernels.md) avoids materializing the `batch × seq × vocab` logits by fusing `lm_head` with the
loss. Qwen3-8B QLoRA r=32 all-linear at 32k peaks at 43.5 GiB with plain CE and 20.9 GiB with FLCE, so by peak it only
fits a 24 GB GPU with FLCE. Both ran at batch 1 with gradient checkpointing, Liger and FA4 on one B300, on Halo 1.1.0
or earlier. FLCE is SFT-only and disables entropy logging.

## Checkpoint saving

`save_model()` writes only the adapter weights, which are a few MB, unless `merge_expert_lora_on_save` makes
it write the merged checkpoint. Which saver does this, from which rank and with which collective depends on
the mode, and [Checkpoints](../reference/checkpoints.md#peft-lora-saving) covers each one. Three layouts are
specific to LoRA:

- If the run is **expert-only**, there is no PEFT model, so `save_expert_lora_adapters` writes the adapter. It
  synthesizes a config with `peft_type: EXPERT_LORA`, the base model path and its Hub commit, and every field
  the delta depends on (`r`, `lora_alpha`, `lora_dropout`, `use_rslora`, `expert_projections`).
- If the run **grew its vocabulary** (`added_special_tokens` past the checkpoint's padded rows), the grown
  embedding and an untied head are saved along with the adapters, even offline, and a resume restores them.
  Accelerate-managed FSDP and LoRA on one layer of an untied embedding pair are refused for this case
  ([Checkpoints](../reference/checkpoints.md#peft-lora-saving)). In an expert-only run there is no adapter to
  hold these rows. Its resume grows the frozen rows again, and `merge_expert_lora_on_save` writes them out
  whole. The merge grows the base to match ([Merging adapters](#merging-adapters)).
- When you save under **CP**, the wrapper's path segments (`.original_attention.`, extra `.model.`) are left
  out of the adapter keys, so the adapter loads onto a non-CP model. The same is done to the module paths in
  the `adapter_config.json` that is written (`exclude_modules`, and `target_modules` wherever it holds module
  paths). The live config still has the wrapper's spelling.

**Reloading elsewhere.** Attention adapters are saved with standard PEFT keys, so you can load them with a
stock `PeftModel.from_pretrained`. There are two exceptions. When PEFT loads an adapter, it rewrites the keys
through the base's checkpoint renames, which turns Laguna's `shared_experts` and Inkling 2's short-convolution
`weight_proj` keys into paths that no module has. It then drops those tensors with a warning. It also refuses
to load `out_proj` on Nemotron-H, which is only accepted by `apply_nemotron_h_patches`. The merge tools load
both whole ([Merging adapters](#merging-adapters)).

Native expert adapters do not load, because PEFT has no representation for grouped `[E, K, r]` tensors. If
PEFT finds adapter keys that it does not recognize, it only warns, unless you pass
`strict_adapter_check="error"` to the load.

Every directory holding native expert adapters therefore has a `peft_type` that PEFT doesn't recognize. It
says `EXPERT_LORA` if only experts are saved, or `LORA_WITH_EP_EXPERT_LORA` if attention and experts are.
Loading one of these outside of Halo raises on that label rather than returning a half-adapted model.

The mixed label keeps every `LoraConfig` field beside it, as well as an `ep_expert_lora` block with the
`r`/`lora_alpha`/`lora_dropout`/`use_rslora`/`expert_projections` of the expert half. For resuming training,
the tensors are read directly, and the file only to check the scaling.

The in-memory merge and convert paths check the markers, via `reject_expert_lora_adapter`, but as a fallback
they look at the tensor keys if there's no config or it has a stock `peft_type`. This way, an unmarked
directory with `.experts.<attr>.lora_{A,B}` keys is also refused. `merge_peft_adapters.py` sends this type of
adapter to the [streaming merge](#streaming-merge).

**Resume:** `restore_adapters` (`halo/checkpoint/parallel/adapters.py`) restores the trained adapters to the
rebuilt base, after all ranks have matched the file to the live adapters key for key and shape (see
[Checkpoints → Resume by parallelism mode](../reference/checkpoints.md#resume-by-parallelism-mode)). It also
raises if the LoRA scaling is different, since the names and shapes would still match and the delta would be
rescaled. Resume compares the scaling inputs recorded in the saved `adapter_config.json` (`lora_alpha`,
`use_rslora`, `use_dora`, `alpha_pattern`, and `lora_alpha` and `use_rslora` for the expert half) to those of
the live run, and raises if that file is missing.

The keys are saved in a normalized form, so under CP `remap_adapter_keys_to_live` has to map them back onto
the live wrapper's spelling, which it reads off the same PEFT selection the save made. This handles every
adapter-name spelling PEFT writes (`lora_A.default.weight`, `modules_to_save.default.weight`,
`lora_embedding_A.default`, a DoRA magnitude), and if the file has a key it does not produce, the check above
fails.

For a mixed run, the expert keys keep the CP wrapper's `model.` level when saved under CP. The restore matches
them to the live adapters by `plain_module_name`, so you can resume a mixed adapter at any `cp_size`. See
[Checkpoints](../reference/checkpoints.md#resume-by-parallelism-mode).

## Merging adapters

```bash
python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir path/to/adapter/checkpoint \
    --output_dir path/to/merged/model
```

Add `--task classification --num_labels N` if you're working with a classification model.

The tool supports causal LM, sequence classification, multimodal/VLM, and trust_remote_code models.
`--trust_remote_code` is on by default for a local base model and off for a Hub base model
([Scripts](../reference/scripts-reference.md#post-training-scripts)).

For large models, you should use `--device_map auto`. The tool refuses a map that places any modules on disk,
before PEFT loads the adapter. PEFT's load would write a copy of each shard that contains any modules placed
on disk, at the path of the shard relative to the working directory, which from `/` is the base's own file.
Use `--streaming` to merge such a base model.

The base is loaded through the class that the adapter's tensor keys point to. An adapter from a
`text_only_model: true` run has keys under `model.layers`, so the tool loads the text-only `*ForCausalLM`, not
the multimodal wrapper.

If the keys don't name a module of either class, the tool refuses to merge. Otherwise PEFT would apply the
adapter to the wrong class, matching nothing and only warning, and the tool would write out the plain base as
if it were a finished model.

`--fp32_norms` writes every normalization leaf in fp32, the same layout `convert_to_bf16.py` writes.

The family patches have to run first, because Nemotron-H's `out_proj` passes PEFT's target check only after
the patches are in place. They also stamp the config with run-scoped values. The merged `config.json` is
written inside `config_export_ready`, so those stamps do not appear there.

PEFT then loads the adapter. It takes the saved targets as the module paths they match on the base, via
`lora_target_paths` (`halo/models/peft_targets.py`), and its transformers v5 rewrite of a fused-expert MoE
leaves those paths as they are ([MoE models](#expert-targets-and-fully-trained-modules-on-moe-models)). But
the load also respells adapter keys through the base's checkpoint renames, and it drops the ones that become
paths no module has, like Laguna's `shared_experts` and Inkling 2's `*_sconv.weight_proj`. After
`PeftModel.from_pretrained`, the tool repairs this. It walks every tensor in the adapter file, and for each
one whose live value differs, it copies the file's value onto the tensor that a PEFT save writes under that
key. It logs one line with the number of tensors it copied. The map may have placed a module on `cpu` next to
a GPU, in which case its tensor is a `meta` placeholder and accelerate's offload hook holds the value. The
tool reads and repairs the value there, and PEFT's merge onloads the repaired value.

If the wrap does not build anything for a tensor, or builds it at a different shape, the tool raises before it
writes anything. Otherwise the merged model would be missing that tensor (`apply_adapter`,
`halo/checkpoint/tools/adapter_merge.py`). This is what you get when the `adapter_config.json` resolves to
different modules on this base than the file holds, like a saved `shared_expert_gate` copy that the config
does not name. `--streaming` folds the file by its saved names instead. `convert_to_bf16.py --check_inference`
loads an adapter the same way as the in-memory merge.

When `adapter_config.json` has the commit of the Hub base, as
[Checkpoints](../reference/checkpoints.md#peft-lora-saving) explains, the in-memory merge, the streaming merge
and `convert_to_bf16.py --check_inference` all read the base at that commit. If the default branch moves after
your run, you still fold into the same base. A source-schema family's merge also keeps the same config schema
and remote-code modules.

Stock PEFT doesn't record the commit unless you ask for it. An adapter without one merges into the default
branch, with a warning. You can name its commit with `--base_revision`. If the adapter has a commit, that flag
overrides it with a warning. It does not take a branch name but a commit hash, because each read of the base
would have to re-resolve a branch name.

If a run's `added_special_tokens` outgrew the checkpoint's embedding, the run trained on rows that no base
holds, and the adapter carries them ([Checkpoint saving](#checkpoint-saving)). So before PEFT loads the
adapter, the merge grows the base to match the adapter directory's tokenizer, using the same rule the run
used. The adapter load of `convert_to_bf16.py --check_inference` does the same. The base only grows if the
adapter directory's tokenizer has more ids than the base has rows and the base's own tokenizer fits those
rows. If a checkpoint's tokenizer already outruns its rows, it loads unchanged.

The added rows are set to NaN at first, so none is served from uninitialized memory. If the adapter does not
carry those rows, some stay unset (the input embedding's, or an untied head's). They are rebuilt as the mean
of the checkpoint's rows, with a warning. The run itself drew them by transformers' mean resizing and an
adapter run keeps them frozen, so the rebuilt rows match the run's to within that draw (`apply_adapter`,
`halo/checkpoint/tools/adapter_merge.py`).

The merge also re-applies the run's two training sidecars to the merged model and copies both to the output.
`training_provenance.json` records the GptOss sinks policy. The biases in `router_balancing_biases.pt` are
written to the model's native routing-bias slots, in fp32, so the merged model routes on the trained bias. If
a router's family has no slot, then it trained a transient bias that no checkpoint carries, and the merge
drops it (and names the routers in its log).

The in-memory merge refuses to merge native EP expert-LoRA adapters. This happens if the adapter has a
`peft_type` of `EXPERT_LORA` or `LORA_WITH_EP_EXPERT_LORA`, or if any of its tensor keys end at
`.experts.<attr>.lora_{A,B}`. It refuses them because `PeftModel.merge_and_unload` silently drops the grouped
expert deltas. `convert_to_bf16.py --peft` has the same refusal. Only the grouped expert namespace is refused.
A stock PEFT adapter on a per-expert `nn.Linear` MoE, where the keys look like
`.experts.<i>.<proj>.lora_A.default.weight`, is merged normally.

`merge_peft_adapters.py` sends such an adapter, expert-only or mixed, to its
[streaming merge](#streaming-merge), which folds both halves and the balancing sidecar, except on the families
and adapters it refuses. You can also fold at training time by setting `merge_expert_lora_on_save: true`,
which writes the merged servable checkpoint for expert-only and mixed runs alike. For an expert adapter that
the stream refuses, that is the only fold.

A run under `frozen_quantized_experts` refuses `merge_expert_lora_on_save`. Its saved adapter goes through
`halo run export-engine-adapter`, which writes it as the one vLLM loads
([Inkling 2 → Serving a saved adapter](../models/inkling2.md#serving-a-saved-adapter)). If an Inkling 2
adapter was saved on 1.3.0rc2, it is refused by name ([Inkling 2 → LoRA](../models/inkling2.md#lora)).

In each merged training checkpoint you also find the unmerged adapter, in `resume_adapter/`. Resume restores
it onto the base, so the run continues from its trained adapters rather than the fold
([Merge-on-save checkpoints](../reference/checkpoints.md#merge-on-save-checkpoints)).

You can only use `merge_expert_lora_on_save` if the run has native grouped expert adapters, so
`lora_target_modules` must name at least one expert projection. Otherwise
`reject_unmergeable_expert_lora_save` raises.

Both halves are folded. The expert deltas are folded by each layer's `gather_expert_state_dict`. The PEFT
(attention) deltas go through the [weight sync's fold](#weight-sync-to-the-rollout-server-in-online-rl), which
adds them out of place to each tensor as it is written. The save never writes to the frozen base, so training
continues unchanged. All of this is done in the gathered EP save under mixin-managed FSDP2 (torchrun), and it
is rejected under accelerate-managed FSDP and with `save_sharded_ep: true`.


### Streaming merge

`merge_peft_adapters.py --streaming` (automatic when the adapter contains native expert LoRA, which the
in-memory merge refuses) does not load any weights into a model. It reads each tensor of the base model's
safetensors shards, folds the adapter into the ones it targets and writes the result through the streaming
shard writer. Host memory therefore holds the adapter, one tensor, the fp32 expert deltas of the layer being
folded and the writer's parts, which is about one expert layer's fp32 delta times a small factor (the
preflight budgets 3x). At 397B scale this is tens of GB per layer.

Linear LoRA (rslora, rank and alpha patterns, a LoRA bias) and DoRA are folded through PEFT's own layer, so
each tensor is the same as in the in-memory merge. Native expert LoRA is folded as
`scaling * bmm(A.float(), B.float())` through the family's `ExpertLayout`, on any subset of projections, and
uses the same arithmetic as the weight sync and the merge-on-save.

`modules_to_save` tensors replace the base model's. The balancing sidecar's biases are written to their native
slots at fp32, as the [in-memory merge](#merging-adapters) writes them.

A `training_provenance.json` that records neutralized GptOss sinks is re-applied. The merge writes every sink
tensor at its dtype minimum, as `reset_sinks.py` does.

A linear adapter's module path, a `modules_to_save` name and a balancing slot are each translated to the key
the base stores them under, by the renames `from_pretrained` applies. The renames are planned on a weightless
shell of the class the base's config names, so a module that the hub layout spells differently folds into its
hub key. GLM-5 Next stores `forget_gate.f_a_proj` as `f_a_proj`, and Laguna stores
`gate.e_score_correction_bias` as `experts.e_score_correction_bias`. The shell's class comes from the base's
config, so a remote-code base needs `--trust_remote_code`, which is off by default for an adapter on a Hub
base.

The meta device cannot build Ling-3.0's remote code on the hub's `rope_scaling: null`. For such a class, each
tensor folds under the key spelling its module path, provided the base stores every one that way and its
config ties no embedding pair.

Expert tensors are matched under the layer's module path. Tensors keep the base's stored dtype and key
spelling, balancing slots aside, so `--dtype` is ignored (logged) and `--device_map`, `--fp32_norms` and
`--task classification` are refused.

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
