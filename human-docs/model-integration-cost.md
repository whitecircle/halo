# Model integration cost

Halo adds distributed behavior as layers and wrappers around the HuggingFace model, not as a fork of
it, so adding a new model family doesn't take much code. See [Supported models](models.md) for what
is already supported.

Plain FSDP2 needs no code. Any `AutoModelForCausalLM` trains as is, including multimodal
checkpoints, which load through the full vision-and-text class. You only write code to add
parallelism:

```txt
HuggingFace model load
  -> thin EP layer or CP wrapper (subclass a base class)
  -> registers by naming the HF class it claims
  -> existing FSDP / EP / ETP / checkpoint paths
```

## What an EP layer costs

To add a MoE family you write one file under `halo/distributed/expert_parallel/families/`, naming
the HF MoE class it claims, and one import line in the family roster. You also write one frozen
`MoEFamilySpec` (`halo/models/moe/family_specs.py`), which holds its config `model_type` spellings
and capabilities.

- EP layers subclass a common base. If a family's expert-weight layout matches an existing one, you
  can subclass that instead. Laguna reuses GLM-4's in 21 lines, Qwen3-Next reuses Qwen3.5-MoE's in
  25, and Qwen3.8-Flash-Next and Qwen4 share one layer over Qwen3-Next's in 12.
- Every other EP layer file is under 90 lines, except Muse Spark's at 92. Inkling 2 and Muse Spark
  share one mixin for their frozen quantized expert banks
  (`halo/distributed/expert_parallel/moe_layer/frozen_banks.py`).
- GPT-OSS is the outlier at 168 lines, since it has interleaved, biased gate/up weights and its own
  clamped SwiGLU compute.

Context parallelism works the same way. You write one `UlyssesAttention` subclass in
`halo/distributed/context_parallel/families.py` that says which attention classes it wraps. Both
registries are built from the subclass tree, so if you write the class it gets used.

Pipeline parallelism only splits a family once its backbone class is registered in
`halo/distributed/pipeline_parallel/families.py`. Any other family is refused by name before a
weight loads.

Dense models use HuggingFace's own `base_model_tp_plan` for tensor parallelism. MoE models shard
attention only, and the one list to edit is `TP_SHARDABLE_ATTENTION_CLASSES`.

## Vendoring

If you need a model that transformers doesn't ship yet, you can vendor it. Put its
`configuration_*.py` and `modeling_*.py` under `halo/models/<name>/`, register them on import and
add a CPU test that proves the registration. Remove the copy once upstream ships the model.

Halo doesn't vendor any models. The only model classes it adds are the sequence-classification heads
that transformers doesn't ship, for Gemma 4, Qwen3.5/3.6 MoE and Muse Glimmer
(`halo/models/upstream/seq_cls_heads.py`).

The step-by-step procedure for each mode is in
[Adding a Model](../agent-docs/models/adding-a-model.md) ↗.
