# Context Parallelism (CP)

CP splits long sequences across GPUs with Ulysses sequence parallelism, using all-to-all communication in
the attention layers. Use it when a sequence is too long to fit in single-GPU activation memory. You can run
it on its own or combined with EP for MoE models.
[GPU Training Theory → Activations](../reference/gpu-training-theory.md#activations) explains why activation
memory grows with the tokens a GPU holds and does not shrink when the parameters are split.

`data_parallel_size = world_size / cp_size`, and gradient sync always spans all `world_size` ranks.
CP does not combine with TP, since both partition the same contiguous rank blocks and TP has already
cut the head count that Ulysses redistributes.

## How Ulysses works

Naive sequence chunking breaks cross-chunk attention, so Ulysses redistributes tensors around the
attention kernel instead. Each GPU holds `S/cp_size` tokens and all heads. One all-to-all of Q, K and
V swaps that to the full `S` tokens and `H/cp_size` heads for the attention compute, and a second
swaps the output back. The backward runs the same two in reverse. This is exact because multi-head
attention is independent across heads.

Packing Q, K and V into one exchange takes two collectives per layer each way, against four with one exchange per
tensor. On 8× B300 (1.2.0, three rounds), Qwen3-8B CP2 at s4096 runs 4.4% faster with it and gpt-oss-20b ep8 × cp2
runs 3.7% faster. Long sequences stay flat (cp4 at s16384 −0.4%, ep8 × cp8 at s32768 −0.1%).

![Ulysses attention: RoPE runs on the local chunk, one all-to-all on Q, K and V scatters heads and gathers the sequence so each rank attends over the full sequence with 16 of 64 heads, and an all-to-all on the output restores the per-rank chunk layout](../assets/diagrams/ulysses_attention_flow.png)

![An SFT training step under CP: the wrapper narrows the batch to one contiguous sequence chunk per rank, embeddings and every decoder layer run on that chunk (Ulysses attention, then the MLP or MoE), the head scores the chunk from sharded logits or fused with the loss with no logits plane, and the loss is scaled by cp_size over the CP group's all-reduced token count](../assets/diagrams/cp_training_step.png)

## Implementation

`UlyssesModel` (`halo/distributed/context_parallel/ulysses_model.py`) is the entry point. The CP loaders
construct it over the loaded model, and the trainer adopts its `CPConfig`. The all-to-all
(`UlyssesAllToAll`, `all_to_all.py`) is a custom autograd function that packs every tensor it carries
into one buffer, laid out by destination rank, and runs one `all_to_all_single`. `sequence_to_heads`
scatters the heads of Q, K and V and gathers the sequence (GQA's K/V and MLA's narrower V keep their own
head counts and head dims). `heads_to_sequence` swaps the output back. The backward runs the opposite
swap on the gradients.

The per-family attention wrappers in `families.py` subclass `UlyssesAttention` (`ulysses_attention.py`),
which has a single forward path. It applies RoPE (and any position-dependent scale) to the local chunk
before the all-to-all, so no position gather is needed, then runs Flash Attention with native GQA in
`[B, S, H, D]`, with zero transposes. The MLA families (GLM4 MoE Lite, Mistral4) share
`MLAUlyssesAttention`, which applies RoPE to the rope half of each head. Its `_attend` right-pads V to
`qk_head_dim` where `v_head_dim` differs, runs flash and crops back.

### Loss computation

CP computes loss per chunk with two corrections:

1. The causal label shift (`logits[:-1]` predicts `labels[1:]`) loses one prediction at each chunk
   boundary, so a non-final rank uses its last logit to predict the first token of the next chunk.
2. The loss is a globally normalized sum. Completion-only training distributes tokens unevenly across chunks, so a per-rank `reduction='mean'` would bias the gradients. Each rank computes `loss_i = cp_size * local_sum / global_tokens`, where `global_tokens` is the all-reduced count of non-masked tokens. FSDP2's gradient average over the CP ranks cancels the `cp_size` factor, so every token of a CP group's rows has the same weight. The fp32 `local_sum` is computed over checkpointed chunks of the rank's logits (`chunked_token_sum`, as the pipeline's last stage scores them), so no fp32 copy of the chunk's logits plane is built.

This form is rank-varying and is used for the gradient path only. Under `torch.no_grad()` (the eval
loop), the wrapper all-reduces the CE sum and the aux term over the CP group and returns that
rank-uniform value. HF's DP-scoped metric gather keeps a single CP sibling's copy as `eval_loss`, so a
chunk-partial copy would bias it by that chunk's share of loss tokens.

The MoE router aux loss takes no `cp_size` factor. Each rank's `load_balancing_loss_func` sees only
its chunk's router logits, so the term is chunk-local: the load and the mean router probability of
that chunk. The FSDP average over CP ranks then trains the mean of the per-chunk terms at
`router_aux_loss_coef`. This is not the whole-sequence term, because a product of means does not
split across chunks, and a `cp_size` factor would only scale it `cp_size`×.

The GRPO scoring path calls `forward_hidden_states` on the CP wrapper, which returns this rank's backbone hidden
states without constructing vocabulary-wide logits. `cp_shift_against_full_labels` then pairs them with the full
row's next-token labels, and the vocabulary-chunked output head scores those targets. Offline GRPO's objective sum
(per row under `loss_type: grpo`) and SMPO's per-sequence sums reduce through `cp_sum_rows` in
`halo/distributed/context_parallel/sequence_chunks.py`, an autograd-aware SUM whose backward supplies the CP factor
canceled by world-wide mean gradient synchronization. They must not also apply the SFT loss's explicit `cp_size`
multiplier. Offline GRPO uses this path for training, evaluation and reference scoring, while online and
environmental GRPO do not declare CP. See [Offline GRPO](../training-methods/grpo/offline.md#reference-model) for
the reference and resume contract.

### Fused head loss

Without the fused head loss, each rank scores its chunk from the model's bf16 logits plane, cast to fp32 one
checkpointed chunk at a time ([Loss computation](#loss-computation)), so the plane and its gradient stay in bf16.
The fused loss is used when the run resolves Liger's `fused_linear_cross_entropy` on for the family, either because
it is requested in `liger_kernel_config` or because it is the family default (GLM-4.7-Flash). A training forward
then keeps one position's logits (`logits_to_keep=1`), takes the backbone's final hidden states, and scores them
through Liger's fused linear cross-entropy under the family's verified head transform. `fused_head_ce_sum` in
`halo/model_loading/liger/cross_entropy.py` folds the hidden and logit scale onto the hidden states, runs the
softcap in the kernel and cuts the vocabulary on the weight.

The fused loss builds no logits plane and accumulates the weight gradient in fp32. It uses the same boundary
pairing, token normalization and aux term as the logits loss. The forward returns `logits=None` and the chunk's
`token_accuracy`, so SFT logs accuracy but no entropy, as FLCE does without CP. On GLM-4.7-Flash at ep8 × cp4 and
65,536 tokens (1.2.0), the peak falls from 53.30 to 46.99 GiB (−11.8%) and the step-1 loss agrees within 7e-8
relative.

Eval forwards keep the logits loss. A training forward without labels returns the full logits, with one warning,
because only a labeled forward (SFT) runs the fused loss and SMPO scores its pairs from those logits. A forward
also keeps the logits loss, with one warning, when it cannot take the fused path: the model has no `logits_to_keep`
parameter (Bailing's remote code), a PEFT tuner or a non-`nn.Linear` module sits on the output embedding, the
transform probe cannot verify the head path, or a logit scale sits over a biased head. The model's own head stays
unpatched under CP, since the wrapper never passes it labels.

If a model returns an `aux_loss` but its config declares no `router_aux_loss_coef`, Halo raises, because
a stand-in weight would train a different objective than the same config without CP. Set the field
through `model_init_kwargs`, or turn the aux loss off for that family with `moe_balancing`.

## Requirements

`cp_size` must divide the NVLink domain (`gpus_per_node` on a standard node, the rack on NVL72), so
that Ulysses' all-to-alls per attention layer stay on NVLink. `cp_size=3` on an 8-GPU domain is
rejected at config time, before the model loads (`_reject_cp_locality`).

CP requires Flash Attention. `reject_unsupported_ulysses_model` raises `CPConfigError` for any
`_attn_implementation` outside `SUPPORTED_ATTN_IMPLEMENTATIONS` (FA2, FA3, FA4), so `eager`, `sdpa` and
a hub kernel label are rejected. When CP is active, `load_distributed_model` switches `flex_attention`
to the architecture's flash kernel (FA4 on Blackwell, FA3 on Hopper, else FA2;
[Flash Attention → Context Parallelism](../optimization/flash-attention.md#model-specific-handling)). A
wrapper can declare `REQUIRES_FLASH_ATTN_LABEL = False` to waive the check (Bailing; see
[bailing.md](../models/bailing.md#cp-wrapper)).

The check reads the declared implementation. The kernel that CP calls is the one that matches the
architecture, except that FA4 is refused where `supports_fa4_backward` refuses it: for GLM-4 MoE Lite's
latent attention in every run, as a precaution, and for head_dim-256 attention in a deterministic one
([Flash Attention → Supported backends](../optimization/flash-attention.md#supported-backends)). Where a
deterministic run would otherwise fall back to SDPA for such a model, the loader under CP labels it with the
kernel that CP calls (FA2 on Blackwell), so the auto-detected default passes the check. Leave
`attn_implementation` at that default.

The Ulysses call passes the same `deterministic` flag transformers gives its own flash calls
(`FLASH_ATTENTION_DETERMINISTIC`, set by `full_determinism` before the load) to that kernel, so a
deterministic run gets the kernel's deterministic backward under CP too.

`cp_size` must divide both the Q and the KV head count. GPT-OSS (64 Q and 8 KV heads) runs CP8 at
8 Q and 1 KV head per rank and CP4 at 16 Q and 2 KV heads, and rejects CP3.

These model checks, including the sequence-axis refusals below, run on a meta-device shell of the model
before any weight is read (`reject_unsupported_structure`) and again on the loaded model at the CP wrap.

The sequence length must be a multiple of `cp_size`. `scripts/training/sft.py` sets
`pad_to_multiple_of=cp_size`, and the collator factory picks a padding collator that rounds each batch up, so
you do not need to build one by hand. If a ragged batch still reaches SFT's `compute_loss`, it is right-padded
there. That padding needs the tokenizer's `pad_token_id`, so a `processing_class` without one raises rather
than padding with vocabulary token 0.

CP only supports right-padded batches. The Ulysses path ignores `attention_mask`: it calls dense
flash attention with `causal=` and has no varlen path, so it only tolerates padding that a causal
mask would already ignore. Left-padded batches are rejected, because every real token would attend
to the leading pads and the loss would silently differ from the same batch without CP.

Every loader of a CP trainer collates through `LeftPaddingGuard`, which checks each batch's
`attention_mask` on the host before it moves to the device, so the CP forward does not need to read
anything back from the GPU to check it. The wrapped model receives the chunk's mask only where its router
aux loss reads it (`output_router_logits`, which keeps padding out of the aux statistics). Elsewhere it
gets no mask, and transformers' flash mask construction reads nothing back.

SMPO's collator left-pads prompts and emits no `attention_mask`, so the guard has nothing to check.
SMPO builds the forward's rows by concatenating chosen and rejected on the device and flushes every
row left, so every pad trails the completion and any batch size works.

Offline GRPO's CP collator right-pads each joined prompt+completion row
([Offline GRPO](../training-methods/grpo/offline.md)).

### Supported model architectures

The validator and patcher share two class-claim maps, `ULYSSES_ATTENTION_MAP` for `UlyssesAttention`
subclasses and `ULYSSES_GATED_DELTA_MAP` for `UlyssesSequenceLayerBase` subclasses. Both are built
from the `HF_MODULE_NAMES` of registered wrappers, and a duplicate HF name raises.

| Layer class | Wrapper | Family specifics | Page |
|---|---|---|---|
| `GptOssAttention` | `GptOssUlyssesAttention` | split-halves RoPE; sinks must be reset | [gpt-oss.md](../models/gpt-oss.md) |
| `Qwen3MoeAttention` (Qwen3 MoE) | `Qwen3MoeUlyssesAttention` | Q/K RMSNorm | [qwen3.md](../models/qwen3.md#qwen3-moe) |
| `Qwen3Attention` (Qwen3 dense) | `Qwen3MoeUlyssesAttention` (reused) | Q/K RMSNorm | [qwen3.md](../models/qwen3.md#qwen3-dense) |
| `Qwen3VLTextAttention` (Qwen3-VL text branch) | `Qwen3MoeUlyssesAttention` (reused) | Q/K RMSNorm | [qwen3.md](../models/qwen3.md#qwen3-vl) |
| `Glm4MoeLiteAttention` | `Glm4MoeLiteUlyssesAttention` | DeepSeek-V3 MLA: separate qk/v head dims | [glm4.md](../models/glm4.md) |
| `Mistral4Attention` | `Mistral4UlyssesAttention` | MLA: separate qk/v head dims, llama-4 scaling | [mistral4.md](../models/mistral4.md) |
| `Qwen3_5MoeAttention` / `Qwen3_5Attention` | `Qwen3_5MoeUlyssesAttention` | post-attention sigmoid gate + partial RoPE | [qwen3_5.md](../models/qwen3_5.md#cp-wrapper) |
| `Qwen3_5GatedDeltaNet` (dense sequence layer) | `Qwen3_5UlyssesGatedDelta` | full-row head redistribution before convolution and recurrence; CP2 only | [qwen3_5.md](../models/qwen3_5.md#cp-wrapper) |
| `BailingMoeV2Attention` / `…FlashAttention2` / `…SdpaAttention` (Ling 2.0) | `BailingMoeV2UlyssesAttention` | fused `query_key_value`, `dense` output projection, Q/K norm before partial RoPE | [bailing.md](../models/bailing.md#cp-wrapper) |
| `Cohere2MoeAttention` | `Cohere2MoeUlyssesAttention` | interleaved fp32 rotary on sliding layers only; full-attention layers are NoPE | [cohere2-moe.md](../models/cohere2-moe.md) |
| `MuseGlimmerTextAttention` | `MuseGlimmerUlyssesAttention` | weightless Q/K RMSNorm, Q scaled by `qk_scale_factor`, sigmoid output gate; RoPE only where the decoder hands position embeddings (`ROTATES_ONLY_GIVEN_POSITIONS`); `cp_size` ≤ 2 | [muse-glimmer.md](../models/muse-glimmer.md#parallelism) |

Every other attention class raises `CPConfigError`, and a model carrying state along the sequence axis (linear
attention, sequence-axis convolutions, window pooling) is refused by class name unless its sequence layer has a
CP implementation. The [Compatibility matrix](../models/README.md#compatibility-matrix) gives the verdict per
family, and each family's page explains why.

### Dense hybrid SFT

Dense Qwen3.5/3.6 text towers run unpacked, full-fine-tuning SFT at CP2. For a released multimodal
checkpoint, set `text_only_model: true` to load its text tower. The linear-attention key and value
head counts must both be divisible by CP2, and the value heads must be a multiple of the key heads.
Use right-padded rows, because this path does not pass a padding mask into each linear-attention
layer. The hybrid path refuses MoE, adapters, quantized weights, packed rows, multimodal models,
cache use and other trainers.

## CP with EP

EP is orthogonal to DP while CP reduces it, so `data_parallel_size = world_size / cp_size` whether
EP is on or off. CP does its all-to-all in attention, and EP does its DeepEP dispatch and combine in
the MoE block, at different points of the forward pass.

In **orthogonal mode** (`cp_size == world_size`) one CP group spans all ranks and DP=1. In **partial
mode** there are `world_size / cp_size` CP groups, each on a different batch.

CP always needs gradient sync when `world_size > 1`, even at DP=1, because each rank holds partial gradients from its chunk. `DistributedTrainerMixin` applies FSDP2 across all ranks, except under QLoRA, which skips FSDP2 and instead averages its trainable gradients in a bucketed all-reduce once per optimizer step ([Data Parallelism](data-parallelism.md)). For EP+CP, the same wrapper runs with EP parameters in `ignored_params`, and across several NVLink domains it shards over the EP group and defers the cross-replica average ([Topology rules](README.md#topology-rules)).

EP+CP needs node-local EP filling the NVLink domain. On 8 GPUs, ep8 with cp2, cp4 or cp8 gives DP4,
DP2 or DP1 ([Topology rules](README.md#topology-rules)).

**Pure CP on a MoE still gets EP layers.** `load_cp_model` builds an `ep_size == 1` EP config when
`needs_ep_layers` holds and the model is a MoE with a family spec, so the MoE blocks use the
[grouped-GEMM](../optimization/grouped-gemm.md) expert path instead of the stock per-expert loop. The
same condition turns off Liger's routed-expert swiglu/geglu, so without the EP layers the model would
lose those kernels and gain no speedup. Dense models under CP get no EP config.

## Usage

```bash
# CP-only (any supported model, long sequences)
torchrun --nproc_per_node=4 scripts/training/sft.py \
    examples/sft/qwen3/qwen3-4b-ultrachat.yaml --context_parallel_size=4 --packing=false

# EP+CP (MoE, node-local EP with ep_group_size equal to the NVLink domain)
torchrun --nproc_per_node=8 scripts/training/sft.py \
    examples/sft/gptoss/gptoss-20b-multinode-ep.yaml \
    --expert_parallel_size=8 --ep_scope=node --use_grouped_gemm=true --context_parallel_size=2 --packing=false
```

Both example configs set `packing: true`, which is refused under CP, and the gpt-oss one sets `ep_scope: global`, which
is also refused under CP, so the commands override them. The gpt-oss one also pins the per-expert loop for its ep16, so
its command turns grouped GEMM back on.

From Python, pass `parallelism_config=ParallelismConfig(ep_size=8, cp_size=8)`.

### Checkpoint saving

`save_cp_checkpoint` is for CP runs with no EP layers. A MoE has EP layers at the default
`use_grouped_gemm: true`, and the saver ladder checks for EP layers first, so EP+CP and an
`ep_size=1` MoE take the EP save, which strips the `.original_attention.` prefix itself.

`trainer.save_model(output_dir)` gathers on every rank and the FS-aware save rank writes.
`_find_cp_wrapper()` finds the wrapper on the compile-unwrapped model, either directly or under
PEFT. The wrapper's `state_dict()` remaps `.original_attention.` keys to standard paths and drops
the duplicate dense `.mlp.{gate,up,down}_proj` keys, but only for layers with routed experts, so
dense layers keep their MLP weights.

On resume, CP is a Path B mode, so the trainer skips the checkpoint weight-reload (the CP wrapper
changes the module tree). The training scripts point `model_name_or_path` at the checkpoint instead,
so `load_distributed_model` loads the trained weights at construction. A model not constructed from
the checkpoint raises rather than silently continuing on its current weights.

Configured FP32 masters are restored before the CP wrapper is installed
([Load precision](../models/README.md#load-precision)).

Trainer state is restored, and so are LoRA adapters. Their saved CP-normalized keys are remapped
back onto the live wrapped names, and a wholesale key miss raises.

`load_best_model_at_end` is refused at construction for CP full fine-tunes, because base weights
only load at construction and the best checkpoint cannot be reloaded in place. See
[Checkpoints & Resume](../reference/checkpoints.md).

## Optimizations

With native GQA, K and V are kept at their own head count (no `repeat_kv`), and the `[B, S, H, D]`
layout avoids the transposes. The all-to-alls run in native BFloat16, with Q, K and V in one buffer.

`torch.compile` traces the exchange without a graph break, though the reentrant checkpointing CP
forces still breaks the graph. Its throughput effect under CP is not measured. Use Liger (on by
default).

## Limitations

**Trainers.** CP is declare-to-enable (`SUPPORTS_CP`, default `False`). Offline GRPO
under CP requires full fine-tuning: it rejects PEFT and native expert LoRA at any `kl_beta`, and an
explicit `ref_model`, since it scores the run-start reference through the distributed policy
(`reject_offline_cp_options`). A trainer that does not declare CP raises at construction, and its entry script
rejects `--context_parallel_size > 1` earlier through
`parallelism_config_from_args(..., trainer_cls=...)`, which reads the same flag.
[Trainer Compatibility](../reference/trainer-architecture.md#trainer-compatibility) has the full matrix. Nothing
inspects a trainer's loss for CP-safety, so a new trainer must verify its own objective before
declaring the flag.

**Models.** CP takes only the wrappers in the [table above](#supported-model-architectures), and anything
else raises `CPConfigError`. Unregistered linear-attention, sequence-axis convolution and window-pooling
blocks are rejected even when the surrounding attention is wrapped.

**Generation.** `UlyssesModel.generate()` raises, because each rank holds one sequence chunk and the
Ulysses attention has no KV-cache path. Generate from a saved checkpoint without CP.

**Axis combinations.** CP can only be combined with EP ([allowlist](README.md#supported-combinations)).
EP alone shards experts but not activations, so it runs out of memory at the long sequences CP is for.

**Knobs.** Everything below raises unless the verdict says otherwise.

| Knob | Under CP | Gate |
|---|---|---|
| `packing`, `padding_free` | rejected — the Ulysses path runs a dense causal kernel with no per-document boundaries | `halo/data/collators/factory.py`; `reject_cp_packed_collator` re-checks a hand-built collator |
| left-padded batches | rejected on **every** batch, on the host at collation (not cached — a prompt-left-padding collator pads only its ragged batches) | `LeftPaddingGuard` in `context_parallel/sequence_chunks.py`, applied by `DataParallelLoaderMixin._loader_collate_fn` |
| `attn_implementation` | must resolve to FA2/FA3/FA4. `flex_attention` is auto-switched with a warning, and `eager`/`sdpa` are rejected, except for a wrapper declaring `REQUIRES_FLASH_ATTN_LABEL = False` (Bailing), which runs on any label | `SUPPORTED_ATTN_IMPLEMENTATIONS`, `reject_unsupported_ulysses_model` |
| `init_from_scratch` | accepted ([Pre-training](../training-methods/pretraining.md#random-initialization) says what each rank draws). GptOss is rejected: its drawn sinks train, so `reset_sinks` cannot neutralize them, and the Ulysses kernels drop the sink column | `model_loading/parallel/keyed_init.py`, `reject_unsupported_load` |
| `reset_sinks: false` on GPT-OSS | rejected at model load — the CP attention kernels drop the sink column, so live sinks would misnormalize the softmax in every layer | `reject_unsupported_model`, re-checked in `GptOssUlyssesAttention` |
| `label_smoothing_factor > 0`, `loss_type: dft` | rejected — the Trainer pops `labels` and pairs full labels with this rank's chunk logits | `reject_cp_trainer_args` |
| `compute_metrics`, `preprocess_logits_for_metrics` | rejected whenever set, not only under `eval_strategy`, because a direct `evaluate()`/`predict()` hits the same misaligned chunk-logits path. Eval under CP is loss-only | same |
| SFT's metrics (`mean_token_accuracy`, `entropy`, `aux_loss`, `num_attended_tokens_seen`) | scored on the rank's chunk against the full labels, accumulated locally per micro-batch and reduced once per log, as in every mode ([SFT loss and metrics](../reference/trainer-architecture.md#sft-loss-and-metrics)); under the [fused head loss](#fused-head-loss), accuracy is the chunk's `token_accuracy` weighted by its supervised targets, and there is no entropy | `halo/trainers/sft.py` (`_record_loss_metrics`) |
| multimodal inputs (`pixel_values`) | rejected — text-only | `context_parallel/ulysses_model.py` |
| `fsdp_shard_ep1_experts: false` | rejected — the CP path shards `ep1` experts unconditionally, so the flag would be a silent no-op | `_reject_fsdp_settings` |
| `accelerate launch` | rejected — CP requires `torchrun` | `reject_unsupported_run` and `reject_custom_parallelism_under_accelerate` |
| `gradient_checkpointing` | supported; `use_reentrant` is forced to `True` (warned when the config sets `false`; [rule](../optimization/flash-attention.md#usage)) | `DistributedTrainerMixin._apply_training_args_overrides` |
| `use_liger_kernel` | supported; the model's own `cross_entropy` and `fused_linear_cross_entropy` patches are off (an explicit `cross_entropy` is warned), and a resolved `fused_linear_cross_entropy` runs in the CP wrapper ([fused head loss](#fused-head-loss)) | `halo/model_loading/liger/dispatch.py`, `context_parallel/ulysses_model.py` |
| `use_peft` / LoRA | supported for SFT and SMPO with attention-only CP, where attention stays unsharded, so adapters stay replicated. Dense Qwen3.5/3.6 hybrid CP2 SFT and offline GRPO under CP reject adapters. The wrapper holds q/k/v/o one `original_attention` level down, which is where PEFT matches a target. A `lora_target_modules` pattern written for the hub's paths alone would adapt no attention projection, so it is refused at the PEFT build, after the weights load. Write the pattern to accept that level (`self_attn\.(original_attention\.)?q_proj`) | `reject_hybrid_cp_training`, `reject_offline_cp_options`, `reject_lora_targets_hidden_by_cp` |
| QLoRA (`load_in_4bit`) | supported for SFT and SMPO with attention-only CP on a **dense** model, where CP keeps the standard loader and preserves `Params4bit`. Dense Qwen3.5/3.6 hybrid CP2 SFT rejects quantized weights and adapters. On an MoE, the grouped-GEMM loader takes over and rejects a quantized base (`use_grouped_gemm` is on by default). Offline GRPO rejects adapters | `reject_hybrid_cp_training`, `model_loading/parallel/load_rules.py`, `reject_offline_cp_options` |
| `use_hsdp`, `fsdp_reshard_after_forward` | supported — CP is one of HSDP's two accepted paths (pure DP, CP) and one of ZeRO-3's EP-free shapes | `_reject_hsdp`, `_reject_fsdp_settings` |
| `torch_compile` | not gated ([Optimizations](#optimizations)) | — |
| `save_sharded_ep` | rejected on a CP run — per-rank shards carry `.original_attention.` keys the merge script cannot remap | `reject_unmergeable_ep_sharded_save` |

## Adding a new model

1. Subclass `UlyssesAttention` in `families.py`. The default `_project_qkv` reads plain
   `q_proj`/`k_proj`/`v_proj` into `[B, S, H, D]`, the default `_apply_rotary` is rotate-half
   (`apply_rope`) and the output projection is `OUTPUT_PROJECTION = "o_proj"`. Override only what the
   family does differently (GptOss split-halves rotary, Cohere2 interleaved fp32, Bailing's fused
   projection and `dense`). A layer handed `position_embeddings=None` raises, unless the wrapper declares
   `ROTATES_ONLY_GIVEN_POSITIONS = True` for a decoder that runs a NoPE layer that way (Muse Glimmer).

    For an MLA family, subclass `MLAUlyssesAttention` instead, which provides the geometry, the
    rope-half `_apply_rotary` and the V-padding `_attend`.

2. Declare the HF attention class name in the wrapper's `HF_MODULE_NAMES`. `ULYSSES_ATTENTION_MAP`
   is read off the subclass tree, so defining the class registers it.
3. Test:

```bash
torchrun --nproc_per_node=2 \
    tests/gpu/parallelism/cp/test_cp_correctness.py
# EP+CP, if MoE (2-GPU minimal repro: EP=CP=world=2):
torchrun --nproc_per_node=2 \
    tests/gpu/parallelism/combined/test_ep_cp_correctness.py
```

Further CP tests live in `tests/gpu/parallelism/cp/`. Add the family to `FAMILIES` in
`tests/common/equivalence/cp_equivalence.py` and set `ulysses_cp=True` on its `TinyFamily`, because
`tests/cpu/conventions/test_tiny_family_roster.py` fails on a wrapper no roster family builds.

For background, see [DeepSpeed-Ulysses](https://arxiv.org/abs/2309.14509).
