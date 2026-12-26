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

If you naively split the sequence into chunks, you would lose the attention across chunks. Ulysses instead
redistributes the tensors around the attention kernel. Each GPU holds `S/cp_size` tokens and all the heads.
For the attention compute, one all-to-all of Q, K and V exchanges this for the full `S` tokens and `H/cp_size`
heads. A second all-to-all exchanges the output back. The backward pass does the same two all-to-alls in
reverse. This is exact because multi-head attention is independent across heads.

Packing Q, K and V into a single exchange takes two collectives per layer in each direction, instead of four
with a separate exchange for each. On 8× B300 (1.2.0, three rounds), Qwen3-8B CP2 at s4096 is 4.4% faster with
this, and gpt-oss-20b ep8 × cp2 is 3.7% faster. At long sequence lengths it is flat (cp4 at s16384 −0.4%, ep8
× cp8 at s32768 −0.1%).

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

CP needs to make two corrections to how it computes the loss for each chunk:

1. In the causal label shift, `logits[:-1]` are used to predict `labels[1:]`, which means that one prediction is lost at each chunk boundary. To recover it, the last logit of each non-final rank is used to predict the first token of the next chunk.
2. The loss is computed as a globally normalized sum. In completion-only training, the tokens are not evenly distributed across chunks. If each rank used `reduction='mean'`, this would bias the gradients. Instead, each rank computes `loss_i = cp_size * local_sum / global_tokens`, where `global_tokens` is the all-reduced number of non-masked tokens. FSDP2 averages the gradients over the CP ranks, which cancels the `cp_size` factor. This way, all the tokens in the rows of a CP group have the same weight. The `local_sum` is computed in fp32 over checkpointed chunks of the rank's logits (this is the same `chunked_token_sum` used by the pipeline's last stage to score its logits), so no fp32 copy of the chunk's logits plane is created.

The form above is only used for the gradient path. Its value varies by rank. Under `torch.no_grad()`,
which is what the eval loop uses, the wrapper instead all-reduces the CE sum and the aux term over the
CP group and returns that (now rank-uniform) value. HF's DP-scoped metric gather then keeps the copy
of a single CP sibling as `eval_loss`. That copy is not chunk-partial. If it were, it would be biased
by the chunk's share of loss tokens.

There is no `cp_size` factor on the MoE router aux loss. The `load_balancing_loss_func` on each rank
only sees the router logits from its own chunk, so it computes a chunk-local term, which is the load
and the mean router probability of that chunk. The FSDP average over the CP ranks then trains the mean
of the per-chunk terms with weight `router_aux_loss_coef`. It is different from the whole-sequence
term, because a product of means does not split over chunks. A `cp_size` factor would only scale up
the term by `cp_size`×.

For GRPO scoring, `forward_hidden_states` is called on the CP wrapper. It returns the backbone hidden states
for this rank, without constructing vocabulary-wide logits. `cp_shift_against_full_labels` then pairs those
with the next-token labels of the full row, and the vocabulary-chunked output head scores those targets.

Offline GRPO's objective sum (per row under `loss_type: grpo`) and SMPO's per-sequence sums are reduced with
`cp_sum_rows`, in `halo/distributed/context_parallel/sequence_chunks.py`. It is an autograd-aware SUM, and its
backward supplies the CP factor that world-wide mean gradient synchronization cancels. These sums must not
also get the explicit `cp_size` multiplier of the SFT loss.

Offline GRPO uses this path for training, evaluation and reference scoring. Online and environmental GRPO do
not declare CP. See [Offline GRPO](../training-methods/grpo/offline.md#reference-model) for the reference and
resume contract.

### Fused head loss

Without the fused head loss, each rank scores its own chunk from the model's bf16 logits plane, casting it to
fp32 one checkpointed chunk at a time ([Loss computation](#loss-computation)), so the plane and its gradient
stay in bf16.

The fused loss is used when Liger's `fused_linear_cross_entropy` resolves to on for the family. That can be
because you requested it in `liger_kernel_config`, or because it is the default for that family
(GLM-4.7-Flash). A training forward then runs with `logits_to_keep=1`, so it keeps the logits of one position.
It gets the final hidden states from the backbone and scores them with Liger's fused linear cross-entropy,
using the family's verified head transform. The logic is in `fused_head_ce_sum` in
`halo/model_loading/liger/cross_entropy.py`, which folds the hidden and logit scale onto the hidden states,
runs the softcap in the kernel, and cuts the vocabulary on the weight.

The fused loss does not materialize the logits plane, and it accumulates the weight gradient in fp32. The
boundary pairing, token normalization and aux term are the same as in the logits loss. The forward returns
`logits=None` and the chunk's `token_accuracy`, so SFT still logs accuracy, but not entropy, which is the same
as FLCE without CP. On GLM-4.7-Flash at ep8 × cp4 and 65,536 tokens (1.2.0), the peak drops from 53.30 GiB to
46.99 GiB (−11.8%) and the step-1 loss agrees within 7e-8 relative.

Eval forwards use the logits loss. A training forward without labels returns the full logits, with one
warning, because only a labeled forward (SFT) uses the fused loss, and SMPO scores its pairs from those
logits. A forward also uses the logits loss, with one warning, when it cannot take the fused path: the model
has no `logits_to_keep` parameter (as is the case for Bailing's remote code), a PEFT tuner or a
non-`nn.Linear` module sits on the output embedding, the transform probe cannot verify the head path, or a
logit scale is applied on top of a biased head. The model's own head is left unpatched under CP, since the
wrapper never passes labels to it.

If a model returns an `aux_loss` and its config does not declare a `router_aux_loss_coef`, Halo raises.
It does not use a stand-in weight, because that would train a different objective than the same config
would without CP.

You can set the field through `model_init_kwargs`, or turn off the aux loss for that family with
`moe_balancing`.

## Requirements

`cp_size` has to divide the NVLink domain, which is `gpus_per_node` on a standard node and the rack on
NVL72, so that the all-to-alls Ulysses does in each attention layer stay on NVLink. An incompatible
value, like `cp_size=3` on an 8-GPU domain, is rejected at config time, before the model loads
(`_reject_cp_locality`).

CP also requires Flash Attention. `reject_unsupported_ulysses_model` raises `CPConfigError` for any
`_attn_implementation` that isn't in `SUPPORTED_ATTN_IMPLEMENTATIONS` (FA2, FA3, FA4), so `eager`,
`sdpa` and a hub kernel label are all rejected. When CP is active, `load_distributed_model` switches
`flex_attention` to the flash kernel of the architecture, which is FA4 on Blackwell, FA3 on Hopper and
FA2 otherwise (see
[Flash Attention → Context Parallelism](../optimization/flash-attention.md#model-specific-handling)).

A wrapper can declare `REQUIRES_FLASH_ATTN_LABEL = False` to waive the check, as Bailing's does (see
[bailing.md](../models/bailing.md#cp-wrapper)).

The check reads the declared implementation, but that is not necessarily the kernel that CP uses. CP uses
the kernel that matches the architecture, except that FA4 is not used where `supports_fa4_backward` refuses
it: for GLM-4 MoE Lite's latent attention in all runs, as a precaution, and for head_dim-256 attention in
deterministic runs
([Flash Attention → Supported backends](../optimization/flash-attention.md#supported-backends)).

If a deterministic run would otherwise fall back to SDPA for such a model, the loader under CP labels the
model with the kernel that CP uses (FA2 on Blackwell), so the auto-detected default passes the check. Leave
`attn_implementation` at that default.

The Ulysses call passes that kernel the same `deterministic` flag that transformers gives to its own
flash calls (`FLASH_ATTENTION_DETERMINISTIC`, set by `full_determinism` before the load). So a
deterministic run gets the deterministic backward of the kernel under CP too.

`cp_size` must divide the number of Q heads and the number of KV heads. GPT-OSS has 64 Q heads and 8 KV
heads, so CP8 gives 8 Q heads and 1 KV head per rank, CP4 gives 16 Q heads and 2 KV heads, and CP3 is
rejected.

These checks on the model, including the sequence-axis refusals below, happen in two places. One is on a
meta-device shell of the model before any weight is read, in `reject_unsupported_structure`. The other
is on the loaded model at the CP wrap.

The sequence length has to be a multiple of `cp_size`. `scripts/training/sft.py` sets
`pad_to_multiple_of=cp_size`, so you don't need to write your own padding collator. The collator factory picks
one that pads each batch up to that multiple.

If a ragged batch still gets to SFT's `compute_loss`, it is right-padded there. That requires the tokenizer's
`pad_token_id`, so a `processing_class` without one raises, instead of padding with token 0 of the vocabulary.

CP only supports right-padded batches. The Ulysses path ignores `attention_mask`. It calls dense flash
attention with `causal=`, and has no varlen path, so it only tolerates padding that a causal mask would ignore
anyway. Batches padded on the left are rejected, because all the real tokens would attend to the leading
padding and the loss would silently be different from the same batch without CP.

All the batch loaders of a CP trainer wrap their collators in `LeftPaddingGuard`, which checks the
`attention_mask` of each batch on the host before the batch is moved to the device, so the CP forward
does not have to read anything back from the GPU to check it. The wrapped model only receives the mask of
its chunk where its router aux loss reads it (`output_router_logits`, which excludes padding from the aux
statistics). Everywhere else, it gets no mask at all, and the flash mask construction in transformers
doesn't read anything back.

SMPO's collator left-pads the prompts and does not emit an `attention_mask`, so the guard has nothing to
check. SMPO builds the rows of the forward by concatenating chosen and rejected on the device, and
flushes all the rows to the left. That way, all of the padding is after the completion, and any batch
size works.

Offline GRPO's CP collator right-pads each joined prompt+completion row
([Offline GRPO](../training-methods/grpo/offline.md)).

### Supported model architectures

The validator and the patcher both use two class-claim maps, `ULYSSES_ATTENTION_MAP` for subclasses
of `UlyssesAttention` and `ULYSSES_GATED_DELTA_MAP` for subclasses of `UlyssesSequenceLayerBase`.
The maps are built from the `HF_MODULE_NAMES` of the registered wrappers, and if two wrappers claim
the same HF name, that raises.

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

Every other attention class raises `CPConfigError`. In addition, a model that carries state along the sequence
axis (linear attention, sequence-axis convolutions, window pooling) is refused by class name, unless its
sequence layer has a CP implementation. See the
[Compatibility matrix](../models/README.md#compatibility-matrix) for the verdict per family, and the page of
each family for the reason.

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

The two commands above override two fields that are refused when CP is active. Both example configs set
`packing: true`, and the gpt-oss one also sets `ep_scope: global`. The gpt-oss config also pins the per-expert
loop for its ep16, so its command re-enables grouped GEMM.

From Python, you can pass `parallelism_config=ParallelismConfig(ep_size=8, cp_size=8)`.

### Checkpoint saving

`save_cp_checkpoint` is for CP runs that have no EP layers. A MoE has EP layers by default, because
`use_grouped_gemm: true` is the default, and the saver ladder checks for EP layers first, so both
EP+CP and a MoE with `ep_size=1` go through the EP saver, which strips the `.original_attention.`
prefix itself.

`trainer.save_model(output_dir)` gathers the model on every rank and the FS-aware save rank writes
the files. The `_find_cp_wrapper()` helper locates the wrapper on the compile-unwrapped model,
either directly or under PEFT. Calling `state_dict()` on the wrapper remaps the
`.original_attention.` keys to their standard paths. It also removes the duplicate dense
`.mlp.{gate,up,down}_proj` keys, but only for layers which have routed experts, so dense layers keep
their MLP weights.

On resume, CP is a Path B mode. The CP wrapper changes the module tree, so the trainer skips the
checkpoint weight-reload. The training scripts therefore set `model_name_or_path` to the checkpoint,
and `load_distributed_model` loads the trained weights from there at construction. If the model was
not constructed from the checkpoint, the run raises an error, so you don't silently keep training on
the current weights.

Any FP32 masters that you configured are restored before the CP wrapper is installed (see
[Load precision](../models/README.md#load-precision)).

The trainer state is restored as well, and so are LoRA adapters. The CP-normalized keys that were
saved for them are mapped back onto the live wrapped names, and a wholesale key miss raises an
error.

You can't set `load_best_model_at_end` on a CP full fine-tune. It is refused at construction,
because the base weights are only loaded at construction and the best checkpoint can't be reloaded
in place. See [Checkpoints & Resume](../reference/checkpoints.md).

## Optimizations

Native GQA avoids the `repeat_kv` step, since K and V are kept at their own head count. The
`[B, S, H, D]` layout avoids the transposes. The all-to-alls run in native BFloat16, and Q, K and V
are in the same buffer.

`torch.compile` is able to trace through the exchange without a graph break, but the reentrant
checkpointing that CP forces still causes a graph break. The throughput impact of compiling under CP
is not measured. Use Liger (on by default).

## Limitations

**Trainers.** A trainer opts into CP by declaring it, through `SUPPORTS_CP` (default `False`). One that does
not declare it raises at construction, and its entry script rejects `--context_parallel_size > 1` earlier,
through `parallelism_config_from_args(..., trainer_cls=...)`, which reads the same flag. Nothing inspects a
trainer's loss for CP-safety, so a new trainer must verify its own objective before it sets the flag.
[Trainer Compatibility](../reference/trainer-architecture.md#trainer-compatibility) has the full matrix.

Offline GRPO under CP requires full fine-tuning, so it rejects PEFT and native expert LoRA at any `kl_beta`.
It also rejects an explicit `ref_model`, because it scores the reference from the start of the run through the
distributed policy (`reject_offline_cp_options`).

**Models.** Only the wrappers in the [table above](#supported-model-architectures) can be used with CP.
Anything else raises `CPConfigError`. This includes any unregistered blocks with linear attention,
sequence-axis convolution or window pooling, even when the surrounding attention is wrapped.

**Generation.** `UlyssesModel.generate()` raises, because each rank only has a chunk of the sequence and
Ulysses attention doesn't have a KV-cache path. You can generate from a saved checkpoint without CP.

**Axis combinations.** CP can only be combined with EP ([allowlist](README.md#supported-combinations)).
EP alone shards the experts but not the activations, and so it runs out of memory at the long sequences
CP is designed for.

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
   `q_proj`/`k_proj`/`v_proj` into `[B, S, H, D]`, the default `_apply_rotary` does a rotate-half
   rotation (`apply_rope`) and the output projection is `OUTPUT_PROJECTION = "o_proj"`. Override only
   what is different for the family (GptOss's split-halves rotary, Cohere2's interleaved fp32 rotary,
   Bailing's fused projection and `dense`). If a layer is passed `position_embeddings=None`, it raises,
   unless the wrapper declares `ROTATES_ONLY_GIVEN_POSITIONS = True`, which is for a decoder that runs a
   NoPE layer that way (Muse Glimmer).

    For an MLA family, subclass `MLAUlyssesAttention` instead, which provides the geometry, the
    rope-half `_apply_rotary` and the V-padding `_attend`.

2. Add the HF attention class name to the wrapper's `HF_MODULE_NAMES`. Defining the class registers
   it, because `ULYSSES_ATTENTION_MAP` is read off the subclass tree.
3. Test:

```bash
torchrun --nproc_per_node=2 \
    tests/gpu/parallelism/cp/test_cp_correctness.py
# EP+CP, if MoE (2-GPU minimal repro: EP=CP=world=2):
torchrun --nproc_per_node=2 \
    tests/gpu/parallelism/combined/test_ep_cp_correctness.py
```

More CP tests live in `tests/gpu/parallelism/cp/`. Add the family to `FAMILIES` in
`tests/common/equivalence/cp_equivalence.py`, and set `ulysses_cp=True` on its `TinyFamily`.
Otherwise `tests/cpu/conventions/test_tiny_family_roster.py` fails, because no family in the roster
builds the wrapper.

For background, see [DeepSpeed-Ulysses](https://arxiv.org/abs/2309.14509).
