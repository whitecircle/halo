# Model Merging

Model merging combines several fine-tuned checkpoints of the same architecture into one model in weight space, with no extra training and no ensembling at inference. `scripts/after_training/merge_models.py` is the self-contained merger (no mergekit dependency) and supports four methods:

| Method | What it does | Models | Needs `--base_model` |
|---|---|---|---|
| `linear` | Weighted average of the weights (always divided by the weight sum, so per-model `:weight` values are relative) | ≥2 | No |
| `slerp` | Spherical interpolation between two checkpoints | exactly 2 | No |
| `task_arithmetic` | `base + Σ wᵢ·(modelᵢ − base)` — sum task vectors onto a base | ≥2 | Yes |
| `ties` | Trim each task vector to its top-`density` magnitudes, elect a per-parameter sign, average sign-agreeing deltas, add `λ`× onto the base ([arXiv:2306.01708](https://arxiv.org/abs/2306.01708)) | ≥2 | Yes |

All checkpoints must have the same architecture. Every input must have the same set of keys as the merge's reference, with no extra keys, and each key must be of the same shape. The reference is the base model under `task_arithmetic` and `ties`, otherwise the first model. A mismatch is refused from the safetensors headers, before any output is written.

A quantized input or base is refused before any tensor is read. A checkpoint counts as quantized if its config declares a `quantization_config`, or if its safetensors store fp8 tensors and no config declares one (as [Quantized checkpoints](checkpoints.md#quantized-checkpoints) describes). Merging averages each stored tensor as a value, so it would average the codes and their scales separately, and the result would still claim the source's quantization. Merge the BF16 checkpoints instead, and quantize the merge afterwards (`quantize_to_lowp.py`) if you want a quantized artifact.

Floating-point tensors are merged in float32 and cast to `--dtype` (default `bfloat16`), except for norms, router-balancing tensors (under every name a release stores them) and fp32-pinned weights, which keep more precision. Each of those is written at the widest dtype any input stores, including `--base_model`, and never narrower than `--dtype`. The order of `--models` does not change the result, and a `bfloat16` input merged with a `float16` one gives `float32`. Keys the model class does not build, such as an `mtp.*` head, are matched by name against the pins, so the norms of such a head follow `--dtype`. If the model cannot be built on the meta device, the merge warns and keeps only the balancing tensors. Non-float tensors (routing tables, expert-count buffers) are copied through unchanged, and a disagreement between models raises.

## Usage

```bash
# Weighted linear average (weights are normalized by their sum)
python scripts/after_training/merge_models.py --method linear \
    --models /ckpt/run-a:0.3 /ckpt/run-b:0.7 --output_dir <large-volume>/merged-linear

# SLERP halfway between two checkpoints
python scripts/after_training/merge_models.py --method slerp --t 0.5 \
    --models /ckpt/run-a /ckpt/run-b --output_dir <large-volume>/merged-slerp

# TIES onto a base
python scripts/after_training/merge_models.py --method ties --density 0.6 --lambda 1.0 \
    --base_model /ckpt/base --models /ckpt/run-a:0.5 /ckpt/run-b:0.5 --output_dir <large-volume>/merged-ties
```

Each `--models` entry is a local directory, optionally suffixed `:weight`. The suffix is split on the last colon, so absolute paths are safe, and the default weight is `1.0`. Weights are read off disk, so a Hub id there raises `FileNotFoundError`. `--tokenizer_source` is a local directory too and refuses a Hub id, so download the repo first. The `--trust_remote_code` default for a local checkpoint then covers every source.

| Flag | Default | Applies to | Meaning |
|---|---|---|---|
| `--models` | — | all | Local model dirs, each optionally `path:weight` (the suffix is rejected under `slerp`, which reads no weights) |
| `--output_dir` | — | all | Where to write the merged HF checkpoint. Must be a new directory, and is refused if it matches one of the sources it reads from (`--models`, `--base_model`, `--tokenizer_source`), because the write deletes the `model*.safetensors` it does not own. |
| `--method` | `linear` | all | `linear` / `slerp` / `task_arithmetic` / `ties` |
| `--base_model` | — | task_arithmetic, ties | Model the task vectors are relative to (required) |
| `--dtype` | `bfloat16` | all | Output dtype (`float16` / `bfloat16` / `float32`; short aliases `fp16`/`bf16`/`fp32` accepted) |
| `--density` | `0.6` | ties | Fraction of each task vector's deltas kept, in `(0, 1]` |
| `--lambda` | `1.0` | ties | Scale of the merged delta onto the base; any finite value |
| `--t` | `0.5` | slerp | Interpolation factor, limited to `[0, 1]` |
| `--tokenizer_source` | base, else first model | all | Local directory to copy config + tokenizer/processor from |
| `--max_shard_size` | `5GB` | all | Per-file cap for the output safetensors shards |
| `--allow_missing_tokenizer` | off | all | Accept a merged checkpoint whose `--tokenizer_source` ships no tokenizer files (refused by default) |
| `--trust_remote_code` | on | all | Trust remote code when re-reading the merged config (`--no-trust_remote_code` to disable); needed for Bailing/Ling |
| `--quiet` | off | all | Suppress per-key progress logging |

The tool enforces the *Applies to* column. A knob you pass explicitly for a method that does not use it is rejected before any I/O, so a refused merge leaves no output directory. Defaults are resolved after this check, so naming a knob at its documented default still counts as passing it. A value outside the knob's range is rejected at the same point, as is a non-finite `:weight`: a `--density` outside `(0, 1]` would keep every delta, and a `--t` outside `[0, 1]` would extrapolate past both models.

## Memory and output

Merging runs on CPU and streams the inputs one tensor at a time: each key is read from every model, merged, then released. Peak host memory is therefore set by the costliest tensor, in practice the largest, and never by the size of the merged model. At the peak, host memory holds every input's copy of that tensor as stored, the method's fp32 working copies of it, and the writer's staged output parts. Those parts are the shard the writer is filling plus one per write thread ([`HALO_CHECKPOINT_WRITE_THREADS`](configuration-reference.md#environment-variables)), each up to `--max_shard_size`. A tensor larger than the cap is staged alone as one part at its full size.

`linear`, `task_arithmetic` and `slerp` keep 3, 4 and 5 working copies respectively, regardless of model count. `ties` keeps 2.25 per model (the stacked deltas, the agreement mask and its int32 cast) plus 3 (the base, the elected sign and the agreement count). A TIES merge of four bf16 models onto a bf16 base therefore peaks at around 63 GB if the largest tensor has 1B elements. The tool warns before merging if this estimate exceeds the host's available RAM. Peak disk usage is the merged artifact, which is as big as one input.

The output is a standard HF checkpoint: sharded safetensors plus an index above `--max_shard_size`, or a single `model.safetensors` with no index when it fits.

Every non-weight file in `--tokenizer_source` is copied: config, tokenizer, the multimodal processor files, and any remote-code modules the config's `auto_map` names. After the copy, the saved config's `dtype` is set to the merged dtype and the `README.md` model card gains the `halo` Hub tag, or is created with that tag if it does not exist ([Hub model card](checkpoints.md#hub-model-card)).

The merge drops the resume state, because it describes one training run and an N-way merge has none. The resume state is `trainer_state.json`, `scheduler.pt`, `router_balancing_biases.pt`, `moe_expert_token_counts.json`, `reference_logps.pt`, `rng_state_*`, `prefetch_pending-*`, a low-precision run's `lowp_training.json`, and a merged checkpoint's `resume_adapter/` with its `resume_adapter.json`. The merged model therefore ships no balancing sidecar. A family whose balancing bias lives in a checkpoint slot keeps it through the merged weights, but a `bias_update_transient` run's bias is lost ([Checkpoints](checkpoints.md#resume-by-parallelism-mode)).

The reference key set check passes two kinds of base keys that no fine-tune stores. The merge leaves them out like every fine-tune export does, because they are tensors the shipped config's model never reads from a checkpoint:

- a Hub base's stored tied `lm_head.weight`, when every fine-tune stores the embedding and the shipped config ties the pair at both levels (a multimodal wrapper's own `tie_word_embeddings` and its text sub-config's). The load rebuilds the head from the merged embedding;
- keys the shipped config's model class drops at load (`_keys_to_ignore_on_load_unexpected`): the `mtp.*` head of the Qwen3.5/3.6 Hub checkpoints, GLM-4.7-Flash's `model.layers.47.*` MTP layer, and Nemotron-H's `mtp.*` or `language_model.mtp.*`, which its composite's text class names. A text class's other drops, like Qwen3.5's `model.visual.*`, are still refused, since its composite reads them.

The merge preserves the key layout of its inputs, so the output loads with `from_pretrained` and can be served wherever its inputs could be ([serving rules](checkpoints.md#serving-on-vllm--sglang)). Before any output is written, the merge refuses a `--tokenizer_source`, or the model it defaults to, that lacks a `config.json` or tokenizer files, since the output would have no config to load and no `from_pretrained`-based consumer could build a tokenizer from it. Point it at a directory containing both, or pass `--allow_missing_tokenizer` to accept a tokenizer-less artifact.

`slerp` falls back to linear interpolation when the two tensors are near-(anti-)colinear (`|cosine| > 0.9995`), where spherical interpolation is numerically unstable and nearly equal to it.

## Other merges

Weight-space merging is distinct from the merges that reassemble shards or fold in adapters:

- **EP sharded checkpoints**: reassemble them with `scripts/after_training/merge_ep_shards.py` ([Checkpoints & Resume](checkpoints.md)).
- **LoRA / PEFT adapters**: to fold them into the base, use `scripts/after_training/merge_peft_adapters.py`. For a directory carrying native EP expert-LoRA (`peft_type: EXPERT_LORA` or `LORA_WITH_EP_EXPERT_LORA`, or `*.experts.<attr>.lora_{A,B}` keys), use the [streaming merge](../optimization/peft.md#streaming-merge) instead, since `merge_and_unload` would silently drop it. `--streaming` is also the path for any adapter too large to load. The streaming merge refuses the families and adapters listed there; `merge_expert_lora_on_save: true` folds them at save time. If the base has fewer embedding rows than the adapter's tokenizer has ids, it is grown to match first ([PEFT → Merging adapters](../optimization/peft.md#merging-adapters)). See [PEFT (LoRA)](../optimization/peft.md).
