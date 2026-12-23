# Model Merging

Combine several fine-tuned checkpoints of the **same architecture** into one model in weight space, with no extra training and no ensembling at inference. `scripts/after_training/merge_models.py` is the self-contained merger (no mergekit dependency) and supports four methods:

| Method | What it does | Models | Needs `--base_model` |
|---|---|---|---|
| `linear` | Weighted average of the weights (always divided by the weight sum, so per-model `:weight` values are relative) | ≥2 | No |
| `slerp` | Spherical interpolation between two checkpoints | exactly 2 | No |
| `task_arithmetic` | `base + Σ wᵢ·(modelᵢ − base)` — sum task vectors onto a base | ≥2 | Yes |
| `ties` | Trim each task vector to its top-`density` magnitudes, elect a per-parameter sign, average sign-agreeing deltas, add `λ`× onto the base ([arXiv:2306.01708](https://arxiv.org/abs/2306.01708)) | ≥2 | Yes |

All checkpoints must share the architecture: every input carries the merge's reference key set (the base's under `task_arithmetic`/`ties`, else the first model's), nothing beyond it, and each key at one shape. A mismatch is refused from the safetensors headers before any output is written.

A quantized input or base is refused before any tensor is read: one whose config declares a `quantization_config`, or whose safetensors store fp8 tensors under none (the claim [Quantized checkpoints](checkpoints.md#quantized-checkpoints) reads). A merge averages each stored tensor as a value, so it would average codes and their scales apart under the source's claim. Merge the BF16 checkpoints, and quantize the merge afterwards (`quantize_to_lowp.py`) where a quantized artifact is wanted.

Floating-point tensors are merged in float32 and cast to `--dtype` (default `bfloat16`). Norms, router-balancing tensors, and fp32-pinned parameters or buffers of the shipped config's model are kept instead, along with unmapped keys (such as `mtp.*` heads) whose names match declared fp32 pins or balancing keys. Each preserved tensor is written at the widest floating-point dtype stored by any input (`--base_model` included) and never narrower than `--dtype`, so `--models` order does not change precision; mixing a `bfloat16` and a `float16` input promotes preserved tensors to `float32`. If the model cannot be built on the meta device, the merge logs a warning and falls back to the balancing-key name check. Non-float tensors (routing tables, expert-count buffers) are copied through unchanged, and a disagreement between models raises rather than inventing an average.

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

Each `--models` entry is a **local directory**, optionally suffixed `:weight` (split on the last colon, so absolute paths are safe); the default weight is `1.0`. Weights are read off disk, so a Hub id there raises `FileNotFoundError`. `--tokenizer_source` is a local directory too and refuses a Hub id, so download the repo first; the `--trust_remote_code` default for a local checkpoint then covers every source.

| Flag | Default | Applies to | Meaning |
|---|---|---|---|
| `--models` | — | all | Local model dirs, each optionally `path:weight` (the suffix is rejected under `slerp`, which reads no weights) |
| `--output_dir` | — | all | Where to write the merged HF checkpoint. Must be a **new** directory — it is refused if it matches any source it reads from (`--models`, `--base_model`, `--tokenizer_source`), since the write deletes the `model*.safetensors` it does not own |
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

The *Applies to* column is enforced, not advisory: a knob passed explicitly for a method that does not consume it is rejected before any I/O, so a refused merge leaves no output directory behind. Defaults resolve after that gate, so naming a knob at its documented default still counts as passing it. A value outside the knob's range, or a non-finite `:weight`, is rejected at the same point: a `--density` outside `(0, 1]` would keep every delta, and a `--t` outside `[0, 1]` would extrapolate past both models.

## Memory and output

Merging runs on CPU and streams the inputs one tensor at a time: each key is read from every model, merged, then released. Peak host memory is therefore set by the costliest tensor, in practice the largest, never by the merged model. It holds every input's copy of that tensor as stored, the method's fp32 working copies of it, and the writer's staged output parts, which are the shard it is filling plus one per write thread ([`HALO_CHECKPOINT_WRITE_THREADS`](configuration-reference.md#environment-variables)), each up to `--max_shard_size`, except that a tensor larger than the cap is staged alone as one part at its full size.

`linear`, `task_arithmetic` and `slerp` hold 3, 4 and 5 working copies whatever the model count; `ties` holds 5.25 per model plus 5 (each delta, their stacked copy, the sign-masked copy, and the agreement mask with its int64 cast), so a TIES merge of four bf16 models onto a bf16 base, whose largest tensor has 1B elements, peaks near 120 GB. The tool warns before merging when this estimate exceeds the host's available RAM. Peak disk is the merged artifact, one input's size.

The output is a standard HF checkpoint: sharded safetensors plus an index above `--max_shard_size`, or a single `model.safetensors` with no index when it fits.

Every non-weight file in `--tokenizer_source` is copied: config, tokenizer, the multimodal processor files, and any remote-code modules the config's `auto_map` names. Two are rewritten after the copy: the saved config's `dtype` is set to the merged dtype, and the `README.md` model card gains the `halo` Hub tag, or is created holding it ([Hub model card](checkpoints.md#hub-model-card)).

The resume state is the exception: `trainer_state.json`, `scheduler.pt`, `router_balancing_biases.pt`, `moe_expert_token_counts.json`, `reference_logps.pt`, `rng_state_*`, `prefetch_pending-*` and a merged checkpoint's `resume_adapter/` with its `resume_adapter.json` describe one training run, which an N-way merge has none of, so they are dropped. The merged model therefore ships no balancing sidecar. A family whose balancing bias lives in a checkpoint slot keeps it through the merged weights, while a `bias_update_transient` run's bias is gone ([Checkpoints](checkpoints.md#resume-by-parallelism-mode)).

Two kinds of base key that no fine-tune stores pass the reference key set check. Both are tensors the shipped config's model never reads from a checkpoint, and the merge leaves them out as every fine-tune export does:

- a Hub base's stored tied `lm_head.weight`, when every fine-tune stores the embedding and the shipped config ties the pair at both levels (a multimodal wrapper's own `tie_word_embeddings` and its text sub-config's). The load rebuilds the head from the merged embedding;
- keys the shipped config's model class drops at load (`_keys_to_ignore_on_load_unexpected`): the `mtp.*` head of the Qwen3.5/3.6 Hub checkpoints, GLM-4.7-Flash's `model.layers.47.*` MTP layer, Nemotron-H's `mtp.*` or `language_model.mtp.*`, which its composite's text class names. A text class's other drops stay refused, as its composite reads them: Qwen3.5's `model.visual.*`.

The merge keeps its inputs' key layout, so the result loads with `from_pretrained` and serves wherever its inputs would ([serving rules](checkpoints.md#serving-on-vllm--sglang)). Before any output exists, the merge refuses a `--tokenizer_source`, or the model it defaults to, that holds no `config.json` or no tokenizer files. Without them the output has no config to load, and no `from_pretrained`-based consumer can build a tokenizer from it. Point it at a directory that carries both, or pass `--allow_missing_tokenizer` to accept a tokenizer-less artifact.

`slerp` falls back to linear interpolation when the two tensors are near-(anti-)colinear (`|cosine| > 0.9995`), where spherical interpolation is numerically unstable and nearly equal to it.

## Other merges

Weight-space merging is distinct from the reassembly/adapter merges:

- **EP sharded checkpoints**: reassemble them with `scripts/after_training/merge_ep_shards.py` ([Checkpoints & Resume](checkpoints.md)).
- **LoRA / PEFT adapters**: fold them into the base with `scripts/after_training/merge_peft_adapters.py`. A directory carrying native EP expert-LoRA (`peft_type: EXPERT_LORA` or `LORA_WITH_EP_EXPERT_LORA`, or `*.experts.<attr>.lora_{A,B}` keys), which `merge_and_unload` would silently drop, takes the [streaming merge](../optimization/peft.md#streaming-merge) instead. `--streaming` takes it for any adapter too large to load. The streaming merge refuses the families and adapters listed there; `merge_expert_lora_on_save: true` folds them at save time. A base with fewer embedding rows than the adapter's tokenizer has ids grows to it first ([PEFT → Merging adapters](../optimization/peft.md#merging-adapters)). See [PEFT (LoRA)](../optimization/peft.md).
