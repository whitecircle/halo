# Model Merging

Model merging works in weight space. It combines several fine-tuned checkpoints of the same architecture into one model, without extra training and without ensembling at inference. `scripts/after_training/merge_models.py` is a self-contained merger that does not depend on mergekit, and it supports four methods:

| Method | What it does | Models | Needs `--base_model` |
|---|---|---|---|
| `linear` | Weighted average of the weights (always divided by the weight sum, so per-model `:weight` values are relative) | ≥2 | No |
| `slerp` | Spherical interpolation between two checkpoints | exactly 2 | No |
| `task_arithmetic` | `base + Σ wᵢ·(modelᵢ − base)` — sum task vectors onto a base | ≥2 | Yes |
| `ties` | Trim each task vector to its top-`density` magnitudes, elect a per-parameter sign, average sign-agreeing deltas, add `λ`× onto the base ([arXiv:2306.01708](https://arxiv.org/abs/2306.01708)) | ≥2 | Yes |

The checkpoints must all have the same architecture. Every input is compared with a reference, which is the base model under `task_arithmetic` and `ties` and the first model otherwise. It must have the same set of keys as the reference, with no extra keys, and each key must have the same shape. The merge finds a mismatch from the safetensors headers and refuses it before any output is written.

A quantized input or base is refused as well, before any tensor is read. Merging averages each stored tensor as a value, so it would average the codes and their scales separately, and the result would still claim the source's quantization. A checkpoint counts as quantized if its config declares a `quantization_config`, or if its safetensors store fp8 tensors and no config declares one (as [Quantized checkpoints](checkpoints.md#quantized-checkpoints) describes). Merge the BF16 checkpoints instead. If you want a quantized artifact, quantize the merge afterwards (`quantize_to_lowp.py`).

Merging is done in float32 for the floating-point tensors, which are then cast to the `--dtype` argument (default `bfloat16`). There are exceptions to this: norms, router-balancing tensors (under every name that a release stores them) and fp32-pinned weights are all kept at higher precision. Each of these is written at the widest dtype that any of the inputs, including `--base_model`, has, and it is never written at a narrower one than `--dtype`.

For these weights, the order of the models in `--models` does not affect the resulting dtype, and merging a `bfloat16` input with a `float16` one gives `float32`.

Any keys that the model class does not build, such as an `mtp.*` head, are compared to the pins by name, so the norms of such a head are written at `--dtype`. If the model cannot be built on the meta device, the merge warns and only the router-balancing tensors are kept at higher precision.

Non-float tensors (routing tables, expert-count buffers) are copied through unchanged. If the models disagree on one of these, the merge raises.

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

Each entry in `--models` is a path to a local directory. You can give it a `:weight` suffix, which defaults to `1.0`. The path and the weight are split at the last colon, so an absolute path is fine. The weights are read from disk directly, so a Hub id raises `FileNotFoundError`.

`--tokenizer_source` is also a local directory, and it refuses a Hub id, which means that you need to download the repo first. The `--trust_remote_code` default for a local checkpoint then covers all of the sources.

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

The tool enforces the *Applies to* column. You get an error before any I/O happens if you pass a knob explicitly that the method you chose doesn't use, so a refused merge doesn't leave behind an output directory. The defaults are resolved after this check, so if you pass a knob explicitly at its documented default, it still counts as passed.

The tool also rejects, at the same point, any knob that is outside its valid range. This includes non-finite `:weight` values, a `--density` outside `(0, 1]`, which would keep every delta, and a `--t` outside `[0, 1]`, which would extrapolate past both models.

## Memory and output

Merging happens on the CPU, and it streams the inputs. It takes one tensor at a time, reads that key from every model, merges it, and then releases it. So the peak host memory is set by the costliest tensor, in practice the largest one, and never by the size of the merged model.

At the peak, host memory holds each input's copy of that tensor, as it is stored, plus the method's fp32 working copies of it, plus the output parts the writer has staged. The staged parts are the shard the writer is filling, and one per write thread ([`HALO_CHECKPOINT_WRITE_THREADS`](configuration-reference.md#environment-variables)). A part can be as large as `--max_shard_size`. A tensor that is larger than that cap is staged alone, as one part at its full size.

The `linear`, `task_arithmetic` and `slerp` methods keep 3, 4 and 5 working copies respectively, regardless of how many models you are merging. For `ties` it is 5.25 copies per model plus 5 (each delta, their stacked copy, the sign-masked copy, and the agreement mask with its int64 cast). So a TIES merge of four bf16 models onto a bf16 base, where the largest tensor has 1B elements, peaks at around 120 GB.

If this estimate is larger than the available RAM on the host, the tool warns you before merging. On disk, the peak is the merged artifact, which is as big as one input.

The output is a standard HF checkpoint. If the merged weights are larger than `--max_shard_size`, they are written as sharded safetensors, with an index. Otherwise you get a single `model.safetensors` file, with no index.

The merge copies every non-weight file from `--tokenizer_source`. This includes the config, the tokenizer, the multimodal processor files and any remote-code modules named in the `auto_map` of the config. After copying, it sets the `dtype` in the saved config to the merged dtype, and adds the `halo` Hub tag to the `README.md` model card, or creates the card with that tag if it doesn't exist ([Hub model card](checkpoints.md#hub-model-card)).

The merge drops the resume state, because that state describes a single training run, and an N-way merge has none. The resume state is `trainer_state.json`, `scheduler.pt`, `router_balancing_biases.pt`, `moe_expert_token_counts.json`, `reference_logps.pt`, `rng_state_*`, `prefetch_pending-*`, a low-precision run's `lowp_training.json`, and a merged checkpoint's `resume_adapter/` with its `resume_adapter.json`. Because of this, the merged model does not have a balancing sidecar. If a family keeps its balancing bias in a checkpoint slot, the bias is still present in the merged weights, but the bias of a `bias_update_transient` run is lost ([Checkpoints](checkpoints.md#resume-by-parallelism-mode)).

Two kinds of base keys that no fine-tune stores pass the reference key set check. The model of the shipped config never reads these tensors from a checkpoint, so the merge leaves them out, like every fine-tune export does:

- The tied `lm_head.weight` that a Hub base stores, when every fine-tune stores the embedding and the shipped config ties the pair at both levels (a multimodal wrapper's own `tie_word_embeddings` and its text sub-config's). The load rebuilds the head from the merged embedding.
- Keys that the shipped config's model class drops at load (`_keys_to_ignore_on_load_unexpected`). These are the `mtp.*` head of the Qwen3.5/3.6 Hub checkpoints, the `model.layers.47.*` MTP layer of GLM-4.7-Flash, and the `mtp.*` or `language_model.mtp.*` of Nemotron-H, which its composite's text class names. The other keys a text class drops, like the `model.visual.*` of Qwen3.5, are still refused, because its composite reads them.

The merged model keeps the key layout of its inputs, so you can load it with `from_pretrained` and serve it wherever the inputs could be served ([serving rules](checkpoints.md#serving-on-vllm--sglang)).

Before writing any output, the merge checks that `--tokenizer_source`, or the model it defaults to, has a `config.json` and tokenizer files, and refuses it if it does not, since the output would have no config to load and no `from_pretrained`-based consumer could build a tokenizer from it. Point it at a directory with both, or pass `--allow_missing_tokenizer` to accept a tokenizer-less artifact.

`slerp` falls back to linear interpolation when the two tensors are near-(anti-)colinear (`|cosine| > 0.9995`), because spherical interpolation is numerically unstable there and gives nearly the same result.

## Other merges

Weight-space merging is not the same as the other kinds of merging, which reassemble shards or fold in adapters:

- **EP sharded checkpoints**: use `scripts/after_training/merge_ep_shards.py` to reassemble them. See [Checkpoints & Resume](checkpoints.md).
- **LoRA / PEFT adapters**: use `scripts/after_training/merge_peft_adapters.py` to fold them into the base model. If the directory carries native EP expert-LoRA (`peft_type: EXPERT_LORA` or `LORA_WITH_EP_EXPERT_LORA`, or `*.experts.<attr>.lora_{A,B}` keys), use the [streaming merge](../optimization/peft.md#streaming-merge) instead, because `merge_and_unload` would silently drop it. Use `--streaming` too for any adapter too large to load. The streaming merge refuses the families and adapters listed there. If it refuses a dense adapter, merge that adapter in memory, without `--streaming`. If it refuses one that holds native expert LoRA, the only way to fold it is at save time, with `merge_expert_lora_on_save: true` in the training run. If the base has fewer embedding rows than the adapter's tokenizer has ids, it is grown to match first. See [PEFT → Merging adapters](../optimization/peft.md#merging-adapters) and [PEFT (LoRA)](../optimization/peft.md).
