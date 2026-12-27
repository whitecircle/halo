# Ministral 3 (dense `mistral3` composites)

`mistralai/Ministral-3-{3B,8B,14B}-Instruct-2512-BF16` are dense vision-language models: a `mistral3` composite holding a Pixtral vision tower, a projector and a `ministral3` text tower. The text tower runs GQA, SwiGLU and YaRN RoPE with the llama-4 logarithmic query scale (`llama_4_scaling_beta` 0.1 from 16,384 positions). The 8B release holds 8.92B parameters, 8.49B of them in the language model and head. The 14B release holds 13.27B and ties its embedding and head.

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support, in its Ministral 3 row. For
the wrapper facts these releases share with Mistral Small 4 (the `AutoModelForImageTextToText` class and where
the text tower sits), see [Mistral4 → Model loading](mistral4.md#model-loading).

## Loading

The releases load whole as `Mistral3ForConditionalGeneration` and train on the generic dense path under FSDP2. `text_only_model: true` is refused for `mistral3`, so all of the recipes load the vision tower as well. Text rows never go through the vision tower, so its parameters keep `grad is None`, and a full fine-tune saves the tower and projector as they shipped. See [Data Parallelism → Shard groups](../parallelism/data-parallelism.md#shard-groups).

Online and environmental GRPO do a full weight sync of these releases on both engines, and they refuse `rollout_adapter_sync`. See [Rollout Servers → Dense mistral3 towers](../infrastructure/rollout-servers.md#dense-mistral3-towers).

For how the `mistral3` spelling of the Mistral 4 family resolves for a dense tower, see [Mistral4](mistral4.md).

## Recipe settings

- The LoRA recipe targets the language model with a regex. A list of names like `q_proj`, …, `down_proj` also matches Pixtral's attention and feed-forward layers, which is 168 more modules on both releases, and `all-linear` would also match the tower and the projector. The recipe uses `.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))`.
- The recipes keep `packing: false`, because that is how they were measured. Packed documents are kept separate on a `ministral3` tower (see `tests/gpu/data/test_family_packing_isolation.py --family ministral3`), so you can turn packing on for a text run.
- The recipes set `use_liger_kernel: false`, because Liger has no applier for this class. With Liger on, a run only logs a warning.
- The completion marker (`assistant_message_template`) is `[/INST]`, which comes immediately before the assistant content. The span ends at `</s>`. The hub template adds its default system prompt to any conversation that does not have one. This includes conversations from UltraChat and Tulu-3, and that system prompt contains the day's date, so the same row is rendered differently on another day. The template also refuses to render an empty assistant turn. However, the preference trainers drop a pair with an empty reply before any template is applied (see [Dataset Formats → Preference](../data/dataset-formats.md#preference-dposmpo)), so the preference recipes use the Tulu-3 mixture as published.

## Configs

| Config | Method | Base model |
|---|---|---|
| `examples/sft/ministral3/ministral3-8b-ultrachat-full.yaml` | SFT (full) | `mistralai/Ministral-3-8B-Instruct-2512-BF16` |
| `examples/sft/ministral3/ministral3-14b-ultrachat-lora.yaml` | SFT (LoRA) | `mistralai/Ministral-3-14B-Instruct-2512-BF16` |
| `examples/preference/ministral3/smpo-ministral3-8b-tulu3-prefmix.yaml` | SMPO | `mistralai/Ministral-3-8B-Instruct-2512-BF16` |
| `examples/preference/ministral3/dpo-ministral3-8b-tulu3-prefmix.yaml` | DPO | `mistralai/Ministral-3-8B-Instruct-2512-BF16` |
| `examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-gsm8k.yaml` | Offline GRPO | `mistralai/Ministral-3-8B-Instruct-2512-BF16` |

## Status

On 8× H200 (the 1.3.0rc2 Hopper image), the SFT, SMPO and DPO recipes each ran 20 steps under FSDP2. SFT
resolves to FA3 and the preference scripts to SDPA, with cuDNN SDPA off because of this image's cuDNN
version. No step was skipped. The SFT runs used the first 4,000 UltraChat rows, and the SMPO and DPO runs
the first 2,048 Tulu-3 rows less the 7 with an empty reply. The peak allocated and reserved figures are rank
0's (`enable_efficiency_metrics`), and the last column is what `nvidia-smi` showed in use across the eight
GPUs:

| Recipe | Attention | Loss, first → last | tok/s per rank | Peak allocated | Reserved | In use |
|---|---|---|---|---|---|---|
| SFT, full, 8B | FA3 | 1.385 → 0.964 | 4,172 | 48.9 GiB | 57.1 GiB | 58–62 GiB |
| SFT, LoRA, 14B | FA3 | 1.313 → 0.953 | 2,808 | 56.9 GiB | 64.6 GiB | 66–70 GiB |
| SMPO, 8B | SDPA | 2.041 → 1.404 | 1,481 | 32.0 GiB | 35.4 GiB | 36–38 GiB |
| DPO, 8B | SDPA | 0.690 → 0.491 | 1,855 | 49.2 GiB | 52.6 GiB | 54–55 GiB |

Every grad norm was finite. After the full fine-tune, all 222 vision-tower and projector tensors in the save
match the release bit for bit. The save loads in stock transformers as `Mistral3ForConditionalGeneration`
with no missing or unexpected key, and it generates. On 32 UltraChat test rows its NLL is 1.555, against
1.959 for the release. The LoRA adapter has 560 keys over the seven projections of all 40 language-model
layers, and none in the tower or the projector.

On 8× B300, measured with transformers 5.24.1 on the 1.3.0rc2 Blackwell image, the two SFT recipes each ran 20 steps on the same rows, and both resolve to FA4. Every grad norm was finite.

| Recipe | Attention | Loss, first → last | tok/s per rank | Peak allocated | Reserved | In use |
|---|---|---|---|---|---|---|
| SFT, full, 8B | FA4 | 1.385 → 0.964 | 7,850 | 48.9 GiB | 57.0 GiB | 58–62 GiB |
| SFT, LoRA, 14B | FA4 | 1.313 → 0.953 | 5,062 | 56.8 GiB | 64.5 GiB | 65–69 GiB |

The offline GRPO recipe has not run on a release with the chunked scorer this family takes ([Offline GRPO → Row positions](../training-methods/grpo/offline.md#row-positions)). On 1,400 GSM8K prompts with four completions each, sampled from the 8B release on vLLM and scored with the `accuracy` term, 1,304 groups tie and carry no advantage.
