# Supervised Fine-Tuning (SFT)

SFT is the step that comes before preference optimization ([DPO/SMPO](preference/README.md)) or RL ([GRPO](grpo/README.md)), and it trains on conversation data with cross-entropy. The trainer is `DistributedSFTTrainer`, and the script is `scripts/training/sft.py`. It takes text and vision-language checkpoints and supports `lowp_precision` QAT, which is also supported by [teacher distillation](distillation/teacher-distillation.md#quantization-aware-distillation) on its student. The same trainer is used for raw-text corpora and random-init runs ([Pre-training](pretraining.md)).

## Dataset

Each row holds a conversation under `conversation_field` (default `prompt`):

```jsonl
{"prompt": [{"role": "user", "content": "Explain gravity."}, {"role": "assistant", "content": "Gravity is..."}]}
```

Sources can be `s3://`, the HuggingFace Hub, or a local path. `dataset_ratio` is the fraction of rows to keep from each source, in (0, 1]. A scalar applies to every source in a list, and a list maps 1:1. Rows over `max_length` are dropped, not truncated, because a conversation cut mid-turn is corrupt. If the train split ends up empty, loading raises.

Every row is rendered with `tokenizer.apply_chat_template`, so train under the same template the model is served with. A mismatch degrades quality with no signal in the loss. See [Chat templates](../data/dataset-formats.md#chat-templates) for the template knobs. `interleaved_thinking: true` keeps `<think>…</think>` in the history, for GLM-family templates that must byte-match rollouts. It is text-only, and the VLM path raises on it.

## Configuration

```yaml
model_name_or_path: Qwen/Qwen3-4B-Instruct-2507
dataset:
- HuggingFaceH4/ultrachat_200k@train_sft
conversation_field: messages
test_size: 0.01
train_on_completions_only: true
assistant_message_template: "<|im_start|>assistant\n"
max_length: 4096
packing: true
per_device_train_batch_size: 2
gradient_accumulation_steps: 8
learning_rate: 3.5e-06
lr_scheduler_type: cosine
warmup_steps: 32
gradient_checkpointing: true
output_dir: checkpoints/sft-qwen3-4b
```

`train_on_completions_only` masks prompt tokens, so the loss is only computed on assistant turns. It needs `assistant_message_template`, the rendered prefix of an assistant turn, which startup checks against the chat template. `train_on_last_assistant_only` narrows the loss to the last assistant turn. `packing` packs short rows into fixed `max_length` blocks, [`tree_packing`](../optimization/tree-packing.md) stores a prefix shared by several rows once, and `padding_free` flattens the batch into a single varlen sequence. LoRA (`use_peft`) takes a higher learning rate than a full fine-tune, and the shipped SFT LoRA recipes use `1e-4` ([PEFT](../optimization/peft.md#hyperparameters)). `lowp_precision` simulates fp8 or fp4 matmuls over bf16 master weights: it quantizes, dequantizes, and then runs a bf16 matmul ([QAT](../optimization/low-precision-moe-kernels.md)).

Refused at startup:

- `packing` together with `padding_free`, `packing` without an explicit `max_length` (the pack size bounds memory), and `eval_packing: true` without `packing`.
- Multi-document rows where a family's forward pass cannot keep the documents separate ([Document isolation](../data/collators.md#document-isolation-under-packing)): `packing` on a dense backend for GPT-OSS, Bailing/Ling and GLM-5 Next; `packing` or `padding_free` on DeepSeek-V4's compressed KV or on GatedDeltaNet layers without their segment-aware kernels; and `packing` or `padding_free` on linear-attention layers or short convolutions (Inkling) that no segment marker reaches, unless `allow_cross_document_linear_attention: true`.
- `padding_free` on a non-varlen attention implementation, or under CP or PP. CP also refuses `packing`, but you can use it under PP ([PP packing](../parallelism/pipeline-parallelism.md#packing)).
- A pinned `flash_attention_4` that the load keeps for a softcapped model (Gemma 2 27B), whether the rows are packed, padding-free or padded, since FA4's varlen kernels are not validated with a softcap. The check runs before the load, and padded rows count when a training or evaluation batch holds more than one. The resolver moves the pin to FA2 when head_dim is 256.
- TRL's `completion_only_loss` and `assistant_only_loss`, and a non-default `dataset_text_field` or `dataset_kwargs`, because they act inside the dataset prep and collator this script replaces. The script renders `conversation_field` itself, so tokenize a raw-text column offline with `prepare_dataset.py --mode text`.
- TRL's `chat_template_path`: the trainer applies it after the script rendered every row, so the checkpoint would export a template the model never trained on. Set `chat_template` instead, with `force_chat_template: true` over a template the checkpoint ships.

With `use_liger_kernel: false`, TRL 1.14 resolves an unset `loss_type` to `chunked_nll`, which projects `lm_head` outside the model's forward and so skips the family's head transform and the router aux loss. The trainer therefore replaces any `chunked_nll`, whether you set it or TRL resolved it, with `nll` and warns.

The per-family configs live under `examples/sft/`, and every field's type and default is in [SFTConfig](../reference/configuration-reference.md#trl-trainer-configs) and [SFTScriptArguments](../reference/configuration-reference.md#sftscriptarguments). The parser turns on `use_liger_kernel` and `bf16`, and with pinned batches `accelerator_config.non_blocking`, and turns off `logging_nan_inf_filter`. `attn_implementation` is auto-selected: FA4 on Blackwell, FA3 on Hopper, FA2 on Ampere and Ada, and SDPA on an older GPU. On Blackwell an unpinned run loads FA2 instead of FA4 for packed or padding-free rows on the head_dim-256 GatedDeltaNet families (Qwen3.5/3.6, Qwen3-Next), and for a softcapped model whose rows reach FA4's varlen call ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)). A pre-processed corpus is treated the way it was baked.

## Launch

```bash
# EP/CP/TP/ETP — axis sizes are CLI flags
torchrun --nproc_per_node=8 scripts/training/sft.py \
    examples/sft/qwen3_5/qwen3.5-35b-a3b-ultrachat-ep.yaml --expert_parallel_size=8

# the same through the CLI
halo launch sft examples/sft/qwen3_5/qwen3.5-35b-a3b-ultrachat-ep.yaml --nproc 8 \
    --expert_parallel_size=8

# single GPU / LoRA
python scripts/training/sft.py examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml
```

The command line overrides any scalar YAML field (`--learning_rate=1e-5`), but container fields such as `dataset` stay in the YAML ([rules](../reference/configuration-reference.md#cli-overrides)). `accelerate launch` with `launcher-configs/accelerate/fsdp2_gradop_config.yaml` is still supported for plain data parallelism. By default, saves are gathered HF-standard checkpoints. Per-rank `save_sharded_ep` saves need `scripts/after_training/merge_ep_shards.py` before resuming or serving, and the merged directory resumes exactly on the topology the save was made on ([Checkpoints](../reference/checkpoints.md#expert-parallelism-ep-eptp-epcp)).

## Learning rate and global batch size

```text
effective_batch = per_device_train_batch_size × gradient_accumulation_steps × data_parallel_size
```

EP is orthogonal to DP, so `data_parallel_size = world_size` when you only use EP, while PP, TP, CP and ETP reduce it ([Stacking the dimensions](../parallelism/README.md#stacking-the-dimensions)). `gptoss-20b-multinode-ep.yaml` uses batch 1 × accumulation 4 × DP=16 on 2 nodes × 8 GPUs, for an effective batch of 64. Production full-FT configs use effective batches of 64 to 128. If you're short on HBM, raise `gradient_accumulation_steps`, which costs step latency but no memory. For throughput, raise `per_device_train_batch_size`.

A learning rate that is too high makes the model lose its pretrained abilities, and this does not
show up in the training loss.

| Band | Learning rate | Anchor |
|---|---|---|
| Conservative floor | `0.5e-6` – `1.5e-6` | stage 2 of a two-stage run |
| Default (full FT) | `2.5e-6` – `5e-6` | most shipped full-FT recipes use `5e-6` |
| Aggressive | `8e-6` – `2e-5` | short runs or small dense models |

Use these with `lr_scheduler_type: cosine` and a warmup of about 3–5% of the run. There is no `warmup_ratio`. `warmup_steps` is an exact number of steps at 1 or more, and a fraction of the total below 1 (`warmup_steps: 0.03`).

## Vision-language models

The model class is determined by the checkpoint. A multimodal config is loaded through `AutoModelForImageTextToText`, still via `load_distributed_model`, so a MoE VLM gets the same EP/TP/CP wrapping. Under `text_only_model: true`, the checkpoint is instead loaded through its text-only CausalLM sibling, the vision tower is dropped, and image and audio columns are refused.

The data path is decided by the run (`is_vlm_run_across_ranks` in `halo/data/vlm_detection.py`). It is the VLM path only when the checkpoint is multimodal and the run declares image or audio data. A natively-multimodal checkpoint (Gemma 4, Qwen3.5/3.6, Inkling) on text-only rows is a text run, so packing, padding-free and `train_on_last_assistant_only` are available.

Wherever the checkpoint ships a processor config (`processor_config.json`, `preprocessor_config.json` or `video_preprocessor_config.json`), that processor is the processing class, also for text runs. The export saves it and vLLM builds the multimodal class's processor from it at startup. GRPO, however, keeps the tokenizer as its processing class, because TRL reads a processor as a vision run, and its exports carry the processor next to the tokenizer (`load_export_processor`). A multimodal checkpoint that ships no processor config ([Step-3.7 Flash](../models/step3p7.md#model-loading)) trains text runs through its tokenizer and refuses an image run at the processor load (`halo/entrypoints/model_setup.py`).

Images are either embedded in message content or held in a column named by `images_field`. Images from that column fill any image placeholders, otherwise they are added to the first user turn. This means Hub datasets that keep images outside the conversation (FineVision, the_cauldron, Docmatix) only need field mappings. Either shape marks the run as VLM, as does an `images` / `image` / `pixel_values` column, or an `audios` column of WAV clips that bare `{"type": "audio"}` parts take by order ([rules](../data/dataset-formats.md#sft-vlm)):

```yaml
dataset:
- HuggingFaceM4/FineVision:olmOCR-mix-0225-books
conversation_field: texts
images_field: images
```

The shipped configs are `examples/sft/qwen3_5/qwen3.5-9b-vl-ocr-olmocr.yaml` and `qwen3.5-9b-vl-docvqa.yaml`.

`freeze_vision_tower: true`, `min_pixels` and `max_pixels` work in every script that has a vision path. Setting `freeze_vision_tower: true` freezes the vision and audio towers and their projectors (`media_module_names`, `halo/models/introspection/module_tree.py`), so you can train the text tower on image data. Adapters already freeze the base and refuse this setting, as does a checkpoint with no tower. A trained tower takes batches that mix image and text rows under `torchrun`, and [Shard groups](../parallelism/data-parallelism.md#shard-groups) lists the two setups that refuse a batch with no image. Its blocks train under reentrant checkpointing too, including adapters and a fine-tune of some blocks ([Tower blocks](../parallelism/data-parallelism.md#tower-blocks-under-reentrant-checkpointing)).

`min_pixels` and `max_pixels` bound the pixels per image, and with them the tokens each image costs. They require a processor that resizes by pixel count, like the Qwen family's, and other processors refuse them. A pre-processed dataset keeps what it was baked with. They are set on the processor, so they are included in the export.

The VLM limits apply to a run that declares images, not to every multimodal checkpoint. On such a run these settings fail loudly:

- `packing` and `padding_free`, because images cannot be packed
- `train_on_last_assistant_only`, because all assistant turns train
- `interleaved_thinking`, because no VLM template renders `clear_thinking`
- CP, because patch features do not slice by token chunk

`generate_eval_examples` is skipped with a warning instead. The one exception to this scope is `init_from_scratch`: a checkpoint loaded as multimodal refuses it at the model load, whatever the run declares.

The VLM collator never truncates. A batch whose media and text tokens exceed `max_length` raises, since truncating would desync the placeholders from their features. Audio clips have a separate duration and encoding contract ([SFT VLM](../data/dataset-formats.md#sft-vlm)). With `train_on_completions_only`, the collator raises at construction if the processor's chat template never renders your `assistant_message_template`, or if the template does not end assistant turns with a turn terminator. In the latter case, set `eos_token` to the token the template closes a turn with ([Collators → Constraints](../data/collators.md#constraints)).

For datasets that mark individual assistant turns as context, `message_loss_mask_field` names the boolean on every assistant message where `true` leaves that turn out of the loss while keeping it in the context. It needs `train_on_completions_only: true` and raw VLM rows; the rendered assistant markers must number the assistant messages, which excludes Gemma 4 tool-call rows and Muse Glimmer reasoning replies ([Collators → Per-message loss flags](../data/collators.md#per-message-loss-flags-on-the-vlm-path)).

Under `torchrun`, ranks whose batches hold different media, or no media, reduce in step. See [Data Parallelism → Shard groups](../parallelism/data-parallelism.md#shard-groups) for the setups where they cannot, and the refusal there.

**PaliGemma / PaliGemma 2** are prefix LMs: image and prompt tokens attend bidirectionally, trained tokens causally, and the model reads that split from `token_type_ids` (0 prefix, 1 suffix). The processor does not mark a suffix in a rendered conversation, so the VLM collators write `token_type_ids` themselves (`prefix_lm_token_type_ids`): 0 up to the first scored label, 1 from there on, so every trained token is in the causal suffix. With `train_on_completions_only: false` the suffix opens at the first scored prompt token, so the image tokens after it attend causally. The SDPG teacher branch gets its own `token_type_ids`. No flash kernel runs these models, and their decoder is causal wherever no mask overrides it ([Flash Attention → Model-specific handling](../optimization/flash-attention.md#model-specific-handling)).

The VLM render applies a chat template, so a PaliGemma checkpoint whose processor has none needs `chat_template` set. PaliGemma's processor puts `<bos>` after each row's last image and appends `\n` to each row. Every row of an image run needs an image: without one, the processor splices `<bos>` into the text, so the collator refuses the row. A chat template that renders `<bos>` is refused when the collator is constructed, since every row would then have two, so remove the `{{ bos_token }}` that a Gemma template opens with. The appended newline lands after the conversation and never trains. On a prompt the processor serves, it lands after the generation prompt, where no training row has one.

A Gemma template ends turns with `<end_of_turn>` instead of PaliGemma's `<eos>`, so completion-only training under one needs `eos_token: <end_of_turn>`. A requested Liger `fused_linear_cross_entropy` is also forced off ([Liger Kernels](../optimization/liger-kernels.md#fused-loss-under-a-multimodal-wrapper)). DPO, KTO and SMPO refuse PaliGemma on image data ([Modality support](../reference/trainer-architecture.md#modality-support)).

## Parallelism

Axis sizes are set via CLI flags: `--expert_parallel_size`, `--context_parallel_size`, `--tensor_parallel_size`, `--expert_tensor_parallel_size` and `--pipeline_parallel_size`. Combinations that are not on the allowlist in [Supported combinations](../parallelism/README.md#supported-combinations) are rejected at config time. Dense hybrid Qwen3.5/3.6 text towers have a restricted [CP2 SFT path](../parallelism/context-parallelism.md#dense-hybrid-sft). Pure ETP is `--expert_parallel_size=1 --expert_tensor_parallel_size=N` (attention TP and expert TP are mutually exclusive). Native PEFT LoRA supports dense SFT on pure TP with DP=1, and EP+TP and other TP adapter layouts are still rejected. Plain FSDP2 and DDP load the whole model onto every GPU before sharding, so a dense model must fit on one GPU. If it does not, use TP, or PP across NVLink domains ([Data Parallelism](../parallelism/data-parallelism.md#fsdp2-strategy-by-mode)).

Under CP, a batch whose length is not a multiple of `cp_size` is right-padded in `compute_loss`, so a tokenizer without a `pad_token_id` raises there. The loss is normalized over the CP group's tokens, while the metrics are computed on the local chunk. With `fused_linear_cross_entropy` on, the CP wrapper computes the loss for each chunk without materializing the logits plane ([CP fused head loss](../parallelism/context-parallelism.md#fused-head-loss)). In every mode, metrics are reduced once per log, not once per micro-batch ([details](../reference/trainer-architecture.md#sft-loss-and-metrics)).

See [Trainer Compatibility](../reference/trainer-architecture.md#trainer-compatibility) and [Supported Models](../models/README.md#compatibility-matrix).

## MTP heads

`mtp_loss_weight` trains the multi-token-prediction head a family's release ships, alongside the next-token loss or over a frozen trunk ([MTP heads](../optimization/mtp-heads.md)). It works under FSDP2, EP and ETP, and every other axis refuses it before the load.

## Pre-processed datasets

`scripts/before_training/prepare_dataset.py` tokenizes, packs and shards offline:

```bash
python scripts/before_training/prepare_dataset.py \
    --input "s3://bucket/raw/dataset" --output "s3://bucket/preprocessed/dataset" \
    --model_name_or_path "Qwen/Qwen3-8B" --max_length 4096 --test_size 0.01 \
    --num_shards 64 --pack_sequences \
    --assistant_message_template $'<|im_start|>assistant\n'
```

The training script detects the artifact from its `metadata.json` and skips tokenization, holding the run to what was baked in. `max_length`, `train_on_completions_only`, any render knob you set in the YAML and the chat template the checkpoint would export must match the bake, or startup raises. `ShardedDatasetLoader` then assigns shards by DP rank ([Pre-Processing](../data/dataset-preparation.md)).

## Testing a setup

Smoke the config first by reducing `max_length`, setting `max_steps: 5` and launching on 2 GPUs. `examples/sft/deepseek_v4/v4-tiny-random-smoke-ep.yaml` is a tiny-model EP smoke that doesn't require a production checkpoint. Build its tiny checkpoint first with `build_tiny_family_checkpoint` (`tests/common/tiny_models.py`, steps in the recipe header).

```bash
pytest tests/cpu/config tests/cpu/data -m cpu    # config gates, collators, render knobs
torchrun --nproc_per_node=2 tests/gpu/trainers/sft/test_sft_gptoss_modes.py --mode ep
```

`tests/gpu/trainers/sft/` holds suites per model with one `--mode` per parallel shape (FSDP2, EP, CP, TP, EP+CP, EP+TP, pure ETP), plus resume, VLM and sinks; the MoE and dense mode suites share one body, `tests/common/sft_modes.py`.

## Related pages

- [Preference Optimization (SMPO, DPO)](preference/README.md) · [Pre-training](pretraining.md) · [Pipeline Parallelism](../parallelism/pipeline-parallelism.md)
- [Collators](../data/collators.md) · [Padding-Free Collator](../optimization/padding-free-collator.md) · [Checkpoints & Resume](../reference/checkpoints.md)
