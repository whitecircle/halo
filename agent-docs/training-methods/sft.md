# Supervised Fine-Tuning (SFT)

SFT is the step that comes before preference optimization ([DPO/SMPO](preference/README.md)) or RL ([GRPO](grpo/README.md)), and it trains on conversation data with cross-entropy. The trainer is `DistributedSFTTrainer`, and the script is `scripts/training/sft.py`. It takes text and vision-language checkpoints and supports `lowp_precision` QAT, which is also supported by [teacher distillation](distillation/teacher-distillation.md#quantization-aware-distillation) on its student. The same trainer is used for raw-text corpora and random-init runs ([Pre-training](pretraining.md)).

## Dataset

Each row holds a conversation under `conversation_field` (default `prompt`):

```jsonl
{"prompt": [{"role": "user", "content": "Explain gravity."}, {"role": "assistant", "content": "Gravity is..."}]}
```

Sources can be `s3://`, the HuggingFace Hub or a local path. `dataset_ratio` controls the fraction of rows to keep from each source, in (0, 1]. With a scalar it applies to every source in a list, and with a list it maps 1:1. Rows that are longer than `max_length` are dropped, not truncated, because a conversation that is cut off mid-turn is corrupt. If there are no rows left in the train split, loading raises.

Halo renders every row with `tokenizer.apply_chat_template`, so train under the same template that the model is served with. If the two disagree, you get worse results and no signal in the loss. See [Chat templates](../data/dataset-formats.md#chat-templates) for the template knobs. `interleaved_thinking: true` keeps `<think>…</think>` in the history, for GLM-family templates that must byte-match the rollouts. It is only for text, and the VLM path raises on it.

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

`train_on_completions_only` masks the prompt tokens out, so the loss is only computed over the assistant turns. It requires `assistant_message_template`, the rendered text that an assistant turn starts with, and startup checks it against the chat template. `train_on_last_assistant_only` further restricts the loss to the last assistant turn.

`packing` packs short rows into fixed `max_length` blocks. With [`tree_packing`](../optimization/tree-packing.md), a prefix that is shared by several rows is stored only once. `padding_free` flattens the batch into a single varlen sequence.

Use a higher learning rate for LoRA (`use_peft`) than for a full fine-tune. The shipped SFT LoRA recipes use `1e-4` ([PEFT](../optimization/peft.md#hyperparameters)). `lowp_precision` simulates fp8 or fp4 matmuls over bf16 master weights. It quantizes and dequantizes, and then runs the matmul in bf16 ([QAT](../optimization/low-precision-moe-kernels.md)).

These are refused at startup:

- `packing` and `padding_free` at the same time, `packing` without an explicit `max_length` (the pack size is what bounds memory), and `eval_packing: true` without `packing`.
- Multi-document rows on a family whose forward pass cannot keep the documents separate ([Document isolation](../data/collators.md#document-isolation-under-packing)). This covers `packing` on a dense backend for GPT-OSS, Bailing/Ling and GLM-5 Next, and `packing` or `padding_free` on DeepSeek-V4's compressed KV or on GatedDeltaNet layers without their segment-aware kernels. It also covers `packing` or `padding_free` on linear-attention layers or short convolutions (Inkling) that no segment marker reaches, unless you set `allow_cross_document_linear_attention: true`.
- `padding_free` on a non-varlen attention implementation, or under CP or PP. CP also refuses `packing`, though you can use it under PP ([PP packing](../parallelism/pipeline-parallelism.md#packing)).
- A pinned `flash_attention_4` that the load keeps for a softcapped model (Gemma 2 27B), because FA4's varlen kernels have not been validated with a softcap. This is checked before the model is loaded, regardless of whether the rows are packed, padding-free or padded. Padded rows count if a training or evaluation batch contains more than one. When head_dim is 256, the resolver moves the pin to FA2.
- TRL's `completion_only_loss` and `assistant_only_loss`, and a non-default `dataset_text_field` or `dataset_kwargs`, because they act in the dataset preparation and collator that this script replaces. The script renders each row's `conversation_field` itself, so preprocess a raw text column offline with `prepare_dataset.py --mode text`, which tokenizes it.
- TRL's `chat_template_path`. The trainer applies it after the script has rendered every row, so the checkpoint would be exported with a chat template that the model never trained on. Provide `chat_template` instead, with `force_chat_template: true` to overwrite a chat template that the checkpoint already ships.

With `use_liger_kernel: false`, TRL 1.14 defaults `loss_type` to `chunked_nll` if you don't set it. That projects `lm_head` outside of the model's forward, which means it skips the family's head transform and the router aux loss. So the trainer replaces any `chunked_nll`, whether you set it or TRL resolved it, with `nll` and logs a warning.

The per-family configs are in `examples/sft/`. The types and defaults of all the fields are in [SFTConfig](../reference/configuration-reference.md#trl-trainer-configs) and [SFTScriptArguments](../reference/configuration-reference.md#sftscriptarguments). The parser turns on `use_liger_kernel` and `bf16`, and with pinned batches `accelerator_config.non_blocking`, and turns off `logging_nan_inf_filter`.

`attn_implementation` is auto-selected. It is FA4 on Blackwell, FA3 on Hopper, FA2 on Ampere and Ada, and SDPA on an older GPU. On Blackwell, an unpinned run uses FA2 instead of FA4 for packed or padding-free rows on the head_dim-256 GatedDeltaNet families (Qwen3.5/3.6 and Qwen3-Next). It also uses FA2 on Blackwell for a softcapped model whose rows reach FA4's varlen call ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)).

A pre-processed corpus is treated the way it was baked.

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

To train the text tower on image data, set `freeze_vision_tower: true`. It freezes the vision and audio towers and their projectors (`media_module_names`, `halo/models/introspection/module_tree.py`). Adapters already freeze the base and refuse this setting, and so does a checkpoint with no tower. `freeze_vision_tower: true`, `min_pixels` and `max_pixels` work in every script that has a vision path.

A trained tower takes batches that mix image and text rows under `torchrun`. [Shard groups](../parallelism/data-parallelism.md#shard-groups) lists the two setups that refuse a batch with no image. The blocks of a tower also train under reentrant checkpointing, including adapters and a fine-tune of some blocks ([Tower blocks](../parallelism/data-parallelism.md#tower-blocks-under-reentrant-checkpointing)).

`min_pixels` and `max_pixels` bound the number of pixels per image, which in turn bounds the number of tokens each image costs. They are only supported on processors that resize by pixel count, like the Qwen family's. Other processors refuse them. If you use a pre-processed dataset, it keeps whatever it was baked with. The settings are on the processor, so they are included in the export.

The VLM limits apply to a run that declares images, not to all multimodal checkpoints. When you do declare
images, these settings fail loudly:

- `packing` and `padding_free`, since images cannot be packed
- `train_on_last_assistant_only`, since all assistant turns are trained
- `interleaved_thinking`, since no VLM template renders `clear_thinking`
- CP, since patch features do not slice by token chunk

`generate_eval_examples` is skipped with a warning instead. The one exception to this scope is `init_from_scratch`. If you load a checkpoint as multimodal, it refuses that setting at the model load, regardless of what the run declares.

The VLM collator never truncates, because truncating would desync the placeholders from their features. If the media and text tokens in a batch exceed `max_length`, it raises. Audio clips have their own duration and encoding contract, covered in [SFT VLM](../data/dataset-formats.md#sft-vlm).

With `train_on_completions_only`, the collator also raises at construction time in two cases. Either the processor's chat template never renders your `assistant_message_template`, or it does not end assistant turns with a turn terminator. In the latter case, set `eos_token` to the token that the template uses to close a turn ([Collators → Constraints](../data/collators.md#constraints)).

Under `torchrun`, ranks that have different media in their batches, or no media at all, reduce in step. See [Data Parallelism → Shard groups](../parallelism/data-parallelism.md#shard-groups) for the setups where this is not possible, and the refusal there.

**PaliGemma / PaliGemma 2** are prefix LMs. The image and prompt tokens attend bidirectionally, and the trained tokens attend causally. The model uses `token_type_ids` to read that split, 0 for the prefix and 1 for the suffix. The VLM collators write `token_type_ids` themselves (`prefix_lm_token_type_ids`), because the processor does not mark a suffix in a rendered conversation. They mark the row as 0 up to the first scored label, and as 1 from that point on, so every trained token is in the causal suffix. With `train_on_completions_only: false`, the suffix starts at the first scored prompt token, so the image tokens after that point attend causally. No flash kernel runs these models, and their decoder is causal wherever no mask overrides it ([Flash Attention → Model-specific handling](../optimization/flash-attention.md#model-specific-handling)). The SDPG teacher branch gets its own `token_type_ids`.

Because the VLM render applies a chat template, you need to set `chat_template` for a PaliGemma checkpoint whose processor does not have one. PaliGemma's processor puts `<bos>` after the last image in each row and appends a `\n` to each row.

Every row in an image run needs an image. If a row doesn't have one, the processor splices `<bos>` into the text, so the collator refuses the row. A chat template that renders `<bos>` is refused when the collator is constructed, because then every row would have two. So if you use a Gemma template, remove the `{{ bos_token }}` that it opens with.

The newline that PaliGemma appends to every row is placed after the end of the conversation and is never trained on. On a prompt the processor serves, the newline is placed after the generation prompt, where no training row has one.

Under a Gemma template, turns end with `<end_of_turn>` instead of PaliGemma's `<eos>`. For completion-only training you then need to set `eos_token: <end_of_turn>`. A requested Liger `fused_linear_cross_entropy` is also forced off ([Liger Kernels](../optimization/liger-kernels.md#fused-loss-under-a-multimodal-wrapper)). DPO, KTO and SMPO refuse PaliGemma on image data ([Modality support](../reference/trainer-architecture.md#modality-support)).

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
