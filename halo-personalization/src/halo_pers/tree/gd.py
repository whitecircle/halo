"""Gradient-descent leaf: continue LoRA SFT from the parent adapter (TreeLoRA train_one_task style)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

GD_MAX_STEPS = 320
GD_WARMUP_STEPS = 8
GD_MAX_LENGTH = 512
GD_LR = 1e-4
GD_SEED = 31
# Halo cw-stb-u*-clean leaf recipe (configs/cw-stb-u-leaf-halo-modal.yaml).
GD_LORA_ALPHA = 16
GD_LORA_DROPOUT = 0.05
GD_ASSISTANT_TEMPLATE = "<|im_start|>assistant\n"


def completion_label_ids(
    tokenizer: Any,
    text: str,
    *,
    max_length: int = GD_MAX_LENGTH,
    assistant_template: str = GD_ASSISTANT_TEMPLATE,
) -> tuple[Any, Any]:
    """``input_ids`` and ``labels`` with prompt tokens masked, matching Halo completion-only SFT."""
    import torch  # noqa: PLC0415

    enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
    input_ids = enc.input_ids[0]
    labels = input_ids.clone()
    template_ids = tokenizer.encode(assistant_template, add_special_tokens=False)
    if not template_ids:
        raise ValueError(f"assistant_template encodes empty: {assistant_template!r}")
    seq = input_ids.tolist()
    start = None
    for i in range(len(seq) - len(template_ids) + 1):
        if seq[i : i + len(template_ids)] == template_ids:
            start = i
    if start is None:
        raise ValueError(
            f"assistant_template {assistant_template!r} not found in tokenized row "
            f"(len={len(seq)}); cannot build completion-only labels"
        )
    labels[: start + len(template_ids)] = -100
    return input_ids, labels


def sft_texts(train_data: Path | str, tokenizer: Any) -> list[str]:
    """Chat-templated training texts, one per JSONL row, as the GD leaf trains on them."""
    texts = []
    for line in Path(train_data).read_text().splitlines():
        if not line.strip():
            continue
        texts.append(
            tokenizer.apply_chat_template(
                json.loads(line)["messages"],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
        )
    return texts


def train_gd_leaf(
    *,
    base_model: str,
    parent_adapter: Path | str,
    train_data: Path | str,
    out_dir: Path | str,
    max_steps: int = GD_MAX_STEPS,
    warmup_steps: int = GD_WARMUP_STEPS,
    max_length: int = GD_MAX_LENGTH,
    lr: float = GD_LR,
    seed: int = GD_SEED,
) -> Path:
    """Continue PEFT LoRA from ``parent_adapter`` on ``train_data``; save under ``out_dir``."""
    import torch  # noqa: PLC0415
    from datasets import Dataset  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415
    from trl import SFTConfig, SFTTrainer  # noqa: PLC0415

    parent = Path(parent_adapter)
    out = Path(out_dir)
    if out.exists() and (out / "adapter_config.json").is_file():
        return out
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = Dataset.from_list([{"text": text} for text in sft_texts(train_data, tokenizer)])

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, str(parent), is_trainable=True)
    model.train()

    work = out / "_train"
    config = SFTConfig(
        output_dir=str(work),
        max_steps=max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        logging_steps=max(1, max_steps // 40),
        logging_first_step=True,
        save_strategy="steps",
        save_steps=max_steps,
        save_total_limit=1,
        save_only_model=True,
        report_to=[],
        seed=seed,
        bf16=True,
        max_length=max_length,
        dataset_text_field="text",
        packing=False,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(out))
    return out
