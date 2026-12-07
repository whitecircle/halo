"""Gradient-descent leaf: continue LoRA SFT from the parent adapter (TreeLoRA train_one_task style)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def train_gd_leaf(
    *,
    base_model: str,
    parent_adapter: Path | str,
    train_data: Path | str,
    out_dir: Path | str,
    max_steps: int = 320,
    warmup_steps: int = 8,
    max_length: int = 512,
    lr: float = 1e-4,
    seed: int = 31,
) -> Path:
    """Continue PEFT LoRA from ``parent_adapter`` on ``train_data``; save under ``out_dir``."""
    import torch  # noqa: PLC0415
    from datasets import Dataset  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415
    from trl import SFTConfig, SFTTrainer  # noqa: PLC0415

    parent = Path(parent_adapter)
    data_path = Path(train_data)
    out = Path(out_dir)
    if out.exists() and (out / "adapter_config.json").is_file():
        return out
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for line in data_path.read_text().splitlines():
        if not line.strip():
            continue
        rows.append({"messages": json.loads(line)["messages"]})
    dataset = Dataset.from_list(rows)

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, str(parent), is_trainable=True)
    model.train()

    def to_text(example: dict[str, Any]) -> dict[str, str]:
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        return {"text": text}

    dataset = dataset.map(to_text, remove_columns=dataset.column_names)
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
