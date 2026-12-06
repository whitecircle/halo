"""PEFT adapter inference for Halo calendar cases."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo_pers.eval.grade import grade_prediction


class AdapterRunner:
    """Load a HF model (hub id or local dir), optionally one PEFT LoRA; grade cases."""

    def __init__(
        self,
        *,
        model_name: str,
        adapter_path: Path | str | None = None,
        max_new_tokens: int = 8,
        device: str | None = None,
    ):
        self.model_name = model_name
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.max_new_tokens = max_new_tokens
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        if self.adapter_path is not None:
            has_weights = (
                (self.adapter_path / "adapter_model.safetensors").is_file()
                or (self.adapter_path / "adapter_model.bin").is_file()
            )
            if not has_weights:
                raise FileNotFoundError(f"No adapter weights under {self.adapter_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map={"": 0} if device == "cuda" else None,
            trust_remote_code=True,
        )
        if device == "cpu":
            model = model.to(device)
        if self.adapter_path is not None:
            model = PeftModel.from_pretrained(model, str(self.adapter_path))
        self.model = model
        self.model.eval()

    def close(self) -> None:
        del self.model
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def generate(self, messages: list[dict[str, str]]) -> str:
        batch = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        with torch.inference_mode():
            tokens = self.model.generate(
                **batch, max_new_tokens=self.max_new_tokens, do_sample=False
            )
        return self.tokenizer.decode(
            tokens[0, batch["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()

    def predict_cases(self, cases: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        for case in cases:
            raw = self.generate(case["messages"])
            yield grade_prediction(case, raw)
