"""Weight-edit launch. One process, a LoRA model, and a JSONL of prompt and completion pairs."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from peft import PeftModel
from transformers import AutoTokenizer
from trl import get_quantization_config

from halo.configs.script_arguments import ModelArguments
from halo.configs.weight_edit import WeightEditConfig, WeightEditScriptArguments
from halo.entrypoints.script import parse_script_args, with_distributed_teardown
from halo.model_loading.dtype import DTYPE_BY_NAME, cast_parameters_to_run_dtype
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import auto_load_model
from halo.model_loading.parallel.peft_setup import build_peft_model, configure_adapter_training
from halo.model_loading.parallel.whole_model import move_model_to_local_device
from halo.trainers.weight_edit.trainer import WeightEditTrainer, reject_multi_rank_weight_edit


def _run_dtype(model_config: ModelArguments) -> torch.dtype:
    dtype = model_config.dtype
    if isinstance(dtype, str):
        try:
            return DTYPE_BY_NAME[dtype]
        except KeyError:
            raise ValueError(
                f"dtype={dtype!r} is not one of {sorted(DTYPE_BY_NAME)}. Weight edit loads the base in that dtype."
            ) from None
    if isinstance(dtype, torch.dtype):
        return dtype
    raise ValueError(f"dtype={dtype!r} is not a load dtype. Set dtype to bfloat16, float16 or float32.")


def load_weight_edit_model(model_config: ModelArguments, config: WeightEditConfig):
    """The base in the run dtype, then a fresh LoRA wrap, or the adapter loaded from a resume directory."""
    if get_quantization_config(model_config) is not None:
        raise ValueError(
            "Weight edit loads the base in dtype and trains LoRA B matrices. Quantized load flags are not read."
        )
    dtype = _run_dtype(model_config)
    load_kwargs = {
        "trust_remote_code": model_config.trust_remote_code,
        "revision": model_config.model_revision,
        "dtype": dtype,
    }
    if model_config.attn_implementation is not None:
        load_kwargs["attn_implementation"] = model_config.attn_implementation
    model = auto_load_model(model_config.model_name_or_path, **load_kwargs)
    cast_parameters_to_run_dtype(model, dtype)
    finalize_loaded_model(model)
    if config.resume_from_checkpoint:
        return PeftModel.from_pretrained(model, config.resume_from_checkpoint, is_trainable=True)
    adapter_args = SimpleNamespace(
        unfreeze_layers_patterns=None,
        freeze_layers_patterns=None,
        bf16=False,
        gradient_checkpointing=False,
    )
    peft_config = configure_adapter_training(adapter_args, model, model_config)
    model, _casted = build_peft_model(model, peft_config, adapter_args)
    return model


def read_prompt_completion_rows(path: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Training rows and held-out rows from one JSONL file.

    Each object has non-empty string ``prompt`` and ``completion`` fields. ``split`` is ``train`` when omitted,
    or ``held_out``. The keep uses the training rows only.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(
            f"Weight edit reads a JSONL file of prompt and completion strings, and {source} is not a file."
        )
    training, held_out = [], []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        prompt, completion = row.get("prompt"), row.get("completion")
        if not isinstance(prompt, str) or not prompt or not isinstance(completion, str) or not completion:
            raise ValueError(
                f"{source} line {line_number} needs non-empty string prompt and completion fields, got {row!r}."
            )
        split = row.get("split", "train")
        if split not in ("train", "held_out"):
            raise ValueError(f"{source} line {line_number} split={split!r} is not 'train' or 'held_out'.")
        pair = {"prompt": prompt, "completion": completion}
        answer = row.get("answer")
        if answer is not None:
            pair["answer"] = answer
        (held_out if split == "held_out" else training).append(pair)
    if not training:
        raise ValueError(f"{source} has no training rows. A held-out row is scored and does not decide the keep.")
    return training, held_out


def main() -> None:
    reject_multi_rank_weight_edit()
    args, config, model_config = parse_script_args(WeightEditScriptArguments, WeightEditConfig, ModelArguments)
    if not model_config.use_peft:
        raise ValueError(
            "Weight edit trains LoRA B matrices. Set use_peft: true and name the modules in lora_target_modules."
        )
    model = load_weight_edit_model(model_config, config)
    model = move_model_to_local_device(model)
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_name_or_path,
        trust_remote_code=model_config.trust_remote_code,
        revision=model_config.model_revision,
    )
    training, held_out = read_prompt_completion_rows(args.dataset)
    trainer = WeightEditTrainer(
        model=model,
        processing_class=tokenizer,
        conversations=training,
        held_out=held_out,
        dataset=args.dataset,
        rewards=args.rewards,
        steps=config.steps,
        sigma=config.sigma,
        seed=config.seed,
        output_dir=config.output_dir,
    )
    trainer.train(resume_from_checkpoint=config.resume_from_checkpoint)


if __name__ == "__main__":
    with_distributed_teardown(main)()
