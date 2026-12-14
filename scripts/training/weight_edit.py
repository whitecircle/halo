"""Weight-edit launch. One process, a LoRA model, and the dataset loader online GRPO uses."""

from types import SimpleNamespace

import torch
from peft import PeftModel
from transformers import AutoTokenizer
from trl import get_quantization_config

from halo.configs.script_arguments import ModelArguments
from halo.configs.weight_edit import WeightEditConfig, WeightEditScriptArguments
from halo.data.render_columns import reject_missing_render_column
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.data_setup import load_script_datasets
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


# The GRPO loader copies this many leading training rows into a placeholder test split when the source has none.
_PLACEHOLDER_TEST_ROWS = 100


def _dataset_label(dataset) -> str:
    if isinstance(dataset, list):
        return ", ".join(dataset)
    return str(dataset)


def _prompt_ok(prompt) -> bool:
    return (isinstance(prompt, str) and bool(prompt)) or (isinstance(prompt, list) and bool(prompt))


def _one_row(row, args: WeightEditScriptArguments, label: str, index: int) -> dict:
    prompt = row.get(args.prompt_field)
    completion = row.get("completion")
    if not _prompt_ok(prompt) or not isinstance(completion, str) or not completion:
        raise ValueError(
            f"{label} row {index} needs a non-empty {args.prompt_field} and a non-empty string completion, "
            f"got prompt={prompt!r}, completion={completion!r}."
        )
    item = {"prompt": prompt, "completion": completion}
    if args.answer_field in row and row[args.answer_field] is not None:
        answer = row[args.answer_field]
        item["answer"] = answer if isinstance(answer, str) else str(answer)
    return item


def _rows(dataset, args: WeightEditScriptArguments, label: str) -> list[dict]:
    return [_one_row(row, args, label, index) for index, row in enumerate(dataset)]


def _is_placeholder_test(loaded) -> bool:
    """The loader's stand-in test split, a copy of the training head, is not a held-out set."""
    train, test = loaded["train"], loaded["test"]
    width = min(_PLACEHOLDER_TEST_ROWS, len(train))
    if len(test) != width:
        return False
    return test.to_list() == train.select(range(width)).to_list()


def _uses_split_marker(dataset, label: str) -> bool:
    """A ``split`` column marks held-out rows. Any other value is refused, including when none say ``held_out``."""
    if "split" not in dataset.column_names:
        return False
    values = dataset["split"]
    unknown = sorted({value for value in values if value not in (None, "train", "held_out")})
    if unknown:
        raise ValueError(f"{label} split values {unknown} are not 'train' or 'held_out'.")
    return any(value == "held_out" for value in values)


def _partition_split_column(dataset, args: WeightEditScriptArguments, label: str):
    training, held_out = [], []
    for index, row in enumerate(dataset):
        split = row.get("split") or "train"
        if split not in ("train", "held_out"):
            raise ValueError(f"{label} row {index} split={split!r} is not 'train' or 'held_out'.")
        item = _one_row(row, args, label, index)
        (held_out if split == "held_out" else training).append(item)
    if not training:
        raise ValueError(f"{label} has no training rows. A held-out row is scored and does not decide the keep.")
    return training, held_out


def load_weight_edit_rows(args: WeightEditScriptArguments) -> tuple[list[dict], list[dict]]:
    """Training rows and held-out rows from the dataset loader online GRPO uses.

    ``load_script_datasets`` accepts a Hub id, an ``s3://`` URI, a ``save_to_disk`` directory and a data file.
    A row ``split`` of ``held_out`` is scored and left out of the keep. Otherwise the source's test split is
    the held-out set, and a placeholder test the loader invented is not.
    """
    loaded, _presharded = load_script_datasets(
        args,
        ParallelismConfig(world_size=1, gpus_per_node=1),
        conversation_field=args.prompt_field,
        conversation_knob="prompt_field",
    )
    label = _dataset_label(args.dataset)
    if any(term.reads_answer for term in args.reward_terms):
        reject_missing_render_column(loaded, label, "answer_field", args.answer_field)
    train = loaded["train"]
    if _uses_split_marker(train, label):
        return _partition_split_column(train, args, label)
    training = _rows(train, args, label)
    if not training:
        raise ValueError(f"{label} has no training rows. A held-out row is scored and does not decide the keep.")
    if args.test_size is None and _is_placeholder_test(loaded):
        return training, []
    return training, _rows(loaded["test"], args, label)


def main() -> None:
    reject_multi_rank_weight_edit()
    args, config, model_config = parse_script_args(WeightEditScriptArguments, WeightEditConfig, ModelArguments)
    if not model_config.use_peft:
        raise ValueError(
            "Weight edit trains LoRA B matrices. Set use_peft: true and name the modules in lora_target_modules."
        )
    training, held_out = load_weight_edit_rows(args)
    model = load_weight_edit_model(model_config, config)
    model = move_model_to_local_device(model)
    # The commit the load stamped, else the pin in the YAML. "main" is the pin when the YAML sets none.
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_name_or_path,
        trust_remote_code=model_config.trust_remote_code,
        revision=model_config.model_revision,
    )
    trainer = WeightEditTrainer(
        model=model,
        processing_class=tokenizer,
        conversations=training,
        held_out=held_out,
        dataset=args.dataset,
        rewards=args.rewards,
        model_revision=getattr(getattr(model, "config", None), "_commit_hash", None) or model_config.model_revision,
        steps=config.steps,
        sigma=config.sigma,
        seed=config.seed,
        output_dir=config.output_dir,
    )
    trainer.train(resume_from_checkpoint=config.resume_from_checkpoint)


if __name__ == "__main__":
    with_distributed_teardown(main)()
