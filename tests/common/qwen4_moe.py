"""The tiny Qwen4 (``qwen4_moe``) the Qwen4 tests share: Flash-Next's tiny towers under Qwen4's config classes, and the
recorded tiny release (``tests/common/qwen4_moe_release.py``) with the policy load, rows and QSA key sets Halo's side
reads off it, and the entry-script runs that hold a frozen copy of it."""

import contextlib
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from datasets import Dataset, DatasetDict, Image, Sequence
from transformers import PreTrainedModel, PreTrainedTokenizerBase, Qwen4MoeConfig

from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
from halo.model_loading.parallel import loader
from halo.models.families.qwen4_exp import sparse_attention
from halo.models.upstream.qwen4_processor import RELEASE_TOKENIZER_SUBFOLDER
from tests.common.checkpoint_io import safetensors_state_dict
from tests.common.models import TINY_QWEN4_EXP_CONFIG, TINY_QWEN4_EXP_VISION_CONFIG
from tests.common.parallelism import make_parallelism_config
from tests.common.qwen4_exp import packed_markers, packed_positions, selection_keys
from tests.common.qwen4_moe_release import DOCUMENT_LENGTHS, load_record, release_tensors, write_release_checkpoint
from tests.common.tiny_models import word_level_tokenizer

# Every word of the entry corpus's conversations (``write_entry_corpus``), under ids the release's vocabulary holds.
COMPAT_WORDS = ("user", "assistant", "What", "is", "+", "?", *(str(number) for number in range(31)))
COMPAT_CHAT_TEMPLATE = "{% for message in messages %}{{ message['role'] }} {{ message['content'] }} {% endfor %}"
ROOT_WORDS = ("remote", "processor")
# What the text-only class names a composite key: its text tower moves to the root.
TEXT_TOWER_PREFIX = "model.language_model."
# The recorded rows a frozen copy is compared on beside the policy.
FROZEN_COPY_ROWS = ("single", "right_padded", "left_padded", "packed")
# The sums a frozen-copy run trains on, every word of them in ``COMPAT_WORDS``; the last two rows are the test split.
_FROZEN_COPY_SUMS = tuple((i, 2 * i) for i in range(12))
_FROZEN_COPY_TRAIN_ROWS = 10
# The row cap of every frozen-copy method but offline GRPO, which caps the prompt and the completion apart.
_FROZEN_COPY_MAX_LENGTH = {"max_length": 48}
# Every frozen-copy run's fields on the release: the text-tower policy and its tokenizer, the family's SDPA, one logged
# step per optimizer step.
FROZEN_COPY_RUN_FIELDS = {
    "text_only_model": True,
    "tokenizer_subfolder": RELEASE_TOKENIZER_SUBFOLDER,
    "attn_implementation": "sdpa",
    "per_device_train_batch_size": 2,
    "learning_rate": 1e-3,
    "lr_scheduler_type": "constant",
    "logging_steps": 1,
    "save_strategy": "steps",
    "use_liger_kernel": False,
    "gradient_checkpointing": False,
    "report_to": "none",
    "seed": 42,
    "moe_balancing": "none",
}


@dataclass(frozen=True)
class FrozenCopyRun:
    """One entry script's run holding a frozen copy of the release: its ``halo launch`` name, rows and fields, the
    metrics a frozen copy scoring what the policy scores logs as 0 at the first step, and the fields naming the
    release."""

    method: str
    rows: str
    fields: dict
    zero_metrics: tuple[str, ...]
    release_fields: tuple[str, ...] = field(default=("model_name_or_path",))


FROZEN_COPY_RUNS = {
    "dpo_live_reference": FrozenCopyRun(
        "preference/dpo", "pairs", {"beta": 0.1, **_FROZEN_COPY_MAX_LENGTH}, ("rewards/chosen", "rewards/rejected")
    ),
    "dpo_precomputed_reference": FrozenCopyRun(
        "preference/dpo",
        "pairs",
        {"beta": 0.1, "precompute_ref_log_probs": True, **_FROZEN_COPY_MAX_LENGTH},
        ("rewards/chosen", "rewards/rejected"),
    ),
    "kto_live_reference": FrozenCopyRun(
        "preference/kto", "unpaired", {"beta": 0.1, **_FROZEN_COPY_MAX_LENGTH}, ("kl",)
    ),
    "qwen4_teacher_qwen4_student": FrozenCopyRun(
        "distillation/teacher-distill",
        "messages",
        {
            "teacher_tokenizer_subfolder": RELEASE_TOKENIZER_SUBFOLDER,
            "train_on_completions_only": False,
            **_FROZEN_COPY_MAX_LENGTH,
        },
        ("distillation_loss",),
        release_fields=("model_name_or_path", "teacher_model"),
    ),
    "self_distill_reference": FrozenCopyRun(
        "distillation/self-distill",
        "prompt",
        {
            "reference_kl_coef": 0.5,
            "sdpg_beta_base": 0.0,
            "train_on_completions_only": False,
            **_FROZEN_COPY_MAX_LENGTH,
        },
        ("reference_kl",),
    ),
    "offline_grpo_run_start_kl": FrozenCopyRun(
        "grpo/offline",
        "graded",
        {"kl_beta": 0.1, "max_prompt_length": 24, "max_completion_length": 8},
        ("positive/kl_max", "negative/kl_max"),
    ),
}


def qwen4_moe_tiny_config(**text_overrides) -> Qwen4MoeConfig:
    """The composite on SDPA; its text tower is ``config.text_config``."""
    config = Qwen4MoeConfig(
        text_config={**TINY_QWEN4_EXP_CONFIG, **text_overrides}, vision_config=dict(TINY_QWEN4_EXP_VISION_CONFIG)
    )
    config._attn_implementation = "sdpa"
    return config


def build_tiny_qwen4_release(directory: Path) -> Path:
    """The recorded tiny release in ``directory``, with a root tokenizer and a different one, which alone renders
    conversations, in ``tokenizer-compat``, as the release ships its two."""
    write_release_checkpoint(directory)
    word_level_tokenizer(ROOT_WORDS).save_pretrained(directory)
    compat = word_level_tokenizer(COMPAT_WORDS)
    compat.chat_template = COMPAT_CHAT_TEMPLATE
    compat.save_pretrained(directory / RELEASE_TOKENIZER_SUBFOLDER)
    return directory


def load_tiny_release_policy(
    directory: Path, dtype: torch.dtype, *, device: int | str = "cpu", **kwargs
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """The policy load a training script runs, on ``device`` (a GPU's index, or the CPU): the composite's text tower
    and the compat tokenizer."""
    with patch.object(loader, "get_local_rank", lambda: device):
        return loader.load_distributed_model(
            str(directory),
            parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1, use_grouped_gemm=False),
            dtype=dtype,
            trust_remote_code=False,
            **{"text_only_model": True, "tokenizer_subfolder": RELEASE_TOKENIZER_SUBFOLDER, **kwargs},
        )


def load_tiny_release_text(directory: Path, dtype: torch.dtype) -> PreTrainedModel:
    """The composite's text tower through Halo's whole-model load, as a tool reads it, with no process group."""
    config = resolve_build_config(str(directory), revision=None, trust_remote_code=False)
    attn_implementation = apply_family_patches(config, "sdpa")
    model = auto_load_model(
        str(directory), config=config, text_only=True, dtype=dtype, attn_implementation=attn_implementation
    )
    finalize_loaded_model(model, weights_dir=str(directory))
    return model


def text_export_problems(directory: Path) -> list[str]:
    """What keeps an export from being the release's text tower byte for byte in the released schema: its config's
    spelling, or a key, dtype or value of a tensor."""
    config = json.loads((directory / "config.json").read_text())
    problems = []
    if (config.get("model_type"), config.get("architectures")) != ("qwen4_moe_text", ["Qwen4MoeForCausalLM"]):
        problems.append(f"config spells {config.get('model_type')} / {config.get('architectures')}")
    expected = {
        key: tensor
        for key, tensor in release_tensors().items()
        if key.startswith(TEXT_TOWER_PREFIX) or key == "lm_head.weight"
    }
    written = {
        (TEXT_TOWER_PREFIX + key.removeprefix("model.")) if key.startswith("model.") else key: tensor
        for key, tensor in safetensors_state_dict(str(directory)).items()
    }
    problems += [f"missing {key}" for key in sorted(expected.keys() - written.keys())]
    problems += [f"not in the release {key}" for key in sorted(written.keys() - expected.keys())]
    problems += [
        f"differs {key}"
        for key in sorted(expected.keys() & written.keys())
        if written[key].dtype != expected[key].dtype or not torch.equal(written[key], expected[key])
    ]
    return problems


def _turn(role: str, content: str) -> dict:
    return {"role": role, "content": content}


def _question(i: int) -> list[dict]:
    return [_turn("user", f"What is {i} + {i} ?")]


def frozen_copy_rows(kind: str, *, images: Callable[[int], list] | None = None) -> DatasetDict:
    """The sums as ``kind`` rows: preference ``pairs``, ``unpaired`` KTO rows, ``graded`` offline GRPO completions, or
    conversations under the column ``kind``; ``images`` gives each row the images of its sum's index."""
    if kind == "pairs":
        rows = [
            {"prompt": _question(i), "chosen": [_turn("assistant", str(s))], "rejected": [_turn("assistant", "0")]}
            for i, s in _FROZEN_COPY_SUMS
        ]
    elif kind == "unpaired":
        rows = [
            {"prompt": _question(i), "completion": [_turn("assistant", str(s if i % 2 else 0))], "label": bool(i % 2)}
            for i, s in _FROZEN_COPY_SUMS
        ]
    elif kind == "graded":
        rows = [
            {
                "prompt": _question(i),
                "completions": [[_turn("assistant", str(s))], [_turn("assistant", "0")]],
                "rewards": [1.0, 0.0],
            }
            for i, s in _FROZEN_COPY_SUMS
        ]
    else:
        rows = [{kind: [*_question(i), _turn("assistant", str(s))], "answer": str(s)} for i, s in _FROZEN_COPY_SUMS]
    if images is not None:
        rows = [{**row, "images": images(i)} for row, (i, _) in zip(rows, _FROZEN_COPY_SUMS, strict=True)]
    splits = {"train": rows[:_FROZEN_COPY_TRAIN_ROWS], "test": rows[_FROZEN_COPY_TRAIN_ROWS:]}
    built = {name: Dataset.from_list(split) for name, split in splits.items()}
    if images is not None:
        built = {name: split.cast_column("images", Sequence(Image())) for name, split in built.items()}
    return DatasetDict(built)


def write_frozen_copy_config(run: FrozenCopyRun, release: Path, scratch: Path, **fields) -> Path:
    """``run``'s config on ``release``, its rows saved under ``scratch``, with ``fields`` over the shared ones; the run
    writes ``scratch / "run"``."""
    frozen_copy_rows(run.rows).save_to_disk(scratch / "rows")
    config = {
        **FROZEN_COPY_RUN_FIELDS,
        **run.fields,
        **fields,
        **dict.fromkeys(run.release_fields, str(release)),
        "dataset": str(scratch / "rows"),
        "output_dir": str(scratch / "run"),
    }
    path = scratch / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def release_row(name: str) -> dict[str, torch.Tensor]:
    return {key: torch.tensor(values) for key, values in load_record()["rows"][name].items()}


def document_spans() -> list[tuple[int, int]]:
    """Each recorded document's ``(start, stop)`` in the packed row."""
    starts = [sum(DOCUMENT_LENGTHS[:index]) for index in range(len(DOCUMENT_LENGTHS))]
    return [(start, start + length) for start, length in zip(starts, DOCUMENT_LENGTHS, strict=True)]


def packed_release_row(config, *, cu_seq_lens: bool = True) -> dict[str, torch.Tensor]:
    """The recorded documents back to back in one row, with the segment markers the packing collators emit and no
    label across a document; ``cu_seq_lens=False`` leaves out GatedDeltaNet's varlen set."""
    ids = torch.cat([release_row(f"document_{index}")["input_ids"] for index in range(len(DOCUMENT_LENGTHS))], dim=1)
    positions = packed_positions([list(DOCUMENT_LENGTHS)])
    labels = ids.clone()
    labels[0, [start for start, _ in document_spans()]] = -100
    return {
        "input_ids": ids,
        "position_ids": positions,
        "labels": labels,
        **packed_markers(config, positions, cu_seq_lens=cu_seq_lens),
    }


def frozen_copy_logit_mismatches(policy: PreTrainedModel, frozen: PreTrainedModel) -> list[str]:
    """The rows of :data:`FROZEN_COPY_ROWS` on which ``frozen``, on ``policy``'s device, scores other logits than
    ``policy``, both under ``no_grad``: none where the composite's text path runs what the text tower runs."""
    device = next(policy.parameters()).device
    rows = {name: release_row(name) for name in FROZEN_COPY_ROWS if name != "packed"}
    rows["packed"] = {key: value for key, value in packed_release_row(policy.config).items() if key != "labels"}
    mismatched = []
    with torch.no_grad():
        for name, row in rows.items():
            row = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in row.items()}
            if not torch.equal(frozen(**row, use_cache=False).logits, policy(**row, use_cache=False).logits):
                mismatched.append(name)
    return mismatched


@contextlib.contextmanager
def recorded_qsa_keys() -> Iterator[list[torch.Tensor]]:
    """Each indexed layer's ``[batch, length, length]`` key selection, in call order, while the context is open."""
    selections = []
    select = sparse_attention.select_qsa_keys

    def recording(indexer, hidden_states, *args, **kwargs):
        selection = select(indexer, hidden_states, *args, **kwargs)
        selections.append(selection_keys(selection, *hidden_states.shape[:2]))
        return selection

    with patch.object(sparse_attention, "select_qsa_keys", recording):
        yield selections


def key_mask(hex_mask: str, length: int) -> torch.Tensor:
    """The ``[length]`` bool row a recorded hex key mask stands for."""
    bits = int(hex_mask, 16)
    return torch.tensor([bool(bits >> index & 1) for index in range(length)])
