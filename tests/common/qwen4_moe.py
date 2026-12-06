"""The tiny Qwen4 (``qwen4_moe``) the Qwen4 tests share: Flash-Next's tiny towers under Qwen4's config classes, and the
recorded tiny release (``tests/common/qwen4_moe_release.py``) with the policy load, rows and QSA key sets Halo's side
reads off it."""

import contextlib
import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import torch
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
    directory: Path, dtype: torch.dtype, **kwargs
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """The policy load a training script runs, on the CPU: the composite's text tower and the compat tokenizer."""
    with patch.object(loader, "get_local_rank", lambda: "cpu"):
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
