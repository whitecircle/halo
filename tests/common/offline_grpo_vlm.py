"""Offline GRPO image groups for the CPU suites: a noise image per group, rows mapped through the processor recipe whose
patch geometry the tiny Qwen3-VL tower reads, and that tower's policy over the recipe's tokenizer."""

from types import SimpleNamespace

import numpy as np
import torch
from datasets import Dataset
from PIL import Image

from halo.trainers.grpo.offline.group_rows import tokenize_offline_splits
from tests.common.tiny_models import TINY_QWEN3_VL_FAMILY, tiny_family_model

VLM_PROCESSOR = "qwen3_5_moe"
REPLIES = ("A square of noise .", "noise .")
# 56 pixels resize to the processor's 64, a 4x4 patch grid that merges to this many placeholders.
IMAGE_TOKENS = 4


def noise_image(seed: int) -> Image.Image:
    return Image.fromarray((np.random.RandomState(seed).rand(56, 56, 3) * 255).astype("uint8"))


def image_group(
    image: Image.Image | None = None, rewards: tuple[float, float] = (1.0, 0.0), text: str = "Describe the image ."
) -> dict:
    """One group of :data:`REPLIES` to ``text`` about ``image``, or a text-only group when it is ``None``."""
    parts = [{"type": "image"}] if image is not None else []
    return {
        "prompt": [{"role": "user", "content": [*parts, {"type": "text", "text": text}]}],
        "completions": [[{"role": "assistant", "content": [{"type": "text", "text": reply}]}] for reply in REPLIES],
        "rewards": list(rewards),
        "images": [image] if image is not None else [],
    }


def vlm_rows(processor, groups: list[dict] | Dataset, **map_fields) -> Dataset:
    """``groups``, or a dataset of them typing its columns, through the image run's tokenize map, unbounded unless
    ``map_fields`` set a budget."""
    fields = {
        "dataset_num_proc": 1,
        "max_prompt_length": None,
        "max_completion_length": None,
        "advantage_method": "z_norm",
        "best_completion_emphasis": 0.0,
        "drop_degenerate_groups": False,
    }
    dataset = groups if isinstance(groups, Dataset) else Dataset.from_list(groups)
    rows, _ = tokenize_offline_splits(
        dataset, None, SimpleNamespace(**(fields | map_fields)), processor, None, None, is_vlm=True
    )
    return rows


def qwen3_vl_policy(processor, attn: str = "sdpa"):
    """The tiny Qwen3-VL tower in training mode, seeded, its image token the processor's."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_QWEN3_VL_FAMILY, processor.tokenizer).train()
    model.config.image_token_id = processor.image_token_id
    for config in (model.config, model.config.get_text_config()):
        config._attn_implementation = attn
    return model
