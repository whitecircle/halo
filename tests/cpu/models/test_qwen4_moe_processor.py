#!/usr/bin/env python
"""``AutoProcessor`` builds Qwen4's processor from the release's layout without its remote code: transformers'
``Qwen3VLProcessor`` over the release's image and video processor configs and the tokenizer and template of its
``tokenizer-compat/``. Halo's VLM render runs on it, and a save of it loads in stock transformers as that class."""

import json
import subprocess
import sys
from unittest.mock import patch

import pytest
from transformers import AutoProcessor, AutoTokenizer, Qwen2VLImageProcessor, Qwen3VLProcessor
from transformers.models.auto.processing_auto import PROCESSOR_MAPPING

from halo.data.vlm_render import extract_conversation_images, render_vlm_text, run_vlm_processor
from tests.common.qwen4_moe_processor import (
    COMPAT_TEMPLATE,
    MAX_PIXELS,
    MIN_PIXELS,
    compat_tokenizer,
    image_conversation,
    write_release_processor_files,
)
from tests.common.repo import REPO_ROOT


@pytest.fixture
def release(tmp_path):
    write_release_processor_files(tmp_path)
    return tmp_path


def test_autoprocessor_builds_qwen3vl_over_the_compat_tokenizer(release):
    with pytest.raises(ValueError, match="custom code"):
        AutoTokenizer.from_pretrained(release)
    processor = AutoProcessor.from_pretrained(release)
    compat = compat_tokenizer()
    assert type(processor) is Qwen3VLProcessor
    assert isinstance(processor.image_processor, Qwen2VLImageProcessor)
    size = processor.image_processor.size
    assert (size.shortest_edge, size.longest_edge) == (MIN_PIXELS, MAX_PIXELS)
    assert processor.tokenizer.get_vocab() == compat.get_vocab()
    assert processor.chat_template == COMPAT_TEMPLATE
    assert processor.image_token_id == compat.convert_tokens_to_ids("<|image_pad|>")


def test_without_the_registration_the_release_needs_its_remote_code(release):
    with patch.dict(PROCESSOR_MAPPING._extra_content, clear=True), pytest.raises(ValueError, match="custom code"):
        AutoProcessor.from_pretrained(release)


def test_halos_render_expands_an_image_to_its_grid(release):
    processor = AutoProcessor.from_pretrained(release)
    history, images = extract_conversation_images(image_conversation(side=64))
    encoded = run_vlm_processor(processor, [render_vlm_text(processor, history)], [[image.pixels for image in images]])
    # The release's minimum of 65,536 pixels scales a 64 x 64 image to 256 x 256: 16 x 16 patches, merged 2 x 2.
    assert encoded["image_grid_thw"].tolist() == [[1, 16, 16]]
    assert int((encoded["input_ids"] == processor.image_token_id).sum()) == 64
    assert list(encoded["pixel_values"].shape) == [256, 3 * 2 * 16 * 16]


def test_a_saved_processor_loads_as_qwen3vl_without_halo(release, tmp_path):
    saved = tmp_path / "export"
    AutoProcessor.from_pretrained(release).save_pretrained(saved)
    assert json.loads((saved / "processor_config.json").read_text())["processor_class"] == "Qwen3VLProcessor"
    script = (
        "import sys\nfrom transformers import AutoProcessor\n"
        f"p = AutoProcessor.from_pretrained({str(saved)!r})\n"
        "assert not any(name.startswith('halo') for name in sys.modules)\n"
        "print(type(p).__name__, type(p.image_processor).__name__, p.image_token_id)"
    )
    loaded = subprocess.run([sys.executable, "-c", script], cwd=REPO_ROOT, capture_output=True, text=True)
    assert loaded.returncode == 0, loaded.stderr[-2000:]
    image_token_id = compat_tokenizer().convert_tokens_to_ids("<|image_pad|>")
    assert loaded.stdout.split() == ["Qwen3VLProcessor", "Qwen2VLImageProcessor", str(image_token_id)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
