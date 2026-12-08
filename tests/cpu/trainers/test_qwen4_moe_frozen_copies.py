#!/usr/bin/env python
"""What reaches a frozen Qwen4 model on its tiny release (``tests/common/qwen4_moe_release.json``): a teacher's or a
separate self-distillation reference's tokenizer from its own subfolder, and no image rows: an image run refuses a Qwen4
teacher or reference before any weight loads, while text rows and Flash-Next's spelling pass that check."""

import runpy
import shutil
import types
from pathlib import Path

import pytest
import torch
import yaml
from datasets import Dataset, DatasetDict, Image, Sequence

from halo.configs.distillation import SelfDistillScriptArguments
from halo.models.families.qwen4_exp import releases
from halo.models.families.qwen4_exp.releases import reject_qwen4_image_rows
from halo.models.upstream.qwen4_processor import RELEASE_TOKENIZER_SUBFOLDER
from tests.common.datasets import digit_image
from tests.common.mtp_heads import run_entry
from tests.common.qwen4_exp import tiny_qwen4_exp_text_config
from tests.common.qwen4_moe import COMPAT_WORDS, build_tiny_qwen4_release, qwen4_moe_tiny_config
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model

# Every word the runs' rows use, all in the compat tokenizer (``COMPAT_WORDS``).
_PAIRS = [(i, 2 * i) for i in range(12)]
# The row cap of every method but offline GRPO, which caps the prompt and the completion apart.
_MAX_LENGTH = {"max_length": 48}
# reject_qwen4_image_rows's refusal and the composite policy's (reject_qwen4_composite_training).
_IMAGE_ROWS_REFUSAL = "scores text rows only"
_COMPOSITE_POLICY_REFUSAL = "loads for training only through its text tower"
# A traceback frame of the student's load, which every check on the frozen model precedes.
_STUDENT_LOAD_FRAME = "in load_policy_model"
_RUN = {
    "text_only_model": True,
    "tokenizer_subfolder": RELEASE_TOKENIZER_SUBFOLDER,
    "attn_implementation": "sdpa",
    "per_device_train_batch_size": 2,
    "learning_rate": 1e-3,
    "lr_scheduler_type": "constant",
    "logging_steps": 1,
    "max_steps": 2,
    "save_strategy": "steps",
    "save_steps": 2,
    "bf16": False,
    "use_cpu": True,
    "use_liger_kernel": False,
    "gradient_checkpointing": False,
    "report_to": "none",
    "seed": 42,
    "moe_balancing": "none",
    # The reference runs the model's own MoE forward; so does the policy here, so the two score the same sums.
    "use_grouped_gemm": False,
}


@pytest.fixture(scope="module")
def release(tmp_path_factory) -> Path:
    return build_tiny_qwen4_release(tmp_path_factory.mktemp("qwen4_release"))


def _turn(role: str, content: str) -> dict:
    return {"role": role, "content": content}


def _question(i: int) -> list[dict]:
    return [_turn("user", f"What is {i} + {i} ?")]


def _splits(rows: list[dict]) -> DatasetDict:
    return DatasetDict({"train": Dataset.from_list(rows[:10]), "test": Dataset.from_list(rows[10:])})


@pytest.mark.parametrize("subfolder", [RELEASE_TOKENIZER_SUBFOLDER, None], ids=["compat", "root"])
def test_a_teachers_tokenizer_reads_its_subfolder(release, subfolder):
    """The release's root holds another tokenizer, as Qwen4's root holds its remote one."""
    script = runpy.run_path(str(REPO_ROOT / "scripts/training/distillation/teacher_distill.py"))
    args = types.SimpleNamespace(
        teacher_model=str(release),
        teacher_model_revision=None,
        teacher_tokenizer_subfolder=subfolder,
    )
    tokenizer, config = script["_load_teacher_metadata"](
        args=args, model_config=types.SimpleNamespace(trust_remote_code=False)
    )
    compat_ids = list(range(2, 2 + len(COMPAT_WORDS)))
    assert config.model_type == "qwen4_moe"
    assert (tokenizer(" ".join(COMPAT_WORDS))["input_ids"] == compat_ids) is (subfolder is not None)


def _reference_copy(release: Path, tmp_path: Path) -> Path:
    """The release under another path, so self-distillation weights it as a separate reference."""
    return Path(shutil.copytree(release, tmp_path / "reference"))


@pytest.mark.parametrize("subfolder", [RELEASE_TOKENIZER_SUBFOLDER, None], ids=["compat", "root"])
def test_a_separate_references_tokenizer_reads_its_subfolder(release, tmp_path, subfolder):
    """The token-id check compares the student's compat tokenizer with the reference's: its root one differs."""
    script = runpy.run_path(str(REPO_ROOT / "scripts/training/distillation/self_distill.py"))
    args = types.SimpleNamespace(
        reference_kl_coef=0.5,
        reference_model_name_or_path=str(_reference_copy(release, tmp_path)),
        reference_tokenizer_subfolder=subfolder,
    )
    model_config = types.SimpleNamespace(
        model_name_or_path=str(release),
        model_revision=None,
        trust_remote_code=False,
        tokenizer_subfolder=RELEASE_TOKENIZER_SUBFOLDER,
    )
    if subfolder is None:
        with pytest.raises(ValueError, match="tokenizer and the policy's disagree"):
            script["_require_reference_token_ids"](args, model_config)
    else:
        script["_require_reference_token_ids"](args, model_config)


def test_a_reference_tokenizer_subfolder_needs_a_separate_reference():
    with pytest.raises(ValueError, match="reference_tokenizer_subfolder is set without reference_model_name_or_path"):
        SelfDistillScriptArguments(reference_tokenizer_subfolder=RELEASE_TOKENIZER_SUBFOLDER)
    assert SelfDistillScriptArguments(
        reference_model_name_or_path="org/reference", reference_tokenizer_subfolder=RELEASE_TOKENIZER_SUBFOLDER
    )


@pytest.mark.parametrize("subfolder", [RELEASE_TOKENIZER_SUBFOLDER, None], ids=["set", "unset"])
def test_a_reference_tokenizer_subfolder_on_the_students_own_checkpoint_is_refused(release, subfolder):
    """A reference naming the student's checkpoint is no separate anchor: the field would read nothing."""
    script = runpy.run_path(str(REPO_ROOT / "scripts/training/distillation/self_distill.py"))
    args = types.SimpleNamespace(
        reference_kl_coef=0.5, reference_model_name_or_path=str(release), reference_tokenizer_subfolder=subfolder
    )
    model_config = types.SimpleNamespace(
        model_name_or_path=str(release),
        model_revision=None,
        trust_remote_code=False,
        tokenizer_subfolder=RELEASE_TOKENIZER_SUBFOLDER,
    )
    if subfolder is None:
        script["_require_reference_token_ids"](args, model_config)
    else:
        with pytest.raises(ValueError, match="names the student's own checkpoint"):
            script["_require_reference_token_ids"](args, model_config)


def test_image_rows_into_a_frozen_qwen4_are_refused(monkeypatch):
    composite = qwen4_moe_tiny_config()
    with pytest.raises(ValueError, match="scores text rows only"):
        reject_qwen4_image_rows(composite)
    with pytest.raises(ValueError, match="scores text rows only"):
        reject_qwen4_image_rows(composite.text_config)
    reject_qwen4_image_rows(tiny_qwen4_exp_text_config())
    monkeypatch.setattr(releases, "COMPOSITE_TRAINING_REFUSAL", None)
    reject_qwen4_image_rows(composite)


def _distill_rows(field: str, *, images: bool) -> DatasetDict:
    rows = [{field: [*_question(i), _turn("assistant", str(s))]} for i, s in _PAIRS]
    if not images:
        return _splits(rows)
    rows = [{**row, "images": [digit_image(i % 10)]} for row, (i, _) in zip(rows, _PAIRS, strict=True)]
    return DatasetDict({name: split.cast_column("images", Sequence(Image())) for name, split in _splits(rows).items()})


def _flash_next_composite(release: Path, tmp_path: Path) -> Path:
    """A tiny Qwen3.8-Flash-Next composite, the other spelling of Qwen4's class set, with the release's compat
    tokenizer, so the token-id checks pass it as they pass the release."""
    directory = tmp_path / "flash_next"
    torch.manual_seed(0)
    tiny_family_model(TINY_MOE_VLM_FAMILIES["qwen4_exp"]).save_pretrained(directory)
    shutil.copytree(release / RELEASE_TOKENIZER_SUBFOLDER, directory / RELEASE_TOKENIZER_SUBFOLDER)
    return directory


def _failed_distill_run(release: Path, tmp_path: Path, method: str, *, images: bool, frozen: Path | None) -> str:
    """``method``'s run over the composite student (``text_only_model: false``), with ``frozen`` (a copy of the
    release by default) as its teacher or separate reference; the output of the run, which must fail."""
    if frozen is None:
        frozen = release if method == "teacher" else _reference_copy(release, tmp_path)
    if method == "teacher":
        script, field = "scripts/training/distillation/teacher_distill.py", "messages"
        fields = {"teacher_model": str(frozen), "teacher_tokenizer_subfolder": RELEASE_TOKENIZER_SUBFOLDER}
    else:
        script, field = "scripts/training/distillation/self_distill.py", "prompt"
        fields = {
            "reference_model_name_or_path": str(frozen),
            "reference_tokenizer_subfolder": RELEASE_TOKENIZER_SUBFOLDER,
            "reference_kl_coef": 0.5,
            "sdpg_beta_base": 0.0,
        }
    _distill_rows(field, images=images).save_to_disk(tmp_path / "rows")
    run = {
        **_RUN,
        "text_only_model": False,
        "model_name_or_path": str(release),
        "dataset": str(tmp_path / "rows"),
        "output_dir": str(tmp_path / "run"),
        "train_on_completions_only": False,
        **({"images_field": "images"} if images else {}),
        **_MAX_LENGTH,
        **fields,
    }
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(run))
    done = run_entry(config, script=script)
    assert done.returncode != 0, "premise: the composite student is refused for training"
    return done.stderr + done.stdout


@pytest.mark.parametrize("method", ["teacher", "self_distill_reference"])
def test_an_image_run_refuses_a_frozen_qwen4_before_any_weight(release, tmp_path, method):
    """The student is the composite, whose own load would refuse it later; the frozen model's refusal comes first."""
    output = _failed_distill_run(release, tmp_path, method, images=True, frozen=None)
    assert _IMAGE_ROWS_REFUSAL in output, output[-3000:]


@pytest.mark.parametrize("method", ["teacher", "self_distill_reference"])
def test_a_text_run_over_a_multimodal_student_passes_the_image_row_check(release, tmp_path, method):
    """The check reads the run's rows, not the student's class: text rows reach the student's own load."""
    output = _failed_distill_run(release, tmp_path, method, images=False, frozen=None)
    assert _IMAGE_ROWS_REFUSAL not in output and _COMPOSITE_POLICY_REFUSAL in output, output[-3000:]


@pytest.mark.parametrize("method", ["teacher", "self_distill_reference"])
def test_an_image_run_takes_a_flash_next_frozen_model_past_the_image_row_check(release, tmp_path, method):
    """The check reads the frozen model's class set: Flash-Next's spelling passes it, and the run stops in the student's
    own load, at the processor the tiny release does not ship."""
    output = _failed_distill_run(
        release, tmp_path, method, images=True, frozen=_flash_next_composite(release, tmp_path)
    )
    assert _IMAGE_ROWS_REFUSAL not in output and _STUDENT_LOAD_FRAME in output, output[-3000:]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
