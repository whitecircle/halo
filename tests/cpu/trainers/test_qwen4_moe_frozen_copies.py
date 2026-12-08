#!/usr/bin/env python
"""A frozen Qwen4 model on its tiny release (``tests/common/qwen4_moe_release.json``): the composite a reference or
teacher loads scores text rows bit for bit as the text-tower policy does, so each entry script holding one logs a
first-step reward, divergence or KL term of exactly 0; a teacher or separate reference reads its tokenizer from its
own subfolder; an image run refuses a Qwen4 one before any weight loads, while text rows and Flash-Next pass."""

import runpy
import shlex
import shutil
import types
from pathlib import Path

import pytest
import torch
import yaml
from transformers import Qwen4MoeForCausalLM, Qwen4MoeForConditionalGeneration

from halo.configs.distillation import SelfDistillScriptArguments
from halo.configs.script_arguments import ModelArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.frozen_models import (
    estimate_reference_bytes,
    load_frozen_auxiliary_model,
    load_reference_model_for_on_policy_grpo,
)
from halo.models.families.qwen4_exp import releases
from halo.models.families.qwen4_exp.ngram_table import HostNGramTable
from halo.models.families.qwen4_exp.releases import reject_qwen4_image_rows
from halo.models.upstream.qwen4_processor import RELEASE_TOKENIZER_SUBFOLDER
from tests.common.datasets import digit_image
from tests.common.entry_scripts import logged_steps, method_scripts
from tests.common.mtp_heads import run_entry
from tests.common.qwen4_exp import build_tiny_qwen4_exp_checkpoint, ngram_table, tiny_qwen4_exp_text_config
from tests.common.qwen4_moe import (
    COMPAT_WORDS,
    FROZEN_COPY_ROWS,
    FROZEN_COPY_RUN_FIELDS,
    FROZEN_COPY_RUNS,
    build_tiny_qwen4_release,
    frozen_copy_logit_mismatches,
    frozen_copy_rows,
    load_tiny_release_policy,
    qwen4_moe_tiny_config,
    release_row,
    write_frozen_copy_config,
)
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.gpu.manifest import MANIFEST

# Two steps saving the second. The reference runs the model's own MoE forward; so does the policy here, so the two
# score the same sums.
_CPU_FIELDS = {"max_steps": 2, "save_steps": 2, "bf16": False, "use_cpu": True, "use_grouped_gemm": False}
# reject_qwen4_image_rows's refusal, the composite policy's (reject_qwen4_composite_training), and a traceback frame of
# the student's load, which every check on the frozen model precedes.
_IMAGE_ROWS_REFUSAL = "scores text rows only"
_COMPOSITE_POLICY_REFUSAL = "loads for training only through its text tower"
_STUDENT_LOAD_FRAME = "in load_policy_model"


@pytest.fixture(scope="module")
def release(tmp_path_factory) -> Path:
    return build_tiny_qwen4_release(tmp_path_factory.mktemp("qwen4_release"))


def _entry(config: Path, method: str):
    return run_entry(config, script=str(method_scripts()[method].relative_to(REPO_ROOT)))


def _logged_steps(config: Path, method: str) -> list[dict]:
    """``method``'s entry script on ``config``; the logged steps of its second checkpoint."""
    done = _entry(config, method)
    assert done.returncode == 0, (done.stderr + done.stdout)[-4000:]
    return logged_steps(config.parent / "run" / "checkpoint-2")


def _composite_policy(release: Path, dtype: torch.dtype):
    return load_tiny_release_policy(release, dtype)[0].eval()


def _frozen(path: Path, dtype: torch.dtype):
    return load_frozen_auxiliary_model(
        str(path),
        dtype=dtype,
        trust_remote_code=False,
        attn_implementation="sdpa",
        download_tag=None,
    )


def _reference_copy(release: Path, tmp_path: Path) -> Path:
    """The release under another path, so self-distillation weights it as a separate reference."""
    return Path(shutil.copytree(release, tmp_path / "reference"))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_a_frozen_copy_loads_the_composite_and_scores_text_rows_as_the_text_tower_policy(release, dtype):
    """``tests/gpu/models/test_qwen4_frozen_copy_logits.py`` runs the same comparison on a GPU's kernels."""
    policy, frozen = _composite_policy(release, dtype), _frozen(release, dtype)
    assert type(policy) is Qwen4MoeForCausalLM and type(frozen) is Qwen4MoeForConditionalGeneration
    assert frozen_copy_logit_mismatches(policy, frozen) == [], "the frozen composite scores another distribution"
    with torch.no_grad():
        frozen.lm_head.weight.mul_(1.0625)
    assert frozen_copy_logit_mismatches(policy, frozen) == list(FROZEN_COPY_ROWS), "premise: a scaled head differs"


def test_the_frozen_copy_reads_the_policys_table_files(release):
    """One page-cache copy per node serves both: each attaches zero-copy views of the same files."""
    policy, frozen = (
        _composite_policy(release, torch.float32),
        _frozen(release, torch.float32),
    )
    tables = (
        ngram_table(policy),
        next(m for m in frozen.modules() if type(m) is type(ngram_table(policy))),
    )
    assert tables[0].files.directory == tables[1].files.directory == str(release)
    assert tables[0].files.files == tables[1].files.files
    assert all(torch.equal(a, b) for a, b in zip(tables[0].parts, tables[1].parts, strict=True))


def test_a_composite_policy_stays_refused(release):
    with pytest.raises(ValueError, match=_COMPOSITE_POLICY_REFUSAL):
        load_tiny_release_policy(release, torch.float32, text_only_model=False)


@pytest.mark.parametrize("checkpoint", ["qwen4_release", "qwen4_moe_text", "qwen4_exp_text", "qwen4_exp"])
def test_the_reference_estimate_counts_what_the_load_holds(release, tmp_path, checkpoint):
    """The n-gram table stays in host memory, so the device estimate leaves it out, on either spelling, Flash-Next's
    composite included."""
    if checkpoint == "qwen4_release":
        path = release
    else:
        path = tmp_path / checkpoint
        family = TINY_MOE_FAMILIES.get(checkpoint) or TINY_MOE_VLM_FAMILIES[checkpoint]
        build_tiny_qwen4_exp_checkpoint(str(path), family=family)
    frozen = _frozen(path, torch.bfloat16)
    held = sum(p.numel() * p.element_size() for p in frozen.parameters())
    tables = [module for module in frozen.modules() if isinstance(module, HostNGramTable)]
    model_config = ModelArguments(model_name_or_path=str(path), trust_remote_code=False)
    estimate = estimate_reference_bytes(model_config, types.SimpleNamespace(bf16=True, fp16=False))
    assert tables and all(table.is_attached for table in tables), "premise: the checkpoint holds a table"
    assert estimate == held


def _token_setup_args():
    return types.SimpleNamespace(
        eos_token=None,
        bos_token=None,
        pad_token=None,
        chat_template=None,
        force_chat_template=False,
        added_special_tokens=None,
        tokenizer_backend="hf",
        reasoning_effort_field=None,
    )


def test_an_on_policy_kl_reference_loads(release):
    """Environment GRPO's ``beta > 0`` reference, sized and loaded as online GRPO's would be."""
    policy, tokenizer = load_tiny_release_policy(release, torch.float32)
    reference = load_reference_model_for_on_policy_grpo(
        _token_setup_args(),
        ModelArguments(
            model_name_or_path=str(release),
            trust_remote_code=False,
            tokenizer_subfolder=RELEASE_TOKENIZER_SUBFOLDER,
        ),
        types.SimpleNamespace(beta=0.04, bf16=False, fp16=False),
        ParallelismConfig(),
        tokenizer,
        peft_config=None,
        reset_sinks=True,
        attn_default="sdpa",
    )
    assert type(reference) is Qwen4MoeForConditionalGeneration
    row = release_row("right_padded")
    with torch.no_grad():
        assert torch.equal(reference(**row).logits, policy.eval()(**row).logits)


def test_offline_grpos_live_base_loads(release):
    """Native expert LoRA alone keeps its unadapted base live; the script's own load, which no CPU run reaches."""
    load_kl_reference = runpy.run_path(str(REPO_ROOT / "scripts/training/grpo/offline.py"))["_load_kl_reference"]
    policy, tokenizer = load_tiny_release_policy(release, torch.float32)
    expert_lora = types.SimpleNamespace(expert_lora=object(), is_pp_mode=False, is_cp_mode=False)
    reference = load_kl_reference(
        types.SimpleNamespace(**vars(_token_setup_args()), reset_sinks=True),
        types.SimpleNamespace(parallelism_config=expert_lora),
        types.SimpleNamespace(kl_beta=0.1, bf16=False, fp16=False),
        ModelArguments(model_name_or_path=str(release), trust_remote_code=False),
        policy=policy,
        tokenizer=tokenizer,
        peft_config=None,
        attn_default="sdpa",
        is_vlm=False,
    )
    assert type(reference) is Qwen4MoeForConditionalGeneration
    row = release_row("left_padded")
    with torch.no_grad():
        assert torch.equal(reference(**row).logits, policy.eval()(**row).logits)


@pytest.mark.parametrize("name", sorted(FROZEN_COPY_RUNS))
def test_each_method_steps_from_a_reference_scoring_what_the_policy_scores(release, tmp_path, name):
    run = FROZEN_COPY_RUNS[name]
    logged = _logged_steps(write_frozen_copy_config(run, release, tmp_path, **_CPU_FIELDS), run.method)
    first = logged[0]
    missing = [metric for metric in run.zero_metrics if metric not in first]
    assert not missing, f"the first step logged no {missing}: {sorted(first)}"
    assert all(first[metric] == 0.0 for metric in run.zero_metrics), {m: first[m] for m in run.zero_metrics}
    assert logged[-1]["step"] == 2


def test_the_gpu_rows_launch_every_run():
    """``tests/gpu/trainers/other/test_qwen4_frozen_copies.py`` launches each run of the table once."""
    launched = [shlex.split(args) for args, _ in MANIFEST["trainers/other/test_qwen4_frozen_copies.py"].launches()]
    assert sorted(args[args.index("--run") + 1] for args in launched) == sorted(FROZEN_COPY_RUNS)


def test_a_separate_release_reference_steps_from_what_the_policy_scores(release, tmp_path):
    """The release as a separate anchor beside a policy at another path: its token-id check reads tokenizer-compat."""
    run = FROZEN_COPY_RUNS["self_distill_reference"]
    config = write_frozen_copy_config(
        run,
        release,
        tmp_path,
        reference_model_name_or_path=str(_reference_copy(release, tmp_path)),
        reference_tokenizer_subfolder=RELEASE_TOKENIZER_SUBFOLDER,
        **_CPU_FIELDS,
    )
    logged = _logged_steps(config, run.method)
    assert logged[0]["reference_kl"] == 0.0
    assert logged[-1]["step"] == 2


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
    with pytest.raises(ValueError, match=_IMAGE_ROWS_REFUSAL):
        reject_qwen4_image_rows(composite)
    with pytest.raises(ValueError, match=_IMAGE_ROWS_REFUSAL):
        reject_qwen4_image_rows(composite.text_config)
    reject_qwen4_image_rows(tiny_qwen4_exp_text_config())
    monkeypatch.setattr(releases, "COMPOSITE_TRAINING_REFUSAL", None)
    reject_qwen4_image_rows(composite)


def _flash_next_composite(release: Path, tmp_path: Path) -> Path:
    """A tiny Qwen3.8-Flash-Next composite, the other spelling of Qwen4's class set, with the release's compat
    tokenizer, so the token-id checks pass it as they pass the release."""
    directory = tmp_path / "flash_next"
    torch.manual_seed(0)
    tiny_family_model(TINY_MOE_VLM_FAMILIES["qwen4_exp"]).save_pretrained(directory)
    shutil.copytree(release / RELEASE_TOKENIZER_SUBFOLDER, directory / RELEASE_TOKENIZER_SUBFOLDER)
    return directory


def _failed_distill_run(release: Path, tmp_path: Path, name: str, *, images: bool, frozen: Path | None) -> str:
    """``name``'s run over the composite student (``text_only_model: false``), with ``frozen`` (the release by default)
    as its teacher or separate reference; the output of the run, which must fail."""
    run = FROZEN_COPY_RUNS[name]
    if name == "self_distill_reference":
        separate = {
            "reference_model_name_or_path": str(frozen or _reference_copy(release, tmp_path)),
            "reference_tokenizer_subfolder": RELEASE_TOKENIZER_SUBFOLDER,
        }
    else:
        separate = {"teacher_model": str(frozen)} if frozen is not None else {}
    frozen_copy_rows(run.rows, images=(lambda i: [digit_image(i % 10)]) if images else None).save_to_disk(
        tmp_path / "rows"
    )
    config = {
        **FROZEN_COPY_RUN_FIELDS,
        **_CPU_FIELDS,
        **run.fields,
        **dict.fromkeys(run.release_fields, str(release)),
        **separate,
        "text_only_model": False,
        "dataset": str(tmp_path / "rows"),
        "output_dir": str(tmp_path / "run"),
        **({"images_field": "images"} if images else {}),
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    done = _entry(tmp_path / "config.yaml", run.method)
    assert done.returncode != 0, "premise: the composite student is refused for training"
    return done.stderr + done.stdout


_FROZEN_MODEL_RUNS = ["qwen4_teacher_qwen4_student", "self_distill_reference"]


@pytest.mark.parametrize("name", _FROZEN_MODEL_RUNS)
def test_an_image_run_refuses_a_frozen_qwen4_before_any_weight(release, tmp_path, name):
    """The student is the composite, whose own load would refuse it later; the frozen model's refusal comes first."""
    output = _failed_distill_run(release, tmp_path, name, images=True, frozen=None)
    assert _IMAGE_ROWS_REFUSAL in output, output[-3000:]


@pytest.mark.parametrize("name", _FROZEN_MODEL_RUNS)
def test_a_text_run_over_a_multimodal_student_passes_the_image_row_check(release, tmp_path, name):
    """The check reads the run's rows, not the student's class: text rows reach the student's own load."""
    output = _failed_distill_run(release, tmp_path, name, images=False, frozen=None)
    assert _IMAGE_ROWS_REFUSAL not in output and _COMPOSITE_POLICY_REFUSAL in output, output[-3000:]


@pytest.mark.parametrize("name", _FROZEN_MODEL_RUNS)
def test_an_image_run_takes_a_flash_next_frozen_model_past_the_image_row_check(release, tmp_path, name):
    """The check reads the frozen model's class set: Flash-Next's spelling passes it, and the run stops in the student's
    own load, at the processor the tiny release does not ship."""
    output = _failed_distill_run(release, tmp_path, name, images=True, frozen=_flash_next_composite(release, tmp_path))
    assert _IMAGE_ROWS_REFUSAL not in output and _STUDENT_LOAD_FRAME in output, output[-3000:]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
