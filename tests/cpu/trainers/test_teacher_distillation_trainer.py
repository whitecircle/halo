#!/usr/bin/env python
"""``DistributedTeacherDistillationTrainer``'s objective, teacher gate and PEFT wiring, on stub models.
Each stub scores tokens through its own table, so a dropped term or unshifted labels miss the independent oracle."""

import contextlib
import copy
import dataclasses
import functools
import inspect
import json
import sys
import types
from contextlib import contextmanager
from unittest import mock

import pytest
import torch
from peft import LoraConfig
from tokenizers import Tokenizer, decoders, models, normalizers
from torch import nn
from torch.nn.functional import cross_entropy, log_softmax, softmax
from transformers import PreTrainedTokenizerFast, Trainer

import halo.kernels.logprobs as logprob_kernels
import halo.trainers.distillation.teacher_distillation as teacher_distillation
import scripts.training.distillation.teacher_distill as teacher_distill_script
from halo.callbacks.teacher_targets_checkpoint import TeacherTargetsCheckpointCallback
from halo.configs.distillation import TeacherDistillationConfig
from halo.data.collators.teacher_targets import TeacherTargetsCollator
from halo.data.collators.teacher_tokens import TeacherTokensCollator
from halo.data.token_alignment import build_vocabulary_map
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.model_setup import PolicyLoad
from halo.entrypoints.script import ScriptContext
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.attention.gpt_oss_sinks import SinksPolicy, apply_sinks_policy
from halo.trainers.distillation.divergences import (
    forward_kl_loss,
    generalized_jsd_loss,
    place_frozen_scorer,
    teacher_topk_loss,
)
from halo.trainers.distillation.teacher_distillation import DistributedTeacherDistillationTrainer
from halo.trainers.distillation.teacher_targets import (
    TEACHER_TARGETS_FORMAT,
    TEACHER_TARGETS_VERSION,
    token_ids_digest,
    write_teacher_targets_manifest,
)
from halo.trainers.distillation.uld import hybrid_uld_terms, uld_terms
from tests.common.gloo import run_gloo_ranks
from tests.common.models import GLM4_FLASH, QWEN3_0_6B
from tests.common.tiny_models import TINY_MOE_FAMILIES, byte_fallback_tokenizer, tiny_family_model
from tests.common.tokenizers import load_cached_tokenizer

VOCAB = 11
TEMPERATURE = 2.0
ALPHA = 0.3
INPUT_IDS = torch.tensor([[1, 4, 2, 7, 3, 9], [5, 5, 8, 0, 6, 2]])
# Ragged supervision (4 and 2 shifted targets), so a per-row and a global token mean differ.
LABELS = torch.tensor(
    [
        [LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX, 2, 7, 3, 9],
        [LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX, 0, 6, LABEL_IGNORE_INDEX],
    ]
)


class _TokenTableModel(nn.Module):
    """Logits from a fixed random per-token table: each model scores a sequence its own way."""

    def __init__(self, seed: int, rows: int = VOCAB):
        super().__init__()
        self.table = nn.Parameter(torch.randn(VOCAB, rows, generator=torch.Generator().manual_seed(seed)))
        self.config = types.SimpleNamespace(get_text_config=lambda: types.SimpleNamespace(vocab_size=rows))
        self.device = torch.device("cpu")
        self.generation_config = None

    def forward(self, input_ids, attention_mask=None, use_cache=None):
        self.last_logits = self.table[input_ids]
        return types.SimpleNamespace(logits=self.last_logits)


class _Tokenizer:
    def __init__(self, vocab: dict[str, int]):
        self.vocab = vocab

    def get_vocab(self) -> dict[str, int]:
        return dict(self.vocab)

    def __len__(self) -> int:
        return len(self.vocab)


TOKENS = {f"t{i}": i for i in range(VOCAB)}
_LOSS_KNOBS = (
    "distill_loss",
    "apply_hard_labels",
    "distill_jsd_beta",
    "distill_uld_matched_weight",
    "distill_topk",
    "use_chunked_distillation_loss",
)


def _args(**overrides) -> types.SimpleNamespace:
    """The ``TeacherDistillationConfig`` loss knobs the constructor reads, at their defaults unless overridden."""
    defaults = {f.name: f.default for f in dataclasses.fields(TeacherDistillationConfig) if f.name in _LOSS_KNOBS}
    return types.SimpleNamespace(**{**defaults, "remove_unused_columns": True, **overrides})


def _trainer(distill_loss="kl_divergence", *, apply_hard_labels=False, alpha=ALPHA, peft_casted=False):
    """The real ``compute_loss`` on a bare trainer; returns ``(trainer, stored_metrics)``."""
    trainer = object.__new__(DistributedTeacherDistillationTrainer)
    trainer.model = _TokenTableModel(seed=0)
    trainer.teacher_model = _TokenTableModel(seed=1)
    trainer.args = types.SimpleNamespace(
        distill_loss=distill_loss,
        distill_alpha=alpha,
        distill_temperature=TEMPERATURE,
        apply_hard_labels=apply_hard_labels,
        use_chunked_distillation_loss=False,
    )
    trainer.distillation_loss_fn = teacher_distillation.require_distill_loss(
        _args(distill_loss=distill_loss, apply_hard_labels=apply_hard_labels)
    )
    trainer._vocab_width = None
    trainer._peft_has_been_casted_to_bf16 = peft_casted
    trainer.accelerator = types.SimpleNamespace(device=torch.device("cpu"))
    trainer._warned_empty_labels = True
    stored = {}

    def _store(metrics, train_eval, rows=1):
        stored.update(metrics, rows=rows)

    trainer.store_metrics = _store
    return trainer, stored


def _loss(trainer, input_ids: torch.Tensor = INPUT_IDS, labels: torch.Tensor = LABELS):
    inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "labels": labels}
    return trainer.compute_loss(trainer.model, inputs)


def _oracle(trainer, *, gate: bool = False, slim: bool = False):
    """``(loss, distill, clm)`` spelled from torch primitives, independently of the trainer's helpers."""
    student = trainer.model.table.detach()[INPUT_IDS][:, :-1]
    teacher = trainer.teacher_model.table.detach()[INPUT_IDS][:, :-1]
    target = LABELS[:, 1:]
    kept = target != LABEL_IGNORE_INDEX
    q = softmax(teacher / TEMPERATURE, dim=-1)
    per_token = (q * (q.log() - log_softmax(student / TEMPERATURE, dim=-1))).sum(-1) * TEMPERATURE**2
    gold = target.clamp_min(0).unsqueeze(-1)
    student_gold = softmax(student, dim=-1).gather(-1, gold).squeeze(-1)
    teacher_gold = softmax(teacher, dim=-1).gather(-1, gold).squeeze(-1)
    if gate:
        per_token = per_token * (1 - student_gold) * teacher_gold
    if slim:
        per_token = per_token * (1 - torch.exp(-teacher_gold / student_gold))
    distill = per_token[kept].mean()
    clm = cross_entropy(student[kept], target[kept])
    return ALPHA * distill + (1 - ALPHA) * clm, distill, clm


def _rows_config(rows: int) -> types.SimpleNamespace:
    return types.SimpleNamespace(get_text_config=lambda: types.SimpleNamespace(vocab_size=rows))


def _construct(
    args,
    *,
    peft_config=None,
    teacher_model=None,
    compared_width=None,
    student_rows=VOCAB,
    tokenizer=None,
    teacher_tokenizer=None,
):
    student = nn.Linear(2, 2)
    student.config = _rows_config(student_rows)

    def init_config(self, kwargs, **explicit):
        self.parallelism_config = explicit["parallelism_config"]
        return {**kwargs, "model": explicit["model"]}

    with (
        mock.patch.object(teacher_distillation, "resolve_trainer_model", lambda model, *a, **k: model),
        mock.patch.object(DistributedTeacherDistillationTrainer, "_init_distributed_config", init_config),
        mock.patch.object(Trainer, "__init__", lambda self, model, **kwargs: vars(self).update(kwargs, model=model)),
        mock.patch.object(nn.Linear, "add_model_tags", create=True),
        mock.patch.object(DistributedTeacherDistillationTrainer, "_configure_distributed_modes"),
        mock.patch.object(
            teacher_distillation, "place_frozen_scorer", return_value=(compared_width, torch.device("cpu"))
        ),
        mock.patch.object(teacher_distillation, "place_and_freeze", return_value=torch.device("cpu")),
    ):
        return DistributedTeacherDistillationTrainer(
            student_model=student,
            teacher_model=teacher_model if teacher_model is not None else nn.Linear(2, 2),
            teacher_tokenizer=teacher_tokenizer or _Tokenizer(TOKENS),
            args=args,
            processing_class=tokenizer or _Tokenizer(TOKENS),
            peft_config=peft_config,
            parallelism_config=ParallelismConfig(),
        )


def test_the_loss_is_the_alpha_mix_of_two_pooled_token_means():
    trainer, stored = _trainer()
    expected, distill, clm = _oracle(trainer)
    torch.testing.assert_close(_loss(trainer), expected)
    torch.testing.assert_close(stored["distillation_loss"], distill)
    torch.testing.assert_close(stored["sft_loss"], clm)
    assert stored["rows"] == 1, "a train micro-batch weighs 1, whatever its row count"


def test_an_eval_split_s_padding_rows_leave_the_loss_and_its_metrics():
    """Row 2 pads the eval split's final round, a repeat of row 0."""
    trainer, stored = _trainer()
    trainer.model.eval()
    trainer.eval_split_rows = lambda num_rows: 2
    expected, distill, clm = _oracle(trainer)

    torch.testing.assert_close(
        _loss(trainer, torch.cat([INPUT_IDS, INPUT_IDS[:1]]), torch.cat([LABELS, LABELS[:1]])), expected
    )
    torch.testing.assert_close(stored["distillation_loss"], distill)
    torch.testing.assert_close(stored["sft_loss"], clm)
    assert stored["rows"] == 2


def test_the_clm_term_is_logged_but_not_trained_at_alpha_one():
    trainer, stored = _trainer(alpha=1.0)
    _, distill, clm = _oracle(trainer)
    torch.testing.assert_close(_loss(trainer), distill)
    torch.testing.assert_close(stored["sft_loss"], clm)


def test_the_hard_label_gate_weights_the_divergence():
    trainer, stored = _trainer(apply_hard_labels=True)
    expected, _, _ = _oracle(trainer, gate=True)
    torch.testing.assert_close(_loss(trainer), expected)
    assert "distillation_coef" in stored


def test_slim_takes_its_own_gold_token_weight():
    trainer, stored = _trainer("slim")
    expected, _, _ = _oracle(trainer, slim=True)
    torch.testing.assert_close(_loss(trainer), expected)
    assert "distillation_coef" not in stored


@pytest.mark.parametrize(
    ("distill_loss", "apply_hard_labels"),
    [("kl_divergence", True), ("slim", False), ("jensen_shannon", False), ("cosine_similarity", False)],
)
def test_backward_holds_no_fp32_vocab_plane_beyond_the_two_logits(monkeypatch, distill_loss, apply_hard_labels):
    """Every term scores token chunks under a checkpoint, so autograd keeps no fp32 ``[tokens, V]`` plane itself."""
    monkeypatch.setattr(logprob_kernels, "LOGIT_CHUNK_ELEMENTS", 2 * VOCAB)
    trainer, _ = _trainer(distill_loss, apply_hard_labels=apply_hard_labels)
    saved = []

    def record(tensor):
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        _loss(trainer)
    owned = {model.last_logits.untyped_storage().data_ptr() for model in (trainer.model, trainer.teacher_model)}
    planes = [
        tuple(t.shape)
        for t in saved
        if t.dtype == torch.float32 and t.dim() and t.size(-1) == VOCAB and t.untyped_storage().data_ptr() not in owned
    ]
    assert not planes, f"fp32 vocab-wide tensors held for backward: {planes}"


def test_the_hard_label_gate_is_refused_beside_a_loss_that_weights_gold_tokens_itself():
    """slim applies its own gold-token weight, so the gate on top would count it twice."""
    with pytest.raises(ValueError, match="apply_hard_labels cannot combine with distill_loss='slim'"):
        _construct(_args(distill_loss="slim", apply_hard_labels=True))


def test_the_trainer_scores_jensen_shannon_at_the_configured_beta():
    student, teacher = torch.randn(2, 2, 3, VOCAB, generator=torch.Generator().manual_seed(2))
    trainer = _construct(_args(distill_loss="jensen_shannon", distill_jsd_beta=0.3))
    assert torch.equal(
        trainer.distillation_loss_fn(student, teacher, TEMPERATURE),
        generalized_jsd_loss(student, teacher, TEMPERATURE, jsd_beta=0.3),
    )


def test_the_trainer_scores_the_configured_teacher_topk():
    student, teacher = torch.randn(2, 2, 3, VOCAB, generator=torch.Generator().manual_seed(3))
    trainer = _construct(_args(distill_topk=3))
    assert torch.equal(
        trainer.distillation_loss_fn(student, teacher, TEMPERATURE),
        teacher_topk_loss(student, teacher, TEMPERATURE, loss_fn=forward_kl_loss, topk=3),
    )


@pytest.mark.parametrize("topk", [VOCAB, VOCAB + 1])
def test_a_directly_built_trainer_refuses_a_topk_covering_the_vocabulary(topk):
    """``null`` is the full-vocab loss, and a k past the vocabulary would fail in ``torch.topk`` mid-step."""
    with pytest.raises(ValueError, match=f"covers the whole compared vocabulary \\({VOCAB} tokens\\)"):
        _construct(_args(distill_topk=topk))
    assert _construct(_args(distill_topk=VOCAB - 1)).distillation_loss_fn.keywords["topk"] == VOCAB - 1


def test_the_topk_bound_is_the_compared_width_not_the_padded_rows():
    """Padded embedding rows are sliced to the tokenizer's ids, so k is bounded by those."""
    with pytest.raises(ValueError, match=f"\\({VOCAB} tokens\\)"):
        _construct(_args(distill_topk=VOCAB), compared_width=VOCAB, student_rows=VOCAB + 5)


def test_a_casted_peft_student_forwards_under_bf16_autocast():
    """``build_peft_model`` leaves a QLoRA student's adapters bf16 over fp32 activations; every sibling trainer feeds
    its cast flag to the autocast."""
    seen = []

    @contextmanager
    def recording(casted, device):
        seen.append(casted)
        yield

    trainer, _ = _trainer(peft_casted=True)
    with mock.patch.object(teacher_distillation, "peft_bf16_autocast", recording):
        _loss(trainer)
    assert seen == [True]


def test_the_trainer_wraps_peft_through_prepare_policy_model_and_keeps_its_cast_flag():
    """The wrap lives in the trainer, as in every sibling, so the cast flag reaches compute_loss; the student keeps its
    dropout, since the config has no switch for it."""
    peft_config, wrapped = LoraConfig(), nn.Linear(2, 2)
    with mock.patch.object(teacher_distillation, "prepare_policy_model", return_value=(wrapped, True)) as prepare:
        trainer = _construct(_args(), peft_config=peft_config)
    assert prepare.call_args.args[1] is peft_config
    assert prepare.call_args.kwargs["disable_dropout"] is False
    assert trainer.model is wrapped
    assert trainer._peft_has_been_casted_to_bf16 is True


@pytest.mark.parametrize("policy", [SinksPolicy.NEUTRALIZED, SinksPolicy.LIVE, None], ids=str)
def test_a_teacher_loaded_with_neutralized_sinks_is_refused(policy):
    """A frozen teacher never trains back from neutralized sinks. One loaded under a live policy, or by a loader that
    stamps none, constructs."""
    torch.manual_seed(0)
    teacher = tiny_family_model(TINY_MOE_FAMILIES["gpt_oss"])
    if policy is not None:
        apply_sinks_policy(teacher, teacher.config, policy=policy)
    args = _args()
    if policy is SinksPolicy.NEUTRALIZED:
        with pytest.raises(ValueError, match="loaded with its attention sinks neutralized"):
            _construct(args, teacher_model=teacher)
    else:
        assert _construct(args, teacher_model=teacher).teacher_model is teacher


def test_the_teacher_tokenizer_is_keyword_only_so_positional_callers_keep_their_slots():
    parameter = inspect.signature(DistributedTeacherDistillationTrainer.__init__).parameters["teacher_tokenizer"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert list(inspect.signature(DistributedTeacherDistillationTrainer.__init__).parameters)[1:4] == [
        "student_model",
        "teacher_model",
        "args",
    ]


def _setup(student_rows, teacher_rows, teacher_tokens=TOKENS):
    """The teacher gate the trainer's ctor runs (``place_frozen_scorer``), on stub models."""
    teacher = _TokenTableModel(seed=1, rows=teacher_rows)
    width, _ = place_frozen_scorer(
        teacher, _TokenTableModel(seed=0, rows=student_rows), _Tokenizer(TOKENS), _Tokenizer(teacher_tokens)
    )
    return types.SimpleNamespace(teacher_model=teacher, _vocab_width=width)


def test_a_teacher_of_another_tokenizer_is_refused_even_at_an_equal_vocab_size():
    swapped = {**TOKENS, "t1": 2, "t2": 1}
    with pytest.raises(ValueError, match=r"disagree on 4 \(token, id\) pair"):
        _setup(VOCAB, VOCAB, swapped)


def test_a_teacher_missing_logit_rows_for_tokenizer_ids_is_refused():
    with pytest.raises(ValueError, match="fewer logit rows than the tokenizer"):
        _setup(VOCAB, VOCAB - 1)


def test_embedding_padding_alone_is_compared_over_the_tokenizer_ids():
    trainer = _setup(VOCAB, VOCAB + 5)
    assert trainer._vocab_width == VOCAB
    assert _setup(VOCAB, VOCAB)._vocab_width is None

    padded, _ = _trainer()
    padded.teacher_model = trainer.teacher_model
    padded._vocab_width = VOCAB
    reference, _ = _trainer()
    reference.teacher_model.table = nn.Parameter(trainer.teacher_model.table.detach()[:, :VOCAB])
    torch.testing.assert_close(_loss(padded), _loss(reference))
    assert not trainer.teacher_model.table.requires_grad, "the teacher must come out frozen"


_CACHED_LABEL_ARGS = {"train_on_completions_only": False, "assistant_message_template": None}


def _read_cache_generation(rank, root):
    with contextlib.chdir(root / str(rank)):
        targets = teacher_distill_script._load_cached_teacher_targets(
            types.SimpleNamespace(teacher_targets=".", **_CACHED_LABEL_ARGS),
            _args(distill_temperature=TEMPERATURE),
            None,
            dataset_presharded=False,
        )
    assert targets.num_samples == 5


def test_training_ranks_pin_one_teacher_cache_manifest(tmp_path):
    # Give each rank the manifest it would see on opposite sides of an overwrite.
    for rank, num_samples in enumerate((5, 20)):
        directory = tmp_path / str(rank)
        directory.mkdir()
        write_teacher_targets_manifest(
            str(directory),
            {
                "format": TEACHER_TARGETS_FORMAT,
                "version": TEACHER_TARGETS_VERSION,
                "temperature": TEMPERATURE,
                "num_samples": num_samples,
                "label_settings": _CACHED_LABEL_ARGS,
            },
        )
    run_gloo_ranks(_read_cache_generation, 2, tmp_path)


class _TeacherWeightsLoaded(Exception):
    """Raised by the stubbed teacher weight load: the script got past every check before it."""


def _run_teacher_script(
    tmp_path,
    teacher_tokens,
    extra_yaml="",
    *,
    tokenizer=None,
    teacher_tokenizer=None,
    rows=VOCAB,
    source_yaml="teacher_model: stub/teacher\n",
    **extra_stubs,
):
    """Drive the script's ``main()`` with every load stubbed, the teacher's tokenizer and config included."""
    student = _TokenTableModel(seed=0, rows=rows)
    tokenizer = tokenizer or _Tokenizer(TOKENS)
    teacher_tokenizer = teacher_tokenizer or _Tokenizer(teacher_tokens)
    stubs = {
        "init_training_script": lambda *a, **k: ScriptContext(
            parallelism_config=ParallelismConfig(),
            local_rank=0,
            resume_checkpoint=None,
            model_source="stub/student",
            trainer_cls=DistributedTeacherDistillationTrainer,
        ),
        "load_script_datasets": lambda *a, **k: (None, False),
        "resolve_vlm_run": lambda *a, **k: False,
        "load_policy_model": lambda *a, **k: PolicyLoad(student, tokenizer, tokenizer, False),
        "apply_max_length": lambda config, args, model, tokenizer: tokenizer,
        "install_resolved_tokenizer": lambda processing_class, tokenizer: tokenizer,
        "apply_text_path_padding_side": lambda *a, **k: None,
        "configure_adapter_training": lambda *a, **k: None,
        "load_teacher_metadata": lambda **k: (teacher_tokenizer, student.config),
        "load_distill_teacher": mock.Mock(side_effect=_TeacherWeightsLoaded),
        **extra_stubs,
    }
    config = tmp_path / "config.yaml"
    config.write_text(
        f"model_name_or_path: stub/student\n{source_yaml}dataset:\n- dummy/dataset\n"
        f"output_dir: {tmp_path / 'out'}\nbf16: false\nuse_cpu: true\n{extra_yaml}"
    )
    with (
        mock.patch("halo.entrypoints.script.install_log_tee"),
        mock.patch.object(sys, "argv", ["prog", str(config)]),
        contextlib.ExitStack() as stack,
    ):
        for name, stub in stubs.items():
            stack.enter_context(mock.patch.object(teacher_distill_script, name, stub))
        teacher_distill_script.main()


def test_the_script_refuses_a_teacher_tokenizer_before_any_teacher_weight_loads(tmp_path):
    """A wrong-family teacher must not be downloaded and loaded on every rank before it is refused."""
    with pytest.raises(ValueError, match="has another vocabulary. Set distill_loss: uld or uld_hybrid"):
        _run_teacher_script(tmp_path, {**TOKENS, "t1": 2, "t2": 1})
    with pytest.raises(_TeacherWeightsLoaded):
        _run_teacher_script(tmp_path, TOKENS)


def test_the_script_refuses_a_topk_covering_the_vocabulary_before_any_teacher_weight_loads(tmp_path):
    with pytest.raises(ValueError, match="covers the whole compared vocabulary"):
        _run_teacher_script(tmp_path, TOKENS, f"distill_topk: {VOCAB}\n")
    with pytest.raises(_TeacherWeightsLoaded):
        _run_teacher_script(tmp_path, TOKENS, f"distill_topk: {VOCAB - 1}\n")


class _TrainerBuilt(Exception):
    """Raised by the stubbed trainer class once it records the keyword arguments the script built it with."""


def _live_collator(rows):
    return rows


def _build_trainer(built: dict, **kwargs):
    built.update(kwargs)
    raise _TrainerBuilt


class _StudentLoaded(Exception):
    """Raised by the stubbed student load: the script got past every check before it."""


_SCRIPT_CACHE_LABELS = {**_CACHED_LABEL_ARGS, "eos_token_ids": [1]}


def _write_script_cache(directory, label_settings=_SCRIPT_CACHE_LABELS) -> None:
    directory.mkdir(exist_ok=True)
    write_teacher_targets_manifest(
        str(directory),
        {
            "format": TEACHER_TARGETS_FORMAT,
            "version": TEACHER_TARGETS_VERSION,
            "num_samples": 5,
            "temperature": 1.0,
            "teacher": {
                "model": "stub/teacher",
                "vocab_size": VOCAB,
                "token_ids_sha256": token_ids_digest(_Tokenizer(TOKENS)),
            },
            "vocab_width": None,
            "max_target_id": VOCAB - 1,
            "label_settings": label_settings,
            "splits": {},
        },
    )


def _run_cached_script(tmp_path, built=None, **stubs):
    _write_script_cache(tmp_path / "cache")

    def no_teacher_metadata(**kwargs):
        raise AssertionError("a cached run reads no teacher repo")

    built = {} if built is None else built
    defaults = {
        "load_teacher_metadata": no_teacher_metadata,
        "resolve_eos_token_ids": lambda *a: frozenset({1}),
        "prepare_chat_text_split": lambda *a, **k: ("train rows", None),
        "build_text_distill_collator": lambda *a, **k: _live_collator,
        "log_script_dataset_examples": lambda *a, **k: None,
        "configure_balancing_and_build_callbacks": lambda *a, **k: [],
        "barrier": lambda: None,
        "DistributedTeacherDistillationTrainer": functools.partial(_build_trainer, built),
    }
    _run_teacher_script(
        tmp_path,
        TOKENS,
        "train_on_completions_only: false\n",
        source_yaml=f"teacher_targets: {tmp_path / 'cache'}\n",
        **{**defaults, **stubs},
    )


@pytest.mark.parametrize(
    "stubs",
    [
        {},
        {
            "resolve_vlm_run": lambda *a, **k: True,
            "prepare_raw_vlm_split": lambda *a, **k: ("train rows", None, _live_collator),
        },
    ],
    ids=["text", "image"],
)
def test_the_script_trains_from_a_cache_with_no_teacher_and_its_collator(tmp_path, stubs):
    kwargs = {}
    with pytest.raises(_TrainerBuilt):
        _run_cached_script(tmp_path, kwargs, **stubs)
    assert kwargs["teacher_model"] is None and kwargs["teacher_tokenizer"] is None
    assert kwargs["teacher_targets"].directory == str(tmp_path / "cache")
    assert isinstance(kwargs["data_collator"], TeacherTargetsCollator)
    assert kwargs["data_collator"].inner is _live_collator
    # The trainer adds the pin itself, and a second instance would be saved as a list no resume reads.
    assert kwargs["callbacks"] == []


def test_the_script_refuses_a_presharded_cached_run_before_the_student_loads(tmp_path):
    def no_student(*args, **kwargs):
        raise _StudentLoaded

    with pytest.raises(ValueError, match="disjoint shard per rank"):
        _run_cached_script(tmp_path, load_policy_model=no_student, load_script_datasets=lambda *a, **k: (None, True))


@pytest.mark.parametrize(
    ("setting", "producer", "match"),
    [
        ("train_on_completions_only", True, "train_on_completions_only: True at the producer, False here"),
        ("assistant_message_template", "<a>", "assistant_message_template: '<a>' at the producer, None here"),
    ],
)
def test_the_script_refuses_a_cache_of_another_label_setup_before_the_student_loads(
    tmp_path, setting, producer, match
):
    def no_student(*args, **kwargs):
        raise _StudentLoaded

    _write_script_cache(tmp_path / "cache", {**_SCRIPT_CACHE_LABELS, setting: producer})
    with pytest.raises(ValueError, match=f"another label setup supervises \\({match}\\)"):
        _run_teacher_script(
            tmp_path,
            TOKENS,
            "train_on_completions_only: false\n",
            source_yaml=f"teacher_targets: {tmp_path / 'cache'}\n",
            load_policy_model=no_student,
        )


def test_the_script_refuses_a_cache_of_another_eos_set(tmp_path):
    with pytest.raises(
        ValueError,
        match="another label setup supervises \\(eos_token_ids: \\[1\\] at the producer, \\[1, 2\\] here\\)",
    ):
        _run_cached_script(tmp_path, resolve_eos_token_ids=lambda *a: frozenset({1, 2}))


def _write_checkpoint_state(checkpoint, stateful_callbacks: dict) -> None:
    checkpoint.mkdir(exist_ok=True)
    (checkpoint / "trainer_state.json").write_text(json.dumps({"stateful_callbacks": stateful_callbacks}))


def test_the_script_refuses_a_live_teacher_resume_of_a_cached_checkpoint_before_the_teacher_loads(tmp_path):
    """Transformers keeps a resumed checkpoint's callback entries that no live callback rewrites, so a live run would
    carry the cache pin into checkpoints that trained on the live teacher."""
    checkpoint = tmp_path / "checkpoint-2"
    pin = {"directory": "cache", "manifest_sha256": "0" * 64, "num_samples": 5, "teacher": "stub/teacher"}
    _write_checkpoint_state(checkpoint, {TeacherTargetsCheckpointCallback.__name__: {"args": {"pin": pin}}})

    def resumed(*args, **kwargs):
        return ScriptContext(
            parallelism_config=ParallelismConfig(),
            local_rank=0,
            resume_checkpoint=str(checkpoint),
            model_source="stub/student",
            trainer_cls=DistributedTeacherDistillationTrainer,
        )

    def no_teacher_metadata(**kwargs):
        raise AssertionError("the resume is refused before the teacher repo is read")

    with pytest.raises(ValueError, match="distills from a live teacher_model"):
        _run_teacher_script(tmp_path, TOKENS, init_training_script=resumed, load_teacher_metadata=no_teacher_metadata)
    _write_checkpoint_state(checkpoint, {})
    with pytest.raises(_TeacherWeightsLoaded):
        _run_teacher_script(tmp_path, TOKENS, init_training_script=resumed)


def test_the_text_collator_keeps_the_real_eos_label_when_pad_is_eos():
    """A plain LM collator masks every pad-valued label, the turn-ending EOS included when pad == eos, leaving the
    student no stop signal."""
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    tokenizer.pad_token = tokenizer.eos_token
    args = types.SimpleNamespace(train_on_completions_only=False, assistant_message_template=None)
    collator = teacher_distill_script.build_text_distill_collator(args, tokenizer, None, None)
    rows = [{"input_ids": [11, 12, 13, tokenizer.eos_token_id]}, {"input_ids": [21, tokenizer.eos_token_id]}]
    labels = collator(rows)["labels"]
    assert labels[:, -1].tolist() == [tokenizer.eos_token_id, LABEL_IGNORE_INDEX]
    assert labels[1, 1].item() == tokenizer.eos_token_id


# Rows past every real tokenizer used below, so no width check fires on the stub models.
_REAL_ROWS = 160_000


def _qwen_and_glm():
    return load_cached_tokenizer(QWEN3_0_6B), load_cached_tokenizer(GLM4_FLASH)


@pytest.mark.parametrize("distill_loss", ["uld", "uld_hybrid"])
def test_an_aligned_group_run_reaches_the_teacher_load_only_with_a_teacher_of_another_tokenizer(
    tmp_path, distill_loss
):
    qwen, glm = _qwen_and_glm()
    run = functools.partial(
        _run_teacher_script, tmp_path, TOKENS, f"distill_loss: {distill_loss}\n", tokenizer=qwen, rows=_REAL_ROWS
    )
    with pytest.raises(ValueError, match="The teacher's tokenizer has the student's vocabulary"):
        run(teacher_tokenizer=qwen)
    student_load = mock.Mock(side_effect=AssertionError("the student loaded before the teacher tokenizer's refusal"))
    with pytest.raises(ValueError, match="The teacher tokenizer .* is not a fast ByteLevel BPE"):
        run(teacher_tokenizer=_Tokenizer(TOKENS), load_policy_model=student_load)
    with pytest.raises(ValueError, match=f"The student has vocab_size={VOCAB} logit rows and its tokenizer"):
        run(teacher_tokenizer=glm, rows=VOCAB)
    with pytest.raises(_TeacherWeightsLoaded):
        run(teacher_tokenizer=glm)


@pytest.mark.parametrize(
    ("normalizer", "match"),
    [
        (normalizers.NFD(), r"different forms \['NFC', 'NFD'\]"),
        (normalizers.NFKC(), "The teacher tokenizer .* normalizes Unicode to NFKC, a compatibility form"),
    ],
    ids=["other-form", "compatibility-form"],
)
def test_an_aligned_group_run_refuses_a_teacher_unicode_form_before_any_teacher_weight_loads(
    tmp_path, normalizer, match
):
    qwen, glm = _qwen_and_glm()
    teacher = copy.deepcopy(glm)
    teacher.backend_tokenizer.normalizer = normalizer
    with pytest.raises(ValueError, match=match):
        _run_teacher_script(
            tmp_path, TOKENS, "distill_loss: uld\n", tokenizer=qwen, teacher_tokenizer=teacher, rows=_REAL_ROWS
        )


def test_an_aligned_group_run_refuses_a_student_whose_decoder_strips_the_leading_space_before_the_teacher_loads(
    tmp_path,
):
    """A ``Strip`` decoder (Llama 2, Mistral v0.1) leaves the student's pieces unable to spell the text; the same
    tokenizer without it reaches the teacher load."""
    _, glm = _qwen_and_glm()
    run = functools.partial(
        _run_teacher_script, tmp_path, TOKENS, "distill_loss: uld\n", teacher_tokenizer=glm, rows=_REAL_ROWS
    )
    with pytest.raises(ValueError, match="The student tokenizer 'org/byte-fallback' is not a fast ByteLevel BPE"):
        run(tokenizer=byte_fallback_tokenizer(decoders.Strip(" ", 1, 0)))
    with pytest.raises(_TeacherWeightsLoaded):
        run(tokenizer=byte_fallback_tokenizer())


def test_a_hybrid_run_refuses_vocabularies_sharing_no_entry_before_the_teacher_loads(tmp_path):
    """The student spells ``a``, ``b`` and ``<unk>``; the teacher ``c`` and ``d``, its ``<unk>`` a special token. ``uld``
    compares the same pair through sorted probabilities alone and reaches the teacher load."""
    backend = Tokenizer(
        models.BPE(vocab={"c": 0, "d": 1, "<unk>": 2}, merges=[], byte_fallback=True, unk_token="<unk>")
    )
    backend.decoder = decoders.ByteFallback()
    teacher = PreTrainedTokenizerFast(tokenizer_object=backend, name_or_path="org/teacher", unk_token="<unk>")
    run = functools.partial(
        _run_teacher_script,
        tmp_path,
        TOKENS,
        tokenizer=byte_fallback_tokenizer(),
        teacher_tokenizer=teacher,
        rows=_REAL_ROWS,
    )
    with pytest.raises(ValueError, match="spell no entry with the same bytes, so distill_loss: uld_hybrid"):
        run("distill_loss: uld_hybrid\n")
    with pytest.raises(_TeacherWeightsLoaded):
        run("distill_loss: uld\n")


@pytest.mark.parametrize(
    ("extra_yaml", "stubs", "match"),
    [
        ("", {"resolve_vlm_run": lambda *a, **k: True}, "this run takes the VLM path"),
        ("tokenizer_backend: gigatoken\n", {}, "tokenizer_backend='gigatoken' does not return"),
    ],
    ids=["vlm", "gigatoken"],
)
def test_an_aligned_group_run_refuses_what_has_no_byte_offsets_before_the_teacher_metadata_loads(
    tmp_path, extra_yaml, stubs, match
):
    fetch = mock.Mock(side_effect=AssertionError("the teacher metadata loaded before the refusal"))
    with pytest.raises(ValueError, match=match):
        _run_teacher_script(
            tmp_path,
            TOKENS,
            f"distill_loss: uld\n{extra_yaml}",
            load_teacher_metadata=fetch,
            **stubs,
        )
    fetch.assert_not_called()


@pytest.mark.parametrize("distill_loss", ["kl_divergence", "uld"])
def test_the_script_maps_rows_with_the_teacher_tokenizer_and_wraps_the_collator_only_for_aligned_groups(
    tmp_path, distill_loss
):
    qwen, glm = _qwen_and_glm()
    teacher_tokenizer = glm if distill_loss == "uld" else qwen
    split = mock.Mock(return_value=(None, None))
    trainer_cls = mock.Mock(side_effect=_TrainerBuilt)
    with pytest.raises(_TrainerBuilt):
        _run_teacher_script(
            tmp_path,
            TOKENS,
            f"distill_loss: {distill_loss}\n",
            tokenizer=qwen,
            teacher_tokenizer=teacher_tokenizer,
            rows=_REAL_ROWS,
            load_distill_teacher=lambda **kwargs: nn.Linear(1, 1),
            resolve_teacher_image_class=lambda *a, **k: False,
            build_text_distill_collator=lambda *a, **k: mock.Mock(),
            prepare_chat_text_split=split,
            log_model_info=lambda *a, **k: None,
            log_script_dataset_examples=lambda *a, **k: None,
            configure_balancing_and_build_callbacks=lambda *a, **k: [],
            barrier=lambda: None,
            DistributedTeacherDistillationTrainer=trainer_cls,
        )
    aligned = distill_loss == "uld"
    assert split.call_args.kwargs["teacher_tokenizer"] is (glm if aligned else None)
    collator = trainer_cls.call_args.kwargs["data_collator"]
    assert isinstance(collator, TeacherTokensCollator) is aligned
    assert trainer_cls.call_args.kwargs["teacher_tokenizer"] is teacher_tokenizer


def _aligned_construct(distill_loss, teacher_tokenizer, **overrides):
    qwen, _ = _qwen_and_glm()
    teacher = nn.Linear(2, 2)
    teacher.config = _rows_config(_REAL_ROWS)
    return _construct(
        _args(distill_loss=distill_loss, **overrides),
        teacher_model=teacher,
        student_rows=_REAL_ROWS,
        tokenizer=qwen,
        teacher_tokenizer=teacher_tokenizer,
    )


def test_an_aligned_group_trainer_keeps_the_teacher_columns_and_compares_each_tokenizer_s_ids():
    qwen, glm = _qwen_and_glm()
    trainer = _aligned_construct("uld", glm)
    assert trainer.args.remove_unused_columns is False, "the trainer would strip the teacher's columns"
    assert trainer._vocab_widths == (len(qwen), len(glm))
    comparison = trainer._group_comparison
    assert comparison.terms is uld_terms and comparison.weights == (1.0,) and comparison.metric_names == ()


@pytest.mark.parametrize("matched_weight", [None, 0.7])
def test_a_hybrid_trainer_binds_its_vocabulary_map_beta_and_matched_weight(matched_weight):
    qwen, glm = _qwen_and_glm()
    trainer = _aligned_construct("uld_hybrid", glm, distill_jsd_beta=0.3, distill_uld_matched_weight=matched_weight)
    comparison = trainer._group_comparison
    student_ids, teacher_ids = comparison.terms.keywords["vocabulary_map"]
    assert (student_ids.tolist(), teacher_ids.tolist()) == build_vocabulary_map(qwen, glm)
    assert comparison.terms.func is hybrid_uld_terms and comparison.terms.keywords["jsd_beta"] == 0.3
    expected = len(teacher_ids) / len(glm) if matched_weight is None else matched_weight
    assert comparison.weights == (expected, 1 - expected)
    assert comparison.metric_names == ("uld_matched_loss", "uld_unmatched_loss")


def test_a_directly_built_trainer_refuses_a_loss_that_cannot_compare_its_teacher():
    qwen, glm = _qwen_and_glm()
    with pytest.raises(ValueError, match="The teacher's tokenizer has the student's vocabulary"):
        _aligned_construct("uld", qwen)
    with pytest.raises(ValueError, match="has another vocabulary. Set distill_loss: uld or uld_hybrid"):
        _aligned_construct("kl_divergence", glm)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
