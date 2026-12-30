#!/usr/bin/env python
"""Cached teacher targets on image rows: a cache belongs to the images, the rendered prompt and the processor it was
drawn under, each row draws from its own stream, its targets land on the same tokens in any batch, and audio is
refused."""

import os
import types
from unittest import mock

import pyarrow as pa
import pytest
import torch
import transformers
from datasets import Dataset, DatasetDict

from halo.configs.distillation import (
    TeacherDistillationConfig,
    TeacherDistillScriptArguments,
    TeacherTargetScoringArguments,
)
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.collators.teacher_targets import TeacherTargetsCollator
from halo.data.collators.vlm import VLMDataCollator
from halo.data.vlm_render import apply_image_pixel_bounds
from halo.entrypoints import teacher_target_scoring
from halo.entrypoints.model_setup import PolicyLoad
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.distillation.teacher_targets import (
    TEACHER_TARGETS_MANIFEST,
    TeacherTargets,
    TokenRowDigests,
    attach_teacher_targets,
    load_teacher_targets,
    resolve_row_digests,
)
from tests.common.gloo import run_gloo_ranks
from tests.common.repo import load_script_module
from tests.common.tiny_image_rows import IMAGE_ROW_MARKER, image_rows, png_bytes, sized_image_processor, stored

SETTINGS = {"distill_temperature": 1.0, "max_length": 256, "logprob_precision": "torch.float32"}
NUM_SAMPLES = 20
QUESTION, ANSWER = "Describe the image .", "A square of noise ."
# Rows of unequal length whose images differ in size, count and grid.
ROWS = image_rows(
    (QUESTION, ANSWER, (stored(png_bytes(0, 64, 64)),)),
    ("Describe the square of noise .", ANSWER, (stored(png_bytes(1, 128, 64)), stored(png_bytes(2, 64, 96)))),
    (QUESTION, "A square .", (stored(png_bytes(3, 64, 64)),)),
)


class _Teacher(torch.nn.Module):
    """Logits read off the current token alone, so rows of the same tokens share every distribution."""

    def __init__(self, vocab: int):
        super().__init__()
        self.table = torch.randn(vocab, vocab, generator=torch.Generator().manual_seed(0))

    def forward(self, input_ids, **_):
        return types.SimpleNamespace(logits=self.table[input_ids])


def _collator(processor, *, completions_only: bool = False) -> VLMDataCollator:
    return VLMDataCollator(
        processor,
        processor.tokenizer,
        SETTINGS["max_length"],
        train_on_completions_only=completions_only,
        response_prompt_template=IMAGE_ROW_MARKER if completions_only else None,
    )


def _write_cache(directory: str, rows: Dataset, collator, teacher=None) -> TeacherTargets:
    """COLLECTIVE: ``rows`` scored and published by the producer's own writer."""
    vocab = len(collator.tokenizer)
    teacher_target_scoring.write_teacher_targets(
        teacher or _Teacher(vocab),
        {"train": rows},
        collator,
        directory,
        teacher_name="stub",
        teacher_revision=None,
        teacher_vocab_size=vocab,
        teacher_tokenizer=collator.tokenizer,
        vocab_width=None,
        settings=SETTINGS,
        label_settings={},
        temperature=1.0,
        num_samples=NUM_SAMPLES,
        seed=0,
        device=torch.device("cpu"),
    )
    return load_teacher_targets(directory)


def _attach(rows: Dataset, cache: TeacherTargets, collator) -> Dataset:
    return attach_teacher_targets(
        rows, "train", cache, SETTINGS, resolve_row_digests(TeacherTargetsCollator(collator))
    )


@pytest.mark.parametrize("completions_only", [True, False], ids=["completions-only", "all-tokens"])
@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_each_rows_targets_land_where_they_do_when_the_row_is_collated_alone(tmp_path, padding_side, completions_only):
    collator = _collator(sized_image_processor(padding_side), completions_only=completions_only)
    attached = _attach(ROWS, _write_cache(str(tmp_path), ROWS, collator), collator)
    cached = TeacherTargetsCollator(collator)
    batch = cached(list(attached))
    lengths = batch["attention_mask"].sum(-1).tolist()
    assert len(set(lengths)) == len(ROWS), "premise: every row pads to another length"
    for row, example in enumerate(attached):
        alone = cached([example])
        start = int(batch["attention_mask"][row].argmax())
        assert torch.equal(batch["input_ids"][row, start : start + lengths[row]], alone["input_ids"][0])
        counts = alone["teacher_target_counts"][0]
        supervised = alone["labels"][0, 1:] != LABEL_IGNORE_INDEX
        assert torch.equal(counts.sum(-1), supervised * NUM_SAMPLES)
        for name in ("teacher_target_ids", "teacher_target_counts"):
            placed = torch.zeros_like(batch[name][row])
            placed[start : start + lengths[row] - 1, : counts.size(-1)] = alone[name][0]
            assert torch.equal(batch[name][row], placed), name


def test_two_images_asked_the_same_question_draw_from_their_own_streams(tmp_path):
    collator = _collator(sized_image_processor())
    rows = image_rows(*((QUESTION, ANSWER, (stored(png_bytes(seed)),)) for seed in (0, 1, 0)))
    first, second, repeated = collator(list(rows))["input_ids"]
    assert torch.equal(first, second), "premise: both rows collate to the same tokens"
    drawn = _write_cache(str(tmp_path), rows, collator).split_rows("train")
    assert drawn[0] != drawn[1]
    assert drawn[0] == drawn[2], "a repeated row repeats its draws"


def test_filtered_image_rows_attach_with_their_stored_files(tmp_path, monkeypatch):
    """The over-length filter leaves every image split with an indices mapping, so its rows are copied to a file."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets"))
    collator = _collator(sized_image_processor())
    kept = ROWS.select([0, 2])
    attached = _attach(kept, _write_cache(str(tmp_path / "cache"), kept, collator), collator)
    files = attached.with_format("arrow")[:]["images"].to_pylist()
    assert files == [[stored(png_bytes(0))], [stored(png_bytes(3))]]


def test_a_batch_of_large_images_stays_under_the_offset_limit_of_an_arrow_array(tmp_path, monkeypatch):
    """The copy's name reads the rows in batches and the copy is written in batches, each one Arrow array per column."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets"))
    collator = _collator(sized_image_processor())
    kept = ROWS.select([0, 1, 2] * 100)
    cache = _write_cache(str(tmp_path / "cache"), kept, collator)
    read = []
    iterate = Dataset.iter

    def recorded(self, batch_size, **kwargs):
        read.append(batch_size)
        return iterate(self, batch_size, **kwargs)

    monkeypatch.setattr(Dataset, "iter", recorded)
    _attach(kept, cache, collator)
    (copy,) = (tmp_path / "datasets").glob("flattened-*")
    with pa.memory_map(str(copy)) as source:
        written = [batch.num_rows for batch in pa.ipc.open_stream(source)]
    assert sum(written) == len(kept)
    row_bytes = 200 * 2**20
    assert read and max(read) * row_bytes < 2**31
    assert max(written) * row_bytes < 2**31


def test_runs_that_differ_only_in_processor_settings_share_one_copy_of_the_images(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets"))
    kept = ROWS.select([0, 2])
    for name, processor in (("first", sized_image_processor()), ("second", _bounded())):
        collator = _collator(processor)
        _attach(kept, _write_cache(str(tmp_path / name), kept, collator), collator)
    assert len(list((tmp_path / "datasets").glob("flattened-*"))) == 1


def _edited_template():
    processor = sized_image_processor()
    processor.chat_template = processor.chat_template.replace("{{ m['role'] }} ", "{{ m['role'] }} the ")
    return processor


def _bounded():
    processor = sized_image_processor()
    # Above every image of ROWS, so no batch changes and only the identity can tell.
    apply_image_pixel_bounds(processor, None, 192**2)
    return processor


@pytest.mark.parametrize(
    ("other", "differs"), [(_edited_template, "image_rows"), (_bounded, "processor")], ids=["template", "max-pixels"]
)
def test_a_cache_drawn_under_another_template_or_processor_is_refused(tmp_path, other, differs):
    cache = _write_cache(str(tmp_path), ROWS, _collator(sized_image_processor()))
    _attach(ROWS, cache, _collator(sized_image_processor()))
    with pytest.raises(ValueError, match=rf"\['{differs}'\] differ.*max_pixels.*date.*set system_prompt"):
        _attach(ROWS, cache, _collator(other()))


def test_another_image_of_the_same_size_is_refused(tmp_path):
    collator = _collator(sized_image_processor())
    rows, other = (image_rows((QUESTION, ANSWER, (stored(png_bytes(seed)),))) for seed in (0, 1))
    cache = _write_cache(str(tmp_path), rows, collator)
    with pytest.raises(ValueError, match=r"\['image_rows'\] differ"):
        _attach(other, cache, collator)


def test_a_cache_whose_image_file_changed_while_it_was_scored_is_refused(tmp_path):
    collator = _collator(sized_image_processor())
    path = tmp_path / "image.png"
    path.write_bytes(png_bytes(0))
    rows = image_rows((QUESTION, ANSWER, ({"bytes": None, "path": str(path)},)))
    teacher = _Teacher(len(collator.tokenizer))
    teacher.register_forward_pre_hook(lambda *_: path.write_bytes(png_bytes(1)) and None)
    cache = _write_cache(str(tmp_path / "cache"), rows, collator, teacher)
    with pytest.raises(ValueError, match=r"\['image_rows'\] differ"):
        _attach(rows, cache, collator)


def test_text_and_image_caches_do_not_serve_each_other(tmp_path):
    images = _collator(sized_image_processor())
    text_rows = Dataset.from_dict({"input_ids": [[2, 3, 4]] * len(ROWS), "attention_mask": [[1, 1, 1]] * len(ROWS)})

    def text(examples):
        ids = torch.tensor([example["input_ids"] for example in examples])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}

    text.tokenizer = images.tokenizer
    image_cache = _write_cache(str(tmp_path / "images"), ROWS, images)
    text_cache = _write_cache(str(tmp_path / "text"), text_rows, text)
    assert isinstance(resolve_row_digests(TeacherTargetsCollator(text)), TokenRowDigests)
    _attach(text_rows, text_cache, text)
    with pytest.raises(ValueError, match=r"\['input_ids'\] differ"):
        _attach(text_rows, image_cache, text)
    with pytest.raises(ValueError, match=r"\['image_rows', 'processor'\] differ"):
        _attach(ROWS, text_cache, images)


def _other_processor_worker(rank: int, root: str) -> None:
    processor = _bounded() if rank == 1 else sized_image_processor()
    try:
        _write_cache(os.path.join(root, "cache"), ROWS, _collator(processor))
    except RuntimeError as exc:
        with open(os.path.join(root, f"rank-{rank}.refusal"), "w", encoding="utf-8") as handle:
            handle.write(str(exc))


def test_the_producer_publishes_nothing_when_a_rank_holds_other_processor_settings(tmp_path):
    run_gloo_ranks(_other_processor_worker, 2, str(tmp_path))
    for rank in range(2):
        assert "Ranks [1] hold other rows than rank 0" in (tmp_path / f"rank-{rank}.refusal").read_text()
    assert not (tmp_path / "cache" / TEACHER_TARGETS_MANIFEST).exists()


def _missing_image_worker(rank: int, root: str) -> None:
    collator = _collator(sized_image_processor())
    path = os.path.join(root, f"image-{rank}.png")
    with open(path, "wb") as handle:
        handle.write(png_bytes(0))
    rows = image_rows(*[(QUESTION, ANSWER, ({"bytes": None, "path": path},))] * 2)
    if rank == 0:
        os.remove(path)
    teacher = _Teacher(len(collator.tokenizer))
    teacher.register_forward_pre_hook(lambda *_: open(os.path.join(root, f"rank-{rank}.scored"), "w").close())
    try:
        _write_cache(os.path.join(root, "cache"), rows, collator, teacher)
    except RuntimeError as exc:
        with open(os.path.join(root, f"rank-{rank}.refusal"), "w", encoding="utf-8") as handle:
            handle.write(str(exc))


def test_no_rank_scores_when_one_rank_cannot_read_its_images(tmp_path):
    run_gloo_ranks(_missing_image_worker, 2, str(tmp_path))
    for rank in range(2):
        assert "image-0.png" in (tmp_path / f"rank-{rank}.refusal").read_text()
    assert not list(tmp_path.glob("*.scored"))


@pytest.fixture(params=[{}, {"images": [[]]}], ids=["audio-alone", "beside-images"])
def audio_dataset(request):
    return {"train": Dataset.from_dict({"messages": [[]], "audios": [[b"clip"]], **request.param})}


def test_the_producer_refuses_audio_before_it_loads_a_model(audio_dataset, tmp_path):
    config = types.SimpleNamespace(
        distill_loss="kl_divergence",
        distill_topk=None,
        apply_hard_labels=False,
        use_chunked_distillation_loss=False,
        resume_from_checkpoint=None,
        output_dir=str(tmp_path),
    )
    args = types.SimpleNamespace(teacher_targets=None, conversation_field="messages", text_only_model=False)
    loaded = AssertionError("the producer went on to the teacher")
    with (
        mock.patch.object(teacher_target_scoring, "init_training_script"),
        mock.patch.object(teacher_target_scoring, "load_script_datasets", return_value=(audio_dataset, False)),
        mock.patch.object(teacher_target_scoring, "resolve_vlm_run", return_value=True),
        mock.patch.object(teacher_target_scoring, "load_teacher_metadata", side_effect=loaded),
        pytest.raises(ValueError, match=r"Teacher-target scoring does not feed audio.*\['audios'\]"),
    ):
        teacher_target_scoring.run_teacher_target_scoring(args, config, None, None, None)


def test_the_producer_scores_image_rows_under_the_yamls_pixel_bounds(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets"))
    messages = [{"role": "user", "content": QUESTION}, {"role": "assistant", "content": ANSWER}]
    raw = Dataset.from_dict({"messages": [messages], "images": [[stored(png_bytes(0, 128, 128))]]})
    args = TeacherDistillScriptArguments(
        dataset="stub",
        teacher_model="stub",
        conversation_field="messages",
        images_field="images",
        max_pixels=64**2,
        assistant_message_template=IMAGE_ROW_MARKER,
    )
    config = TeacherDistillationConfig(output_dir=str(tmp_path), max_length=256, bf16=False, use_cpu=True)
    processor = sized_image_processor()
    model_config = transformers.PretrainedConfig(vocab_size=len(processor.tokenizer))
    student = types.SimpleNamespace(config=model_config, generation_config=None)
    policy = PolicyLoad(student, processor, processor.tokenizer, is_vlm=True)
    stubs = {
        "init_training_script": types.SimpleNamespace(parallelism_config=None, local_rank=0),
        "load_script_datasets": (DatasetDict(train=raw, test=raw), False),
        "resolve_vlm_run": True,
        "load_teacher_metadata": (processor.tokenizer, model_config),
        "default_padded_attn_implementation": "sdpa",
        "load_policy_model": policy,
        "apply_max_length": processor.tokenizer,
        "resolve_teacher_image_class": True,
        "load_distill_teacher": torch.nn.Module(),
        "write_teacher_targets": None,
    }
    for name, value in stubs.items():
        monkeypatch.setattr(teacher_target_scoring, name, mock.Mock(return_value=value))
    scoring = TeacherTargetScoringArguments()
    teacher_target_scoring.run_teacher_target_scoring(args, config, ModelArguments(), ParallelismArguments(), scoring)
    _, rows_by_split, collator, _ = teacher_target_scoring.write_teacher_targets.call_args.args
    assert sorted(rows_by_split) == ["test", "train"]
    # 64 x 64 pixels are 4 x 4 patches, where the unbounded 128 x 128 image has 8 x 8.
    assert collator(list(rows_by_split["train"]))["image_grid_thw"].tolist() == [[1, 4, 4]]


def test_the_training_script_refuses_audio_before_it_reads_the_cache(audio_dataset):
    script = load_script_module("scripts/training/distillation/teacher_distill.py", "halo_test_teacher_distill_audio")
    args = types.SimpleNamespace(teacher_targets="missing")
    with pytest.raises(ValueError, match=r"Distillation from teacher_targets does not feed audio.*\['audios'\]"):
        script._load_cached_teacher_targets(args, None, audio_dataset, dataset_presharded=False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
