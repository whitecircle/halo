#!/usr/bin/env python
"""Audio rows on the raw VLM path: an ``audios`` column of WAV clips declares the run, the row map keeps the clips
beside bare audio placeholders, and the collator hands the processor each clip decoded, in batch order, with the
audio span's ids kept out of the labels. A stand-in processor expands placeholders the way Gemma 4's does."""

import datetime
import io
import json
import math
import os
import wave
from dataclasses import replace
from types import SimpleNamespace

import datasets
import numpy as np
import pytest
import torch
import torch.distributed as dist
from datasets import Audio, Dataset, DatasetDict, LargeList, List, Sequence
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from halo.configs.sft import SFTScriptArguments
from halo.data import vlm_render
from halo.data.audio_storage import cast_audio_to_storage
from halo.data.collators.vlm import VLMDataCollator
from halo.data.pipeline import vlm_rows
from halo.data.pipeline.map_cache_key import rank_stable_dataset_id, stamp_cache_key
from halo.data.pipeline.text_rows import render_row_conversation
from halo.data.pipeline.vlm_rows import prepare_vlm_dataset
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.sources.loading import load_datasets
from halo.data.vlm_detection import VLM_AUDIO_COLUMN, dataset_image_evidence, is_vlm_run_across_ranks
from halo.data.vlm_render import (
    decode_audio,
    extract_conversation_images,
    resolve_media_token_ids,
    run_vlm_processor,
)
from halo.entrypoints.data_setup import prepare_raw_vlm_split, resolve_preference_vlm_run, resolve_vlm_run
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.runtime.filesystem import is_input_shared_filesystem
from tests.common.gloo import run_gloo_ranks
from tests.common.models import TINY_GEMMA4_AUDIO_CONFIG
from tests.common.vlm_fakes import FakeVLMProcessorBase, FakeVLMTokenizer

VLM_CONFIG = CONFIG_MAPPING["gemma4_unified"](audio_config={"audio_embed_dim": 640})
RATE = 16_000
# Gemma 4's audio feature extractor: one soft token per this many samples.
_SAMPLES_PER_TOKEN = 640
_AUDIO_TOKEN_ID, _BOA_TOKEN_ID, _EOA_TOKEN_ID = 90, 91, 92
_BOI_TOKEN_ID, _EOI_TOKEN_ID = 93, 94
# Two nodes of two ranks: every input scope holds a rank that is not its load rank.
_WORLD_SIZE, _RANKS_PER_NODE = 4, 2


def _wav(samples, *, rate: int = RATE, channels: int = 1, width: int = 2) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setnchannels(channels)
        clip.setsampwidth(width)
        clip.setframerate(rate)
        clip.writeframes(np.asarray(samples, dtype=f"<i{width}" if width > 1 else "u1").tobytes())
    return buffer.getvalue()


def _audio_turns(prompt: str = "which letter", answer: str = "A") -> list[dict]:
    return [
        {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": prompt}]},
        {"role": "assistant", "content": [{"type": "text", "text": answer}]},
    ]


def _word_id(word: str) -> int:
    return 2 + sum(word.encode()) % 80


class _AudioTokenizer(FakeVLMTokenizer):
    added_tokens_decoder = {}
    all_special_ids = []

    def __call__(self, text, add_special_tokens=False) -> dict[str, list[int]]:
        return {"input_ids": [_word_id(word) for word in text.split()]}

    def encode(self, text, add_special_tokens=False) -> list[int]:
        return self(text, add_special_tokens=add_special_tokens)["input_ids"]

    def get_vocab(self) -> dict[str, int]:
        return {
            **super().get_vocab(),
            "<|audio>": _BOA_TOKEN_ID,
            "<audio|>": _EOA_TOKEN_ID,
            "<|image>": _BOI_TOKEN_ID,
            "<image|>": _EOI_TOKEN_ID,
        }


class _AudioProcessor(FakeVLMProcessorBase):
    """Renders an audio part as ``<|audio|>`` and expands each into boa, one audio token per started 640 samples and
    eoa, consuming the flat ``audio`` list in order, as Gemma 4's processor does. Records every call's kwargs."""

    feature_extractor = SimpleNamespace(sampling_rate=RATE)
    audio_seq_length, audio_ms_per_token = 750, 40
    audio_token_id = _AUDIO_TOKEN_ID
    audio_token, boa_token, eoa_token = "<|audio|>", "<|audio>", "<audio|>"
    boi_token, eoi_token = "<|image>", "<image|>"

    def __init__(self):
        super().__init__(_AudioTokenizer())
        self.calls: list[dict] = []

    def apply_chat_template(self, history, tokenize=False, add_generation_prompt=False, **kwargs) -> str:
        return " ".join(
            f"{message['role']} : "
            + (
                message["content"]
                if isinstance(message["content"], str)
                else " ".join(
                    self.audio_token if part["type"] == "audio" else part["text"] for part in message["content"]
                )
            )
            for message in history
        )

    def __call__(self, text, return_tensors="pt", audio=None, add_special_tokens=True, **kwargs):
        self.calls.append({"text": text, "audio": audio, **kwargs})
        clips = iter(audio or ())
        rows, frames = [], []
        for row_text in text:
            ids = []
            for word in row_text.split():
                if word == self.audio_token:
                    clip = next(clips)
                    tokens = math.ceil(len(clip) / _SAMPLES_PER_TOKEN)
                    frames.append(tokens)
                    ids += [_BOA_TOKEN_ID, *[_AUDIO_TOKEN_ID] * tokens, _EOA_TOKEN_ID]
                else:
                    ids.append(_word_id(word))
            rows.append(ids)
        width = max(len(ids) for ids in rows)
        batch = {
            "input_ids": torch.tensor([ids + [0] * (width - len(ids)) for ids in rows]),
            "attention_mask": torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids in rows]),
        }
        if frames:
            batch["input_features"] = torch.zeros(len(frames), max(frames), _SAMPLES_PER_TOKEN)
            batch["input_features_mask"] = torch.arange(max(frames))[None] < torch.tensor(frames)[:, None]
        return batch


def _mapped_row(clips: list[bytes], prompt: str = "which letter") -> dict:
    history, images = extract_conversation_images(_audio_turns(prompt), audio_count=len(clips))
    return {"history": history, "images": images, "audios": clips}


def _args(**overrides):
    return SimpleNamespace(**{"conversation_field": "messages", "images_field": None, **overrides})


def _audio_dataset() -> DatasetDict:
    split = Dataset.from_dict({"messages": [_audio_turns()], VLM_AUDIO_COLUMN: [[_wav(np.zeros(1600))]]})
    return DatasetDict({"train": split, "test": split})


def test_an_audios_column_declares_a_vlm_run_on_a_multimodal_checkpoint():
    assert is_vlm_run_across_ranks(_args(), "google/gemma-4-12B-it", _audio_dataset(), config=VLM_CONFIG)
    assert "['audios']" in dataset_image_evidence(_audio_dataset()), "pipeline parallelism would drop the tower"


def test_audio_is_admitted_by_the_model_config_not_the_processor():
    with pytest.raises(ValueError, match="audio_config=None.*processor ships a feature extractor"):
        is_vlm_run_across_ranks(
            _args(), "google/gemma-4-26B-A4B-it", _audio_dataset(), config=CONFIG_MAPPING["gemma4_unified"]()
        )


def test_audio_is_refused_where_its_clips_would_go_through_an_audio_encoder():
    """Gemma 4 E2B and E4B: their processor takes audio and their audio_config is set, but it builds a conformer."""
    config = CONFIG_MAPPING["gemma4"](audio_config=dict(TINY_GEMMA4_AUDIO_CONFIG))
    with pytest.raises(ValueError, match="through a 1-layer audio encoder \\(Gemma4AudioConfig\\)"):
        is_vlm_run_across_ranks(_args(), "google/gemma-4-E2B-it", _audio_dataset(), config=config)


def test_the_offline_vlm_bake_refuses_an_audios_column_before_tokenizing():
    config = PreprocessingConfig(model_name_or_path="fake/vlm", conversation_field="messages", is_vlm=True, num_proc=1)
    with pytest.raises(ValueError, match="Offline VLM preprocessing does not feed audio clips"):
        preprocess_dataset(_audio_dataset(), None, config)


def test_preference_methods_refuse_an_audios_column_before_probing_the_checkpoint():
    model_config = SimpleNamespace(model_name_or_path="org/ckpt", model_revision=None, trust_remote_code=False)
    for method in ("DPO", "KTO", "SMPO"):
        with pytest.raises(ValueError, match=f"{method} does not feed audio clips"):
            resolve_preference_vlm_run(_args(), model_config, _audio_dataset(), text_only_model=False, method=method)


def test_a_text_checkpoint_refuses_an_audios_column_it_would_drop():
    model_config = SimpleNamespace(model_name_or_path="org/ckpt", model_revision=None, trust_remote_code=False)
    with pytest.raises(ValueError, match="is a text checkpoint, but this run declares media data"):
        resolve_vlm_run(_args(), model_config, _audio_dataset(), text_only_model=False, checkpoint_probe=(None, False))


def test_the_sft_dispatch_checks_audio_support_on_the_probed_config(monkeypatch):
    model_config = SimpleNamespace(model_name_or_path="org/ckpt", model_revision=None, trust_remote_code=False)
    monkeypatch.setattr(
        "halo.entrypoints.data_setup.probe_checkpoint",
        lambda *args, **kwargs: (CONFIG_MAPPING["gemma4_unified"](), True),
    )
    with pytest.raises(ValueError, match="audio_config=None.*processor ships a feature extractor"):
        resolve_vlm_run(_args(), model_config, _audio_dataset(), text_only_model=False)


def test_sfts_pre_probed_config_still_checks_audio_support():
    model_config = SimpleNamespace(model_name_or_path="org/ckpt", model_revision=None, trust_remote_code=False)
    with pytest.raises(ValueError, match="audio_config=None.*processor ships a feature extractor"):
        resolve_vlm_run(
            _args(),
            model_config,
            _audio_dataset(),
            text_only_model=False,
            checkpoint_probe=(CONFIG_MAPPING["gemma4_unified"](), True),
        )


def test_the_text_renderer_refuses_an_audio_part():
    with pytest.raises(ValueError, match=r"\['audio'\] content parts.*Audio trains only on the raw VLM path"):
        render_row_conversation({"messages": _audio_turns()}, tokenizer=None, conversation_field="messages")


def test_the_row_map_keeps_the_clips_beside_bare_audio_placeholders(monkeypatch, tmp_path):
    """The map prunes every column outside the collator's signature, so an unpinned audios column would vanish and
    its placeholders train with nothing behind them."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    monkeypatch.setattr(vlm_rows, "_filter_vlm_over_length", lambda ds, *args: ds)
    clips = [_wav(np.arange(800)), _wav(np.arange(1300))]
    turns = [
        {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "then"}, {"type": "audio"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "B"}]},
    ]
    split = Dataset.from_dict({"messages": [turns], VLM_AUDIO_COLUMN: [clips], "source": ["x"]})
    args = SFTScriptArguments(conversation_field="messages", assistant_message_template="model")

    mapped = prepare_vlm_dataset(DatasetDict({"train": split}), args, None, None, 128, 1, eos_token_ids=frozenset())

    row = mapped["train"][0]
    assert "source" not in mapped["train"].column_names
    assert row[VLM_AUDIO_COLUMN] == clips
    assert row["history"][0]["content"] == [{"type": "audio"}, {"type": "text", "text": "then"}, {"type": "audio"}]


def _no_torchcodec(monkeypatch) -> None:
    def no_decode(self, *args, **kwargs):
        raise AssertionError("Audio.decode_example ran: an audio column was decoded through torchcodec")

    monkeypatch.setattr(Audio, "decode_example", no_decode)


def test_a_hub_audio_column_is_read_as_storage_bytes_not_torchcodec(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    monkeypatch.setattr(vlm_rows, "_filter_vlm_over_length", lambda ds, *args: ds)
    clip = _wav(np.arange(800))
    split = Dataset.from_dict({"messages": [_audio_turns()], VLM_AUDIO_COLUMN: [[clip]]}).cast_column(
        VLM_AUDIO_COLUMN, Sequence(Audio(decode=True))
    )

    _no_torchcodec(monkeypatch)
    args = SFTScriptArguments(conversation_field="messages", assistant_message_template="model")
    mapped = prepare_vlm_dataset(DatasetDict({"train": split}), args, None, None, 128, 1, eos_token_ids=frozenset())
    assert mapped["train"][0][VLM_AUDIO_COLUMN] == [clip]


@pytest.mark.parametrize("source", ["one-path", "corpus"])
@pytest.mark.parametrize("per_row", ["list", "large-list", "single"])
def test_a_saved_hub_audio_column_loads_and_maps_without_torchcodec(monkeypatch, tmp_path, per_row, source):
    """The loader's empty-conversation filter reads every column of a row, so the cast has to come before it."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(vlm_rows, "_filter_vlm_over_length", lambda ds, *args: ds)
    clip = _wav(np.arange(800))
    audio = Audio(sampling_rate=RATE)
    feature = {"list": List(audio, length=1), "large-list": LargeList(audio), "single": audio}[per_row]
    stored = {"bytes": clip, "path": None}
    value = stored if per_row == "single" else [stored]
    split = Dataset.from_dict({"messages": [_audio_turns(), []], VLM_AUDIO_COLUMN: [value, value]})
    saved = tmp_path / "saved"
    DatasetDict({"train": split.cast_column(VLM_AUDIO_COLUMN, feature)}).save_to_disk(str(saved))
    source_files = set(saved.rglob("*"))
    _no_torchcodec(monkeypatch)

    path = str(saved) if source == "one-path" else [str(saved), str(saved)]
    loaded = load_datasets(path, None, None, conversation_field="messages")
    storage = replace(audio, decode=False)
    expected_feature = storage if per_row == "single" else replace(feature, feature=storage)
    assert loaded["train"].features[VLM_AUDIO_COLUMN] == expected_feature
    assert cast_audio_to_storage(loaded)["train"] is loaded["train"]
    assert set(saved.rglob("*")) == source_files
    args = SFTScriptArguments(conversation_field="messages", assistant_message_template="model")
    mapped = prepare_vlm_dataset(
        DatasetDict({"train": loaded["train"]}), args, None, None, 128, 1, eos_token_ids=frozenset()
    )

    kept = 1 if source == "one-path" else 2
    assert len(mapped["train"]) == kept, "the empty conversations are dropped"
    assert all(row[VLM_AUDIO_COLUMN] == [clip] for row in mapped["train"])


def test_audio_storage_cast_preserves_selected_rows_and_extends_the_cache_stamp(monkeypatch):
    clip = _wav(np.arange(800))
    split = Dataset.from_dict({"audios": [[clip], [clip], [clip]], "row": [0, 1, 2]}).cast_column(
        "audios", LargeList(Audio())
    )
    split = split.select([2, 0])
    stamp_cache_key(split, "selected")
    _no_torchcodec(monkeypatch)

    cast = cast_audio_to_storage(DatasetDict({"train": split}))["train"]
    assert list(cast["row"]) == [2, 0]
    assert cast[0]["audios"] == [{"bytes": clip, "path": None}]
    assert rank_stable_dataset_id(cast) == "selected|audio-storage"
    assert rank_stable_dataset_id(split) == "selected"
    assert split.features["audios"].feature.decode


def test_a_clip_stored_by_path_refreshes_the_cache_when_its_contents_change(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "cache")
    monkeypatch.setattr(vlm_rows, "_filter_vlm_over_length", lambda ds, *args: ds)
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "clip.wav"
    clip = _wav(np.arange(800))
    path.write_bytes(clip)
    source = tmp_path / "rows.jsonl"
    source.write_text(json.dumps({"messages": _audio_turns(), VLM_AUDIO_COLUMN: [{"path": "clip.wav"}]}) + "\n")
    args = SFTScriptArguments(conversation_field="messages", assistant_message_template="model")

    def prepare():
        loaded = load_datasets(str(source), None, None, conversation_field="messages")
        train = DatasetDict({"train": loaded["train"]})
        return prepare_vlm_dataset(train, args, None, None, 128, 1, eos_token_ids=frozenset())["train"]

    first = prepare()
    assert first[0][VLM_AUDIO_COLUMN] == [clip]
    first_key = rank_stable_dataset_id(first)
    assert (tmp_path / "cache" / first_key).is_file()
    assert rank_stable_dataset_id(prepare()) == first_key

    # Same path, size and mtime; only the WAV bytes change.
    stat = path.stat()
    replacement = _wav(-np.arange(800))
    path.write_bytes(replacement)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert path.stat().st_size == stat.st_size and path.stat().st_mtime_ns == stat.st_mtime_ns

    refreshed = prepare()
    assert refreshed[0][VLM_AUDIO_COLUMN] == [replacement]
    assert rank_stable_dataset_id(refreshed) != first_key


def _prepare_by_path(shards: list[int], *, dataset_presharded: bool = False) -> Dataset:
    """Rows naming the working directory's ``clip<shard>.wav``, stamped as the loader stamps them."""
    split = Dataset.from_dict(
        {
            "messages": [_audio_turns()] * len(shards),
            VLM_AUDIO_COLUMN: [[{"path": f"clip{shard}.wav"}] for shard in shards],
        }
    )
    stamp_cache_key(split, f"rows{shards}")
    processor = _AudioProcessor()
    train, _, _ = prepare_raw_vlm_split(
        DatasetDict({"train": split, "test": split}),
        SFTScriptArguments(conversation_field="messages", train_on_completions_only=False),
        SimpleNamespace(dataset_num_proc=1, max_length=4096, remove_unused_columns=True),
        processor,
        processor.tokenizer,
        None,
        None,
        desc="audio rows by path",
        dataset_presharded=dataset_presharded,
    )
    return train


def _path_clips_worker(rank: int, tmp_dir: str, presharded: bool, lost: str) -> None:
    """Prepare twice, so the second pass opens clips for their digest alone, then again without the ``lost`` file."""
    os.environ.update(LOCAL_RANK=str(rank % _RANKS_PER_NODE), LOCAL_WORLD_SIZE=str(_RANKS_PER_NODE))
    node = 0 if is_input_shared_filesystem() else rank // _RANKS_PER_NODE
    os.chdir(os.path.join(tmp_dir, f"node{node}"))
    os.environ["HF_DATASETS_CACHE"] = os.path.abspath("cache")
    shards = [rank % 2] if presharded else [0, 1]
    opened, real_xopen = [], vlm_rows.xopen

    def recording_xopen(path, *args):
        opened.append(path)
        return real_xopen(path, *args)

    vlm_rows.xopen = recording_xopen
    _prepare_by_path(shards, dataset_presharded=presharded)
    opened.clear()
    rows = _prepare_by_path(shards, dataset_presharded=presharded)
    outcome = {"key": rank_stable_dataset_id(rows), "opened": list(opened), "error": None}
    dist.barrier()
    if rank == 0:
        os.remove(os.path.join(tmp_dir, lost))
    dist.barrier()
    try:
        _prepare_by_path(shards, dataset_presharded=presharded)
    except BaseException as error:
        outcome["error"] = f"{type(error).__name__}: {error}"
    with open(os.path.join(tmp_dir, f"rank{rank}.json"), "w") as handle:
        json.dump(outcome, handle)


@pytest.mark.parametrize(
    ("shared", "presharded", "hashing", "lost", "failing"),
    [
        (True, False, [0], "node0/clip1.wav", [0]),
        (False, False, [0, 2], "node1/clip1.wav", [2]),
        (True, True, [0, 1, 2, 3], "node0/clip1.wav", [1, 3]),
    ],
    ids=["shared", "per-node", "presharded"],
)
def test_one_rank_per_input_scope_hashes_the_clips_stored_by_path(
    monkeypatch, tmp_path, shared, presharded, hashing, lost, failing
):
    """The ranks of a presharded load hold other clips each, so there every rank hashes its own. Each rank keys its map
    as one process preparing the same rows does, and a clip one rank cannot read raises on all of them."""
    for node in range(_WORLD_SIZE // _RANKS_PER_NODE):
        (tmp_path / f"node{node}").mkdir()
        for shard in range(2):
            (tmp_path / f"node{node}" / f"clip{shard}.wav").write_bytes(_wav(np.arange(800) + 10 * node + shard))
    names = [["clip0.wav"], ["clip1.wav"]] * 2 if presharded else [["clip0.wav", "clip1.wav"]] * _WORLD_SIZE
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "one_process"))
    keys = []
    for rank in range(_WORLD_SIZE):
        monkeypatch.chdir(tmp_path / f"node{0 if shared else rank // _RANKS_PER_NODE}")
        keys.append(rank_stable_dataset_id(_prepare_by_path([rank % 2] if presharded else [0, 1])))
    assert len(set(keys)) == (1 if shared and not presharded else 2), "the layout gives no two ranks other clips"

    run_gloo_ranks(
        _path_clips_worker,
        _WORLD_SIZE,
        str(tmp_path),
        presharded,
        lost,
        pg_timeout=datetime.timedelta(seconds=30),
        env={"DIST_SHARED_FILESYSTEM": str(int(shared))},
    )

    outcomes = [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(_WORLD_SIZE)]
    for rank, outcome in enumerate(outcomes):
        assert outcome["opened"] == (names[rank] * 2 if rank in hashing else []), f"rank {rank}: {outcomes}"
        assert outcome["key"] == keys[rank], f"rank {rank} mapped under another digest: {outcomes}"
        cause = "FileNotFoundError" if rank in failing else "RuntimeError: Hashing path-backed WAV clips failed on"
        assert (outcome["error"] or "").startswith(cause), f"rank {rank}: {outcomes}"
        assert "clip1.wav" in outcome["error"], f"rank {rank} was not told the cause: {outcomes}"


def _prepare_one_clip(monkeypatch, tmp_path, clip: bytes, processor=None):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    split = Dataset.from_dict({"messages": [_audio_turns()], VLM_AUDIO_COLUMN: [[clip]]})
    args = SFTScriptArguments(conversation_field="messages", assistant_message_template="model")
    tokenizer = None if processor is None else processor.tokenizer
    return prepare_vlm_dataset(
        DatasetDict({"train": split}), args, processor, tokenizer, 4096, 1, eos_token_ids=frozenset()
    )


def test_the_row_map_refuses_a_clip_the_feature_extractor_would_misread(monkeypatch, tmp_path):
    monkeypatch.setattr(vlm_rows, "_filter_vlm_over_length", lambda ds, *args: ds)
    with pytest.raises(ValueError, match="2 channel"):
        _prepare_one_clip(monkeypatch, tmp_path, _wav(np.zeros(32), channels=2))


@pytest.mark.parametrize(
    ("clip", "match"),
    [
        (_wav(np.zeros(16), rate=8_000), "sampled at 8000 Hz"),
        (_wav(np.zeros(480001, dtype=np.int16)), "480001 samples.*480000-sample limit"),
    ],
    ids=["wrong-rate", "over-long"],
)
def test_the_over_length_filter_refuses_a_clip_the_processor_cannot_take(monkeypatch, tmp_path, clip, match):
    """Before training starts, where the collator would raise only at the batch holding the clip."""
    with pytest.raises(ValueError, match=match):
        _prepare_one_clip(monkeypatch, tmp_path, clip, _AudioProcessor())


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"feature_extractor": SimpleNamespace(sampling_rate=8_000)}, "reads 8000 Hz"),
        ({"audio_seq_length": 1}, "over the processor's 640-sample limit"),
        ({"audio_ms_per_token": 0.05}, "over the processor's 600-sample limit"),
    ],
    ids=["sampling-rate", "sequence-length", "ms-per-token"],
)
def test_audio_filter_cache_is_keyed_by_processor_limits_without_decoding(monkeypatch, tmp_path, settings, match):
    monkeypatch.setattr(vlm_render, "np", None)
    clip = _wav(np.arange(800))
    processor = _AudioProcessor()
    prepared = _prepare_one_clip(monkeypatch, tmp_path, clip, processor)
    assert (tmp_path / rank_stable_dataset_id(prepared["train"])).is_file()

    for key, value in settings.items():
        setattr(processor, key, value)
    with pytest.raises(ValueError, match=match):
        _prepare_one_clip(monkeypatch, tmp_path, clip, processor)


def test_audio_parts_and_clips_pair_by_count():
    with pytest.raises(ValueError, match="carries 1 'audio' parts but the audios column holds 2 clips"):
        extract_conversation_images(_audio_turns(), audio_count=2)
    with pytest.raises(ValueError, match=r"\['audio'\] content parts, which no Halo collator feeds a processor"):
        extract_conversation_images(_audio_turns())


def test_an_audio_part_with_its_own_source_is_refused():
    turns = [{"role": "user", "content": [{"type": "audio", "path": "clip.wav"}]}]
    with pytest.raises(ValueError, match=r"carries \['path'\].*from the row's audios column"):
        extract_conversation_images(turns, audio_count=1)


def test_the_collator_hands_the_processor_each_rows_clip_decoded_in_batch_order():
    """Two rows of different length: the processor expands placeholders from one flat list, so a swapped order would
    give each row the other's token count."""
    short, long = np.arange(-700, 700, dtype=np.int16), np.arange(-2000, 2000, dtype=np.int16)
    processor = _AudioProcessor()
    collator = VLMDataCollator(processor, processor.tokenizer, 4096, train_on_completions_only=False)

    batch = collator([_mapped_row([_wav(short)]), _mapped_row([_wav(long)])])

    (call,) = processor.calls
    assert [clip.dtype for clip in call["audio"]] == [np.float32, np.float32]
    np.testing.assert_array_equal(call["audio"][0], short.astype(np.float32) / 32768)
    np.testing.assert_array_equal(call["audio"][1], long.astype(np.float32) / 32768)
    audio_tokens = (batch["input_ids"] == _AUDIO_TOKEN_ID).sum(dim=-1).tolist()
    assert audio_tokens == [math.ceil(len(short) / _SAMPLES_PER_TOKEN), math.ceil(len(long) / _SAMPLES_PER_TOKEN)]
    assert batch["input_features_mask"].sum(dim=-1).tolist() == audio_tokens


def test_a_row_with_two_clips_hands_the_processor_both_in_order():
    """Each placeholder takes the next clip of one flat list, so a collator passing a row's first clip alone fails."""
    first, second = np.arange(-300, 300, dtype=np.int16), np.arange(-1500, 1500, dtype=np.int16)
    turns = [
        {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "then"}, {"type": "audio"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "B"}]},
    ]
    history, images = extract_conversation_images(turns, audio_count=2)
    processor = _AudioProcessor()
    collator = VLMDataCollator(processor, processor.tokenizer, 4096, train_on_completions_only=False)

    batch = collator([{"history": history, "images": images, "audios": [_wav(first), _wav(second)]}])

    (call,) = processor.calls
    assert len(call["audio"]) == 2
    np.testing.assert_array_equal(call["audio"][0], first.astype(np.float32) / 32768)
    np.testing.assert_array_equal(call["audio"][1], second.astype(np.float32) / 32768)
    tokens = [math.ceil(len(first) / _SAMPLES_PER_TOKEN), math.ceil(len(second) / _SAMPLES_PER_TOKEN)]
    assert batch["input_features_mask"].sum(dim=-1).tolist() == tokens
    assert (batch["input_ids"] == _AUDIO_TOKEN_ID).sum() == sum(tokens)


def test_image_and_audio_markers_share_one_masking_rule():
    processor = _AudioProcessor()
    masked = resolve_media_token_ids(processor.tokenizer, processor)
    assert {_AUDIO_TOKEN_ID, _BOA_TOKEN_ID, _EOA_TOKEN_ID, _BOI_TOKEN_ID, _EOI_TOKEN_ID} <= masked


def test_marker_id_attributes_share_the_masking_rule():
    processor = _AudioProcessor()
    processor.boi_token = processor.eoi_token = processor.boa_token = processor.eoa_token = None
    processor.boi_token_id, processor.eoi_token_id = _BOI_TOKEN_ID, _EOI_TOKEN_ID
    processor.boa_token_id, processor.eoa_token_index = _BOA_TOKEN_ID, _EOA_TOKEN_ID
    assert {_BOI_TOKEN_ID, _EOI_TOKEN_ID, _BOA_TOKEN_ID, _EOA_TOKEN_ID} <= resolve_media_token_ids(
        processor.tokenizer, processor
    )


def test_the_audio_span_never_trains():
    processor = _AudioProcessor()
    collator = VLMDataCollator(processor, processor.tokenizer, 4096, train_on_completions_only=False)

    batch = collator([_mapped_row([_wav(np.zeros(2000))])])

    span = torch.isin(batch["input_ids"], torch.tensor([_AUDIO_TOKEN_ID, _BOA_TOKEN_ID, _EOA_TOKEN_ID]))
    assert span.sum() == math.ceil(2000 / _SAMPLES_PER_TOKEN) + 2
    assert (batch["labels"][span] == LABEL_IGNORE_INDEX).all()
    assert (batch["labels"][~span] != LABEL_IGNORE_INDEX).all(), "the text around the span still trains"


def test_a_batch_without_audio_passes_no_audio_kwarg():
    processor = _AudioProcessor()
    run_vlm_processor(processor, ["user : hi"], [()], row_audios=[()])
    assert processor.calls[0]["audio"] is None


def test_a_clip_over_the_processors_audio_length_is_refused():
    processor = _AudioProcessor()
    with pytest.raises(ValueError, match="480001 samples.*480000-sample limit.*30 s"):
        run_vlm_processor(
            processor,
            ["user : <|audio|>"],
            [()],
            row_audios=[[_wav(np.zeros(480001, dtype=np.int16))]],
        )


def test_audio_on_a_processor_without_a_feature_extractor_is_refused():
    with pytest.raises(ValueError, match="has no feature extractor with a sampling_rate"):
        run_vlm_processor(FakeVLMProcessorBase(), ["user : hi"], [()], row_audios=[[_wav(np.zeros(16))]])


def test_a_pcm16_mono_clip_decodes_to_unit_range_floats():
    samples = np.array([-32768, -1, 0, 1, 32767], dtype=np.int16)
    decoded = decode_audio(_wav(samples), RATE)
    assert decoded.dtype == np.float32
    np.testing.assert_array_equal(decoded, samples.astype(np.float32) / 32768)


@pytest.mark.parametrize(
    ("clip", "match"),
    [
        (_wav(np.zeros(32), channels=2), "2 channel"),
        (_wav(np.zeros(16), rate=8_000), "8000 Hz"),
        (_wav(np.zeros(16, dtype=np.uint8), width=1), "at 8 bits"),
        (_wav(np.zeros(16), width=4), "at 32 bits"),
        (_wav(np.zeros(0)), "holds 0 frames"),
        (_wav(np.zeros(2000))[:-2000], "declares 2000 frames, but its data holds 1000"),
        (b"not a wav", "not a PCM WAV file"),
    ],
    ids=["stereo", "wrong-rate", "pcm8", "pcm32", "empty", "truncated", "garbage"],
)
def test_a_clip_the_feature_extractor_would_misread_is_refused(clip, match):
    with pytest.raises(ValueError, match=match):
        decode_audio(clip, RATE)


def test_a_float_wav_is_refused():
    """IEEE-float WAV (format tag 3) is the common non-PCM encoding; the stdlib reader refuses it."""
    clip = bytearray(_wav(np.zeros(16)))
    clip[20:22] = (3).to_bytes(2, "little")
    with pytest.raises(ValueError, match="not a PCM WAV file"):
        decode_audio(bytes(clip), RATE)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
