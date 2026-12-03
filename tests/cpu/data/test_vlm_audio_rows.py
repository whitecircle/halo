#!/usr/bin/env python
"""Audio rows on the raw VLM path: an ``audios`` column of WAV clips declares the run, the row map keeps the clips
beside bare audio placeholders, and the collator hands the processor each clip decoded, in batch order, with the
audio span's ids kept out of the labels. A stand-in processor expands placeholders the way Gemma 4's does."""

import io
import math
import wave
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from datasets import Audio, Dataset, DatasetDict, Sequence
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from halo.configs.sft import SFTScriptArguments
from halo.data.collators.vlm import VLMDataCollator
from halo.data.pipeline import vlm_rows
from halo.data.pipeline.text_rows import render_row_conversation
from halo.data.pipeline.vlm_rows import prepare_vlm_dataset
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.vlm_detection import VLM_AUDIO_COLUMN, dataset_image_evidence, is_vlm_run_across_ranks
from halo.data.vlm_render import (
    decode_audio,
    extract_conversation_images,
    resolve_media_token_ids,
    run_vlm_processor,
)
from halo.entrypoints.data_setup import resolve_preference_vlm_run, resolve_vlm_run
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from tests.common.vlm_fakes import FakeVLMProcessorBase, FakeVLMTokenizer

VLM_CONFIG = CONFIG_MAPPING["gemma4_unified"](audio_config={"audio_embed_dim": 640})
RATE = 16_000
# Gemma 4's audio feature extractor: one soft token per this many samples.
_SAMPLES_PER_TOKEN = 640
_AUDIO_TOKEN_ID, _BOA_TOKEN_ID, _EOA_TOKEN_ID = 90, 91, 92
_BOI_TOKEN_ID, _EOI_TOKEN_ID = 93, 94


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
            "<boa>": _BOA_TOKEN_ID,
            "<eoa>": _EOA_TOKEN_ID,
            "<|image>": _BOI_TOKEN_ID,
            "<image|>": _EOI_TOKEN_ID,
        }


class _AudioProcessor(FakeVLMProcessorBase):
    """Renders an audio part as ``<|audio|>`` and expands each into boa, one audio token per started 640 samples and
    eoa, consuming the flat ``audio`` list in order, as Gemma 4's processor does. Records every call's kwargs."""

    feature_extractor = SimpleNamespace(sampling_rate=RATE)
    audio_seq_length, audio_ms_per_token = 750, 40
    audio_token_id = _AUDIO_TOKEN_ID
    audio_token, boa_token, eoa_token = "<|audio|>", "<boa>", "<eoa>"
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
        resolve_vlm_run(_args(), model_config, _audio_dataset(), text_only_model=False, vlm_checkpoint=False)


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
            vlm_checkpoint=True,
            checkpoint_config=CONFIG_MAPPING["gemma4_unified"](),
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


def test_a_hub_audio_column_is_read_as_storage_bytes_not_torchcodec(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    monkeypatch.setattr(vlm_rows, "_filter_vlm_over_length", lambda ds, *args: ds)
    clip = _wav(np.arange(800))
    split = Dataset.from_dict({"messages": [_audio_turns()], VLM_AUDIO_COLUMN: [[clip]]}).cast_column(
        VLM_AUDIO_COLUMN, Sequence(Audio(decode=True))
    )

    def no_torchcodec(self, *args, **kwargs):
        raise AssertionError("Audio.decode_example ran before the row map disabled decoding")

    monkeypatch.setattr(Audio, "decode_example", no_torchcodec)
    args = SFTScriptArguments(conversation_field="messages", assistant_message_template="model")
    mapped = prepare_vlm_dataset(DatasetDict({"train": split}), args, None, None, 128, 1, eos_token_ids=frozenset())
    assert mapped["train"][0][VLM_AUDIO_COLUMN] == [clip]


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
