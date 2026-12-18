#!/usr/bin/env python
"""An adapter resume of a tied-embedding model takes a tied tensor's value under any of its names. The gathered save
names a tied base tensor once, and the ``modules_to_save`` copy PEFT's ``ensure_weight_tying`` gives both halves under
each wrapper's name, as PEFT's own save does and its load requires; the live selection a resume checks names both."""

import os

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.checkpoint.adapters import write_adapter_file
from halo.checkpoint.format import ADAPTER_SAFETENSORS_FILE
from halo.checkpoint.parallel.adapters import (
    _attention_adapter_mismatch,
    gather_adapter_state,
    live_adapter_tensors,
    restore_adapters,
)

VOCAB, GROWN_VOCAB = 128, 136
EMBED_KEY = "base_model.model.model.embed_tokens.weight"
HEAD_KEY = "base_model.model.lm_head.weight"


def _checkpoint(tmp_path_factory, *, tied: bool) -> str:
    """A tiny Qwen3 checkpoint on disk: PEFT reads its config to tell that a run grew the vocabulary."""
    directory = str(tmp_path_factory.mktemp("tied" if tied else "untied"))
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=tied,
    )
    Qwen3ForCausalLM(config).save_pretrained(directory)
    return directory


@pytest.fixture(scope="module")
def tied_dir(tmp_path_factory) -> str:
    return _checkpoint(tmp_path_factory, tied=True)


@pytest.fixture(scope="module")
def untied_dir(tmp_path_factory) -> str:
    return _checkpoint(tmp_path_factory, tied=False)


def _peft_model(base_dir: str, peft_config: LoraConfig, *, seed: int, grown: bool):
    """``peft_config`` over the base, its vocabulary grown when ``grown``, and every tensor the adapter saves drawn
    from ``seed``."""
    model = Qwen3ForCausalLM.from_pretrained(base_dir)
    if grown:
        model.resize_token_embeddings(GROWN_VOCAB)
    peft_model = get_peft_model(model, peft_config)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for tensor in live_adapter_tensors(peft_model).values():
            tensor.copy_(torch.randn(tensor.shape, generator=generator))
    return peft_model


def _resized_peft_model(base_dir: str, *, seed: int):
    """Grown vocabulary and LoRA on ``q_proj``/``v_proj``."""
    return _peft_model(base_dir, LoraConfig(r=4, target_modules=["q_proj", "v_proj"]), seed=seed, grown=True)


def _halves_share_one_copy(peft_model) -> bool:
    head, embedding = peft_model.get_output_embeddings(), peft_model.get_input_embeddings()
    return head.modules_to_save["default"].weight is embedding.modules_to_save["default"].weight


def _shared_copy_model(base_dir: str, half: str, *, seed: int, grown: bool = False):
    """LoRA on ``q_proj`` and one ``modules_to_save`` copy of ``half`` both halves compute with."""
    peft_config = LoraConfig(r=4, target_modules=["q_proj"], modules_to_save=[half], ensure_weight_tying=True)
    peft_model = _peft_model(base_dir, peft_config, seed=seed, grown=grown)
    assert _halves_share_one_copy(peft_model), "premise: ensure_weight_tying gives both halves one copy"
    return peft_model


def _gathered_save(peft_model, directory: str) -> dict[str, torch.Tensor]:
    """The adapter file and config the gathered branch of ``save_peft_adapters`` writes; returns the tensors."""
    peft_model.peft_config["default"].save_pretrained(directory)
    write_adapter_file(gather_adapter_state(peft_model), directory)
    return load_file(os.path.join(directory, ADAPTER_SAFETENSORS_FILE))


def test_a_tied_resized_embedding_restores_under_both_names(tied_dir, tmp_path):
    trained = _resized_peft_model(tied_dir, seed=1)
    saved = _gathered_save(trained, str(tmp_path))
    assert EMBED_KEY in saved and HEAD_KEY not in saved, "premise: the gathered save names the tied tensor once"
    fresh = _resized_peft_model(tied_dir, seed=2)
    live = live_adapter_tensors(fresh)
    assert live[HEAD_KEY] is live[EMBED_KEY], "premise: the live selection names the tied tensor twice"
    assert _attention_adapter_mismatch(live, saved, "ckpt"), "premise: the alias-blind check refuses the file"

    assert restore_adapters(str(tmp_path), fresh, is_cp_mode=False) is not None

    expected = live_adapter_tensors(trained)
    restored = live_adapter_tensors(fresh)
    assert sorted(restored) == sorted(expected)
    for key, tensor in restored.items():
        assert torch.equal(tensor, expected[key]), key
    assert fresh.get_output_embeddings().weight is fresh.get_input_embeddings().weight


def test_a_genuinely_missing_tensor_of_an_untied_model_is_still_refused(untied_dir, tmp_path):
    """The alias reads tensor identity, so an untied head the file lacks is not taken from the embedding."""
    trained = _resized_peft_model(untied_dir, seed=1)
    saved = _gathered_save(trained, str(tmp_path))
    assert {EMBED_KEY, HEAD_KEY} <= set(saved), "premise: an untied model saves both"
    del saved[HEAD_KEY]
    write_adapter_file(saved, str(tmp_path))
    fresh = _resized_peft_model(untied_dir, seed=2)
    before = fresh.get_output_embeddings().weight.detach().clone()

    with pytest.raises(RuntimeError, match="lm_head"):
        restore_adapters(str(tmp_path), fresh, is_cp_mode=False)
    assert torch.equal(fresh.get_output_embeddings().weight, before)


@pytest.mark.parametrize("half", ["embed_tokens", "lm_head"])
def test_one_copy_both_halves_share_saves_as_peft_saves_it(tied_dir, tmp_path, half):
    trained = _shared_copy_model(tied_dir, half, seed=1)
    gathered = _gathered_save(trained, str(tmp_path / "gathered"))
    trained.save_pretrained(str(tmp_path / "own"))
    own = load_file(os.path.join(tmp_path, "own", ADAPTER_SAFETENSORS_FILE))

    assert {EMBED_KEY, HEAD_KEY} <= set(gathered), sorted(gathered)
    assert sorted(gathered) == sorted(own)
    differing = sorted(key for key in own if not torch.equal(gathered[key], own[key]))
    assert not differing, f"the gathered save's values differ from PEFT's own save: {differing}"


@pytest.mark.parametrize("half", ["embed_tokens", "lm_head"])
def test_one_copy_both_halves_share_reloads_through_peft_and_the_resume(tied_dir, tmp_path, half):
    trained = _shared_copy_model(tied_dir, half, seed=1)
    saved = _gathered_save(trained, str(tmp_path))
    expected = live_adapter_tensors(trained)

    loaded = PeftModel.from_pretrained(Qwen3ForCausalLM.from_pretrained(tied_dir), str(tmp_path))
    assert _halves_share_one_copy(loaded), "PEFT's load split the copy both halves share"
    assert torch.equal(loaded.get_input_embeddings().modules_to_save["default"].weight, saved[EMBED_KEY])

    fresh = _shared_copy_model(tied_dir, half, seed=2)
    assert restore_adapters(str(tmp_path), fresh, is_cp_mode=False) is not None
    restored = live_adapter_tensors(fresh)
    assert sorted(restored) == sorted(expected)
    for key, tensor in restored.items():
        assert torch.equal(tensor, expected[key]), key
    assert _halves_share_one_copy(fresh), "the resume split the copy both halves share"


def test_a_grown_vocabulary_with_one_copy_both_halves_share_restores(tied_dir, tmp_path):
    trained = _shared_copy_model(tied_dir, "embed_tokens", seed=1, grown=True)
    saved = _gathered_save(trained, str(tmp_path))
    assert {EMBED_KEY, HEAD_KEY} <= set(saved) and saved[EMBED_KEY].shape[0] == GROWN_VOCAB
    fresh = _shared_copy_model(tied_dir, "embed_tokens", seed=2, grown=True)

    assert restore_adapters(str(tmp_path), fresh, is_cp_mode=False) is not None

    expected = live_adapter_tensors(trained)
    restored = live_adapter_tensors(fresh)
    assert sorted(restored) == sorted(expected)
    for key, tensor in restored.items():
        assert torch.equal(tensor, expected[key]), key
    assert _halves_share_one_copy(fresh)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
