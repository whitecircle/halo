#!/usr/bin/env python
"""Router balancing biases across an adapter-only resume, through the real SFT entry script on one process: a LoRA run
whose bias update moved the biases saves them only in ``router_balancing_biases.pt``, and a fresh process resumed from
that checkpoint trains on from exactly those biases. Without the file the resume warns and the biases restart from
zero."""

import json
import shutil
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from halo.checkpoint.format import ADAPTER_SAFETENSORS_FILE, ROUTER_BALANCING_BIASES_FILE, TRAINER_STATE_FILE
from halo.checkpoint.reading import has_whole_model_weight_file
from halo.models.moe.balancing import is_balancing_state_key
from tests.common.models import QWEN3_0_6B
from tests.common.mtp_heads import MTP_TINY_FAMILIES, run_entry, write_entry_corpus, write_entry_run
from tests.common.tiny_models import build_tiny_family_checkpoint, fill_release_scale_bias
from tests.common.tokenizers import load_cached_tokenizer

_SAVE, _LAST = 2, 4
# One sign step of the bias update; from zero it lands on exactly -rate, 0 or +rate in fp32.
_RATE = 1e-2
_RATE_FP32 = torch.tensor(_RATE, dtype=torch.float32).item()
# Each family's bias mode and MoE layer count. GLM-4 MoE Lite trains its bias in the gate's own
# e_score_correction_bias (``bias_update``), a buffer of the base the adapter never carries; Qwen3.5 in a trainer-only
# side-buffer.
_FAMILIES = {"glm4_moe_lite": ("bias_update", 1), "qwen3_5_moe_text": ("bias_update_transient", 4)}
_ADAPTER_RUN = {
    "use_peft": True,
    "lora_r": 4,
    "lora_alpha": 8,
    "lora_dropout": 0.0,
    "lora_target_modules": ["q_proj", "o_proj"],
    "router_balancing_rate": _RATE,
    "mtp_head_source": None,
    "save_steps": 1,
    "full_determinism": True,
    "seed": 42,
    "max_grad_norm": 0,
}
_PER_FAMILY = pytest.mark.parametrize("name", sorted(_FAMILIES))


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> str:
    return write_entry_corpus(tmp_path_factory.mktemp("corpus") / "rows")


def _trained(name: str, target: Path, corpus: str, output_dir: Path, *, steps: int, **fields) -> str:
    """Family ``name``'s adapter run into ``output_dir``, its tiny base under ``target``; returns the run's output after
    asserting it finished."""
    mode, _ = _FAMILIES[name]
    config = write_entry_run(
        name, target, corpus, steps=steps, output_dir=str(output_dir), moe_balancing=mode, **_ADAPTER_RUN, **fields
    )
    done = run_entry(config, ranks=1)
    output = done.stderr + done.stdout
    assert done.returncode == 0, output[-4000:]
    return output


def _biases(checkpoint: Path) -> dict[str, torch.Tensor]:
    return torch.load(checkpoint / ROUTER_BALANCING_BIASES_FILE, weights_only=True)


def _losses(checkpoint: Path) -> list[float]:
    state = json.loads((checkpoint / TRAINER_STATE_FILE).read_text())
    return [entry["loss"] for entry in state["log_history"] if "loss" in entry]


def _resumable_copy(run: Path, target: Path) -> Path:
    """A fresh output directory holding only the run's step-``_SAVE`` checkpoint."""
    shutil.copytree(run / f"checkpoint-{_SAVE}", target / f"checkpoint-{_SAVE}")
    return target


@_PER_FAMILY
def test_a_fresh_process_resumes_on_the_saved_biases_and_trains_on_from_them(name, tmp_path, corpus):
    """A native slot starts at a release's scale, as a released base ships it: the resume's load fills it, and the
    restore must replace that value, not add to it."""
    if _FAMILIES[name][0] == "bias_update":
        build_tiny_family_checkpoint(
            MTP_TINY_FAMILIES[name],
            str(tmp_path / "base"),
            load_cached_tokenizer(QWEN3_0_6B),
            fp32_pins=True,
            edit=fill_release_scale_bias,
        )
    run = tmp_path / "uninterrupted"
    _trained(name, tmp_path, corpus, run, steps=_LAST)
    checkpoint = run / f"checkpoint-{_SAVE}"
    assert not has_whole_model_weight_file(str(checkpoint)), "the LoRA run saved whole weights"
    carried = [key for key in load_file(str(checkpoint / ADAPTER_SAFETENSORS_FILE)) if is_balancing_state_key(key)]
    assert not carried, f"the adapter carries balancing state {carried}: the sidecar would not be its only copy"
    assert (checkpoint / ROUTER_BALANCING_BIASES_FILE).is_file(), "the adapter-only checkpoint carries no biases"
    saved = _biases(checkpoint)
    assert len(saved) == _FAMILIES[name][1], sorted(saved)
    assert all(bias.dtype == torch.float32 and bias.abs().max() > 0 for bias in saved.values()), saved

    resumed = _resumable_copy(run, tmp_path / "resumed")
    output = _trained(name, tmp_path, corpus, resumed, steps=_LAST, resume_from_checkpoint=True)

    assert f"Restored router balancing biases for {_FAMILIES[name][1]} routers" in output, output[-4000:]
    for step in range(_SAVE + 1, _LAST + 1):
        want, got = _biases(run / f"checkpoint-{step}"), _biases(resumed / f"checkpoint-{step}")
        assert got.keys() == want.keys()
        assert any(not torch.equal(want[key], saved[key]) for key in saved), f"premise: step {step} moved the biases"
        differing = [key for key in want if not torch.equal(got[key], want[key])]
        assert not differing, f"step {step}: biases {differing} left the uninterrupted run's"
    assert _losses(resumed / f"checkpoint-{_LAST}") == _losses(run / f"checkpoint-{_LAST}")


@_PER_FAMILY
def test_a_checkpoint_without_the_sidecar_resumes_on_zero_biases_and_warns(name, tmp_path, corpus):
    """The tiny base's own bias slot holds zeros, so a resume that restores nothing starts the update from zero."""
    run = tmp_path / "uninterrupted"
    _trained(name, tmp_path, corpus, run, steps=_SAVE + 1)
    resumed = _resumable_copy(run, tmp_path / "without_sidecar")
    (resumed / f"checkpoint-{_SAVE}" / ROUTER_BALANCING_BIASES_FILE).unlink()

    output = _trained(name, tmp_path, corpus, resumed, steps=_SAVE + 1, resume_from_checkpoint=True)

    assert f"No {ROUTER_BALANCING_BIASES_FILE} in" in output and "stay zero-init" in output, output[-4000:]
    stepped = _biases(resumed / f"checkpoint-{_SAVE + 1}")
    one_step = {-_RATE_FP32, 0.0, _RATE_FP32}
    off = {key: sorted(set(bias.unique().tolist()) - one_step) for key, bias in stepped.items()}
    assert not any(off.values()), f"biases one step from zero hold other values: {off}"
    uninterrupted = _biases(run / f"checkpoint-{_SAVE + 1}")
    assert stepped.keys() == uninterrupted.keys()
    assert any(not torch.equal(stepped[key], uninterrupted[key]) for key in stepped), (
        "the missing file changed nothing"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
