#!/usr/bin/env python
"""What an exported artifact carries out of its run: training provenance and router-balancing state, through one owner.
A bf16 round trip quantizes away the ~1e-3 sign steps the balancing update writes."""

import copy
import json
import os
import types

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from halo.callbacks.balancing import apply_balancing_mode
from halo.checkpoint import sidecars
from halo.checkpoint.format import EXPORT_SIDECAR_FILES, ROUTER_BALANCING_BIASES_FILE, TRAINING_PROVENANCE_FILE
from halo.checkpoint.parallel.sidecars import save_balancing_biases
from halo.checkpoint.sidecars import PROVENANCE_GPT_OSS_SINKS, apply_training_sidecars, copy_training_sidecars
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.model_loading.model_preparation import apply_family_patches
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# A registry-declared native slot, so the key predicate is the shipped one.
BALANCING_KEY = "model.layers.0.mlp.gate.e_score_correction_bias"
# Values a bf16 round trip cannot represent.
TRAINED_BIAS = torch.tensor([1e-3, -3e-3, 7.5e-4, -1.25e-3], dtype=torch.float32)
# The families whose routers have no balancing slot (callbacks.md, MoE balancing modes), so their bias is transient.
SLOTLESS_FAMILIES = frozenset(
    {"cohere2_moe", "mistral4", "qwen3_5_moe_text", "qwen3_moe", "qwen3_next", "qwen4_exp_text", "qwen4_moe_text"}
)
# Gemma 4 has no balancing route at all, so no run of it writes a sidecar.
BALANCED_FAMILIES = sorted(set(TINY_MOE_FAMILIES) - {"gemma4_text"})


class _Gate(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.register_buffer("e_score_correction_bias", torch.zeros(len(TRAINED_BIAS), dtype=dtype))


class _Model(nn.Module):
    """No EP layers or adoption marks: only the key spelling identifies the balancing tensor."""

    def __init__(self, dtype=torch.bfloat16):
        super().__init__()
        # The provenance re-apply reads the family off the config.
        self.config = types.SimpleNamespace(model_type="deepseek_v4")
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module()])
        self.model.layers[0].mlp = nn.Module()
        self.model.layers[0].mlp.gate = _Gate(dtype)
        self.model.embed_tokens = nn.Linear(4, 4, bias=False, dtype=dtype)

    @property
    def bias(self) -> torch.Tensor:
        return self.model.layers[0].mlp.gate.e_score_correction_bias


def _checkpoint(tmp_path, *, bias: torch.Tensor):
    source = tmp_path / "source"
    source.mkdir()
    save_file(
        {BALANCING_KEY: bias, "model.embed_tokens.weight": torch.ones(4, 4, dtype=torch.bfloat16)},
        str(source / "model.safetensors"),
        metadata={"format": "pt"},
    )
    return source


def test_the_balancing_tensor_survives_the_conversion_dtype(tmp_path):
    """A flipped 1e-3 step is a routing decision that changes."""
    model = _Model()
    assert model.bias.dtype == torch.bfloat16, "premise: the load downcast the slot"

    apply_training_sidecars(model, str(_checkpoint(tmp_path, bias=TRAINED_BIAS)))

    assert model.bias.dtype == torch.float32
    assert torch.equal(model.bias, TRAINED_BIAS)


def test_a_checkpoint_without_balancing_state_is_left_alone(tmp_path):
    source = tmp_path / "dense"
    source.mkdir()
    save_file(
        {"model.embed_tokens.weight": torch.ones(4, 4, dtype=torch.bfloat16)},
        str(source / "model.safetensors"),
        metadata={"format": "pt"},
    )
    model = nn.Linear(4, 4, dtype=torch.bfloat16)

    assert apply_training_sidecars(model, str(source)) == []
    assert model.weight.dtype == torch.bfloat16


def test_an_adapter_directory_gives_the_slot_fp32_storage_for_its_sidecar(tmp_path, monkeypatch):
    """The adapter directory has no model shards, and the sidecar writes at the slot's dtype, which would round the
    bias."""
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    sidecar = {"model.layers.0.mlp.gate": TRAINED_BIAS}
    torch.save(sidecar, adapter_dir / ROUTER_BALANCING_BIASES_FILE)
    model = _Model()
    seen: dict = {}

    def fake_apply(target, loaded):
        seen["dtype"] = target.bias.dtype
        seen["sidecar"] = loaded
        return ["model.layers.0.mlp.gate"], ["model.layers.9.mlp.gate"]

    monkeypatch.setattr(sidecars, "apply_balancing_bias_sidecar", fake_apply)
    actions = apply_training_sidecars(model, str(adapter_dir))

    assert seen["dtype"] == torch.float32, "the sidecar would have been rounded into the slot's bf16"
    assert torch.equal(seen["sidecar"]["model.layers.0.mlp.gate"], TRAINED_BIAS)
    assert any("1 native slots" in action for action in actions)
    # It tells the operator their export routes differently from training.
    assert any(action.startswith("WARNING:") and "TRANSIENT" in action for action in actions)


def test_a_source_with_its_own_weights_keeps_its_sidecar_as_a_travelling_copy(tmp_path, monkeypatch):
    """The bias is already in the weights; the sidecar's module names come from the trainer's tree, so applying it
    could refuse a good checkpoint. It names each router by its MoE block, the EP layer's path."""
    source = _checkpoint(tmp_path, bias=TRAINED_BIAS)
    torch.save({"model.layers.0.mlp": TRAINED_BIAS}, source / ROUTER_BALANCING_BIASES_FILE)

    def refuse(*args, **kwargs):
        raise AssertionError("the sidecar must not be re-applied to a source that carries weights")

    monkeypatch.setattr(sidecars, "apply_balancing_bias_sidecar", refuse)
    model = _Model()

    assert apply_training_sidecars(model, str(source)) == []
    assert torch.equal(model.bias, TRAINED_BIAS), "the weights' own trained bias must still be restored"


def _transient_warnings(actions: list[str]) -> list[str]:
    return [action for action in actions if action.startswith("WARNING:") and "TRANSIENT" in action]


@pytest.mark.parametrize("family", BALANCED_FAMILIES)
def test_a_full_checkpoint_names_the_transient_routers_its_export_serves_without(family, tmp_path):
    """The sidecar a bias-update run saves beside its weights, on the hub model the export loads: the weights hold no
    bias of a router without a slot, so the export warns as a weights-less one does, and stays quiet where the family's
    slot carries the bias."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    # As every load applies them; Zaya's gate records its load, which makes it a balancing router, only through these.
    apply_family_patches(model.config, None)
    trained = apply_ep_layers(copy.deepcopy(model), single_process_ep_config())
    apply_balancing_mode(
        trained, "bias_update_transient" if family in SLOTLESS_FAMILIES else "bias_update", is_moe=True
    )
    source = tmp_path / "full"
    source.mkdir()
    save_file({"lm_head.weight": torch.ones(2, 2)}, str(source / "model.safetensors"), metadata={"format": "pt"})
    save_balancing_biases(trained, str(source), is_pp_mode=False)
    routers = torch.load(source / ROUTER_BALANCING_BIASES_FILE, weights_only=True)

    warnings = _transient_warnings(apply_training_sidecars(model, str(source)))

    if family in SLOTLESS_FAMILIES:
        assert len(warnings) == 1 and warnings[0].startswith(f"WARNING: {len(routers)} routers"), warnings
    else:
        assert routers and warnings == []


def test_a_sidecar_router_the_loaded_export_lacks_is_passed_over(tmp_path):
    """A head the class drops at load (a Qwen3.5 MTP tail) holds a router the run trained; the loaded export has no
    module to judge, and the weights still serve."""
    source = _checkpoint(tmp_path, bias=TRAINED_BIAS)
    torch.save(
        {"model.layers.0.mlp": TRAINED_BIAS, "mtp.layers.0.mlp": TRAINED_BIAS}, source / ROUTER_BALANCING_BIASES_FILE
    )

    assert apply_training_sidecars(_Model(), str(source)) == []


@pytest.mark.parametrize("kept", [0, 1, 0.5], ids=["empty", "one-byte", "half"])
@pytest.mark.parametrize("ships_weights", [True, False], ids=["full-checkpoint", "adapter-directory"])
def test_a_sidecar_that_does_not_load_names_the_file_and_what_to_do(tmp_path, ships_weights, kept):
    """A sidecar cut short raises with the file's name and the remedy that fits the source: a full checkpoint can go
    without it, an adapter directory cannot. Where the cut falls decides what torch raises: an empty file EOFError, a
    byte the unpickler, half the zip reader."""
    source = _checkpoint(tmp_path, bias=TRAINED_BIAS)
    if not ships_weights:
        os.remove(source / "model.safetensors")
    path = source / ROUTER_BALANCING_BIASES_FILE
    torch.save({"model.layers.0.mlp": TRAINED_BIAS}, path)
    data = path.read_bytes()
    path.write_bytes(data[: int(len(data) * kept) if isinstance(kept, float) else kept])

    remedy = "or delete it" if ships_weights else "the export takes its trained balancing biases from it"
    with pytest.raises(
        RuntimeError, match=rf"{ROUTER_BALANCING_BIASES_FILE} in .* does not load .*{remedy}"
    ) as raised:
        apply_training_sidecars(_Model(), str(source))

    message = str(raised.value)
    assert "\n" not in message and "weights_only" not in message, "torch's own advice is not the remedy"
    assert type(raised.value.__cause__).__name__ in message


def test_the_provenance_action_is_reported_alongside(tmp_path, monkeypatch):
    """A tool cannot report one and drop the other."""
    source = _checkpoint(tmp_path, bias=TRAINED_BIAS)
    (source / TRAINING_PROVENANCE_FILE).write_text(json.dumps({PROVENANCE_GPT_OSS_SINKS: "neutralized"}))
    monkeypatch.setattr(sidecars, "apply_sinks_policy", lambda *args, **kwargs: None)

    actions = apply_training_sidecars(_Model(), str(source))

    assert any("sinks" in action for action in actions), actions


def test_the_sidecars_are_carried_to_the_output(tmp_path):
    """Otherwise the next tool reads a directory that forgot how the run was trained."""
    source, output = tmp_path / "src", tmp_path / "out"
    source.mkdir()
    output.mkdir()
    for name in EXPORT_SIDECAR_FILES:
        (source / name).write_bytes(b"payload")

    copy_training_sidecars(str(source), str(output))

    assert sorted(os.listdir(output)) == sorted(EXPORT_SIDECAR_FILES)


def test_carrying_sidecars_that_do_not_exist_is_a_no_op(tmp_path):
    source, output = tmp_path / "src", tmp_path / "out"
    source.mkdir()
    output.mkdir()

    copy_training_sidecars(str(source), str(output))

    assert os.listdir(output) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
