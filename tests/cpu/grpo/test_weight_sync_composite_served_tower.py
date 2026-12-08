#!/usr/bin/env python
"""A text tower its engine serves only inside its composite checkpoint (Qwen4's on vLLM) pushes every tensor under the
name, and with the value, the composite's own push sends it. The gates admit that push from the on-policy trainers whose
push spells it (online, SDPG and environment GRPO), and refuse every other text-only load of a composite."""

import json
import os
from types import SimpleNamespace

import pytest
import torch
from huggingface_hub import constants
from peft import LoraConfig, get_peft_model
from transformers import Qwen4MoeForCausalLM

from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.model_loading.model_preparation import resolve_auto_model_class, resolve_text_only_config
from halo.model_loading.parallel.model_source import probe_checkpoint
from halo.models.introspection.config_access import text_config
from halo.models.moe.family_specs import find_moe_family_spec
from halo.trainers.distillation.sdpg import DistributedSDPGTrainer
from halo.trainers.grpo import on_policy
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer
from halo.trainers.grpo.rollout.weight_push import (
    gather_and_send_weights,
    reject_unsyncable_config,
    reject_unsyncable_model,
    resolve_served_spelling,
    sync_trainer_weights,
)
from halo.weight_sync.clients.sglang import SGLangWeightSyncClient
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.registry import resolve_weight_sync_client, rollout_backends
from tests.common.lora_sync_exactness import syncable_moe_families
from tests.common.parallelism import single_process_ep_config
from tests.common.qwen4_moe import qwen4_moe_tiny_config
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.common.weight_sync import RecordingSender, ep_model, gathering_on_the_host, pushed_values

_TOWER = "model.language_model."
_VISION = "model.visual."
_LANDS_NOWHERE = "every update would land nowhere"
_UNVALIDATED = "no engine run has validated this trainer's push"
_UNREAD = "no rank could read the checkpoint's config.json"


@pytest.fixture(autouse=True)
def _gather_on_the_host():
    with gathering_on_the_host():
        yield


def _composite(family: str):
    return tiny_family_model(TINY_MOE_VLM_FAMILIES[family]).config


def _pushed(model, spelling=None) -> dict[str, torch.Tensor]:
    sender = RecordingSender(keep_values=True)
    gather_and_send_weights(model, sender, spelling=spelling)
    assert len(sender.names) == len(set(sender.names)), "a tensor was forwarded twice"
    return {param.name: param.value for param in sender.params}


@pytest.fixture(scope="module")
def qwen4_pair():
    """Qwen4's tiny composite and its text tower with the composite's own weights, each under single-process EP."""
    torch.manual_seed(0)
    composite = tiny_family_model(TINY_MOE_VLM_FAMILIES["qwen4_moe"]).to(torch.bfloat16)
    tower = Qwen4MoeForCausalLM(text_config(composite.config)).to(torch.bfloat16)
    tower.model.load_state_dict(composite.model.language_model.state_dict())
    tower.lm_head.load_state_dict(composite.lm_head.state_dict())
    for model in (composite, tower):
        apply_ep_layers(model, single_process_ep_config())
    return composite, tower


def test_the_towers_push_sends_the_composites_text_tower_name_for_name(qwen4_pair):
    composite, tower = qwen4_pair
    reference = _pushed(composite)
    tower_names = {name for name in reference if not name.startswith(_VISION)}
    assert any(name.startswith(_TOWER) for name in tower_names), "premise: the composite pushes its tower prefixed"
    assert any(".mlp.experts." in name for name in tower_names), "premise: the experts ride the push"

    spelled = _pushed(tower, resolve_served_spelling(tower.config, "vllm"))
    assert set(spelled) == tower_names
    for name, value in spelled.items():
        assert torch.equal(value, reference[name]), f"{name} differs from the composite's push"


def test_unspelled_the_towers_push_misses_every_name_the_composite_loads(qwen4_pair):
    """The negative control: the tower's own names are not the ones the composite's server loads."""
    composite, tower = qwen4_pair
    reference = _pushed(composite)
    assert not set(_pushed(tower)) & {name for name in reference if name.startswith(_TOWER)}


def test_only_a_composite_served_tower_is_spelled_and_only_on_its_engine():
    composite = _composite("qwen4_moe")
    tower = text_config(composite)
    spell = resolve_served_spelling(tower, "vllm")
    assert spell("model.layers.0.self_attn.q_proj.weight") == f"{_TOWER}layers.0.self_attn.q_proj.weight"
    assert spell("lm_head.weight") == "lm_head.weight"
    assert resolve_served_spelling(composite, "vllm") is None, "the composite pushes its own names"
    assert resolve_served_spelling(tower, "sglang") is None
    assert resolve_served_spelling(text_config(_composite("qwen4_exp")), "vllm") is None, "Flash-Next's own text class"
    assert resolve_served_spelling(None, "vllm") is None


def test_each_engine_lists_the_composite_served_towers_a_run_validated():
    """Pinned: a tower added here pushes spelled as its composite, which only a GPU row shows it takes."""
    assert {"qwen4_moe_text"} == VLLMWeightSyncClient.COMPOSITE_SERVED_TOWERS
    assert frozenset() == SGLangWeightSyncClient.COMPOSITE_SERVED_TOWERS
    for backend in rollout_backends():
        client_cls = resolve_weight_sync_client(backend)
        for tower in client_cls.COMPOSITE_SERVED_TOWERS:
            spec = find_moe_family_spec(tower)
            assert spec is not None and len(spec.model_types) > 1, f"{tower}: no family spec with a composite"
            assert tower not in client_cls.UNSERVABLE_MODEL_TYPES, f"{tower} is listed unservable on {backend}"


@pytest.mark.parametrize("text_only", [True, False], ids=["text_only", "composite"])
def test_a_validated_push_of_qwen4_passes_the_vllm_gate(text_only):
    composite = _composite("qwen4_moe")
    reject_unsyncable_config(composite, "vllm", text_only_model=text_only, validated_composite_push=True)
    reject_unsyncable_config(text_config(composite), "vllm", validated_composite_push=True)


@pytest.mark.parametrize("config", ["composite", "tower"])
def test_a_trainer_no_run_validated_is_refused_qwen4_on_vllm(config):
    """The default a new on-policy trainer inherits, until a run shows its push spells the composite's names."""
    composite = _composite("qwen4_moe")
    with pytest.raises(ValueError, match=_UNVALIDATED):
        reject_unsyncable_config(composite if config == "composite" else text_config(composite), "vllm")


@pytest.mark.parametrize("validated", [True, False], ids=["environment", "engine_adapter_export"])
def test_rollout_adapter_sync_of_qwen4_is_refused_for_its_adapter_names(validated):
    """The adapter export tool reaches the gate under adapter sync with no trainer, so the adapter reason comes first."""
    with pytest.raises(ValueError, match="rollout_adapter_sync publishes the adapters under the tower's own"):
        reject_unsyncable_config(
            _composite("qwen4_moe"),
            "vllm",
            adapter_sync=True,
            text_only_model=True,
            validated_composite_push=validated,
        )


@pytest.mark.parametrize("text_only", [True, False], ids=["text_only", "composite"])
def test_sglang_still_refuses_qwen4(text_only):
    with pytest.raises(ValueError, match="registers no qwen4_moe model class"):
        reject_unsyncable_config(
            _composite("qwen4_moe"), "sglang", text_only_model=text_only, validated_composite_push=True
        )


@pytest.mark.parametrize("family", ["qwen4_exp", "qwen3_5_moe"])
@pytest.mark.parametrize("backend", rollout_backends())
def test_a_text_only_load_of_any_other_composite_is_refused(family, backend):
    """Flash-Next shares Qwen4's family spec and its composite trains, so its text-only push has no row."""
    composite = _composite(family)
    with pytest.raises(ValueError, match=_LANDS_NOWHERE):
        reject_unsyncable_config(composite, backend, text_only_model=True, validated_composite_push=True)
    reject_unsyncable_config(composite, backend, validated_composite_push=True)


@pytest.mark.parametrize("backend", rollout_backends())
def test_text_only_model_on_a_checkpoint_with_no_composite_stays_refused(backend):
    """Only a composite-served tower takes the knob. A text checkpoint has no tower to take and no composite a push
    could miss, so its refusal says so rather than naming names that would land nowhere."""
    config = SimpleNamespace(model_type="qwen3", num_experts=0)
    with pytest.raises(ValueError, match="qwen3 checkpoint nests no text config") as refusal:
        reject_unsyncable_config(config, backend, text_only_model=True, validated_composite_push=True)
    assert _LANDS_NOWHERE not in str(refusal.value)
    reject_unsyncable_config(config, backend, validated_composite_push=True)


@pytest.mark.parametrize("backend", rollout_backends())
def test_an_unread_config_fails_closed_under_text_only_model(backend):
    """Nothing shows which tower the load builds, so its push could land nowhere."""
    with pytest.raises(ValueError, match="no rank could read the checkpoint's config.json"):
        reject_unsyncable_config(None, backend, text_only_model=True, validated_composite_push=True)
    reject_unsyncable_config(None, backend)


def _probed_gate(path, *, text_only: bool = True) -> None:
    """The environment script's order: the real checkpoint probe, then its gate."""
    config, _ = probe_checkpoint(str(path))
    reject_unsyncable_config(
        config,
        "vllm",
        text_only_model=text_only,
        validated_composite_push=DistributedAsyncEnvironmentalGRPOTrainer.VALIDATED_COMPOSITE_PUSH,
    )


def _write_config(directory, config: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config))


def _without_model_type(config: dict) -> dict:
    config.pop("model_type")
    return config


@pytest.mark.parametrize(
    "checkpoint",
    ["corrupt_config_json", "no_config_json", "config_without_model_type"],
)
def test_every_unreadable_local_checkpoint_fails_closed_under_text_only_model(tmp_path, checkpoint):
    if checkpoint == "corrupt_config_json":
        tmp_path.joinpath("config.json").write_text("{not json")
    elif checkpoint == "config_without_model_type":
        _write_config(tmp_path, _without_model_type(qwen4_moe_tiny_config().to_dict()))
    with pytest.raises(ValueError, match=_UNREAD):
        _probed_gate(tmp_path)


def test_a_hub_id_missing_from_the_offline_cache_fails_closed_under_text_only_model(monkeypatch, tmp_path):
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    with pytest.raises(ValueError, match=_UNREAD):
        _probed_gate("Qwen/Qwen4-35B-A3B-not-in-this-cache")


@pytest.mark.parametrize("spelling", ["trailing_slash", "symlink"])
def test_another_path_to_the_release_takes_the_same_verdict_and_spelling(tmp_path, spelling):
    _write_config(tmp_path / "release", qwen4_moe_tiny_config().to_dict())
    path = f"{tmp_path / 'release'}/"
    if spelling == "symlink":
        os.symlink(tmp_path / "release", tmp_path / "snapshot")
        path = tmp_path / "snapshot"
    _probed_gate(path)
    config, _ = probe_checkpoint(str(path))
    spell = resolve_served_spelling(text_config(config), "vllm")
    assert spell("model.layers.0.mlp.gate.weight") == f"{_TOWER}layers.0.mlp.gate.weight"


@pytest.mark.parametrize("text_only", [True, False], ids=["text_only", "plain"])
def test_a_text_export_is_admitted_and_pushes_spelled(tmp_path, text_only):
    """A resume, or a run from Halo's own Qwen4 export, loads the tower at the root, which the server still holds
    inside the composite."""
    _write_config(tmp_path, text_config(qwen4_moe_tiny_config()).to_dict())
    _probed_gate(tmp_path, text_only=text_only)
    config, _ = probe_checkpoint(str(tmp_path))
    assert config.model_type == "qwen4_moe_text" and resolve_served_spelling(config, "vllm") is not None


def _text_config_without_model_type(config: dict) -> dict:
    config["text_config"].pop("model_type")
    return config


def _text_config_naming_flash_next(config: dict) -> dict:
    config["text_config"]["model_type"] = "qwen4_exp_text"
    return config


@pytest.mark.parametrize(
    "edit",
    [lambda config: config, _text_config_without_model_type, _text_config_naming_flash_next],
    ids=["release", "text_config_without_model_type", "text_config_naming_flash_next"],
)
def test_a_text_only_accept_builds_a_tower_whose_push_is_spelled(tmp_path, edit):
    """Whatever the composite's text config says of itself, the gate and the push read one tower."""
    _write_config(tmp_path, edit(qwen4_moe_tiny_config().to_dict()))
    config, _ = probe_checkpoint(str(tmp_path))
    try:
        _probed_gate(tmp_path)
    except ValueError as refusal:
        assert _LANDS_NOWHERE in str(refusal) or _UNREAD in str(refusal)
        return
    built = resolve_auto_model_class(config, text_only=True).from_config(resolve_text_only_config(config))
    assert resolve_served_spelling(built.config, "vllm") is not None, (
        f"the gate admitted {config.model_type} text-only, and the {type(built).__name__} it builds pushes unspelled"
    )


@pytest.fixture(scope="module")
def qwen4_policy():
    torch.manual_seed(0)
    model = Qwen4MoeForCausalLM(text_config(_composite("qwen4_moe"))).to(torch.bfloat16)
    apply_ep_layers(model, single_process_ep_config())
    return model


def _pushed_by_the_trainer(model) -> dict[str, torch.Tensor]:
    trainer = SimpleNamespace(
        model=model,
        parallelism_config=SimpleNamespace(is_tp_mode=False, has_ep_group=False, is_expert_tp_mode=False),
        accelerator=SimpleNamespace(is_main_process=True),
        state=SimpleNamespace(global_step=0),
        _get_tp_rank=lambda: 0,
    )
    sender = RecordingSender(keep_values=True)
    sync_trainer_weights(trainer, sender, backend="vllm")
    return {param.name: param.value for param in sender.params}


def test_a_lora_policy_pushes_its_folds_under_the_composites_names(qwen4_policy):
    lora = get_peft_model(
        qwen4_policy, LoraConfig(target_modules=["q_proj", "in_proj_qkv"], r=2, init_lora_weights=False)
    )
    try:
        pushed = _pushed_by_the_trainer(lora)
        assert pushed and all(name.startswith((_TOWER, "lm_head.")) for name in pushed), sorted(pushed)[:5]
        base = qwen4_policy.model.layers[3].self_attn.q_proj.base_layer.weight
        assert not torch.equal(pushed[f"{_TOWER}layers.3.self_attn.q_proj.weight"], base), "the push sent the base"
    finally:
        lora.unload()


def test_a_wrapped_policy_pushes_under_the_composites_names(qwen4_policy):
    """A framework wrapper (DataParallel here, as accelerate's DDP) holds the config on the module it wraps."""
    pushed = _pushed_by_the_trainer(torch.nn.DataParallel(qwen4_policy))
    assert pushed and all(name.startswith((_TOWER, "lm_head.")) for name in pushed), sorted(pushed)[:5]


@pytest.fixture(scope="module")
def qwen4_tower():
    model = Qwen4MoeForCausalLM(text_config(_composite("qwen4_moe")))
    apply_ep_layers(model, single_process_ep_config())
    return model


def test_the_construction_gate_admits_the_tower_for_a_validated_push_alone(qwen4_tower):
    reject_unsyncable_model(qwen4_tower, "vllm", validated_composite_push=True)
    with pytest.raises(ValueError, match=_UNVALIDATED):
        reject_unsyncable_model(qwen4_tower, "vllm")
    with pytest.raises(ValueError, match="rollout_adapter_sync publishes"):
        reject_unsyncable_model(qwen4_tower, "vllm", adapter_sync=True, validated_composite_push=True)


@pytest.mark.parametrize(
    "trainer_cls",
    [DistributedAsyncEnvironmentalGRPOTrainer, DistributedOnlineGRPOTrainer, DistributedSDPGTrainer],
    ids=["environment", "online", "sdpg"],
)
def test_each_on_policy_trainer_hands_the_construction_gate_a_validated_push(monkeypatch, trainer_cls):
    handed = []
    monkeypatch.setattr(
        on_policy, "reject_unsyncable_model", lambda *args, **kwargs: handed.append(kwargs["validated_composite_push"])
    )
    host = object.__new__(trainer_cls)
    for step in (
        "_configure_distributed_modes",
        "_validate_held_reference_model",
        "_reject_unreproducible_chunked_head",
        "_loss_logits_width",
        "_install_weight_sync",
        "_disable_dropout_for_onpolicy",
    ):
        setattr(host, step, lambda: None)
    host._verify_full_logits_fit = lambda width: None
    host.model, host._rollout_backend = None, "vllm"
    host._finish_on_policy_init()
    assert handed == [True]


def _online_host(trainer_cls, model, sender) -> DistributedOnlineGRPOTrainer:
    """An online trainer past construction as far as its push reads it; the first-push probe has run."""
    host = object.__new__(trainer_cls)
    host.model = model
    host.parallelism_config = SimpleNamespace(is_tp_mode=False, has_ep_group=False, is_expert_tp_mode=False)
    host.accelerator = SimpleNamespace(is_main_process=True)
    host.state = SimpleNamespace(global_step=0)
    host.vllm_generation = SimpleNamespace(vllm_client=sender)
    host.first_push_verified = True
    return host


@pytest.mark.parametrize("trainer_cls", [DistributedOnlineGRPOTrainer, DistributedSDPGTrainer], ids=["online", "sdpg"])
def test_online_grpos_push_sends_the_composites_names(qwen4_policy, trainer_cls):
    """TRL's sync goes through this method; an unspelled push would land nowhere on the composite's server."""
    sender = RecordingSender(keep_values=True)
    _online_host(trainer_cls, qwen4_policy, sender)._distributed_sync_weights()
    pushed = {param.name: param.value for param in sender.params}
    expected = _pushed(qwen4_policy, resolve_served_spelling(qwen4_policy.config, "vllm"))
    assert pushed.keys() == expected.keys() and all(name.startswith((_TOWER, "lm_head.")) for name in pushed)
    for name, value in pushed.items():
        assert torch.equal(value, expected[name]), f"{name} differs from the spelled push"


@pytest.mark.parametrize("trainer_cls", [DistributedOnlineGRPOTrainer, DistributedSDPGTrainer], ids=["online", "sdpg"])
def test_every_online_push_is_spelled_the_first_included(monkeypatch, qwen4_policy, trainer_cls):
    """A resumed run's first push carries the checkpoint's weights, which the server holds only once that push lands."""
    monkeypatch.setenv("HALO_WEIGHT_SYNC_PARITY_PROBE", "off")
    sender = RecordingSender()
    host = _online_host(trainer_cls, qwen4_policy, sender)
    host.first_push_verified = False
    for _ in range(2):
        host._distributed_sync_weights()
    assert host.first_push_verified, "premise: the first push went through the parity probe's first-push path"
    assert sender.names == 2 * list(_pushed(qwen4_policy, resolve_served_spelling(qwen4_policy.config, "vllm")))


@pytest.mark.parametrize("family", [family for family in syncable_moe_families() if family != "qwen4_moe_text"])
def test_online_grpos_push_of_every_other_tower_keeps_its_own_names(family):
    """The online push renames no tower its engine serves directly, Flash-Next's among them, which shares Qwen4's
    family spec and classes."""
    model = ep_model(family)
    sender = RecordingSender(keep_values=True)
    _online_host(DistributedOnlineGRPOTrainer, model, sender)._distributed_sync_weights()
    expected = pushed_values(model)
    assert sender.names == list(expected)
    assert all(torch.equal(param.value, expected[param.name]) for param in sender.params)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
