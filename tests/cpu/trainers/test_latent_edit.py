"""Theta packing and the latent-edit recipe dispatch."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest


def test_theta_adapter_module_roundtrip_keys():
    import json  # noqa: PLC0415
    from tempfile import TemporaryDirectory  # noqa: PLC0415

    import torch  # noqa: PLC0415

    from halo.checkpoint.tools.delta_lora import load_adapter_config, write_theta_adapter  # noqa: PLC0415
    from halo.models.latent_adapter import (  # noqa: PLC0415
        DEFAULT_LAPE_EMBED_MODEL,
        DEFAULT_THETA_REPO,
        AdapterWeightModule,
        match_tensor_scales,
        pack_state_for_theta,
        packing_density,
        packing_report,
        packing_token_count,
        relative_frobenius_error,
        should_transpose_for_theta,
        state_cosine,
        unpack_state_from_theta,
    )
    from halo.trainers.latent_edit import DEFAULT_PREFERRED_PASSES, DEFAULT_PREFERRED_STEPS  # noqa: PLC0415

    assert "theta-200M" in DEFAULT_THETA_REPO
    assert "Qwen3-Embedding" in DEFAULT_LAPE_EMBED_MODEL
    assert DEFAULT_PREFERRED_STEPS == 320
    assert DEFAULT_PREFERRED_PASSES == 4
    state = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(8, 16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(16, 8),
    }
    module = AdapterWeightModule(state)
    got = module.state_dict()
    assert set(got) == set(state)
    assert relative_frobenius_error(state, got) == 0.0
    try:
        relative_frobenius_error(state, {})
        raise AssertionError("expected KeyError for missing decoded key")
    except KeyError:
        pass
    with TemporaryDirectory() as td:
        seed = Path(td)
        (seed / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 16}) + "\n")
        cfg = load_adapter_config(seed)
        assert cfg["r"] == 8

    # Skinny lora_B must transpose; wide lora_A must not. Pack/unpack is lossless.
    lora_a = torch.randn(8, 1024)
    lora_b = torch.randn(1024, 8)
    assert should_transpose_for_theta(lora_a) is False
    assert should_transpose_for_theta(lora_b) is True
    assert packing_density(lora_b) < 0.05
    packed_one = lora_b.T.contiguous()
    assert packing_density(packed_one) == 1.0
    assert packing_token_count(lora_b) > packing_token_count(packed_one) * 10
    full = {
        "a": lora_a,
        "b": lora_b,
    }
    packed, flags = pack_state_for_theta(full)
    assert flags["a"] is False and flags["b"] is True
    assert tuple(packed["b"].shape) == (8, 1024)
    restored = unpack_state_from_theta(packed, flags)
    assert torch.equal(restored["a"], lora_a)
    assert torch.equal(restored["b"], lora_b)
    report = packing_report(full, packed, flags)
    assert report["n_transposed"] == 1
    assert report["tokens_after"] < report["tokens_before"]
    scaled = match_tensor_scales(full, {k: 3.0 * v for k, v in full.items()})
    assert abs(relative_frobenius_error(full, scaled)) < 1e-5
    assert abs(state_cosine(full, scaled) - 1.0) < 1e-5
    with TemporaryDirectory() as td:
        cfg = {"r": 8, "lora_alpha": 16}
        first = write_theta_adapter(full, out_dir=Path(td) / "leaf", adapter_config=cfg)
        assert (first / "adapter_model.safetensors").is_file()
        write_theta_adapter(full, out_dir=first, adapter_config=cfg, overwrite=True)


def test_gd_budget_defaults_agree():
    from halo.trainers.latent_edit import (  # noqa: PLC0415
        DEFAULT_EDIT_STEPS,
        DEFAULT_PREFERRED_LR,
        DEFAULT_PREFERRED_SEED,
        DEFAULT_PREFERRED_STEPS,
        THETA_LATENT_EDIT,
        THETA_LATENT_EDIT_GD_MATCHED,
        THETA_LATENT_RECIPES,
    )
    from halo.trainers.lora_edit import GD_LR, GD_MAX_STEPS, GD_SEED, train_gd_leaf  # noqa: PLC0415

    params = inspect.signature(train_gd_leaf).parameters
    budget = tuple(params[name].default for name in ("max_steps", "lr", "seed"))
    assert budget == (GD_MAX_STEPS, GD_LR, GD_SEED)
    assert budget == (DEFAULT_PREFERRED_STEPS, DEFAULT_PREFERRED_LR, DEFAULT_PREFERRED_SEED)
    assert budget[0] == DEFAULT_EDIT_STEPS
    assert THETA_LATENT_RECIPES == (THETA_LATENT_EDIT, THETA_LATENT_EDIT_GD_MATCHED)


def test_latent_recipe_routes_the_edit_and_the_roundtrip(monkeypatch):
    from halo.trainers import latent_edit  # noqa: PLC0415

    calls: list[tuple[str, dict]] = []

    def fake(name):
        def export(**kwargs):
            calls.append((name, kwargs))
            return {"adapter_out": f"runs/{name}", "energy": {"verdict": "theta"}, "gate": {"ok": True}}

        return export

    monkeypatch.setattr(latent_edit, "export_theta_latent_edit", fake("edit"))
    monkeypatch.setattr(latent_edit, "export_theta_lora", fake("roundtrip"))
    common = {
        "work_dir": "runs/leaf",
        "seed_adapter": "adapters/seed",
        "base_model": "Qwen/Qwen3-0.6B",
        "train_data": "data/train.jsonl",
    }
    patch = latent_edit.export_latent_recipe(**common)
    name, kwargs = calls[-1]
    assert (name, patch["delta_lora"]) == ("edit", "runs/edit")
    assert kwargs["prescale"] == latent_edit.DEFAULT_PRESCALE
    assert kwargs["lr"] == latent_edit.DEFAULT_EDIT_LR
    assert kwargs["steps"] == latent_edit.DEFAULT_PREFERRED_STEPS
    assert kwargs["train_data"] == "data/train.jsonl"
    assert "description" not in kwargs and "condition_on_description" not in kwargs
    assert kwargs["train_on_completions_only"] is False
    assert kwargs["gd_leaf_config"] is False

    latent_edit.export_latent_recipe(**common, recipe=latent_edit.THETA_LATENT_EDIT_GD_MATCHED)
    name, kwargs = calls[-1]
    assert name == "edit"
    assert kwargs["train_on_completions_only"] is True
    assert kwargs["gd_leaf_config"] is True

    latent_edit.export_latent_recipe(**common, train_on_completions_only=True)
    _, kwargs = calls[-1]
    assert kwargs["train_on_completions_only"] is True
    assert kwargs["gd_leaf_config"] is False

    latent_edit.export_latent_recipe(**common, gd_leaf_config=True)
    _, kwargs = calls[-1]
    assert kwargs["train_on_completions_only"] is False
    assert kwargs["gd_leaf_config"] is True

    latent_edit.export_latent_recipe(
        **common, recipe=latent_edit.THETA_ROUNDTRIP, description="Be concise", preferred_steps=0
    )
    name, kwargs = calls[-1]
    assert name == "roundtrip" and kwargs["preferred_steps"] == 0
    assert kwargs["description"] == "Be concise"
    assert kwargs["condition_on_description"] is True
    try:
        latent_edit.export_latent_recipe(**common, recipe="decode")
        raise AssertionError("expected ValueError for an unknown recipe")
    except ValueError as exc:
        message = str(exc)
    for name in (*latent_edit.THETA_LATENT_RECIPES, latent_edit.THETA_ROUNDTRIP):
        assert name in message, message


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
