"""Residual and GD leaf write. Their tree module is imported only where torch is installed."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(_SRC))

from halo_pers.tree.update import EDITOR, GD, THETA, LeafContext, update_leaf  # noqa: E402


def _ctx(method: str = "residual") -> LeafContext:
    return LeafContext(
        branch_path=("0",),
        parent_adapters=("adapters/shared",),
        task_batch="data/train_u1.jsonl",
        base_model="Qwen/Qwen3-0.6B",
        method=method,
        user_adapter="adapters/u1",
        work_dir="runs/leaf",
        train_data="data/train_u1.jsonl",
    )


def test_residual_gate():
    patch = update_leaf(
        _ctx(),
        writer=lambda ctx: {
            "delta_lora": "runs/residual",
            "energy": {"kept_weighted_at": {"16": 0.91}},
        },
    )
    assert patch.accepted is True
    assert patch.delta_lora == "runs/residual"
    assert patch.gate["kept"] == 0.91

    refused = update_leaf(
        _ctx(),
        writer=lambda ctx: {
            "delta_lora": "runs/residual",
            "energy": {"kept_weighted_at": {"16": 0.2}},
        },
    )
    assert refused.accepted is False


def test_gd_leaf_writer():
    patch = update_leaf(
        _ctx(GD),
        writer=lambda ctx: {
            "delta_lora": "runs/gd_leaf",
            "energy": None,
            "gate": {"ok": True, "reason": "gd_trained"},
        },
    )
    assert patch.method == GD
    assert patch.accepted is True
    assert patch.delta_lora == "runs/gd_leaf"


def test_gd_budget_defaults_agree():
    import inspect  # noqa: PLC0415

    from halo_pers.tree import theta_edit, theta_lora  # noqa: PLC0415
    from halo_pers.tree import update as update_mod  # noqa: PLC0415
    from halo_pers.tree.gd import train_gd_leaf  # noqa: PLC0415

    params = inspect.signature(train_gd_leaf).parameters
    budget = tuple(params[name].default for name in ("max_steps", "lr", "seed"))
    ctx = _ctx(GD)
    assert budget == (ctx.max_steps, ctx.lr, ctx.seed)
    assert budget == (
        theta_lora.DEFAULT_PREFERRED_STEPS,
        theta_lora.DEFAULT_PREFERRED_LR,
        theta_lora.DEFAULT_PREFERRED_SEED,
    )
    assert budget[0] == theta_edit.DEFAULT_EDIT_STEPS
    assert update_mod.THETA_LATENT_EDIT is theta_edit.THETA_LATENT_EDIT
    assert update_mod.THETA_LATENT_RECIPES is theta_edit.THETA_LATENT_RECIPES
    assert update_mod.THETA_LATENT_RECIPES == (
        theta_edit.THETA_LATENT_EDIT,
        theta_edit.THETA_LATENT_EDIT_GD_MATCHED,
    )


def test_gd_leaf_recipe_constants_match_halo_yaml():
    import yaml  # noqa: PLC0415
    from halo_pers.tree.gd import (  # noqa: PLC0415
        GD_ASSISTANT_TEMPLATE,
        GD_LORA_ALPHA,
        GD_LORA_DROPOUT,
        GD_LR,
        GD_MAX_LENGTH,
        GD_MAX_STEPS,
        GD_SEED,
        GD_WARMUP_STEPS,
    )

    cfg = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs" / "cw-stb-u-leaf-halo-modal.yaml").read_text()
    )
    assert cfg["assistant_message_template"] == GD_ASSISTANT_TEMPLATE
    assert cfg["lora_alpha"] == GD_LORA_ALPHA
    assert cfg["lora_dropout"] == GD_LORA_DROPOUT
    assert cfg["train_on_completions_only"] is True
    assert cfg["max_steps"] == GD_MAX_STEPS
    assert cfg["warmup_steps"] == GD_WARMUP_STEPS
    assert cfg["max_length"] == GD_MAX_LENGTH
    assert cfg["learning_rate"] == GD_LR
    assert cfg["seed"] == GD_SEED


def test_editor_leaf_writer():
    patch = update_leaf(
        _ctx(EDITOR),
        writer=lambda ctx: {
            "delta_lora": "runs/editor_leaf",
            "energy": {"delta_norm": 1.2, "verdict": "editor"},
            "gate": {"ok": True, "reason": "editor_inferred"},
        },
    )
    assert patch.method == EDITOR
    assert patch.accepted is True
    assert patch.delta_lora == "runs/editor_leaf"
    assert patch.energy["verdict"] == "editor"


def test_theta_leaf_writer():
    from halo_pers.tree.theta_lora import (  # noqa: PLC0415
        DEFAULT_PREFERRED_LR,
        DEFAULT_PREFERRED_PASSES,
        DEFAULT_PREFERRED_STEPS,
        DEFAULT_REFINE_STEPS,
    )

    ctx = _ctx(THETA)
    assert ctx.theta_preferred_steps == DEFAULT_PREFERRED_STEPS
    assert ctx.theta_preferred_passes == DEFAULT_PREFERRED_PASSES
    assert ctx.theta_preferred_lr == DEFAULT_PREFERRED_LR
    assert ctx.theta_refine_steps == DEFAULT_REFINE_STEPS
    patch = update_leaf(
        ctx,
        writer=lambda c: {
            "delta_lora": "runs/theta_leaf",
            "energy": {"delta_norm": 2.0, "verdict": "theta", "rel_frobenius_vs_seed": 0.1},
            "gate": {"ok": True, "reason": "theta_decoded"},
        },
    )
    assert patch.method == THETA
    assert patch.accepted is True
    assert patch.delta_lora == "runs/theta_leaf"
    assert patch.energy["verdict"] == "theta"


def test_theta_writer_routes_recipe():
    from halo_pers.tree import update  # noqa: PLC0415
    from halo_pers.tree.theta_edit import DEFAULT_EDIT_LR, DEFAULT_PRESCALE  # noqa: PLC0415

    calls: list[tuple[str, dict]] = []

    def fake(name):
        def export(**kwargs):
            calls.append((name, kwargs))
            return {"adapter_out": f"runs/{name}", "energy": {"verdict": "theta"}, "gate": {"ok": True}}

        return export

    saved = update.export_theta_latent_edit, update.export_theta_lora
    update.export_theta_latent_edit, update.export_theta_lora = fake("edit"), fake("roundtrip")
    try:
        ctx = _ctx(THETA)
        assert ctx.theta_recipe == update.THETA_LATENT_EDIT
        patch = update_leaf(ctx)
        name, kwargs = calls[-1]
        assert (name, patch.delta_lora) == ("edit", "runs/edit")
        assert kwargs["prescale"] == DEFAULT_PRESCALE and kwargs["lr"] == DEFAULT_EDIT_LR
        assert kwargs["steps"] == ctx.theta_preferred_steps
        assert kwargs["train_data"] == "data/train_u1.jsonl"
        assert "description" not in kwargs and "condition_on_description" not in kwargs
        assert kwargs["train_on_completions_only"] is False
        assert kwargs["gd_leaf_config"] is False

        update_leaf(replace(ctx, theta_recipe=update.THETA_LATENT_EDIT_GD_MATCHED))
        name, kwargs = calls[-1]
        assert name == "edit"
        assert kwargs["train_on_completions_only"] is True
        assert kwargs["gd_leaf_config"] is True

        update_leaf(replace(ctx, theta_train_on_completions_only=True))
        _, kwargs = calls[-1]
        assert kwargs["train_on_completions_only"] is True
        assert kwargs["gd_leaf_config"] is False

        update_leaf(replace(ctx, theta_gd_leaf_config=True))
        _, kwargs = calls[-1]
        assert kwargs["train_on_completions_only"] is False
        assert kwargs["gd_leaf_config"] is True

        update_leaf(replace(ctx, theta_recipe=update.THETA_ROUNDTRIP, theta_preferred_steps=0))
        name, kwargs = calls[-1]
        assert name == "roundtrip" and kwargs["preferred_steps"] == 0
        assert kwargs["condition_on_description"] is True
        try:
            update_leaf(replace(ctx, theta_recipe="decode"))
            raise AssertionError("expected ValueError for an unknown theta_recipe")
        except ValueError as exc:
            message = str(exc)
        for name in (*update.THETA_LATENT_RECIPES, update.THETA_ROUNDTRIP):
            assert name in message, message
    finally:
        update.export_theta_latent_edit, update.export_theta_lora = saved


def test_lora_products_and_seed_similarity():
    import torch  # noqa: PLC0415
    from halo_pers.tree.editor import lora_products  # noqa: PLC0415
    from halo_pers.tree.sft_edit import peft_param_name, seed_similarity  # noqa: PLC0415

    torch.manual_seed(0)
    prefix = "base_model.model.model.layers.0.self_attn.q_proj"
    lora_a, lora_b = torch.randn(8, 64), torch.randn(32, 8)
    state = {f"{prefix}.lora_A.weight": lora_a, f"{prefix}.lora_B.weight": lora_b}
    products = lora_products(state, {"r": 8, "lora_alpha": 16})
    assert set(products) == {prefix}
    assert torch.allclose(products[prefix], 2 * lora_b @ lora_a)
    rs = lora_products(state, {"r": 8, "lora_alpha": 8, "use_rslora": True})[prefix]
    assert torch.allclose(rs, 8**0.5 * (lora_b @ lora_a), atol=1e-5)

    cfg = {"r": 8, "lora_alpha": 8}
    resplit = {f"{prefix}.lora_A.weight": 10 * lora_a, f"{prefix}.lora_B.weight": lora_b / 10}
    sim = seed_similarity(state, resplit, cfg)
    assert abs(sim["product_cosine"] - 1.0) < 1e-5 and abs(sim["product_norm_ratio"] - 1.0) < 1e-5
    assert sim["factor_cosine"] < 0.9
    flipped = seed_similarity(state, {k: -v if "lora_B" in k else v for k, v in state.items()}, cfg)
    assert abs(flipped["product_cosine"] + 1.0) < 1e-5

    assert peft_param_name(f"{prefix}.lora_B.weight") == f"{prefix}.lora_B.default.weight"
    try:
        peft_param_name(f"{prefix}.base_layer.weight")
        raise AssertionError("expected ValueError for a non-LoRA key")
    except ValueError:
        pass


def test_sft_texts_skips_blank_rows():
    import json  # noqa: PLC0415
    from tempfile import TemporaryDirectory  # noqa: PLC0415

    from halo_pers.tree.gd import sft_texts  # noqa: PLC0415

    class Tokenizer:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
            assert (tokenize, add_generation_prompt, enable_thinking) == (False, False, False)
            return "|".join(m["content"] for m in messages)

    rows = [{"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]}]
    with TemporaryDirectory() as td:
        path = Path(td) / "train.jsonl"
        path.write_text(json.dumps(rows[0]) + "\n\n" + json.dumps(rows[0]) + "\n")
        assert sft_texts(path, Tokenizer()) == ["q1|a1", "q1|a1"]


def test_factor_edit_matches_adam_on_peft_factors():
    """The factor edit is plain Adam on the LoRA factors: eval mode, loss on every token, GD schedule."""
    import json  # noqa: PLC0415
    from tempfile import TemporaryDirectory  # noqa: PLC0415

    import torch  # noqa: PLC0415
    from halo_pers.tree.gd import GD_SEED, GD_WARMUP_STEPS  # noqa: PLC0415
    from halo_pers.tree.sft_edit import export_factor_edit  # noqa: PLC0415
    from halo_pers.tree.theta_lora import load_adapter_state  # noqa: PLC0415
    from peft import LoraConfig, PeftModel, get_peft_model  # noqa: PLC0415
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        PreTrainedTokenizerFast,
        Qwen3Config,
        Qwen3ForCausalLM,
        get_cosine_schedule_with_warmup,
    )

    steps, lr = 10, 3e-3
    rows = [
        {
            "messages": [
                {"role": "user", "content": f"question {i} about tea"},
                {"role": "assistant", "content": f"answer {i}"},
            ]
        }
        for i in range(3)
    ]
    with TemporaryDirectory() as td:
        root = Path(td)
        data = root / "train.jsonl"
        data.write_text("".join(json.dumps(r) + "\n" for r in rows))
        bpe = Tokenizer(models.BPE())
        bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        bpe.decoder = decoders.ByteLevel()
        bpe.train_from_iterator(
            [m["content"] for r in rows for m in r["messages"]],
            trainers.BpeTrainer(vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()),
        )
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=bpe, eos_token="answer")
        tokenizer.chat_template = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
        merged = root / "merged"
        torch.manual_seed(0)
        lm = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=len(tokenizer),
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
            )
        )
        lm.save_pretrained(merged)
        tokenizer.save_pretrained(merged)
        peft_lm = get_peft_model(
            lm, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.5, target_modules=["q_proj", "down_proj"])
        )
        for name, param in peft_lm.named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(param, std=0.05)
        seed_dir = root / "seed"
        peft_lm.save_pretrained(seed_dir)

        meta = export_factor_edit(
            work_dir=root / "edit",
            seed_adapter=seed_dir,
            merged_shared=merged,
            train_data=data,
            steps=steps,
            lr=lr,
            device="cpu",
        )
        edited = load_adapter_state(Path(meta["adapter_out"]))

        ref = PeftModel.from_pretrained(
            Qwen3ForCausalLM.from_pretrained(merged, torch_dtype=torch.bfloat16), str(seed_dir), is_trainable=True
        )
        ref.eval()
        factors = [p for n, p in ref.named_parameters() if "lora_" in n]
        optimizer = torch.optim.Adam(factors, lr=lr)
        schedule = get_cosine_schedule_with_warmup(optimizer, GD_WARMUP_STEPS, steps)
        texts = [tokenizer.apply_chat_template(r["messages"], tokenize=False) for r in rows]
        generator = torch.Generator().manual_seed(GD_SEED)
        order: list[int] = []
        for _ in range(steps):
            if not order:
                order = torch.randperm(len(texts), generator=generator).tolist()
            ids = tokenizer(texts[order.pop()], return_tensors="pt").input_ids
            loss = ref(input_ids=ids, labels=ids).loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        live = dict(ref.named_parameters())
        seed = load_adapter_state(seed_dir)

    assert meta["loss_log"][0]["product_norm"] > 0
    for key, value in edited.items():
        reference = live[key.replace(".lora_A.", ".lora_A.default.").replace(".lora_B.", ".lora_B.default.")]
        assert not torch.equal(value, seed[key])
        torch.testing.assert_close(value.float(), reference.detach().float(), atol=1e-5, rtol=1e-4)


def test_theta_adapter_module_roundtrip_keys():
    import json  # noqa: PLC0415
    from tempfile import TemporaryDirectory  # noqa: PLC0415

    import torch  # noqa: PLC0415
    from halo_pers.tree.editor import DEFAULT_BASE_MODEL as EDITOR_BASE_MODEL  # noqa: PLC0415
    from halo_pers.tree.editor import frobenius_norm_state as editor_frobenius  # noqa: PLC0415
    from halo_pers.tree.theta_lora import (  # noqa: PLC0415
        DEFAULT_BASE_MODEL,
        DEFAULT_LAPE_EMBED_MODEL,
        DEFAULT_PREFERRED_PASSES,
        DEFAULT_PREFERRED_STEPS,
        DEFAULT_THETA_REPO,
        AdapterWeightModule,
        frobenius_norm_state,
        load_adapter_config,
        match_tensor_scales,
        pack_state_for_theta,
        packing_density,
        packing_report,
        packing_token_count,
        relative_frobenius_error,
        should_transpose_for_theta,
        state_cosine,
        unpack_state_from_theta,
        write_theta_adapter,
    )

    assert "theta-200M" in DEFAULT_THETA_REPO
    assert "Qwen3-Embedding" in DEFAULT_LAPE_EMBED_MODEL
    assert DEFAULT_PREFERRED_STEPS == 320
    assert DEFAULT_PREFERRED_PASSES == 4
    assert DEFAULT_BASE_MODEL is EDITOR_BASE_MODEL
    assert frobenius_norm_state is editor_frobenius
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


def test_lora_delta_norm_is_product_space():
    import torch  # noqa: PLC0415
    from halo_pers.tree.editor import frobenius_norm_state, lora_delta_norm  # noqa: PLC0415

    torch.manual_seed(0)
    prefix = "base_model.model.model.layers.0.self_attn.q_proj"
    lora_a = torch.randn(8, 64)
    lora_b = torch.randn(32, 8)
    state = {f"{prefix}.lora_A.weight": lora_a, f"{prefix}.lora_B.weight": lora_b}
    want = float((lora_b @ lora_a).norm())
    assert abs(lora_delta_norm(state, {"r": 8, "lora_alpha": 8}) - want) < 1e-3 * want
    assert abs(lora_delta_norm(state, {"r": 8, "lora_alpha": 16}) - 2 * want) < 2e-3 * want
    rs = lora_delta_norm(state, {"r": 8, "lora_alpha": 8, "use_rslora": True})
    assert abs(rs - want * 8**0.5) < 1e-3 * rs
    # Re-splitting the same product between the factors moves the factor norm, not ΔW.
    resplit = {f"{prefix}.lora_A.weight": 10 * lora_a, f"{prefix}.lora_B.weight": lora_b / 10}
    cfg = {"r": 8, "lora_alpha": 8}
    assert abs(lora_delta_norm(resplit, cfg) - want) < 1e-3 * want
    assert frobenius_norm_state(resplit) > 5 * frobenius_norm_state(state)


def test_lora_delta_norm_rejects_unpaired_factors():
    import pytest  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from halo_pers.tree.editor import lora_delta_norm  # noqa: PLC0415

    prefix = "base_model.model.model.layers.0.self_attn.q_proj"
    cfg = {"r": 8, "lora_alpha": 8}
    with pytest.raises(ValueError, match="matched lora_A/lora_B"):
        lora_delta_norm({}, cfg)
    with pytest.raises(ValueError, match="matched lora_A/lora_B"):
        lora_delta_norm({f"{prefix}.lora_A.weight": torch.randn(8, 64)}, cfg)
    with pytest.raises(ValueError, match="matched lora_A/lora_B"):
        lora_delta_norm(
            {
                f"{prefix}.lora_A.weight": torch.randn(8, 64),
                f"{prefix}.lora_B.weight": torch.randn(32, 8),
                f"{prefix.replace('q_proj', 'k_proj')}.lora_B.weight": torch.randn(32, 8),
            },
            cfg,
        )


def test_editor_module_imports():
    from tempfile import TemporaryDirectory  # noqa: PLC0415

    import torch  # noqa: PLC0415
    from halo_pers.tree.editor import (  # noqa: PLC0415
        DEFAULT_EDITOR_REPO,
        DEFAULT_LEAF_PATCH_STEPS,
        HUB_MODULE_IDS,
        LEAF_PATCH_KIND,
        MODULE_IDS,
        MODULE_SHAPES,
        RULE_PARAPHRASES,
        RULE_TYPE_IDS,
        USER_RULES,
        LeafPatchHypernetwork,
        RuleLoRAHypernetwork,
        default_leaf_patch_config,
        leaf_patch_examples,
        load_editor_checkpoint,
        predict_lora_state,
    )

    assert "hypernetwork-qwen3-0.6b" in DEFAULT_EDITOR_REPO
    assert DEFAULT_LEAF_PATCH_STEPS == 400
    assert RULE_TYPE_IDS["Persona"] == 4
    assert set(HUB_MODULE_IDS) == {"q_proj", "k_proj", "v_proj", "o_proj"}
    assert set(MODULE_IDS) == {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
    assert set(MODULE_SHAPES) == set(MODULE_IDS)
    assert set(USER_RULES) == {"u1", "u2"}
    examples = leaf_patch_examples({"u1": "adapters/u1-residual", "u2": "adapters/u2-residual"})
    assert [ex["user"] for ex in examples] == ["u1", "u2"]
    assert examples[0]["descriptions"] == list(RULE_PARAPHRASES["u1"])
    assert examples[0]["rule_type"] == USER_RULES["u1"]["rule_type"]
    cfg = {
        "embedding_dim": 384,
        "rule_type_embed_dim": 32,
        "layer_id_embed_dim": 16,
        "num_rule_types": 6,
        "num_layers": 4,
        "lora_rank": 16,
        "lora_a_cols": 1024,
        "lora_b_rows": 1024,
    }
    net = RuleLoRAHypernetwork(cfg)
    assert net.config["lora_rank"] == 16
    with TemporaryDirectory() as td:
        path = Path(td) / "ckpt.pt"
        torch.save({"state_dict": net.state_dict(), "config": net.config}, path)
        loaded = load_editor_checkpoint(path)
        assert loaded.config["lora_rank"] == 16

        leaf = LeafPatchHypernetwork(default_leaf_patch_config(rank=8))
        assert leaf.config["kind"] == LEAF_PATCH_KIND
        assert leaf.config["num_modules"] == 7
        assert set(leaf.heads_A) == set(MODULE_IDS)
        leaf_path = Path(td) / "leaf.pt"
        torch.save({"state_dict": leaf.state_dict(), "config": leaf.config}, leaf_path)
        loaded_leaf = load_editor_checkpoint(leaf_path)
        assert isinstance(loaded_leaf, LeafPatchHypernetwork)
        emb = torch.zeros(384)
        state = predict_lora_state(loaded_leaf, embedding=emb, rule_type="Persona", weight=0.9, num_layers=2)
        assert len(state) == 2 * 7 * 2  # layers × modules × (A,B)
        assert "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight" in state
        assert "base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight" in state
        assert "base_model.model.model.layers.1.mlp.down_proj.lora_B.weight" in state
        assert state["base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight"].shape == (8, 1024)
        assert state["base_model.model.model.layers.0.mlp.gate_proj.lora_B.weight"].shape == (3072, 8)
        assert state["base_model.model.model.layers.0.mlp.down_proj.lora_A.weight"].shape == (8, 3072)


if __name__ == "__main__":
    test_residual_gate()
    test_gd_leaf_writer()
    test_gd_budget_defaults_agree()
    test_editor_leaf_writer()
    test_theta_leaf_writer()
    test_theta_writer_routes_recipe()
    test_lora_products_and_seed_similarity()
    test_sft_texts_skips_blank_rows()
    test_factor_edit_matches_adam_on_peft_factors()
    test_theta_adapter_module_roundtrip_keys()
    test_editor_module_imports()
