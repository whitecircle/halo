"""LoRA factor edits, the continued SFT polish, and the hypernetwork."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from halo.checkpoint.tools.delta_lora import energy_gate
from halo.data.jsonl import write_jsonl
from halo.trainers import lora_edit
from halo.trainers.latent_edit import export_theta_latent_edit, probe_theta_dpo
from halo.trainers.lora_edit import dpo_pair_loss, export_factor_edit, optimize_edit


def test_energy_gate():
    # Per-matrix spectrum alone is not a gate input (Modal saw reason=missing).
    assert energy_gate({"model.layers.0.mlp.up_proj.weight": {"kept": 0.1}}).get("reason") == "missing"

    gate = energy_gate(
        {"kept_weighted_at": {"8": 0.85, "16": 0.87}, "verdict": "likely"},
        rank=16,
        min_kept=0.7,
    )
    assert gate["ok"] is True
    assert gate["kept"] == 0.87
    fail = energy_gate({"kept_weighted_at": {"16": 0.2}}, rank=16, min_kept=0.7)
    assert fail["ok"] is False


def test_dpo_beta_scales_the_gap_and_preserves_the_zero_kl_gradient():
    chosen = torch.tensor(-1.0, requires_grad=True)
    rejected = torch.tensor(-1.0, requires_grad=True)
    reference = torch.tensor(-5.0, requires_grad=True)
    loss = dpo_pair_loss(chosen, rejected, reference, torch.tensor(-2.0))
    loss.backward()
    assert chosen.grad.item() == -0.5
    assert rejected.grad.item() == 0.5
    assert reference.grad is None
    scaled = dpo_pair_loss(chosen, rejected, reference, torch.tensor(-2.0), beta=2.0, kl_beta=0.5)
    torch.testing.assert_close(scaled, torch.log1p(torch.exp(torch.tensor(-3.0))))


def test_dpo_rows_render_both_scored_texts(tmp_path, monkeypatch):
    left, right = tmp_path / "left.jsonl", tmp_path / "right.jsonl"
    write_jsonl(left, [{"post": "Explain tides", "written_text": "Wind alone", "score": 0}])
    write_jsonl(right, [{"post": "Explain tides", "written_text": "Gravity moves water", "score_source": 1}])

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert messages[0] == {"role": "user", "content": "Explain tides"}
            assert messages[1]["role"] == "assistant"
            return messages[1]["content"]

    def encode(tokenizer, text, *, max_length):
        ids = torch.tensor(list(text.encode()))
        return ids, ids

    monkeypatch.setattr(lora_edit, "completion_label_ids", encode)
    (row,) = lora_edit._dpo_rows(left, right, Tokenizer())
    assert bytes(row["chosen_labels"][0].tolist()) == b"Gravity moves water"
    assert bytes(row["rejected_labels"][0].tolist()) == b"Wind alone"
    with pytest.raises(ValueError, match="no pairs"):
        lora_edit._dpo_rows(left, left, Tokenizer())


def test_dpo_rejects_zero_beta_before_loading_an_adapter(tmp_path):
    with pytest.raises(ValueError, match="beta"):
        dpo_pair_loss(*torch.zeros(4), beta=0)
    paths = {"seed_adapter": tmp_path, "merged_shared": tmp_path, "train_data": tmp_path}
    with pytest.raises(ValueError, match="beta"):
        optimize_edit(
            [], dict, {}, **paths, adapter_config={}, steps=1, lr=0.01, seed=0, device="cpu", loss_kind="dpo", beta=0
        )
    with pytest.raises(ValueError, match="beta"):
        export_factor_edit(**paths, work_dir=tmp_path, lr=0.01, loss_kind="dpo", beta=0)
    with pytest.raises(ValueError, match="beta"):
        export_theta_latent_edit(**paths, work_dir=tmp_path, loss_kind="dpo", beta=0)
    with pytest.raises(ValueError, match="beta"):
        probe_theta_dpo(**paths, train_meta=tmp_path, rates=[0.01], steps=1, beta=0)


def test_lora_products_and_seed_similarity():
    import torch  # noqa: PLC0415

    from halo.models.lora_factors import lora_products  # noqa: PLC0415
    from halo.trainers.lora_edit import peft_param_name, seed_similarity  # noqa: PLC0415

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

    from halo.trainers.lora_edit import sft_texts  # noqa: PLC0415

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
    from peft import LoraConfig, PeftModel, get_peft_model  # noqa: PLC0415
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        PreTrainedTokenizerFast,
        Qwen3Config,
        Qwen3ForCausalLM,
        get_cosine_schedule_with_warmup,
    )

    from halo.checkpoint.tools.delta_lora import load_adapter_state  # noqa: PLC0415
    from halo.trainers.lora_edit import (  # noqa: PLC0415
        GD_SEED,
        GD_WARMUP_STEPS,
        export_factor_edit,  # noqa: PLC0415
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


def test_lora_delta_norm_is_product_space():
    import torch  # noqa: PLC0415

    from halo.models.lora_factors import frobenius_norm_state, lora_delta_norm  # noqa: PLC0415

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

    from halo.models.lora_factors import lora_delta_norm  # noqa: PLC0415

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

    from halo.models.lora_factors import (  # noqa: PLC0415
        DEFAULT_EDITOR_REPO,
        DEFAULT_LEAF_PATCH_STEPS,
        HUB_MODULE_IDS,
        LEAF_PATCH_KIND,
        MODULE_IDS,
        MODULE_SHAPES,
        RULE_TYPE_IDS,
        LeafPatchHypernetwork,
        RuleLoRAHypernetwork,
        default_leaf_patch_config,
        predict_lora_state,
    )
    from halo.trainers.lora_edit import load_editor_checkpoint  # noqa: PLC0415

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
    raise SystemExit(pytest.main([__file__, "-v"]))
