"""Residual and GD leaf write. Their tree module is imported only where torch is installed."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(_SRC))

from halo_pers.tree.update import EDITOR, GD, LeafContext, update_leaf  # noqa: E402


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


def test_editor_refused():
    try:
        update_leaf(_ctx(EDITOR))
    except NotImplementedError as exc:
        assert "gd" in str(exc).lower() or "editor" in str(exc).lower()
    else:
        raise AssertionError(EDITOR)


if __name__ == "__main__":
    test_residual_gate()
    test_gd_leaf_writer()
    test_editor_refused()
