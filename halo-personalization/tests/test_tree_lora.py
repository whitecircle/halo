"""Residual leaf write. Their tree module is imported only where torch is installed."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(_SRC))

from halo_pers.tree.update import EDITOR, GD, LeafContext, update_leaf


def _ctx(method: str = "residual") -> LeafContext:
    return LeafContext(
        branch_path=("0",),
        parent_adapters=("adapters/shared",),
        task_batch=None,
        base_model="Qwen/Qwen3-0.6B",
        method=method,
        user_adapter="adapters/u1",
        work_dir="runs/leaf",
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
    print("OK residual gate")


def test_later_methods_refused():
    for method in (EDITOR, GD):
        try:
            update_leaf(_ctx(method))
        except NotImplementedError as exc:
            assert "residual" in str(exc)
        else:
            raise AssertionError(method)
    print("OK later methods")


if __name__ == "__main__":
    test_residual_gate()
    test_later_methods_refused()
