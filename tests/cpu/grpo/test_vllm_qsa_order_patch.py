#!/usr/bin/env python
"""``docker/vllm/patches/patch_vllm_qsa_order.py`` turns the QSA top-k kernels' arrival-ordered selection into one
fixed order: run through ``engine_source_patch`` on a stand-in of vLLM's ``_topk``, two selections of one block set
written in different orders come out equal, ascending with ``-1`` last, in the caller's buffer."""

import importlib.util
import re

import pytest
import torch

from tests.common.repo import load_script_module

patcher = load_script_module("docker/engine_source_patch.py", register=True)
order = load_script_module("docker/vllm/patches/patch_vllm_qsa_order.py")

# vLLM 0.32.0's ``_topk`` around the launch the edit anchors on; ``KERNEL`` stands in for the top-k op.
STAND_IN = (
    "import torch\n\n\n"
    "def _topk(logits, visible_blocks, token_topk, compress_ratio, block_indices, topk_workspace):\n"
    "    block_topk = token_topk // compress_ratio\n"
    "    topk_op = KERNEL\n" + order.EDITS[0].before
)
# Two selecting rows of one budget-4 block set, as a kernel may write them, then a row with two visible blocks.
ARRIVALS = (
    [[7, 2, 9, 4], [3, 0, 8, 6], [0, 1, -1, -1]],
    [[4, 9, 2, 7], [8, 6, 3, 0], [0, 1, -1, -1]],
)
SORTED = [[2, 4, 7, 9], [0, 3, 6, 8], [0, 1, -1, -1]]
# The two launches ``_topk`` dispatches between, as vLLM 0.32.0 spells them; its AMD package and DeepSeek's indexer
# carry the same ops for models this edit does not serve.
LAUNCHES = ("torch.ops._C.persistent_topk", "torch.ops._C.cooperative_topk")
OUTSIDE_THE_PACKAGE = ("models/qwen4_exp/amd/ops/qsa.py", "model_executor/layers/indexer_topk.py")


def _stand_in(root, *, patched: bool):
    path = root / order.INDEXER
    path.parent.mkdir(parents=True)
    path.write_text(STAND_IN)
    if patched:
        patcher.apply_edits(root, order.EDITS)
    spec = importlib.util.spec_from_file_location("qsa_indexer_stand_in", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _select(module, arrival: list[list[int]]) -> torch.Tensor:
    """``_topk`` into rows 1..3 of a larger buffer, as the prefill passes a slice of the batch's buffer."""

    def kernel(logits, visible, out, workspace, block_topk, columns):
        out.copy_(torch.tensor(arrival, dtype=torch.int32))

    module.KERNEL = kernel
    buffer = torch.full((5, 4), -7, dtype=torch.int32)
    module._topk(torch.zeros(3, 8), None, 8, 2, buffer[1:4], None)
    assert buffer[0].tolist() == [-7] * 4 and buffer[4].tolist() == [-7] * 4
    return buffer[1:4]


def test_the_edit_gives_one_ascending_order_for_any_arrival_order(tmp_path):
    module = _stand_in(tmp_path, patched=True)
    selections = [_select(module, arrival) for arrival in ARRIVALS]
    assert selections[0].tolist() == SORTED and torch.equal(selections[0], selections[1])


def test_without_the_edit_the_arrival_order_reaches_the_attention(tmp_path):
    module = _stand_in(tmp_path, patched=False)
    assert [_select(module, arrival).tolist() for arrival in ARRIVALS] == [list(a) for a in ARRIVALS]


def test_a_re_run_refuses_before_writing(tmp_path):
    _stand_in(tmp_path, patched=True)
    path = tmp_path / order.INDEXER
    patched = path.read_text()
    with pytest.raises(SystemExit, match="QSA block selection sorted: expected the pre-image exactly once, found 0"):
        patcher.apply_edits(tmp_path, order.EDITS)
    assert path.read_text() == patched


@pytest.mark.parametrize("doubled", LAUNCHES)
def test_a_second_launch_of_either_kernel_in_the_package_fails_the_build(tmp_path, doubled):
    """A launch of either kernel outside the sorted ``_topk`` selects in arrival order; the same ops outside the package
    do not count."""
    _stand_in(tmp_path, patched=True)
    for path in OUTSIDE_THE_PACKAGE:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("".join(f"x = {op}\n" for op in LAUNCHES))
    sites = tmp_path / order.CUDA_PACKAGE / "ops/qsa.py"
    sites.write_text("".join(f"x = {op}\n" for op in LAUNCHES))
    order.reject_unsorted_call_sites(tmp_path)
    sites.write_text(sites.read_text() + f"y = {doubled}\n")
    with pytest.raises(SystemExit, match=re.escape(f"{doubled} appears 2 times")):
        order.reject_unsorted_call_sites(tmp_path)


def test_a_package_without_the_launches_fails_the_build(tmp_path):
    """Upstream moved the launch out of the package, so the model may no longer select through the sorted ``_topk``."""
    _stand_in(tmp_path, patched=True)
    with pytest.raises(SystemExit, match="appears 0 times"):
        order.reject_unsorted_call_sites(tmp_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
