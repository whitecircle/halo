"""Source edit that makes the release tag's Qwen3.8-Flash-Next sparse attention (QSA, which Qwen4 also runs) repeat
itself, applied at its build through ``engine_source_patch``. Both top-k kernels behind the QSA indexer write a query's
selected key blocks in atomic arrival order once it sees more blocks than its budget, and the sparse attention's
online softmax accumulates them in that order, so identical requests differ past the budget. The edit sorts each
query's blocks ascending (unused ``-1`` slots last), the order a query with fewer blocks already gets.

python3 patch_vllm_qsa_order.py            # patch the installed vllm in place
python3 patch_vllm_qsa_order.py --verify   # assert the post-image only
"""

import pathlib

from engine_source_patch import Edit, main

CUDA_PACKAGE = "models/qwen4_exp/nvidia"
INDEXER = f"{CUDA_PACKAGE}/ops/qsa_indexer.py"
_TOPK_LAUNCH = """    topk_op(
        logits,
        visible_blocks,
        block_indices,
        topk_workspace,
        block_topk,
        logits.shape[1],
"""
# The launch's closing line changes too, so the pre-image is gone once patched and a re-run refuses.
_SORTED_CLOSE = """    )  # patched (halo): written in arrival order, sorted ascending with -1 last
    unused = torch.iinfo(block_indices.dtype).max
    ordered = block_indices.masked_fill(block_indices < 0, unused).sort(dim=-1).values
    block_indices.copy_(ordered.masked_fill_(ordered == unused, -1))
"""
TOPK_OPS = ("torch.ops._C.persistent_topk", "torch.ops._C.cooperative_topk")

EDITS = (Edit(INDEXER, _TOPK_LAUNCH + "    )\n", _TOPK_LAUNCH + _SORTED_CLOSE, "QSA block selection sorted"),)


def reject_unsorted_call_sites(root: pathlib.Path) -> None:
    """Every CUDA top-k launch of the family goes through the sorted ``_topk``: a second call site would select
    unsorted."""
    sources = [path.read_text(encoding="utf-8") for path in (root / CUDA_PACKAGE).rglob("*.py")]
    for op in TOPK_OPS:
        found = sum(text.count(op) for text in sources)
        if found != 1:
            raise SystemExit(f"{op} appears {found} times under {CUDA_PACKAGE}, not once in _topk — upstream changed")


if __name__ == "__main__":
    main("vllm", EDITS, reject_unsorted_call_sites)
