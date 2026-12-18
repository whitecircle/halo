"""GPU check of the release tag's QSA block selection (Qwen3.8-Flash-Next and Qwen4): ten selections of one fixed score
batch, shaped as a 4,096-token prefill and as an 8-row decode, must come back bit-identical, each row ascending with
``-1`` last and holding the true top-k set. It fails without the ``patch_vllm_qsa_order.py`` edit, whose kernels write
a selecting row in arrival order. Needs one GPU, so the build cannot run it:

    docker run --rm --gpus 1 --entrypoint python3 halo:vllm-0.32.0 /opt/halo/verify_qsa_selection_order.py
"""

import torch
import vllm._custom_ops  # noqa: F401  (registers the top-k ops)
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import _TOPK_WORKSPACE_BYTES, _topk

TOKEN_TOPK, RATIO, CALLS = 2048, 4, 10
BLOCK_TOPK = TOKEN_TOPK // RATIO


def _check(name: str, visible: torch.Tensor, columns: int) -> None:
    rows = visible.numel()
    scores = torch.rand(rows, columns, generator=torch.Generator(device="cuda").manual_seed(0), device="cuda")
    workspace = torch.empty(_TOPK_WORKSPACE_BYTES, dtype=torch.uint8, device="cuda")
    selections = []
    for _ in range(CALLS):
        out = torch.empty(rows, BLOCK_TOPK, dtype=torch.int32, device="cuda")
        _topk(scores, visible, TOKEN_TOPK, RATIO, out, workspace)
        selections.append(out)
    first = selections[0]
    if any(not torch.equal(first, other) for other in selections[1:]):
        raise SystemExit(f"{name}: identical selections differ between calls — the selection order is not fixed")
    used = first >= 0
    ascending = (first[:, 1:] > first[:, :-1]) | ~used[:, 1:]
    if not (ascending.all() and (used[:, 1:] <= used[:, :-1]).all()):
        raise SystemExit(f"{name}: a row is not ascending with -1 last")
    columns_seen = torch.arange(columns, device="cuda") < visible.unsqueeze(1)
    expected = scores.masked_fill(~columns_seen, -1.0).topk(BLOCK_TOPK, dim=-1).indices.sort(dim=-1).values
    expected = expected.masked_fill(expected >= visible.unsqueeze(1), -1).sort(dim=-1).values
    got = first.masked_fill(~used, -1).sort(dim=-1).values
    if not torch.equal(got, expected.to(got.dtype)):
        raise SystemExit(f"{name}: a row's selected set is not its top {BLOCK_TOPK}")
    print(f"QSA selection order, {name}: OK ({int((visible > BLOCK_TOPK).sum())} of {rows} rows select)")


def main() -> None:
    _check("prefill", ((torch.arange(4096, device="cuda") + 1) // RATIO).to(torch.int32), 1024)
    _check("decode", torch.full((8,), 1000, dtype=torch.int32, device="cuda"), 1024)


if __name__ == "__main__":
    main()
