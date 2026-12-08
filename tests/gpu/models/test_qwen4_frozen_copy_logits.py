#!/usr/bin/env python
"""The frozen loader's composite of the tiny Qwen4 release (``tests/common/qwen4_moe_release.json``) beside the
text-tower policy on one GPU, in bf16 on the device's kernels: the composite scores every recorded row (single, both
paddings, packed) bit for bit as the policy does, and a copy whose output projection is scaled scores none of them so.
``tests/cpu/trainers/test_qwen4_moe_frozen_copies.py`` runs the same comparison on the CPU's kernels.

    torchrun --nproc_per_node=1 tests/gpu/models/test_qwen4_frozen_copy_logits.py
"""

from pathlib import Path

import torch
from transformers import Qwen4MoeForCausalLM, Qwen4MoeForConditionalGeneration

from halo.model_loading.parallel.frozen_models import load_frozen_auxiliary_model, place_and_freeze
from tests.common.harness import gpu_test_main, record_check
from tests.common.qwen4_moe import (
    FROZEN_COPY_ROWS,
    build_tiny_qwen4_release,
    frozen_copy_logit_mismatches,
    load_tiny_release_policy,
)
from tests.common.rank_log import log


@gpu_test_main(exact_world_size=1, prefix="qwen4_frozen_copy_logits", partial_state=False)
def run(ctx) -> dict:
    release = build_tiny_qwen4_release(Path(ctx.output_dir) / "release")
    policy, _ = load_tiny_release_policy(release, torch.bfloat16, device=ctx.local_rank)
    policy.eval()
    frozen = load_frozen_auxiliary_model(
        str(release), dtype=torch.bfloat16, trust_remote_code=False, attn_implementation="sdpa", download_tag=None
    )
    place_and_freeze(frozen, policy)
    checks: dict[str, bool] = {}

    def loads_each_class() -> None:
        assert type(policy) is Qwen4MoeForCausalLM and type(frozen) is Qwen4MoeForConditionalGeneration
        assert next(frozen.parameters()).device == next(policy.parameters()).device

    def scores_every_row_as_the_policy() -> None:
        mismatched = frozen_copy_logit_mismatches(policy, frozen)
        log(f"rows the composite scores apart from the policy: {mismatched}")
        assert mismatched == [], mismatched

    def a_scaled_copy_scores_no_row_as_the_policy() -> None:
        with torch.no_grad():
            frozen.lm_head.weight.mul_(1.0625)
        assert frozen_copy_logit_mismatches(policy, frozen) == list(FROZEN_COPY_ROWS)

    record_check(checks, "loads_each_class", loads_each_class)
    record_check(checks, "scores_every_row_as_the_policy", scores_every_row_as_the_policy)
    record_check(checks, "a_scaled_copy_scores_no_row_as_the_policy", a_scaled_copy_scores_no_row_as_the_policy)
    return {"checks": checks}


if __name__ == "__main__":
    run()
