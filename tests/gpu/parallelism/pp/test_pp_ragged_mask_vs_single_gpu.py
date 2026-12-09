#!/usr/bin/env python
"""PP equivalence with real padding masks, sliding-window layers, and per-impl attention paths.

The base gate passes no mask, so mask construction on mid stages, sliding vs full selection and FA varlen unpadding are
dead code there. ``--positions`` proves kwarg chunking stays row-aligned with the batch split. The FA4 row skips off
Blackwell.
"""

import sys

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from halo.distributed.parallelism_config import ParallelismConfig
from tests.common import pp_equivalence as ppeq
from tests.common.distributed import world_min
from tests.common.fla_autotune import pin_fla_autotune_first_fit
from tests.common.harness import gpu_test_main, skip_unless_blackwell
from tests.common.models import TINY_QWEN3_CONFIG, TINY_QWEN35_CONFIG
from tests.common.rank_log import log, log_all
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

GLOBAL_BATCH = 8
SEQ_LEN = 32

ATTN_IMPL = "eager"
EXPLICIT_POSITIONS = False
# qwen3_5: period-4 L,L,L,F layer_types, partial interleaved mrope and linear-attn conv state, the strongest probe of
# whether the generic split inherits a family's own machinery. muse_glimmer: period-4 sliding RoPE layers and full NoPE
# ones behind a composite, whose stages read both per-layer lists by position.
FAMILY = "qwen3"

# A rebase bug hands sliding layers a full mask (or vice versa) and the grads diverge. head_dim 64 so FA4 runs a
# supported shape.
SLIDING_OVERRIDES = {
    "head_dim": 64,
    "use_sliding_window": True,
    "sliding_window": 8,
    "layer_types": ["sliding_attention", "full_attention"] * (TINY_QWEN3_CONFIG["num_hidden_layers"] // 2),
}


def _dtype() -> torch.dtype:
    return torch.bfloat16 if ATTN_IMPL == "flash_attention_4" else torch.float32


# Qwen3.5's ``A_log`` is ill-conditioned: its gradient flows through an exponentiated cumulative product over the
# sequence, so microbatching moves it far more than any ordinary weight. Measured: other parameters ~1e-4, A_log on the
# deepest layers 1.7e-3..3.4e-3, the loss exact to 6.8e-8. Hence its own bound.
DECAY_GRAD_TOL = 1e-2

_DECAY_PARAM_SUFFIXES = ("A_log", "dt_bias")


def build_model(device):
    torch.manual_seed(1234)
    if FAMILY == "muse_glimmer":
        model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"])
        model.set_attn_implementation(ATTN_IMPL)
        return model.to(device=device, dtype=_dtype())
    if FAMILY == "qwen3_5":
        config = Qwen3_5TextConfig(**TINY_QWEN35_CONFIG, attn_implementation=ATTN_IMPL)
        return Qwen3_5ForCausalLM(config).to(device=device, dtype=_dtype())
    config = Qwen3Config(**{**TINY_QWEN3_CONFIG, **SLIDING_OVERRIDES}, attn_implementation=ATTN_IMPL)
    return Qwen3ForCausalLM(config).to(device=device, dtype=_dtype())


def build_batch(device, vocab_size):
    g = torch.Generator(device="cpu").manual_seed(99)
    input_ids = torch.randint(4, vocab_size, (GLOBAL_BATCH, SEQ_LEN), generator=g)
    attention_mask = torch.zeros(GLOBAL_BATCH, SEQ_LEN, dtype=torch.long)
    for i in range(GLOBAL_BATCH):
        true_len = 10 + 2 * i  # Every row shorter than SEQ_LEN, all lengths distinct.
        attention_mask[i, :true_len] = 1
        input_ids[i, true_len:] = 0
    labels = input_ids.masked_fill(attention_mask == 0, -100)
    position_ids = torch.arange(SEQ_LEN).unsqueeze(0).expand(GLOBAL_BATCH, -1).contiguous()
    return (t.to(device) for t in (input_ids, labels, attention_mask, position_ids))


@gpu_test_main(min_world_size=4, prefix="pp_ragged_mask")
def run(ctx):
    device = torch.device("cuda", ctx.local_rank)
    pp_size = ctx.world_size // 2
    n_microbatches = max(2, pp_size)
    config = ParallelismConfig(world_size=ctx.world_size, gpus_per_node=2, nvlink_domain_size=2, pp_size=pp_size)

    input_ids, labels, attention_mask, position_ids = build_batch(device, TINY_QWEN3_CONFIG["vocab_size"])
    global_count = (labels[:, 1:] != -100).sum().float()

    model = build_model(device)
    # fla autotunes per batch size, so the full batch and its microbatches would run on separately timed picks.
    pin_fla_autotune_first_fit(ctx)
    kwargs = {"position_ids": position_ids} if EXPLICIT_POSITIONS else {}
    logits = model(input_ids=input_ids, attention_mask=attention_mask, **kwargs).logits
    ref_loss = ppeq.causal_lm_loss(logits, labels, reduction="sum") / global_count
    ref_loss.backward()
    ref_grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
    del model, logits
    torch.cuda.empty_cache()
    log(f"[baseline:{ATTN_IMPL}] loss={ref_loss.item():.6f}")

    groups = ppeq.build_stage_groups(config)
    stage_module, runner, _ = ppeq.build_runner_stage(build_model(device), config, groups, device, n_microbatches)

    # Ragged rows make DP replicas hold unequal counts, which the rank-local default normalizer gets wrong; pass G/dp.
    dp_rank = config.get_data_parallel_rank()
    local_bs = GLOBAL_BATCH // config.data_parallel_size
    sl = slice(dp_rank * local_bs, (dp_rank + 1) * local_bs)
    loss = runner.step(
        input_ids[sl],
        labels[sl],
        attention_mask=attention_mask[sl],
        position_ids=position_ids[sl] if EXPLICIT_POSITIONS else None,
        num_items_in_batch=global_count / config.data_parallel_size,
    )

    # Exact in fp32; bf16 kernels get the EP-test-style loose gate.
    loss_tol, grad_tol = (1e-2, 3e-2) if _dtype() == torch.bfloat16 else (1e-4, 2e-3)
    checks, metrics = ppeq.check_loss_vs_baseline(loss, ref_loss, config, groups, loss_tol)

    errors, _ = ppeq.max_abs_grad_errors(ppeq.gather_stage_grads(stage_module), ref_grads)
    stage_names = {stage_module.global_parameter_name(n) for n, _ in stage_module.named_parameters()}
    missing = sorted(stage_names - errors.keys())
    decay = {name: err for name, err in errors.items() if name.endswith(_DECAY_PARAM_SUFFIXES)}
    rest = {name: err for name, err in errors.items() if name not in decay}
    worst_name = max(rest, key=rest.get, default=None)
    decay_name = max(decay, key=decay.get, default=None)
    worst_err, decay_err = rest.get(worst_name, 0.0), decay.get(decay_name, 0.0)
    # log_all: with only rank 0 reporting, another stage's mismatch is undiagnosable.
    log_all(
        f"[rank {ctx.rank} stage {config.pp_rank}] checked={len(errors)} worst={worst_err:.3e} @ {worst_name}"
        + (f" | decay {decay_err:.3e} @ {decay_name}" if decay_name else "")
    )

    checks["all_stage_params_compared"] = bool(errors) and not missing
    checks["grads_match_baseline"] = bool(errors) and worst_err < grad_tol
    checks["decay_grads_match_baseline"] = decay_err < DECAY_GRAD_TOL
    metrics["worst_grad_rel_err"] = worst_err
    metrics["worst_decay_grad_rel_err"] = decay_err

    # Otherwise this run silently degenerated to the unmasked gate.
    checks["mask_has_padding"] = bool((attention_mask[sl] == 0).any().item())
    checks["every_stage_has_params"] = world_min(len(errors), device) > 0
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    if "--positions" in sys.argv:
        EXPLICIT_POSITIONS = True
        sys.argv.remove("--positions")
    if "--attn" in sys.argv:
        i = sys.argv.index("--attn")
        ATTN_IMPL = sys.argv[i + 1]
        del sys.argv[i : i + 2]
    if ATTN_IMPL == "flash_attention_4":
        skip_unless_blackwell("the --attn flash_attention_4 row")
    if "--family" in sys.argv:
        i = sys.argv.index("--family")
        FAMILY = sys.argv[i + 1]
        del sys.argv[i : i + 2]
    sys.exit(run())
