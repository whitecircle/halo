#!/usr/bin/env python
"""A frozen copy of the tiny Qwen4 release (``tests/common/qwen4_moe_release.json``) beside its text-tower policy, each
run of ``FROZEN_COPY_RUNS`` launched by ``halo launch`` at ``HALO_TEST_NPROC`` FSDP2 ranks (``launcher="python"``): it
loads the composite, logs a first-step reward, divergence or KL term within ``FIRST_STEP_ABS`` of 0, resumes with the
copy reloaded from the release, and exports the released text tower moved by training.

    HALO_TEST_NPROC=2 python tests/gpu/trainers/other/test_qwen4_frozen_copies.py --run dpo_live_reference
"""

import argparse
from pathlib import Path

from halo.env import env_int
from tests.common.entry_scripts import (
    FIRST_STEPS,
    RESUME_LOG,
    RESUMED_STEPS,
    checkpoint_dir,
    first_launch_overrides,
    launch_command,
    logged_steps,
    resume_overrides,
    run_launch,
    state_stamps,
    trained_steps,
)
from tests.common.harness import gpu_test_main
from tests.common.ports import free_port
from tests.common.qwen4_moe import (
    FROZEN_COPY_RUNS,
    build_tiny_qwen4_release,
    text_export_problems,
    write_frozen_copy_config,
)
from tests.common.rank_log import log

# Below the 5e-6 to 1.3e-3 by which a copy with its output projection scaled by 1.0625 moves these terms on the CPU. On
# a GPU the policy's training forward and the copy's no-grad forward may differ by kernel numerics, which
# tests/gpu/models/test_qwen4_frozen_copy_logits.py tells apart from a wrong copy; the row logs the terms.
FIRST_STEP_ABS = 1e-6

PARSER = argparse.ArgumentParser(description=__doc__)
PARSER.add_argument("--run", choices=sorted(FROZEN_COPY_RUNS), required=True)
ARGS = PARSER.parse_args()
NPROC = env_int("HALO_TEST_NPROC", 2)


def _launch(config: Path, overrides: list[str]):
    port = free_port() if NPROC > 1 else None
    method = FROZEN_COPY_RUNS[ARGS.run].method
    return run_launch(launch_command(method, config, nproc=NPROC, port=port, overrides=overrides))


@gpu_test_main(prefix="qwen4_frozen_copies", partial_state=False, process_group=False)
def run(ctx):
    frozen = FROZEN_COPY_RUNS[ARGS.run]
    scratch = Path(ctx.output_dir)
    release = build_tiny_qwen4_release(scratch / "release")
    config = write_frozen_copy_config(frozen, release, scratch, bf16=True, use_grouped_gemm=False)
    output = scratch / "run"

    log(f"{ARGS.run}: {FIRST_STEPS} steps on {NPROC} ranks")
    saved = range(1, FIRST_STEPS + 1)
    first = _launch(config, first_launch_overrides())
    checks = {"first_launch_exits_cleanly": first.returncode == 0}
    checks["first_launch_saves_every_step"] = all(
        (checkpoint_dir(output, step) / "trainer_state.json").is_file() for step in saved
    )
    if not all(checks.values()):
        return {"checks": checks}
    first_step = logged_steps(checkpoint_dir(output, FIRST_STEPS))[0]
    terms = {metric: first_step.get(metric) for metric in frozen.zero_metrics}
    log(f"{ARGS.run}: first-step terms {terms}")
    checks["first_step_scores_what_the_policy_scores"] = all(
        value is not None and abs(value) <= FIRST_STEP_ABS for value in terms.values()
    )

    log(f"{ARGS.run}: resume to step {RESUMED_STEPS}")
    stamps = state_stamps(output, saved)
    resumed = _launch(config, resume_overrides())
    checks["resume_exits_cleanly"] = resumed.returncode == 0
    checks["resume_picks_the_last_checkpoint"] = f"{RESUME_LOG}{checkpoint_dir(output, FIRST_STEPS)}" in resumed.stdout
    checks["resume_leaves_the_saved_checkpoints_alone"] = state_stamps(output, saved) == stamps
    last = checkpoint_dir(output, RESUMED_STEPS)
    checks["resume_logs_every_step_once"] = (last / "trainer_state.json").is_file() and trained_steps(last) == list(
        range(1, RESUMED_STEPS + 1)
    )
    if checks["resume_logs_every_step_once"]:
        problems = text_export_problems(last)
        log(f"{ARGS.run}: export problems {problems[:8]}")
        checks["export_is_the_released_text_tower"] = all(problem.startswith("differs ") for problem in problems)
        checks["export_holds_trained_weights"] = any(problem.startswith("differs ") for problem in problems)
    return {"checks": checks}


if __name__ == "__main__":
    run()
