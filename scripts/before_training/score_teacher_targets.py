#!/usr/bin/env python
"""Score a teacher-distillation YAML's text or image rows with its teacher once and write cached sampled targets into
``--output_dir`` (Random Sampling KD, arXiv:2503.16870). Train on them with ``teacher_targets: <output_dir>`` in place
of ``teacher_model``. Producer settings: ``--teacher_target_samples`` (N) and ``--teacher_target_seed``."""

from halo.configs.distillation import (
    TeacherDistillationConfig,
    TeacherDistillScriptArguments,
    TeacherTargetScoringArguments,
)
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.entrypoints.script import parse_script_args, with_distributed_teardown
from halo.entrypoints.teacher_target_scoring import run_teacher_target_scoring


def main():
    args, training_config, model_config, dist_args, scoring = parse_script_args(
        TeacherDistillScriptArguments,
        TeacherDistillationConfig,
        ModelArguments,
        ParallelismArguments,
        TeacherTargetScoringArguments,
    )
    run_teacher_target_scoring(args, training_config, model_config, dist_args, scoring)


if __name__ == "__main__":
    with_distributed_teardown(main)()
