#!/usr/bin/env python
"""Score a teacher-distillation YAML's text rows with its teacher once and write cached sampled targets into
``--output_dir`` (Random Sampling KD, arXiv:2503.16870). Train on them with ``teacher_targets: <output_dir>`` in place
of ``teacher_model``. Producer settings: ``--teacher_target_samples`` (N) and ``--teacher_target_seed``."""

from halo.entrypoints.script import with_distributed_teardown
from halo.entrypoints.teacher_target_scoring import run_teacher_target_scoring

if __name__ == "__main__":
    with_distributed_teardown(run_teacher_target_scoring)()
