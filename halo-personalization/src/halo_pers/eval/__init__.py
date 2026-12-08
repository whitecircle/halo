"""Halo eval: grading, inference, holdouts, four-way summaries."""

from halo_pers.eval.four_way import (
    grade_arms,
    run_leaf_four_way,
    run_residual_candidate_four_way,
    summarize_arm,
    summarize_four_way,
)
from halo_pers.eval.grade import grade_prediction, lora_score, parse_choice
from halo_pers.eval.lora_scores import build_holdout, gold_adapter

__all__ = [
    "build_holdout",
    "gold_adapter",
    "grade_arms",
    "grade_prediction",
    "lora_score",
    "parse_choice",
    "run_leaf_four_way",
    "run_residual_candidate_four_way",
    "summarize_arm",
    "summarize_four_way",
]
