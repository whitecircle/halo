"""Halo eval: grading, inference, holdouts, four-way summaries."""

from halo_pers.eval.four_way import summarize_four_way
from halo_pers.eval.grade import grade_prediction, lora_score, parse_choice
from halo_pers.eval.lora_scores import build_holdout, gold_adapter

__all__ = [
    "build_holdout",
    "gold_adapter",
    "grade_prediction",
    "lora_score",
    "parse_choice",
    "summarize_four_way",
]
