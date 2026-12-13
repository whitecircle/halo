#!/usr/bin/env python
"""Run rows through a checkpoint, forward only, and record what nvfp4's quantized GEMMs received.

Takes an SFT config: the model, the dataset, ``max_length`` and the parallelism layout load as that run would load
them, so a MoE calibrates under expert parallelism on the node that trains it. ``calibration_rows`` rows of the train
split go through the SFT trainer's evaluation loop, and ``output_dir`` receives:

  - ``lowp_calibration.json``: the rows (count, seed, tokens, fingerprint), the ``lowp_*`` scope, the layout and the
    pass's ``eval_loss``,
  - ``lowp_calibration.safetensors``, under ``lowp_precision: fp4``: per quantized GEMM input its abs-max
    (``.input_amax``), token count (``.input_tokens``) and the ``.input_global_scale`` an engine's W4A4 loads, one
    value per expert for an EP layer's projection.

Under ``lowp_precision: bf16`` the pass scores, and with ``calibration_gptq_format`` it also rounds every weight the
``lowp_*`` scope quantizes by GPTQ, from the Hessians of that bf16 forward: each rank writes the codes of the weights
it holds to ``lowp_gptq/``, which ``quantize_to_lowp.py --rounding gptq`` reads. ``calibration_baseline`` names an
earlier pass over the same rows and adds the loss increase against it, which is how an export's cost is read: score the source in bf16, write the
export's weights with ``quantize_to_lowp.py --dequantized``, and score those in bf16 against the first pass."""

import logging
from dataclasses import dataclass, field

from transformers import IntervalStrategy
from trl import SFTConfig

from halo.config_validation import ValidatedConfig, require_int
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.entrypoints.lowp_calibration import reject_unsupported_calibration, run_lowp_calibration, scored_labels
from halo.entrypoints.lowp_gptq import GptqSettings, reject_unsupported_gptq
from halo.entrypoints.script import parse_script_args, with_distributed_teardown
from halo.kernels.lowp.gptq import GptqFormat
from scripts.training.sft import build_trainer

logger = logging.getLogger(__name__)


@dataclass
class CalibrationArguments(ValidatedConfig):
    calibration_rows: int = field(
        default=512,
        metadata={
            "help": "Rows of the train split, after tokenization and packing, the pass runs: a multiple of the "
            "data-parallel rank count times per_device_eval_batch_size."
        },
    )
    calibration_seed: int = field(default=0, metadata={"help": "Seed of the draw that picks the calibration rows."})
    calibration_baseline: str | None = field(
        default=None,
        metadata={
            "help": "Directory of an earlier pass over the same rows; the loss increase against it is logged and "
            "recorded. Refused when its rows differ."
        },
    )

    calibration_gptq_format: GptqFormat | None = field(
        default=None,
        metadata={
            "help": "mxfp4 or nvfp4: round every weight the lowp_* scope quantizes by GPTQ, from the Hessians of this "
            "pass's bf16 forward (lowp_precision: bf16 only). quantize_to_lowp.py --rounding gptq reads the codes."
        },
    )
    calibration_gptq_min_tokens: int = field(
        default=GptqSettings.min_tokens,
        metadata={
            "help": "Calibration tokens an expert must receive before GPTQ rounds it; fewer keep round-to-nearest."
        },
    )
    calibration_gptq_budget_gib: float = field(
        default=GptqSettings.budget_gib,
        metadata={
            "help": "Hessian memory a rank may hold over the pass; a larger model is refused before the forward."
        },
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        require_int("CalibrationArguments", gt=0, calibration_rows=self.calibration_rows)
        self.gptq_settings()

    def gptq_settings(self) -> GptqSettings | None:
        if self.calibration_gptq_format is None:
            return None
        settings = GptqSettings(
            self.calibration_gptq_format, self.calibration_gptq_min_tokens, self.calibration_gptq_budget_gib
        )
        settings.validate()
        return settings


def main():
    calibration, args, sft_config, model_config, dist_args = parse_script_args(
        CalibrationArguments, SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments
    )
    reject_unsupported_calibration(args, sft_config, model_config, dist_args)
    gptq = calibration.gptq_settings()
    reject_unsupported_gptq(gptq, dist_args)
    # The pass is one evaluation: the collator and the row rules size for an eval batch only on a run that evaluates,
    # and no tracker run opens for it.
    sft_config.eval_strategy = IntervalStrategy.EPOCH
    sft_config.report_to = []

    trainer, context, is_vlm = build_trainer(args, sft_config, model_config, dist_args)
    if is_vlm:
        # Every rank holds the same is_vlm, so every rank stops here, before rank 0 fingerprints rows an image dataset
        # does not tokenize into input_ids.
        raise ValueError(
            "The calibration pass does not take image rows (a raw image dataset, or a preprocessed one with "
            "pixel_values): a raw image row holds no input_ids for the rows fingerprint, and no GPU row has run the "
            "pass with a vision tower. Calibrate on a text dataset."
        )
    run_lowp_calibration(
        trainer,
        rows=calibration.calibration_rows,
        seed=calibration.calibration_seed,
        output_dir=sft_config.output_dir,
        model_source=context.model_source,
        labels=scored_labels(args),
        baseline_dir=calibration.calibration_baseline,
        gptq=gptq,
    )
    trainer.cleanup_ep()


if __name__ == "__main__":
    with_distributed_teardown(main)()
