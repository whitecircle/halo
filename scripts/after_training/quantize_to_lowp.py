"""Quantize a bf16/fp32 checkpoint to a block-scaled low-precision checkpoint (mxfp8 / mxfp4 / nvfp4).

Pairs with QAT (``lowp_precision: fp8|fp4|mxfp4``): each quantized weight is the block-scaled quantization of the
master's copy at the run's compute dtype, the one the training forward quantized, so dequantized it equals that
forward's weight bit for bit. A merged LoRA adapter is the exception: training ran the adapter in bf16 beside the
quantized base, so quantize the base and serve the adapter beside it. The manifest is Halo's own ``block_scaled``,
which serving engines do not load as-is. Each quantized ``<name>.weight`` is stored as:

  - ``<name>.weight_packed``: ``float8_e4m3fn`` (mxfp8) or packed ``uint8`` with two ``e2m1`` nibbles per byte (nvfp4),
  - ``<name>.weight_scale``: one scale per block along the contraction axis: ``uint8`` e8m0 (mxfp8, block 32) or
    ``float8_e4m3fn`` (nvfp4, block 16),
  - ``<name>.weight_shape``: the original ``[out, in]`` shape (the packed nvfp4 data halves the last dim),
  - ``<name>.weight_global_scale``: nvfp4 only; an element is ``code x weight_scale / weight_global_scale``, so the
    stored value is the reciprocal of :class:`~halo.kernels.lowp.quantization.BlockScaledTensor`'s multiplier.

The weights the export quantizes are those the training conversion converts in the model the checkpoint's config
builds; all else is copied unchanged. The ``lowp_*`` scope knobs the run trained with must be passed back in, and
the export refuses them before any write where they disagree with the ``lowp_training.json`` a low-precision run saves
beside its weights (a merge or a vocabulary patch drops that file, and its output exports at the flags given). So must
the run's precision flags, unless the checkpoint's ``training_args.bin`` records them. ``--calibration`` adds each
nvfp4 module's static ``<name>.input_global_scale`` from a ``calibrate_lowp.py`` directory, for an engine's W4A4.
``--rounding gptq`` writes mxfp4 or nvfp4 weights from the codes a ``calibrate_lowp.py`` pass with
``calibration_gptq_format`` rounded (``--gptq_calibration``), in place of round-to-nearest: lower output error than
round-to-nearest, but no longer the QAT forward's weights."""

import argparse
from typing import get_args

from halo.checkpoint.tools.compressed_tensors_layout import DEFAULT_EXPORT_FORMAT, ExportFormat
from halo.checkpoint.tools.lowp_export import DEFAULT_EXCLUDE, DEFAULT_INCLUDE, ROUNDINGS, quantize_checkpoint
from halo.kernels.lowp.quantization import QUANTIZERS
from halo.kernels.lowp.spec import LowpSpec
from halo.log import configure_cli_logging
from halo.model_loading.dtype import resolve_training_dtype
from scripts.cli_arguments import add_trust_remote_code_arg


def parse_args():
    p = argparse.ArgumentParser(description="Quantize a bf16/fp32 checkpoint to block-scaled mxfp8/mxfp4/nvfp4.")
    p.add_argument("--input_dir", required=True, help="Source checkpoint directory (safetensors).")
    p.add_argument("--output_dir", required=True, help="Output directory for the quantized checkpoint.")
    p.add_argument("--format", choices=list(QUANTIZERS), required=True, help="Block-scaled target format.")
    p.add_argument(
        "--include",
        default=DEFAULT_INCLUDE,
        help="Regex narrowing the quantized set (dense MLP projections and declared expert weights).",
    )
    p.add_argument(
        "--exclude",
        default=DEFAULT_EXCLUDE,
        help="Regex of weight names to keep high precision. It replaces the default, so repeat that in a wider one "
        "(default: %(default)s).",
    )
    # The training run's lowp scope, checked against the source's lowp_training.json; same names and defaults as
    # ParallelismConfig.
    p.add_argument(
        "--lowp_apply_dense_mlp",
        action=argparse.BooleanOptionalAction,
        default=LowpSpec.apply_dense_mlp,
        help="Whether training quantized dense MLP projections (lowp_apply_dense_mlp; default: %(default)s).",
    )
    p.add_argument(
        "--lowp_apply_moe_experts",
        action=argparse.BooleanOptionalAction,
        default=LowpSpec.apply_moe_experts,
        help="Whether training quantized MoE expert FFNs (lowp_apply_moe_experts; default: %(default)s).",
    )
    p.add_argument(
        "--lowp_keep_first_blocks",
        type=int,
        default=LowpSpec.keep_first_blocks,
        help="Leading transformer blocks training kept in bf16 (lowp_keep_first_blocks; default: %(default)s).",
    )
    p.add_argument(
        "--lowp_keep_last_blocks",
        type=int,
        default=LowpSpec.keep_last_blocks,
        help="Trailing transformer blocks training kept in bf16 (lowp_keep_last_blocks; default: %(default)s).",
    )
    # The run's precision flags, which set the dtype its forward quantized fp32 masters from.
    p.add_argument(
        "--bf16",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Whether training ran with bf16: true, quantizing bf16 copies of fp32 masters. Unset, the checkpoint's "
        "training_args.bin gives it; with none, a selection stored in bf16 exports as bf16 and one stored in fp32 is "
        "refused.",
    )
    p.add_argument(
        "--fp16",
        action="store_true",
        help="Whether training ran with fp16: true. Refused, as low-precision training refuses fp16.",
    )
    p.add_argument(
        "--export_format",
        choices=list(get_args(ExportFormat)),
        default=DEFAULT_EXPORT_FORMAT,
        help="On-disk layout: Halo's own block_scaled manifest, or compressed-tensors, which vLLM loads "
        "(per-expert MoE checkpoints only; default: %(default)s).",
    )
    p.add_argument(
        "--dequantized",
        action="store_true",
        help="Write a plain checkpoint holding each quantized weight read back from its block-scaled form, the "
        "weights --export_format serves: a bf16 forward over it is the export served with bf16 activations, which "
        "calibrate_lowp.py scores against the source.",
    )
    p.add_argument(
        "--calibration",
        default=None,
        help="A directory scripts/after_training/calibrate_lowp.py wrote: an nvfp4 compressed-tensors export then "
        "writes each quantized module's static input_global_scale and declares its activations quantized (W4A4). "
        "A pass over another scope or module set is refused before any write.",
    )
    p.add_argument(
        "--rounding",
        choices=list(ROUNDINGS),
        default="rtn",
        help="How each weight's codes are chosen: rtn, round-to-nearest as the QAT forward quantized; gptq, the codes "
        "the --gptq_calibration pass rounded (mxfp4 and nvfp4 only; default: %(default)s).",
    )
    p.add_argument(
        "--gptq_calibration",
        default=None,
        help="With --rounding gptq: a directory scripts/after_training/calibrate_lowp.py wrote with "
        "calibration_gptq_format. A pass over another format, scope or checkpoint is refused before any write.",
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="Report the max round-trip dequant relerr, and fail when it exceeds the format's own error.",
    )
    add_trust_remote_code_arg(p)
    a = p.parse_args()
    if a.bf16 and a.fp16:
        p.error("--bf16 and --fp16 are exclusive, as in the training config.")
    return a


def main() -> None:
    configure_cli_logging()
    a = parse_args()
    quantize_checkpoint(
        a.input_dir,
        a.output_dir,
        a.format,
        include=a.include,
        exclude=a.exclude,
        apply_dense_mlp=a.lowp_apply_dense_mlp,
        apply_moe_experts=a.lowp_apply_moe_experts,
        keep_first_blocks=a.lowp_keep_first_blocks,
        keep_last_blocks=a.lowp_keep_last_blocks,
        compute_dtype=None if a.bf16 is None and not a.fp16 else resolve_training_dtype(a),
        trust_remote_code=a.trust_remote_code,
        verify=a.verify,
        export_format=a.export_format,
        dequantized=a.dequantized,
        calibration_dir=a.calibration,
        rounding=a.rounding,
        gptq_dir=a.gptq_calibration,
    )


if __name__ == "__main__":
    main()
