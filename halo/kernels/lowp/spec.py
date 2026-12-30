"""The low-precision vocabulary, and the projections and layer window both the training-time conversion and the export
read, so a checkpoint quantizes what its forward quantized."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, fields
from typing import Literal, get_args

LowpPrecision = Literal["bf16", "fp8", "fp4", "mxfp4"]
# Simulated is the fake-quant QAT oracle; native runs the MoE experts on real low-precision tensor-core kernels.
LowpBackend = Literal["simulated", "native"]
LowpBackwardPrecision = Literal["bf16", "fp8"]
# The simulated GEMMs' activation operand: the weight's own format (W8A8, W4A4), none (W8A16, W4A16), or e4m3 cast per
# 1x128 block as native DeepGEMM casts its activations (W4A8).
LowpActivationPrecision = Literal["match", "bf16", "fp8"]
# Block-scaled: mxfp8 = e4m3 + e8m0/32, mxfp4 = e2m1 + e8m0/32, nvfp4 = e2m1 + e4m3/16 (two-level).
QuantFormat = Literal["mxfp8", "mxfp4", "nvfp4"]
# What an activation operand is fake-quantized to: a weight format, or the cast native DeepGEMM gives its activations,
# e4m3 with a power-of-two scale per 1x128 block along K. No checkpoint stores that cast, so it is no QuantFormat.
FP8_ACTIVATION_QUANT = "e4m3_1x128"
ActivationQuant = QuantFormat | Literal["e4m3_1x128"]

# DeepGEMM's contiguous layout: each expert's rows fill whole segments of this many, one FP8 scale tile each.
GROUP_ROW_ALIGN = 128

# Attention q/k/v/o stay bf16 in training, as small GEMMs are FA4's domain.
MLP_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
ATTENTION_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
# The attribute a decoder layer holds its feed-forward block at. Nemotron-H holds every block as ``mixer``, and only
# its feed-forward mixer holds an MLP projection.
MLP_CONTAINERS = ("mlp", "feed_forward", "ffn", "mixer")


@dataclass(frozen=True)
class LowpRecipe:
    """A low-precision mode's GEMM operand format, the ``GPU_PEAK_FLOPS`` key its matmuls issue at, and whether a
    native expert kernel takes it."""

    quant_format: QuantFormat
    peak_flops_key: str
    native: bool


# nvfp4 is the most accurate fp4, mxfp4 the fast one. No native kernel takes nvfp4's e4m3 block scales. Native mxfp4
# multiplies an fp8 activation by the mxfp4 weight, an fp8 x fp4 MMA that issues at the fp8 rate.
LOWP_RECIPES: dict[LowpPrecision, LowpRecipe] = {
    "fp8": LowpRecipe("mxfp8", "fp8", native=True),
    "fp4": LowpRecipe("nvfp4", "fp4", native=False),
    "mxfp4": LowpRecipe("mxfp4", "fp8", native=True),
}


@dataclass(frozen=True)
class LowpSpec:
    """Masters and checkpoints stay bf16/fp32. ``keep_{first,last}_blocks`` pin decoder layers at the ends to bf16."""

    precision: LowpPrecision = "bf16"
    backend: LowpBackend = "simulated"
    backward_precision: LowpBackwardPrecision = "bf16"
    activation_precision: LowpActivationPrecision = "match"
    apply_dense_mlp: bool = True
    apply_moe_experts: bool = True
    keep_first_blocks: int = 0
    keep_last_blocks: int = 0

    @property
    def enabled(self) -> bool:
        return self.precision != "bf16"

    @property
    def native(self) -> bool:
        return self.enabled and self.backend == "native"

    @property
    def activation_quant(self) -> ActivationQuant | None:
        """The simulated GEMMs' activation format: the weight's under ``match``, None (bf16) under ``bf16``, and the
        1x128 fp8 cast under ``fp8``. The native kernels cast their activations themselves and never read it."""
        if not self.enabled or self.activation_precision == "bf16":
            return None
        if self.activation_precision == "fp8":
            return FP8_ACTIVATION_QUANT
        return LOWP_RECIPES[self.precision].quant_format

    def validate(self) -> None:
        for name, value, choices in (
            ("lowp_precision", self.precision, LowpPrecision),
            ("lowp_backend", self.backend, LowpBackend),
            ("lowp_backward_precision", self.backward_precision, LowpBackwardPrecision),
            ("lowp_activation_precision", self.activation_precision, LowpActivationPrecision),
        ):
            if value not in get_args(choices):
                raise ValueError(f"{name} must be one of {', '.join(map(repr, get_args(choices)))}, got {value!r}")
        if self.backend == "native" and not self.enabled:
            raise ValueError(
                "lowp_backend='native' with lowp_precision='bf16' would run nothing in low precision: set "
                "lowp_precision to 'fp8' or 'mxfp4', or leave lowp_backend at 'simulated'."
            )
        if self.native:
            native = [p for p, r in LOWP_RECIPES.items() if r.native]
            if not LOWP_RECIPES[self.precision].native:
                raise ValueError(
                    f"lowp_backend='native' has no kernel for lowp_precision={self.precision!r}; it takes "
                    f"{', '.join(map(repr, native))}. Use lowp_backend='simulated' for {self.precision!r}."
                )
            if self.apply_dense_mlp or not self.apply_moe_experts:
                raise ValueError(
                    "lowp_backend='native' runs the MoE expert GEMMs only, and dense MLP projections have no native "
                    "kernel: set lowp_apply_dense_mlp: false and keep lowp_apply_moe_experts: true."
                )
        if self.enabled and self.precision == "fp8" and self.activation_precision == "fp8":
            raise ValueError(
                "lowp_activation_precision='fp8' beside lowp_precision='fp8' would only move the activations' mxfp8 "
                "blocks from 1x32 to 1x128, as 'fp8' already trains W8A8. Leave it at 'match', or set 'bf16' for "
                "W8A16."
            )
        if self.native and self.activation_precision == "bf16":
            raise ValueError(
                "lowp_backend='native' casts the expert activations inside its kernels (DeepGEMM's to fp8 per 1x128, "
                "MoK's under moe_backend 'mok' to mxfp8 per 1x32), so lowp_activation_precision='bf16' cannot hold "
                "there. Use 'match' ('fp8' too on DeepGEMM's mxfp4 kernel), or lowp_backend='simulated' on moe_backend "
                "'deepep' for weight-only QAT (MoK's experts take 'match' alone)."
            )
        if self.backward_precision == "fp8" and not self.native:
            raise ValueError(
                "lowp_backward_precision='fp8' needs lowp_backend='native' and a low lowp_precision: the simulated "
                "path's backward is bf16 by construction (straight-through gradient)."
            )
        if self.keep_first_blocks < 0 or self.keep_last_blocks < 0:
            raise ValueError(
                f"lowp_keep_first_blocks / lowp_keep_last_blocks must be >= 0, got "
                f"{self.keep_first_blocks} / {self.keep_last_blocks}"
            )
        if self.enabled and not (self.apply_dense_mlp or self.apply_moe_experts):
            raise ValueError(
                f"lowp_precision={self.precision!r} is set but both lowp_apply_dense_mlp "
                f"and lowp_apply_moe_experts are False — low precision would apply to nothing. "
                f"Enable at least one, or set lowp_precision='bf16'."
            )

    def non_default_shape_fields(self) -> list[str]:
        default = LowpSpec()
        return [
            f"lowp_{f.name}"
            for f in fields(self)
            if f.name != "precision" and getattr(self, f.name) != getattr(default, f.name)
        ]


def is_dense_mlp_projection(path: str, shared_expert_attrs: Collection[str]) -> bool:
    """Whether the module at dotted ``path`` is a dense MLP projection: named in :data:`MLP_PROJECTIONS` and held by a
    module at an :data:`MLP_CONTAINERS` attribute or at one of ``shared_expert_attrs``, the shared-expert spellings the
    MoE family specs declare. Keyed on the owner, as Muse Spark's attention gate is ``self_attn.gate_proj``, ZAYA's
    router projection ``mlp.gate.down_proj`` and a per-expert projection ``experts.3.gate_proj``."""
    owner, _, projection = path.rpartition(".")
    if projection not in MLP_PROJECTIONS:
        return False
    owner_attr = owner.rpartition(".")[2]
    return owner_attr in MLP_CONTAINERS or owner_attr in shared_expert_attrs


def kept_block_indices(n_blocks: int, keep_first: int, keep_last: int) -> set[int]:
    """Out-of-range ends clamp, so keeping more blocks than exist keeps all of them."""
    kept = set(range(keep_first)) | {n_blocks - 1 - i for i in range(keep_last)}
    return {block for block in kept if 0 <= block < n_blocks}
