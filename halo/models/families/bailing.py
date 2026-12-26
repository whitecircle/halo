"""The router of Ling 2.0, Ring and Ling 3.0 (remote code) in the fp32 its file writes and the EP layer runs. The file
pins neither its bias, which a bf16 load rounds, nor its matmul and scores, which autocast runs in bf16."""

from types import ModuleType

from halo.models.moe.family_specs import BAILING
from halo.models.router_precision import ensure_selection_bias_pinned, install_autocast_off


def patch_remote_bailing_router(module: ModuleType) -> None:
    """On the modeling module a release ships; idempotent, and inert on any other remote module."""
    for generation in ("V2", "V3"):
        gate = getattr(module, f"BailingMoe{generation}Gate", None)
        if gate is not None:
            ensure_selection_bias_pinned(getattr(module, f"BailingMoe{generation}PreTrainedModel"), BAILING)
            install_autocast_off(gate)
