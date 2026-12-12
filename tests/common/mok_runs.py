"""What a GPU row on ``moe_backend: mok`` builds and how it is judged: the tiny-model fields MoK's kernels take, its MXFP8
recipe, and which EP layers the run's forwards really sent through MoK, in which recipe."""

import functools

import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.mok import MOK_ALIGN, MoKExperts
from halo.kernels.lowp.spec import LowpSpec
from tests.common.distributed import world_all

MOK_TINY_OVERRIDES = {"hidden_size": MOK_ALIGN, "moe_intermediate_size": MOK_ALIGN}
MOK_MXFP8 = LowpSpec(precision="fp8", backend="native", backward_precision="fp8", apply_dense_mlp=False)


class MoKLaunches:
    """Every MoK forward of the process from :meth:`install` until another install, by the ``MoKExperts`` that ran it:
    the ``mxfp8`` flag its layer handed it. The warm-up calls the kernels past ``__call__`` and is not counted."""

    def __init__(self):
        self._recipes: dict[int, list[bool]] = {}

    def install(self) -> "MoKLaunches":
        """Make this the process's one recorder of ``MoKExperts`` calls, in place of any installed before."""
        call = getattr(MoKExperts.__call__, "__wrapped__", MoKExperts.__call__)

        @functools.wraps(call)
        def recorded(experts, x, top_experts, router_weights, banks, mxfp8=False):
            self._recipes.setdefault(id(experts), []).append(mxfp8)
            return call(experts, x, top_experts, router_weights, banks, mxfp8)

        MoKExperts.__call__ = recorded
        return self

    def checks(self, model: nn.Module, *, mxfp8: bool, device, prefix: str = "") -> dict[str, bool]:
        """COLLECTIVE. Whether, on every rank, each EP layer of ``model`` builds its routed experts on MoK and sent its
        forwards through them, every one in the recipe ``mxfp8`` names. Forgets what it recorded, so a model built
        next is judged on its own forwards."""
        layers = [layer for _, layer in named_ep_layers(model)]
        built = bool(layers) and all(isinstance(layer.dispatcher, MoKExperts) for layer in layers)
        recipes = [self._recipes.get(id(layer.dispatcher), []) for layer in layers]
        self._recipes.clear()
        return {
            f"{prefix}every_ep_layer_builds_mok": world_all(built, device),
            f"{prefix}every_ep_layer_ran_mok": world_all(built and all(recipes), device),
            f"{prefix}every_mok_forward_ran_{'mxfp8' if mxfp8 else 'bf16'}": world_all(
                built and all(set(flags) == {mxfp8} for flags in recipes), device
            ),
        }
