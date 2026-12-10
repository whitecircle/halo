"""Concrete ``EPMoELayerBase`` subclasses for CPU tests, a rank's real EP layer on stubbed process groups, and DeepEP's
transport on a real gloo dispatch group. A new abstract method on the real base surfaces here, and each test's export
contract stays visible in its own file."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn

from halo.distributed.expert_parallel import config as ep_config_module
from halo.distributed.expert_parallel.deepep import dispatcher as dispatcher_module
from halo.distributed.expert_parallel.deepep.backends import DeepEPBackend
from halo.distributed.expert_parallel.moe_layer import layer as layer_module
from halo.distributed.expert_parallel.moe_layer.gather import EPGatherMixin
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.models.moe.family_specs import MoEFamilySpec
from tests.common.parallelism import stubbed_rank_ep_config


class LoopbackBackend(DeepEPBackend):
    """Every token returns to the rank that sent it, so each op is the identity; each is logged as ``(op,
    dispatcher, handle)``."""

    def __init__(self, dispatcher, log: list):
        super().__init__(dispatcher)
        self._log = log
        self.counts: list[tuple[int, ...]] = []

    def ensure(self, num_tokens: int, num_topk: int, *, deterministic: bool) -> None:
        pass

    def dispatch_forward(self, x, topk_idx, topk_weights):
        handle = f"handle{len(self._log)}"
        self._log.append(("dispatch_forward", self._d, handle))
        counts = tuple(torch.bincount(topk_idx[topk_idx >= 0], minlength=self._d.num_experts).tolist())
        self.counts.append(counts)
        return x.clone(), topk_idx.clone(), topk_weights.clone(), handle, counts

    def dispatch_backward(self, grad_recv_x, grad_recv_topk_weights, handle):
        self._log.append(("dispatch_backward", self._d, handle))
        grad_topk_weights = None if grad_recv_topk_weights is None else grad_recv_topk_weights.clone()
        return grad_recv_x.clone(), grad_topk_weights

    def combine_forward(self, x, topk_weights, handle):
        self._log.append(("combine_forward", self._d, handle))
        return x.clone()

    def combine_backward(self, grad_combined_x, handle):
        self._log.append(("combine_backward", self._d, handle))
        return grad_combined_x.clone()


class GlooDispatchBackend(DeepEPBackend):
    """DeepEP's four ops over the dispatcher's real dispatch group on gloo: every rank gathers the group's tokens and
    keeps those routed to its experts, with the other picks at -1 and weight 0, and a combine sums each token's partial
    outputs back on the rank that sent it. Every rank of the group must send as many tokens."""

    def ensure(self, num_tokens: int, num_topk: int, *, deterministic: bool) -> None:
        pass

    def dispatch_forward(self, x, topk_idx, topk_weights):
        group = self._d.dispatch_group
        experts_per_rank = self._d.num_experts // dist.get_world_size(group)
        first = dist.get_rank(group) * experts_per_rank
        group_idx = self._gathered(topk_idx)
        local = (group_idx >= first) & (group_idx < first + experts_per_rank)
        received = local.any(dim=-1)
        recv_idx = torch.where(local, group_idx - first, -1)[received]
        recv_weights = torch.where(local, self._gathered(topk_weights), 0.0)[received]
        counts = tuple(torch.bincount(recv_idx[recv_idx >= 0], minlength=experts_per_rank).tolist())
        return self._gathered(x)[received], recv_idx, recv_weights, (received, local, x.shape[0]), counts

    def dispatch_backward(self, grad_recv_x, grad_recv_topk_weights, handle):
        received, local, tokens = handle
        grad_x = self._summed_to_senders(grad_recv_x, received, tokens)
        if grad_recv_topk_weights is None:
            return grad_x, None
        grad_weights = torch.where(local[received], grad_recv_topk_weights, 0.0)
        return grad_x, self._summed_to_senders(grad_weights, received, tokens)

    def combine_forward(self, x, topk_weights, handle):
        received, _local, tokens = handle
        return self._summed_to_senders(x, received, tokens)

    def combine_backward(self, grad_combined_x, handle):
        received, _local, _tokens = handle
        return self._gathered(grad_combined_x)[received]

    def _gathered(self, tensor: torch.Tensor) -> torch.Tensor:
        """COLLECTIVE over the dispatch group: every rank's ``tensor`` stacked in group-rank order."""
        group = self._d.dispatch_group
        parts = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group))]
        dist.all_gather(parts, tensor.contiguous(), group=group)
        return torch.cat(parts)

    def _summed_to_senders(self, rows: torch.Tensor, received: torch.Tensor, tokens: int) -> torch.Tensor:
        """COLLECTIVE over the dispatch group: ``rows`` (one per received token) summed over the group onto the rows of
        the rank that sent each token."""
        group = self._d.dispatch_group
        full = rows.new_zeros(received.numel(), *rows.shape[1:])
        full[received] = rows
        dist.all_reduce(full, group=group)
        rank = dist.get_rank(group)
        return full[rank * tokens : (rank + 1) * tokens].clone()


@contextmanager
def gloo_ep_dispatch() -> Iterator[None]:
    """EP layers built and run inside dispatch through :class:`GlooDispatchBackend` on their real dispatch group, with
    DeepEP's index dtype and no native extension."""
    with (
        patch.object(dispatcher_module, "deep_ep_available", return_value=True),
        patch.object(dispatcher_module, "deep_ep", return_value=SimpleNamespace(topk_idx_t=torch.int64)),
        patch.object(dispatcher_module, "build_ep_backend", lambda dispatcher, _kind: GlooDispatchBackend(dispatcher)),
    ):
        yield


class ReadyGather:
    """An issued expert gather whose result is already in hand."""

    def __init__(self, tensors: dict):
        self._tensors = tensors

    def finish(self) -> dict:
        return self._tensors


class ReadyGatherMixin:
    """The weight sync's issue-then-finish seam for a stub that defines only ``gather_expert_state_dict``."""

    def start_gather_expert_state_dict(self, *, device="cpu", merge_lora=False, retain=True, dst=None, stream=None):
        return ReadyGather(self.gather_expert_state_dict(device=device, merge_lora=merge_lora, retain=retain))


class StubEPLayerBase(EPMoELayerBase):
    """An EP MoE layer constructible with no live EP groups; its spec claims no ``model_type``, so it never joins the
    roster."""

    FAMILY = MoEFamilySpec(model_types=())

    def __init__(self):
        nn.Module.__init__(self)  # EPMoELayerBase.__init__ needs live EP groups.
        self._expert_lora_attrs = frozenset()
        self._lowp = None  # As EPMoELayerBase.__init__ sets it: no lowp conversion.

    def forward(self, hidden_states, **kwargs):
        raise NotImplementedError(f"{type(self).__name__} is a state/export stub — its forward is never exercised")


def bare_ep_layer(cls: type[EPMoELayerBase], **expert_params):
    """``cls`` without its constructor, holding what the export reads on one process and ``expert_params``; its real
    gather runs at world size 1."""
    layer = object.__new__(cls)
    nn.Module.__init__(layer)
    layer._expert_lora_attrs = frozenset()
    layer.expert_tp_size = 1
    layer.expert_tp_group = "expert-tp-group"
    layer.ep_config = SimpleNamespace(ep_size=1, dispatch_ep_group="dispatch-ep-group")
    for name, tensor in expert_params.items():
        setattr(layer, name, nn.Parameter(torch.as_tensor(tensor)))
    return layer


class _NoDispatcher:
    """DeepEP's stand-in for a layer whose expert compute a test calls on a dispatched view."""

    def __init__(self, *args, **kwargs):
        pass


@contextmanager
def no_ep_dispatcher() -> Iterator[None]:
    """EP layers built inside take no DeepEP transport, so a rank's slice is checkable with no live group."""
    with patch.object(layer_module, "DeepEPDispatcher", _NoDispatcher):
        yield


def stubbed_rank_ep_layer(
    layer_cls: type[EPMoELayerBase],
    block: nn.Module,
    world_size: int,
    ep_size: int,
    rank: int,
    *,
    grouped: bool,
    weights_already_sharded: bool = False,
    **config_fields,
) -> EPMoELayerBase:
    """Rank ``rank``'s ``layer_cls`` around ``block`` at ``ep_size``-way dispatch and quotient expert TP, with no
    dispatcher. ``grouped`` makes ``grouped_gemm_enabled`` hold, as on SM90+. Built outside the stubbed groups, so no
    grad-sync hook registers."""
    config = stubbed_rank_ep_config(world_size, ep_size, rank, layer_cls.detect_num_experts(block), **config_fields)
    with (
        patch.object(layer_module, "DeepEPDispatcher", _NoDispatcher),
        patch.object(ep_config_module, "supports_grouped_mm", return_value=grouped),
    ):
        return layer_cls(block, config, weights_already_sharded=weights_already_sharded)


def signed_zero_nan(values: torch.Tensor) -> torch.Tensor:
    """``values`` with a negative zero and a NaN payload in front, cast to bf16: bytes a float sum would change."""
    values.view(-1)[0] = -0.0
    values.view(-1)[1] = float("nan")
    return values.to(torch.bfloat16)


class GatherStubLayer(EPGatherMixin, nn.Module):
    """A fused-layout expert layer holding the given frozen ``gate_up_proj`` and ``down_proj`` shards."""

    has_expert_lora = False

    def __init__(
        self, family: MoEFamilySpec, gate_up_proj, down_proj, *, process_group, dispatch_ep_group, ep_size: int
    ):
        nn.Module.__init__(self)
        self.FAMILY = family
        self.ep_config = SimpleNamespace(
            process_group=process_group, dispatch_ep_group=dispatch_ep_group, ep_size=ep_size
        )
        self.expert_tp_group, self.expert_tp_size = None, 1
        self.expert_lora_scaling, self._expert_lora_attrs = 1.0, frozenset()
        self.gate_up_proj = nn.Parameter(gate_up_proj, requires_grad=False)
        self.down_proj = nn.Parameter(down_proj, requires_grad=False)

    def _base_expert_named_params(self):
        return [("gate_up_proj", self.gate_up_proj), ("down_proj", self.down_proj)]

    expert_named_params = _base_expert_named_params


class RecordingForwarder:
    """Keeps a clone of every tensor sent to it."""

    def __init__(self):
        self.sent: dict[str, torch.Tensor] = {}

    def send(self, name: str, tensor: torch.Tensor, *, bounded: bool = True) -> None:
        self.sent[name] = tensor.clone()

    def flush(self) -> None:
        pass
