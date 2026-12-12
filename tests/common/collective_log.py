"""A log of the collectives a live rank issues through ``torch.distributed`` while it is open, each with its group, the
pass it ran in and the code that issued it, for tests holding partner ranks to one collective order."""

import sys

import torch
import torch.distributed as dist

from halo.models.gradient_checkpointing import active_recompute_scope

_COLLECTIVES = ("broadcast", "all_reduce", "all_gather", "all_gather_into_tensor", "reduce_scatter_tensor", "barrier")


class CollectiveLog:
    """Each collective this rank issues, as ``(op, group ranks, shape, dtype, pass, issuer)``. ``group ranks`` is the
    group's global ranks, or ``"world"`` where the call passes no ``group``; ``pass`` is the :attr:`stage` the test
    names (``train`` / ``eval``), or ``recompute`` / ``backward`` inside a backward; ``issuer`` is the two innermost
    frames outside torch, this module and the file that opened the log, by qualified name: the code under test that
    issued it."""

    def __init__(self):
        self.stage = "setup"
        self.events: list[tuple] = []
        self._own_files = (__file__, sys._getframe(1).f_code.co_filename)
        self._originals = {name: getattr(dist, name) for name in _COLLECTIVES}

    def __enter__(self):
        for name, original in self._originals.items():
            setattr(dist, name, self._recorded(name, original))
        return self

    def __exit__(self, *exc_info):
        for name, original in self._originals.items():
            setattr(dist, name, original)
        return False

    def _recorded(self, name, original):
        def recorded(*args, **kwargs):
            group = kwargs.get("group")
            tensor = next((arg for arg in args if isinstance(arg, torch.Tensor)), None)
            self.events.append(
                (
                    name,
                    tuple(dist.get_process_group_ranks(group)) if group is not None else "world",
                    tuple(tensor.shape) if tensor is not None else (),
                    str(tensor.dtype) if tensor is not None else "",
                    self._pass(),
                    self._issuer(),
                )
            )
            return original(*args, **kwargs)

        return recorded

    def _pass(self) -> str:
        if torch._C._current_graph_task_id() == -1:
            return self.stage
        scope = active_recompute_scope()
        return "recompute" if scope is not None and scope.is_recompute else "backward"

    def _issuer(self) -> str:
        frame, names = sys._getframe(1), []
        while frame is not None and len(names) < 2:
            path = frame.f_code.co_filename
            if "/torch/" not in path and path not in self._own_files:
                names.append(frame.f_code.co_qualname)
            frame = frame.f_back
        return ">".join(reversed(names))
