"""Top-k decisions a reference run makes, captured and pinned on a second run of the same model code. Each top-k call
is keyed by the source line that makes it, so the calls both runs make through one module's code (a router's, a
sparse-attention indexer's) pair up in order, while a call site only one run holds, such as an EP layer's own routing,
runs free."""

import collections
import dataclasses
import math
import os
import sys

import torch
from torch.overrides import TorchFunctionMode

_TOPK = (torch.topk, torch.Tensor.topk)
_TORCH_DIR = os.path.dirname(torch.__file__) + os.sep


@dataclasses.dataclass
class PinnedSite:
    """One call site's paired calls: their selections, the selections that took the capture's pick, and the largest
    regret, the score sum the run's own pick held over the pinned one, in the units of the scores the site ranks."""

    calls: int = 0
    rows: int = 0
    pinned_rows: int = 0
    max_regret: float = 0.0


def _call_site() -> tuple[str, int]:
    """The first frame above this module and torch's own code: the line that asked for the top-k."""
    frame = sys._getframe(1)
    while frame.f_code.co_filename == __file__ or frame.f_code.co_filename.startswith(_TORCH_DIR):
        frame = frame.f_back
    return frame.f_code.co_filename, frame.f_lineno


def _topk_dim(args: tuple, kwargs: dict) -> int:
    """``dim`` as ``torch.topk(input, k, dim)`` and ``Tensor.topk(self, k, dim)`` both take it."""
    return kwargs.get("dim", args[2] if len(args) > 2 else -1)


def _regrets(own: torch.Tensor, pinned: torch.Tensor, dim: int) -> torch.Tensor:
    """Per selection, how far the pinned pick's scores sum from the run's own top-k scores, both sorted alike: zero
    where they agree, ``-inf`` against ``-inf`` included."""
    own, pinned = own.float().sort(dim).values, pinned.float().sort(dim).values
    return torch.where(own == pinned, 0.0, own - pinned).abs().sum(dim)


class TopkCapture(TorchFunctionMode):
    """While active, records each top-k call's indices under its call site, in call order (``by_site``)."""

    def __init__(self):
        super().__init__()
        self.by_site: dict[tuple[str, int], list[torch.Tensor]] = collections.defaultdict(list)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func in _TOPK:
            self.by_site[_call_site()].append(result.indices.detach().clone())
        return result


class TopkPin(TorchFunctionMode):
    """While active, a top-k call at a site ``capture`` holds takes that site's next captured pick wherever its own
    pick differs, its values gathered from its own input, so a gradient through them stays this run's; a call at a site
    the capture never reached runs free. Raises when a site is called past its captures, when a pinned pick takes a
    candidate this run masked to ``-inf``, or on exit when a site this run reached was left short of its captures.
    ``sites`` keeps each paired site's :class:`PinnedSite`."""

    def __init__(self, capture: TopkCapture):
        super().__init__()
        self._queues = {site: list(calls) for site, calls in capture.by_site.items()}
        self._captured = {site: len(calls) for site, calls in capture.by_site.items()}
        self.sites: dict[tuple[str, int], PinnedSite] = collections.defaultdict(PinnedSite)
        self.unpaired_calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        if func not in _TOPK:
            return result
        site = _call_site()
        queue = self._queues.get(site)
        if queue is None:
            self.unpaired_calls += 1
            return result
        if not queue:
            raise AssertionError(f"top-k call at {site} past the {self._captured[site]} captured there")
        want = queue.pop(0).to(result.indices.device)
        if want.shape != result.indices.shape:
            raise AssertionError(
                f"top-k at {site}: a captured {tuple(want.shape)} pick for {tuple(result.indices.shape)}"
            )
        dim = _topk_dim(args, kwargs)
        stats = self.sites[site]
        stats.calls += 1
        stats.rows += want.numel() // max(want.shape[dim], 1)
        differs = (want.sort(dim).values != result.indices.sort(dim).values).any(dim=dim, keepdim=True)
        if not differs.any():
            return result
        indices = torch.where(differs, want, result.indices)
        values = args[0].gather(dim, indices)
        regret = _regrets(result.values, values, dim).max().item()
        # Finite unless the two runs mask different candidates, which no round-off does.
        assert math.isfinite(regret), f"top-k at {site}: a pinned pick takes a candidate the run masked ({regret})"
        stats.pinned_rows += int(differs.sum())
        stats.max_regret = max(stats.max_regret, regret)
        return torch.return_types.topk((values, indices))

    def __exit__(self, exc_type, exc_value, traceback):
        super().__exit__(exc_type, exc_value, traceback)
        short = {
            site: f"{self._captured[site] - len(queue)} of {self._captured[site]}"
            for site, queue in self._queues.items()
            if queue and len(queue) < self._captured[site]
        }
        if short and exc_type is None:
            raise AssertionError(f"top-k sites this run reached fewer times than the capture did: {short}")

    def summary(self) -> dict[str, int]:
        return {
            "paired_calls": sum(stats.calls for stats in self.sites.values()),
            "pinned_rows": sum(stats.pinned_rows for stats in self.sites.values()),
            "unpaired_calls": self.unpaired_calls,
        }

    def site_report(self) -> dict[str, dict]:
        """Each paired site, as ``file:line``: its :class:`PinnedSite` and the pinned share of its selections."""
        return {
            f"{os.path.basename(path)}:{line}": dataclasses.asdict(stats)
            | {"pinned_share": stats.pinned_rows / max(stats.rows, 1)}
            for (path, line), stats in self.sites.items()
        }


def check_pinned_share(sites: dict[str, dict], share_max: float) -> None:
    """Raises AssertionError when a pin took the capture's pick on more than ``share_max`` of any paired site's
    selections, ``sites`` being its :meth:`TopkPin.site_report`: round-off flips near-ties, while a wrong router or
    indexer input reroutes wholesale."""
    over = {site: report for site, report in sites.items() if report["pinned_share"] > share_max}
    assert not over, f"top-k sites pinned on over {share_max:.0e} of their selections: {over}"
