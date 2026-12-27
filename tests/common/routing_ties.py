"""A router's nearest tie, for tests that make one rank route a token apart: a block initialized at release router
scale, its sorted top-k picks, and the least seeded nudge of the nearest-tie token that changes them."""

import torch
import torch.nn as nn

# Relative sizes tried in order, each with NUDGE_DRAWS seeded directions, for the least nudge that flips a pick.
NUDGE_SCALES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
NUDGE_DRAWS = 32


def init_at_release_router_scale(block: nn.Module, seed: int) -> None:
    """Seeded draws for every parameter of ``block``: std 0.05 for a router (``gate.`` / ``router.``), whose logits
    then sit near one so the k-th pick carries weight like the first's, and 0.1 for the rest."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in sorted(block.named_parameters()):
            std = 0.05 if name.startswith(("gate.", "router.")) else 0.1
            param.copy_(torch.randn(param.shape, generator=generator).to(param) * std)


def partner_noise(index: int, noise: dict[int, torch.Tensor], adds: bool, *, scale: float, seed: int):
    """A decoder pre-hook adding, where ``adds``, the same seeded noise to the layer's hidden states at every call: the
    forward, the recompute and the eval pass. ``noise`` keeps each layer's draw."""

    def add_noise(module, args, kwargs):
        if not adds:
            return None
        hidden = args[0] if args else kwargs["hidden_states"]
        if index not in noise:
            draw = torch.randn(hidden.shape, generator=torch.Generator().manual_seed(seed + index))
            noise[index] = scale * hidden.detach().std() * draw.to(hidden)
        if args:
            return (hidden + noise[index], *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": hidden + noise[index]}

    return add_noise


def topk_picks(router: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """``router``'s top-k set per token (its last output), sorted; through ``forward``, past any hook."""
    return router.forward(x)[-1].sort(dim=-1).values


def nudge_nearest_tie(router: nn.Module, x: torch.Tensor, seed: int) -> tuple[int, torch.Tensor]:
    """The token of ``x`` [T, H] nearest a top-k tie on ``router``'s scores (its first output) and the least seeded
    nudge of that token alone that changes its picks. Raises if none does, as the test's premise fails."""
    with torch.no_grad():
        scores, picks = router.forward(x)[0].float(), topk_picks(router, x)
        top_k = picks.shape[-1]
        ranked = scores.topk(top_k + 1, dim=-1).values
        token = int((ranked[:, top_k - 1] - ranked[:, top_k]).argmin())
        generator = torch.Generator().manual_seed(seed)
        for scale in NUDGE_SCALES:
            for _ in range(NUDGE_DRAWS):
                delta = torch.zeros_like(x)
                direction = torch.randn(x.shape[-1], generator=generator).to(x)
                delta[token] = scale * x[token].norm() * direction / direction.norm()
                if not torch.equal(topk_picks(router, x + delta)[token], picks[token]):
                    return token, delta
    raise AssertionError("premise: no nudge of the nearest-tie token changes its picks")
