"""Weight-edit trainer. ``train`` builds a perturbation, applies it as an edit, and checks the weight moved by it.

The shared loop is refused: it would run a backward pass and an optimizer step.
"""

import torch
from transformers import Trainer

from halo.trainers.distributed_trainer import DistributedTrainerMixin


class WeightEditTrainer(DistributedTrainerMixin, Trainer):
    """A trainer whose update is a weight edit scored by a reward."""

    SKIPS_GRADIENT_UPDATE = True
    # No sequence forward. The edit is applied to the whole model.
    FORWARD_ROWS_PER_EXAMPLE = 1
    PP_REFUSAL = (
        "a weight edit is applied to the whole model, so it cannot be expressed as a "
        "last-stage function of one pipeline stage's logits and labels"
    )

    weight: torch.Tensor | None = None

    def __init__(self, *args, **kwargs):
        weight = kwargs.pop("weight", None)
        if args or kwargs:
            raise NotImplementedError(
                "WeightEditTrainer takes only weight= for now; a model, training arguments and datasets are not "
                f"wired yet (got {len(args)} positional and {sorted(kwargs)} keyword arguments)."
            )
        self.weight = weight

    def train(self, resume_from_checkpoint=None, *args, **kwargs):
        """Apply one edit and raise ``RuntimeError`` unless the weight moved by exactly its delta.

        Without a weight it starts from the 4 x 4 ``arange`` fixture. Does not call the stock training loop.
        """
        if self.weight is None:
            self.weight = torch.arange(16.0).reshape(4, 4)
        perturbation = self.build_perturbation()
        before = self.weight.clone()
        self.apply_edit(perturbation)
        b, a = perturbation
        delta = b @ a
        if not torch.equal(self.weight - before, delta):
            raise RuntimeError(
                f"the edit did not add the expected delta {delta.tolist()}: "
                f"before {before.tolist()}, after {self.weight.tolist()}"
            )

    def build_perturbation(self):
        """The rank-one mock LoRA pair ``(B, A)``; ``B @ A`` adds exactly +1 to every element of a 4 x 4 weight."""
        return torch.ones(4, 1), torch.ones(1, 4)

    def resolve_reward(self, perturbation):
        """The reward for ``perturbation``. Raises until a reward is computed."""
        raise NotImplementedError(
            "resolve_reward is a stub. It has to score the perturbation. The score is not a gradient."
        )

    def apply_edit(self, perturbation, reward=None):
        """Add ``B @ A`` to ``weight`` in place."""
        b, a = perturbation
        self.weight.add_(b @ a)
