"""Weight-edit trainer. ``train`` builds a perturbation, scores it, and applies the edit.

The shared loop is refused: it would run a backward pass and an optimizer step.
"""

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

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "WeightEditTrainer is a stub. Fill build_perturbation, resolve_reward, and apply_edit, "
            "then construct the trainer. train() does not run the stock training loop."
        )

    def train(self, resume_from_checkpoint=None, *args, **kwargs):
        """Build a perturbation, score it, and apply the edit. Does not call the stock training loop."""
        perturbation = self.build_perturbation()
        reward = self.resolve_reward(perturbation)
        self.apply_edit(perturbation, reward)

    def build_perturbation(self):
        """The candidate weight change for this step. Raises until the perturbation exists."""
        raise NotImplementedError(
            "build_perturbation is a stub. It has to make the weight perturbation this step will score."
        )

    def resolve_reward(self, perturbation):
        """The reward for ``perturbation``. Raises until a reward is computed."""
        raise NotImplementedError(
            "resolve_reward is a stub. It has to score the perturbation. The score is not a gradient."
        )

    def apply_edit(self, perturbation, reward):
        """Write the accepted edit onto the model. Raises until the edit is applied."""
        raise NotImplementedError("apply_edit is a stub. It has to apply the weight change the reward accepted.")
