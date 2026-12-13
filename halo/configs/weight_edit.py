"""Weight-edit run settings. The script reads a JSONL of prompt and completion pairs on one process."""

from dataclasses import dataclass, field

from halo.config_validation import ValidatedConfig, require_finite, require_int, require_text


@dataclass
class WeightEditScriptArguments:
    """The JSONL of prompt and completion strings this run scores."""

    dataset: str = field(
        metadata={"help": "JSONL file of objects with string prompt and completion fields, one object per line."}
    )


@dataclass
class WeightEditConfig(ValidatedConfig):
    """Step count, noise scale, seed, output directory and an optional resume directory."""

    steps: int = field(default=20, metadata={"help": "How many nudge-score-keep steps to run."})
    sigma: float = field(
        default=1e-3, metadata={"help": "Standard deviation of the Gaussian nudge on each LoRA B matrix."}
    )
    seed: int = field(
        default=0,
        metadata={"help": "Run seed. Each step draws from (seed << 32) + step, so the seed must fit in 32 bits."},
    )
    output_dir: str = field(
        default="checkpoints/weight-edit",
        metadata={"help": "Directory the adapter and weight_edit_state.json are written to."},
    )
    resume_from_checkpoint: str | None = field(
        default=None,
        metadata={
            "help": "A saved weight-edit directory. true is refused; there is no search for a newest checkpoint."
        },
    )

    def _validate_fields(self) -> None:
        owner = type(self).__name__
        require_int(owner, ge=1, steps=self.steps)
        require_finite(owner, gt=0, sigma=self.sigma)
        require_int(owner, ge=0, lt=2**32, seed=self.seed)
        require_text(owner, output_dir=self.output_dir)
        if self.resume_from_checkpoint is not None:
            require_text(owner, resume_from_checkpoint=self.resume_from_checkpoint)
