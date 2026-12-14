"""Weight-edit run settings. The script reads a JSONL of prompt and completion pairs on one process."""

from dataclasses import dataclass, field
from typing import Any

from halo.config_validation import ValidatedConfig, require_finite, require_int, require_text
from halo.rewards.graders.verifiable import RLVR_REWARD_SOURCES
from halo.rewards.terms import RewardTerm, parse_reward_terms, read_context_files, reject_veto_judges


@dataclass
class WeightEditScriptArguments(ValidatedConfig):
    """The JSONL of prompt and completion strings this run scores, and the optional GRPO reward list."""

    dataset: str = field(
        metadata={"help": "JSONL file of objects with string prompt and completion fields, one object per line."}
    )
    rewards: list[dict[str, Any]] | None = field(
        default=None,
        metadata={
            "help": "Reward terms, each {source, name?, weight?, exponent?, ...} and one reward function, parsed "
            "like online GRPO: 'accuracy', 'format', 'judge' (a veto judge listing checks is refused), "
            "'reward_model' or 'whitecircle'. Unset, the keep uses the completion log-probability. YAML-only. "
            "See agent-docs/training-methods/grpo/rewards/README.md."
        },
    )

    def __post_init__(self) -> None:
        if self.rewards is not None:
            self.rewards = read_context_files(self.rewards)
        super().__post_init__()

    @property
    def reward_terms(self) -> tuple[RewardTerm, ...]:
        """Empty when ``rewards`` is omitted. A veto judge is refused: the keep has no environment objective."""
        if self.rewards is None:
            return ()
        terms = parse_reward_terms(self.rewards, RLVR_REWARD_SOURCES)
        reject_veto_judges(terms, where="weight edit")
        return terms

    def _validate_fields(self) -> None:
        super()._validate_fields()
        self.reward_terms  # noqa: B018  a bad list fails at parse, before the model loads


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
