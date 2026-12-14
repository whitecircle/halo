"""Weight-edit run settings. One process, the GRPO dataset loader, and an optional GRPO reward list."""

from dataclasses import dataclass, field
from typing import Any

from halo.config_validation import ValidatedConfig, present, require_finite, require_int, require_text
from halo.configs.script_arguments import DEFAULT_ANSWER_FIELD
from halo.rewards.graders.verifiable import RLVR_REWARD_SOURCES
from halo.rewards.terms import RewardTerm, parse_reward_terms, read_context_files, reject_veto_judges


@dataclass
class WeightEditScriptArguments(ValidatedConfig):
    """Dataset fields ``load_script_datasets`` reads, plus the optional GRPO ``rewards`` list."""

    dataset: str | list[str] = field(
        metadata={
            "help": "Dataset source: an `org/name[:config][@split]` hub id, an `s3://` URI, a directory written "
            "by `save_to_disk`, or a single .jsonl/.json/.parquet/.arrow/.csv file. Can be a list of any of these. "
            "Rows need a prompt column and a completion string. A row may set split to train (the default) or "
            "held_out."
        },
    )
    dataset_ratio: float | None = field(
        default=None,
        metadata={
            "help": "How much of each dataset to take, between 0 and 1. A single value applies to every dataset; "
            "a YAML list gives one ratio per entry in `dataset`."
        },
    )
    test_size: float | None = field(
        default=None,
        metadata={
            "help": "Test split proportion, like 0.05; unset keeps the dataset's own split, and a train-only source "
            "has no held-out rows. Set on a dataset that already has a test split, it concatenates the two and "
            "re-splits. The test split is scored and does not decide the keep. Ignored when a row's split field "
            "marks held_out."
        },
    )
    prompt_field: str = field(
        default="prompt",
        metadata={"help": "Dataset column holding the prompt, a string or a conversation list."},
    )
    answer_field: str = field(
        default=DEFAULT_ANSWER_FIELD,
        metadata={"help": "Dataset column holding the ground-truth answer a reward verifies against."},
    )
    tools_field: str | None = field(
        default=None,
        metadata={
            "help": "Dataset column holding tool definitions, checked at load the way the GRPO loader checks it."
        },
    )
    reasoning_effort_field: str | None = field(
        default=None,
        metadata={
            "help": "Dataset column holding each row's reasoning-effort level, checked at load the way the GRPO "
            "loader checks it."
        },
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
        owner = type(self).__name__
        sources = self.dataset if isinstance(self.dataset, list) else [self.dataset]
        if not sources:
            raise ValueError(f"{owner}: dataset must name at least one source.")
        for source in sources:
            require_text(owner, dataset=source)
        if self.dataset_ratio is not None:
            ratios = self.dataset_ratio if isinstance(self.dataset_ratio, list) else [self.dataset_ratio]
            for ratio in ratios:
                require_finite(owner, gt=0, le=1, dataset_ratio=ratio)
        require_finite(owner, gt=0, lt=1, why=" (a proportion)", **present(test_size=self.test_size))
        require_text(owner, prompt_field=self.prompt_field, answer_field=self.answer_field)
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
