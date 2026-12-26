#!/usr/bin/env python
"""Every shipped online and environmental GRPO recipe, SDPG's included, passes the construction refusals of the TRL
options the on-policy trainers would not honor, read off the GRPOConfig its entry script parses."""

import pytest
from trl import GRPOConfig

from halo.trainers.grpo.grpo_rules import reject_unhonored_trl_options
from tests.cpu.config.test_examples_parse import (
    _EXAMPLES,
    # An autouse fixture, imported so the configs validate as on a training host.
    _bf16_capable,  # noqa: F401
    example_id,
    parsed_field,
    parser_for,
    script_for,
)

_RECIPES = [config for config in _EXAMPLES if script_for(config) in ("grpo/online.py", "grpo/environmental.py")]


def test_every_on_policy_grpo_recipe_passes_the_trl_option_refusals(subtests):
    assert len(_RECIPES) > 40, f"expected the shipped online and environmental recipes, found {len(_RECIPES)}"
    for config in _RECIPES:
        with subtests.test(example_id(config)):
            parsed = parser_for(script_for(config)).parse_yaml_file(str(config))
            [grpo_config] = [section for section in parsed if isinstance(section, GRPOConfig)]
            reject_unhonored_trl_options(
                grpo_config,
                use_chunked_grpo_logprobs=parsed_field(parsed, "use_chunked_grpo_logprobs"),
                needs_custom_dataloader=False,
                args=(),
                kwargs={},
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
