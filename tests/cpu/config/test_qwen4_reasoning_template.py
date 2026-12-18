#!/usr/bin/env python
"""What a thinking budget and the reasoning effort levels read off Qwen4-35B-A3B's ``tokenizer-compat`` tokenizer and
template, which a run and its vLLM server both use. The generation prompt ends on ``<think>`` at every level the
template takes, where vLLM's budget starts counting, and the close the engine forces is one added token that stays in a
budget-cut turn's scored ids. The template takes ``low`` and ``high``, refuses ``medium`` (so ``random``), renders no
level as ``high``, and closes the block under ``enable_thinking: false`` only with no level."""

import pytest
import torch

from halo.environments.rollout_config import (
    VALID_REASONING_EFFORTS,
    RolloutConfig,
    resolve_reasoning_end_ids,
    resolve_reasoning_end_token_id,
    verify_template_closes_thinking,
    verify_template_states_effort,
)
from halo.environments.rollouts.engine_wire import turn_from_chat_completion
from halo.model_loading.tokenizer_setup import resolve_tokenizer_subfolder_kwargs
from halo.models.upstream.qwen4_processor import RELEASE_TOKENIZER_SUBFOLDER
from halo.trainers.grpo.objective.logratio import zero_engine_forced_closes
from tests.common.qwen4_moe_release import RELEASE_REPO
from tests.common.tokenizers import load_cached_tokenizer

MESSAGES = [{"role": "system", "content": "Probe."}, {"role": "user", "content": "Probe."}]
# vLLM's qwen3 reasoning parser enters and forces these, encoded by the served tokenizer as ReasoningConfig does.
THINK_START, THINK_END = "<think>", "</think>"


@pytest.fixture(scope="module")
def tokenizer():
    return load_cached_tokenizer(RELEASE_REPO, **resolve_tokenizer_subfolder_kwargs(RELEASE_TOKENIZER_SUBFOLDER))


def _render(tokenizer, **kwargs) -> str:
    return tokenizer.apply_chat_template(MESSAGES, tokenize=False, add_generation_prompt=True, **kwargs)


def _ids(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def _marker_id(tokenizer, marker: str) -> int:
    (marker_id,) = tokenizer.encode(marker, add_special_tokens=False)
    assert tokenizer.added_tokens_decoder[marker_id].special
    return marker_id


def test_the_budget_markers_are_single_special_tokens_the_trainer_resolves(tokenizer):
    end = _marker_id(tokenizer, THINK_END)
    _marker_id(tokenizer, THINK_START)
    assert resolve_reasoning_end_ids(tokenizer, THINK_END) == (end,)
    assert resolve_reasoning_end_token_id((end,)) == end, "episode/thinking_cap_turns counts to this one id"


@pytest.mark.parametrize("level", [None, "low", "high"])
def test_every_level_it_takes_ends_the_prompt_on_the_open_block(tokenizer, level):
    """vLLM counts a budget from the last ``<think>`` with no close after it. A server request carrying a level also
    gets ``enable_thinking: true`` from vLLM, where the trainer renders none, and the two prompts must agree."""
    effort = {} if level is None else {"reasoning_effort": level}
    text = _render(tokenizer, **effort)
    assert f"Reasoning effort is set to {level or 'high'}." in text
    ids = _ids(tokenizer, text)
    start, end = _marker_id(tokenizer, THINK_START), _marker_id(tokenizer, THINK_END)
    assert ids[-1] == start and end not in ids
    assert _render(tokenizer, enable_thinking=True, **effort) == text


def test_low_and_high_are_told_apart_and_medium_is_refused(tokenizer):
    verify_template_states_effort(tokenizer, {}, ("low", "high"))
    verify_template_states_effort(tokenizer, {}, (None,), ("low",))
    with pytest.raises(ValueError, match="refuses reasoning_effort='medium'"):
        verify_template_states_effort(tokenizer, {}, VALID_REASONING_EFFORTS)
    with pytest.raises(ValueError, match="refuses reasoning_effort='medium', a level the dataset's"):
        verify_template_states_effort(tokenizer, {}, ("low",), ("medium",))
    # No level renders as high, so rows setting high beside a level-less environment are one contract twice.
    with pytest.raises(ValueError, match="renders the same generation prompt at two of them"):
        verify_template_states_effort(tokenizer, {}, (None,), ("high",))


def test_thinking_off_closes_the_block_and_takes_no_level(tokenizer):
    verify_template_closes_thinking(tokenizer, {})
    closed = _ids(tokenizer, _render(tokenizer, enable_thinking=False))
    assert closed[-2:] == [_marker_id(tokenizer, THINK_START), _marker_id(tokenizer, THINK_END)]
    verify_template_states_effort(tokenizer, {"enable_thinking": False}, (None,))
    for levels, row_levels in ((("low",), ()), ((None,), ("high",))):
        with pytest.raises(ValueError, match="refuses it with enable_thinking: false, which rollout_thinking: false"):
            verify_template_states_effort(tokenizer, {"enable_thinking": False}, levels, row_levels)


def _vllm_reply(ids: list[int], logprobs: list[float]) -> dict:
    """A chat completion as vLLM returns it under ``--return-tokens-as-token-ids``."""
    content = [{"token": f"token_id:{i}", "logprob": lp} for i, lp in zip(ids, logprobs, strict=True)]
    return {
        "choices": [{"message": {"content": "4"}, "logprobs": {"content": content}, "finish_reason": "stop"}],
        "usage": {"completion_tokens": len(ids)},
    }


@pytest.mark.parametrize("forced", [True, False], ids=["budget_cut", "closed_by_the_model"])
def test_a_budget_cut_turn_keeps_its_close_in_the_scored_ids_at_ratio_zero(tokenizer, forced):
    """The engine writes a 1e9 logit for the close at the budget, so its sampled log-prob is exactly 0; the trainer
    scores the sampled ids and zeroes that token's ratio, and only that token's."""
    end = _marker_id(tokenizer, THINK_END)
    reasoning = _ids(tokenizer, "Two and two make four")
    answer = [*_ids(tokenizer, "4"), tokenizer.convert_tokens_to_ids("<|im_end|>")]
    ids = [*reasoning, end, *answer]
    logprobs = [-0.5] * len(reasoning) + [0.0 if forced else -0.2] + [-0.3] * len(answer)
    turn = turn_from_chat_completion(_vllm_reply(ids, logprobs), RolloutConfig(capture_token_ids=True))
    assert turn.token_ids == ids and turn.token_logprobs == logprobs
    width = len(ids)
    ratio, zeroed = zero_engine_forced_closes(
        torch.ones(1, width),
        torch.tensor([turn.token_logprobs]),
        torch.ones(1, width),
        torch.tensor([True]),
        torch.tensor([turn.token_ids]),
        resolve_reasoning_end_ids(tokenizer, THINK_END),
    )
    expected = [index == len(reasoning) and forced for index in range(width)]
    assert zeroed[0].tolist() == expected
    assert ratio[0].tolist() == [0.0 if flag else 1.0 for flag in expected]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
