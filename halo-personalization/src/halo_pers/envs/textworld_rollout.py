"""Mean TextWorld quest return by sampling commands from a causal LM."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from halo_pers.envs.textworld_two_room import run_episode


def sample_command(
    model,
    tokenizer,
    observation: str,
    *,
    seed: int,
    temperature: float = 0.7,
    max_new_tokens: int = 24,
) -> str:
    """One greedy-ish sample from ``observation`` as the prompt (chat template when available)."""
    device = next(model.parameters()).device
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": observation}]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    else:
        prompt = observation
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    gen_kwargs: dict = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
    }
    if temperature > 0:
        gen_kwargs["temperature"] = temperature
    with torch.no_grad():
        torch.manual_seed(seed)
        outputs = model.generate(**inputs, **gen_kwargs)
    new_ids = outputs[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_ids, skip_special_tokens=True)


def mean_rollout_return(
    model,
    tokenizer,
    episode_seeds: Sequence[int],
    *,
    rollout_seed_base: int = 0,
    temperature: float = 0.7,
) -> float:
    """Mean quest score (0–3) over ``episode_seeds``, pairing each with ``rollout_seed_base + index``."""
    if not episode_seeds:
        raise ValueError("mean_rollout_return needs at least one episode seed.")
    total = 0.0
    for index, env_seed in enumerate(episode_seeds):
        gen_seed = rollout_seed_base + index

        def command_fn(observation: str, step: int, *, _gen_seed: int = gen_seed) -> str:
            return sample_command(
                model,
                tokenizer,
                observation,
                seed=_gen_seed + step * 9973,
                temperature=temperature,
            )

        total += run_episode(command_fn, seed=int(env_seed))
    return total / len(episode_seeds)


def rollout_score_closure(
    model,
    tokenizer,
    episode_seeds: Sequence[int],
    *,
    rollout_seed_base: int = 0,
    temperature: float = 0.7,
):
    """Return a zero-arg callable suitable for ``WeightEditTrainer.rollout_score_fn``."""

    def score() -> float:
        return mean_rollout_return(
            model,
            tokenizer,
            episode_seeds,
            rollout_seed_base=rollout_seed_base,
            temperature=temperature,
        )

    return score
