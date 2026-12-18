"""Two-room TextWorld quest and the command sampler that scores a LoRA on it."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import torch
from textworld.core import EnvInfos
from textworld.generator import GameMaker

from halo.environments.tasks.textworld_capture import command_prompt

MAX_COMMANDS_PER_EPISODE = 8
QUEST_COMMANDS = ("go north", "take apple", "eat apple")

_ENV_INFOS = EnvInfos(
    admissible_commands=True,
    description=True,
    facts=True,
    inventory=True,
    objective=True,
)


def _fact_keys(facts) -> set[tuple[str, tuple[str, ...]]]:
    return {(fact.name, tuple(argument.name for argument in fact.arguments)) for fact in facts}


def quest_score_from_facts(facts) -> int:
    """Return 0–3 from quest progress: kitchen, apple in inventory, apple eaten."""
    names = _fact_keys(facts)
    score = 0
    if ("at", ("P", "kitchen")) in names:
        score += 1
    if ("in", ("apple", "I")) in names:
        score += 1
    if ("eaten", ("apple",)) in names:
        score += 1
    return score


def resolve_remaining_goal(facts) -> str:
    """The one step still left. Empty once the apple has been eaten."""
    names = _fact_keys(facts)
    if ("eaten", ("apple",)) in names:
        return ""
    if ("in", ("apple", "I")) in names:
        return "Eat the apple."
    return "Take the apple and eat it."


def normalize_command(text: str) -> str:
    """First line only, trimmed, cut at the first period."""
    line = text.strip().splitlines()[0] if text.strip() else ""
    period = line.find(".")
    if period >= 0:
        line = line[:period]
    return line.strip()


def build_observation(game_state) -> str:
    """Remaining step, room text, inventory, admissible commands, and a one-command reply line.

    The compiled quest paragraph is left out. The step is the apple's live fact: take it
    while it is not carried, eat it once it is in the inventory, and no goal once it is eaten.
    """
    parts = [resolve_remaining_goal(game_state.facts), game_state.description.strip()]
    inventory = (game_state.inventory or "").strip()
    if inventory:
        parts.append(inventory)
    commands = list(game_state.admissible_commands or [])
    if commands:
        parts.append("Admissible commands: " + ", ".join(commands))
    parts.append("Reply with one command.")
    return "\n\n".join(part for part in parts if part)


@lru_cache(maxsize=1)
def compiled_game_path() -> str:
    """Absolute path to the compiled ``.z8`` game file (built on first use)."""
    import textworld  # noqa: PLC0415

    maker = GameMaker()
    bedroom = maker.new_room("bedroom")
    kitchen = maker.new_room("kitchen")
    maker.connect(bedroom.north, kitchen.south)
    apple = maker.new(type="f", name="apple")
    kitchen.add(apple)
    maker.add_fact("edible", apple)
    maker.set_player(bedroom)
    maker.set_quest_from_commands(list(QUEST_COMMANDS))

    root = Path(textworld.__file__).resolve().parent.parent / ".halo_pers_textworld"
    root.mkdir(parents=True, exist_ok=True)
    game = root / "two_room_apple.z8"
    if not game.is_file():
        maker.compile(game)
    return str(game)


def open_quest_env():
    """Start a TextWorld env for the two-room quest."""
    import textworld  # noqa: PLC0415

    return textworld.start(compiled_game_path(), request_infos=_ENV_INFOS)


def run_episode(command_fn, *, seed: int, max_commands: int = MAX_COMMANDS_PER_EPISODE) -> int:
    """Play one episode; ``command_fn(observation, step_index)`` returns the next command string."""
    import random  # noqa: PLC0415

    random.seed(seed)
    env = open_quest_env()
    try:
        game_state = env.reset()
        done = False
        for step in range(max_commands):
            observation = build_observation(game_state)
            command = normalize_command(command_fn(observation, step))
            if not command:
                continue
            game_state, _reward, done = env.step(command)
            if done:
                break
        fact_score = quest_score_from_facts(game_state.facts)
        if done and game_state.score >= 1:
            return max(fact_score, 3)
        return fact_score
    finally:
        env.close()


def prompt_tensors(tokenizer, observation: str, device):
    """Token ids for one command. The last position is the token that chooses the command."""
    return tokenizer(command_prompt(tokenizer, observation), return_tensors="pt").to(device)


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
    inputs = prompt_tensors(tokenizer, observation, device)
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
