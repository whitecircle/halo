"""HoverAviary episode return for the weight-edit keep, on a tied four-rotor row."""

import numpy as np
import torch

from halo.trainers.weight_edit.trainer import WeightEditTrainer

_OBSERVATION = 12
_ROTORS = 4
_Z = 2
_VERTICAL_SPEED = 8
_HEIGHT_GAIN = -0.30
_VERTICAL_SPEED_GAIN = -0.40
_HOVER_BIAS = 0.30


def hover_action(observation, row) -> np.ndarray:
    """Four identical stick commands. ``row`` is added to every rotor, then clipped to [-1, 1]."""
    observation = np.asarray(observation, dtype=np.float64).reshape(_OBSERVATION)
    tied = np.asarray(row, dtype=np.float64).reshape(1, _OBSERVATION)
    weights = _base_weights() + np.ones((_ROTORS, 1)) @ tied
    return np.clip(weights @ observation + _HOVER_BIAS, -1.0, 1.0)


def mean_episode_return(row, seeds=(0, 1, 2)) -> float:
    """Mean ``HoverAviary`` return of ``row`` over ``seeds``. One episode per seed."""
    if len(seeds) < 1:
        raise ValueError(f"mean_episode_return needs at least one seed, got {seeds!r}.")
    total = 0.0
    for seed in seeds:
        total += _episode_return(row, int(seed))
    return total / len(seeds)


class TiedHoverPolicy(torch.nn.Module):
    """The unedited hover map plus one ``1×12`` row named ``lora_B_tied``. The same row is added to every rotor."""

    def __init__(self):
        super().__init__()
        self.lora_B_tied = torch.nn.Parameter(torch.zeros(1, _OBSERVATION))


class HoverReturnTrainer(WeightEditTrainer):
    """The weight-edit loop, scored by one HoverAviary episode return per seed in ``seeds``."""

    def __init__(self, *args, seeds=(0,), **kwargs):
        self.return_seeds = tuple(int(seed) for seed in seeds)
        if len(self.return_seeds) < 1:
            raise ValueError(f"HoverReturnTrainer needs at least one episode seed, got {seeds!r}.")
        kwargs.setdefault("model", TiedHoverPolicy())
        super().__init__(*args, **kwargs)

    def resolve_reward(self):
        """Mean episode return of the tied row. The completion log-probability is not read."""
        row = self.lora_b["lora_B_tied"].detach().float().cpu().numpy()
        return mean_episode_return(row, self.return_seeds)


def _base_weights() -> np.ndarray:
    weights = np.zeros((_ROTORS, _OBSERVATION))
    weights[:, _Z] = _HEIGHT_GAIN
    weights[:, _VERTICAL_SPEED] = _VERTICAL_SPEED_GAIN
    return weights


def _episode_return(row, seed: int) -> float:
    from multi_drone_mujoco.envs.hover_aviary import HoverAviary  # noqa: PLC0415

    env = HoverAviary(ctrl_freq=48)
    try:
        observation, _info = env.reset(seed=seed)
        total = 0.0
        while True:
            observation, reward, terminated, truncated, _info = env.step(hover_action(observation, row))
            total += float(reward)
            if terminated or truncated:
                return total
    finally:
        env.close()
