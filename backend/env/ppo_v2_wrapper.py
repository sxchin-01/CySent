"""Opt-in public observation and mechanical availability interface for PPO-v2."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import gymnasium as gym
import numpy as np

from backend.env.security_env import ACTION_NAMES, CySentSecurityEnv


COOLDOWN_ACTIONS = (
    "rotate_credentials", "restore_backup", "investigate_top_alert",
    "segment_finance_database",
)
COOLDOWN_LIMIT = 2
OBSERVATION_SCHEMA = {
    "version": "ppo_v2_public_cooldowns_v1",
    "environment_dimensions": 67,
    "policy_dimensions": 71,
    "appended_features": [f"cooldown_{name}/2" for name in COOLDOWN_ACTIONS],
    "range": [0.0, 1.0],
}
# Requested costs, not reward costs (credential rotation also incurs friction).
ACTION_COSTS = (0.02, 0.10, 0.10, 0.12, 0.18, 0.14, 0.12, 0.20, 0.09, 0.08, 0.10, 0.11)


def augment_observation(observation: np.ndarray, info: Mapping[str, Any]) -> np.ndarray:
    observation = np.asarray(observation, dtype=np.float32)
    if observation.shape != (67,):
        raise ValueError(f"PPO-v2 requires the unchanged 67-feature observation, got {observation.shape}")
    cooldowns = info["defender"]["cooldowns"]
    values = np.array([cooldowns.get(name, 0) for name in COOLDOWN_ACTIONS], dtype=np.float32)
    if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > COOLDOWN_LIMIT):
        raise ValueError("Public cooldowns are outside the PPO-v2 observation contract")
    return np.concatenate((observation, values / COOLDOWN_LIMIT)).astype(np.float32)


def mechanical_action_mask(info: Mapping[str, Any]) -> np.ndarray:
    defender = info["defender"]
    cooldowns = defender["cooldowns"]
    # The simulator replenishes the budget and decrements cooldowns BEFORE execution.
    budget = float(defender["budget_max"])
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Invalid public per-turn budget")
    mask = np.array([
        cost <= budget and (name not in COOLDOWN_ACTIONS or int(cooldowns.get(name, 0)) <= 1)
        for (action, name), cost in zip(ACTION_NAMES.items(), ACTION_COSTS, strict=True)
    ], dtype=np.bool_)
    if not mask.any():
        raise ValueError("No mechanically available action")
    return mask


class PPOV2Wrapper(gym.Wrapper):
    """Keep the simulator unchanged; optionally cycle balanced training cases."""

    def __init__(
        self, env: CySentSecurityEnv, *, cases: Sequence[Mapping[str, str]] | None = None,
        schedule_seed: int = 1001, worker_index: int = 0,
    ) -> None:
        super().__init__(env)
        if env.observation_space.shape != (67,) or env.action_space.n != 12:
            raise ValueError("Unexpected CySent environment interface")
        self.observation_space = gym.spaces.Box(0.0, 1.0, (71,), dtype=np.float32)
        self.cases = [dict(case) for case in cases] if cases is not None else None
        if self.cases == []:
            raise ValueError("Training cases must not be empty")
        self.schedule_seed = int(schedule_seed)
        self.worker_index = int(worker_index)
        self.schedule_history: list[dict[str, Any]] = []
        self._pending_cases: list[int] = []
        self._schedule_rng = self._rng_for(self.schedule_seed)
        self._info: dict[str, Any] | None = None

    def _rng_for(self, seed: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([seed, self.worker_index, 71]))

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if self.cases is not None:
            if seed is not None:
                self._schedule_rng = self._rng_for(seed)
                self._pending_cases = []
                self.schedule_history = []
            if not self._pending_cases:
                self._pending_cases = self._schedule_rng.permutation(len(self.cases)).tolist()
            case_index = self._pending_cases.pop()
            episode_seed = int(self._schedule_rng.integers(10_000, 2**31 - 1))
            options = dict(options or {})
            options.update(self.cases[case_index])
            options.update(intelligence_enabled=False, strategy_mode="balanced", action_source="ppo_v2_training")
            self.schedule_history.append({"case_index": case_index, "seed": episode_seed})
            seed = episode_seed
        observation, self._info = self.env.reset(seed=seed, options=options)
        return augment_observation(observation, self._info), self._info

    def step(self, action: int):
        observation, reward, terminated, truncated, self._info = self.env.step(action)
        return augment_observation(observation, self._info), reward, terminated, truncated, self._info

    def action_masks(self) -> np.ndarray:
        if self._info is None:
            raise RuntimeError("reset() is required before requesting action masks")
        return mechanical_action_mask(self._info)
