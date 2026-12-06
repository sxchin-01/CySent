"""Frozen MaskablePPO deployment policy; no training or policy fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.agents.identities import PPO_V2_AGENT
from backend.artifacts import verify_local_artifact


class PPOV2Agent:
    identity = PPO_V2_AGENT
    inference_mode = "stochastic"

    def __init__(self, model_path: str | None = None) -> None:
        # Import lazily so artifact-free CPU paths do not require sb3-contrib.
        from sb3_contrib import MaskablePPO
        import torch

        self.provenance = verify_local_artifact("ppo_v2_masked", Path(model_path) if model_path else None)
        self.model = MaskablePPO.load(self.provenance["path"], device="cpu")
        if self.model.observation_space.shape != (71,) or getattr(self.model.action_space, "n", None) != 12:
            raise ValueError("PPO-v2 checkpoint requires 71 observations and 12 actions")
        self.generator = torch.Generator(device="cpu")
        self.reset(42)

    def reset(self, seed: int | None = None) -> None:
        self.generator.manual_seed(42 if seed is None else seed)

    def is_available(self) -> bool:
        return self.model is not None

    def predict_action(self, observation: Any, state: dict) -> int:
        import torch
        from backend.env.ppo_v2_wrapper import augment_observation, mechanical_action_mask

        observation = augment_observation(observation, state)
        mask = mechanical_action_mask(state)
        # Match held-out EvaluationPolicies: stochastic categorical draws from a
        # per-episode CPU generator, never model.predict's process-global RNG.
        was_training = self.model.policy.training
        try:
            self.model.policy.set_training_mode(False)
            with torch.no_grad():
                tensor, _ = self.model.policy.obs_to_tensor(observation)
                distribution = self.model.policy.get_distribution(tensor, action_masks=mask)
                probabilities = distribution.distribution.probs[0].float().cpu()
                if not torch.isfinite(probabilities).all() or abs(float(probabilities.sum()) - 1.0) > 1e-6:
                    raise ValueError("Invalid PPO-v2 categorical probabilities")
                action = int(torch.multinomial(probabilities, 1, generator=self.generator))
        finally:
            self.model.policy.set_training_mode(was_training)
        if not mask[action]:
            raise ValueError("PPO-v2 selected a mechanically unavailable action")
        return action
