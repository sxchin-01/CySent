from __future__ import annotations

import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch
from fastapi.testclient import TestClient

from backend.agents.identities import FRESH_PPO_AGENT, HISTORICAL_PPO_AGENT, PPO_V2_AGENT
from backend.agents.ppo_agent import PPOAgent
from backend.agents.ppo_v2_agent import PPOV2Agent
from backend.agents.router import AgentRouter
from backend.artifacts import ArtifactVerificationError, artifact_path
from backend.benchmark_evidence import load_ppo_v2_evidence
from backend.env import ppo_v2_wrapper as wrapper
from backend.env.security_env import CySentSecurityEnv
from backend.train.ppo_v2_experiment import EvaluationPolicies
from backend.api import main as api


CANDIDATE = artifact_path("ppo_v2_masked")
HAS_MODEL = CANDIDATE.is_file()


class UnavailablePolicyTests(unittest.TestCase):
    def test_missing_corrupt_and_missing_dependency_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp, patch("sb3_contrib.MaskablePPO.load") as load:
            path = Path(temp) / "wrong.zip"
            with self.assertRaisesRegex(ArtifactVerificationError, "unavailable"):
                PPOV2Agent(str(path))
            path.write_bytes(b"not the frozen policy")
            with self.assertRaisesRegex(ArtifactVerificationError, "SHA256 mismatch"):
                PPOV2Agent(str(path))
            load.assert_not_called()
        router = AgentRouter(config={"default_agent": PPO_V2_AGENT}, ppo_agent=None, hf_agent=None)
        with patch.dict(sys.modules, {"sb3_contrib": None}):
            self.assertFalse(router.switch_agent(PPO_V2_AGENT))
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                router.predict_action(np.zeros(67), {})
        self.assertIsNone(router.last_fallback_reason)
        self.assertTrue(router.switch_agent("random"))
        self.assertIn(router.predict_action(np.zeros(67), {}), range(12))

    def test_benchmark_absence_is_structured_not_fabricated(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                load_ppo_v2_evidence(Path(temp))
        with patch("backend.benchmark_evidence.load_ppo_v2_evidence", side_effect=ValueError("bad evidence")):
            response = TestClient(api.app).get("/benchmarks/ppo-v2")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"]["code"], "benchmark_evidence_unavailable")


@unittest.skipUnless(HAS_MODEL, "Frozen PPO-v2 artifact must be supplied separately")
class FrozenPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = PPOV2Agent()

    def setUp(self):
        self.agent.reset(1003)
        self.env = CySentSecurityEnv(max_steps=8, intelligence_enabled=False)
        self.addCleanup(self.env.close)
        self.obs, self.info = self.env.reset(seed=1003)

    def test_exact_hash_algorithm_dimensions_and_incompatible_rejection(self):
        self.assertEqual(self.agent.provenance["sha256"].lower(), "a1029ca4e3ee7b7898141577e9f826190f4b16250451b9df400029ffe83e1d32")
        self.assertEqual(type(self.agent.model).__name__, "MaskablePPO")
        self.assertEqual(self.agent.model.num_timesteps, 307200)
        self.assertEqual(self.agent.model.observation_space.shape, (71,))
        self.assertEqual(self.env.observation_space.shape, (67,))
        self.assertEqual(self.agent.model.action_space.n, 12)
        incompatible = SimpleNamespace(observation_space=SimpleNamespace(shape=(67,)), action_space=SimpleNamespace(n=12))
        with patch("sb3_contrib.MaskablePPO.load", return_value=incompatible):
            with self.assertRaisesRegex(ValueError, "71 observations"):
                PPOV2Agent()

    def test_shared_observation_and_mask_path_and_stochastic_cpu_generator(self):
        self.info["defender"]["cooldowns"] = {name: 2 for name in wrapper.COOLDOWN_ACTIONS}
        expected_mask = wrapper.mechanical_action_mask(self.info)
        policy = self.agent.model.policy
        with patch.object(wrapper, "augment_observation", wraps=wrapper.augment_observation) as augment, \
             patch.object(wrapper, "mechanical_action_mask", wraps=wrapper.mechanical_action_mask) as mask, \
             patch.object(policy, "get_distribution", wraps=policy.get_distribution) as distribution, \
             patch.object(torch, "multinomial", wraps=torch.multinomial) as sample:
            action = self.agent.predict_action(self.obs, self.info)
        augment.assert_called_once()
        mask.assert_called_once()
        self.assertEqual(tuple(distribution.call_args.args[0].shape), (1, 71))
        np.testing.assert_array_equal(distribution.call_args.kwargs["action_masks"], expected_mask)
        self.assertTrue(expected_mask[action])
        self.assertIs(sample.call_args.kwargs["generator"], self.agent.generator)
        self.assertEqual(sample.call_args.args[0].device.type, "cpu")
        self.assertEqual(self.agent.inference_mode, "stochastic")

    def test_matches_frozen_evaluator_and_preserves_global_rng(self):
        reference = EvaluationPolicies(self.agent.model, "masked")
        reference.reset_episode("ppo_v2_masked_stochastic", 1003)
        before = torch.random.get_rng_state().clone()
        for _ in range(8):
            actual = self.agent.predict_action(self.obs, self.info)
            expected = reference.decide("ppo_v2_masked_stochastic", self.env, self.obs, self.info)[0]
            self.assertEqual(actual, expected)
            self.obs, _, ended, truncated, self.info = self.env.step(actual)
            if ended or truncated:
                break
        torch.testing.assert_close(torch.random.get_rng_state(), before)

    def test_reset_and_interleaved_agent_streams_are_independent(self):
        other = PPOV2Agent()
        expected = [self.agent.predict_action(self.obs, self.info) for _ in range(12)]
        self.agent.reset(1003)
        actual = []
        for _ in range(12):
            other.predict_action(self.obs, self.info)
            actual.append(self.agent.predict_action(self.obs, self.info))
        self.assertEqual(expected, actual)


@unittest.skipUnless(HAS_MODEL, "Frozen PPO-v2 artifact must be supplied separately")
class LiveApiTests(unittest.TestCase):
    def setUp(self):
        # Exercise real CPU PPO models; avoid initializing any Qwen client/model.
        self.manager = api.RuntimeManager()
        self.patches = [
            patch.object(api, "_manager", self.manager),
            patch.object(api, "AgentRouter", side_effect=lambda: AgentRouter(
                config={"default_agent": PPO_V2_AGENT},
                ppo_agent=PPOAgent(artifact_id="historical_ppo", device="cpu"), hf_agent=None,
            )),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        self.client = TestClient(api.app)
        self.addCleanup(self.client.close)

    def test_cpu_agents_complete_reset_and_keep_historical_replay_identity(self):
        for identity in (PPO_V2_AGENT, "random", "heuristic", HISTORICAL_PPO_AGENT, FRESH_PPO_AGENT):
            with self.subTest(identity=identity):
                headers = {"X-Session-ID": identity}
                agents = self.client.get("/agents", headers=headers).json()
                entry = next(agent for agent in agents["agents"] if agent["identity"] == identity)
                self.assertTrue(entry["available"])
                self.assertTrue(entry["live_selectable"])
                request = {"seed": 1003, "scenario": "bank", "difficulty": "hard", "attacker": "ransomware_gang", "action_source": identity}
                response = self.client.post("/reset", json=request, headers=headers)
                self.assertEqual(response.status_code, 200)
                rt = self.manager.get(identity)
                rt.env.max_steps = 4
                self.assertEqual(rt.env.observation_space.shape, (67,))
                if identity == HISTORICAL_PPO_AGENT:
                    self.assertEqual(rt.agent_router.ppo_agent.model.observation_space.shape, (67,))
                if identity == FRESH_PPO_AGENT:
                    self.assertEqual(rt.agent_router.fresh_ppo_agent.model.observation_space.shape, (67,))
                first = None
                for _ in range(4):
                    response = self.client.post("/step", headers=headers)
                    self.assertEqual(response.status_code, 200, response.text)
                    result = response.json()
                    first = result["selected_action"] if first is None else first
                    self.assertEqual(result["action_source"], identity)
                    self.assertIsNone(result["fallback_reason"])
                    if identity == PPO_V2_AGENT:
                        self.assertEqual(result["selected_action_name"], result["action_name"])
                        self.assertEqual(result["policy_provenance"]["inference_mode"], "stochastic")
                    if result["terminated"] or result["truncated"]:
                        break
                self.assertEqual(self.client.post("/step", headers=headers).status_code, 409)
                episode = result["episode_id"]
                historical = self.client.get(f"/replay/{episode}", headers=headers).json()
                self.assertTrue(all(row["action_source"] == identity for row in historical["events"]))
                self.client.post("/reset", json=request, headers=headers)
                again = self.client.post("/step", headers=headers).json()
                self.assertEqual(first, again["selected_action"])
                self.assertEqual(self.client.get(f"/replay/{episode}", headers=headers).json(), historical)

    def test_sessions_failures_and_manual_actions_do_not_misrepresent_policy(self):
        headers = {"X-Session-ID": "one"}
        self.assertEqual(self.client.post("/reset", json={"action_source": PPO_V2_AGENT}, headers=headers).status_code, 200)
        self.assertEqual(self.client.get("/state", headers={"X-Session-ID": "two"}).json()["step"], 0)
        rt = self.manager.get("one")
        with patch.object(rt.agent_router.ppo_v2_agent, "predict_action", side_effect=RuntimeError("model failed")):
            result = self.client.post("/step", headers=headers)
        self.assertEqual(result.status_code, 502)
        self.assertEqual(result.json()["detail"]["agent"], PPO_V2_AGENT)
        self.assertEqual(rt.env.current_step, 0)
        self.assertEqual(self.client.post("/step", headers=headers).status_code, 200)
        self.assertEqual(self.manager.get("two").env.current_step, 0)
        result = self.client.post("/step/manual", json={"action": 6}, headers=headers).json()
        self.assertEqual(result["action_source"], "manual")
        self.assertIsNone(result["policy_provenance"])
        self.assertIsNot(self.manager.get("two").agent_router, rt.agent_router)


class SavedEvidenceTests(unittest.TestCase):
    def test_actual_held_out_evidence_and_all_training_identities(self):
        evidence = load_ppo_v2_evidence()
        self.assertEqual(len(evidence["training_runs"]), 6)
        self.assertEqual(len(evidence["held_out_runs"]), 5)
        candidate = next(row for row in evidence["held_out_runs"] if row["deployment_candidate"])
        summaries = {row["agent"]: row for row in candidate["summaries"]}
        expected = {"random": (0.09285714285714285, 0.0992061397061502, 0.891958611301649, 0.028071320063822625),
                    "heuristic": (0.10714285714285714, 0.19535337634818126, 0.9425988864820234, 0),
                    "ppo_v2_masked_stochastic": (0.04761904761904761, 0.0974383269189884, 0.9579016534463457, 0)}
        for agent, values in expected.items():
            for metric, expected_value in zip(("breach_rate", "final_network_risk", "mean_uptime", "substitution_rate"), values):
                self.assertAlmostEqual(summaries[agent][f"{metric}_mean"], expected_value, places=12)
        ineligible = next(row for row in evidence["training_runs"] if row["run"] == "unmasked_seed1003")
        self.assertEqual(ineligible["eligibility"], "no_eligible_checkpoint")
        self.assertIsNone(ineligible["selected_checkpoint"])
        self.assertAlmostEqual(evidence["masked_three_seed_mean"]["mean_uptime"], 0.9406400106033052)

    def test_inconsistent_raw_metrics_are_rejected(self):
        from backend import benchmark_evidence as module
        original = module.benchmark.aggregate_results
        def changed(rows):
            result = copy.deepcopy(original(rows))
            result[0]["mean_uptime_mean"] += 0.1
            return result
        with patch.object(module.benchmark, "aggregate_results", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "Summary/raw metric mismatch"):
                load_ppo_v2_evidence()

    def test_inconsistent_mask_schema_is_rejected(self):
        from backend import benchmark_evidence as module
        original = module._json
        def changed(path):
            result = original(path)
            if path.name == "metadata.json":
                result["masking_enabled"] = not result["masking_enabled"]
            return result
        with patch.object(module, "_json", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "Held-out matrix is inconsistent"):
                load_ppo_v2_evidence()
