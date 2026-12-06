from __future__ import annotations

import copy
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import PPO

from backend.env.ppo_v2_wrapper import (
    ACTION_COSTS, COOLDOWN_ACTIONS, OBSERVATION_SCHEMA, PPOV2Wrapper,
    augment_observation, mechanical_action_mask,
)
from backend.env.security_env import ACTION_NAMES, CySentSecurityEnv
from backend.train import benchmark_agents as benchmark
from backend.train import ppo_v2_experiment as experiment

try:
    from sb3_contrib import MaskablePPO
except ImportError:
    MaskablePPO = None


class WrapperTests(unittest.TestCase):
    def make_env(self, **kwargs):
        env = PPOV2Wrapper(CySentSecurityEnv(max_steps=8, intelligence_enabled=False), **kwargs)
        self.addCleanup(env.close)
        return env

    def test_original_interface_unchanged_and_wrapper_is_71(self):
        env = self.make_env()
        obs, info = env.reset(seed=100)
        self.assertEqual(env.unwrapped.observation_space.shape, (67,))
        self.assertEqual(env.observation_space.shape, (71,))
        self.assertEqual(env.action_space.n, 12)
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(OBSERVATION_SCHEMA["environment_dimensions"], 67)
        np.testing.assert_array_equal(obs[-4:], 0)
        check_env(env, skip_render_check=True)

    def test_public_cooldown_normalization_and_no_hidden_inputs(self):
        obs = np.zeros(67, dtype=np.float32)
        info = {"defender": {"cooldowns": dict(zip(COOLDOWN_ACTIONS, [0, 1, 2, 1])), "budget_max": 0.32}}
        actual = augment_observation(obs, info)
        np.testing.assert_array_equal(actual[-4:], [0, 0.5, 1, 0.5])
        info["hidden_red_state"] = object()
        np.testing.assert_array_equal(augment_observation(obs, info), actual)
        self.assertTrue(mechanical_action_mask(info)[4])
        self.assertFalse(mechanical_action_mask(info)[10])

    def test_all_cooldown_boundaries_match_actual_execution(self):
        env = self.make_env()
        for action, name in ACTION_NAMES.items():
            if name not in COOLDOWN_ACTIONS:
                continue
            for cooldown in (0, 1, 2):
                with self.subTest(action=name, cooldown=cooldown):
                    _, info = env.reset(seed=100)
                    env.unwrapped.action_cooldowns[name] = cooldown
                    info["defender"]["cooldowns"][name] = cooldown
                    self.assertEqual(bool(env.action_masks()[action]), cooldown <= 1)
                    _, _, _, _, result = env.step(action)
                    self.assertEqual(result["last_action"], name if cooldown <= 1 else "do_nothing")

    def test_live_cooldown_sequence(self):
        env = self.make_env()
        env.reset(seed=100)
        obs, _, _, _, _ = env.step(10)
        self.assertEqual(obs[-2], 1.0)
        self.assertFalse(env.action_masks()[10])
        obs, _, _, _, _ = env.step(0)
        self.assertEqual(obs[-2], 0.5)
        self.assertTrue(env.action_masks()[10])
        self.assertEqual(env.step(10)[4]["last_action"], "investigate_top_alert")

    def test_budget_resets_before_execution_and_no_strategic_mask(self):
        env = self.make_env()
        _, info = env.reset(seed=100)
        info["defender"]["budget_remaining"] = 0
        self.assertTrue(env.action_masks().all())
        info["defender"]["budget_max"] = 0.11
        expected = np.array([cost <= 0.11 for cost in ACTION_COSTS])
        np.testing.assert_array_equal(env.action_masks(), expected)
        self.assertTrue(env.action_masks()[10])  # No alert requirement.
        self.assertTrue(env.action_masks()[1])  # No patch desirability requirement.

    def test_invalid_observations_fail_loudly(self):
        with self.assertRaises(ValueError):
            augment_observation(np.zeros(71), {"defender": {"cooldowns": {}}})
        with self.assertRaises(ValueError):
            augment_observation(np.zeros(67), {"defender": {"cooldowns": {COOLDOWN_ACTIONS[0]: 3}}})
        with self.assertRaises(ValueError):
            mechanical_action_mask({"defender": {"cooldowns": {}, "budget_max": float("nan")}})
        with self.assertRaises(RuntimeError):
            self.make_env().action_masks()

    def test_wrapper_does_not_change_transitions_or_reward(self):
        wrapped = self.make_env()
        raw = CySentSecurityEnv(max_steps=8, intelligence_enabled=False)
        self.addCleanup(raw.close)
        a, info_a = raw.reset(seed=100, options=benchmark.DEFAULT_MATRIX[0])
        b, info_b = wrapped.reset(seed=100, options=benchmark.DEFAULT_MATRIX[0])
        np.testing.assert_array_equal(a, b[:67])
        self.assertEqual(info_a, info_b)
        for action in (10, 10, 0, 4, 1, 7, 11, 6):
            a, ra, ta, xa, ia = raw.step(action)
            b, rb, tb, xb, ib = wrapped.step(action)
            np.testing.assert_array_equal(a, b[:67])
            self.assertEqual((ra, ta, xa, ia), (rb, tb, xb, ib))
            if ta or xa:
                break

    def test_balanced_case_cycles_and_reproducible_seed_streams(self):
        def schedule(rank):
            env = self.make_env(cases=benchmark.DEFAULT_MATRIX, schedule_seed=1001, worker_index=rank)
            env.reset(seed=1001)
            for _ in range(11):
                env.reset()
            return env.schedule_history
        first = schedule(0)
        self.assertEqual(first, schedule(0))
        self.assertNotEqual(first, schedule(1))
        for index in range(0, 12, 3):
            self.assertEqual({row["case_index"] for row in first[index:index + 3]}, {0, 1, 2})
        self.assertTrue(all(row["seed"] >= 10_000 for row in first))


class ConfigurationAndSelectionTests(unittest.TestCase):
    def setUp(self):
        self.config = experiment.load_config()

    def test_default_configuration_and_seed_separation(self):
        training = self.config["training"]
        self.assertEqual((training["total_timesteps"], training["n_envs"], training["n_steps"], training["batch_size"]), (307200, 4, 512, 256))
        self.assertEqual(training["learning_rate"], 2.5e-4)
        self.assertEqual(self.config["seeds"]["held_out"], list(range(200, 220)))
        self.assertEqual(self.config["cases"], benchmark.DEFAULT_MATRIX)
        bad = copy.deepcopy(self.config)
        bad["seeds"]["development"].append(200)
        with self.assertRaises(ValueError):
            experiment.validate_config(bad)
        bad = copy.deepcopy(self.config)
        bad["training"]["learning_rate"] = 0
        with self.assertRaises(ValueError):
            experiment.validate_config(bad)

    @staticmethod
    def row(agent, breach=0.2, uptime=0.8, risk=0.4, reward=10):
        return {"agent": agent, "breach_rate_mean": breach, "mean_uptime_mean": uptime,
                "final_network_risk_mean": risk, "total_reward_mean": reward}

    def test_selection_rejects_breach_and_availability_failures_despite_reward(self):
        baselines = [self.row("random"), self.row("heuristic")]
        bad = [self.row("ppo_v2_masked_stochastic", breach=0.21, reward=9999),
               self.row("ppo_v2_masked_deterministic", uptime=0.789, reward=9999)]
        self.assertIsNone(experiment.select_candidate(baselines + bad, self.config["selection"]))

    def test_selection_boundary_risk_priority_and_mode_tie_break(self):
        baselines = [self.row("random"), self.row("heuristic")]
        accepted = self.row("ppo_v2_masked_stochastic", uptime=0.79, risk=0.1, reward=-100)
        reward_winner = self.row("ppo_v2_masked_deterministic", risk=0.2, reward=9999)
        self.assertEqual(experiment.select_candidate(baselines + [accepted, reward_winner], self.config["selection"]), accepted)
        tie = dict(accepted, agent="ppo_v2_masked_deterministic")
        self.assertEqual(experiment.select_candidate(baselines + [accepted, tie], self.config["selection"]), tie)

    def test_existing_and_protected_output_directories_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileExistsError):
                experiment.new_output(Path(temp))
        with self.assertRaises(ValueError):
            experiment.new_output(experiment.ROOT / "outputs/benchmarks/never_create_ppo_v2")

    def test_held_out_evaluation_requires_explicit_frozen_selection(self):
        with self.assertRaisesRegex(ValueError, "Held-out evaluation is locked"):
            experiment.evaluate_run(Path("unused"), Path("unused"), split="held_out")
        with self.assertRaisesRegex(ValueError, "frozen development-selected checkpoint"):
            experiment.evaluate_run(Path("unused"), Path("unused"), "final", split="held_out", confirm_frozen_selection=True)

    def test_provenance_covers_actual_profile_files(self):
        source_hashes = experiment.provenance(self.config)["source_sha256"]
        for folder in ("backend/env/scenarios", "backend/env/profiles"):
            paths = list((experiment.ROOT / folder).rglob("*.yaml"))
            self.assertTrue(paths)
            for path in paths:
                self.assertIn(str(path.relative_to(experiment.ROOT)).replace("\\", "/"), source_hashes)


@unittest.skipUnless(MaskablePPO is not None, "Optional sb3-contrib is not installed")
class ModelAndSmokeTests(unittest.TestCase):
    def setUp(self):
        self.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.previous_threads)
        self.config = experiment.load_config()
        self.config["training"].update(total_timesteps=8, n_envs=2, n_steps=4, batch_size=4, n_epochs=1)
        self.config["evaluation"].update(max_steps=4, checkpoint_interval=8)
        self.config["seeds"]["development"] = [100]

    def make_model(self, variant):
        env = PPOV2Wrapper(CySentSecurityEnv(max_steps=4, intelligence_enabled=False))
        self.addCleanup(env.close)
        return experiment.make_model(variant, env, self.config, 1001)

    def test_masked_and_control_share_architecture_hyperparameters_and_constant_lr(self):
        masked, control = self.make_model("masked"), self.make_model("unmasked")
        self.assertIsInstance(masked, MaskablePPO)
        self.assertIsInstance(control, PPO)
        for model in (masked, control):
            self.assertEqual(model.policy.net_arch, {"pi": [64, 64], "vf": [64, 64]})
            self.assertEqual(model.policy.activation_fn, torch.nn.Tanh)
            for progress in (1, 0.5, 0, -0.01):
                self.assertEqual(model.lr_schedule(progress), 0.00025)
        for key in ("n_steps", "batch_size", "n_epochs", "ent_coef", "gamma", "gae_lambda", "vf_coef", "max_grad_norm"):
            self.assertEqual(getattr(masked, key), getattr(control, key))

    def test_seeded_sampling_save_load_masks_and_truthful_identity(self):
        raw = CySentSecurityEnv(intelligence_enabled=False)
        self.addCleanup(raw.close)
        obs, info = raw.reset(seed=100)
        info["defender"]["cooldowns"] = {name: 2 for name in COOLDOWN_ACTIONS}
        with tempfile.TemporaryDirectory() as temp:
            for variant in experiment.VARIANTS:
                with self.subTest(variant=variant):
                    model = self.make_model(variant)
                    path = Path(temp) / f"{variant}.zip"
                    model.save(path)
                    loaded = experiment.algorithm(variant).load(path, device="cpu")
                    policies = experiment.EvaluationPolicies(model, variant)
                    restored = experiment.EvaluationPolicies(loaded, variant)
                    identity = f"ppo_v2_{variant}_stochastic"
                    def decisions(policy):
                        policy.reset_episode(identity, 100)
                        return [policy.decide(identity, raw, obs, info) for _ in range(40)]
                    before_torch = torch.random.get_rng_state().clone()
                    before_numpy = np.random.get_state()
                    first = decisions(policies)
                    torch.testing.assert_close(torch.random.get_rng_state(), before_torch)
                    after_numpy = np.random.get_state()
                    self.assertEqual(before_numpy[0], after_numpy[0])
                    np.testing.assert_array_equal(before_numpy[1], after_numpy[1])
                    self.assertEqual(before_numpy[2:], after_numpy[2:])
                    self.assertEqual(first, decisions(policies))
                    self.assertEqual(first, decisions(restored))
                    self.assertTrue(all(source == identity and reason is None for _, source, reason in first))
                    if variant == "masked":
                        self.assertTrue(all(ACTION_NAMES[action] not in COOLDOWN_ACTIONS for action, _, _ in first))
                    identity = f"ppo_v2_{variant}_deterministic"
                    action = policies.decide(identity, raw, obs, info)[0]
                    kwargs = {"action_masks": mechanical_action_mask(info)} if variant == "masked" else {}
                    expected = int(model.predict(augment_observation(obs, info), deterministic=True, **kwargs)[0])
                    self.assertEqual(action, expected)

    def test_unmodified_baseline_decisions_used_without_any_ppo_checkpoint(self):
        model = self.make_model("unmasked")
        with patch.object(benchmark, "PPOAgent", side_effect=AssertionError("No historical PPO should load")):
            policies = experiment.EvaluationPolicies(model, "unmasked")
            reference = benchmark.PolicySet(["random", "heuristic"], Path("missing.zip"))
        raw = CySentSecurityEnv(intelligence_enabled=False)
        self.addCleanup(raw.close)
        obs, info = raw.reset(seed=100)
        for agent in ("random", "heuristic"):
            policies.reset_episode(agent, 100)
            reference.reset_episode(agent, 100)
            for _ in range(10):
                self.assertEqual(policies.decide(agent, raw, obs, info), reference.decide(agent, raw, obs, info))

    def test_checkpoint_selection_keeps_best_eligible_mode_across_time(self):
        model = self.make_model("masked")
        row = ConfigurationAndSelectionTests.row
        winner = row("ppo_v2_masked_stochastic", risk=0.1)
        worse = row("ppo_v2_masked_deterministic", risk=0.2, reward=1000)
        with tempfile.TemporaryDirectory() as temp:
            outdir = Path(temp)
            callback = experiment.DevelopmentCheckpoints("masked", self.config, outdir)
            callback.init_callback(model)
            with patch.object(experiment, "evaluate_model", side_effect=[{"selected": winner}, {"selected": None}, {"selected": worse}]):
                for name in ("first", "ineligible", "reward_winner"):
                    callback.assess(name)
            self.assertEqual(callback.selected["checkpoint"], "checkpoints/first.zip")
            self.assertEqual(callback.selected["inference_mode"], "stochastic")
            self.assertEqual(len(callback.records), 3)
            self.assertEqual(callback.selected["sha256"], experiment.sha256(outdir / callback.selected["checkpoint"]))

    def test_minimal_training_both_variants_and_development_raw_aggregates(self):
        with tempfile.TemporaryDirectory(prefix="cysent_ppo_v2_smoke_") as temp:
            for variant in experiment.VARIANTS:
                with self.subTest(variant=variant):
                    outdir = Path(temp) / variant
                    manifest = experiment.train(variant, 1001, self.config, outdir, purpose="temporary_smoke")
                    self.assertEqual(manifest["actual_timesteps"], 8)
                    self.assertTrue(manifest["model_load_verified"])
                    self.assertFalse(manifest["held_out_accessed"])
                    self.assertEqual(manifest["status"], "complete")
                    with self.assertRaisesRegex(ValueError, "never a smoke run"):
                        experiment.evaluate_run(outdir, Path(temp) / "held_out_must_not_create", split="held_out", confirm_frozen_selection=True)
                    self.assertEqual(len(manifest["worker_episode_schedules"]), 2)
                    self.assertTrue(all(item["seed"] >= 10_000 for history in manifest["worker_episode_schedules"] for item in history))
                    checkpoint = outdir / manifest["final_checkpoint"]
                    self.assertEqual(experiment.sha256(checkpoint), manifest["final_sha256"])
                    result = experiment.evaluate_run(outdir, Path(temp) / f"{variant}_reevaluation", "final")
                    self.assertEqual(result["completed_episode_count"], 12)
                    self.assertEqual(result["expected_episode_count"], 12)
                    self.assertEqual(result["failures"], [])
                    raw_path = outdir / "development/final/episodes.csv"
                    rows = benchmark._read_episode_rows(raw_path)
                    self.assertEqual({row.seed for row in rows}, {100})
                    with (outdir / "development/final/summary.csv").open(newline="", encoding="utf-8") as handle:
                        for summary in csv.DictReader(handle):
                            episodes = [row for row in rows if row.agent == summary["agent"]]
                            for metric in benchmark.AGGREGATE_METRICS:
                                values = np.array([getattr(row, metric) for row in episodes])
                                self.assertAlmostEqual(float(summary[f"{metric}_mean"]), float(values.mean()), places=12)
                                self.assertAlmostEqual(float(summary[f"{metric}_std"]), float(values.std()), places=12)
                            if variant == "masked" and summary["agent"].startswith("ppo_v2_"):
                                self.assertEqual(float(summary["substitution_rate_mean"]), 0)
                    config_path = outdir / "config.json"
                    self.assertTrue(config_path.is_file())
                    with patch.object(experiment, "config_digest", return_value="tampered"):
                        with self.assertRaisesRegex(ValueError, "configuration hash mismatch"):
                            experiment.evaluate_run(outdir, Path(temp) / "must_not_create", "final")
                    with patch.object(experiment, "sha256", return_value="tampered"):
                        with self.assertRaisesRegex(ValueError, "Checkpoint path/hash mismatch"):
                            experiment.evaluate_run(outdir, Path(temp) / "must_not_create", "final")
                    with patch.object(experiment, "provenance", return_value={"source_sha256": {}}):
                        with self.assertRaisesRegex(ValueError, "Source provenance changed"):
                            experiment.evaluate_run(outdir, Path(temp) / "must_not_create", "final")
                    altered_manifest = dict(manifest, selected=None)
                    with patch.object(experiment.json, "loads", side_effect=[altered_manifest, self.config]):
                        with self.assertRaisesRegex(ValueError, "No development checkpoint passed"):
                            experiment.evaluate_run(outdir, Path(temp) / "must_not_create", "selected")


if __name__ == "__main__":
    unittest.main()
