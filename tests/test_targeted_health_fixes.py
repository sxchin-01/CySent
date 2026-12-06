from __future__ import annotations

import unittest
import json
import tempfile
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend.env.security_env import CySentSecurityEnv
from backend.train import benchmark_agents as benchmark
from backend.intelligence.controller import IntelligenceController
from backend.agents.identities import CANONICAL_RESEARCH_AGENTS


class TerminationMetadataTests(unittest.TestCase):
    def test_time_limit_reports_max_steps_without_changing_reward_context(self):
        env = CySentSecurityEnv(max_steps=1, seed=42)
        env.reset(seed=42)
        with patch.object(env, "_is_terminal", return_value=(False, "active")), patch(
            "backend.env.security_env.compute_reward", return_value=1.25,
        ) as reward:
            _, value, terminated, truncated, info = env.step(0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["termination_reason"], "max_steps")
        self.assertEqual(value, 1.25)
        self.assertEqual(reward.call_args.kwargs["context"]["termination_reason"], "active")

    def test_security_termination_keeps_precedence_at_time_limit(self):
        env = CySentSecurityEnv(max_steps=1, seed=42)
        env.reset(seed=42)
        with patch.object(env, "_is_terminal", return_value=(True, "critical_breach")):
            _, _, terminated, truncated, info = env.step(0)
        self.assertTrue(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["termination_reason"], "critical_breach")


class BenchmarkProtectionTests(unittest.TestCase):
    def test_cpu_benchmark_finalizes_and_resumes_without_any_ppo_artifact(self):
        for resume in (False, True):
            with self.subTest(resume=resume), tempfile.TemporaryDirectory() as temp:
                options = dict(
                    agents=["random", "heuristic"], seeds=[42],
                    matrix=benchmark.DEFAULT_MATRIX[:1], max_steps=2,
                    ppo_path=Path(temp) / "missing.zip", outdir=Path(temp) / "run",
                    resume=resume,
                )
                with patch.object(benchmark, "_write_plots"):
                    result = benchmark.run_benchmark(**options)
                    self.assertEqual(result["completed_episode_count"], 2)
                    metadata = json.loads((options["outdir"] / "metadata.json").read_text())
                    self.assertIsNone(metadata["ppo"])
                    if resume:
                        with patch.object(benchmark, "run_episode") as episode:
                            benchmark.run_benchmark(**options)
                            episode.assert_not_called()

    def test_nonempty_output_is_refused_before_policy_construction(self):
        with tempfile.TemporaryDirectory() as temp:
            marker = Path(temp) / "existing.txt"
            marker.write_text("preserve")
            with patch.object(benchmark, "PolicySet") as policies:
                with self.assertRaises(FileExistsError):
                    benchmark.run_benchmark(agents=["random"], seeds=[42], outdir=Path(temp))
                policies.assert_not_called()
            self.assertEqual(marker.read_text(), "preserve")

    def test_frozen_results_and_descendants_are_refused_even_with_resume(self):
        for name in ("p1_baseline_v2", "p2_fresh_ppo_primary"):
            for suffix in (Path(), Path("new-subdirectory")):
                with self.subTest(name=name, suffix=suffix):
                    with patch.object(benchmark, "PolicySet") as policies:
                        with self.assertRaises(ValueError):
                            benchmark.run_benchmark(
                                agents=["random"], seeds=[42], resume=True,
                                outdir=Path("outputs/benchmarks") / name / suffix,
                            )
                        policies.assert_not_called()


class AdvisoryIdentityTests(unittest.TestCase):
    def test_canonical_sources_get_real_advisory_without_changing_identity(self):
        for source in CANONICAL_RESEARCH_AGENTS:
            with self.subTest(source=source):
                recommendation = IntelligenceController(action_source=source).recommend_action(
                    assets=[], risk_breakdown={"credential_exposure": 0.8}, forecast={},
                )
                self.assertEqual(recommendation["source"], source)
                self.assertEqual(recommendation["recommended_action_name"], "rotate_credentials")

    def test_legacy_and_unknown_source_behavior_stays_intact(self):
        for source, expected in (("ppo_agent", "rotate_credentials"), ("unknown", "do_nothing")):
            recommendation = IntelligenceController(action_source=source).recommend_action(
                assets=[], risk_breakdown={"credential_exposure": 0.8}, forecast={},
            )
            self.assertEqual(recommendation["recommended_action_name"], expected)


class ApiAccessTests(unittest.TestCase):
    def test_training_is_disabled_without_token_and_requires_valid_bearer(self):
        from fastapi.testclient import TestClient
        from backend.api import main as api

        with TestClient(api.app) as client, patch.object(api, "_default_runtime") as runtime:
            with patch.dict(os.environ, {"CYSENT_TRAIN_TOKEN": ""}):
                self.assertEqual(client.post("/train", json={}).status_code, 403)
            with patch.dict(os.environ, {"CYSENT_TRAIN_TOKEN": "audit-test-token"}):
                for header in ({}, {"Authorization": "Bearer wrong"}):
                    self.assertEqual(client.post("/train", json={}, headers=header).status_code, 401)
            runtime.assert_not_called()

    def test_authorized_training_remains_available_without_starting_a_real_job(self):
        from fastapi.testclient import TestClient
        from backend.api import main as api

        runtime = SimpleNamespace(training={"running": False})
        with TestClient(api.app) as client, patch.dict(os.environ, {"CYSENT_TRAIN_TOKEN": "audit-test-token"}), patch.object(
            api, "_default_runtime", return_value=runtime,
        ), patch.object(api.threading, "Thread") as thread:
            response = client.post("/train", json={}, headers={"Authorization": "Bearer audit-test-token"})
            self.assertEqual(response.status_code, 200)
            thread.return_value.start.assert_called_once()

    def test_cors_allows_local_frontend_but_not_untrusted_websites(self):
        from fastapi.testclient import TestClient
        from backend.api import main as api

        with TestClient(api.app) as client:
            for origin in ("http://localhost:3000", "http://127.0.0.1:3000"):
                response = client.options("/reset", headers={
                    "Origin": origin, "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type,x-session-id",
                })
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["access-control-allow-origin"], origin)
            response = client.options("/reset", headers={
                "Origin": "https://untrusted.invalid", "Access-Control-Request-Method": "POST",
            })
            self.assertEqual(response.status_code, 400)
            self.assertNotIn("access-control-allow-origin", response.headers)


class WarmStartTests(unittest.TestCase):
    def test_successful_merge_and_explicit_base_only_loading_stay_available(self):
        from backend.train import train_qwen_rl as training

        for warm_start in (False, True):
            with self.subTest(warm_start=warm_start), tempfile.TemporaryDirectory() as temp, patch.object(
                training, "_should_use_qlora", return_value=False,
            ), patch.object(training.AutoTokenizer, "from_pretrained"), patch.object(
                training.AutoModelForCausalLM, "from_pretrained",
            ) as base, patch("peft.PeftModel.from_pretrained") as adapter, patch.object(
                training, "_detect_lora_targets", return_value=["q_proj"],
            ), patch.object(training, "get_peft_model", return_value=Mock()) as lora:
                training.load_model("unused", temp if warm_start else None, 16, 32)
                if warm_start:
                    adapter.assert_called_once_with(base.return_value, temp)
                    adapter.return_value.merge_and_unload.assert_called_once()
                    self.assertIs(lora.call_args.args[0], adapter.return_value.merge_and_unload.return_value.to.return_value)
                else:
                    adapter.assert_not_called()
                    self.assertIs(lora.call_args.args[0], base.return_value.to.return_value)

    def test_missing_or_unsupported_warm_start_fails_before_model_download(self):
        from backend.train import train_qwen_rl as training

        with tempfile.TemporaryDirectory() as temp:
            for qlora, path, error in (
                (False, str(Path(temp) / "missing"), FileNotFoundError),
                (True, temp, ValueError),
            ):
                with self.subTest(qlora=qlora), patch.object(training, "_should_use_qlora", return_value=qlora), patch.object(
                    training.AutoTokenizer, "from_pretrained",
                ) as tokenizer:
                    with self.assertRaises(error):
                        training.load_model("unused", path, 16, 32)
                    tokenizer.assert_not_called()

    def test_failed_adapter_merge_cannot_return_base_model(self):
        from backend.train import train_qwen_rl as training

        with tempfile.TemporaryDirectory() as temp, patch.object(training, "_should_use_qlora", return_value=False), patch.object(
            training.AutoTokenizer, "from_pretrained",
        ), patch.object(training.AutoModelForCausalLM, "from_pretrained") as base, patch(
            "peft.PeftModel.from_pretrained", side_effect=RuntimeError("test merge failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "refusing to train from base weights"):
                training.load_model("unused", temp, 16, 32)
            base.return_value.to.assert_not_called()

    def test_requested_adapter_download_failure_does_not_reach_training(self):
        from scripts import train_on_hf
        from backend.train import train_qwen_rl as training

        with patch.object(sys, "argv", ["train_on_hf.py"]), patch.object(Path, "exists", return_value=True), patch(
            "huggingface_hub.snapshot_download", side_effect=RuntimeError("test download failure"),
        ), patch.object(training, "train") as train:
            with self.assertRaisesRegex(RuntimeError, "refusing base-only training"):
                train_on_hf.main()
            train.assert_not_called()

    def test_explicit_no_warmstart_bypasses_adapter_download(self):
        from scripts import train_on_hf
        from backend.train import train_qwen_rl as training

        with patch.object(sys, "argv", ["train_on_hf.py", "--no-warmstart"]), patch.object(
            Path, "exists", return_value=True,
        ), patch("huggingface_hub.snapshot_download") as download, patch.object(
            training, "train", side_effect=RuntimeError("stop before real training"),
        ) as train:
            with self.assertRaisesRegex(RuntimeError, "stop before real training"):
                train_on_hf.main()
            download.assert_not_called()
            self.assertIsNone(train.call_args.kwargs["adapter_path"])
