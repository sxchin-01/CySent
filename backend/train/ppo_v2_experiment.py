"""Isolated PPO-v2 train/development CLI. Never reads held-out results."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from backend.env.ppo_v2_wrapper import (
    ACTION_COSTS, COOLDOWN_ACTIONS, OBSERVATION_SCHEMA, PPOV2Wrapper,
    augment_observation, mechanical_action_mask,
)
from backend.env.security_env import ACTION_NAMES, CySentSecurityEnv
from backend.train import benchmark_agents as benchmark


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/ppo_v2.yaml"
VARIANTS = ("masked", "unmasked")
MODES = ("deterministic", "stochastic")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def config_digest(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    validate_config(config)
    return config


def validate_config(config: dict) -> None:
    if config["schema_version"] != "ppo_v2_experiment_v1":
        raise ValueError("Unknown configuration schema")
    training, evaluation, seeds = config["training"], config["evaluation"], config["seeds"]
    seen: set[int] = set()
    for split in ("training", "development", "held_out", "regression"):
        values = seeds[split]
        if not values or any(type(seed) is not int or not 0 <= seed < 10_000 for seed in values):
            raise ValueError("Named split seeds must be integers in [0, 10000)")
        if len(set(values)) != len(values) or seen.intersection(values):
            raise ValueError("Seed splits must be unique and disjoint")
        seen.update(values)
    if config["cases"] != benchmark.DEFAULT_MATRIX:
        raise ValueError("PPO-v2 must use the three unchanged frozen scenario configurations")
    if evaluation["split"] != "development" or evaluation["inference_modes"] != list(MODES):
        raise ValueError("Checkpoint selection requires both development inference modes")
    if evaluation["baselines"] != ["random", "heuristic"]:
        raise ValueError("Both unchanged baselines are required")
    for key in ("total_timesteps", "n_envs", "n_steps", "batch_size", "n_epochs", "torch_threads"):
        if type(training[key]) is not int or training[key] <= 0:
            raise ValueError(f"Invalid training {key}")
    rollout = training["n_envs"] * training["n_steps"]
    if training["total_timesteps"] % rollout or rollout % training["batch_size"] or training["batch_size"] < 2:
        raise ValueError("Timesteps and batches must divide complete rollouts; batch_size >= 2")
    for key in ("learning_rate", "ent_coef", "gamma", "gae_lambda", "clip_range", "vf_coef", "max_grad_norm"):
        if not math.isfinite(training[key]) or training[key] < 0:
            raise ValueError(f"Invalid training {key}")
    if training["learning_rate"] <= 0 or not 0 < training["gamma"] <= 1 or not 0 < training["gae_lambda"] <= 1:
        raise ValueError("Learning rate must remain positive; gamma and GAE lambda must be in (0, 1]")
    if training["activation"] != "Tanh" or not training["net_arch"] or any(type(n) is not int or n <= 0 for n in training["net_arch"]):
        raise ValueError("Expected positive Tanh network widths")
    for key in ("max_steps", "checkpoint_interval"):
        if type(evaluation[key]) is not int or evaluation[key] <= 0:
            raise ValueError(f"Invalid evaluation {key}")
    selection = config["selection"]
    if (selection["breach_reference"], selection["availability_reference"]) != ("random", "heuristic"):
        raise ValueError("Unknown checkpoint gate references")
    if selection["ranking"] != ["final_network_risk", "breach_rate", "mean_uptime", "total_reward"]:
        raise ValueError("Unknown security-first ranking")
    for key in ("maximum_breach_increase", "maximum_uptime_decrease"):
        if not math.isfinite(selection[key]) or not 0 <= selection[key] <= 1:
            raise ValueError("Gate tolerances must be finite fractions")
    config_digest(config)


def new_output(path: Path) -> Path:
    path = path.resolve()
    if path.is_relative_to(ROOT):
        allowed = [ROOT / "backend/train/artifacts/ppo_v2", ROOT / "outputs/ppo_v2"]
        if not any(path.is_relative_to(base) and path != base for base in allowed):
            raise ValueError("Repository outputs must be new runs below artifacts/ppo_v2 or outputs/ppo_v2")
    path.mkdir(parents=True, exist_ok=False)
    return path


def provenance(config: dict) -> dict:
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    sources = [
        "backend/env/security_env.py", "backend/env/reward.py", "backend/env/threat_engine.py",
        "backend/env/risk.py", "backend/env/config_loader.py", "configs/v1_locked.yaml",
        "backend/agents/random_agent.py", "backend/agents/heuristic_agent.py",
        "backend/train/benchmark_agents.py", "backend/env/ppo_v2_wrapper.py",
        "backend/train/ppo_v2_experiment.py", "configs/ppo_v2.yaml", "backend/requirements-ppo-v2.txt",
    ]
    for folder in ("configs", "backend/env/scenarios", "backend/env/profiles"):
        sources.extend(str(p.relative_to(ROOT)).replace("\\", "/") for p in sorted((ROOT / folder).rglob("*.yaml")) if str(p.relative_to(ROOT)).replace("\\", "/") not in sources)
    sources.append("backend/env/events.py")
    status = git("status", "--short")
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git": {"commit": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"), "dirty": bool(status), "status": status.splitlines()},
        "source_sha256": {name: sha256(ROOT / name) for name in sources},
        "config": copy.deepcopy(config), "config_sha256": config_digest(config),
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "stable-baselines3", "sb3-contrib", "gymnasium", "numpy", "PyYAML")},
        "python": sys.version, "observation_schema": OBSERVATION_SCHEMA,
        "actions": ACTION_NAMES, "requested_costs": ACTION_COSTS,
        "mask_contract": "budget_max (reset each turn); major cooldown <= 1 before step; no strategic masks",
        "metric_definitions": benchmark.METRIC_DEFINITIONS,
        "training_schedule": "Each worker shuffles each three-case cycle with local NumPy SeedSequence([SB3 worker seed, worker_index,71]); episode seeds drawn from [10000,2**31-1)",
        "sampling_contract": "Agent-local CPU torch.Generator reset to episode seed; categorical policy probabilities; no process-global RNG draws during evaluation",
        "held_out_accessed": False,
        "training_vectorization": "Four synchronous environments by default (DummyVecEnv); balance is by episode count, not forced equal episode duration",
        "frozen_episode_limit": config["evaluation"]["max_steps"] == 150,
        "success_claim": "No performance claim; an eligible development checkpoint is not evidence of held-out superiority",
    }


def algorithm(variant: str):
    if variant == "masked":
        try:
            from sb3_contrib import MaskablePPO
        except ImportError as exc:
            raise RuntimeError("Install backend/requirements-ppo-v2.txt for masked PPO-v2") from exc
        return MaskablePPO
    if variant == "unmasked":
        return PPO
    raise ValueError(f"Unknown variant: {variant}")


def make_model(variant: str, env, config: dict, seed: int):
    training = config["training"]
    keys = ("n_steps", "batch_size", "n_epochs", "learning_rate", "ent_coef", "gamma", "gae_lambda", "clip_range", "vf_coef", "max_grad_norm", "normalize_advantage", "device")
    return algorithm(variant)(
        "MlpPolicy", env, seed=seed, verbose=0,
        policy_kwargs={"activation_fn": torch.nn.Tanh, "net_arch": {"pi": list(training["net_arch"]), "vf": list(training["net_arch"])}},
        **{key: training[key] for key in keys},
    )


class EvaluationPolicies:
    def __init__(self, model, variant: str) -> None:
        self.model, self.variant = model, variant
        self.baselines = benchmark.PolicySet(["random", "heuristic"], Path("not-loaded.zip"))
        self.generator = torch.Generator(device="cpu")

    def reset_episode(self, agent: str, seed: int) -> None:
        self.baselines.reset_episode(agent, seed)
        self.generator.manual_seed(seed)

    def decide(self, agent, env, obs, info):
        if agent in ("random", "heuristic"):
            return self.baselines.decide(agent, env, obs, info)
        prefix = f"ppo_v2_{self.variant}_"
        if not agent.startswith(prefix) or agent[len(prefix):] not in MODES:
            raise ValueError(f"Unexpected PPO-v2 evaluation identity: {agent}")
        mode = agent[len(prefix):]
        observation = augment_observation(obs, info)
        kwargs = {"action_masks": mechanical_action_mask(info)} if self.variant == "masked" else {}
        was_training = self.model.policy.training
        try:
            self.model.policy.set_training_mode(False)
            with torch.no_grad():
                tensor, _ = self.model.policy.obs_to_tensor(observation)
                distribution = self.model.policy.get_distribution(tensor, **kwargs)
                probabilities = distribution.distribution.probs[0].float().cpu()
                if not torch.isfinite(probabilities).all() or abs(float(probabilities.sum()) - 1.0) > 1e-6:
                    raise ValueError("Invalid PPO-v2 categorical probabilities")
                action = int(probabilities.argmax()) if mode == "deterministic" else int(torch.multinomial(probabilities, 1, generator=self.generator))
        finally:
            self.model.policy.set_training_mode(was_training)
        return action, agent, None


def select_candidate(summaries: list[dict], selection: dict) -> dict | None:
    indexed = {row["agent"]: row for row in summaries}
    random, heuristic = indexed[selection["breach_reference"]], indexed[selection["availability_reference"]]
    candidates = [row for row in summaries if row["agent"] not in ("random", "heuristic")]
    eligible = [row for row in candidates
                if row["breach_rate_mean"] <= random["breach_rate_mean"] + selection["maximum_breach_increase"]
                and row["mean_uptime_mean"] >= heuristic["mean_uptime_mean"] - selection["maximum_uptime_decrease"]]
    return min(eligible, key=selection_key) if eligible else None


def selection_key(row: dict) -> tuple:
    return (row["final_network_risk_mean"], row["breach_rate_mean"], -row["mean_uptime_mean"], -row["total_reward_mean"], row["agent"])


def evaluate_model(model, variant: str, config: dict, outdir: Path, *, split: str = "development", modes=MODES) -> dict:
    if split not in ("development", "held_out", "regression") or not modes or any(mode not in MODES for mode in modes):
        raise ValueError("Invalid evaluation split or inference mode")
    outdir.mkdir(parents=True, exist_ok=False)
    plan = benchmark.build_experiment_plan(config["seeds"][split], config["cases"])
    policies = EvaluationPolicies(model, variant)
    agents = ["random", "heuristic", *[f"ppo_v2_{variant}_{mode}" for mode in modes]]
    metadata = {"split": split, "seeds": config["seeds"][split], "cases": config["cases"],
                "variant": variant, "masking_enabled": variant == "masked", "observation_schema": OBSERVATION_SCHEMA,
                "max_steps": config["evaluation"]["max_steps"], "expected_episode_count": len(agents) * len(plan),
                "completed_episode_count": 0, "failures": [], "inference_modes": list(modes),
                "held_out_accessed": split == "held_out"}
    rows = []
    try:
        for agent in agents:
            for case in plan:
                rows.append(benchmark.run_episode(agent=agent, episode_index=len(rows), case=case,
                            max_steps=config["evaluation"]["max_steps"], policies=policies))
        summaries = benchmark.aggregate_results(rows)
        if any(not math.isfinite(value) for row in summaries for value in row.values() if isinstance(value, (int, float))):
            raise ValueError("Non-finite development metrics")
        metadata["selected"] = select_candidate(summaries, config["selection"]) if split == "development" else None
        metadata["selection_gate"] = config["selection"] if split == "development" else "Selection disabled outside development"
        benchmark._write_csv(outdir / "summary.csv", summaries, list(summaries[0]))
        actions = benchmark._action_distribution(rows)
        benchmark._write_csv(outdir / "action_distribution.csv", actions, list(actions[0]))
    except Exception as exc:
        metadata["failures"].append({"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        metadata["completed_episode_count"] = len(rows)
        benchmark._write_csv(outdir / "episodes.csv", [asdict(row) for row in rows], list(benchmark.EpisodeResult.__dataclass_fields__))
        benchmark._write_json(outdir / "metadata.json", metadata)
    return metadata


class DevelopmentCheckpoints(BaseCallback):
    def __init__(self, variant: str, config: dict, outdir: Path) -> None:
        super().__init__()
        self.variant, self.config, self.outdir = variant, config, outdir
        self.interval = config["evaluation"]["checkpoint_interval"]
        self.next_due = self.interval
        self.selected: dict | None = None
        self.records: list[dict] = []

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_due:
            self.assess(f"step_{self.num_timesteps}")
            self.next_due = (self.num_timesteps // self.interval + 1) * self.interval
        return True

    def assess(self, name: str) -> None:
        checkpoint = self.outdir / "checkpoints" / f"{name}.zip"
        checkpoint.parent.mkdir(exist_ok=True)
        self.model.save(checkpoint)
        result = evaluate_model(self.model, self.variant, self.config, self.outdir / "development" / name)
        record = {"checkpoint": checkpoint.relative_to(self.outdir).as_posix(), "sha256": sha256(checkpoint),
                  "timesteps": int(self.model.num_timesteps), "development": (self.outdir / "development" / name).relative_to(self.outdir).as_posix(),
                  "candidate": result["selected"],
                  "inference_mode": result["selected"]["agent"].removeprefix(f"ppo_v2_{self.variant}_") if result["selected"] else None}
        self.records.append(record)
        if record["candidate"] is not None and (self.selected is None or selection_key(record["candidate"]) < selection_key(self.selected["candidate"])):
            self.selected = record
        benchmark._write_json(self.outdir / "selection.json", {
            "split": "development", "selection_rule_frozen_in": "config.json",
            "status": "eligible_development_checkpoint" if self.selected else "no_eligible_checkpoint",
            "selected": self.selected, "checkpoints": self.records,
            "held_out_accessed": False,
        })


def train(variant: str, seed: int, config: dict, outdir: Path, *, purpose: str = "research") -> dict:
    validate_config(config)
    if seed not in config["seeds"]["training"]:
        raise ValueError("Training seed is not in the predeclared training split")
    algorithm(variant)
    outdir = new_output(outdir)
    manifest = provenance(config)
    manifest.update(variant=variant, masking_enabled=variant == "masked", training_seed=seed, purpose=purpose, status="running", failures=[])
    benchmark._write_json(outdir / "config.json", config)
    benchmark._write_json(outdir / "manifest.json", manifest)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(config["training"]["torch_threads"])
    env = None
    try:
        env = DummyVecEnv([
            lambda rank=rank: Monitor(PPOV2Wrapper(
                CySentSecurityEnv(max_steps=config["evaluation"]["max_steps"], intelligence_enabled=False),
                cases=config["cases"], schedule_seed=seed, worker_index=rank,
            )) for rank in range(config["training"]["n_envs"])
        ])
        model = make_model(variant, env, config, seed)
        callback = DevelopmentCheckpoints(variant, config, outdir)
        model.learn(total_timesteps=config["training"]["total_timesteps"], callback=callback)
        # The interval callback runs during rollout; always assess the final updated policy too.
        callback.assess("final")
        final = outdir / "checkpoints/final.zip"
        reloaded = algorithm(variant).load(final, device=config["training"]["device"])
        if reloaded.observation_space.shape != (71,) or reloaded.action_space.n != 12:
            raise ValueError("Saved PPO-v2 model interface mismatch")
        manifest.update(status="complete", actual_timesteps=int(model.num_timesteps),
                        model_load_verified=True, final_checkpoint=final.relative_to(outdir).as_posix(), final_sha256=sha256(final),
                        selected=callback.selected, checkpoints=callback.records,
                        worker_episode_schedules=env.get_attr("schedule_history"))
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["failures"].append({"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        if env is not None:
            env.close()
        torch.set_num_threads(previous_threads)
        benchmark._write_json(outdir / "manifest.json", manifest)
    return manifest


def evaluate_run(run_dir: Path, outdir: Path, checkpoint: str = "selected", *, split: str = "development", confirm_frozen_selection: bool = False) -> dict:
    if split not in ("development", "held_out", "regression"):
        raise ValueError("Unknown evaluation split")
    if split != "development" and checkpoint != "selected":
        raise ValueError("Non-development evaluation requires the frozen development-selected checkpoint")
    if split == "held_out" and not confirm_frozen_selection:
        raise ValueError("Held-out evaluation is locked; explicitly confirm the frozen development selection")
    run_dir = run_dir.resolve()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    validate_config(config)
    if config_digest(config) != manifest["config_sha256"]:
        raise ValueError("Run configuration hash mismatch")
    if split == "held_out" and (manifest["purpose"] != "research" or manifest["status"] != "complete"):
        raise ValueError("Held-out evaluation requires a completed research run, never a smoke run")
    record = manifest["selected"] if checkpoint == "selected" else {"checkpoint": manifest["final_checkpoint"], "sha256": manifest["final_sha256"]}
    if record is None:
        raise ValueError("No development checkpoint passed the predefined gate; use --checkpoint final for diagnostics")
    modes = MODES if split == "development" else (record["inference_mode"],)
    model_path = (run_dir / record["checkpoint"]).resolve()
    if not model_path.is_relative_to(run_dir) or sha256(model_path) != record["sha256"]:
        raise ValueError("Checkpoint path/hash mismatch")
    current = provenance(config)
    if current["source_sha256"] != manifest["source_sha256"]:
        raise ValueError("Source provenance changed since training; do not silently compare different implementations")
    outdir = new_output(outdir)
    benchmark._write_json(outdir / "provenance.json", {**current, "variant": manifest["variant"], "checkpoint": str(model_path),
                                                     "split": split, "held_out_accessed": split == "held_out", "inference_modes": list(modes),
                                                     "checkpoint_sha256": record["sha256"], "training_seed": manifest["training_seed"]})
    model = algorithm(manifest["variant"]).load(model_path, device=config["training"]["device"])
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(config["training"]["torch_threads"])
        return evaluate_model(model, manifest["variant"], config, outdir / split, split=split, modes=modes)
    finally:
        torch.set_num_threads(previous_threads)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--variant", choices=VARIANTS, required=True)
    training.add_argument("--seed", type=int, required=True)
    training.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    training.add_argument("--outdir", type=Path, required=True)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--run-dir", type=Path, required=True)
    evaluation.add_argument("--outdir", type=Path, required=True)
    evaluation.add_argument("--checkpoint", choices=("selected", "final"), default="selected")
    evaluation.add_argument("--split", choices=("development", "held_out", "regression"), default="development")
    evaluation.add_argument("--confirm-frozen-selection", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        result = train(args.variant, args.seed, load_config(args.config), args.outdir)
        print(json.dumps({"status": result["status"], "outdir": str(args.outdir), "actual_timesteps": result["actual_timesteps"], "selected": result["selected"]}, indent=2))
    else:
        result = evaluate_run(args.run_dir, args.outdir, args.checkpoint, split=args.split, confirm_frozen_selection=args.confirm_frozen_selection)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
