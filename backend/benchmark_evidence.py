"""Read-only presentation of saved PPO-v2 evidence, separate from P1/P2."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from backend.artifacts import PROJECT_ROOT, artifact_entry, sha256_file
from backend.train import benchmark_agents as benchmark
from backend.env.ppo_v2_wrapper import OBSERVATION_SCHEMA


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_ppo_v2_evidence(root: Path = PROJECT_ROOT) -> dict:
    evidence = root / "outputs/ppo_v2"
    training = root / "backend/train/artifacts/ppo_v2"
    frozen = artifact_entry("ppo_v2_masked")
    runs, held_out, masked_metrics = [], [], []
    for variant in ("masked", "unmasked"):
        for seed in (1001, 1002, 1003):
            name = f"{variant}_seed{seed}"
            manifest = _json(training / name / "manifest.json")
            selection = _json(training / name / "selection.json")
            selected = manifest["selected"]
            if manifest["status"] != "complete" or manifest["variant"] != variant or manifest["training_seed"] != seed:
                raise ValueError(f"Invalid training identity for {name}")
            if selected != selection["selected"]:
                raise ValueError(f"Selection evidence disagrees for {name}")
            runs.append({"run": name, "training_seed": seed, "variant": variant,
                         "timesteps": manifest["actual_timesteps"], "status": manifest["status"],
                         "eligibility": selection["status"], "selected_checkpoint": selected["checkpoint"] if selected else None,
                         "inference_mode": selected["inference_mode"] if selected else None,
                         "development_path": f"outputs/ppo_v2/dev_{name}" + ("_diagnostic" if selected is None else "")})
            base = evidence / f"held_out_{name}"
            if selected is None:
                if base.exists():
                    raise ValueError(f"Ineligible {name} must not be presented as a held-out model")
                continue
            provenance = _json(base / "provenance.json")
            folder = base / "held_out"
            metadata = _json(folder / "metadata.json")
            if (provenance["checkpoint_sha256"].lower() != selected["sha256"].lower()
                    or provenance["variant"] != variant or provenance["training_seed"] != seed
                    or provenance["split"] != "held_out" or provenance["inference_modes"] != [selected["inference_mode"]]):
                raise ValueError(f"Checkpoint provenance disagrees for {name}")
            if (metadata["seeds"] != list(range(200, 220)) or metadata["cases"] != benchmark.DEFAULT_MATRIX
                    or metadata["max_steps"] != 150 or metadata["expected_episode_count"] != 180
                    or metadata["completed_episode_count"] != 180 or metadata["failures"]
                    or metadata["split"] != "held_out" or metadata["variant"] != variant
                    or metadata["masking_enabled"] != (variant == "masked")
                    or metadata["observation_schema"] != OBSERVATION_SCHEMA
                    or metadata["inference_modes"] != [selected["inference_mode"]]):
                raise ValueError(f"Held-out matrix is inconsistent for {name}")
            rows = benchmark._read_episode_rows(folder / "episodes.csv")
            policy_id = f"ppo_v2_{variant}_{selected['inference_mode']}"
            expected = {(agent, case.case_id, case.seed, case.scenario, case.difficulty, case.attacker)
                        for agent in ("random", "heuristic", policy_id)
                        for case in benchmark.build_experiment_plan(list(range(200, 220)))}
            keys = {(r.agent, r.case_id, r.seed, r.scenario, r.difficulty, r.attacker) for r in rows}
            if len(rows) != 180 or keys != expected or any(
                not 0 < r.survival_turns <= 150 or r.fallback_count
                or json.loads(r.underlying_agents) != [r.agent] * r.survival_turns for r in rows
            ):
                raise ValueError(f"Raw episode matrix is inconsistent for {name}")
            summaries = benchmark.aggregate_results(rows)
            with (folder / "summary.csv").open(newline="", encoding="utf-8") as handle:
                saved = {r["agent"]: r for r in csv.DictReader(handle)}
            if set(saved) != {"random", "heuristic", policy_id}:
                raise ValueError(f"Summary identities are inconsistent for {name}")
            for row in summaries:
                for key, value in row.items():
                    if key == "agent":
                        continue
                    if not math.isfinite(value) or not math.isclose(value, float(saved[row["agent"]][key]), rel_tol=1e-12, abs_tol=1e-12):
                        raise ValueError(f"Summary/raw metric mismatch: {name}/{key}")
            with (folder / "action_distribution.csv").open(newline="", encoding="utf-8") as handle:
                saved_actions = list(csv.DictReader(handle))
            computed_actions = benchmark._action_distribution(rows)
            if len(saved_actions) != len(computed_actions):
                raise ValueError(f"Action distribution size mismatch for {name}")
            for saved_row, computed_row in zip(saved_actions, computed_actions):
                for key, value in computed_row.items():
                    matches = (math.isclose(float(saved_row[key]), value, rel_tol=1e-12, abs_tol=1e-12)
                               if isinstance(value, (int, float)) else saved_row[key] == value)
                    if not matches:
                        raise ValueError(f"Action distribution mismatch for {name}")
            primary = variant == "masked" and seed == 1003
            if primary and (selected["sha256"].upper() != frozen["sha256"] or selected["inference_mode"] != "stochastic"
                            or selected["checkpoint"] != "checkpoints/step_307200.zip"):
                raise ValueError("Deployment candidate differs from frozen held-out policy")
            held_out.append({"run": name, "deployment_candidate": primary, "checkpoint_sha256": selected["sha256"],
                             "inference_mode": selected["inference_mode"], "summaries": summaries,
                             "source": f"outputs/ppo_v2/held_out_{name}/held_out",
                             "evidence_sha256": {file: sha256_file(folder / file) for file in ("episodes.csv", "summary.csv", "metadata.json", "action_distribution.csv")}})
            if variant == "masked":
                masked_metrics.append(next(row for row in summaries if row["agent"] == policy_id))
    metrics = ("breach_rate", "final_network_risk", "mean_uptime", "substitution_rate")
    return {"split": "held_out", "seeds": list(range(200, 220)), "cases": benchmark.DEFAULT_MATRIX,
            "max_steps": 150, "episodes_per_agent": 60, "training_runs": runs, "held_out_runs": held_out,
            "masked_three_seed_mean": {key: sum(row[f"{key}_mean"] for row in masked_metrics) / len(masked_metrics) for key in metrics},
            "limitations": "Descriptive simulation results, not statistical significance or real-world effectiveness. Historical P1/P2 seed sets are separate. Multi-seed averages do not beat both baselines on every metric."}
