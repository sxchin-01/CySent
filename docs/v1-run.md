# CySent v1 Run Guide

CySent v1 is a reproducible research and demonstration system. Random, Heuristic, and manual actions run without model artifacts. The PPO-v2 package includes one frozen CPU checkpoint and its evaluation evidence. Historical/Fresh PPO and Qwen still require separately supplied artifacts.

## Requirements

- Python 3.11 or newer (required by the pinned CPU NumPy/Pandas dependencies)
- Node.js 20.9 or newer; a maintained Node.js LTS release is recommended
- npm
- Windows PowerShell commands are shown first; equivalent POSIX commands follow where they differ.

## Fresh-Clone CPU Setup

From the repository root on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r backend/requirements-ppo-v2.txt
cd frontend
npm install
cd ..
```

On Linux or macOS, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

The CPU setup does not require a Hugging Face token, a PPO checkpoint, or a Qwen artifact for the Random/manual demo or Random/Heuristic benchmarks.

### Bundled PPO-v2 CPU Demo

The setup above installs the existing CPU requirements plus the matching `sb3-contrib==2.8.0` dependency.
The package tracks the frozen checkpoint directly at `backend/train/artifacts/ppo_v2/masked_seed1003/checkpoints/step_307200.zip`; no model download or Git LFS is needed.
Its SHA-256 must be `a1029ca4e3ee7b7898141577e9f826190f4b16250451b9df400029ffe83e1d32`.
Verify it with `python -m backend.artifacts ppo_v2_masked`.
The demo recommends `PPO-v2 (Masked)` when available; explicitly choose Random for an artifact-free demo.
Missing dependencies, missing files, hash mismatches, or incompatible dimensions disable PPO-v2 without substituting another policy.

The frozen seed-1003 MaskablePPO policy uses stochastic, episode-seeded CPU categorical sampling,
71 policy features (the unchanged 67 simulator features plus four public normalized cooldowns), and mechanical masks.
Historical PPO and Fresh PPO remain separately selectable with their original checkpoints and deterministic inference.
Heuristic is also available live without model artifacts. Hybrid continues to use Historical PPO, not PPO-v2.

`GET /benchmarks/ppo-v2` reads and validates saved evidence under `outputs/ppo_v2/`; it never runs a benchmark.
The dashboard keeps seeds 200-219 separate from historical seeds 42-44, and labels the ineligible unmasked seed-1003 run as diagnostic only.
Descriptive held-out results are not claims of statistical significance or real-world effectiveness.
The exact proposed Git package is listed in `docs/ppo-v2-tracking.txt`:

- One 254,871-byte runtime checkpoint, verified against `configs/artifacts_v1.json`.
- Six training `manifest.json`/`selection.json` pairs. The manifests already contain the full training configuration; duplicate per-run `config.json` files are unnecessary for the app.
- Five held-out evidence sets, each containing `provenance.json` and `held_out/{episodes.csv,summary.csv,metadata.json,action_distribution.csv}`.
- Six development evidence sets with the equivalent files under `development/`, including `dev_unmasked_seed1003_diagnostic`. These retain the ineligible control's diagnostic evidence without treating it as an eligible held-out policy.

The 68 artifact files total 13,170,790 bytes (12.56 MiB). No other checkpoints, training logs, intermediate development assessments, or backup archives are included. Existing local experiment files remain untouched.
The loader requires the 38-file runtime/evidence subset (checkpoint, 12 training files, and 25 held-out files); the other 30 development files preserve the complete six-run development record.
Missing or inconsistent saved evidence produces an unavailable response, never replacement values.

The existing `.gitignore` remains unchanged. Narrow `.gitattributes` rules disable newline conversion only for the frozen PPO-v2 checkpoint, training manifest/selection pairs, and PPO-v2 evidence, preserving original bytes even with `core.autocrlf=true`.
Saved CSV CRLF terminators are recognized as line endings by Git whitespace checks; the standard blank-at-end and indentation checks remain enabled.
The 93-path allowlist includes the 22 approved implementation/integration files, these packaging documentation/attribute files, and the 68 artifacts. As with previously tracked frozen benchmark evidence, only exact approved ignored paths should be force-added. From the repository root, after owner review:

```powershell
git add -f --pathspec-from-file=docs/ppo-v2-tracking.txt
git diff --cached --check
git diff --cached --stat
git diff --cached --name-only
```

This command does not include unrelated notebook changes, `frontend/next-env.d.ts`, secrets, caches, or backup ZIPs. Do not replace it with a directory-wide add.
No repository/model license is declared. Owner confirmation of checkpoint redistribution rights and the intended licensing policy remains outstanding before public release; this packaging change does not grant or select one. Installed Stable-Baselines3 and SB3-Contrib metadata declare MIT, which does not by itself establish a license for this project's source or trained checkpoint.
All 11 manual frontend verification checks were reported passed by the owner after integration; replacement screenshot capture is a separate presentation task.

## Start the Backend

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

Run startup commands from the repository root so relative configuration paths resolve correctly.

The API is available at `http://127.0.0.1:8000`. Use `GET /agents` to inspect which canonical policies are currently available and why unavailable policies cannot run.

## Start the Frontend

In a second terminal:

```powershell
cd frontend
npm run dev
```

Open `http://localhost:3000`. The frontend uses `http://127.0.0.1:8000` by default unless `NEXT_PUBLIC_API_URL` is set.

The API allows browser requests from `http://localhost:3000`, `http://127.0.0.1:3000`, and `http://[::1]:3000` by default. For another frontend port, set `CYSENT_CORS_ORIGINS` to the comma-separated exact origins before starting the backend. Set `NEXT_PUBLIC_API_URL` before starting/building the frontend if the backend address changes.

`POST /train` is disabled unless `CYSENT_TRAIN_TOKEN` is configured in the backend environment. Authorized requests must send `Authorization: Bearer <token>`. Random/manual simulation endpoints do not require this training token. Keep it out of frontend/public environment variables.

## CPU Demonstration

1. Start the backend and frontend.
2. Select `Random` from the policy controls.
3. Reset the episode, then step or run it.
4. Inspect requested and executed actions, substitutions, reward, risk, uptime, cost, and episode state.
5. Pause to inspect history or submit a manual action.

Random and Heuristic must remain usable when every model-backed policy is unavailable. The interface reports unavailable PPO, Qwen, and Hybrid paths rather than silently substituting another identity.

## CPU Benchmark

The frozen three-case matrix can be rerun for artifact-free policies:

```powershell
.\.venv\Scripts\python.exe -m backend.train.benchmark_agents --agents random,heuristic --seeds 42,43,44 --max-steps 150 --outdir outputs/benchmarks/v1_cpu_demo
```

Choose a new output directory for each run. Do not overwrite the frozen evidence under `outputs/benchmarks/p1_baseline_v2` or `outputs/benchmarks/p2_fresh_ppo_primary`.
The runner rejects frozen directories and their descendants, and rejects nonempty outputs unless a compatible `--resume` run is requested.

## PPO Artifacts

Historical and Fresh PPO checkpoints are not bundled; their loader and frozen identities remain unchanged. PPO-v2 alone is included in the package described above.

| Identity | Expected path | SHA-256 |
| --- | --- | --- |
| Historical PPO | `backend/train/artifacts/best_model/best_model.zip` | `4D4955993DD2D98CC3B8D3319C1CDA92F10EFBA95407B3D78D9763E5D968D1AF` |
| Fresh PPO best | `backend/train/artifacts/p2_fresh_ppo/p2_fresh_primary_seed42/best_model/best_model.zip` | `7BA9122F3AE4BD67E539EC3BEE95EB587F63F22091605DDEF044190586DC0197` |

After placing an artifact at its expected path, verify it before execution:

```powershell
.\.venv\Scripts\python.exe -m backend.artifacts historical_ppo
.\.venv\Scripts\python.exe -m backend.artifacts fresh_ppo
```

With both verified checkpoints, the controlled four-agent benchmark command is:

```powershell
.\.venv\Scripts\python.exe -m backend.train.benchmark_agents --agents random,heuristic,historical_ppo,fresh_ppo --seeds 42,43,44 --max-steps 150 --outdir outputs/benchmarks/local_four_agent_run
```

This creates new evidence; it does not replace the frozen P1/P2 results.

## Qwen GPU Evaluation

The canonical Qwen artifact is:

- Repository: `sxchin01/CySent-Qwen-RL-merged`
- Immutable revision: `fb75512b037bb37de575916afd900c03ab860cb5`
- Policy: `historical_first_token_seeded_categorical_v1`

Qwen execution requires a compatible GPU environment and a verified Hugging Face cache snapshot or verified local artifact metadata. Set `HF_ADAPTER_PATH` to that resolved local path; do not use an unverified directory merely because it contains model files.

```powershell
.\.venv\Scripts\python.exe -m backend.artifacts qwen_merged --path $env:HF_ADAPTER_PATH
```

The historical evaluation workflow is documented in `notebooks/cysent_qwen_evaluation.ipynb`. It preserves the historical prompt, first-token scoring, action-token collision, FP32 categorical normalization, and agent-local seeded sampling contract. Real Qwen smoke testing succeeded, but a controlled tracked Qwen benchmark result is not part of the frozen v1 evidence. Real-model Hybrid smoke remains incomplete because the hosted GPU session terminated without a captured Python exception.

The original SFT/RL notebooks are historical training records, not the canonical v1 execution path.

## Tests and Builds

Backend suite:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Frontend checks:

```powershell
cd frontend
npm run typecheck
npm run build
```

## Reproducibility Classification

| Path | Fresh clone | External artifact | GPU | v1 status |
| --- | --- | --- | --- | --- |
| Random / Heuristic / manual | Yes | No | No | Reproducible CPU demo |
| PPO-v2 Masked | Yes, with the proposed tracked package | No | No | Frozen stochastic CPU policy and saved held-out view |
| Historical / Fresh PPO | Code only | Required | No | Reproducible after hash verification |
| Qwen RL | Code only | Required | Yes for intended evaluation | Real smoke verified; controlled benchmark incomplete |
| Hybrid Router | Code only | PPO and Qwen required | Yes for Qwen branch | Routing tested; real-model smoke incomplete |

## Deployment Notes

The repository contains Docker and Hugging Face Spaces packaging, but those paths are not the frozen v1 reproducibility contract and have not been validated as part of P6. Use the local CPU workflow above for the supported demo path.
