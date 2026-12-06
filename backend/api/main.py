from __future__ import annotations

import json
import hmac
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
import os
import time

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from backend.agents import AgentRouter
from backend.agents.qwen_rl_policy import QWEN_RL_SOURCE_ID
from backend.agents.identities import (
    CANONICAL_RESEARCH_AGENTS,
    FRESH_PPO_AGENT,
    HEURISTIC_AGENT,
    HISTORICAL_PPO_AGENT,
    HYBRID_AGENT,
    LEGACY_HF_AGENT,
    QWEN_RL_AGENT,
    RANDOM_AGENT,
    PPO_V2_AGENT,
)
from backend.agents.router import VALID_AGENT_NAMES
from backend.artifacts import load_artifact_manifest
from backend.env.security_env import ACTION_NAMES, CySentSecurityEnv
from backend.train.evaluate import evaluate
from backend.train.train_ppo import train

app = FastAPI(title="CySent API", version="1.0.0")


def _load_local_env_file(path: str = ".env") -> None:
    """Load simple KEY=VALUE entries from .env into process env when missing."""
    env_path = Path(path)
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key:
            continue

        # HF auth/config should come from .env so stale shell values do not win.
        if key.startswith("HF_") or key.startswith("HUGGINGFACE"):
            os.environ[key] = value
            continue

        if os.getenv(key) is None:
            os.environ[key] = value


_load_local_env_file()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv(
            "CYSENT_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000,http://[::1]:3000",
        ).split(",")
        if origin.strip() and origin.strip() != "*"
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization", "X-Session-ID"],
)


class StepRequest(BaseModel):
    action: int = Field(ge=0, le=11)
    action_name: Optional[str] = None


class ResetRequest(BaseModel):
    seed: int = 42
    scenario: str = "legacy"
    difficulty: str = "medium"
    attacker: str = "legacy_default"
    strategy_mode: str = "balanced"
    action_source: str = PPO_V2_AGENT
    intelligence_enabled: bool = True


class TrainRequest(BaseModel):
    timesteps: int = Field(default=100_000, ge=1_000, le=5_000_000)
    seed: int = 42
    max_steps: int = Field(default=150, ge=25, le=1000)


class ReplayResponse(BaseModel):
    episode_id: str
    events: List[Dict[str, Any]]


class BenchmarkRequest(BaseModel):
    episodes: int = Field(default=50, ge=10, le=500)
    max_steps: int = Field(default=150, ge=25, le=1000)
    seed: int = 42
    agents: List[str] = Field(default_factory=lambda: ["ppo", "hf_llm_agent", "random"])
    seeds: int = Field(default=20, ge=1, le=200)
    stress: str = "default"
    baseline_model: str = "backend/train/artifacts/cysent_ppo.zip"
    tuned_model: str = "backend/train/artifacts/best_model/best_model.zip"
    cloud_model: Optional[str] = None
    output: str = "backend/train/artifacts/benchmark/benchmark_summary.json"


class CySentRuntime:
    def __init__(self) -> None:
        self.env = CySentSecurityEnv(max_steps=150, seed=42)
        self.agent_router = AgentRouter()
        # Re-entrant lock prevents deadlocks when locked code paths call snapshot_state().
        self.state_lock = threading.RLock()
        self.last_info: Dict[str, Any] = self.env.reset()[1]
        self.current_episode_id = str(uuid.uuid4())
        self.episode_done = False
        self.replays: Dict[str, List[Dict[str, Any]]] = {}
        self.training: Dict[str, Any] = {
            "running": False,
            "last_run": None,
            "last_error": None,
            "evaluation": None,
            "benchmark": None,
        }

    def snapshot_state(self) -> Dict[str, Any]:
        with self.state_lock:
            return {
                "episode_id": self.current_episode_id,
                "step": self.last_info.get("step", 0),
                "network_risk": self.last_info.get("network_risk", 0.0),
                "risk_breakdown": self.last_info.get("risk_breakdown", {}),
                "assets": self.last_info.get("assets", []),
                "last_action": self.last_info.get("last_action", "reset"),
                "red_log": self.last_info.get("red_log", {}),
                "profile": self.last_info.get("profile", {}),
                "intelligence": self.last_info.get("intelligence", {}),
                "events": self.last_info.get("events", []),
                "alerts": self.last_info.get("alerts", []),
                "defender": self.last_info.get("defender", {}),
                "narrative": self.last_info.get("narrative", ""),
                "termination_reason": self.last_info.get("termination_reason", "active"),
            }


class RuntimeManager:
    """Manages per-session CySentRuntime instances with TTL-based eviction."""

    def __init__(self, max_sessions: int = 64, ttl_seconds: float = 3600) -> None:
        self._sessions: Dict[str, CySentRuntime] = {}
        self._last_access: Dict[str, float] = {}
        self._lock = threading.Lock()
        self._max_sessions = max_sessions
        self._ttl = ttl_seconds

    def get(self, session_id: str = "default") -> CySentRuntime:
        with self._lock:
            now = time.monotonic()
            self._evict_stale(now)
            if session_id not in self._sessions:
                if len(self._sessions) >= self._max_sessions:
                    self._evict_oldest()
                self._sessions[session_id] = CySentRuntime()
            self._last_access[session_id] = now
            return self._sessions[session_id]

    def _evict_stale(self, now: float) -> None:
        expired = [
            k for k, t in self._last_access.items()
            if now - t > self._ttl and k != "default"
        ]
        for k in expired:
            self._sessions.pop(k, None)
            self._last_access.pop(k, None)

    def _evict_oldest(self) -> None:
        candidates = {
            k: t for k, t in self._last_access.items() if k != "default"
        }
        if not candidates:
            return
        oldest = min(candidates, key=candidates.get)
        self._sessions.pop(oldest, None)
        self._last_access.pop(oldest, None)


_manager = RuntimeManager()


def _get_runtime(request: Request) -> CySentRuntime:
    session_id = request.headers.get("x-session-id", "default")
    return _manager.get(session_id)


def _default_runtime() -> CySentRuntime:
    return _manager.get()


def _execute_action(
    rt: CySentRuntime,
    action: int,
    *,
    active_agent: str,
    action_source: str,
    action_mode: str,
) -> Dict[str, Any]:
    if rt.episode_done:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "episode_complete",
                "message": "The episode is complete. Reset before executing another action.",
            },
        )

    _, reward, terminated, truncated, info = rt.env.step(action)
    info["action_name"] = str(info.get("last_action", ACTION_NAMES[action]))
    info["reward"] = float(reward)
    info["selected_action"] = action
    info["selected_action_name"] = ACTION_NAMES[action]
    info["active_agent"] = active_agent
    info["action_mode"] = action_mode
    info["action_source"] = action_source
    policy_provenance = None
    if action_source == PPO_V2_AGENT:
        policy_provenance = {
            **rt.agent_router.ppo_v2_agent.provenance,
            "inference_mode": "stochastic", "masking_enabled": True,
            "environment_observations": 67, "policy_observations": 71,
        }
    info["policy_provenance"] = policy_provenance
    if rt.env.replay:
        rt.env.replay[-1].update({key: info[key] for key in (
            "selected_action", "selected_action_name", "action_name", "active_agent",
            "action_source", "action_mode", "policy_provenance",
        )})

    if terminated or truncated:
        rt.replays[rt.current_episode_id] = list(rt.env.replay)
        rt.episode_done = True

    rt.last_info = info
    return {
        "episode_id": rt.current_episode_id,
        "step": int(info.get("step", rt.env.current_step)),
        "reward": float(reward),
        "terminated": terminated,
        "truncated": truncated,
        "action_name": info["action_name"],
        "selected_action": info.get("selected_action"),
        "selected_action_name": info.get("selected_action_name"),
        "active_agent": info.get("active_agent"),
        "action_source": action_source,
        "action_mode": info.get("action_mode"),
        "policy_provenance": policy_provenance,
        "network_risk": info["network_risk"],
        "risk_breakdown": info.get("risk_breakdown", {}),
        "assets": info["assets"],
        "red_log": info["red_log"],
        "profile": info.get("profile", {}),
        "intelligence": info.get("intelligence", {}),
        "events": info.get("events", []),
        "alerts": info.get("alerts", []),
        "narrative": info.get("narrative", ""),
        "metrics": info["metrics"],
        "reward_breakdown": info.get("reward_breakdown", {}),
        "termination_reason": info.get("termination_reason", "active"),
    }


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/state")
def get_state(request: Request) -> Dict[str, Any]:
    return _get_runtime(request).snapshot_state()


@app.get("/agents")
def get_agents(request: Request) -> Dict[str, Any]:
    """Expose canonical research identities without implying unsupported live availability."""
    rt = _get_runtime(request)
    live_supported = {RANDOM_AGENT, HEURISTIC_AGENT, HISTORICAL_PPO_AGENT, FRESH_PPO_AGENT, PPO_V2_AGENT, QWEN_RL_AGENT, HYBRID_AGENT}
    agents = []
    with rt.state_lock:
        availability = {
            identity: bool(identity in live_supported and rt.agent_router.is_agent_available(identity))
            for identity in CANONICAL_RESEARCH_AGENTS
        }
    for identity in CANONICAL_RESEARCH_AGENTS:
        selectable = identity in live_supported
        available = availability[identity]
        if available:
            reason = None
        elif identity in {PPO_V2_AGENT, FRESH_PPO_AGENT}:
            reason = rt.agent_router.agent_errors.get(identity, "verified checkpoint is unavailable")
        elif identity == HISTORICAL_PPO_AGENT:
            reason = "verified Historical PPO checkpoint is unavailable"
        elif identity == QWEN_RL_AGENT:
            reason = "verified immutable Qwen snapshot is unavailable"
        elif identity == HYBRID_AGENT:
            missing = []
            if not availability[HISTORICAL_PPO_AGENT]:
                missing.append("Historical PPO")
            if not availability[QWEN_RL_AGENT]:
                missing.append("Qwen RL")
            reason = f"required dependencies unavailable: {', '.join(missing)}"
        else:
            reason = "agent is unavailable"
        agents.append({
            "identity": identity,
            "authoritative_benchmark": True,
            "live_selectable": selectable,
            "available": available,
            "reason": reason,
            **({"inference_mode": "stochastic", "masking_enabled": True,
                "provenance": rt.agent_router.ppo_v2_agent.provenance if available else None}
               if identity == PPO_V2_AGENT else {}),
        })
    return {
        "agents": agents,
        "recommended_demo_agent": PPO_V2_AGENT,
        "legacy_compatibility_identity": LEGACY_HF_AGENT,
        "artifact_manifest": load_artifact_manifest(),
    }


@app.get("/benchmarks/ppo-v2")
def get_ppo_v2_benchmark() -> Dict[str, Any]:
    from backend.benchmark_evidence import load_ppo_v2_evidence
    try:
        return load_ppo_v2_evidence()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=503, detail={
            "code": "benchmark_evidence_unavailable",
            "message": "Saved PPO-v2 evidence is missing or inconsistent.",
            "reason": str(exc),
        }) from exc


@app.post("/reset")
def reset(req: ResetRequest, request: Request) -> Dict[str, Any]:
    rt = _get_runtime(request)
    with rt.state_lock:
        if req.action_source not in VALID_AGENT_NAMES:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "invalid_agent",
                    "message": f"Unknown agent '{req.action_source}'.",
                    "agent": req.action_source,
                },
            )

        switched = rt.agent_router.switch_agent(req.action_source)
        if not switched:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "agent_unavailable",
                    "message": f"Requested agent '{req.action_source}' is unavailable.",
                    "agent": req.action_source,
                    "hint": "Check the selected agent's model and runtime configuration.",
                },
            )

        rt.agent_router.reset_episode(req.seed)

        _, info = rt.env.reset(
            seed=req.seed,
            options={
                "scenario": req.scenario,
                "difficulty": req.difficulty,
                "attacker": req.attacker,
                "strategy_mode": req.strategy_mode,
                "action_source": req.action_source,
                "intelligence_enabled": req.intelligence_enabled,
            },
        )
        rt.current_episode_id = str(uuid.uuid4())
        rt.episode_done = False
        rt.last_info = info

        return {
            "episode_id": rt.current_episode_id,
            "step": info.get("step", 0),
            "network_risk": info.get("network_risk", 0.0),
            "risk_breakdown": info.get("risk_breakdown", {}),
            "assets": info.get("assets", []),
            "last_action": info.get("last_action", "reset"),
            "red_log": info.get("red_log", {}),
            "profile": info.get("profile", {}),
            "intelligence": info.get("intelligence", {}),
            "events": info.get("events", []),
            "alerts": info.get("alerts", []),
            "narrative": info.get("narrative", ""),
            "termination_reason": info.get("termination_reason", "active"),
        }


@app.post("/step")
def step(request: Request) -> Dict[str, Any]:
    rt = _get_runtime(request)
    with rt.state_lock:
        if rt.episode_done:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "episode_complete",
                    "message": "The episode is complete. Reset before executing another action.",
                },
            )
        obs = rt.env._get_observation()
        state = rt.snapshot_state()

        try:
            action = rt.agent_router.predict_action(obs, state)
        except Exception as exc:
            msg = str(exc)
            status_code = 502
            error_code = "agent_prediction_failed"
            hint = "Check agent runtime logs for details."

            if "timed out" in msg.lower():
                status_code = 504
                error_code = "hf_timeout"
                hint = "Increase HF_TIMEOUT or verify HF endpoint responsiveness."
            elif "401" in msg or "Unauthorized" in msg:
                status_code = 401
                error_code = "hf_auth_failed"
                hint = "Set a valid HF_TOKEN in .env and remove conflicting HF token env vars."
            elif "404" in msg or "Not Found" in msg:
                status_code = 502
                error_code = "hf_endpoint_not_found"
                hint = "HF_ENDPOINT_URL is unreachable or invalid. Verify the endpoint URL and deployment status."
            elif "Model not supported by the current provider" in msg:
                status_code = 502
                error_code = "hf_provider_unsupported"
                hint = "Set HF_ENDPOINT_URL to a dedicated HF Inference Endpoint."

            raise HTTPException(
                status_code=status_code,
                detail={
                    "code": error_code,
                    "message": f"Agent prediction failed ({type(exc).__name__}).",
                    "agent": rt.agent_router.default_agent,
                    "error": msg,
                    "hint": hint,
                },
            ) from exc

        response = _execute_action(
            rt,
            action,
            active_agent=rt.agent_router.get_active_agent_name(),
            action_source=(
                QWEN_RL_AGENT
                if rt.agent_router.last_used_agent == QWEN_RL_SOURCE_ID
                else rt.agent_router.last_used_agent
            ),
            action_mode="autonomous",
        )
        response["fallback_reason"] = rt.agent_router.last_fallback_reason
        return response


@app.post("/step/manual")
def step_manual(req: StepRequest, request: Request) -> Dict[str, Any]:
    rt = _get_runtime(request)
    with rt.state_lock:
        canonical_name = ACTION_NAMES[req.action]
        if req.action_name is not None and req.action_name != canonical_name:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "action_mismatch",
                    "message": "Action id and action name do not match.",
                    "action": req.action,
                    "expected_action_name": canonical_name,
                },
            )
        return _execute_action(
            rt,
            req.action,
            active_agent="Manual Defender",
            action_source="manual",
            action_mode="manual",
        )


@app.get("/metrics")
def get_metrics(request: Request) -> Dict[str, Any]:
    rt = _get_runtime(request)
    with rt.state_lock:
        return rt.last_info.get("metrics", {})


@app.get("/training-status")
def training_status() -> Dict[str, Any]:
    return _default_runtime().training


@app.get("/replay/{episode_id}", response_model=ReplayResponse)
def get_replay(episode_id: str, request: Request) -> ReplayResponse:
    rt = _get_runtime(request)
    if episode_id not in rt.replays:
        raise HTTPException(status_code=404, detail="episode replay not found")
    return ReplayResponse(episode_id=episode_id, events=rt.replays[episode_id])


@app.get("/replay/{episode_id}/export")
def export_replay(episode_id: str, request: Request) -> JSONResponse:
    rt = _get_runtime(request)
    if episode_id not in rt.replays:
        raise HTTPException(status_code=404, detail="episode replay not found")
    payload = {"episode_id": episode_id, "events": rt.replays[episode_id]}
    headers = {"Content-Disposition": f'attachment; filename="replay_{episode_id}.json"'}
    return JSONResponse(content=payload, headers=headers)


def _require_training_auth(request: Request) -> None:
    expected = os.getenv("CYSENT_TRAIN_TOKEN", "")
    if not expected:
        raise HTTPException(status_code=403, detail="API training is disabled; configure CYSENT_TRAIN_TOKEN to enable it.")
    authorization = request.headers.get("authorization", "")
    scheme, _, supplied = authorization.partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(supplied.encode(), expected.encode()):
        raise HTTPException(
            status_code=401, detail="Training authorization required.", headers={"WWW-Authenticate": "Bearer"},
        )


@app.post("/train")
def start_training(req: TrainRequest, _: None = Depends(_require_training_auth)) -> Dict[str, Any]:
    rt = _default_runtime()
    if rt.training["running"]:
        raise HTTPException(status_code=409, detail="training already in progress")

    rt.training["running"] = True
    rt.training["last_error"] = None

    def _job() -> None:
        try:
            model_base = "backend/train/artifacts/cysent_ppo"
            result = train(
                total_timesteps=req.timesteps,
                model_path=model_base,
                seed=req.seed,
                max_steps=req.max_steps,
            )
            eval_summary = evaluate(
                model_path=model_base + ".zip",
                episodes=25,
                max_steps=req.max_steps,
                seed=req.seed,
            )

            artifact = Path("backend/train/artifacts")
            artifact.mkdir(parents=True, exist_ok=True)
            (artifact / "api_latest_eval.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")

            rt.training["last_run"] = result
            rt.training["evaluation"] = eval_summary
        except Exception as exc:  # pragma: no cover
            rt.training["last_error"] = str(exc)
        finally:
            rt.training["running"] = False

    thread = threading.Thread(target=_job, daemon=True)
    thread.start()

    return {"message": "training started", "timesteps": req.timesteps}


@app.post("/benchmark", deprecated=True)
def run_benchmark(req: BenchmarkRequest) -> Dict[str, Any]:
    raise HTTPException(
        status_code=410,
        detail={
            "code": "legacy_benchmark_disabled",
            "message": "The API benchmark is non-authoritative and disabled in CySent v1.",
            "authoritative_command": "python -m backend.train.benchmark_agents",
        },
    )


@app.get("/benchmark/export")
def export_benchmark(format: str = "json") -> FileResponse:
    fmt = format.lower()
    if fmt not in {"json", "csv"}:
        raise HTTPException(status_code=400, detail="format must be one of: json, csv")

    filename = "benchmark_table.json" if fmt == "json" else "benchmark_table.csv"
    path = Path("backend/train/artifacts/benchmark") / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"benchmark export not found: {filename}")

    media_type = "application/json" if fmt == "json" else "text/csv"
    return FileResponse(path=path, media_type=media_type, filename=filename)
