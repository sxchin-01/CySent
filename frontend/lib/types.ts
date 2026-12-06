export type PostureLevel = "healthy" | "guarded" | "elevated" | "critical";

export type StrategyMode = "conservative" | "balanced" | "aggressive";
export type ActionSource =
  | "random"
  | "heuristic"
  | "ppo_historical_checkpoint"
  | "ppo_fresh_checkpoint"
  | "ppo_v2_masked"
  | "qwen_rl"
  | "hybrid_router";

export type AgentAvailability = {
  identity: ActionSource;
  authoritative_benchmark: boolean;
  live_selectable: boolean;
  available: boolean;
  reason: string | null;
  inference_mode?: string;
  masking_enabled?: boolean;
  provenance?: Record<string, unknown> | null;
};

export type AgentsResponse = {
  agents: AgentAvailability[];
  legacy_compatibility_identity: string;
  artifact_manifest: Record<string, unknown>;
};

export type PPOV2Evidence = {
  split: string;
  seeds: number[];
  max_steps: number;
  episodes_per_agent: number;
  training_runs: Array<{
    run: string; training_seed: number; variant: string; timesteps: number;
    status: string; eligibility: string; inference_mode: string | null;
  }>;
  held_out_runs: Array<{
    run: string; deployment_candidate: boolean; checkpoint_sha256: string;
    inference_mode: string; source: string;
    summaries: Array<{ agent: string; sample_count: number; [key: string]: string | number }>;
  }>;
  masked_three_seed_mean: Record<string, number>;
  limitations: string;
};

export type AssetState = {
  name: string;
  patch_level: number;
  infected: boolean;
  isolated: boolean;
  compromised: boolean;
  criticality_score: number;
  criticality?: number;
  credential_risk: number;
  detection_level: number;
  backup_health: number;
  backup_status?: number;
  uptime_status: boolean;
  uptime?: number;
  business_dependency?: number;
};

export type RiskBreakdown = {
  asset_exposure: number;
  compromised_hosts: number;
  infected_hosts: number;
  patch_debt: number;
  credential_exposure: number;
  monitoring_weakness: number;
  ransomware_spread: number;
  segmentation_gap: number;
  ignored_alert_pressure: number;
  network_risk: number;
};

export type ForecastEntry = {
  attack: string;
  probability: number;
};

export type IntelligencePayload = {
  enabled: boolean;
  strategy_mode?: StrategyMode;
  action_source?: ActionSource;
  forecast?: {
    primary: ForecastEntry;
    secondary: ForecastEntry;
    top_predictions: ForecastEntry[];
  };
  posture?: {
    level: PostureLevel;
    summary: string;
    highlights: string[];
    network_risk: number;
  };
  reasoning?: {
    action: string;
    strategy_mode: StrategyMode;
    signals: Array<Record<string, unknown>>;
    threat_focus: {
      primary_attack: string;
      primary_probability: number;
    };
    decision_confidence: number;
    explanation: string;
  };
  recommendation?: {
    source: ActionSource | string;
    recommended_action_id: number;
    recommended_action_name: string;
    confidence: number;
    rationale: string;
  };
  action_comparison?: {
    aligned: boolean;
    executed_action: string;
    recommended_action: string;
    delta: string;
  };
  incident_log?: {
    turn: number;
    summary: string;
    decision_confidence: number;
    executed_action: string;
  };
  llm_summary_candidate?: string;
};

export type StepResult = {
  episode_id: string;
  step: number;
  reward: number;
  terminated: boolean;
  truncated: boolean;
  action_name: string;
  selected_action?: number;
  selected_action_name?: string;
  active_agent?: string;
  action_source: ActionSource | "manual";
  action_mode?: "manual" | "autonomous";
  fallback_reason?: string | null;
  reward_breakdown?: Record<string, number>;
  network_risk: number;
  risk_breakdown: Partial<RiskBreakdown>;
  assets: AssetState[];
  red_log: Record<string, unknown>;
  profile?: Record<string, unknown>;
  intelligence?: IntelligencePayload;
  events?: Array<Record<string, unknown>>;
  alerts?: Array<Record<string, unknown>>;
  narrative?: string;
  metrics: Record<string, number>;
  termination_reason: string;
};

export type EnvState = {
  episode_id: string;
  step: number;
  network_risk: number;
  risk_breakdown: Partial<RiskBreakdown>;
  assets: AssetState[];
  last_action: string;
  red_log: Record<string, unknown>;
  profile?: Record<string, unknown>;
  intelligence?: IntelligencePayload;
  events?: Array<Record<string, unknown>>;
  alerts?: Array<Record<string, unknown>>;
  narrative?: string;
  termination_reason: string;
};

export type TimelinePoint = {
  turn: number;
  risk: number;
  uptime: number;
  breaches: number;
  reward: number;
  securityScore: number;
};

export type TimelineFrame = {
  turn: number;
  state: EnvState;
  result: StepResult;
  timestamp: number;
};
