"use client";

import { useEffect, useState } from "react";
import { fetchPPOV2Benchmarks } from "@/lib/api";
import { PPOV2Evidence } from "@/lib/types";

export function BenchmarkComparison() {
  const [evidence, setEvidence] = useState<PPOV2Evidence | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [runName, setRunName] = useState("masked_seed1003");
  useEffect(() => {
    let active = true;
    void fetchPPOV2Benchmarks().then((data) => { if (active) setEvidence(data); })
      .catch((err: unknown) => { if (active) setError(err instanceof Error ? err.message : "Saved evidence unavailable"); });
    return () => { active = false; };
  }, []);
  const run = evidence?.held_out_runs.find((item) => item.run === runName);
  const percent = (value: string | number) => `${(Number(value) * 100).toFixed(2)}%`;
  const label = (agent: string) => agent === "random" ? "Random" : agent === "heuristic" ? "Heuristic" : `PPO-v2 ${runName.startsWith("unmasked") ? "Unmasked" : "Masked"}`;

  return (
    <section className="border-t border-white/[0.06] pt-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <h3 className="text-lg font-semibold text-white">PPO-v2 Held-out Evidence</h3>
        {evidence && <label className="dt-select">
          <span className="text-xs text-white/40">Training run</span>
          <select aria-label="Benchmark training run" value={runName} onChange={(event) => setRunName(event.target.value)} className="bg-transparent text-xs text-white/80 outline-none">
            {evidence.held_out_runs.map((item) => <option key={item.run} value={item.run}>{item.run}{item.deployment_candidate ? " - demo policy" : ""}</option>)}
          </select>
        </label>}
      </div>
      {error && <p role="alert" className="text-sm text-red-300">{error}</p>}
      {!evidence && !error && <p className="text-sm text-white/40">Loading saved benchmark evidence...</p>}
      {evidence && run && <>
        <p className="mb-3 text-xs text-white/50">Seeds 200-219; {evidence.episodes_per_agent} episodes per agent; maximum {evidence.max_steps} turns; {run.inference_mode} inference.</p>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="text-xs text-white/40"><tr>{["Agent", "Breach rate", "Final risk", "Mean uptime", "Substitutions"].map((heading) => <th key={heading} className="whitespace-nowrap px-3 py-2 font-medium">{heading}</th>)}</tr></thead>
            <tbody>{run.summaries.map((row) => <tr key={row.agent} className="border-t border-white/[0.06] text-white/75">
              <td className="whitespace-nowrap px-3 py-2">{label(row.agent)}</td>
              <td className="px-3 py-2">{percent(row.breach_rate_mean)}</td>
              <td className="px-3 py-2">{Number(row.final_network_risk_mean).toFixed(5)}</td>
              <td className="px-3 py-2">{percent(row.mean_uptime_mean)}</td>
              <td className="px-3 py-2">{percent(row.substitution_rate_mean)}</td>
            </tr>)}</tbody>
          </table>
        </div>
        <p className="mt-3 break-all text-xs text-white/40" title={run.checkpoint_sha256}>Checkpoint SHA-256: {run.checkpoint_sha256}</p>
        <p className="mt-1 break-words text-xs text-white/40">Source: {run.source}</p>
        <p className="mt-3 text-xs text-white/50">Three masked training seeds: breach {percent(evidence.masked_three_seed_mean.breach_rate)}, final risk {evidence.masked_three_seed_mean.final_network_risk.toFixed(4)}, uptime {percent(evidence.masked_three_seed_mean.mean_uptime)}, substitutions {percent(evidence.masked_three_seed_mean.substitution_rate)}.</p>
        <p className="mt-2 text-xs text-white/40">{evidence.limitations}</p>
        <details className="mt-4 text-xs text-white/50">
          <summary className="cursor-pointer">All six training runs</summary>
          <ul className="mt-2 space-y-1">{evidence.training_runs.map((item) => <li key={item.run} className="break-words">{item.run}: {item.timesteps.toLocaleString()} steps, {item.status}; {item.eligibility.replaceAll("_", " ")}{item.inference_mode ? ` (${item.inference_mode})` : "; diagnostic only, no eligible held-out policy"}.</li>)}</ul>
        </details>
      </>}
    </section>
  );
}
