const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");
const ts = require("typescript");

function load(relative, requireModule, globals = {}) {
  const module = { exports: {} };
  const source = fs.readFileSync(path.join(__dirname, relative), "utf8");
  const compiled = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX },
  }).outputText;
  vm.runInNewContext(compiled, { exports: module.exports, module, require: requireModule, Error, ...globals });
  return module.exports;
}

function text(element) {
  if (element == null || typeof element === "boolean") return "";
  if (typeof element !== "object") return String(element);
  if (Array.isArray(element)) return element.map(text).join(" ");
  return text(element.props?.children);
}

test("browser requests share one tab session, not another tab's stream", async () => {
  const calls = [];
  const makeTab = (id) => load("../lib/api.ts", () => ({}), {
    process: { env: {} }, window: { crypto: { randomUUID: () => id } },
    Headers, AbortController, DOMException, URL, setTimeout, clearTimeout,
    fetch: async (url, init) => {
      calls.push({ url, id: init.headers.get("X-Session-ID"), contentType: init.headers.get("Content-Type") });
      return { ok: true, json: async () => ({}) };
    },
  });
  const first = makeTab("tab-one");
  await first.fetchState();
  await first.step();
  await makeTab("tab-two").fetchAgents();
  assert.deepEqual(calls.map((call) => call.id), ["tab-one", "tab-one", "tab-two"]);
  assert.equal(calls[1].contentType, "application/json");
});

test("selector keeps distinct PPO-v2 and legacy labels and disables unavailable policies", () => {
  const { Topbar } = load("../components/topbar.tsx", (id) => {
    if (id === "react/jsx-runtime") return require(id);
    if (id === "framer-motion") return { motion: { header: "header" } };
    return new Proxy({}, { get: () => () => null });
  });
  const tree = Topbar({ actionSource: "ppo_v2_masked", agentOptions: [
    { identity: "ppo_v2_masked", live_selectable: true, available: true },
    { identity: "ppo_historical_checkpoint", live_selectable: true, available: true },
    { identity: "ppo_fresh_checkpoint", live_selectable: true, available: false, reason: "checkpoint absent" },
  ] });
  const find = (element) => {
    if (!element || typeof element !== "object") return null;
    if (element.props?.label === "Agent") return element.props;
    const children = element.props?.children;
    for (const child of Array.isArray(children) ? children.flat(Infinity) : [children]) {
      const found = find(child);
      if (found) return found;
    }
    return null;
  };
  const options = find(tree).options;
  assert.equal(options[0].label, "PPO-v2 (Masked)");
  assert.equal(options[1].label, "Historical PPO");
  assert.equal(options[2].disabled, true);
  assert.equal(options[2].title, "checkpoint absent");
});

test("benchmark view renders supplied evidence, all runs and explicit errors", async () => {
  async function render(fetchEvidence) {
    const slots = [];
    let cursor = 0;
    let effect;
    const hooks = {
      useState(initial) {
        const index = cursor++;
        if (!(index in slots)) slots[index] = initial;
        return [slots[index], (value) => { slots[index] = value; }];
      },
      useEffect(callback) { effect ??= callback; },
    };
    const { BenchmarkComparison } = load("../components/benchmark-comparison.tsx", (id) => {
      if (id === "react") return hooks;
      if (id === "react/jsx-runtime") return require(id);
      return { fetchPPOV2Benchmarks: fetchEvidence };
    });
    BenchmarkComparison();
    effect();
    await new Promise(setImmediate);
    cursor = 0;
    return text(BenchmarkComparison());
  }
  // Deliberately synthetic values verify projection, not real-model performance.
  const output = await render(async () => ({
    episodes_per_agent: 60, max_steps: 150,
    held_out_runs: [{ run: "masked_seed1003", deployment_candidate: true, inference_mode: "stochastic",
      checkpoint_sha256: "test-hash", source: "saved-fixture", summaries: [
        { agent: "ppo_v2_masked_stochastic", breach_rate_mean: 0.1234, final_network_risk_mean: 0.23456, mean_uptime_mean: 0.8765, substitution_rate_mean: 0 },
      ] }],
    masked_three_seed_mean: { breach_rate: 0.1, final_network_risk: 0.2, mean_uptime: 0.9, substitution_rate: 0 },
    training_runs: [{ run: "unmasked_seed1003", timesteps: 307200, status: "complete", eligibility: "no_eligible_checkpoint", inference_mode: null }],
    limitations: "No statistical-significance claim; historical seed sets are separate.",
  }));
  for (const expected of ["12.34%", "0.23456", "87.65%", "stochastic", "test-hash", "diagnostic only", "historical seed sets are separate"])
    assert.ok(output.includes(expected), expected);
  const failure = await render(async () => { throw new Error("saved evidence unavailable"); });
  assert.ok(failure.includes("saved evidence unavailable"));
  assert.ok(!failure.includes("12.34%"));
});
