const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");
const ts = require("typescript");

test("replay action details follow the selected frame and reset clears them", async () => {
  const slots = [];
  let cursor = 0;
  let turn = 0;
  const state = (step) => ({
    episode_id: "test-episode", step, network_risk: step / 10,
    risk_breakdown: {}, assets: [], last_action: "reset", red_log: {},
    termination_reason: "active",
  });
  const api = {
    resetSimulation: async () => state(0),
    stepWithActionName: async (name, action) => ({
      ...state(++turn), reward: turn, terminated: false, truncated: false,
      selected_action: action, selected_action_name: name, action_name: name,
      action_mode: "manual", action_source: "manual", active_agent: "Manual Defender",
      metrics: {},
    }),
  };
  // Exercise the page's real callbacks and render projection without a DOM or timers.
  const hooks = {
    useState(initial) {
      const index = cursor++;
      if (!(index in slots)) slots[index] = initial;
      return [slots[index], (next) => {
        slots[index] = typeof next === "function" ? next(slots[index]) : next;
      }];
    },
    useRef(initial) {
      const index = cursor++;
      if (!(index in slots)) slots[index] = { current: initial };
      return slots[index];
    },
    useMemo: (compute) => compute(),
    useEffect() {},
  };
  const componentNames = [
    "AICommander", "ActionControls", "IncidentFeed", "MetricsPanel",
    "NetworkGraph", "ReplayControls", "Topbar", "BenchmarkComparison",
  ];
  const components = Object.fromEntries(componentNames.map((name) => [name, () => null]));
  const module = { exports: {} };
  const source = fs.readFileSync(path.join(__dirname, "../app/page.tsx"), "utf8");
  const compiled = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX },
  }).outputText;
  vm.runInNewContext(compiled, {
    exports: module.exports, module,
    require(id) {
      if (id === "react") return hooks;
      if (id === "react/jsx-runtime") return require(id);
      if (id === "@/lib/api") return api;
      if (id.startsWith("@/components/")) return components;
      if (id === "framer-motion") return { motion: new Proxy({}, { get: (_, name) => `motion.${String(name)}` }) };
      if (id === "lucide-react") return { ChevronRight: () => null, Radar: () => null };
      throw new Error(`Unexpected import: ${id}`);
    },
  });
  const render = () => { cursor = 0; return module.exports.default(); };
  const find = (element, name) => {
    if (!element || typeof element !== "object") return undefined;
    if (element.type === components[name]) return element.props;
    const children = element.props?.children;
    for (const child of Array.isArray(children) ? children.flat(Infinity) : [children]) {
      const found = find(child, name);
      if (found) return found;
    }
  };
  const settle = () => new Promise(setImmediate);
  let tree = render();
  find(tree, "Topbar").onReset();
  await settle();
  tree = render();
  find(tree, "ActionControls").onManualAction("patch_web_server", 2);
  await settle();
  tree = render();
  const first = find(tree, "ActionControls").latestResult;
  find(tree, "ActionControls").onManualAction("increase_monitoring", 6);
  await settle();
  tree = render();
  assert.equal(find(tree, "ActionControls").latestResult.step, 2);
  find(tree, "ReplayControls").onStepBack();
  tree = render();
  const replay = find(tree, "ActionControls").latestResult;
  assert.equal(replay, first);
  assert.equal(replay.selected_action_name, "patch_web_server");
  assert.equal(replay.action_source, "manual");
  assert.equal(find(tree, "Topbar").activeAgentLabel, "Manual Defender");
  find(tree, "ReplayControls").onStepForward();
  tree = render();
  assert.equal(find(tree, "ActionControls").latestResult.selected_action_name, "increase_monitoring");
  find(tree, "Topbar").onReset();
  await settle();
  tree = render();
  assert.equal(find(tree, "ActionControls").latestResult, null);
});
