// SkillForge Public Models Showcase — read-only browser of trained models.
// Reuses existing /api/library, /api/compare, /api/skills (for capability icons/links), and /replays/index*.json.
// Never fabricates metrics or lineage; keeps BC samples strictly separate from PPO environment steps.

import { mountPublicNav } from "./public/nav.mjs";
import { statusColor, createAbilityIcon } from "./public/ability_icons.mjs";
import { el, emptyState } from "./public/ui.mjs";
import { ALL_REWARD_TERMS } from "./rewards_card.mjs";
import { formatObjectiveLabel, modelDisplayName, publicModels, trainingLineage, trainingParams } from "./public/model_info.mjs";
import { catalogueRecordings, replayWatchHref } from "./public/replay_catalogue.mjs";
import { buildActionUsageSection } from "./public/action_usage_chart.mjs";
import { buildLevelProgressSection } from "./public/level_progress_card.mjs";
import { buildPelletLevelSection } from "./public/pellet_level_chart.mjs";
import { buildEvaluationPerformanceSection, buildTrainingProgressSection } from "./public/training_split_charts.mjs";
import { buildExtendedEvaluationsSection } from "./public/extended_evals_section.mjs";
import { openRewardObjectivesModal } from "./public/reward_objectives.mjs";

const REWARD_DESCRIPTIONS = {
  score: "Game points gained (dots, power pellets, ghosts, fruit).",
  pellet: "Dots and power pellets eaten.",
  level_clear: "Levels completed.",
  step: "Applied on every primitive environment step (negative weight = time cost).",
  life_loss: "Lives lost (negative weight = penalty).",
  ghost: "Frightened ghosts eaten (count; score already pays their points).",
  fruit: "Bonus fruits eaten (count; score already pays their points).",
  power_pellet: "Power pellets eaten (extra bonus on top of pellet count).",
  pellet_progress: "Potential-based shaping toward the nearest remaining pellet (maze-path distance).",
  stagnation: "Triggered per step once no pellet has been eaten for 50 steps.",
  reversal: "Triggered when Pac-Man turns back while no dangerous ghost is within 6 maze tiles.",
  repetition: "Triggered when Pac-Man enters a tile among his last 16 tiles without eating.",
  region_clear: "Maze regions (16 blocks) emptied of pellets this step.",
  pill_timing: "Frightened ghosts within 10 maze tiles when a power pellet is eaten.",
  danger_margin: "Potential-based shaping away from the nearest dangerous ghost within 8 tiles.",
  escape_routes: "Potential-based shaping for reachable safe tiles within 6 steps of Pac-Man.",
  isolation: "Potential-based shaping against leaving isolated stray pellets.",
  exploration: "Potential-based shaping toward the maze region with the most pellets left.",
};

const objectiveLabel = formatObjectiveLabel;

function formatRewardLabel(key) {
  return String(key || "")
    .split("_")
    .map((w) => (w ? w[0].toUpperCase() + w.slice(1) : ""))
    .join(" ");
}

function formatWeight(w) {
  const n = Number(w);
  if (!Number.isFinite(n) || n === 0) return "0";
  const sign = n > 0 ? "+" : "";
  return `${sign}${Number(n.toFixed(4))}`;
}

function orderedWeightEntries(weights) {
  if (!weights || typeof weights !== "object") return { active: [], disabled: [] };
  const seen = new Set();
  const active = [];
  const disabled = [];
  const push = (k, raw) => {
    const val = Number(raw);
    if (!Number.isFinite(val)) return;
    seen.add(k);
    (val !== 0 ? active : disabled).push([k, val]);
  };
  for (const term of ALL_REWARD_TERMS) {
    if (Object.prototype.hasOwnProperty.call(weights, term)) push(term, weights[term]);
  }
  for (const [k, v] of Object.entries(weights)) {
    if (!seen.has(k)) push(k, v);
  }
  return { active, disabled };
}

const FILTERS = [
  { key: "all", label: "All", match: () => true },
  { key: "hybrid", label: "Hybrid PPO", match: (e) => Boolean(e.hybrid) },
  { key: "standard", label: "Standard PPO", match: (e) => !e.hybrid && (e.classification?.variant || "standard") === "standard" },
];

const state = {
  models: [],
  skills: [],
  error: null,
  filter: "all",
  selectedId: null,
  tab: new URLSearchParams(location.search).get("view") === "charts" ? "charts" : "overview",   // Overview | Training charts
  shown: null,              // [model, compareRun, detail] last drawn, redrawn when the tab changes
  evalCache: new Map(),     // entryKey -> compare run object
  evalInflight: new Map(),
  detailCache: new Map(),   // model id -> /api/library/<id> (full lineage and recorded configuration), or null when unavailable
  detailInflight: new Map(),
  extSuiteByModel: new Map(),  // model id -> selected suite in Extended Evaluations
};

const navRoot = document.getElementById("public-nav");
const IS_PUBLIC = document.documentElement.dataset.sfPublic === "1";
const mainRoot = document.getElementById("models-root");
let selectionToken = 0;

mountPublicNav(navRoot, { active: "models" });

function entryKey(e) {
  return e.source === "local" ? e.name : e.id;
}

function getIdFromUrl() {
  return new URLSearchParams(location.search).get("id");
}

function setUrlId(id, { push = true } = {}) {
  const url = new URL(location.href);
  if (id) url.searchParams.set("id", id);
  else url.searchParams.delete("id");
  if (state.tab === "charts") url.searchParams.set("view", "charts");
  else url.searchParams.delete("view");
  if (push) history.pushState({ id }, "", url);
  else history.replaceState({ id }, "", url);
}

window.addEventListener("popstate", () => {
  const tab = new URLSearchParams(location.search).get("view") === "charts" ? "charts" : "overview";
  if (tab !== state.tab) setTab(tab, { push: false });
  const id = getIdFromUrl();
  if (id && id !== state.selectedId) {
    selectModel(id, { pushUrl: false });
  }
});

async function fetchJson(url) {
  const res = await fetch(url, { headers: { Accept: "application/json" } });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body && body.error) msg = body.error;
    } catch { /* ignore */ }
    throw new Error(msg);
  }
  return res.json();
}

function replaysForModel(m) {
  return m ? catalogueRecordings([m]) : [];
}

function loadModelEval(m) {
  const key = entryKey(m);
  if (state.evalCache.has(key)) return Promise.resolve(state.evalCache.get(key));
  if (state.evalInflight.has(key)) return state.evalInflight.get(key);

  const promise = fetchJson(`/api/compare?runs=${encodeURIComponent(key)}`)
    .then((d) => {
      const run = (d.runs || []).find((r) => r.name === key) || (d.runs || [])[0] || null;
      state.evalCache.set(key, run);
      state.evalInflight.delete(key);
      return run;
    })
    .catch(() => {
      state.evalCache.set(key, null);
      state.evalInflight.delete(key);
      return null;
    });

  state.evalInflight.set(key, promise);
  return promise;
}

// the full library record of one model (lineage stages, recorded configuration); only fetched for the selected model
function loadModelDetail(m) {
  if (state.detailCache.has(m.id)) return Promise.resolve(state.detailCache.get(m.id));
  if (state.detailInflight.has(m.id)) return state.detailInflight.get(m.id);
  const p = fetchJson(`/api/library/${encodeURIComponent(m.id)}`)
    .catch(() => null)
    .then((d) => {
      state.detailCache.set(m.id, d);
      state.detailInflight.delete(m.id);
      return d;
    });
  state.detailInflight.set(m.id, p);
  return p;
}

function fmtSteps(n) {
  if (typeof n !== "number" || !Number.isFinite(n)) return null;
  if (n >= 1e6) return `${(n / 1e6).toFixed(n % 1e6 === 0 ? 0 : 2).replace(/\.?0+$/, "")}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(n >= 1e5 || n % 1e3 === 0 ? 0 : 1).replace(/\.0$/, "")}k`;
  return String(Math.round(n));
}

function policyLabel(m) {
  if (m.classification?.label) return m.classification.label;
  return m.hybrid ? "Hybrid PPO" : "Standard PPO";
}

function resolveSkill(sk) {
  if (sk.sha256) {
    const bySha = state.skills.find((e) => e.kind === "library" && e.sha256 === sk.sha256)
      || state.skills.find((e) => e.sha256 === sk.sha256);
    if (bySha) return bySha;
  }
  if (sk.skill_id && sk.version != null) {
    const byVer = state.skills.find((e) => e.kind === "library" && e.skill_id === sk.skill_id && Number(e.version) === Number(sk.version));
    if (byVer) return byVer;
  }
  return { ...sk, name: sk.name || sk.skill_id, status: "registered_other" };
}

function filteredModels() {
  const grp = FILTERS.find((f) => f.key === state.filter) || FILTERS[0];
  return state.models.filter(grp.match);
}

function metaItem(label, value, { mono = false } = {}) {
  return el(
    "div",
    { class: "sf-meta-item" },
    el("span", { class: "sf-meta-label" }, label),
    el("span", { class: "sf-meta-value" + (mono ? " mono" : "") }, value)
  );
}

// ---- Render shell & list ------------------------------------------------------------------------------------------------

// ---- Overview / Training charts tabs ---------------------------------------------------------------------------------------

const TABS = [["overview", "Overview"], ["charts", "Training charts"]];

function buildTabBar() {
  return el(
    "div",
    { class: "sf-view-tabs sf-model-tabs", role: "tablist", "aria-label": "Model views" },
    TABS.map(([id, label]) =>
      el("button", {
        type: "button", role: "tab", class: "sf-view-tab" + (state.tab === id ? " active" : ""), "data-tab": id,
        "aria-selected": String(state.tab === id), onclick: () => setTab(id),
      }, label))
  );
}

function setTab(tab, { push = true } = {}) {
  if (tab === state.tab) return;
  state.tab = tab;
  for (const btn of document.querySelectorAll(".sf-model-tabs .sf-view-tab")) {
    const on = btn.dataset.tab === tab;
    btn.classList.toggle("active", on);
    btn.setAttribute("aria-selected", String(on));
  }
  if (push) setUrlId(state.selectedId, { push: false });
  if (state.shown) renderModelDetail(...state.shown);
}

// opens the Reward Objectives comparison for the model currently selected (its objective's column is highlighted)
function openRewardObjectives() {
  const m = state.models.find((x) => x.id === state.selectedId) || null;
  openRewardObjectivesModal({
    selected: m?.objective || null,
    modelName: modelDisplayName(m),
    modelWeights: m?.weights && typeof m.weights === "object" ? m.weights : null,
    formatLabel: formatRewardLabel,
    formatWeight,
    fallbackHelp: REWARD_DESCRIPTIONS,
  });
}

function renderShell() {
  const header = el(
    "header",
    { class: "sf-disc-header sf-disc-header-row" },
    el(
      "div",
      {},
      el("h1", {}, "Models"),
      el("p", {}, "Browse trained agents, their policy architectures, training lineage, capabilities, and recorded gameplay replays.")
    ),
    el("button", { type: "button", class: "sf-btn sf-btn-accent sf-ro-open", id: "sf-view-reward-objectives", onClick: openRewardObjectives }, "View reward objectives")
  );

  const filterBar = el(
    "div",
    { class: "sf-status-legend", role: "group", "aria-label": "Filter models" },
    FILTERS.map((f) => {
      const count = state.models.filter(f.match).length;
      return el(
        "button",
        {
          type: "button",
          class: "sf-legend-btn" + (state.filter === f.key ? " active" : ""),
          "aria-pressed": String(state.filter === f.key),
          dataset: { filterKey: f.key },
          onClick: () => {
            state.filter = f.key;
            updateFilterBar();
            renderModelList();
            ensureSelectionVisible();
          },
        },
        `${f.label} (${count})`
      );
    })
  );

  const leftPane = el(
    "aside",
    { class: "sf-spellbook", "aria-label": "Trained models" },
    filterBar,
    el("div", { class: "sf-set-list", id: "sf-model-list", role: "listbox", "aria-label": "Models" })
  );

  const rightPane = el(
    "section",
    { class: "sf-detail-pane", "aria-label": "Selected model" },
    buildTabBar(),
    el("div", { id: "sf-model-detail-host" })
  );

  // the chart cards sit below both columns, full width (renderModelDetail fills it)
  mainRoot.replaceChildren(header, el("div", { class: "sf-rpg-layout" }, leftPane, rightPane), el("div", { id: "sf-model-charts-host" }));
  renderModelList();
}

function updateFilterBar() {
  for (const btn of document.querySelectorAll(".sf-legend-btn")) {
    const active = btn.dataset.filterKey === state.filter;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  }
}

function renderModelList() {
  const listEl = document.getElementById("sf-model-list");
  if (!listEl) return;

  const matched = filteredModels();
  if (!matched.length) {
    listEl.replaceChildren(el("div", { class: "sf-note" }, "No models match this filter."));
    return;
  }

  const cards = matched.map((m) => {
    const isSel = m.id === state.selectedId;
    const steps = m.lineage?.cumulative_ppo_steps ?? m.timesteps_done ?? m.training_budget;
    const skills = m.hybrid?.skills || [];

    const icons = skills.map((sk) => {
      const resolved = resolveSkill(sk);
      return el(
        "span",
        {
          class: "sf-set-mini-ico",
          style: `--status-border:${statusColor(resolved.status)}`,
          title: resolved.name || `${sk.skill_id}@v${sk.version}`,
        },
        createAbilityIcon(resolved, { size: 18 })
      );
    });

    return el(
      "button",
      {
        type: "button",
        role: "option",
        class: "sf-set-card" + (isSel ? " selected" : ""),
        "aria-selected": String(isSel),
        dataset: { modelId: m.id },
        onPointerenter: () => loadModelEval(m),
        onClick: () => selectModel(m.id, { pushUrl: true }),
      },
      el(
        "div",
        { class: "sf-set-card-head" },
        el("span", { class: "sf-set-card-name", title: m.name }, modelDisplayName(m))
      ),
      icons.length ? el("div", { class: "sf-set-icons-row" }, icons) : null,
      el(
        "div",
        { class: "sf-set-card-meta" },
        el("span", {}, policyLabel(m)),
        steps ? el("span", {}, `${fmtSteps(steps)} PPO`) : null,
        m.objective ? el("span", { title: m.objective !== objectiveLabel(m.objective) ? m.objective : null }, objectiveLabel(m.objective)) : null
      )
    );
  });

  listEl.replaceChildren(...cards);
}

function ensureSelectionVisible() {
  const matched = filteredModels();
  if (!matched.length) return;
  if (!matched.some((m) => m.id === state.selectedId)) {
    selectModel(matched[0].id, { pushUrl: false });
  }
}

// ---- Selection & detail rendering ---------------------------------------------------------------------------------------

async function selectModel(id, { pushUrl = true } = {}) {
  const token = ++selectionToken;
  state.selectedId = id;
  setUrlId(id, { push: pushUrl });

  for (const btn of document.querySelectorAll(".sf-set-card")) {
    const active = btn.dataset.modelId === id;
    btn.classList.toggle("selected", active);
    btn.setAttribute("aria-selected", String(active));
  }

  const m = state.models.find((x) => x.id === id);
  if (!m) return;

  const key = entryKey(m);
  const cachedEval = state.evalCache.get(key);
  const cachedDetail = state.detailCache.get(m.id);
  renderModelDetail(m, cachedEval !== undefined ? cachedEval : undefined, cachedDetail);

  if (cachedEval === undefined || cachedDetail === undefined) {
    const [ev, det] = await Promise.all([loadModelEval(m), loadModelDetail(m)]);
    if (token !== selectionToken) return;
    renderModelDetail(m, ev, det);
  }
}

// ---- Training lineage ---------------------------------------------------------------------------------------------------

const fmtInt = (n) => Number(n).toLocaleString("en-US");
const fmtFrac = (v, digits = 3) => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) : null);

function buildLineageSection(m, detail) {
  const heading = el("h3", { class: "sf-set-section-title" }, "Training Lineage");
  if (detail === undefined) {
    return el("div", { class: "sf-set-section", id: "sf-model-lineage" }, heading, el("div", { class: "sf-note" }, "Loading training lineage…"));
  }
  const L = trainingLineage(m, detail, state.models);
  const bc = L.pipeline;
  const unknown = (text) => el("span", { class: "sf-note-inline", style: "color: var(--sf-ink-3, #939dba);" }, text);

  // PPO environment steps: three separate numbers, each shown only when recorded
  const ppo = [
    L.cumulative != null ? metaItem(L.inherited > 0 ? "Cumulative PPO steps" : "PPO steps", fmtInt(L.cumulative), { mono: true }) : metaItem("Cumulative PPO steps", unknown("not verified"), {}),
    L.current != null ? metaItem("Current run PPO steps", fmtInt(L.current), { mono: true }) : null,
    L.inherited != null ? metaItem("Inherited PPO steps", fmtInt(L.inherited), { mono: true }) : (L.cumulative != null ? null : metaItem("Inherited PPO steps", unknown("not verified"), {})),
  ].filter(Boolean);

  // behaviour cloning is supervised learning on demonstrations: its own block, never added to PPO steps
  const bcItems = [];
  if (L.bcSamples != null) bcItems.push(metaItem("BC samples", fmtInt(L.bcSamples), { mono: true }));
  else if (L.bcUnknown) bcItems.push(metaItem("BC samples", unknown("count not recorded"), {}));
  if (bc) {
    if (bc.demos_pairs != null) bcItems.push(metaItem("Demonstrations recorded", fmtInt(bc.demos_pairs), { mono: true }));
    if (bc.bc_epochs != null) bcItems.push(metaItem("BC epochs", String(bc.bc_epochs), { mono: true }));
    if (bc.bc_best_epoch != null) bcItems.push(metaItem("Selected epoch", String(bc.bc_best_epoch), { mono: true }));
    const acc = typeof bc.bc_val_acc === "number" ? `${(bc.bc_val_acc <= 1 ? 100 * bc.bc_val_acc : bc.bc_val_acc).toFixed(1)}%` : null;
    if (acc) bcItems.push(metaItem("Validation accuracy", acc, { mono: true }));
    const nll = fmtFrac(bc.bc_val_nll);
    if (nll) bcItems.push(metaItem("Validation loss (NLL)", nll, { mono: true }));
  }

  // initialisation and parent
  const how = [];
  how.push(metaItem("Initialisation", L.init ? L.init.label : unknown("not recorded")));
  if (L.parent) {
    const p = L.parent;
    const text = p.label;
    const node = p.modelId
      ? el("a", { class: "sf-card-link", href: `/models.html?id=${encodeURIComponent(p.modelId)}`, onClick: (ev) => { ev.preventDefault(); selectModel(p.modelId, { pushUrl: true }); } }, `${text} →`)
      : el("span", {}, text, " ", unknown(p.inCatalogue ? "" : "(not in this catalogue)"));
    how.push(metaItem("Parent model", node));
  } else if (L.init?.kind === "bc_pipeline") {
    how.push(metaItem("Parent", unknown("its own behaviour-cloning stage")));
  }
  const maskText = L.mask == null ? null : L.mask === "none" ? "None (all five moves allowed)" : L.mask === "stationary" ? "Stationary (blocked moves masked)" : L.mask;
  how.push(metaItem("Action masking", maskText ?? unknown("not recorded")));

  const warn = L.status && L.status !== "complete" && L.reasons.length
    ? el("div", { class: "sf-note", style: "margin-top: 10px;" }, `Lineage ${L.status}: ${L.reasons[0]}`)
    : null;

  const params = trainingParams(detail);
  const engineVal = m.collision_mode === "strict" ? "Strict collision" : "Legacy";
  const paramItems = [
    metaItem("Engine", engineVal),
    ...params.rows.map(([k, v]) => metaItem(k, v, { mono: true })),
  ];
  const paramBox = el(
    "details",
    { class: "sf-rew-disabled-toggle", style: "margin-top: 12px;", id: "sf-model-training-params" },
    el("summary", {}, "Training parameters"),
    el("div", { class: "sf-meta-list", style: "margin-top: 8px;" }, paramItems),
    params.note ? el("div", { class: "sf-note", style: "margin-top: 8px;" }, params.note) : null
  );

  const sub = (text) => el("div", { class: "sf-lineage-sub" }, text);
  return el(
    "div",
    { class: "sf-set-section", id: "sf-model-lineage" },
    heading,
    sub("PPO environment steps"),
    el("div", { class: "sf-meta-list" }, ppo),
    bcItems.length ? sub("Behaviour cloning (supervised samples, not PPO steps)") : null,
    bcItems.length ? el("div", { class: "sf-meta-list" }, bcItems) : null,
    sub("Starting point"),
    el("div", { class: "sf-meta-list" }, how),
    warn,
    paramBox
  );
}

// "diag_001@v1" -> the capability's readable name (the Skill Library's, else the run's recorded name, else the id)
function skillDisplayName(m, compareRun, key) {
  const [skillId, ver] = String(key).split("@v");
  const sk = (m.hybrid?.skills || []).find((x) => x.skill_id === skillId && String(x.version) === ver);
  const resolved = sk ? resolveSkill(sk) : null;
  const name = resolved?.name || compareRun?.episodes?.skill_names?.[key] || key;
  return String(name).replace(/_/g, " ");
}

function renderModelDetail(m, compareRun, detail) {
  const host = document.getElementById("sf-model-detail-host");
  const chartsHost = document.getElementById("sf-model-charts-host");
  if (!host) return;
  state.shown = [m, compareRun, detail];

  const displayName = modelDisplayName(m);
  const metaItems = [
    m.name && m.name !== displayName ? metaItem("Experiment ID", m.name, { mono: true }) : null,
    metaItem("Policy architecture", policyLabel(m)),
    m.objective ? metaItem("Reward objective", objectiveLabel(m.objective), { mono: true }) : null,
    m.hybrid?.action_space_size ? metaItem("Action space", `${m.hybrid.action_space_size} actions (5 primitive + ${m.hybrid.skills?.length || 0})`, { mono: true }) : metaItem("Action space", "5 primitive actions", { mono: true }),
  ].filter(Boolean);                    // step counts and behaviour-cloning samples are in the Training Lineage section

  // Evaluation summary table (if available)
  let evalSection = null;
  if (compareRun === undefined) {
    evalSection = el(
      "div",
      { class: "sf-set-section" },
      el("h3", { class: "sf-set-section-title" }, "Evaluation Summary"),
      el("div", { class: "sf-note" }, "Loading evaluation metrics…")
    );
  } else {
    const finalEval = compareRun?.summary?.final_eval || {};
    const suiteNames = Object.keys(finalEval);
    if (suiteNames.length) {
      const rows = suiteNames.map((sname) => {
        const s = finalEval[sname] || {};
        const scoreMean = s.score?.mean != null ? Math.round(s.score.mean).toLocaleString("en-US") : "—";
        const scoreMax = s.score?.max != null ? Math.round(s.score.max).toLocaleString("en-US") : "—";
        const lvls = s.levels_cleared?.mean != null ? Number(s.levels_cleared.mean).toFixed(2) : "—";
        const comp = s.completion_rate != null ? `${(100 * s.completion_rate).toFixed(0)}%` : "—";
        const pel = s.first_level_fraction?.mean != null ? `${(100 * s.first_level_fraction.mean).toFixed(1)}%` : "—";
        return el("tr", {}, el("td", { class: "mono" }, sname), el("td", { class: "mono" }, scoreMean), el("td", { class: "mono" }, scoreMax), el("td", { class: "mono" }, lvls), el("td", { class: "mono" }, comp), el("td", { class: "mono" }, pel));
      });
      evalSection = el(
        "div",
        { class: "sf-set-section" },
        el("h3", { class: "sf-set-section-title" }, "Final Evaluation"),
        el(
          "div",
          { class: "sf-table-wrap" },
          el(
            "table",
            { class: "sf-table" },
            el("thead", {}, el("tr", {}, el("th", {}, "Suite"), el("th", {}, "Mean Score"), el("th", {}, "Max Score"), el("th", {}, "Levels"), el("th", {}, "Clear %"), el("th", {}, "L1 Pellets"))),
            el("tbody", {}, rows)
          )
        )
      );
    }
  }

  // Capabilities (if Hybrid) — clickable icons jump directly to Discoveries
  const skills = m.hybrid?.skills || [];
  const capSection = skills.length
    ? el(
        "div",
        { class: "sf-set-section" },
        el("h3", { class: "sf-set-section-title sf-set-section-title-tight" }, "Capabilities Used"),
        el(
          "div",
          { class: "sf-set-caps-grid" },
          skills.map((sk) => {
            const resolved = resolveSkill(sk);
            const targetHref = resolved.id ? `/discoveries.html?id=${encodeURIComponent(resolved.id)}` : "/discoveries.html";
            const frame = el(
              "div",
              { class: "sf-icon-frame", style: `--status-border:${statusColor(resolved.status)}` },
              createAbilityIcon(resolved, { size: 32 })
            );
            return el(
              "a",
              { class: "sf-set-cap-btn", href: targetHref, style: "text-decoration:none;" },
              frame,
              el("span", { class: "sf-icon-name" }, (resolved.name || sk.skill_id).replace(/_/g, " ")),
              el("span", { class: "sf-set-cap-ver" }, `${sk.skill_id}@v${sk.version}`)
            );
          })
        )
      )
    : null;

  // Reward Design (between Capabilities Used and Recorded Replays)
  const rewardSection = buildRewardDesignSection(m);

  // Recorded replays
  const replays = replaysForModel(m);
  const replaySection = el(
    "div",
    { class: "sf-set-section" },
    el("h3", { class: "sf-set-section-title" }, "Recorded Replays"),
    replays.length
      ? el(
          "div",
          { class: "sf-models-list" },
          replays.map((r) =>
            el(
              "div",
              { class: "sf-model-row" },
              el("span", { class: "sf-model-name", style: "font-weight:500; font-size:12.5px;" }, r.title || r.file),
              el("a", { class: "sf-card-link", href: replayWatchHref(r) }, "Watch replay →")
            )
          )
        )
      : el("div", { class: "sf-note" }, "No recorded replays in this workspace for this model.")
  );

  const lineage = trainingLineage(m, detail ?? null, state.models);
  const extendedEvalSection = buildExtendedEvaluationsSection({
    model: m,
    detail: detail ?? null,
    compareRun: compareRun ?? null,
    replays,
    selectedSuite: state.extSuiteByModel.get(m.id) || null,
    onSuiteChange: (sname) => state.extSuiteByModel.set(m.id, sname),
  });

  // Training charts tab: a short summary card beside the picker, then Training Progress and Evaluation Performance full width,
  // followed by Action Usage (full width) and Level Progression beside Pellets per Level
  if (state.tab === "charts") {
    host.replaceChildren(
      el(
        "section",
        { class: "sf-selected-card", style: "margin-bottom:0;" },
        el("h2", { class: "sf-model-detail-title" }, displayName),
        el("div", { class: "sf-meta-list" }, metaItems),
        evalSection,
        extendedEvalSection
      )
    );
    chartsHost?.replaceChildren(
      el(
        "div",
        { class: "sf-tp-stack" },
        el("section", { class: "sf-selected-card sf-tp-card", "aria-label": "Training progress" },
          buildTrainingProgressSection(detail, detail ? lineage : null)),
        el("section", { class: "sf-selected-card sf-tp-card", "aria-label": "Evaluation performance" },
          buildEvaluationPerformanceSection(compareRun, detail, detail ? lineage : null)),
        buildChartGrid(m, compareRun, detail)
      )
    );
    return;
  }

  const actions = IS_PUBLIC
    ? null
    : el(
        "div",
        { class: "sf-detail-actions" },
        el("a", { class: "sf-btn sf-btn-accent", href: `/library.html?id=${encodeURIComponent(m.id)}` }, "Open in Model Library →")
      );

  host.replaceChildren(
    el(
      "section",
      { class: "sf-selected-card", style: "margin-bottom:0;" },
      el("h2", { class: "sf-model-detail-title" }, displayName),
      el("div", { class: "sf-meta-list" }, metaItems),
      buildLineageSection(m, detail),
      evalSection,
      extendedEvalSection,
      capSection,
      rewardSection,
      replaySection,
      actions
    )
  );
  // the charts live on the Training charts tab only
  chartsHost?.replaceChildren();
}

// the chart cards at the bottom of the Training charts tab: Action Usage across the top, then two columns on wide screens, one on narrow ones
// (public.css .sf-tp-grid)
function buildChartGrid(m, compareRun, detail) {
  return (
    el(
      "div",
      { class: "sf-tp-grid" },
      // which actions the model chose: capabilities and primitive moves over training (hybrid), or primitive moves in recorded games
      el(
        "section",
        { class: "sf-selected-card sf-tp-card sf-tp-wide", "aria-label": "Action usage" },
        buildActionUsageSection({
          m, compareRun, detail,
          lineage: detail ? trainingLineage(m, detail, state.models) : trainingLineage(m, null, state.models),
          skillName: (key) => skillDisplayName(m, compareRun, key),
        })
      ),
      // how far the final evaluation's test games got (share reaching each level)
      el(
        "section",
        { class: "sf-selected-card sf-tp-card", "aria-label": "Level progression" },
        buildLevelProgressSection({ compareRun, detail, lineage: trainingLineage(m, detail ?? null, state.models) })
      ),
      // average share of each level's pellets eaten, over the final evaluation's games that reached it
      el("section", { class: "sf-selected-card sf-tp-card", "aria-label": "Pellets per level" },
        buildPelletLevelSection({ compareRun, detail, lineage: trainingLineage(m, detail ?? null, state.models) }))
    )
  );
}

function buildRewardDesignSection(m) {
  const objective = m.objective || null;
  const weights = m.weights && typeof m.weights === "object" ? m.weights : null;
  const { active, disabled } = weights ? orderedWeightEntries(weights) : { active: [], disabled: [] };

  const headerRow = el(
    "div",
    { class: "sf-rew-head" },
    el("h3", { class: "sf-set-section-title sf-set-section-title-tight" }, "Reward Design"),
    objective
      ? el("button", {
          type: "button", class: "sf-rew-obj sf-rew-obj-btn mono",
          title: objective !== objectiveLabel(objective) ? `${objective} — Compare reward objectives` : "Compare reward objectives",
          "aria-label": `Reward objective ${objectiveLabel(objective)}. Compare reward objectives`, onClick: openRewardObjectives,
        }, objectiveLabel(objective))
      : null
  );

  const subtitle = el(
    "div",
    { class: "sf-rew-sub" },
    "Configured weights from the original training config (distinct from realized episode rewards)."
  );

  let body;
  if (!weights || (active.length === 0 && disabled.length === 0)) {
    body = el("div", { class: "sf-note" }, "Configured reward weights were not recorded for this model.");
  } else {
    const isMinimal = active.length <= 1;
    const makeCell = ([key, val]) => {
      const tone = val > 0 ? "pos" : val < 0 ? "neg" : "zero";
      const desc = REWARD_DESCRIPTIONS[key] || `Configured weight for ${key}.`;
      return el(
        "div",
        { class: `sf-rew-cell ${tone}`, title: `${formatRewardLabel(key)}: ${desc}` },
        el("span", { class: "sf-rew-name" }, formatRewardLabel(key)),
        el("span", { class: `sf-rew-val mono ${tone}` }, formatWeight(val))
      );
    };

    if (isMinimal) {
      const row = el(
        "div",
        { class: "sf-rew-grid sf-rew-grid-minimal" },
        ...(active.length ? active.map(makeCell) : disabled.slice(0, 1).map(makeCell))
      );
      const disabledSummary = disabled.length
        ? el(
            "details",
            { class: "sf-rew-disabled-toggle" },
            el("summary", {}, `${disabled.length} disabled component${disabled.length === 1 ? "" : "s"} (0)`),
            el("div", { class: "sf-rew-grid", style: "margin-top:8px;" }, disabled.map(makeCell))
          )
        : null;
      body = el("div", {}, row, disabledSummary);
    } else {
      body = el(
        "div",
        { class: "sf-rew-grid" },
        ...active.map(makeCell),
        ...disabled.map(makeCell)
      );
    }
  }

  return el(
    "div",
    { class: "sf-rew-section", id: "sf-model-reward-design" },
    headerRow,
    subtitle,
    body
  );
}

// ---- Boot ---------------------------------------------------------------------------------------------------------------

function setBootProgress(pct) {
  const bar = mainRoot?.querySelector(".sf-progress-bar");
  if (!bar) return;
  const clamped = Math.max(0, Math.min(100, Math.round(pct)));
  bar.classList.remove("is-indeterminate");
  bar.setAttribute("aria-valuenow", String(clamped));
  bar.style.setProperty("--sf-progress", `${clamped}%`);
}

async function init() {
  let done = 0;
  const track = (p) => p.finally(() => { done += 1; setBootProgress((done / 2) * 100); });
  try {
    const [lib, skillsRes] = await Promise.all([
      track(fetchJson("/api/library")),
      track(fetchJson("/api/skills").catch(() => ({ entries: [] }))),
    ]);
    state.models = publicModels(lib.entries);
    state.skills = skillsRes.entries || [];
    state.error = null;
  } catch (err) {
    state.error = err.message || "Unable to reach /api/library";
  }

  if (state.error) {
    mainRoot.replaceChildren(
      el(
        "header",
        { class: "sf-disc-header" },
        el("h1", {}, "Models"),
        el("p", {}, "Browse trained agents, their policy architectures, training lineage, capabilities, and recorded gameplay replays.")
      ),
      emptyState("Model Library API unavailable", `Could not load models from /api/library (${state.error}). Start the SkillForge server (python -m lab.server) to browse trained models.`)
    );
    return;
  }

  renderShell();

  const requestedId = getIdFromUrl();
  const initial = (requestedId && state.models.find((m) => m.id === requestedId)) || state.models[0];
  if (initial) {
    selectModel(initial.id, { pushUrl: false });
  }
}

init();
