// SkillForge Public Models Showcase — read-only browser of trained models.
// Reuses existing /api/library, /api/compare, /api/skills (for capability icons/links), and /replays/index*.json.
// Never fabricates metrics or lineage; keeps BC samples strictly separate from PPO environment steps.

import { mountPublicNav } from "./public/nav.mjs";
import { statusColor, createAbilityIcon } from "./public/ability_icons.mjs";
import { el, emptyState } from "./public/ui.mjs";
import { highlightPython } from "./public/highlight.mjs";
import { ALL_REWARD_TERMS } from "./rewards_card.mjs";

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
  { key: "strict", label: "Strict engine", match: (e) => e.collision_mode === "strict" },
];

const state = {
  models: [],
  skills: [],
  replayIndex: [],
  error: null,
  filter: "all",
  selectedId: null,
  evalCache: new Map(),     // entryKey -> compare run object
  evalInflight: new Map(),
  rewardSourceCache: new Map(),
};

const navRoot = document.getElementById("public-nav");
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
  if (push) history.pushState({ id }, "", url);
  else history.replaceState({ id }, "", url);
}

window.addEventListener("popstate", () => {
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

async function loadReplayIndex() {
  const getList = (p) =>
    fetch(p, { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => (Array.isArray(d?.replays) ? d.replays : []))
      .catch(() => []);
  const [tracked, local] = await Promise.all([getList("/replays/index.json"), getList("/replays/index.local.json")]);
  const seen = new Set();
  const out = [];
  for (const r of [...tracked, ...local]) {
    if (r && r.file && !seen.has(r.file)) {
      seen.add(r.file);
      out.push(r);
    }
  }
  state.replayIndex = out;
}

function replaysForModel(m) {
  if (!m?.name) return [];
  const prefixFile = `${m.name}_`;
  const prefixTitle = `${m.name} |`;
  return state.replayIndex.filter(
    (r) => r.file.startsWith(prefixFile) || (r.title && r.title.startsWith(prefixTitle))
  );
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

function renderShell() {
  const header = el(
    "header",
    { class: "sf-disc-header" },
    el("h1", {}, "Models"),
    el("p", {}, "Browse trained agents, their policy architectures, training lineage, capabilities, and recorded gameplay replays.")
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
    el("div", { id: "sf-model-detail-host" })
  );

  mainRoot.replaceChildren(header, el("div", { class: "sf-rpg-layout" }, leftPane, rightPane));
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
    const isStrict = m.collision_mode === "strict";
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
        el("span", { class: "sf-set-card-name" }, m.name),
        el("span", { class: `sf-set-prod-tag ${isStrict ? "prod" : "nonprod"}` }, isStrict ? "Strict" : "Legacy")
      ),
      icons.length ? el("div", { class: "sf-set-icons-row" }, icons) : null,
      el(
        "div",
        { class: "sf-set-card-meta" },
        el("span", {}, policyLabel(m)),
        steps ? el("span", {}, `${fmtSteps(steps)} PPO`) : null,
        m.objective ? el("span", {}, m.objective) : null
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
  renderModelDetail(m, cachedEval !== undefined ? cachedEval : undefined);

  if (cachedEval === undefined) {
    const ev = await loadModelEval(m);
    if (token !== selectionToken) return;
    renderModelDetail(m, ev);
  }
}

function renderModelDetail(m, compareRun) {
  const host = document.getElementById("sf-model-detail-host");
  if (!host) return;

  const lin = m.lineage || {};
  const isStrict = m.collision_mode === "strict";
  const curSteps = lin.current_ppo_steps ?? m.timesteps_done ?? m.training_budget;
  const cumSteps = lin.cumulative_ppo_steps;
  const bcSamples = lin.bc_samples;

  const metaItems = [
    metaItem("Policy architecture", policyLabel(m)),
    metaItem("Engine", isStrict ? "Strict collision" : "Legacy"),
    m.objective ? metaItem("Reward objective", m.objective, { mono: true }) : null,
    m.hybrid?.action_space_size ? metaItem("Action space", `${m.hybrid.action_space_size} actions (5 primitive + ${m.hybrid.skills?.length || 0})`, { mono: true }) : metaItem("Action space", "5 primitive actions", { mono: true }),
    cumSteps != null ? metaItem("Cumulative PPO steps", fmtSteps(cumSteps), { mono: true }) : (curSteps != null ? metaItem("PPO steps", fmtSteps(curSteps), { mono: true }) : null),
    typeof bcSamples === "number" && bcSamples > 0 ? metaItem("BC samples (separate)", bcSamples.toLocaleString("en-US"), { mono: true }) : null,
  ].filter(Boolean);

  // Evaluation summary table (if available)
  let evalSection = null;
  if (compareRun === undefined) {
    evalSection = el(
      "div",
      { style: "margin-top: 20px; padding-top: 16px; border-top: 1px solid var(--sf-border);" },
      el("h3", { style: "margin: 0 0 8px; font-size: 14px; color: var(--sf-ink-2);" }, "Evaluation Summary"),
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
        { style: "margin-top: 20px; padding-top: 16px; border-top: 1px solid var(--sf-border);" },
        el("h3", { style: "margin: 0 0 10px; font-size: 14px; color: var(--sf-ink-2);" }, "Final Evaluation"),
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
        { style: "margin-top: 20px; padding-top: 16px; border-top: 1px solid var(--sf-border);" },
        el("h3", { style: "margin: 0; font-size: 14px; color: var(--sf-ink-2);" }, "Capabilities Used"),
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
    { style: "margin-top: 20px; padding-top: 16px; border-top: 1px solid var(--sf-border);" },
    el("h3", { style: "margin: 0 0 8px; font-size: 14px; color: var(--sf-ink-2);" }, "Recorded Replays"),
    replays.length
      ? el(
          "div",
          { class: "sf-models-list" },
          replays.slice(0, 6).map((r) =>
            el(
              "div",
              { class: "sf-model-row" },
              el("span", { class: "sf-model-name", style: "font-weight:500; font-size:12.5px;" }, r.title || r.file),
              el("a", { class: "sf-card-link", href: `/?mode=replay&replay=${encodeURIComponent(r.file)}` }, "Watch replay →")
            )
          )
        )
      : el("div", { class: "sf-note" }, "No recorded replays in this workspace for this model.")
  );

  const actions = el(
    "div",
    { style: "margin-top: 20px; padding-top: 16px; border-top: 1px solid var(--sf-border); display: flex; align-items: center; gap: 10px;" },
    el("a", { class: "sf-btn sf-btn-accent", href: `/library.html?id=${encodeURIComponent(m.id)}` }, "Open in Model Library →")
  );

  host.replaceChildren(
    el(
      "section",
      { class: "sf-selected-card", style: "margin-bottom:0;" },
      el("h2", { style: "margin: 0 0 14px; font-size: clamp(20px, 2.3vw, 26px); overflow-wrap: anywhere;" }, m.name),
      el("div", { class: "sf-meta-list" }, metaItems),
      evalSection,
      capSection,
      rewardSection,
      replaySection,
      actions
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
    el("h3", { style: "margin: 0; font-size: 14px; color: var(--sf-ink-2);" }, "Reward Design"),
    objective ? el("span", { class: "sf-rew-obj mono" }, objective) : null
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

  let implDetails = null;
  {   // always offered: whether the source can be shown is the backend's decision (/api/library/reward-source)
    const codeHost = el("div", { class: "sf-rew-impl-body" });
    implDetails = el(
      "details",
      { class: "sf-rew-impl" },
      el("summary", {}, "Reward implementation"),
      codeHost
    );
    implDetails.addEventListener("toggle", async () => {
      if (!implDetails.open || implDetails.dataset.loaded) return;
      implDetails.dataset.loaded = "1";
      codeHost.replaceChildren(el("div", { class: "sf-note" }, "Loading reward implementation…"));
      let data = state.rewardSourceCache.get(m.id);
      if (!data) {
        try {
          data = await fetchJson(`/api/library/reward-source?id=${encodeURIComponent(m.id)}`);
        } catch (err) {
          data = { available: false };
        }
        state.rewardSourceCache.set(m.id, data);
      }
      if (!data.available || !data.source) {
        // the server's reason (commit, hashes, verification detail) stays out of the public page
        codeHost.replaceChildren(el("div", { class: "sf-note" }, "Original reward implementation unavailable."));
        return;
      }
      // whether this is exactly the code the model trained with (decided on the server; plain language, no revision or hash):
      // source from a dirty or unrecorded working tree is labelled as possibly different, never presented as exact
      const note = el(
        "div",
        { class: "sf-rew-impl-meta", dataset: { exactness: data.exactness || "unknown_tree" } },
        data.note || (data.exact ? "The reward implementation this model was trained with."
          : "The committed reward implementation from when this model was trained; the code actually used may differ.")
      );
      const pre = document.createElement("pre");
      pre.className = "sf-code-pre sf-rew-code";
      const code = document.createElement("code");
      code.appendChild(highlightPython(data.source));
      pre.appendChild(code);
      codeHost.replaceChildren(note, pre);
    });
  }

  return el(
    "div",
    { class: "sf-rew-section", id: "sf-model-reward-design" },
    headerRow,
    subtitle,
    body,
    implDetails
  );
}

// ---- Boot ---------------------------------------------------------------------------------------------------------------

async function init() {
  try {
    const [lib, skillsRes] = await Promise.all([
      fetchJson("/api/library"),
      fetchJson("/api/skills").catch(() => ({ entries: [] })),
      loadReplayIndex(),
    ]);
    const all = (lib.entries || []).filter((e) => ["local", "bundled", "imported"].includes(e.source));
    const localNames = new Set(all.filter((e) => e.source === "local").map((e) => e.name));
    state.models = all.filter((e) => !(e.source === "bundled" && localNames.has(e.original_run || e.provenance?.original_name)));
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
