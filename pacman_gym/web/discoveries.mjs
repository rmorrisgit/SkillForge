// SkillForge Discoveries — Lightweight RPG-inspired ability collection, Capability Sets browser, and inline source explorer.
// Tabs:
//   - Capabilities: 84px Lucide icon grid, clickable status legend, essential metadata, compact eval summary,
//     "Open in Skill Library" link, and full-width incremental typewriter Python implementation.
//   - Capability Sets: compact read-only set cards with included skill icons, capability count, action space size,
//     production/non-production status, clickable capability icons that jump into the source explorer,
//     associated trained models with replay links where available, and "Open in Skill Library" link.

import { mountPublicNav } from "./public/nav.mjs";
import { tokenizePython, highlightPython } from "./public/highlight.mjs";
import { statusColor, createAbilityIcon } from "./public/ability_icons.mjs";
import {
  el,
  emptyState,
  capabilityTypeLabel,
  sourceCategory,
  evalSummaryText,
} from "./public/ui.mjs";

const LEGEND_GROUPS = [
  { key: "registered", label: "Registered", color: "#1df098", match: (e) => Boolean(e.registered) },
  { key: "predictive_dev", label: "Predictive", color: "#00f0ff", match: (e) => e.status === "predictive_dev" },
  { key: "human_reference", label: "Human ref", color: "#c4a5ff", match: (e) => e.status === "human_reference" || e.status === "diagnostic" },
  { key: "experimental", label: "Experimental", color: "#ffb84d", match: (e) => e.status === "experimental" },
  { key: "screened", label: "Screened", color: "#5b9bff", match: (e) => e.status === "screened" || e.status === "accepted_unregistered" || e.status === "registered_other" },
  { key: "rejected", label: "Rejected", color: "#e05263", match: (e) => e.status === "rejected" || e.status === "invalid" },
  { key: "duplicate", label: "Duplicate", color: "#667091", match: (e) => e.status === "duplicate" || e.status === "unclassified" },
  { key: "all", label: "All", color: null, match: () => true },
];

const PRELOAD_REGISTERED_CONCURRENCY = 4;
const PREFETCH_BG_CONCURRENCY = 2;
const PREFETCH_BG_LIMIT = 24;

const state = {
  tab: "capabilities",       // "capabilities" | "sets"
  catalogue: null,
  capsets: null,             // { sets: [...] }
  replayIndex: [],           // [{ file, title }] from replays/index*.json (lightweight)
  error: null,
  filter: "registered",
  selectedId: null,
  selectedSetId: null,
  coreCache: new Map(),      // id -> { detail, code }
  coreInflight: new Map(),
  evalLevelCache: new Map(), // id -> string | null
  codeViewCache: new Map(),  // `${id}::${view}` -> code payload
  setDetailCache: new Map(), // setId -> /api/capsets/detail payload
  setDetailInflight: new Map(),
};

const navRoot = document.getElementById("public-nav");
const mainRoot = document.getElementById("discoveries-root");
let selectionToken = 0;
let setSelectionToken = 0;
let typeRafId = null;
let typeToken = 0;

mountPublicNav(navRoot, { active: "discoveries" });

// ---- Incremental, zero-reparse typewriter reveal ------------------------------------------------------------------------

function cancelTypewriter() {
  typeToken++;
  if (typeRafId !== null) {
    cancelAnimationFrame(typeRafId);
    typeRafId = null;
  }
}

function prefersReducedMotion() {
  return typeof window !== "undefined" && window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function animatePythonCode(codeEl, fullText, helpers) {
  cancelTypewriter();
  const text = String(fullText || "");
  if (!text || prefersReducedMotion()) {
    codeEl.replaceChildren(highlightPython(text, helpers));
    return;
  }

  const tokens = tokenizePython(text, helpers);
  const totalChars = text.length;
  const durationMs = Math.min(1400, Math.max(360, totalChars * 0.42));
  const myToken = ++typeToken;
  const start = performance.now();

  const cursor = el("span", { class: "sf-type-cursor", "aria-hidden": "true" });
  codeEl.replaceChildren(cursor);

  let tokIdx = 0;
  let charInTok = 0;
  let revealed = 0;
  let activeTextNode = null;

  const advanceTo = (targetChars) => {
    while (revealed < targetChars && tokIdx < tokens.length) {
      const tok = tokens[tokIdx];
      const remInTok = tok.text.length - charInTok;
      const take = Math.min(remInTok, targetChars - revealed);

      if (charInTok === 0) {
        activeTextNode = document.createTextNode(tok.text.slice(0, take));
        if (tok.cls) {
          const span = document.createElement("span");
          span.className = tok.cls;
          span.appendChild(activeTextNode);
          codeEl.insertBefore(span, cursor);
        } else {
          codeEl.insertBefore(activeTextNode, cursor);
        }
      } else if (activeTextNode) {
        activeTextNode.data += tok.text.slice(charInTok, charInTok + take);
      }

      charInTok += take;
      revealed += take;
      if (charInTok >= tok.text.length) {
        tokIdx++;
        charInTok = 0;
        activeTextNode = null;
      }
    }
  };

  const step = (now) => {
    if (myToken !== typeToken) return;
    const progress = Math.min(1, (now - start) / durationMs);
    const target = Math.max(1, Math.floor(progress * totalChars));
    advanceTo(target);
    if (revealed < totalChars) {
      typeRafId = requestAnimationFrame(step);
    } else {
      cursor.remove();
      typeRafId = null;
    }
  };

  typeRafId = requestAnimationFrame(step);
}

// ---- URL sync & fetch helpers -------------------------------------------------------------------------------------------

function readUrlParams() {
  const q = new URLSearchParams(location.search);
  return {
    tab: q.get("tab") === "sets" || q.get("set") ? "sets" : "capabilities",
    id: q.get("id"),
    set: q.get("set"),
  };
}

function syncUrl({ push = true } = {}) {
  const url = new URL(location.href);
  url.searchParams.delete("tab");
  url.searchParams.delete("id");
  url.searchParams.delete("set");
  if (state.tab === "sets") {
    url.searchParams.set("tab", "sets");
    if (state.selectedSetId) url.searchParams.set("set", state.selectedSetId);
  } else if (state.selectedId) {
    url.searchParams.set("id", state.selectedId);
  }
  if (push) history.pushState({ tab: state.tab, id: state.selectedId, set: state.selectedSetId }, "", url);
  else history.replaceState({ tab: state.tab, id: state.selectedId, set: state.selectedSetId }, "", url);
}

window.addEventListener("popstate", () => {
  const params = readUrlParams();
  if (params.tab !== state.tab) {
    switchTab(params.tab, { pushUrl: false, targetId: params.id, targetSetId: params.set });
  } else if (state.tab === "capabilities" && params.id && params.id !== state.selectedId) {
    selectCapability(params.id, { pushUrl: false });
  } else if (state.tab === "sets" && params.set && params.set !== state.selectedSetId) {
    selectCapset(params.set, { pushUrl: false });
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

function replaysForModel(modelName) {
  if (!modelName) return [];
  const prefixFile = `${modelName}_`;
  const prefixTitle = `${modelName} |`;
  return state.replayIndex.filter(
    (r) => r.file.startsWith(prefixFile) || (r.title && r.title.startsWith(prefixTitle))
  );
}

// ---- Core preloading & caching ------------------------------------------------------------------------------------------

function loadCore(id) {
  if (state.coreCache.has(id)) return Promise.resolve(state.coreCache.get(id));
  if (state.coreInflight.has(id)) return state.coreInflight.get(id);

  const enc = encodeURIComponent(id);
  const promise = Promise.all([
    fetchJson(`/api/skills/detail?id=${enc}`),
    fetchJson(`/api/skills/code?id=${enc}&view=saved`).catch(() => null),
  ])
    .then(([detail, code]) => {
      const val = { detail, code };
      state.coreCache.set(id, val);
      if (code) state.codeViewCache.set(`${id}::saved`, code);
      const accLevel = detail?.fields?.acceptance?.evidence_level;
      if (accLevel) state.evalLevelCache.set(id, accLevel);
      state.coreInflight.delete(id);
      return val;
    })
    .catch((err) => {
      state.coreInflight.delete(id);
      throw err;
    });

  state.coreInflight.set(id, promise);
  return promise;
}

function loadSetDetail(setId) {
  if (state.setDetailCache.has(setId)) return Promise.resolve(state.setDetailCache.get(setId));
  if (state.setDetailInflight.has(setId)) return state.setDetailInflight.get(setId);

  const promise = fetchJson(`/api/capsets/detail?id=${encodeURIComponent(setId)}`)
    .then((det) => {
      state.setDetailCache.set(setId, det);
      state.setDetailInflight.delete(setId);
      return det;
    })
    .catch((err) => {
      state.setDetailInflight.delete(setId);
      throw err;
    });

  state.setDetailInflight.set(setId, promise);
  return promise;
}

async function ensureEvidenceLevel(detail) {
  const id = detail?.id;
  if (!id) return null;
  if (state.evalLevelCache.has(id)) return state.evalLevelCache.get(id);
  const accLevel = detail?.fields?.acceptance?.evidence_level;
  if (accLevel) {
    state.evalLevelCache.set(id, accLevel);
    return accLevel;
  }
  if (!detail?.has?.evaluation) {
    state.evalLevelCache.set(id, null);
    return null;
  }
  try {
    const ev = await fetchJson(`/api/skills/evaluation?id=${encodeURIComponent(id)}`);
    const lvl = ev?.protocol?.evidence_level || null;
    state.evalLevelCache.set(id, lvl);
    return lvl;
  } catch {
    state.evalLevelCache.set(id, null);
    return null;
  }
}

async function runPool(ids, concurrency, worker) {
  let idx = 0;
  const runners = Array.from({ length: Math.min(concurrency, ids.length) }, async () => {
    while (idx < ids.length) {
      const current = ids[idx++];
      try {
        await worker(current);
      } catch { /* ignore background prefetch failures */ }
    }
  });
  await Promise.all(runners);
}

async function preloadRegisteredThenBackground(entries, initialId) {
  const regIds = entries.filter((e) => e.registered && e.id !== initialId).map((e) => e.id);
  await runPool(regIds, PRELOAD_REGISTERED_CONCURRENCY, (id) => loadCore(id));

  const otherIds = entries
    .filter((e) => !e.registered && e.id !== initialId && !state.coreCache.has(e.id))
    .slice(0, PREFETCH_BG_LIMIT)
    .map((e) => e.id);
  if (otherIds.length) {
    const schedule = typeof requestIdleCallback === "function" ? requestIdleCallback : (fn) => setTimeout(fn, 120);
    schedule(() => {
      runPool(otherIds, PREFETCH_BG_CONCURRENCY, (id) => loadCore(id));
    });
  }
}

// ---- Formatting & matching helpers --------------------------------------------------------------------------------------

function statusLabel(status) {
  return state.catalogue?.status?.[status]?.label || status || "Unknown";
}

function readableName(entry) {
  const raw = entry?.name || entry?.skill_id || entry?.id || "Capability";
  return String(raw).replace(/_/g, " ");
}

function shortDescription(entry) {
  if (entry?.description && String(entry.description).trim()) {
    const t = String(entry.description).trim();
    return t.length > 150 ? t.slice(0, 147) + "…" : t;
  }
  const obj = entry?.objective || {};
  const parts = [obj.name, obj.situation, obj.metric].filter(Boolean);
  if (parts.length) return `Objective: ${parts.join(" · ")}`;
  return `${statusLabel(entry?.status)} capability`;
}

function fullDescription(entry) {
  if (entry?.description && String(entry.description).trim()) return String(entry.description).trim();
  const obj = entry?.objective || {};
  const parts = [obj.name, obj.situation, obj.metric].filter(Boolean);
  return parts.length ? `Objective: ${parts.join(" · ")}` : null;
}

function formatEvidenceLevel(level) {
  if (!level) return null;
  return String(level).replace(/_/g, " ");
}

function compactEvalLine(d, evidenceLevel) {
  const base = evalSummaryText(d);
  const lvl = formatEvidenceLevel(evidenceLevel || d?.fields?.acceptance?.evidence_level);
  if (base && lvl) return `${base} · ${lvl} evidence`;
  if (base) return base;
  if (lvl) return `${lvl} evidence`;
  return null;
}

function filteredEntries() {
  const all = state.catalogue?.entries || [];
  const grp = LEGEND_GROUPS.find((g) => g.key === state.filter) || LEGEND_GROUPS[0];
  return all.filter(grp.match);
}

function metaItem(label, value, { mono = false } = {}) {
  return el(
    "div",
    { class: "sf-meta-item" },
    el("span", { class: "sf-meta-label" }, label),
    el("span", { class: "sf-meta-value" + (mono ? " mono" : "") }, value)
  );
}

// Resolve a skill row from a capability set to its matching catalogue entry (for consistent icon, status border, and deep link)
function resolveSkillEntry(skillRow) {
  const entries = state.catalogue?.entries || [];
  if (skillRow.entry_id) {
    const byId = entries.find((e) => e.id === skillRow.entry_id);
    if (byId) return byId;
  }
  if (skillRow.sha256) {
    const bySha = entries.find((e) => e.kind === "library" && e.sha256 === skillRow.sha256)
      || entries.find((e) => e.sha256 === skillRow.sha256);
    if (bySha) return bySha;
  }
  if (skillRow.skill_id && skillRow.version != null) {
    const byVer = entries.find(
      (e) => e.kind === "library" && e.skill_id === skillRow.skill_id && Number(e.version) === Number(skillRow.version) && (!skillRow.name || e.name === skillRow.name)
    ) || entries.find((e) => e.skill_id === skillRow.skill_id && Number(e.version) === Number(skillRow.version));
    if (byVer) return byVer;
  }
  if (skillRow.name) {
    const byName = entries.find((e) => e.kind === "library" && e.name === skillRow.name);
    if (byName) return byName;
  }
  // Fallback status inference from origin if entry isn't in catalogue
  const fallbackStatus =
    skillRow.entry_status ||
    (skillRow.origin === "human_reference" ? "human_reference"
      : skillRow.origin === "llm_experimental" ? "experimental"
      : skillRow.origin === "llm_predictive" ? "predictive_dev"
      : "registered_other");
  return { ...skillRow, status: fallbackStatus };
}

// ---- Page shell & top-level view tabs (Capabilities | Capability Sets) --------------------------------------------------

function renderPageFrame() {
  const setsCount = (state.capsets?.sets || []).length;

  const header = el(
    "header",
    { class: "sf-disc-header" },
    el("h1", {}, "Discoveries"),
    el(
      "p",
      {},
      "Explore discovered capabilities, their evaluation results, and how they contribute to intelligent game-playing agents."
    )
  );

  const tabs = el(
    "div",
    { class: "sf-view-tabs", role: "tablist", "aria-label": "Discoveries views" },
    el(
      "button",
      {
        type: "button",
        role: "tab",
        class: "sf-view-tab" + (state.tab === "capabilities" ? " active" : ""),
        "aria-selected": String(state.tab === "capabilities"),
        dataset: { viewTab: "capabilities" },
        onClick: () => switchTab("capabilities", { pushUrl: true }),
      },
      "Capabilities"
    ),
    el(
      "button",
      {
        type: "button",
        role: "tab",
        class: "sf-view-tab" + (state.tab === "sets" ? " active" : ""),
        "aria-selected": String(state.tab === "sets"),
        dataset: { viewTab: "sets" },
        onClick: () => switchTab("sets", { pushUrl: true }),
      },
      `Capability Sets${setsCount ? ` (${setsCount})` : ""}`
    )
  );

  const viewHost = el("div", { id: "sf-view-host" });
  mainRoot.replaceChildren(header, tabs, viewHost);
}

function updateViewTabs() {
  for (const btn of document.querySelectorAll(".sf-view-tab")) {
    const active = btn.dataset.viewTab === state.tab;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  }
}

function switchTab(nextTab, { pushUrl = true, targetId = null, targetSetId = null } = {}) {
  cancelTypewriter();
  state.tab = nextTab;
  updateViewTabs();

  if (nextTab === "sets") {
    renderCapsetsView();
    const sets = state.capsets?.sets || [];
    const pick = (targetSetId && sets.some((s) => s.id === targetSetId) && targetSetId)
      || (state.selectedSetId && sets.some((s) => s.id === state.selectedSetId) && state.selectedSetId)
      || (sets[0] && sets[0].id)
      || null;
    if (pick) selectCapset(pick, { pushUrl });
    else syncUrl({ push: pushUrl });
  } else {
    renderCapabilitiesView();
    const entries = state.catalogue?.entries || [];
    let pick = targetId || state.selectedId;
    if (pick && entries.some((e) => e.id === pick)) {
      const targetEntry = entries.find((e) => e.id === pick);
      if (targetEntry && !filteredEntries().some((e) => e.id === pick)) {
        state.filter = targetEntry.registered ? "registered" : "all";
        updateLegendState();
        renderIconGrid();
      }
      selectCapability(pick, { pushUrl });
    } else {
      const visible = filteredEntries();
      const first = (visible[0] || entries[0])?.id || null;
      if (first) selectCapability(first, { pushUrl });
      else syncUrl({ push: pushUrl });
    }
  }
}

// ---- Capabilities View (preserved) --------------------------------------------------------------------------------------

function renderCapabilitiesView() {
  const host = document.getElementById("sf-view-host");
  if (!host) return;
  const entries = state.catalogue?.entries || [];

  const legendItems = [];
  for (const grp of LEGEND_GROUPS) {
    const count = entries.filter(grp.match).length;
    if (count === 0 && grp.key !== "registered" && grp.key !== "all") continue;
    legendItems.push(
      el(
        "button",
        {
          type: "button",
          class: "sf-legend-btn" + (state.filter === grp.key ? " active" : ""),
          "aria-pressed": String(state.filter === grp.key),
          dataset: { filterKey: grp.key },
          onClick: () => {
            state.filter = state.filter === grp.key && grp.key !== "registered" ? "registered" : grp.key;
            updateLegendState();
            renderIconGrid();
            ensureSelectionVisible();
          },
        },
        grp.color ? el("span", { class: "sf-legend-swatch", style: `--swatch:${grp.color}` }) : null,
        `${grp.label} (${count})`
      )
    );
  }

  const spellbook = el(
    "aside",
    { class: "sf-spellbook", "aria-label": "Capability collection" },
    el("div", { class: "sf-status-legend", role: "group", "aria-label": "Filter capabilities by status" }, legendItems),
    el("div", { class: "sf-icon-grid", id: "sf-icon-grid", role: "listbox", "aria-label": "Capabilities" })
  );

  const detailPane = el(
    "section",
    { class: "sf-detail-pane", "aria-label": "Selected capability" },
    el("div", { id: "sf-selected-host" })
  );

  const codeHost = el("div", { id: "sf-code-host", class: "sf-code-full" });

  host.replaceChildren(el("div", { class: "sf-rpg-layout" }, spellbook, detailPane), codeHost);
  renderIconGrid();
}

function updateLegendState() {
  for (const btn of document.querySelectorAll(".sf-legend-btn")) {
    const active = btn.dataset.filterKey === state.filter;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  }
}

function renderIconGrid() {
  const gridEl = document.getElementById("sf-icon-grid");
  if (!gridEl) return;

  const matched = filteredEntries();
  if (!matched.length) {
    gridEl.replaceChildren(el("div", { class: "sf-note", style: "grid-column: 1 / -1;" }, "No capabilities in this status group."));
    return;
  }

  const slots = matched.slice(0, 240).map((entry) => {
    const isSel = entry.id === state.selectedId;
    const tipText = shortDescription(entry);
    const frame = el(
      "div",
      { class: "sf-icon-frame", style: `--status-border:${statusColor(entry.status)}` },
      createAbilityIcon(entry, { size: 32 })
    );

    const prefetchOnIntent = () => {
      if (!state.coreCache.has(entry.id) && !state.coreInflight.has(entry.id)) {
        loadCore(entry.id).catch(() => {});
      }
    };

    return el(
      "button",
      {
        type: "button",
        role: "option",
        class: "sf-icon-slot" + (isSel ? " selected" : ""),
        "aria-selected": String(isSel),
        title: tipText,
        dataset: { entryId: entry.id },
        onPointerenter: prefetchOnIntent,
        onFocus: prefetchOnIntent,
        onClick: () => selectCapability(entry.id, { pushUrl: true }),
      },
      frame,
      el("span", { class: "sf-icon-name" }, readableName(entry))
    );
  });

  if (matched.length > 240) {
    slots.push(
      el("div", { class: "sf-note", style: "grid-column: 1 / -1;" }, `Showing first 240 of ${matched.length} capabilities. Select a narrower status above.`)
    );
  }
  gridEl.replaceChildren(...slots);
}

function ensureSelectionVisible() {
  const matched = filteredEntries();
  if (!matched.length) return;
  if (!matched.some((e) => e.id === state.selectedId)) {
    selectCapability(matched[0].id, { pushUrl: false });
  }
}

async function selectCapability(id, { pushUrl = true } = {}) {
  cancelTypewriter();
  const token = ++selectionToken;
  state.selectedId = id;
  syncUrl({ push: pushUrl });

  for (const btn of document.querySelectorAll(".sf-icon-slot")) {
    const active = btn.dataset.entryId === id;
    btn.classList.toggle("selected", active);
    btn.setAttribute("aria-selected", String(active));
  }

  const selectedHost = document.getElementById("sf-selected-host");
  const codeHost = document.getElementById("sf-code-host");
  const lightEntry = (state.catalogue?.entries || []).find((e) => e.id === id);
  const cachedCore = state.coreCache.get(id);

  let detail, code;
  if (cachedCore) {
    ({ detail, code } = cachedCore);
    renderSelectedCard(detail, state.evalLevelCache.get(id));
    renderCodeSection(detail, code);
  } else {
    if (lightEntry) renderSelectedCard(lightEntry, state.evalLevelCache.get(id));
    if (codeHost) {
      codeHost.replaceChildren(
        el("section", { class: "sf-panel", style: "margin-bottom:0;" }, el("h2", {}, "Implementation"), el("div", { class: "sf-note" }, "Loading source…"))
      );
    }
    try {
      const core = await loadCore(id);
      if (token !== selectionToken || state.tab !== "capabilities") return;
      ({ detail, code } = core);
      renderSelectedCard(detail, state.evalLevelCache.get(id));
      renderCodeSection(detail, code);
    } catch (err) {
      if (token !== selectionToken || state.tab !== "capabilities") return;
      if (selectedHost) selectedHost.replaceChildren(emptyState("Capability not found", err.message || "Could not load this capability record."));
      if (codeHost) codeHost.replaceChildren();
      return;
    }
  }

  if (!state.evalLevelCache.has(id) && detail?.has?.evaluation) {
    ensureEvidenceLevel(detail).then((lvl) => {
      if (token !== selectionToken || state.tab !== "capabilities" || !lvl) return;
      renderSelectedCard(detail, lvl);
    });
  }
}

function renderSelectedCard(d, evidenceLevel = null) {
  const host = document.getElementById("sf-selected-host");
  if (!host) return;

  const src = sourceCategory(d);
  const capType = capabilityTypeLabel(d.capability_kind);
  const desc = fullDescription(d);
  const evalLine = compactEvalLine(d, evidenceLevel);

  const sourceText =
    src.key === "human"
      ? "Human-authored reference"
      : src.key === "llm"
        ? "LLM-generated"
        : src.label;

  const metaItems = [
    metaItem("Status", statusLabel(d.status)),
    capType ? metaItem("Capability type", capType) : null,
    metaItem("Source", sourceText),
    d.model ? metaItem("Originating LLM", d.model, { mono: true }) : null,
    evalLine ? metaItem("Evaluation", evalLine) : null,
  ].filter(Boolean);

  const hero = el(
    "div",
    { class: "sf-cap-hero" },
    el(
      "div",
      { class: "sf-icon-frame-lg", style: `--status-border:${statusColor(d.status)}` },
      createAbilityIcon(d, { size: 36 })
    ),
    el(
      "div",
      { class: "sf-cap-hero-text" },
      el("h2", {}, readableName(d)),
      desc ? el("p", { class: "sf-cap-hero-desc" }, desc) : null
    )
  );

  const actions = el(
    "div",
    { style: "margin-top: 18px; padding-top: 16px; border-top: 1px solid var(--sf-border); display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;" },
    el(
      "a",
      { class: "sf-btn sf-btn-accent", href: `/skills.html?id=${encodeURIComponent(d.id)}` },
      "Open in Skill Library →"
    )
  );

  host.replaceChildren(
    el(
      "section",
      { class: "sf-selected-card", style: "margin-bottom:0;" },
      hero,
      el("div", { class: "sf-meta-list" }, metaItems),
      actions
    )
  );
}

function renderCodeSection(d, code) {
  const host = document.getElementById("sf-code-host");
  if (!host) return;

  const initialSrc = code?.text ?? d.source?.text ?? null;
  const helpers = code?.helpers || d.source?.analysis?.helpers || [];

  if (!initialSrc) {
    host.replaceChildren(
      el(
        "section",
        { class: "sf-panel", style: "margin-bottom:0;" },
        el("h2", {}, "Implementation"),
        el("div", { class: "sf-note" }, "No source code is recorded for this capability.")
      )
    );
    return;
  }

  let currentFullSource = initialSrc;
  const codeEl = el("code", {});
  const pre = el("pre", { class: "sf-code-block" }, codeEl);

  const copyBtn = el(
    "button",
    {
      type: "button",
      class: "sf-btn",
      onClick: async () => {
        try {
          await navigator.clipboard.writeText(currentFullSource);
          copyBtn.textContent = "Copied";
          setTimeout(() => { copyBtn.textContent = "Copy"; }, 1400);
        } catch { /* ignore */ }
      },
    },
    "Copy"
  );

  const viewButtons = [];
  for (const v of code?.views || []) {
    if (!v.available) continue;
    viewButtons.push(
      el(
        "button",
        {
          type: "button",
          class: "sf-btn" + (v.key === code.view ? " sf-btn-accent" : ""),
          onClick: async (ev) => {
            const btn = ev.currentTarget;
            const cacheKey = `${d.id}::${v.key}`;
            const mySel = selectionToken;
            try {
              let next = state.codeViewCache.get(cacheKey);
              if (!next) {
                next = await fetchJson(`/api/skills/code?id=${encodeURIComponent(d.id)}&view=${encodeURIComponent(v.key)}`);
                state.codeViewCache.set(cacheKey, next);
              }
              if (mySel !== selectionToken || state.tab !== "capabilities") return;
              if (next.text != null) {
                currentFullSource = next.text;
                animatePythonCode(codeEl, currentFullSource, next.helpers || helpers);
              }
              for (const sib of btn.parentElement.querySelectorAll("button")) sib.classList.remove("sf-btn-accent");
              btn.classList.add("sf-btn-accent");
            } catch { /* ignore */ }
          },
        },
        v.label
      )
    );
  }

  host.replaceChildren(
    el(
      "section",
      { class: "sf-panel", style: "margin-bottom:0;" },
      el(
        "div",
        { class: "sf-code-toolbar" },
        el("div", { class: "sf-badges" }, el("h2", { style: "margin:0 8px 0 0;" }, "Implementation"), viewButtons),
        el(
          "div",
          { class: "sf-badges" },
          copyBtn,
          el("a", { class: "sf-btn", href: `/api/skills/source?id=${encodeURIComponent(d.id)}`, download: d.source?.filename || "skill.py" }, "Download .py")
        )
      ),
      pre
    )
  );

  animatePythonCode(codeEl, currentFullSource, helpers);
}

// ---- Capability Sets View -----------------------------------------------------------------------------------------------

function renderCapsetsView() {
  const host = document.getElementById("sf-view-host");
  if (!host) return;
  const sets = state.capsets?.sets || [];

  if (!sets.length) {
    host.replaceChildren(
      emptyState("No capability sets recorded", "No frozen capability sets (manifests) were found in this workspace.")
    );
    return;
  }

  const listEl = el(
    "div",
    { class: "sf-set-list", id: "sf-set-list", role: "listbox", "aria-label": "Capability sets" },
    sets.map((s) => renderCapsetCard(s))
  );

  const leftPane = el("aside", { class: "sf-spellbook", "aria-label": "Capability sets" }, listEl);
  const rightPane = el(
    "section",
    { class: "sf-detail-pane", "aria-label": "Selected capability set" },
    el("div", { id: "sf-set-detail-host" })
  );

  host.replaceChildren(el("div", { class: "sf-rpg-layout" }, leftPane, rightPane));
}

function renderCapsetCard(s) {
  const isSel = s.id === state.selectedSetId;
  const nCaps = s.skill_count ?? (s.skills || []).length;
  const actionSize = s.action_space_size ?? (5 + nCaps);
  const isProd = s.production === true;

  const icons = (s.skills || []).map((sk) => {
    const resolved = resolveSkillEntry(sk);
    return el(
      "span",
      {
        class: "sf-set-mini-ico",
        style: `--status-border:${statusColor(resolved.status)}`,
        title: `${readableName(sk)} (${sk.skill_id}@v${sk.version})`,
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
      dataset: { setId: s.id },
      onPointerenter: () => {
        if (!state.setDetailCache.has(s.id) && !state.setDetailInflight.has(s.id)) {
          loadSetDetail(s.id).catch(() => {});
        }
      },
      onClick: () => selectCapset(s.id, { pushUrl: true }),
    },
    el(
      "div",
      { class: "sf-set-card-head" },
      el("span", { class: "sf-set-card-name" }, s.name || s.id),
      el("span", { class: `sf-set-prod-tag ${isProd ? "prod" : "nonprod"}` }, isProd ? "Production" : "Non-production")
    ),
    icons.length ? el("div", { class: "sf-set-icons-row" }, icons) : null,
    el(
      "div",
      { class: "sf-set-card-meta" },
      el("span", {}, `${nCaps} ${nCaps === 1 ? "capability" : "capabilities"}`),
      el("span", {}, `${actionSize} actions (5 primitive + ${nCaps})`)
    )
  );
}

async function selectCapset(setId, { pushUrl = true } = {}) {
  const token = ++setSelectionToken;
  state.selectedSetId = setId;
  syncUrl({ push: pushUrl });

  for (const btn of document.querySelectorAll(".sf-set-card")) {
    const active = btn.dataset.setId === setId;
    btn.classList.toggle("selected", active);
    btn.setAttribute("aria-selected", String(active));
  }

  const light = (state.capsets?.sets || []).find((s) => s.id === setId);
  const cached = state.setDetailCache.get(setId);
  if (cached) {
    renderCapsetDetail(cached);
    return;
  }
  if (light) renderCapsetDetail(light);

  try {
    const det = await loadSetDetail(setId);
    if (token !== setSelectionToken || state.tab !== "sets") return;
    renderCapsetDetail(det);
  } catch { /* keep light summary if detail fails */ }
}

function capsetSummaryDescription(s) {
  if (s.description && String(s.description).trim()) return String(s.description).trim();
  const names = (s.skills || []).map((sk) => readableName(sk));
  const nCaps = s.skill_count ?? names.length;
  const actionSize = s.action_space_size ?? (5 + nCaps);
  if (names.length) {
    return `Combines ${names.join(", ")} with the 5 primitive Pac-Man actions (${actionSize} total actions).`;
  }
  return `Frozen capability set providing ${actionSize} total actions.`;
}

function renderCapsetDetail(s) {
  const host = document.getElementById("sf-set-detail-host");
  if (!host) return;

  const nCaps = s.skill_count ?? (s.skills || []).length;
  const actionSize = s.action_space_size ?? (5 + nCaps);
  const isProd = s.production === true;
  const prodLabel = isProd
    ? "Production"
    : s.tier === "mixed"
      ? "Non-production (mixed tier)"
      : "Non-production";

  const metaItems = [
    metaItem("Status", prodLabel),
    metaItem("Capabilities", String(nCaps), { mono: true }),
    metaItem("Action space", `${actionSize} actions (5 primitive + ${nCaps})`, { mono: true }),
  ];

  // Clickable included capabilities — clicking opens that capability in the Discoveries source explorer
  const capButtons = (s.skills || []).map((sk) => {
    const resolved = resolveSkillEntry(sk);
    const targetId = resolved.id || sk.entry_id || null;
    const versionTxt = sk.skill_id && sk.version != null ? `${sk.skill_id}@v${sk.version}` : "";
    const frame = el(
      "div",
      { class: "sf-icon-frame", style: `--status-border:${statusColor(resolved.status)}` },
      createAbilityIcon(resolved, { size: 32 })
    );

    return el(
      "button",
      {
        type: "button",
        class: "sf-set-cap-btn",
        title: targetId ? `Inspect ${readableName(sk)} in Discoveries` : readableName(sk),
        disabled: !targetId,
        onClick: () => {
          if (targetId) switchTab("capabilities", { pushUrl: true, targetId });
        },
      },
      frame,
      el("span", { class: "sf-icon-name" }, readableName(sk)),
      versionTxt ? el("span", { class: "sf-set-cap-ver" }, versionTxt) : null
    );
  });

  // Associated trained models (where recorded) + links to applicable replays
  const rawModels = s.used?.models || s.experiments || [];
  const seenModels = new Set();
  const models = [];
  for (const m of rawModels) {
    if (!m || !m.name || seenModels.has(m.name)) continue;
    seenModels.add(m.name);
    models.push(m);
  }

  const modelSection = el(
    "div",
    { style: "margin-top: 22px; padding-top: 18px; border-top: 1px solid var(--sf-border);" },
    el("h3", { style: "margin: 0 0 8px; font-size: 14px; color: var(--sf-ink-2);" }, "Associated Trained Models"),
    models.length
      ? el(
          "div",
          { class: "sf-models-list" },
          models.map((m) => {
            const replays = replaysForModel(m.name);
            const links = [];
            if (replays.length) {
              links.push(
                el(
                  "a",
                  { class: "sf-card-link", href: `/?mode=replay&replay=${encodeURIComponent(replays[0].file)}` },
                  replays.length > 1 ? `Watch replay (${replays.length}) →` : "Watch replay →"
                )
              );
            }
            return el(
              "div",
              { class: "sf-model-row" },
              el("span", { class: "sf-model-name" }, m.name),
              el("div", { class: "sf-model-links" }, links.length ? links : el("span", { class: "sf-text-muted", style: "font-size:12px;" }, "No recorded replay"))
            );
          })
        )
      : el("div", { class: "sf-note" }, "No trained models in this workspace are recorded as using this capability set.")
  );

  const actions = el(
    "div",
    { style: "margin-top: 20px; padding-top: 16px; border-top: 1px solid var(--sf-border); display: flex; align-items: center; gap: 10px;" },
    el(
      "a",
      { class: "sf-btn sf-btn-accent", href: `/skills.html?set=${encodeURIComponent(s.id)}` },
      "Open in Skill Library →"
    )
  );

  host.replaceChildren(
    el(
      "section",
      { class: "sf-selected-card", style: "margin-bottom:0;" },
      el(
        "div",
        { class: "sf-cap-hero-text", style: "margin-bottom: 16px;" },
        el("h2", { style: "margin: 0 0 6px; font-size: clamp(20px, 2.3vw, 26px);" }, s.name || s.id),
        el("p", { class: "sf-cap-hero-desc" }, capsetSummaryDescription(s))
      ),
      el("div", { class: "sf-meta-list" }, metaItems),
      el(
        "div",
        { style: "margin-top: 20px; padding-top: 16px; border-top: 1px solid var(--sf-border);" },
        el("h3", { style: "margin: 0; font-size: 14px; color: var(--sf-ink-2);" }, "Included Capabilities"),
        el("div", { class: "sf-set-caps-grid" }, capButtons)
      ),
      modelSection,
      actions
    )
  );
}

// ---- Boot ---------------------------------------------------------------------------------------------------------------

async function init() {
  try {
    const [catalogue, capsets] = await Promise.all([
      fetchJson("/api/skills"),
      fetchJson("/api/capsets").catch(() => ({ sets: [] })),
      loadReplayIndex(),
    ]);
    state.catalogue = catalogue;
    state.capsets = capsets;
    state.error = null;
  } catch (err) {
    state.error = err.message || "Unable to reach /api/skills";
  }

  if (state.error) {
    mainRoot.replaceChildren(
      el(
        "header",
        { class: "sf-disc-header" },
        el("h1", {}, "Discoveries"),
        el("p", {}, "Explore discovered capabilities, their evaluation results, and how they contribute to intelligent game-playing agents.")
      ),
      emptyState("Skill Library API unavailable", `Could not load capabilities from /api/skills (${state.error}). Start the SkillForge server (python -m lab.server) to browse recorded discoveries.`)
    );
    return;
  }

  const allEntries = state.catalogue?.entries || [];
  const params = readUrlParams();
  state.tab = params.tab;

  if (params.id) {
    const found = allEntries.find((e) => e.id === params.id);
    if (found && !found.registered) state.filter = "all";
  } else if (!allEntries.some((e) => e.registered)) {
    state.filter = "all";
  }

  renderPageFrame();

  if (state.tab === "sets") {
    switchTab("sets", { pushUrl: false, targetSetId: params.set });
    preloadRegisteredThenBackground(allEntries, null);
  } else {
    renderCapabilitiesView();
    const visible = filteredEntries();
    let initialId = null;
    if (params.id && allEntries.some((e) => e.id === params.id)) {
      initialId = params.id;
    } else if (visible.length) {
      initialId = visible[0].id;
    } else if (allEntries.length) {
      initialId = allEntries[0].id;
    }

    if (initialId) {
      selectCapability(initialId, { pushUrl: false });
      preloadRegisteredThenBackground(allEntries, initialId);
    }
  }
}

init();
