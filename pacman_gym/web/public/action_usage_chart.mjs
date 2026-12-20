// Action Usage card of the public Models page: what share of its decisions a model gave to each action.
// Hybrid models: hybrid_eval.jsonl, written at every periodic evaluation during training (via /api/compare's skill_history), so the shares
// are shown over training, with the five primitive moves either grouped or split out. Standard models record no per-move counts during
// evaluation, so their primitive-move breakdown is counted from the model's recorded replay games (whole episodes; actions as executed).
// Nothing is estimated: every share is a recorded count divided by the recorded total at that point.

import { el } from "./ui.mjs";
import { fmtInt, fmtSteps, loadChartJs, rgba, themeColors } from "./training_chart.mjs";

const PRIMITIVES = ["noop", "up", "down", "left", "right"];
const PRIM_LABEL = { noop: "Stay (no-op)", up: "Up", down: "Down", left: "Left", right: "Right" };
const SUITE_LABELS = {
  det_fixed: "Deterministic, fixed start",
  sto_fixed: "Stochastic, fixed start",
  det_noop30: "Deterministic, random start delay",
};
const suiteLabel = (id) => SUITE_LABELS[id] || id;
const pct = (v, d = 1) => `${(100 * v).toFixed(d)}%`;
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const MAX_REPLAYS = 30;

// ---- data -------------------------------------------------------------------------------------------------------------

// hybrid: [{x, run, label, suites: {suite: {action: count}}}] from /api/compare's skill_history
function hybridHistory(compareRun, offset) {
  const hist = Array.isArray(compareRun?.skill_history) ? compareRun.skill_history : [];
  return hist
    .filter((r) => isNum(r?.timesteps) && r.suites && typeof r.suites === "object")
    .map((r) => ({ x: offset + r.timesteps, run: r.timesteps, label: r.label, suites: r.suites }))
    .sort((a, b) => a.x - b.x);
}

// the replay JSON of a model's replay entry: run games (/api/games), library replays (replay_url=...) or the bundled /replays/ folder
function replayFetchUrl(r) {
  if (r.fetchUrl) return r.fetchUrl;
  const m = /replay_url=([^&]+)/.exec(r?.url || "");
  if (m) return decodeURIComponent(m[1]);
  return `/replays/${encodeURIComponent(r.file)}`;
}

async function fetchJson(url) {
  const res = await fetch(url, { headers: { Accept: "application/json" } });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

// standard: primitive-move counts per (checkpoint, suite) from the model's recorded replay games
const replayCache = new Map();          // model id -> Promise<{groups, games}>
function loadReplayCounts(m, replayList, offset) {
  if (replayCache.has(m.id)) return replayCache.get(m.id);
  const p = (async () => {
    const list = [];
    const seen = new Set();
    if (m.source === "local") {
      try {
        const g = await fetchJson(`/api/games/${encodeURIComponent(m.name)}`);
        for (const f of g.files || []) {
          if (seen.has(f.file)) continue;
          seen.add(f.file);
          list.push({ file: f.file, fetchUrl: `/api/games/${encodeURIComponent(m.name)}/${encodeURIComponent(f.file)}` });
        }
      } catch { /* the run has no recorded games */ }
    }
    for (const r of replayList || []) {
      if (r?.file && !seen.has(r.file)) { seen.add(r.file); list.push(r); }
    }
    const groups = new Map();          // `${timesteps}|${suite}` -> {run, label, suite, counts, games}
    const docs = await Promise.all(list.slice(0, MAX_REPLAYS).map((r) => fetchJson(replayFetchUrl(r)).catch(() => null)));
    for (const d of docs) {
      const acts = Array.isArray(d?.actions) ? d.actions : null;
      const src = d?.source || {};
      if (!acts || !isNum(src.timesteps)) continue;
      const key = `${src.timesteps}|${src.suite || "?"}`;
      if (!groups.has(key)) {
        groups.set(key, { run: src.timesteps, x: offset + src.timesteps, label: src.checkpoint === "final" ? "final" : String(src.checkpoint ?? ""),
                          suite: src.suite || null, counts: Object.fromEntries(PRIMITIVES.map((k) => [k, 0])), games: 0, other: 0 });
      }
      const g = groups.get(key);
      g.games += 1;
      for (const a of acts) {
        if (Number.isInteger(a) && a >= 0 && a < PRIMITIVES.length) g.counts[PRIMITIVES[a]] += 1;
        else g.other += 1;
      }
    }
    return { groups: [...groups.values()].sort((a, b) => a.x - b.x), games: docs.filter(Boolean).length };
  })();
  replayCache.set(m.id, p);
  return p;
}

// ---- colours ----------------------------------------------------------------------------------------------------------

function palette() {
  const css = getComputedStyle(document.documentElement);
  const v = (n, f) => css.getPropertyValue(n).trim() || f;
  return {
    caps: [1, 2, 3, 4, 5, 6].map((i) => v(`--sf-act-cap-${i}`, "#35f6e6")),
    prim: Object.fromEntries(PRIMITIVES.map((k) => [k, v(`--sf-act-${k}`, "#ff6a00")])),
    primShade: PRIMITIVES.map((_, i) => v(`--sf-act-shade-${i + 1}`, "#ff6a00")),
    primGroup: v("--sf-act-primitive", "#808898"),
  };
}

// ---- chart ------------------------------------------------------------------------------------------------------------

let current = null;
document.addEventListener("sf:theme", () => {
  if (current && current.host.isConnected) current.draw({ animate: false });
});

// series: [{key, label, colorOf: (pal) => colour, values: [share per point], counts: [count per point]}]
async function drawUsage(host, cfg) {
  const Chart = await loadChartJs();
  if (!host.isConnected) return;
  if (!Chart) {
    host.replaceChildren(el("div", { class: "sf-tp-empty" }, "Charts need Chart.js: run python bootstrap.py (it downloads it), then reload this page."));
    return;
  }
  const draw = ({ animate }) => {
    if (current?.chart) current.chart.destroy();
    const c = themeColors();
    const pal = palette();
    const tickFont = { family: c.font, size: 11 };
    const canvas = el("canvas", { role: "img", "aria-label": cfg.ariaLabel });
    host.replaceChildren(canvas);
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    const tooltip = {
      backgroundColor: c.panel, borderColor: c.panelBorder, borderWidth: 1, padding: 10, cornerRadius: 6,
      titleColor: c.ink, bodyColor: c.ink, titleFont: { ...tickFont, weight: "600" }, bodyFont: tickFont, boxWidth: 8, boxHeight: 8,
    };
    const label = (item) => {
      const s = cfg.series[item.datasetIndex];
      const i = item.dataIndex;
      return ` ${s.label}: ${pct(s.values[i])} (${fmtInt(s.counts[i])} ${cfg.unit})`;
    };
    const legendColor = (item) => {
      const col = cfg.series[item.datasetIndex].colorOf(pal);
      return { borderColor: col, backgroundColor: col };
    };
    let chart;
    if (cfg.points.length >= 2) {
      // stacked shares over training: each band is one action's share of the decisions at that evaluation
      chart = new Chart(canvas, {
        type: "line",
        data: {
          datasets: cfg.series.map((s, k) => ({
            label: s.label, data: cfg.points.map((p, i) => ({ x: p.x, y: 100 * s.values[i] })), parsing: false,
            borderColor: s.colorOf(pal), backgroundColor: rgba(s.colorOf(pal), 0.78), borderWidth: 1, tension: 0,
            fill: k === 0 ? "origin" : "-1", pointRadius: 0, pointHoverRadius: 3.5, pointBackgroundColor: s.colorOf(pal),
          })),
        },
        options: {
          responsive: true, maintainAspectRatio: false, animation: animate && !reduce ? { duration: 600, easing: "easeOutQuart" } : false,
          layout: { padding: { top: 6, right: 10 } },
          interaction: { mode: "index", intersect: false },
          scales: {
            x: {
              type: "linear", min: cfg.points[0].x, max: cfg.points[cfg.points.length - 1].x,
              title: { display: true, text: cfg.xTitle, color: c.tick, font: tickFont },
              ticks: { color: c.tick, font: tickFont, maxTicksLimit: 7, callback: (v) => fmtSteps(v) },
              grid: { display: false }, border: { color: c.axis },
            },
            y: {
              stacked: true, min: 0, max: 100,
              title: { display: true, text: "Share of decisions", color: c.tick, font: tickFont },
              ticks: { color: c.tick, font: tickFont, stepSize: 25, callback: (v) => `${v}%` },
              grid: { color: c.grid, drawTicks: false }, border: { display: false },
            },
          },
          plugins: {
            legend: { display: false },
            tooltip: {
              ...tooltip, itemSort: (a, b) => b.datasetIndex - a.datasetIndex,
              callbacks: {
                title: (items) => {
                  const p = cfg.points[items[0]?.dataIndex];
                  if (!p) return "";
                  const lines = [`${fmtInt(p.x)} ${cfg.offset > 0 ? "cumulative PPO steps" : "PPO steps"}${p.label === "final" ? " (final model)" : ""}`];
                  if (cfg.offset > 0) lines.push(`${fmtInt(p.run)} in this run`);
                  return lines;
                },
                label, labelColor: legendColor,
              },
            },
          },
        },
      });
    } else {
      // one recorded point: a single 100% bar (an area needs at least two points)
      const p = cfg.points[0];
      chart = new Chart(canvas, {
        type: "bar",
        data: {
          labels: [p.label === "final" ? "Final model" : `${fmtSteps(p.x)} steps`],
          datasets: cfg.series.map((s, i) => ({
            label: s.label, data: [100 * s.values[0]], backgroundColor: s.colorOf(pal), borderColor: c.panel,
            borderWidth: { right: i === cfg.series.length - 1 ? 0 : 1.5 }, borderSkipped: false,
            borderRadius: i === 0 ? { topLeft: 4, bottomLeft: 4 } : i === cfg.series.length - 1 ? { topRight: 4, bottomRight: 4 } : 0,
            barPercentage: 0.88, categoryPercentage: 0.88,
          })),
        },
        options: {
          indexAxis: "y", responsive: true, maintainAspectRatio: false,
          animation: animate && !reduce ? { duration: 600, easing: "easeOutQuart" } : false,
          scales: {
            x: { stacked: true, min: 0, max: 100, ticks: { color: c.tick, font: tickFont, stepSize: 25, callback: (v) => `${v}%` },
                 grid: { color: c.grid, drawTicks: false }, border: { display: false } },
            y: { stacked: true, ticks: { color: c.tick, font: tickFont }, grid: { display: false }, border: { color: c.axis } },
          },
          plugins: {
            legend: { display: false },
            tooltip: {
              ...tooltip, mode: "nearest", intersect: true,
              callbacks: { title: () => `${fmtInt(p.x)} ${cfg.offset > 0 ? "cumulative PPO steps" : "PPO steps"}${p.label === "final" ? " (final model)" : ""}`, label, labelColor: legendColor },
            },
          },
        },
      });
    }
    current = { chart, host, draw };
  };
  draw({ animate: true });
}

// ---- section ----------------------------------------------------------------------------------------------------------

const prefs = { suite: null, split: false };

function legendRow(series, last) {
  return el(
    "div",
    { class: "sf-tp-legend sf-au-legend" },
    series.map((s) => el(
      "span",
      { class: "sf-tp-key", title: `${s.label}: ${pct(s.values[last])} of decisions at the latest point` },
      el("i", { class: "sf-au-swatch", style: `background:${s.css}` }),
      s.label,
      el("b", { class: "sf-au-share" }, pct(s.values[last], 0))
    ))
  );
}

// ctx: {m, compareRun (undefined while loading), lineage, replays (the model's replay list), skillName(key) -> readable name}
export function buildActionUsageSection(ctx) {
  const { m, compareRun, lineage } = ctx;
  const heading = el("h3", { class: "sf-set-section-title sf-set-section-title-tight" }, "Action Usage");
  const section = el("div", { class: "sf-set-section sf-tp-section", id: "sf-model-action-usage" });
  const offset = isNum(lineage?.inherited) ? lineage.inherited : 0;
  const xTitle = offset > 0 ? "Cumulative PPO timesteps" : isNum(lineage?.inherited) ? "PPO timesteps" : "PPO timesteps (this run)";

  const showMessage = (text) => section.replaceChildren(heading, el("div", { class: "sf-tp-empty" }, text));

  if (compareRun === undefined) {
    section.replaceChildren(heading, el("div", { class: "sf-note", style: "margin-top: 8px;" }, "Loading action usage…"));
    return section;
  }

  const hist = m.hybrid ? hybridHistory(compareRun, offset) : [];
  if (hist.length) {
    renderHybrid();
  } else {
    section.replaceChildren(heading, el("div", { class: "sf-note", style: "margin-top: 8px;" }, "Counting moves in recorded games…"));
    loadReplayCounts(m, ctx.replays, offset).then(renderReplays).catch(() => showMessage("The recorded games of this model could not be loaded."));
  }
  return section;

  // -- hybrid: capability and primitive shares at every evaluation during training
  function renderHybrid() {
    const suites = [...new Set(hist.flatMap((r) => Object.keys(r.suites)))];
    const suite = prefs.suite && suites.includes(prefs.suite) ? prefs.suite : suites.includes("sto_fixed") ? "sto_fixed" : suites[0];
    const rows = hist.filter((r) => r.suites[suite]);
    const actionKeys = [...new Set(rows.flatMap((r) => Object.keys(r.suites[suite])))];
    const skillKeys = actionKeys.filter((k) => !PRIMITIVES.includes(k));
    const totals = rows.map((r) => Object.values(r.suites[suite]).reduce((a, b) => a + (isNum(b) ? b : 0), 0));
    const points = rows.map((r) => ({ x: r.x, run: r.run, label: r.label })).filter((_, i) => totals[i] > 0);
    const keep = rows.filter((_, i) => totals[i] > 0);
    const tot = totals.filter((t) => t > 0);
    const countOf = (r, k) => (isNum(r.suites[suite][k]) ? r.suites[suite][k] : 0);
    const mk = (label, keys, colorOf, css) => {
      const counts = keep.map((r) => keys.reduce((a, k) => a + countOf(r, k), 0));
      return { label, counts, values: counts.map((c, i) => c / tot[i]), colorOf, css };
    };
    const series = [];
    if (prefs.split) {
      PRIMITIVES.forEach((k, i) => series.push(mk(PRIM_LABEL[k], [k], (p) => p.primShade[i], `var(--sf-act-shade-${i + 1})`)));
    } else {
      series.push(mk("Primitive moves", PRIMITIVES, (p) => p.primGroup, "var(--sf-act-primitive)"));
    }
    skillKeys.forEach((k, i) => series.push(mk(ctx.skillName(k), [k], (p) => p.caps[i % p.caps.length], `var(--sf-act-cap-${(i % 6) + 1})`)));

    if (!points.length) return showMessage("No decisions were recorded in this model's evaluations.");

    const suiteSel = el("select", { class: "sf-select sf-tp-select", "aria-label": "Evaluation suite" },
      suites.map((s) => el("option", { value: s }, suiteLabel(s))));
    suiteSel.value = suite;
    suiteSel.addEventListener("change", () => { prefs.suite = suiteSel.value; renderHybrid(); });
    const splitBtn = el("button", { type: "button", class: "sf-tp-toggle" + (prefs.split ? " active" : ""), "aria-pressed": String(prefs.split),
                                    title: "Show the five primitive moves separately instead of as one band" },
      el("span", { class: "sf-tp-toggle-dot", "aria-hidden": "true" }), "Split primitive moves");
    splitBtn.addEventListener("click", () => { prefs.split = !prefs.split; renderHybrid(); });

    const last = points.length - 1;
    const plot = el("div", { class: "sf-tp-plot" + (points.length < 2 ? " sf-au-bar" : "") });
    const notes = [
      `${points.length} recorded evaluation${points.length === 1 ? "" : "s"}. Shares are of the policy's decisions: a capability counts once each time it is chosen, however many game steps it then runs.`,
    ];
    if (offset > 0) notes.push(`Continued training: the first ${fmtInt(offset)} PPO steps were inherited, so this run's points start after them.`);
    if (points.length === 1) notes.push("Only the final evaluation recorded action usage, so there is no trend to draw.");
    section.replaceChildren(
      el("div", { class: "sf-tp-head" }, heading, el("div", { class: "sf-tp-controls" },
        el("label", { class: "sf-tp-field" }, el("span", {}, "Suite"), suiteSel), splitBtn)),
      el("div", { class: "sf-rew-sub sf-tp-help" }, `Hybrid PPO · ${suiteLabel(suite)}. Share of decisions given to each capability and to primitive moves, at each periodic evaluation during training.`),
      plot,
      legendRow(series, last),
      el("div", { class: "sf-tp-notes" }, notes.map((t) => el("p", {}, t)))
    );
    queueMicrotask(() => drawUsage(plot, {
      points, series, offset, xTitle, unit: "decisions",
      ariaLabel: `Stacked share of decisions per action over ${xTitle.toLowerCase()}, ${points.length} evaluations, ${suiteLabel(suite)}.`,
    }).catch((e) => console.error("Action usage chart:", e)));
  }

  // -- standard (or a hybrid without recorded evaluations): primitive moves counted in the recorded replay games
  function renderReplays({ groups }) {
    if (!groups.length) {
      return showMessage(m.hybrid
        ? "No action usage was recorded for this model: it has no evaluation telemetry or recorded games in this workspace."
        : "Standard PPO runs don't log per-move counts during evaluation, and this model has no recorded games to count moves from.");
    }
    const suites = [...new Set(groups.map((g) => g.suite).filter(Boolean))];
    const suite = prefs.suite && suites.includes(prefs.suite) ? prefs.suite : suites.includes("sto_fixed") ? "sto_fixed" : suites[0];
    const rows = groups.filter((g) => g.suite === suite);
    const tot = rows.map((g) => PRIMITIVES.reduce((a, k) => a + g.counts[k], 0));
    const keep = rows.filter((_, i) => tot[i] > 0);
    const t2 = tot.filter((t) => t > 0);
    if (!keep.length) return showMessage("The recorded games of this model hold no primitive moves to count.");
    const points = keep.map((g) => ({ x: g.x, run: g.run, label: g.label }));
    const series = PRIMITIVES.map((k) => {
      const counts = keep.map((g) => g.counts[k]);
      return { label: PRIM_LABEL[k], counts, values: counts.map((c, i) => c / t2[i]), colorOf: (p) => p.prim[k], css: `var(--sf-act-${k})` };
    });
    const games = keep.reduce((a, g) => a + g.games, 0);
    const last = points.length - 1;
    const ranked = series.map((s) => [s.label, s.values[last]]).sort((a, b) => b[1] - a[1]);

    const suiteSel = suites.length > 1
      ? el("select", { class: "sf-select sf-tp-select", "aria-label": "Evaluation suite" }, suites.map((s) => el("option", { value: s }, suiteLabel(s))))
      : null;
    if (suiteSel) {
      suiteSel.value = suite;
      suiteSel.addEventListener("change", () => { prefs.suite = suiteSel.value; renderReplays({ groups }); });
    }
    const plot = el("div", { class: "sf-tp-plot" + (points.length < 2 ? " sf-au-bar" : "") });
    const notes = [
      `Counted from ${games} recorded game${games === 1 ? "" : "s"} (${fmtInt(t2.reduce((a, b) => a + b, 0))} moves)${points.length > 1 ? ` at ${points.length} checkpoints` : ""}. Standard PPO runs don't log per-move counts during evaluation, so these are the model's recorded replays, not all of its test games.`,
      `Most used: ${ranked.slice(0, 3).map(([l, v]) => `${l} ${pct(v, 0)}`).join(", ")}.`,
    ];
    section.replaceChildren(
      el("div", { class: "sf-tp-head" }, heading, suiteSel ? el("div", { class: "sf-tp-controls" }, el("label", { class: "sf-tp-field" }, el("span", {}, "Suite"), suiteSel)) : null),
      el("div", { class: "sf-rew-sub sf-tp-help" }, `${m.hybrid ? "Hybrid" : "Standard"} PPO · ${suiteLabel(suite)}. Which of the five primitive moves the model chose, as a share of all its moves.`),
      plot,
      legendRow(series, last),
      el("div", { class: "sf-tp-notes" }, notes.map((t) => el("p", {}, t)))
    );
    queueMicrotask(() => drawUsage(plot, {
      points, series, offset, xTitle, unit: "moves",
      ariaLabel: `Share of primitive moves in recorded games: ${ranked.map(([l, v]) => `${l} ${pct(v, 0)}`).join(", ")}.`,
    }).catch((e) => console.error("Action usage chart:", e)));
  }
}
