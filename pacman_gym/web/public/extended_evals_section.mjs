// Extended Evaluations section for the public Models page (Overview and Training charts tabs).
// Displays evaluation-only extended episode step limit results strictly separated from standardized
// 10,000-step training curves, final evaluations, and model rankings.
// Pure over existing /api/library and /api/compare metadata; works in both local and public-only deployments.

import { el } from "./ui.mjs";
import { fmtInt, loadChartJs, metricColor, rgba, themeColors } from "./training_chart.mjs";
import { replayWatchHref } from "./replay_catalogue.mjs";

const SUITE_LABELS = {
  det_fixed: "Deterministic, fixed start",
  sto_fixed: "Stochastic, fixed start",
  det_noop30: "Deterministic, random start delay",
};
const suiteLabel = (id) => SUITE_LABELS[id] || id;
const isNum = (v) => typeof v === "number" && Number.isFinite(v);

function fmtStepsCompact(n) {
  if (!isNum(n)) return "—";
  if (n >= 1e6) return `${(n / 1e6).toFixed(n % 1e6 === 0 ? 0 : 1).replace(/\.0$/, "")}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(n % 1e3 === 0 ? 0 : 1).replace(/\.0$/, "")}k`;
  return String(Math.round(n));
}

function basenameOf(path) {
  if (!path || typeof path !== "string") return null;
  const parts = path.replace(/\\/g, "/").split("/");
  return parts[parts.length - 1] || null;
}

// Extract extended evaluation records (effective max_episode_steps != configured_max_episode_steps)
// from a model's standalone_evaluations without mixing standardized 10k evaluations.
export function extractExtendedEvaluations(model, detail = null, compareRun = null) {
  const raw = detail?.standalone_evaluations
    ?? model?.standalone_evaluations
    ?? compareRun?.standalone_evaluations
    ?? [];
  if (!Array.isArray(raw) || !raw.length) return [];
  const cfgDefault = isNum(model?.max_episode_steps) ? model.max_episode_steps
    : isNum(detail?.config?.env?.max_episode_steps) ? detail.config.env.max_episode_steps
    : null;
  return raw.filter((ev) => {
    if (!ev || typeof ev !== "object" || !ev.suites || typeof ev.suites !== "object") return false;
    const eff = isNum(ev.max_episode_steps) ? ev.max_episode_steps
      : isNum(ev.eval_protocol?.max_episode_steps) ? ev.eval_protocol.max_episode_steps : null;
    const base = isNum(ev.configured_max_episode_steps) ? ev.configured_max_episode_steps : cfgDefault;
    const isExt = Boolean(ev.extended_evaluation) || (eff !== null && base !== null && eff !== base);
    return isExt && eff !== null && Object.keys(ev.suites).length > 0;
  });
}

// Group extended evaluations by suite, sorted ascending by effective episode step limit.
export function extendedRowsBySuite(extendedEvals, replays = []) {
  const bySuite = new Map();
  for (const ev of extendedEvals || []) {
    const eff = ev.max_episode_steps ?? ev.eval_protocol?.max_episode_steps;
    if (!isNum(eff)) continue;
    for (const [sname, sm] of Object.entries(ev.suites || {})) {
      if (!sm || typeof sm !== "object") continue;
      const eps = isNum(sm.episodes) ? sm.episodes : null;
      const trunc = isNum(sm.truncated_episodes)
        ? sm.truncated_episodes
        : (eps !== null && isNum(sm.truncated_rate) ? Math.round(sm.truncated_rate * eps) : null);
      const nat = isNum(sm.natural_end_episodes)
        ? sm.natural_end_episodes
        : (eps !== null && trunc !== null ? eps - trunc : null);
      const replay = matchExtendedReplay(ev, sname, eff, replays);
      const row = {
        evaluationId: ev.evaluation_id || ev.file || "",
        file: ev.file || "",
        label: ev.label || "final",
        created: ev.created || "",
        evalHash: ev.eval_hash || null,
        maxEpisodeSteps: eff,
        configuredMaxEpisodeSteps: ev.configured_max_episode_steps ?? null,
        partial: Boolean(ev.partial_evaluation),
        selectedSuites: Array.isArray(ev.selected_suites) ? ev.selected_suites : Object.keys(ev.suites || {}),
        configuredSuites: Array.isArray(ev.configured_suites) ? ev.configured_suites : null,
        suite: sname,
        episodes: eps,
        scoreMean: isNum(sm.score?.mean) ? sm.score.mean : null,
        scoreMax: isNum(sm.score?.max) ? sm.score.max : null,
        scoreStd: isNum(sm.score?.std) ? sm.score.std : null,
        levelsMean: isNum(sm.levels_cleared?.mean) ? sm.levels_cleared.mean : null,
        deathsMean: isNum(sm.deaths?.mean) ? sm.deaths.mean : null,
        naturalEpisodes: nat,
        truncatedEpisodes: trunc,
        replay,
        replayHref: replay ? replayWatchHref(replay) : null,
      };
      if (!bySuite.has(sname)) bySuite.set(sname, []);
      bySuite.get(sname).push(row);
    }
  }
  for (const [sname, rows] of bySuite.entries()) {
    rows.sort((a, b) => a.maxEpisodeSteps - b.maxEpisodeSteps || String(b.created).localeCompare(String(a.created)));
    bySuite.set(sname, rows);
  }
  return bySuite;
}

// Match an extended evaluation suite row to a verified catalogue replay for the same model and protocol.
export function matchExtendedReplay(ev, suiteName, maxSteps, replays = []) {
  if (!Array.isArray(replays) || !replays.length) return null;
  const recordedPath = ev?.recorded_replays && typeof ev.recorded_replays === "object" ? ev.recorded_replays[suiteName] : null;
  const recordedBase = basenameOf(recordedPath);
  if (recordedBase) {
    const byFile = replays.find((r) => r && r.file === recordedBase);
    if (byFile) return byFile;
  }
  const evHash = ev?.eval_hash || null;
  const ck = ev?.label ?? "final";
  const matches = replays.filter((r) => {
    if (!r || r.suite !== suiteName) return false;
    const rSteps = r.max_episode_steps ?? r.engine?.max_episode_steps ?? null;
    if (rSteps !== null && Number(rSteps) !== Number(maxSteps)) return false;
    if (evHash && r.eval_hash && r.eval_hash !== evHash) return false;
    if (r.checkpoint != null && String(r.checkpoint) !== String(ck)) return false;
    return true;
  });
  if (!matches.length) return null;
  return matches.sort((a, b) => (b.outcome?.score ?? -Infinity) - (a.outcome?.score ?? -Infinity))[0];
}

// Default suite: pick the suite with the most distinct extended episode step limits (tie-break: det_fixed, det_noop30, sto_fixed).
export function defaultExtendedSuite(bySuite) {
  const suites = [...bySuite.keys()];
  if (!suites.length) return null;
  const pref = { det_fixed: 0, det_noop30: 1, sto_fixed: 2 };
  const distinctLimits = (s) => new Set((bySuite.get(s) || []).map((r) => r.maxEpisodeSteps)).size;
  return suites.sort((a, b) => distinctLimits(b) - distinctLimits(a) || (pref[a] ?? 9) - (pref[b] ?? 9) || a.localeCompare(b))[0];
}

// Aggregate one chart point per distinct episode step limit for the selected suite (newest record if repeated at same limit).
// Optionally prepends the model's standardized baseline point (isStandard: true) when compatible with the selected suite.
export function progressionPoints(rows, standardPoint = null) {
  const byLimit = new Map();
  for (const r of rows || []) {
    const prev = byLimit.get(r.maxEpisodeSteps);
    if (!prev || String(r.created) > String(prev.created)) {
      byLimit.set(r.maxEpisodeSteps, { ...r, isStandard: false });
    }
  }
  if (standardPoint && isNum(standardPoint.maxEpisodeSteps) && isNum(standardPoint.scoreMean) && !byLimit.has(standardPoint.maxEpisodeSteps)) {
    byLimit.set(standardPoint.maxEpisodeSteps, { ...standardPoint, isStandard: true });
  }
  return [...byLimit.values()].sort((a, b) => a.maxEpisodeSteps - b.maxEpisodeSteps);
}

// Extract the model's compatible standardized (e.g. 10,000-step) final_eval point for `suiteName` to anchor the chart.
// Returns null if unavailable or if the extended rows were recorded against a different configured step limit.
export function standardBaselinePoint({ model, detail = null, compareRun = null, suiteName, extendedRows = [] }) {
  const cfgSteps = isNum(model?.max_episode_steps) ? model.max_episode_steps
    : isNum(detail?.config?.env?.max_episode_steps) ? detail.config.env.max_episode_steps
    : null;
  if (cfgSteps === null) return null;
  // Protocol compatibility: extended rows must originate from the same configured episode limit
  if (extendedRows.some((r) => isNum(r.configuredMaxEpisodeSteps) && r.configuredMaxEpisodeSteps !== cfgSteps)) {
    return null;
  }
  const fe = compareRun?.summary?.final_eval?.[suiteName] ?? detail?.summary?.final_eval?.[suiteName] ?? null;
  if (!fe || !isNum(fe.score?.mean)) return null;
  const eps = isNum(fe.episodes) ? fe.episodes : null;
  const trunc = isNum(fe.truncated_episodes)
    ? fe.truncated_episodes
    : (eps !== null && isNum(fe.truncated_rate) ? Math.round(fe.truncated_rate * eps) : null);
  const nat = isNum(fe.natural_end_episodes)
    ? fe.natural_end_episodes
    : (eps !== null && trunc !== null ? eps - trunc : null);
  return {
    suite: suiteName,
    maxEpisodeSteps: cfgSteps,
    episodes: eps,
    scoreMean: fe.score.mean,
    scoreMax: isNum(fe.score?.max) ? fe.score.max : fe.score.mean,
    levelsMean: isNum(fe.levels_cleared?.mean) ? fe.levels_cleared.mean : null,
    deathsMean: isNum(fe.deaths?.mean) ? fe.deaths.mean : null,
    naturalEpisodes: nat,
    truncatedEpisodes: trunc,
    isStandard: true,
  };
}

let activeChart = null;
if (typeof document !== "undefined") {
  document.addEventListener("sf:theme", () => {
    if (activeChart && activeChart.host.isConnected) activeChart.draw({ animate: false });
  });
}

async function drawProgressionChart(host, rows, suiteName, standardPoint = null, legendHost = null) {
  const pts = progressionPoints(rows, standardPoint).filter((p) => p.scoreMean !== null);
  if (!pts.length) {
    host.replaceChildren();
    return;
  }
  const Chart = await loadChartJs();
  if (!host.isConnected) return;
  if (!Chart) {
    host.replaceChildren(el("div", { class: "sf-note" }, "Chart unavailable (Chart.js not loaded)."));
    return;
  }
  const draw = ({ animate }) => {
    if (activeChart?.chart) activeChart.chart.destroy();
    const c = themeColors();
    const tickFont = { family: c.font, size: 11 };
    const canvas = el("canvas", { role: "img", "aria-label": `Extended evaluation score across episode step limits for ${suiteLabel(suiteName)}` });
    host.replaceChildren(canvas);
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    const lineCol = metricColor("score", c.line);
    if (legendHost) legendHost.style.setProperty("--sf-series-color", lineCol);
    const hasDistinctMax = pts.some((p) => p.scoreMax !== null && p.scoreMean !== null && Math.round(p.scoreMax) !== Math.round(p.scoreMean));
    const maxX = Math.max(...pts.map((p) => p.maxEpisodeSteps));

    const datasets = [{
      label: "Mean score",
      data: pts.map((p) => ({ x: p.maxEpisodeSteps, y: p.scoreMean })),
      borderColor: lineCol,
      backgroundColor: rgba(lineCol, 0.14),
      borderWidth: 2,
      fill: true,
      tension: 0.15,
      pointRadius: pts.map((p) => (p.isStandard ? 5.5 : 4)),
      pointHoverRadius: pts.map((p) => (p.isStandard ? 7.5 : 6)),
      pointBackgroundColor: pts.map((p) => (p.isStandard ? c.panel : lineCol)),
      pointBorderColor: lineCol,
      pointBorderWidth: pts.map((p) => (p.isStandard ? 2.5 : 1.5)),
    }];
    if (hasDistinctMax) {
      datasets.push({
        label: "Max score",
        data: pts.map((p) => ({ x: p.maxEpisodeSteps, y: p.scoreMax })),
        borderColor: c.tick,
        backgroundColor: "transparent",
        borderWidth: 1.5,
        borderDash: [4, 4],
        fill: false,
        tension: 0.15,
        pointRadius: pts.map((p) => (p.isStandard ? 4.5 : 3)),
        pointHoverRadius: 5.5,
        pointBackgroundColor: pts.map((p) => (p.isStandard ? c.panel : c.tick)),
        pointBorderColor: c.tick,
        pointBorderWidth: pts.map((p) => (p.isStandard ? 2 : 1.5)),
      });
    }

    const chart = new Chart(canvas, {
      type: "line",
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: animate && !reduce ? { duration: 500, easing: "easeOutQuart" } : false,
        scales: {
          x: {
            type: "linear",
            min: 0,
            suggestedMax: Math.ceil(maxX * 1.05),
            ticks: {
              color: c.tick,
              font: tickFont,
              callback: (v) => (v === 0 ? "0" : fmtStepsCompact(Number(v))),
            },
            grid: { display: false },
            border: { color: c.axis },
            title: { display: true, text: "Evaluation episode step limit (not training steps)", color: c.tick, font: tickFont },
          },
          y: {
            beginAtZero: true,
            ticks: { color: c.tick, font: tickFont, callback: (v) => fmtInt(v) },
            grid: { color: c.grid, drawTicks: false },
            border: { display: false },
            title: { display: true, text: "Game score", color: c.tick, font: tickFont },
          },
        },
        plugins: {
          legend: { display: hasDistinctMax, labels: { color: c.tick, font: tickFont, boxWidth: 12, padding: 10 } },
          tooltip: {
            backgroundColor: c.panel,
            borderColor: c.panelBorder,
            borderWidth: 1,
            padding: 10,
            cornerRadius: 6,
            titleColor: c.ink,
            bodyColor: c.ink,
            titleFont: { ...tickFont, weight: "600" },
            bodyFont: tickFont,
            callbacks: {
              title: (items) => {
                const p = pts[items[0].dataIndex];
                const tag = p.isStandard ? " (standard)" : " (extended)";
                return `${fmtInt(p.maxEpisodeSteps)} max episode steps${tag} · ${suiteLabel(p.suite)}`;
              },
              afterBody: (items) => {
                const p = pts[items[0].dataIndex];
                const extra = [];
                if (p.levelsMean !== null) extra.push(`Mean levels cleared: ${p.levelsMean.toFixed(2)}`);
                if (p.deathsMean !== null) extra.push(`Mean deaths: ${p.deathsMean.toFixed(2)}`);
                if (p.naturalEpisodes !== null && p.truncatedEpisodes !== null) {
                  extra.push(`Endings: ${p.naturalEpisodes} natural / ${p.truncatedEpisodes} truncated`);
                }
                return extra;
              },
            },
          },
        },
      },
    });
    activeChart = { host, chart, draw };
  };
  draw({ animate: true });
}

const PARTIAL_BADGE_TOOLTIP = "Only selected evaluation suites were run. All selected suites completed successfully.";

export function partialSuiteBadgeText(row, configuredFallback = null) {
  if (!row?.partial) return null;
  const selCount = Array.isArray(row.selectedSuites) ? row.selectedSuites.length : 0;
  const cfgList = Array.isArray(row.configuredSuites) && row.configuredSuites.length
    ? row.configuredSuites
    : (Array.isArray(configuredFallback) && configuredFallback.length ? configuredFallback : null);
  if (selCount > 0 && cfgList && selCount < cfgList.length) {
    return `${selCount} of ${cfgList.length} suites`;
  }
  return selCount > 0 ? `${selCount} ${selCount === 1 ? "suite" : "suites"}` : null;
}

// Build the Extended Evaluations section (returns null when the model has no extended evaluations).
export function buildExtendedEvaluationsSection({ model, detail = null, compareRun = null, replays = [], selectedSuite = null, onSuiteChange = null }) {
  const extended = extractExtendedEvaluations(model, detail, compareRun);
  if (!extended.length) return null;

  const bySuite = extendedRowsBySuite(extended, replays);
  const suiteNames = [...bySuite.keys()];
  if (!suiteNames.length) return null;

  let activeSuite = selectedSuite && bySuite.has(selectedSuite) ? selectedSuite : defaultExtendedSuite(bySuite);
  const cfgSteps = model?.max_episode_steps ?? detail?.config?.env?.max_episode_steps ?? 10000;

  const suiteSelect = el(
    "select",
    { class: "sf-select sf-tp-select", "aria-label": "Extended evaluation suite", id: "sf-ext-eval-suite" },
    suiteNames.map((sname) => {
      const limCount = new Set((bySuite.get(sname) || []).map((r) => r.maxEpisodeSteps)).size;
      return el("option", { value: sname, selected: sname === activeSuite },
        `${suiteLabel(sname)} (${limCount} ${limCount === 1 ? "limit" : "limits"})`);
    })
  );

  const head = el(
    "div",
    { class: "sf-tp-head sf-ext-head" },
    el("h3", { class: "sf-set-section-title sf-set-section-title-tight" }, "Extended Evaluations"),
    el("label", { class: "sf-tp-field" }, el("span", {}, "Suite"), suiteSelect)
  );

  const note = el(
    "div",
    { class: "sf-note sf-ext-note" },
    "Extended evaluations measure the same trained model over longer episodes without additional training."
  );

  const tableHost = el("div", { class: "sf-table-wrap" });
  const chartHost = el("div", { class: "sf-ext-chart-wrap", id: "sf-ext-eval-chart" });
  const chartLegend = el("div", { class: "sf-tp-legend", id: "sf-ext-eval-legend" });

  const renderSuite = (sname) => {
    const rows = bySuite.get(sname) || [];
    const stdPoint = standardBaselinePoint({ model, detail, compareRun, suiteName: sname, extendedRows: rows });
    const tbodyRows = rows.map((r) => {
      const badgeText = partialSuiteBadgeText(r, model?.suites);
      const limitCell = el(
        "td",
        { class: "mono" },
        `${fmtInt(r.maxEpisodeSteps)} steps`,
        badgeText ? el("span", { class: "sf-ext-badge", title: PARTIAL_BADGE_TOOLTIP }, badgeText) : null
      );
      const endingsText = r.naturalEpisodes !== null && r.truncatedEpisodes !== null
        ? `${fmtInt(r.naturalEpisodes)} natural / ${fmtInt(r.truncatedEpisodes)} truncated`
        : "—";
      const replayCell = r.replayHref
        ? el("td", {}, el("a", { class: "sf-card-link", href: r.replayHref }, "Watch →"))
        : el("td", { class: "mono" }, "—");
      return el(
        "tr",
        {},
        limitCell,
        el("td", { class: "mono" }, r.scoreMean !== null ? fmtInt(Math.round(r.scoreMean)) : "—"),
        el("td", { class: "mono" }, r.scoreMax !== null ? fmtInt(Math.round(r.scoreMax)) : "—"),
        el("td", { class: "mono" }, r.levelsMean !== null ? r.levelsMean.toFixed(2) : "—"),
        el("td", { class: "mono" }, r.deathsMean !== null ? r.deathsMean.toFixed(2) : "—"),
        el("td", { class: "mono" }, endingsText),
        replayCell
      );
    });

    tableHost.replaceChildren(
      el(
        "table",
        { class: "sf-table sf-ext-table" },
        el(
          "thead",
          {},
          el(
            "tr",
            {},
            el("th", {}, "Episode Limit"),
            el("th", {}, "Mean Score"),
            el("th", {}, "Max Score"),
            el("th", {}, "Mean Levels"),
            el("th", {}, "Deaths"),
            el("th", {}, "Endings"),
            el("th", {}, "Replay")
          )
        ),
        el("tbody", {}, tbodyRows)
      )
    );
    drawProgressionChart(chartHost, rows, sname, stdPoint, chartLegend);
    if (stdPoint) {
      chartLegend.style.setProperty("--sf-series-color", metricColor("score", themeColors().line));
      chartLegend.replaceChildren(
        el("span", { class: "sf-tp-key" }, el("span", { class: "sf-tp-ring" }), `Standard (${fmtInt(stdPoint.maxEpisodeSteps)} steps)`),
        el("span", { class: "sf-tp-key" }, el("span", { class: "sf-tp-swatch strong" }), "Extended evaluations")
      );
      chartLegend.hidden = false;
    } else {
      chartLegend.replaceChildren();
      chartLegend.hidden = true;
    }
  };

  suiteSelect.addEventListener("change", () => {
    activeSuite = suiteSelect.value;
    if (onSuiteChange) onSuiteChange(activeSuite);
    renderSuite(activeSuite);
  });

  renderSuite(activeSuite);

  return el(
    "div",
    { class: "sf-set-section", id: "sf-model-extended-evals" },
    head,
    note,
    tableHost,
    chartHost,
    chartLegend
  );
}
