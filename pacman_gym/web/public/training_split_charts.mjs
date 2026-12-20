// Training charts of the public Models page's Training charts tab: Training Progress (PPO's own rollout statistics) and Evaluation
// Performance (the periodic evaluations), drawn with the same Chart.js setup, palette and theme handling as training_chart.mjs.
// Training Progress: /api/library/<id> progress_series, every logged PPO update (progress.csv, unthinned), so its rolling average comes
//   from the full recorded series.
// Evaluation Performance: /api/compare episodes.eval_stats, each evaluation's per-suite summary exactly as evals.jsonl recorded it (game
//   count, mean, population standard deviation, best game, games that cleared level 1). The shaded band is mean ± 1 SD of that
//   evaluation's own test games; it is never derived from differences between checkpoints, and is left out for single-game suites.
//   Models without evals.jsonl fall back to eval_history.csv means, without bands.
// Both share the x axis rule of training_chart.mjs: a continued run's steps are offset by its verified inherited PPO steps; behaviour
// cloning samples are never added. Nothing is interpolated or filled in.

import { el } from "./ui.mjs";
import { fadeFill, fmtInt, fmtNum, fmtPct, fmtSteps, fmtTick, inheritedRegion, loadChartJs, metricColor, metricToken, rgba, themeColors } from "./training_chart.mjs";

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const plural = (n, w) => `${fmtInt(n)} ${w}${n === 1 ? "" : "s"}`;

// Ryan's order for the suite dropdown
const SUITES = [
  ["det_fixed", "Deterministic · Fixed start"],
  ["det_noop30", "Deterministic · Variable start"],
  ["sto_fixed", "Stochastic · Fixed start"],
];
const suiteLabel = (id) => (SUITES.find(([k]) => k === id) || [id, id])[1];

// trailing mean over the last w recorded values; null until a full window exists
function rollingMean(points, w) {
  let sum = 0;
  return points.map((p, i) => {
    sum += p.y;
    if (i >= w) sum -= points[i - w].y;
    return { ...p, y: i >= w - 1 ? sum / w : null };
  });
}

// each chart keeps its own Chart.js instance and redraws it when the theme changes
function chartSlot() {
  const slot = { current: null };
  document.addEventListener("sf:theme", () => {
    if (slot.current && slot.current.host.isConnected) slot.current.draw({ animate: false });
  });
  return slot;
}
const trainingSlot = chartSlot();
const evalSlot = chartSlot();

const xAxisTitle = (offset, known) => (offset > 0 ? "Cumulative PPO timesteps" : known ? "PPO timesteps" : "PPO timesteps (this run)");

function lineageNotes(lin) {
  const n = [];
  if (lin.offset > 0) {
    n.push(`Continued training: the first ${fmtInt(lin.offset)} PPO steps were inherited${lin.parent ? ` from ${lin.parent}` : ""}, so this run's points start there (the parent's own curve is not drawn).`);
  } else if (!lin.known) {
    n.push("Inherited PPO steps could not be verified for this model, so the axis counts this run's own PPO steps only.");
  }
  if (lin.hasBc) n.push(`Behaviour cloning in this model's lineage${lin.bcSamples ? ` (${fmtInt(lin.bcSamples)} supervised samples)` : ""} is not counted in PPO timesteps.`);
  return n;
}

function lineageInfo(lineage) {
  const inherited = isNum(lineage?.inherited) ? lineage.inherited : null;
  return {
    offset: inherited ?? 0, known: inherited !== null,
    runSteps: isNum(lineage?.current) ? lineage.current : null,
    bcSamples: isNum(lineage?.bcSamples) ? lineage.bcSamples : null,
    hasBc: Boolean(lineage?.pipeline) || isNum(lineage?.bcSamples) || Boolean(lineage?.bcUnknown),
    parent: lineage?.parent?.name || lineage?.parent?.label || null,
  };
}

function toggle(label, title) {
  return el("button", { type: "button", class: "sf-tp-toggle", "aria-pressed": "false", title },
    el("span", { class: "sf-tp-toggle-dot", "aria-hidden": "true" }), label);
}
function setToggle(btn, on, enabled, title) {
  btn.disabled = !enabled;
  btn.setAttribute("aria-pressed", String(on));
  btn.classList.toggle("active", on);
  btn.title = title;
}

function tooltipStyle(c, tickFont) {
  return {
    backgroundColor: c.panel, borderColor: c.panelBorder, borderWidth: 1, padding: 10, cornerRadius: 6,
    titleColor: c.ink, bodyColor: c.ink, titleFont: { ...tickFont, weight: "600" }, bodyFont: tickFont, boxWidth: 8, boxHeight: 8,
  };
}

function stepsTitle(r, offset) {
  const lines = [`${fmtInt(r.x)} ${offset > 0 ? "cumulative PPO timesteps" : "PPO timesteps"}`];
  if (offset > 0) lines.push(`${fmtInt(r.run)} in this run`);
  return lines;
}

function xScale(c, tickFont, xs, cfg) {
  const xMax = Math.max(cfg.xEnd ?? 0, ...xs);
  const xMin = cfg.offset > 0 || xs.length < 2 ? 0 : Math.min(...xs);
  return {
    type: "linear", min: xMin, max: xMax > xMin ? xMax : undefined,
    title: { display: true, text: cfg.xTitle, color: c.tick, font: tickFont },
    ticks: { color: c.tick, font: tickFont, maxTicksLimit: 8, callback: (v) => fmtSteps(v) },
    grid: { display: false }, border: { color: c.axis },
  };
}

const inheritedOpts = (c, offset) => (offset > 0
  ? { until: offset, fill: c.inherited, edge: c.inheritedEdge, text: c.tick, font: c.font, label: "Inherited" }
  : false);

async function withChart(host, slot, build) {
  const Chart = await loadChartJs();
  if (!host.isConnected) return;
  if (!Chart) {
    host.replaceChildren(el("div", { class: "sf-tp-empty" }, "Charts need Chart.js: run python bootstrap.py (it downloads it), then reload this page."));
    return;
  }
  const draw = ({ animate }) => {
    if (slot.current?.chart) slot.current.chart.destroy();
    const c = themeColors();
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    const canvas = el("canvas", { role: "img" });
    host.replaceChildren(canvas);
    const chart = new Chart(canvas, build(c, animate && !reduce, canvas));
    slot.current = { chart, host, draw };
  };
  draw({ animate: true });
}

// ==== Training Progress ==================================================================================================

const TRAINING_METRICS = [
  { key: "ep_rew_mean", label: "Episode reward", axis: "Episode reward (shaped)", format: fmtNum(1),
    help: "The shaped training reward PPO optimises (pellets, level clears and the run's bonuses and penalties), averaged over its last 100 training episodes and logged after every PPO update. This is not the game score: see Evaluation Performance for game scores." },
  { key: "ep_len_mean", label: "Episode length", axis: "Episode length (agent steps)", format: fmtInt, min: 0,
    help: "Mean length, in agent steps, of the last 100 training episodes, logged after every PPO update." },
];

const tpPrefs = { metric: "ep_rew_mean", rolling: false };
const trainingWindow = (n) => Math.max(3, Math.min(50, Math.round(n / 20)));

// detail: undefined while /api/library/<id> loads, null when it failed
export function buildTrainingProgressSection(detail, lineage) {
  const heading = el("h3", { class: "sf-set-section-title sf-set-section-title-tight" }, "Training Progress");
  const section = (...kids) => el("div", { class: "sf-set-section sf-tp-section", id: "sf-model-training-progress" }, ...kids);
  if (detail === undefined) return section(heading, el("div", { class: "sf-note", style: "margin-top: 8px;" }, "Loading training history…"));

  const lin = lineageInfo(lineage);
  const series = detail?.progress_series;
  const ts = Array.isArray(series?.timesteps) ? series.timesteps : [];
  const metrics = TRAINING_METRICS.map((def) => {
    const ys = Array.isArray(series?.[def.key]) ? series[def.key] : [];
    const points = ts.map((t, i) => ({ x: lin.offset + t, run: t, y: ys[i] })).filter((p) => isNum(p.run) && isNum(p.y)).sort((a, b) => a.x - b.x);
    return { def, points };
  }).filter((m) => m.points.length);
  if (!metrics.length) {
    return section(heading, el("div", { class: "sf-tp-empty" }, detail
      ? "No PPO training log (progress.csv) was recorded for this model in this workspace."
      : "The training history of this model could not be loaded."));
  }

  const metricSel = el("select", { class: "sf-select sf-tp-select", "aria-label": "Training metric" },
    metrics.map((m) => el("option", { value: m.def.key }, m.def.label)));
  const rollBtn = toggle("Rolling average", "");
  const plot = el("div", { class: "sf-tp-plot" });
  const legend = el("div", { class: "sf-tp-legend" });
  const help = el("div", { class: "sf-rew-sub sf-tp-help" });
  const notes = el("div", { class: "sf-tp-notes" });

  const render = () => {
    const metric = metrics.find((m) => m.def.key === tpPrefs.metric) || metrics[0];
    metricSel.value = metric.def.key;
    const { def, points } = metric;
    out.style.setProperty("--sf-series-color", `var(${metricToken(def.key)})`);
    const win = trainingWindow(points.length);
    const canRoll = points.length >= win + 2;
    const rolling = tpPrefs.rolling && canRoll;
    setToggle(rollBtn, rolling, canRoll, canRoll
      ? `Overlay a trailing mean of the last ${win} logged PPO updates, computed from the full log; the recorded line stays visible`
      : "Too few logged PPO updates for a rolling average");
    help.replaceChildren(`Training rollouts. ${def.help}`);
    legend.replaceChildren(...[
      el("span", { class: "sf-tp-key" }, el("i", { class: "sf-tp-swatch" + (rolling ? " faded" : "") }), "Recorded"),
      rolling ? el("span", { class: "sf-tp-key" }, el("i", { class: "sf-tp-swatch strong" }), `Rolling average (last ${win} updates)`) : null,
      lin.offset > 0 ? el("span", { class: "sf-tp-key" }, el("i", { class: "sf-tp-swatch inherited" }), "Inherited PPO steps") : null,
    ].filter(Boolean));
    const n = [`${plural(points.length, "logged PPO update")}, all drawn at their recorded timesteps.`, ...lineageNotes(lin)];
    if (lin.runSteps && points[0].run > 0.1 * lin.runSteps) n.push(`PPO logs this value only once training episodes finish: the first one in this run is at ${fmtInt(points[0].run)} steps.`);
    if (points.length === 1) n.push("Only one update was logged, so there is no curve to draw.");
    notes.replaceChildren(...n.map((t) => el("p", {}, t)));

    const xTitle = xAxisTitle(lin.offset, lin.known);
    const roll = rolling ? rollingMean(points, win) : null;
    const sparse = points.length <= 60;
    withChart(plot, trainingSlot, (c, animate, canvas) => {
      canvas.setAttribute("aria-label", `${def.label} over ${xTitle.toLowerCase()}: ${points.length} logged PPO updates.`);
      const line = metricColor(def.key, c.line);
      const tickFont = { family: c.font, size: 11 };
      const datasets = [{
        label: def.label, data: points, parsing: false, borderColor: rolling ? rgba(line, 0.38) : line,
        borderWidth: rolling ? 1.25 : 2, tension: 0, spanGaps: false, fill: "start", clip: 8,
        backgroundColor: fadeFill(line, rolling ? c.fillAlpha * 0.55 : c.fillAlpha),
        pointRadius: sparse ? 2.75 : 0, pointHoverRadius: 4.5, pointBackgroundColor: line, pointBorderWidth: 0, order: 2,
      }];
      if (roll) datasets.push({ label: `Rolling average (last ${win} updates)`, data: roll, parsing: false, borderColor: line, borderWidth: 2.4,
        tension: 0, fill: false, clip: 8, pointRadius: 0, pointHoverRadius: 4.5, pointBackgroundColor: line, order: 1, _rolling: true });
      return {
        type: "line", data: { datasets }, plugins: [inheritedRegion],
        options: {
          responsive: true, maintainAspectRatio: false, animation: animate ? { duration: 600, easing: "easeOutQuart" } : false,
          layout: { padding: { top: 6, right: 10 } },
          interaction: { mode: "index", intersect: false },
          scales: {
            x: xScale(c, tickFont, points.map((p) => p.x), { offset: lin.offset, xEnd: lin.runSteps != null ? lin.offset + lin.runSteps : null, xTitle }),
            // reward can be negative, so only episode length is floored at 0
            y: { min: def.min, grace: "5%", title: { display: true, text: def.axis, color: c.tick, font: tickFont },
                 ticks: { color: c.tick, font: tickFont, maxTicksLimit: 6, callback: fmtTick }, grid: { color: c.grid, drawTicks: false }, border: { display: false } },
          },
          plugins: {
            legend: { display: false },
            sfInherited: inheritedOpts(c, lin.offset),
            tooltip: {
              ...tooltipStyle(c, tickFont), displayColors: Boolean(roll),
              filter: (item) => item.parsed.y !== null && item.parsed.y !== undefined,
              callbacks: {
                title: (items) => (items[0]?.raw ? stepsTitle(items[0].raw, lin.offset) : ""),
                label: (item) => ` ${item.dataset._rolling ? item.dataset.label : def.label}: ${def.format(item.raw.y)}`,
                labelColor: (item) => ({ borderColor: line, backgroundColor: item.dataset._rolling ? line : rgba(line, 0.45) }),
              },
            },
          },
        },
      };
    }).catch((e) => console.error("Training progress chart:", e));
  };

  metricSel.addEventListener("change", () => { tpPrefs.metric = metricSel.value; render(); });
  rollBtn.addEventListener("click", () => { tpPrefs.rolling = !tpPrefs.rolling; render(); });
  const out = section(
    el("div", { class: "sf-tp-head" }, heading, el("div", { class: "sf-tp-controls" },
      el("label", { class: "sf-tp-field" }, el("span", {}, "Metric"), metricSel), rollBtn)),
    help, plot, legend, notes);
  queueMicrotask(render);
  return out;
}

// ==== Evaluation Performance =============================================================================================

// band: mean ± 1 SD of the evaluation's test games is drawn for this metric
const EVAL_METRICS = [
  { key: "score", label: "Mean score", format: fmtInt, min: 0, band: true, help: "Mean game points over the evaluation's test games." },
  { key: "score_max", label: "Best game score", format: fmtInt, min: 0, help: "Highest score of any single test game in the evaluation." },
  { key: "completion_rate", label: "Completion rate", format: fmtPct(0), min: 0, max: 1, help: "Share of the evaluation's test games that cleared level 1." },
  { key: "levels_cleared", label: "Levels cleared", format: fmtNum(2), min: 0, band: true, help: "Mean levels cleared per test game." },
  { key: "deaths", label: "Deaths", format: fmtNum(2), min: 0, band: true, help: "Mean lives lost per test game." },
  { key: "first_level_fraction", label: "Level 1 pellets eaten", format: fmtPct(1), min: 0, max: 1, band: true, help: "Mean share of level 1's 244 pellets eaten per test game." },
];

// one point per recorded evaluation: {x, run, label, y, sd, n, successes}; sd only where the record has a spread over 2+ games
function evalPoints(compareRun, detail, offset) {
  const stats = Array.isArray(compareRun?.episodes?.eval_stats) ? compareRun.episodes.eval_stats : null;
  const out = {};          // suite -> metric key -> points
  if (stats && stats.length) {
    for (const rec of stats) {
      if (!isNum(rec?.timesteps)) continue;
      for (const [suite, sm] of Object.entries(rec.suites || {})) {
        const n = isNum(sm?.episodes) ? sm.episodes : null;
        const base = { x: offset + rec.timesteps, run: rec.timesteps, label: rec.label, n };
        const add = (key, y, extra = {}) => {
          if (!isNum(y)) return;
          ((out[suite] ??= {})[key] ??= []).push({ ...base, y, ...extra });
        };
        const sdOf = (s) => (n >= 2 && isNum(s?.std) ? s.std : null);
        for (const key of ["score", "levels_cleared", "deaths", "first_level_fraction"]) add(key, sm?.[key]?.mean, { sd: sdOf(sm?.[key]) });
        add("score_max", sm?.score?.max);
        add("completion_rate", sm?.completion_rate, { successes: isNum(sm?.completions) ? sm.completions : null });
      }
    }
    return { bySuite: out, source: "evals" };
  }
  // fallback: eval_history.csv means (no per-game spread, no game counts)
  const rows = Array.isArray(detail?.history?.rows) ? detail.history.rows : [];
  for (const r of rows) {
    if (!isNum(r?.timesteps)) continue;
    for (const [suite] of SUITES) {
      for (const def of EVAL_METRICS) {
        const y = r[`${suite}_${def.key}`];
        if (isNum(y)) ((out[suite] ??= {})[def.key] ??= []).push({ x: offset + r.timesteps, run: r.timesteps, label: r.label, y, n: null });
      }
    }
  }
  return { bySuite: out, source: rows.length ? "history" : null };
}

const epPrefs = { metric: "score", suite: null, variability: true, rolling: false };

// compareRun / detail: undefined while loading, null when unavailable
export function buildEvaluationPerformanceSection(compareRun, detail, lineage) {
  const heading = el("h3", { class: "sf-set-section-title sf-set-section-title-tight" }, "Evaluation Performance");
  const section = (...kids) => el("div", { class: "sf-set-section sf-tp-section", id: "sf-model-eval-performance" }, ...kids);
  if (compareRun === undefined || detail === undefined) return section(heading, el("div", { class: "sf-note", style: "margin-top: 8px;" }, "Loading evaluation history…"));

  const lin = lineageInfo(lineage);
  const { bySuite, source } = evalPoints(compareRun, detail, lin.offset);
  for (const s of Object.values(bySuite)) for (const pts of Object.values(s)) pts.sort((a, b) => a.x - b.x);
  const suites = SUITES.map(([k]) => k).filter((k) => bySuite[k]).concat(Object.keys(bySuite).filter((k) => !SUITES.some(([s]) => s === k)));
  if (!suites.length) {
    return section(heading, el("div", { class: "sf-tp-empty" }, "No periodic evaluations were recorded for this model in this workspace."));
  }

  const metricSel = el("select", { class: "sf-select sf-tp-select", "aria-label": "Evaluation metric" });
  const suiteSel = el("select", { class: "sf-select sf-tp-select", "aria-label": "Evaluation suite" },
    suites.map((s) => el("option", { value: s }, suiteLabel(s))));
  const varBtn = toggle("Show variability", "");
  const rollBtn = toggle("Rolling average", "");
  const plot = el("div", { class: "sf-tp-plot" });
  const legend = el("div", { class: "sf-tp-legend" });
  const help = el("div", { class: "sf-rew-sub sf-tp-help" });
  const notes = el("div", { class: "sf-tp-notes" });

  const render = () => {
    const suite = epPrefs.suite && suites.includes(epPrefs.suite) ? epPrefs.suite : suites.includes("sto_fixed") ? "sto_fixed" : suites[0];
    suiteSel.value = suite;
    const available = EVAL_METRICS.filter((d) => bySuite[suite]?.[d.key]?.length);
    metricSel.replaceChildren(...available.map((d) => el("option", { value: d.key }, d.label)));
    const def = available.find((d) => d.key === epPrefs.metric) || available.find((d) => d.key === "score") || available[0];
    metricSel.value = def.key;
    out.style.setProperty("--sf-series-color", `var(${metricToken(def.key)})`);
    const points = bySuite[suite][def.key];
    const nGames = points.map((p) => p.n).filter(isNum);

    // a band needs at least two evaluations with a spread (a single point has no area to shade; its tooltip still gives the SD)
    const hasBand = Boolean(def.band) && points.filter((p) => isNum(p.sd)).length >= 2;
    const showBand = hasBand && epPrefs.variability;
    setToggle(varBtn, showBand, hasBand, hasBand
      ? "Shade mean ± 1 standard deviation of each evaluation's test games (not a confidence interval)"
      : !def.band ? `${def.label} has no per-game spread to show`
      : points.filter((p) => isNum(p.sd)).length === 1 ? "Only one evaluation has a spread, so there is no band to shade (hover the point for its standard deviation)"
      : source !== "evals" ? "This model's evaluations recorded only averages, so there is no per-game spread to show"
      : "Each evaluation in this suite played a single game, so there is no spread to show");
    const win = 3;
    const canRoll = points.length >= win + 2;
    const rolling = epPrefs.rolling && canRoll;
    setToggle(rollBtn, rolling, canRoll, canRoll
      ? `Overlay a trailing mean of the last ${win} recorded evaluations; the recorded values stay visible`
      : "Too few recorded evaluations for a rolling average");

    help.replaceChildren(`Periodic evaluation · ${suiteLabel(suite)}. ${def.help}`);
    legend.replaceChildren(...[
      el("span", { class: "sf-tp-key" }, el("i", { class: "sf-tp-swatch" + (rolling ? " faded" : "") }), "Recorded evaluation"),
      showBand ? el("span", { class: "sf-tp-key" }, el("i", { class: "sf-tp-swatch band" }), "± 1 standard deviation across test games (not a confidence interval)") : null,
      rolling ? el("span", { class: "sf-tp-key" }, el("i", { class: "sf-tp-swatch strong" }), `Rolling average (last ${win} evaluations)`) : null,
      points.some((p) => p.label === "final") ? el("span", { class: "sf-tp-key" }, el("i", { class: "sf-tp-ring" }), "Final model") : null,
      lin.offset > 0 ? el("span", { class: "sf-tp-key" }, el("i", { class: "sf-tp-swatch inherited" }), "Inherited PPO steps") : null,
    ].filter(Boolean));

    const n = [];
    const games = nGames.length ? (Math.min(...nGames) === Math.max(...nGames) ? plural(nGames[0], "test game") : `${fmtInt(Math.min(...nGames))} to ${fmtInt(Math.max(...nGames))} test games`) : null;
    n.push(`${plural(points.length, "recorded evaluation")}${games ? `, ${games} each` : ""}.`);
    if (showBand) n.push(`Shading is the population standard deviation of each evaluation's own test games${def.max === 1 || def.min === 0 ? `, clipped to the metric's range (${def.max === 1 ? "0 to 100%" : "never below 0"})` : ""}. It shows how much games varied, not a confidence interval.`);
    else if (def.band && source === "evals" && nGames.length && Math.max(...nGames) < 2) n.push("This suite plays a single game per evaluation, so there is no spread to show.");
    if (source === "history") n.push("This model's evaluations recorded only averages, so game counts and spread are not available.");
    n.push(...lineageNotes(lin));
    if (points.length === 1) n.push("Only one evaluation was recorded, so there is no curve to draw.");
    notes.replaceChildren(...n.map((t) => el("p", {}, t)));

    const xTitle = xAxisTitle(lin.offset, lin.known);
    const roll = rolling ? rollingMean(points, win) : null;
    const clip = (v) => Math.max(def.min ?? -Infinity, Math.min(def.max ?? Infinity, v));
    const upper = points.map((p) => ({ x: p.x, y: isNum(p.sd) ? clip(p.y + p.sd) : null }));
    const lower = points.map((p) => ({ x: p.x, y: isNum(p.sd) ? clip(p.y - p.sd) : null }));
    const final = (p) => p?.label === "final";

    withChart(plot, evalSlot, (c, animate, canvas) => {
      canvas.setAttribute("aria-label", `${def.label} (${suiteLabel(suite)}) over ${xTitle.toLowerCase()}: ${points.length} recorded evaluations${showBand ? ", with mean ± 1 standard deviation shaded" : ""}.`);
      const line = metricColor(def.key, c.line);
      const tickFont = { family: c.font, size: 11 };
      const datasets = [];
      if (showBand) {
        const bandEdge = rgba(line, c.bandEdgeAlpha);
        datasets.push(
          { data: upper, parsing: false, borderColor: bandEdge, borderWidth: 1, borderDash: [3, 3], pointRadius: 0, pointHoverRadius: 0, fill: false, tension: 0, spanGaps: false, order: 4, _band: true },
          { data: lower, parsing: false, borderColor: bandEdge, borderWidth: 1, borderDash: [3, 3], pointRadius: 0, pointHoverRadius: 0, fill: "-1", backgroundColor: rgba(line, c.bandAlpha), tension: 0, spanGaps: false, order: 3, _band: true },
        );
      }
      // no gradient fill on evaluation lines; checkpoints keep their markers and the final model gets a ring
      datasets.push({
        label: def.label, data: points, parsing: false, borderColor: rolling ? rgba(line, 0.38) : line, borderWidth: rolling ? 1.25 : 2,
        tension: 0, fill: false, clip: 8, spanGaps: false, _main: true,
        pointRadius: points.map((p) => (final(p) ? 4.75 : 3)), pointHoverRadius: points.map((p) => (final(p) ? 5.75 : 4.5)),
        pointBackgroundColor: points.map((p) => (final(p) ? c.panel : line)), pointBorderColor: line,
        pointBorderWidth: points.map((p) => (final(p) ? 2.25 : 0)), order: 2,
      });
      if (roll) datasets.push({ label: `Rolling average (last ${win} evaluations)`, data: roll, parsing: false, borderColor: line, borderWidth: 2.4,
        tension: 0, fill: false, clip: 8, pointRadius: 0, pointHoverRadius: 4.5, pointBackgroundColor: line, order: 1, _rolling: true });

      const detailLines = (p) => {
        const lines = [` ${def.label}: ${def.format(p.y)}${final(p) ? " (final model)" : ""}`];
        if (def.key === "completion_rate" && isNum(p.successes) && isNum(p.n)) lines.push(` ${fmtInt(p.successes)} of ${plural(p.n, "game")} cleared level 1`);
        else if (def.key === "score_max" && isNum(p.n)) lines.push(` Best of ${plural(p.n, "test game")}`);
        else if (isNum(p.n)) lines.push(` ${plural(p.n, "test game")}`);
        if (def.band && isNum(p.sd)) lines.push(` Standard deviation: ${def.format(p.sd)} (band ${def.format(clip(p.y - p.sd))} to ${def.format(clip(p.y + p.sd))})`);
        else if (def.band && isNum(p.n) && p.n < 2) lines.push(" No spread: a single game");
        return lines;
      };
      return {
        type: "line", data: { datasets }, plugins: [inheritedRegion],
        options: {
          responsive: true, maintainAspectRatio: false, animation: animate ? { duration: 600, easing: "easeOutQuart" } : false,
          layout: { padding: { top: 6, right: 10 } },
          interaction: { mode: "index", intersect: false },
          scales: {
            x: xScale(c, tickFont, points.map((p) => p.x), { offset: lin.offset, xEnd: lin.runSteps != null ? lin.offset + lin.runSteps : null, xTitle }),
            y: {
              min: def.min, max: def.max, grace: def.max ? 0 : "5%",
              title: { display: true, text: def.label, color: c.tick, font: tickFont },
              ticks: { color: c.tick, font: tickFont, maxTicksLimit: 6, callback: (v) => (def.max === 1 ? fmtPct(0)(v) : fmtTick(v)) },
              grid: { color: c.grid, drawTicks: false }, border: { display: false },
            },
          },
          plugins: {
            legend: { display: false },
            filler: { propagate: false },
            sfInherited: inheritedOpts(c, lin.offset),
            tooltip: {
              ...tooltipStyle(c, tickFont), displayColors: Boolean(roll),
              filter: (item) => !item.dataset._band && item.parsed.y !== null && item.parsed.y !== undefined,
              callbacks: {
                title: (items) => (items[0]?.raw ? stepsTitle(items[0].raw, lin.offset) : ""),
                label: (item) => (item.dataset._rolling ? ` ${item.dataset.label}: ${def.format(item.raw.y)}` : detailLines(item.raw)),
                labelColor: (item) => ({ borderColor: line, backgroundColor: item.dataset._rolling ? line : rgba(line, 0.45) }),
              },
            },
          },
        },
      };
    }).catch((e) => console.error("Evaluation performance chart:", e));
  };

  metricSel.addEventListener("change", () => { epPrefs.metric = metricSel.value; render(); });
  suiteSel.addEventListener("change", () => { epPrefs.suite = suiteSel.value; render(); });
  varBtn.addEventListener("click", () => { epPrefs.variability = !epPrefs.variability; render(); });
  rollBtn.addEventListener("click", () => { epPrefs.rolling = !epPrefs.rolling; render(); });
  const out = section(
    el("div", { class: "sf-tp-head" }, heading, el("div", { class: "sf-tp-controls" },
      el("label", { class: "sf-tp-field" }, el("span", {}, "Metric"), metricSel),
      el("label", { class: "sf-tp-field" }, el("span", {}, "Suite"), suiteSel),
      varBtn, rollBtn)),
    help, plot, legend, notes);
  queueMicrotask(render);
  return out;
}
