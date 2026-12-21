// Training Performance section of the public Models page: one model's recorded learning curves, drawn with the Chart.js the Lab already
// uses (/vendor/chart.umd.min.js, downloaded by bootstrap.py and loaded here only when a chart is drawn).
// Data comes only from /api/library/<id>: progress_curve (progress.csv, PPO's own training rollouts) and history (eval_history.csv, the
// periodic evaluations). The two are never merged into one series. Both record the run's own PPO step count, so a continued run's points
// are shifted by its verified inherited PPO steps; behaviour-cloning samples are never added. Nothing is interpolated or filled in: the
// line joins recorded points with straight segments, and the optional rolling average is drawn beside the recorded line, not instead of it.

import { el } from "./ui.mjs";

const SUITE_LABELS = {
  det_fixed: "Deterministic, fixed start",
  sto_fixed: "Stochastic, fixed start",
  det_noop30: "Deterministic, random start delay",
};
const suiteLabel = (id) => SUITE_LABELS[id] || id;

export const fmtInt = (v) => Math.round(v).toLocaleString("en-US");
export const fmtNum = (d) => (v) => Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
export const fmtPct = (d) => (v) => `${(100 * v).toFixed(d)}%`;
export const fmtTick = (v) => Number(v).toLocaleString("en-US", { maximumFractionDigits: 2 });

export function fmtSteps(n) {
  if (!Number.isFinite(n)) return "";
  const a = Math.abs(n);
  if (a >= 1e6) return `${Number((n / 1e6).toFixed(2))}M`;
  if (a >= 1e3) return `${Number((n / 1e3).toFixed(a >= 1e5 ? 0 : 1))}k`;
  return String(Math.round(n));
}

// training metrics: progress.csv columns as /api/library/<id> names them in progress_curve
const TRAINING_METRICS = [
  { key: "ep_rew_mean", label: "Episode reward", format: fmtNum(1),
    help: "Mean shaped reward of recent training episodes (PPO's rollout average over its last 100 episodes, sampled actions), logged after every PPO update." },
  { key: "ep_len_mean", label: "Episode length", format: fmtInt, min: 0,
    help: "Mean length, in agent steps, of recent training episodes (the same rollout average), logged after every PPO update." },
];

// evaluation metrics: eval_history.csv columns <suite>_<key>, recorded at each periodic evaluation and for the final model
const EVAL_METRICS = [
  { key: "score", label: "Mean score", format: fmtInt, min: 0, help: "Mean game points over the evaluation's test games." },
  { key: "completion_rate", label: "Completion rate", format: fmtPct(0), min: 0, max: 1, help: "Share of the evaluation's test games that cleared level 1." },
  { key: "levels_cleared", label: "Levels cleared", format: fmtNum(2), min: 0, help: "Mean levels cleared per test game." },
  { key: "deaths", label: "Deaths", format: fmtNum(2), min: 0, help: "Mean lives lost per test game." },
  { key: "first_level_fraction", label: "Level 1 pellets eaten", format: fmtPct(1), min: 0, max: 1, help: "Mean share of level 1's pellets eaten per test game." },
  { key: "score_max", label: "Best game score", format: fmtInt, min: 0, help: "Highest score of any single test game in the evaluation." },
];

const isNum = (v) => typeof v === "number" && Number.isFinite(v);

// ---- data -------------------------------------------------------------------------------------------------------------

// The metrics this model recorded, and how its PPO steps line up with the cumulative count.
// lineage = trainingLineage(m, detail) from model_info.mjs (inherited PPO steps, BC samples, parent).
export function trainingPerformanceData(detail, lineage) {
  const progress = Array.isArray(detail?.progress_curve) ? detail.progress_curve : [];
  const rows = Array.isArray(detail?.history?.rows) ? detail.history.rows : [];
  const columns = Array.isArray(detail?.history?.columns) ? detail.history.columns : [];
  const inherited = isNum(lineage?.inherited) ? lineage.inherited : null;
  const offset = inherited ?? 0;               // unverified inherited steps: the axis counts this run's own steps only

  const metrics = [];
  for (const def of TRAINING_METRICS) {
    const points = progress
      .filter((p) => isNum(p?.timesteps) && isNum(p?.[def.key]))
      .map((p) => ({ x: offset + p.timesteps, run: p.timesteps, y: p[def.key] }))
      .sort((a, b) => a.x - b.x);
    if (points.length) metrics.push({ id: `train:${def.key}`, kind: "training", def, suites: null, points: () => points });
  }

  const suites = [...new Set(columns.filter((c) => c.endsWith("_completion_rate")).map((c) => c.slice(0, -"_completion_rate".length)))];
  for (const def of EVAL_METRICS) {
    const bySuite = {};
    for (const s of suites) {
      const col = `${s}_${def.key}`;
      const points = rows
        .filter((r) => isNum(r?.timesteps) && isNum(r?.[col]))
        .map((r) => ({ x: offset + r.timesteps, run: r.timesteps, y: r[col], label: r.label }))
        .sort((a, b) => a.x - b.x);
      if (points.length) bySuite[s] = points;
    }
    const have = Object.keys(bySuite);
    if (have.length) metrics.push({ id: `eval:${def.key}`, kind: "evaluation", def, suites: have, points: (s) => bySuite[s] || [] });
  }

  return {
    metrics, offset, inheritedKnown: inherited !== null, inherited,
    runSteps: isNum(lineage?.current) ? lineage.current : null,
    bcSamples: isNum(lineage?.bcSamples) ? lineage.bcSamples : null,
    hasBc: Boolean(lineage?.pipeline) || isNum(lineage?.bcSamples) || Boolean(lineage?.bcUnknown),
    parentLabel: lineage?.parent?.name || lineage?.parent?.label || null,
  };
}

// trailing mean over the last `w` recorded points; null until a full window exists (so it never starts from a partial average)
function rollingMean(points, w) {
  let sum = 0;
  return points.map((p, i) => {
    sum += p.y;
    if (i >= w) sum -= points[i - w].y;
    return { x: p.x, run: p.run, y: i >= w - 1 ? sum / w : null, label: p.label };
  });
}

const rollingWindow = (kind, n) => (kind === "training" ? Math.max(3, Math.min(15, Math.round(n / 20))) : 3);

// ---- Chart.js ---------------------------------------------------------------------------------------------------------

let chartJsPromise = null;
export function loadChartJs() {
  if (typeof window.Chart !== "undefined") return Promise.resolve(window.Chart);
  if (!chartJsPromise) {
    chartJsPromise = new Promise((resolve) => {
      const s = document.createElement("script");
      s.src = "/vendor/chart.umd.min.js";
      s.onload = () => resolve(window.Chart ?? null);
      s.onerror = () => { chartJsPromise = null; resolve(null); };
      document.head.append(s);
    });
  }
  return chartJsPromise;
}

export function rgba(hex, a) {
  const m = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(String(hex).trim());
  if (!m) return hex;
  const h = m[1].length === 3 ? [...m[1]].map((c) => c + c).join("") : m[1];
  return `rgba(${parseInt(h.slice(0, 2), 16)},${parseInt(h.slice(2, 4), 16)},${parseInt(h.slice(4, 6), 16)},${a})`;
}

// the series colour at low opacity under the line, fading to transparent at the bottom of the plot
export function fadeFill(color, alpha) {
  return (ctx) => {
    const { ctx: c, chartArea } = ctx.chart;
    if (!chartArea) return rgba(color, alpha / 2);
    const g = c.createLinearGradient(0, chartArea.top, 0, chartArea.bottom);
    g.addColorStop(0, rgba(color, alpha));
    g.addColorStop(1, rgba(color, 0));
    return g;
  };
}

const METRIC_TOKENS = {
  ep_rew_mean: "--sf-metric-reward",
  ep_len_mean: "--sf-metric-length",
  score: "--sf-metric-score",
  score_max: "--sf-metric-score-max",
  completion_rate: "--sf-metric-completion",
  levels_cleared: "--sf-metric-levels",
  first_level_fraction: "--sf-metric-pellets",
  pellets: "--sf-metric-pellets",
  deaths: "--sf-metric-deaths",
};

export function metricToken(key) {
  return METRIC_TOKENS[key] || "--sf-chart-line";
}

export function metricColor(key, fallback) {
  const css = getComputedStyle(document.documentElement);
  return css.getPropertyValue(metricToken(key)).trim() || fallback || css.getPropertyValue("--sf-chart-line").trim() || "#00e5ff";
}

export function themeColors() {
  const css = getComputedStyle(document.documentElement);
  const v = (name, fallback) => css.getPropertyValue(name).trim() || fallback;
  return {
    line: v("--sf-chart-line", "#22d3ee"),
    fillAlpha: parseFloat(v("--sf-chart-fill-alpha", "0.11")) || 0.11,
    bandAlpha: parseFloat(v("--sf-chart-band-alpha", "0.09")) || 0.09,
    bandEdgeAlpha: parseFloat(v("--sf-chart-band-edge-alpha", "0.24")) || 0.24,
    barFillAlpha: parseFloat(v("--sf-chart-bar-fill-alpha", "0.24")) || 0.24,
    barBorderAlpha: parseFloat(v("--sf-chart-bar-border-alpha", "0.78")) || 0.78,
    grid: v("--sf-chart-grid", "rgba(110,132,198,0.12)"),
    axis: v("--sf-chart-axis", v("--sf-border", "#1e2648")),
    tick: v("--sf-muted", "#939dba"),
    ink: v("--sf-ink", "#e8ecf5"),
    panel: v("--sf-surface", "#0f1326"),
    panelBorder: v("--sf-border-hi", "#34437c"),
    inherited: v("--sf-chart-inherited", "rgba(110,132,198,0.065)"),
    inheritedEdge: v("--sf-chart-inherited-edge", "rgba(147,157,186,0.38)"),
    pelletsComplete: v("--sf-metric-pellets-complete", v("--sf-metric-score", "#f0d83a")),
    pelletsCompleteFill: v("--sf-metric-pellets-complete-fill", v("--sf-metric-pellets-complete", "#f0d83a")),
    pelletsCompleteLabel: v("--sf-metric-pellets-complete-label", v("--sf-metric-pellets-complete", "#f0d83a")),
    font: v("--sf-sans", "system-ui, sans-serif"),
    mono: v("--sf-mono", "ui-monospace, monospace"),
  };
}

// shades the inherited part of the cumulative PPO axis (trained by the parent, whose own curve is not drawn here)
export const inheritedRegion = {
  id: "sfInherited",
  beforeDatasetsDraw(chart, _args, opts) {
    if (!opts || !(opts.until > 0)) return;
    const { ctx, chartArea: a, scales: { x } } = chart;
    const right = Math.min(x.getPixelForValue(opts.until), a.right);
    if (!(right > a.left)) return;
    ctx.save();
    ctx.fillStyle = opts.fill;
    ctx.fillRect(a.left, a.top, right - a.left, a.bottom - a.top);
    ctx.strokeStyle = opts.edge;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(Math.round(right) + 0.5, a.top);
    ctx.lineTo(Math.round(right) + 0.5, a.bottom);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = `500 11px ${opts.font}`;
    ctx.fillStyle = opts.text;
    ctx.textBaseline = "top";
    const label = opts.label;
    if (ctx.measureText(label).width + 16 <= right - a.left) ctx.fillText(label, a.left + 8, a.top + 6);
    ctx.restore();
  },
};

let current = null;           // { chart, host, draw }: the one chart on the page, redrawn on theme changes

function destroyCurrent() {
  if (current?.chart) current.chart.destroy();
  current = null;
}

document.addEventListener("sf:theme", () => {
  if (current && current.host.isConnected) current.draw({ animate: false });
});

async function drawChart(host, cfg) {
  const Chart = await loadChartJs();
  if (!host.isConnected) return;
  if (!Chart) {
    host.replaceChildren(el("div", { class: "sf-tp-empty" }, "Charts need Chart.js: run python bootstrap.py (it downloads it), then reload this page."));
    return;
  }
  const draw = ({ animate }) => {
    if (current?.chart) current.chart.destroy();
    const c = themeColors();
    const canvas = el("canvas", { role: "img", "aria-label": cfg.ariaLabel });
    host.replaceChildren(canvas);
    const { def, points, rolling, sparse } = cfg;
    const line = metricColor(def.key, c.line);
    const tickFont = { family: c.font, size: 11 };
    const final = (p) => p?.label === "final";
    const datasets = [{
      label: def.label, data: points, parsing: false, borderColor: rolling ? rgba(line, 0.45) : line,
      borderWidth: rolling ? 1.25 : 1.75, tension: 0, spanGaps: false, fill: "start", clip: 8,
      backgroundColor: fadeFill(line, rolling ? c.fillAlpha * 0.6 : c.fillAlpha),
      pointRadius: points.map((p) => (final(p) ? 4.5 : sparse ? 3 : 0)),
      pointHoverRadius: points.map((p) => (final(p) ? 5.5 : 4)),
      pointBackgroundColor: points.map((p) => (final(p) ? c.panel : line)), pointBorderColor: line,
      pointBorderWidth: points.map((p) => (final(p) ? 2 : 0)), order: 2,
    }];
    if (rolling) {
      datasets.push({
        label: `Rolling average (${rolling.window} points)`, data: rolling.points, parsing: false, borderColor: line, borderWidth: 2,
        tension: 0, spanGaps: false, fill: false, clip: 8, pointRadius: 0, pointHoverRadius: 4, pointBackgroundColor: line, order: 1, _rolling: true,
      });
    }
    const xs = points.map((p) => p.x);
    const xMax = Math.max(cfg.xEnd ?? 0, ...xs);
    // the axis starts at the first recorded point (no empty lead-in); a continued run keeps 0 so its inherited steps show,
    // and a single point keeps 0 so it has an axis to sit on
    const xMin = cfg.inheritedUntil > 0 || xs.length < 2 ? 0 : Math.min(...xs);
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    const chart = new Chart(canvas, {
      type: "line",
      data: { datasets },
      plugins: [inheritedRegion],
      options: {
        responsive: true, maintainAspectRatio: false, animation: animate && !reduce ? { duration: 600, easing: "easeOutQuart" } : false,
        layout: { padding: { top: 6, right: 10 } },
        interaction: { mode: "index", intersect: false },
        scales: {
          x: {
            type: "linear", min: xMin, max: xMax > xMin ? xMax : undefined,
            title: { display: true, text: cfg.xTitle, color: c.tick, font: tickFont },
            ticks: { color: c.tick, font: tickFont, maxTicksLimit: 7, callback: (v) => fmtSteps(v) },
            grid: { display: false }, border: { color: c.axis },
          },
          y: {
            suggestedMin: def.min, suggestedMax: def.max, max: def.max === 1 ? 1 : undefined,
            title: { display: true, text: cfg.yTitle, color: c.tick, font: tickFont },
            ticks: { color: c.tick, font: tickFont, maxTicksLimit: 6, callback: (v) => (def.max === 1 ? fmtPct(0)(v) : fmtTick(v)) },
            grid: { color: c.grid, drawTicks: false }, border: { display: false },
          },
        },
        plugins: {
          legend: { display: false },
          sfInherited: cfg.inheritedUntil > 0
            ? { until: cfg.inheritedUntil, fill: c.inherited, edge: rgba(c.tick, 0.5), text: c.tick, font: c.font, label: cfg.inheritedLabel }
            : false,
          tooltip: {
            backgroundColor: c.panel, borderColor: c.panelBorder, borderWidth: 1, padding: 10, cornerRadius: 6,
            titleColor: c.ink, bodyColor: c.ink, titleFont: { ...tickFont, weight: "600" }, bodyFont: tickFont,
            boxWidth: 8, boxHeight: 8, displayColors: Boolean(rolling),
            filter: (item) => item.parsed.y !== null && item.parsed.y !== undefined,
            callbacks: {
              title: (items) => {
                const r = items[0]?.raw;
                if (!r) return "";
                const lines = [`${fmtInt(r.x)} ${cfg.offset > 0 ? "cumulative PPO steps" : "PPO steps"}`];
                if (cfg.offset > 0) lines.push(`${fmtInt(r.run)} in this run`);
                return lines;
              },
              label: (item) => {
                const r = item.raw;
                if (item.dataset._rolling) return ` ${item.dataset.label}: ${def.format(r.y)}`;
                const tag = final(r) ? " (final model)" : "";
                return ` ${def.label}: ${def.format(r.y)}${tag}`;
              },
              labelColor: (item) => ({ borderColor: line, backgroundColor: item.dataset._rolling ? line : rgba(line, 0.45) }),
            },
          },
        },
      },
    });
    current = { chart, host, draw };
  };
  draw({ animate: true });
}

// ---- section ----------------------------------------------------------------------------------------------------------

const prefs = { metric: null, suite: null, rolling: false };       // kept while the visitor moves between models

const hasCurve = (metric) => (metric.suites ? metric.suites.some((s) => metric.points(s).length > 1) : metric.points().length > 1);

// the metric picked for this model, else the one picked for an earlier model when this model recorded a curve of it, else a default
function pickMetric(data, picked) {
  const byId = new Map(data.metrics.map((x) => [x.id, x]));
  if (picked && byId.has(picked)) return byId.get(picked);
  if (prefs.metric && byId.has(prefs.metric) && hasCurve(byId.get(prefs.metric))) return byId.get(prefs.metric);
  const score = byId.get("eval:score");
  return (score && hasCurve(score) ? score : null) || byId.get("train:ep_rew_mean") || score || data.metrics[0];
}

function pickSuite(metric) {
  if (!metric.suites) return null;
  if (prefs.suite && metric.suites.includes(prefs.suite)) return prefs.suite;
  return metric.suites.includes("sto_fixed") ? "sto_fixed" : metric.suites[0];
}

// detail: undefined while /api/library/<id> loads, null when it failed
export function buildTrainingPerformanceSection(detail, lineage) {
  const heading = el("h3", { class: "sf-set-section-title sf-set-section-title-tight" }, "Training Performance");
  const section = (...kids) => el("div", { class: "sf-set-section sf-tp-section", id: "sf-model-training-performance" }, ...kids);

  if (detail === undefined) {
    destroyCurrent();
    return section(heading, el("div", { class: "sf-note", style: "margin-top: 8px;" }, "Loading training history…"));
  }
  const data = detail ? trainingPerformanceData(detail, lineage) : null;
  if (!data || !data.metrics.length) {
    destroyCurrent();
    return section(
      heading,
      el("div", { class: "sf-tp-empty" }, detail
        ? "No training history was recorded for this model: it has no PPO training log or evaluation history in this workspace."
        : "The training history of this model could not be loaded.")
    );
  }

  const metricSel = el("select", { class: "sf-select sf-tp-select", "aria-label": "Training metric" });
  const groups = [["training", "Training (PPO rollouts)"], ["evaluation", "Periodic evaluation"]];
  for (const [kind, label] of groups) {
    const items = data.metrics.filter((x) => x.kind === kind);
    if (items.length) metricSel.append(el("optgroup", { label }, items.map((x) => el("option", { value: x.id }, x.def.label))));
  }
  const suiteSel = el("select", { class: "sf-select sf-tp-select", "aria-label": "Evaluation suite" });
  const rollBtn = el("button", { type: "button", class: "sf-tp-toggle", "aria-pressed": "false" }, el("span", { class: "sf-tp-toggle-dot", "aria-hidden": "true" }), "Rolling average");
  const suiteWrap = el("label", { class: "sf-tp-field" }, el("span", {}, "Suite"), suiteSel);

  const plot = el("div", { class: "sf-tp-plot" });
  const legend = el("div", { class: "sf-tp-legend" });
  const help = el("div", { class: "sf-rew-sub sf-tp-help" });
  const notes = el("div", { class: "sf-tp-notes" });

  const render = () => {
    const metric = pickMetric(data, picked);
    const suite = pickSuite(metric);
    out.style.setProperty("--sf-series-color", `var(${metricToken(metric.def.key)})`);
    metricSel.value = metric.id;
    suiteWrap.hidden = !metric.suites;
    if (metric.suites) {
      suiteSel.replaceChildren(...metric.suites.map((s) => el("option", { value: s }, suiteLabel(s))));
      suiteSel.value = suite;
    }

    const points = metric.points(suite);
    const win = rollingWindow(metric.kind, points.length);
    const canRoll = points.length >= win + 2;
    const rollingOn = prefs.rolling && canRoll;
    rollBtn.disabled = !canRoll;
    rollBtn.setAttribute("aria-pressed", String(rollingOn));
    rollBtn.classList.toggle("active", rollingOn);
    rollBtn.title = canRoll
      ? `Overlay a trailing mean of the last ${win} recorded points; the recorded values stay on the chart`
      : "Too few recorded points for a rolling average";

    const what = metric.kind === "training"
      ? "Training rollouts"
      : `Periodic evaluation · ${suiteLabel(suite)}`;
    help.replaceChildren(`${what}. ${metric.def.help}`);

    legend.replaceChildren(...[
      el("span", { class: "sf-tp-key" }, el("i", { class: "sf-tp-swatch" + (rollingOn ? " faded" : "") }), "Recorded"),
      rollingOn ? el("span", { class: "sf-tp-key" }, el("i", { class: "sf-tp-swatch strong" }), `Rolling average (last ${win} points)`) : null,
      points.some((p) => p.label === "final") ? el("span", { class: "sf-tp-key" }, el("i", { class: "sf-tp-ring" }), "Final model") : null,
      data.offset > 0 ? el("span", { class: "sf-tp-key" }, el("i", { class: "sf-tp-swatch inherited" }), "Inherited PPO steps") : null,
    ].filter(Boolean));

    // what the horizontal axis counts, and what it leaves out
    const n = [];
    const count = metric.kind === "training"
      ? `${points.length} logged PPO update${points.length === 1 ? "" : "s"}${points.length >= 240 ? " (an even sample of the full log)" : ""}`
      : `${points.length} recorded evaluation${points.length === 1 ? "" : "s"}`;
    n.push(count + ".");
    if (data.offset > 0) {
      n.push(`Continued training: the first ${fmtInt(data.offset)} PPO steps were inherited${data.parentLabel ? ` from ${data.parentLabel}` : ""}, so this run's points start there (the parent's own curve is not drawn).`);
    } else if (!data.inheritedKnown) {
      n.push("Inherited PPO steps could not be verified for this model, so the axis counts this run's own PPO steps only.");
    }
    if (data.hasBc) {
      n.push(`Behaviour cloning in this model's lineage${data.bcSamples ? ` (${fmtInt(data.bcSamples)} supervised samples)` : ""} is not counted in PPO steps.`);
    }
    if (metric.kind === "training" && data.runSteps && points[0].run > 0.1 * data.runSteps) {
      n.push(`PPO logs this value only once training episodes finish: the first one in this run is at ${fmtInt(points[0].run)} steps.`);
    }
    if (points.length === 1) n.push("Only one point was recorded, so there is no curve to draw.");
    notes.replaceChildren(...n.map((t) => el("p", {}, t)));

    const first = points[0], last = points[points.length - 1];
    const xTitle = data.offset > 0 ? "Cumulative PPO timesteps" : data.inheritedKnown ? "PPO timesteps" : "PPO timesteps (this run)";
    const xEnd = data.runSteps != null ? data.offset + data.runSteps : null;
    drawChart(plot, {
      def: metric.def, points, sparse: metric.kind === "evaluation" || points.length <= 40,
      rolling: rollingOn ? { window: win, points: rollingMean(points, win) } : null,
      offset: data.offset, inheritedUntil: data.offset, inheritedLabel: "Inherited",
      xEnd, xTitle, yTitle: metric.def.label,
      ariaLabel: `${metric.def.label} (${what}) against ${xTitle.toLowerCase()}: ${points.length} recorded point${points.length === 1 ? "" : "s"} from ${fmtInt(first.x)} to ${fmtInt(last.x)} steps.`,
    }).catch(() => {});
  };

  let picked = null;                    // a metric chosen while this model is shown
  metricSel.addEventListener("change", () => { picked = prefs.metric = metricSel.value; render(); });
  suiteSel.addEventListener("change", () => { prefs.suite = suiteSel.value; render(); });
  rollBtn.addEventListener("click", () => { prefs.rolling = !prefs.rolling; render(); });

  const controls = el(
    "div",
    { class: "sf-tp-controls" },
    el("label", { class: "sf-tp-field" }, el("span", {}, "Metric"), metricSel),
    suiteWrap,
    rollBtn
  );

  const out = section(
    el("div", { class: "sf-tp-head" }, heading, controls),
    help,
    plot,
    legend,
    notes
  );
  queueMicrotask(() => render());
  return out;
}
