// Action Usage: actual training and evaluation decisions, or one recorded game's executed moves / policy decisions.

import { el } from "./ui.mjs";
import { fmtInt, fmtSteps, loadChartJs, rgba, themeColors } from "./training_chart.mjs";
import { chartSelect, evaluationSuiteLabel as suiteLabel } from "./evaluation_episode_selection.mjs";

const PRIMITIVES = ["noop", "up", "down", "left", "right"];
const PRIM_LABEL = { noop: "Stay (no-op)", up: "Up", down: "Down", left: "Left", right: "Right" };
const pct = (v, d = 1) => `${(100 * v).toFixed(d)}%`;
const isNum = (v) => typeof v === "number" && Number.isFinite(v);

// ---- data -------------------------------------------------------------------------------------------------------------

// hybrid: [{x, run, label, suites: {suite: {action: count}}}] from /api/compare's skill_history
function hybridHistory(compareRun, offset) {
  const hist = Array.isArray(compareRun?.skill_history) ? compareRun.skill_history : [];
  return hist
    .filter((r) => isNum(r?.timesteps) && r.suites && typeof r.suites === "object")
    .map((r) => ({ x: offset + r.timesteps, run: r.timesteps, label: r.label, suites: r.suites }))
    .sort((a, b) => a.x - b.x);
}

export function recordedTrainingCounts(telemetry) {
  if (!Array.isArray(telemetry?.actions) || !telemetry.actions.every((a) => typeof a?.name === "string" && Number.isInteger(a.chosen) && a.chosen >= 0)) return null;
  const counts = Object.fromEntries(telemetry.actions.map((a) => [a.name, a.chosen]));
  return Object.keys(counts).length === telemetry.actions.length ? counts : null;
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
              title: { display: true, text: `Share of ${cfg.unit}`, color: c.tick, font: tickFont },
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
          labels: [p.title || (p.label === "final" ? "Final model" : `${fmtSteps(p.x)} steps`)],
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
              callbacks: { title: () => p.title || `${fmtInt(p.x)} ${cfg.offset > 0 ? "cumulative PPO steps" : "PPO steps"}${p.label === "final" ? " (final model)" : ""}`, label, labelColor: legendColor },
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

const modelPrefs = new Map();

function legendRow(series, last, unit) {
  return el("div", { class: "sf-tp-legend sf-au-legend" }, series.map((s) =>
    el("span", { class: "sf-tp-key", title: `${s.label}: ${fmtInt(s.counts[last])} ${unit} (${pct(s.values[last])})` },
      el("i", { class: "sf-au-swatch", style: `background:${s.css}` }), s.label,
      el("b", { class: "sf-au-share" }, pct(s.values[last], 0)))));
}

function usableCounts(counts) {
  return counts && PRIMITIVES.every((k) => Object.hasOwn(counts, k))
    && Object.values(counts).every((v) => Number.isInteger(v) && v >= 0)
    && Object.values(counts).some((v) => v > 0);
}

export function buildActionUsageSection(ctx) {
  const { m, compareRun, detail, lineage } = ctx;
  const heading = el("h3", { class: "sf-set-section-title sf-set-section-title-tight" }, "Action Usage");
  const section = el("div", { class: "sf-set-section sf-tp-section", id: "sf-model-action-usage" });
  const offset = isNum(lineage?.inherited) ? lineage.inherited : 0;
  const xTitle = offset > 0 ? "Cumulative PPO timesteps" : isNum(lineage?.inherited) ? "PPO timesteps" : "PPO timesteps (this run)";

  if (compareRun === undefined || detail === undefined) {
    section.replaceChildren(heading, el("div", { class: "sf-note", style: "margin-top: 8px;" }, "Loading action usage…"));
    return section;
  }

  const hist = hybridHistory(compareRun, offset);
  const training = detail?.training_action_usage;
  const trainingCounts = recordedTrainingCounts(training);
  const recordings = (detail?.replay_action_usage || []).filter((r) => r.recording_id && usableCounts(r.executed));
  const prefs = modelPrefs.get(m.id) || {
    source: hist.length ? "evaluation" : usableCounts(trainingCounts) ? "training" : "replay",
    suite: null, split: false, recording: null, measure: "executed",
  };
  modelPrefs.set(m.id, prefs);
  const sourceSel = chartSelect("Source", [
    ["training", usableCounts(trainingCounts) ? "Training" : "Training (not recorded)"],
    ["evaluation", hist.length ? "Evaluation" : "Evaluation (not recorded)"],
    ["replay", recordings.length ? "Recorded Replay" : "Recorded Replay (unavailable)"],
  ]);
  sourceSel.select.value = prefs.source;
  sourceSel.select.addEventListener("change", () => { prefs.source = sourceSel.select.value; render(); });

  function head(fields = []) {
    return el("div", { class: "sf-tp-head" }, heading,
      el("div", { class: "sf-tp-controls" }, sourceSel.field, ...fields));
  }

  function showMessage(text, fields = []) {
    section.replaceChildren(head(fields), el("div", { class: "sf-tp-empty" }, text));
  }

  function drawCounts(rows, { fields = [], help, notes = [], unit, split }) {
    const valid = rows.filter((r) => usableCounts(r.counts));
    const actionKeys = [...new Set(valid.flatMap((r) => Object.keys(r.counts)))];
    const complete = valid.filter((r) => actionKeys.every((k) => Object.hasOwn(r.counts, k)));
    if (!complete.length) return showMessage("No complete action counts were recorded for this selection.", fields);
    const totals = complete.map((r) => Object.values(r.counts).reduce((a, b) => a + b, 0));
    const series = [];
    const add = (label, keys, colorOf, css) => {
      const counts = complete.map((r) => keys.reduce((a, k) => a + r.counts[k], 0));
      series.push({ label, counts, values: counts.map((c, i) => c / totals[i]), colorOf, css });
    };
    if (split) {
      PRIMITIVES.forEach((k, i) => add(PRIM_LABEL[k], [k],
        (p) => unit === "decisions" && actionKeys.length > PRIMITIVES.length ? p.primShade[i] : p.prim[k],
        unit === "decisions" && actionKeys.length > PRIMITIVES.length ? `var(--sf-act-shade-${i + 1})` : `var(--sf-act-${k})`));
    } else {
      add("Primitive actions", PRIMITIVES, (p) => p.primGroup, "var(--sf-act-primitive)");
    }
    actionKeys.filter((k) => !PRIMITIVES.includes(k)).forEach((k, i) =>
      add(ctx.skillName(k), [k], (p) => p.caps[i % p.caps.length], `var(--sf-act-cap-${(i % 6) + 1})`));
    const points = complete.map((r) => r.point);
    const last = points.length - 1;
    if (complete.length !== rows.length) notes.push("Evaluations with missing or incompatible action counts are omitted.");
    const plot = el("div", { class: "sf-tp-plot" + (points.length < 2 ? " sf-au-bar" : "") });
    section.replaceChildren(head(fields), el("div", { class: "sf-rew-sub sf-tp-help" }, help), plot,
      legendRow(series, last, unit), el("div", { class: "sf-tp-notes" }, notes.map((t) => el("p", {}, t))));
    queueMicrotask(() => drawUsage(plot, { points, series, offset, xTitle, unit,
      ariaLabel: `Recorded action shares: ${help}` }).catch((e) => console.error("Action usage chart:", e)));
  }

  function splitControl() {
    const btn = el("button", { type: "button", class: "sf-tp-toggle" + (prefs.split ? " active" : ""),
      "aria-pressed": String(prefs.split), title: "Show the five primitive policy choices separately" },
      el("span", { class: "sf-tp-toggle-dot", "aria-hidden": "true" }), "Split primitive moves");
    btn.addEventListener("click", () => { prefs.split = !prefs.split; render(); });
    return btn;
  }

  function renderTraining() {
    if (!usableCounts(trainingCounts)) return showMessage("This run did not persist training action counts.");
    const run = lineage?.current ?? m.timesteps_done ?? training.primitive_steps_spent ?? null;
    const total = Object.values(trainingCounts).reduce((a, b) => a + b, 0);
    drawCounts([{ counts: trainingCounts, point: { title: "Training run", run, x: isNum(run) ? offset + run : null } }], {
      fields: [splitControl()], unit: "decisions", split: prefs.split,
      help: "Actual policy decisions accumulated during PPO training in this run.",
      notes: [`${fmtInt(total)} recorded decisions from ${training.source || "saved training telemetry"}. These are whole-run totals, not a checkpoint-by-checkpoint trend.`,
        ...(offset > 0 ? [`Inherited PPO steps (${fmtInt(offset)}) are excluded from these training counts.`] : [])],
    });
  }

  function renderEvaluation() {
    if (!hist.length) return showMessage("No aggregate evaluation action counts were recorded for this model.");
    const suites = [...new Set(hist.flatMap((r) => Object.keys(r.suites)))];
    const suite = suites.includes(prefs.suite) ? prefs.suite : suites.includes("sto_fixed") ? "sto_fixed" : suites[0];
    const suiteSel = chartSelect("Suite", suites.map((s) => [s, suiteLabel(s)]));
    suiteSel.select.value = suite;
    suiteSel.select.addEventListener("change", () => { prefs.suite = suiteSel.select.value; render(); });
    const rows = hist.filter((r) => r.suites[suite]).map((r) => ({ counts: r.suites[suite], point: r }));
    drawCounts(rows, { fields: [suiteSel.field, splitControl()], unit: "decisions", split: prefs.split,
      help: `Aggregate policy decisions in ${suiteLabel(suite)} at each recorded evaluation.`,
      notes: [`${rows.length} recorded evaluation${rows.length === 1 ? "" : "s"}. A capability counts once when selected, regardless of how many primitive steps it executes.`,
        ...(rows.length === 1 ? ["Only one evaluation recorded action usage, so there is no trend to draw."] : []),
        ...(offset > 0 ? [`Continued training: the first ${fmtInt(offset)} PPO steps were inherited.`] : [])],
    });
  }

  function renderReplay() {
    if (!recordings.length) return showMessage("No action counts are available from the model's accessible recordings.");
    const recording = recordings.find((r) => r.recording_id === prefs.recording) || recordings[0];
    prefs.recording = recording.recording_id;
    const replaySel = chartSelect("Recording", recordings.map((r) => [
      r.recording_id, `${r.file} · ${r.max_episode_steps == null ? "unknown limit" : `${fmtInt(r.max_episode_steps)} steps`}`,
    ]));
    replaySel.select.value = recording.recording_id;
    replaySel.select.addEventListener("change", () => { prefs.recording = replaySel.select.value; render(); });
    const hasDecisions = usableCounts(recording.decisions);
    const measure = hasDecisions && prefs.measure === "decisions" ? "decisions" : "executed";
    const fields = [replaySel.field];
    if (hasDecisions) {
      const metricSel = chartSelect("Measure", [["executed", "Executed primitive actions"], ["decisions", "Policy decisions"]]);
      metricSel.select.value = measure;
      metricSel.select.addEventListener("change", () => { prefs.measure = metricSel.select.value; render(); });
      fields.push(metricSel.field);
      if (measure === "decisions") fields.push(splitControl());
    }
    const counts = recording[measure];
    const unit = measure === "decisions" ? "decisions" : "moves";
    const run = recording.timesteps;
    const title = recording.checkpoint === "final" ? "Final model" : `Checkpoint ${recording.checkpoint ?? "unknown"}`;
    const total = Object.values(counts).reduce((a, b) => a + b, 0);
    drawCounts([{ counts, point: { title, run, x: isNum(run) ? offset + run : null } }], {
      fields, unit, split: measure === "executed" || prefs.split,
      help: measure === "executed" ? "Executed primitive actions in one recorded game." : "Recorded policy decisions in one game, counting each capability selection once.",
      notes: [`${suiteLabel(recording.suite || "Unknown suite")} · episode ${recording.episode ?? "unknown"} · episode limit ${recording.max_episode_steps == null ? "unknown" : fmtInt(recording.max_episode_steps)} · ${fmtInt(total)} recorded ${unit}.`,
        "Each recording is shown separately, so overlapping trajectories and different evaluation protocols are never pooled.",
        ...(!hasDecisions ? ["Separate policy-decision telemetry was not recorded or could not be verified."] : [])],
    });
  }

  function render() {
    if (prefs.source === "training") renderTraining();
    else if (prefs.source === "evaluation") renderEvaluation();
    else renderReplay();
  }

  render();
  return section;
}
