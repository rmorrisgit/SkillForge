// Pellets per Level card of the public Models page: for each level, the average share of its 244 pellets the model ate,
// over the selected evaluation's test games that reached that level (a game's last level is usually unfinished).

import { el } from "./ui.mjs";
import { fmtInt, loadChartJs, metricColor, rgba, themeColors } from "./training_chart.mjs";
import { episodeEvaluations, evaluationControls, evaluationSuiteLabel, evaluationLabel, levelRangeControl } from "./evaluation_episode_selection.mjs";

const PELLETS_PER_LEVEL = 244;      // 240 dots + 4 power pellets in every maze (pacman_gym/env.py)
const validPellets = (v) => Number.isFinite(v) && v >= 0 && v <= PELLETS_PER_LEVEL;

// games: [[pellets eaten on level 1, level 2, ...], ...] -> [{level, mean (0..1), reached, cleared}]
export function pelletsByLevel(games) {
  const out = [];
  const top = Math.max(0, ...games.map((g) => g.length));
  for (let k = 0; k < top; k++) {
    const vals = games.map((g) => g[k]).filter(validPellets).map((v) => v / PELLETS_PER_LEVEL);
    if (!vals.length) continue;
    out.push({ level: k + 1, mean: vals.reduce((a, b) => a + b, 0) / vals.length, reached: vals.length, cleared: vals.filter((v) => v >= 1).length });
  }
  return out;
}

export const isPelletLevelComplete = (r) => r.reached > 0 && r.cleared === r.reached;

// Only show 100% when the level is genuinely complete; otherwise increase decimal precision so incomplete levels never round to 100%.
export function formatPelletPct(r, minDecimals = 0) {
  if (isPelletLevelComplete(r)) return `${minDecimals > 0 ? (100).toFixed(minDecimals) : 100}%`;
  const pct = 100 * r.mean;
  for (let d = minDecimals; d <= 3; d++) {
    const s = pct.toFixed(d);
    if (Number(s) < 100) return `${s}%`;
  }
  return `${(Math.floor(pct * 1000) / 1000).toFixed(3)}%`;
}

let current = null;
document.addEventListener("sf:theme", () => {
  if (current && current.host.isConnected) current.draw({ animate: false });
});

async function drawBars(host, rows, n) {
  const Chart = await loadChartJs();
  if (!host.isConnected) return;
  if (!Chart) {
    host.replaceChildren(el("div", { class: "sf-tp-empty" }, "Charts need Chart.js: run python bootstrap.py (it downloads it), then reload this page."));
    return;
  }
  const draw = ({ animate }) => {
    if (current?.chart) current.chart.destroy();
    const c = themeColors();
    const tickFont = { family: c.font, size: 11 };
    const canvas = el("canvas", { role: "img", "aria-label": "Average share of pellets eaten on each level" });
    host.replaceChildren(canvas);
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    const barColor = metricColor("pellets", c.line);
    const completeColor = c.pelletsComplete;
    const completeFill = c.pelletsCompleteFill;
    const completeLabel = c.pelletsCompleteLabel;
    // the average written above each bar
    const valueLabels = {
      id: "sfPelletValues",
      afterDatasetsDraw(ch) {
        const { ctx } = ch;
        ctx.save();
        ctx.font = `600 11.5px ${c.mono}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ch.getDatasetMeta(0).data.forEach((bar, i) => {
          ctx.fillStyle = isPelletLevelComplete(rows[i]) ? completeLabel : c.ink;
          ctx.fillText(formatPelletPct(rows[i], 0), bar.x, bar.y - 5);
        });
        ctx.restore();
      },
    };
    const chart = new Chart(canvas, {
      type: "bar",
      plugins: [valueLabels],
      data: {
        labels: rows.map((r) => `Level ${r.level}`),
        datasets: [{
          data: rows.map((r) => 100 * r.mean),
          backgroundColor: rows.map((r) => rgba(isPelletLevelComplete(r) ? completeFill : barColor, c.barFillAlpha)),
          hoverBackgroundColor: rows.map((r) => rgba(isPelletLevelComplete(r) ? completeFill : barColor, Math.min(1, c.barFillAlpha + 0.14))),
          borderColor: rows.map((r) => rgba(isPelletLevelComplete(r) ? completeColor : barColor, c.barBorderAlpha)),
          borderWidth: { top: 2, left: 1, right: 1, bottom: 0 },
          borderSkipped: "bottom", borderRadius: { topLeft: 4, topRight: 4 }, maxBarThickness: 64, categoryPercentage: 0.72,
        }],
      },
      options: {
        responsive: true, maintainAspectRatio: false, layout: { padding: { top: 20 } },
        animation: animate && !reduce ? { duration: 650, easing: "easeOutQuart" } : false,
        scales: {
          x: { ticks: { color: c.tick, font: tickFont }, grid: { display: false }, border: { color: c.axis } },
          y: {
            min: 0, max: 100, ticks: { color: c.tick, font: tickFont, stepSize: 25, callback: (v) => `${v}%` },
            grid: { color: c.grid, drawTicks: false }, border: { display: false },
            title: { display: true, text: "Pellets eaten (average)", color: c.tick, font: tickFont },
          },
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: c.panel, borderColor: c.panelBorder, borderWidth: 1, padding: 10, cornerRadius: 6, displayColors: false,
            titleColor: c.ink, bodyColor: c.ink, titleFont: { ...tickFont, weight: "600" }, bodyFont: tickFont,
            callbacks: {
              label: (item) => {
                const r = rows[item.dataIndex];
                return [
                  `${formatPelletPct(r, 1)} of pellets eaten on average (${fmtInt(Math.round(r.mean * PELLETS_PER_LEVEL))} of ${PELLETS_PER_LEVEL})`,
                  `${r.reached} of ${n} game${n === 1 ? "" : "s"} reached this level, ${r.cleared} cleared it`,
                ];
              },
            },
          },
        },
      },
    });
    current = { chart, host, draw };
  };
  draw({ animate: true });
}

const modelPrefs = new Map();

// ctx: {compareRun (undefined while loading)}
export function buildPelletLevelSection(ctx) {
  const { compareRun, detail, lineage } = ctx;
  const heading = el("h3", { class: "sf-set-section-title sf-set-section-title-tight" }, "Pellets per Level");
  const section = el("div", { class: "sf-set-section sf-tp-section", id: "sf-model-pellets-level" });

  if (compareRun === undefined || detail === undefined) {
    section.replaceChildren(heading, el("div", { class: "sf-note", style: "margin-top: 8px;" }, "Loading pellet results…"));
    return section;
  }
  const records = episodeEvaluations(detail, compareRun, (g) => Array.isArray(g?.pellets_per_level) && g.pellets_per_level.some(validPellets));
  if (!records.length) {
    section.replaceChildren(heading, el("div", { class: "sf-tp-empty" }, "This model's evaluation didn't record pellets per level, so there is nothing to show."));
    return section;
  }
  const key = detail?.id ?? compareRun?.name;
  const prefs = modelPrefs.get(key) || { suite: null, limit: null, record: null, page: 0 };
  modelPrefs.set(key, prefs);
  const offset = Number.isFinite(lineage?.inherited) ? lineage.inherited : 0;

  const plot = el("div", { class: "sf-tp-plot sf-pl-plot" });
  const help = el("div", { class: "sf-rew-sub sf-tp-help" });
  const notes = el("div", { class: "sf-tp-notes" });

  const controls = evaluationControls(records, detail?.max_episode_steps ?? compareRun?.max_episode_steps, prefs, render, offset);
  const range = levelRangeControl(prefs, render);

  function render() {
    const { record, suite } = controls.update();
    const games = record.suites[suite].map((g) => g.pellets_per_level);
    const n = games.length;
    const rows = pelletsByLevel(games);
    const visible = range.update(rows);
    help.replaceChildren(`Average share of each level's ${PELLETS_PER_LEVEL} pellets eaten, over the test games with recorded pellet counts for that level (${n} game${n === 1 ? "" : "s"}, ${evaluationSuiteLabel(suite)}).`);
    const lines = [
      `${evaluationLabel(record, offset)}. A level counts only for games with recorded pellet counts for that level; hover a bar for the count.`,
      "A game's last level is usually unfinished (it lost its last life or ran out of time), which is why later levels drop below 100%.",
    ];
    if (visible.length < rows.length) lines.push(`Showing levels ${visible[0].level}–${visible.at(-1).level} of ${rows.at(-1).level}.`);
    notes.replaceChildren(...lines.map((t) => el("p", {}, t)));
    drawBars(plot, visible, n).catch((e) => console.error("Pellets per level chart:", e));
  }

  section.replaceChildren(
    el("div", { class: "sf-tp-head" }, heading, el("div", { class: "sf-tp-controls" }, ...controls.fields, range.field)),
    help, plot, notes
  );
  render();
  return section;
}
