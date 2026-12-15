// Pellets per Level card of the public Models page: for each level, the average share of its 244 pellets the model ate,
// over the final evaluation's test games that reached that level (a game's last level is usually unfinished: it died or ran out of time).
// Data: /api/compare's episodes.suites[suite][i].pellets_per_level (evals.jsonl). Nothing is estimated.

import { el } from "./ui.mjs";
import { fmtInt, loadChartJs, rgba, themeColors } from "./training_chart.mjs";

const PELLETS_PER_LEVEL = 244;      // 240 dots + 4 power pellets in every maze (pacman_gym/env.py)
const SUITE_LABELS = {
  det_fixed: "Deterministic, fixed start",
  sto_fixed: "Stochastic, fixed start",
  det_noop30: "Deterministic, random start delay",
};
const suiteLabel = (id) => SUITE_LABELS[id] || id;
const isNum = (v) => typeof v === "number" && Number.isFinite(v);

// games: [[pellets eaten on level 1, level 2, ...], ...] -> [{level, mean (0..1), reached, cleared}]
export function pelletsByLevel(games) {
  const out = [];
  const top = Math.max(0, ...games.map((g) => g.length));
  for (let k = 0; k < top; k++) {
    const vals = games.filter((g) => g.length > k).map((g) => Math.min(1, g[k] / PELLETS_PER_LEVEL));
    out.push({ level: k + 1, mean: vals.reduce((a, b) => a + b, 0) / vals.length, reached: vals.length, cleared: vals.filter((v) => v >= 1).length });
  }
  return out;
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
    const fill = (ctx) => {
      const a = ctx.chart.chartArea;
      if (!a) return rgba(c.line, 0.8);
      const g = ctx.chart.ctx.createLinearGradient(0, a.bottom, 0, a.top);
      g.addColorStop(0, rgba(c.line, 0.35));
      g.addColorStop(1, rgba(c.line, 0.95));
      return g;
    };
    // the average written above each bar
    const valueLabels = {
      id: "sfPelletValues",
      afterDatasetsDraw(ch) {
        const { ctx } = ch;
        ctx.save();
        ctx.font = `600 12px ${c.font}`;
        ctx.fillStyle = c.ink;
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ch.getDatasetMeta(0).data.forEach((bar, i) => ctx.fillText(`${Math.round(100 * rows[i].mean)}%`, bar.x, bar.y - 5));
        ctx.restore();
      },
    };
    const chart = new Chart(canvas, {
      type: "bar",
      plugins: [valueLabels],
      data: {
        labels: rows.map((r) => `Level ${r.level}`),
        datasets: [{
          data: rows.map((r) => 100 * r.mean), backgroundColor: fill, borderColor: c.line, borderWidth: { top: 2 },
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
                  `${(100 * r.mean).toFixed(1)}% of pellets eaten on average (${fmtInt(Math.round(r.mean * PELLETS_PER_LEVEL))} of ${PELLETS_PER_LEVEL})`,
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

const prefs = { suite: null };

// ctx: {compareRun (undefined while loading)}
export function buildPelletLevelSection(ctx) {
  const { compareRun } = ctx;
  const heading = el("h3", { class: "sf-set-section-title sf-set-section-title-tight" }, "Pellets per Level");
  const section = el("div", { class: "sf-set-section sf-tp-section", id: "sf-model-pellets-level" });

  if (compareRun === undefined) {
    section.replaceChildren(heading, el("div", { class: "sf-note", style: "margin-top: 8px;" }, "Loading pellet results…"));
    return section;
  }
  const ev = compareRun?.episodes;
  const bySuite = {};
  for (const [name, games] of Object.entries(ev?.suites || {})) {
    const lists = (Array.isArray(games) ? games : [])
      .map((g) => (Array.isArray(g?.pellets_per_level) ? g.pellets_per_level.filter(isNum) : null))
      .filter((g) => g && g.length);
    if (lists.length) bySuite[name] = lists;
  }
  const suites = Object.keys(bySuite);
  if (!suites.length) {
    section.replaceChildren(heading, el("div", { class: "sf-tp-empty" }, "This model's evaluation didn't record pellets per level, so there is nothing to show."));
    return section;
  }

  const suiteSel = el("select", { class: "sf-select sf-tp-select", "aria-label": "Evaluation suite" },
    suites.map((s) => el("option", { value: s }, suiteLabel(s))));
  const plot = el("div", { class: "sf-tp-plot sf-pl-plot" });
  const help = el("div", { class: "sf-rew-sub sf-tp-help" });
  const notes = el("div", { class: "sf-tp-notes" });

  const render = () => {
    const suite = prefs.suite && suites.includes(prefs.suite) ? prefs.suite : suites.includes("sto_fixed") ? "sto_fixed" : suites[0];
    suiteSel.value = suite;
    const games = bySuite[suite];
    const n = games.length;
    const rows = pelletsByLevel(games);
    help.replaceChildren(`Average share of each level's ${PELLETS_PER_LEVEL} pellets eaten, over the test games that reached that level (${n} game${n === 1 ? "" : "s"} played, ${suiteLabel(suite)}).`);
    const lines = [
      `${ev.label === "final" ? "Final model" : "Latest evaluation"}. A level counts only for games that reached it, so later levels average fewer games; hover a bar for the count.`,
      "A game's last level is usually unfinished (it lost its last life or ran out of time), which is why later levels drop below 100%.",
    ];
    notes.replaceChildren(...lines.map((t) => el("p", {}, t)));
    drawBars(plot, rows, n).catch((e) => console.error("Pellets per level chart:", e));
  };

  suiteSel.addEventListener("change", () => { prefs.suite = suiteSel.value; render(); });

  section.replaceChildren(
    el("div", { class: "sf-tp-head" }, heading, el("div", { class: "sf-tp-controls" },
      el("label", { class: "sf-tp-field" }, el("span", {}, "Suite"), suiteSel))),
    help, plot, notes
  );
  render();
  return section;
}
