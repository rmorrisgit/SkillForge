// Level Progression card of the public Models page: how far the model's test games got in its final evaluation (else its latest one).
// Data: /api/compare's episodes (evals.jsonl): the levels cleared by every test game of that evaluation, per suite.
// "Reached level k" = the share of the suite's games that cleared at least k - 1 levels, so level 1 is always 100%.
// Plain HTML bars (no chart library); nothing is estimated.

import { el } from "./ui.mjs";
import { fmtInt } from "./training_chart.mjs";

const SUITE_LABELS = {
  det_fixed: "Deterministic, fixed start",
  sto_fixed: "Stochastic, fixed start",
  det_noop30: "Deterministic, random start delay",
};
const suiteLabel = (id) => SUITE_LABELS[id] || id;
const isNum = (v) => typeof v === "number" && Number.isFinite(v);

const prefs = { suite: null };

// ctx: {compareRun (undefined while loading), lineage}
export function buildLevelProgressSection(ctx) {
  const { compareRun, lineage } = ctx;
  const heading = el("h3", { class: "sf-set-section-title sf-set-section-title-tight" }, "Level Progression");
  const section = el("div", { class: "sf-set-section sf-tp-section", id: "sf-model-level-progress" });
  const offset = isNum(lineage?.inherited) ? lineage.inherited : 0;

  if (compareRun === undefined) {
    section.replaceChildren(heading, el("div", { class: "sf-note", style: "margin-top: 8px;" }, "Loading level progression…"));
    return section;
  }
  const ev = compareRun?.episodes;
  const bySuite = {};
  for (const [name, games] of Object.entries(ev?.suites || {})) {
    const levels = (Array.isArray(games) ? games : []).map((g) => g?.levels_cleared).filter(isNum);
    if (levels.length) bySuite[name] = levels;
  }
  const suites = Object.keys(bySuite);
  if (!suites.length) {
    section.replaceChildren(heading, el("div", { class: "sf-tp-empty" }, "No per-game evaluation results were recorded for this model, so there is no level progression to show."));
    return section;
  }

  const suiteSel = el("select", { class: "sf-select sf-tp-select", "aria-label": "Evaluation suite" },
    suites.map((s) => el("option", { value: s }, suiteLabel(s))));
  const bars = el("div", { class: "sf-lp-bars", role: "list" });
  const help = el("div", { class: "sf-rew-sub sf-tp-help" });
  const notes = el("div", { class: "sf-tp-notes" });
  const rowsByLevel = new Map();       // level -> row parts: kept so bar widths animate when the suite changes
  const which = `${ev.label === "final" ? "Final model" : "Latest evaluation"}${isNum(ev.timesteps) ? ` · ${fmtInt(offset + ev.timesteps)} ${offset > 0 ? "cumulative PPO steps" : "PPO steps"}` : ""}`;

  const render = () => {
    const suite = prefs.suite && suites.includes(prefs.suite) ? prefs.suite : suites.includes("sto_fixed") ? "sto_fixed" : suites[0];
    suiteSel.value = suite;
    const games = bySuite[suite];
    const n = games.length;
    const top = Math.max(1, Math.min(99, Math.max(...games) + 1));   // up to the furthest level this suite's games reached
    for (const [k, r] of rowsByLevel) if (k > top) { r.row.remove(); rowsByLevel.delete(k); }

    for (let k = 1; k <= top; k++) {
      const count = games.filter((g) => g >= k - 1).length;
      const share = count / n;
      let r = rowsByLevel.get(k);
      const fresh = !r;
      if (!r) {
        const fill = el("span", { class: "sf-lp-fill" });
        const value = el("span", { class: "sf-lp-value" });
        const countEl = el("span", { class: "sf-lp-count" });
        const row = el("div", { class: "sf-lp-row", role: "listitem" },
          el("span", { class: "sf-lp-label" }, `Level ${k}`), el("span", { class: "sf-lp-track" }, fill), value, countEl);
        r = { row, fill, value, count: countEl };
        rowsByLevel.set(k, r);
        bars.append(row);
      }
      const width = `${(100 * share).toFixed(2)}%`;
      if (fresh) requestAnimationFrame(() => requestAnimationFrame(() => { r.fill.style.width = width; }));   // grow in from 0
      else r.fill.style.width = width;
      r.value.textContent = `${Math.round(100 * share)}%`;
      r.count.textContent = `${count}/${n}`;
      r.row.title = `${count} of ${n} test game${n === 1 ? "" : "s"} reached level ${k}`;
      r.row.classList.toggle("zero", count === 0);
    }

    const mean = games.reduce((a, b) => a + b, 0) / n;
    const best = Math.max(...games);
    help.replaceChildren(`How far the test games got: the share of the ${n} game${n === 1 ? "" : "s"} that reached each level (${suiteLabel(suite)}).`);
    const lines = [`${which}. Mean levels cleared ${mean.toFixed(2)}, best game cleared ${best} level${best === 1 ? "" : "s"}.`];
    if (n === 1) lines.push("This suite plays a single game, so each level is either 0% or 100%.");
    notes.replaceChildren(...lines.map((t) => el("p", {}, t)));
  };

  suiteSel.addEventListener("change", () => { prefs.suite = suiteSel.value; render(); });

  section.replaceChildren(
    el("div", { class: "sf-tp-head" }, heading, el("div", { class: "sf-tp-controls" },
      el("label", { class: "sf-tp-field" }, el("span", {}, "Suite"), suiteSel))),
    help,
    bars,
    notes
  );
  render();
  return section;
}
