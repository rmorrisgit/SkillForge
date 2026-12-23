// Level Progression card: how far the test games got in one selected saved evaluation.
// "Reached level k" = the share of the suite's games that cleared at least k - 1 levels, so level 1 is always 100%.
// Plain HTML bars (no chart library); nothing is estimated.

import { el } from "./ui.mjs";
import { fmtInt } from "./training_chart.mjs";
import { episodeEvaluations, evaluationControls, evaluationSuiteLabel, evaluationLabel, levelRangeControl } from "./evaluation_episode_selection.mjs";

const modelPrefs = new Map();

export function levelsReached(games) {
  const top = Math.max(0, ...games) + 1;
  return Array.from({ length: top }, (_, i) => ({ level: i + 1, count: games.filter((g) => g >= i).length }));
}

// ctx: {compareRun (undefined while loading), lineage}
export function buildLevelProgressSection(ctx) {
  const { compareRun, detail, lineage } = ctx;
  const heading = el("h3", { class: "sf-set-section-title sf-set-section-title-tight" }, "Level Progression");
  const section = el("div", { class: "sf-set-section sf-tp-section", id: "sf-model-level-progress" });
  if (compareRun === undefined || detail === undefined) {
    section.replaceChildren(heading, el("div", { class: "sf-note", style: "margin-top: 8px;" }, "Loading level progression…"));
    return section;
  }
  const records = episodeEvaluations(detail, compareRun, (g) => Number.isInteger(g?.levels_cleared) && g.levels_cleared >= 0);
  if (!records.length) {
    section.replaceChildren(heading, el("div", { class: "sf-tp-empty" }, "No per-game evaluation results were recorded for this model, so there is no level progression to show."));
    return section;
  }
  const key = detail?.id ?? compareRun?.name;
  const prefs = modelPrefs.get(key) || { suite: null, limit: null, record: null, page: 0 };
  modelPrefs.set(key, prefs);
  const offset = Number.isFinite(lineage?.inherited) ? lineage.inherited : 0;

  const bars = el("div", { class: "sf-lp-bars", role: "list" });
  const help = el("div", { class: "sf-rew-sub sf-tp-help" });
  const notes = el("div", { class: "sf-tp-notes" });
  const rowsByLevel = new Map();       // level -> row parts: kept so bar widths animate when the suite changes
  const controls = evaluationControls(records, detail?.max_episode_steps ?? compareRun?.max_episode_steps, prefs, render, offset);
  const range = levelRangeControl(prefs, render);

  function render() {
    const { record, suite } = controls.update();
    const games = record.suites[suite].map((g) => g.levels_cleared);
    const n = games.length;
    const allRows = levelsReached(games);
    const visible = range.update(allRows);
    const shown = new Set(visible.map((r) => r.level));
    for (const [k, r] of rowsByLevel) if (!shown.has(k)) { r.row.remove(); rowsByLevel.delete(k); }

    for (const { level: k, count } of visible) {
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
    help.replaceChildren(`How far the test games got: the share of the ${n} game${n === 1 ? "" : "s"} that reached each level (${evaluationSuiteLabel(suite)}).`);
    const lines = [`${evaluationLabel(record, offset)}. Mean levels cleared ${mean.toFixed(2)}, best game cleared ${best} level${best === 1 ? "" : "s"}.`];
    if (visible.length < allRows.length) lines.push(`Showing levels ${fmtInt(visible[0].level)}–${fmtInt(visible.at(-1).level)} of ${fmtInt(allRows.length)} reached.`);
    if (n === 1) lines.push("This suite plays a single game, so each level is either 0% or 100%.");
    notes.replaceChildren(...lines.map((t) => el("p", {}, t)));
  }

  section.replaceChildren(
    el("div", { class: "sf-tp-head" }, heading, el("div", { class: "sf-tp-controls" }, ...controls.fields, range.field)),
    help,
    bars,
    notes
  );
  render();
  return section;
}
