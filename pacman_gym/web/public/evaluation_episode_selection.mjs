// Shared selection of one saved evaluation and suite for the per-level charts.
import { el } from "./ui.mjs";
import { fmtInt } from "./training_chart.mjs";

const SUITES = {
  det_fixed: "Deterministic, fixed start",
  sto_fixed: "Stochastic, fixed start",
  det_noop30: "Deterministic, random start delay",
};
export const evaluationSuiteLabel = (id) => SUITES[id] || id;
export const levelPageSize = 12;

export function episodeEvaluations(detail, compareRun, usable) {
  const last = compareRun?.episodes;
  const records = detail?.episode_history?.length ? detail.episode_history : last?.suites ? [{
    id: "latest", source: "periodic", label: last.label, timesteps: last.timesteps,
    max_episode_steps: detail?.max_episode_steps ?? compareRun?.max_episode_steps ?? null, suites: last.suites,
  }] : [];
  return records.map((r) => ({ ...r, suites: Object.fromEntries(Object.entries(r.suites || {})
    .map(([name, games]) => [name, Array.isArray(games) ? games.filter(usable) : []])
    .filter(([, games]) => games.length)) })).filter((r) => Object.keys(r.suites).length);
}

export function evaluationLabel(record, offset = 0) {
  const label = record.label === "final" ? "Final model" : record.label ? `Checkpoint ${record.label}` : "Evaluation";
  const steps = Number.isFinite(record.timesteps) ? ` · ${fmtInt(offset + record.timesteps)} ${offset > 0 ? "cumulative PPO steps" : "PPO steps"}` : "";
  return label + steps + (record.source === "standalone" ? ` · ${record.created || record.file || "standalone"}` : "");
}

const limitKey = (r) => String(r.max_episode_steps ?? "unknown");
export function preferredEvaluation(records, configuredLimit, prefs) {
  const limits = [...new Set(records.map(limitKey))].sort((a, b) => Number(a) - Number(b));
  const limit = limits.includes(prefs.limit) ? prefs.limit : limits.includes(String(configuredLimit)) ? String(configuredLimit) : limits[0];
  const choices = records.filter((r) => limitKey(r) === limit);
  const record = choices.find((r) => r.id === prefs.record)
    || [...choices].reverse().find((r) => r.source === "periodic" && r.label === "final") || choices.at(-1);
  const suites = Object.keys(record?.suites || {});
  const suite = suites.includes(prefs.suite) ? prefs.suite : suites.includes("sto_fixed") ? "sto_fixed" : suites[0];
  return { limits, limit, choices, record, suites, suite };
}

export function chartSelect(label, options) {
  const select = el("select", { class: "sf-select sf-tp-select", "aria-label": label },
    options.map(([value, title]) => el("option", { value }, title)));
  return { select, field: el("label", { class: "sf-tp-field sf-tp-data-field" }, el("span", {}, label), select) };
}

export function evaluationControls(records, configuredLimit, prefs, onChange, offset = 0) {
  const limitSel = chartSelect("Episode limit", []);
  const recordSel = chartSelect("Evaluation", []);
  const suiteSel = chartSelect("Suite", []);
  const update = () => {
    const s = preferredEvaluation(records, configuredLimit, prefs);
    const options = (select, values, selected) => {
      select.replaceChildren(...values.map(([value, title]) => el("option", { value }, title)));
      select.value = selected;
    };
    options(limitSel.select, s.limits.map((v) => [v, v === "unknown" ? "Unknown" : `${fmtInt(Number(v))} steps`]), s.limit);
    options(recordSel.select, s.choices.map((r) => [r.id, evaluationLabel(r, offset)]), s.record.id);
    options(suiteSel.select, s.suites.map((name) => [name, evaluationSuiteLabel(name)]), s.suite);
    prefs.limit = s.limit; prefs.record = s.record.id; prefs.suite = s.suite;
    return s;
  };
  limitSel.select.addEventListener("change", () => { prefs.limit = limitSel.select.value; prefs.record = null; prefs.page = 0; onChange(); });
  recordSel.select.addEventListener("change", () => { prefs.record = recordSel.select.value; prefs.page = 0; onChange(); });
  suiteSel.select.addEventListener("change", () => { prefs.suite = suiteSel.select.value; prefs.page = 0; onChange(); });
  return { fields: [limitSel.field, recordSel.field, suiteSel.field], update };
}

export function levelPage(rows, page = 0) {
  const last = Math.max(0, Math.ceil(rows.length / levelPageSize) - 1);
  const index = Math.max(0, Math.min(last, page || 0));
  const options = Array.from({ length: last + 1 }, (_, i) => {
    const first = rows[i * levelPageSize]?.level;
    const end = rows[Math.min(rows.length, (i + 1) * levelPageSize) - 1]?.level;
    return [String(i), first === end ? String(first) : `${first}–${end}`];
  });
  return { index, options, rows: rows.slice(index * levelPageSize, (index + 1) * levelPageSize) };
}

export function levelRangeControl(prefs, onChange) {
  const control = chartSelect("Levels", []);
  control.select.addEventListener("change", () => { prefs.page = Number(control.select.value); onChange(); });
  return { field: control.field, update(rows) {
    const page = levelPage(rows, prefs.page);
    control.field.hidden = page.options.length <= 1;
    control.select.replaceChildren(...page.options.map(([value, title]) => el("option", { value }, title)));
    control.select.value = String(page.index);
    prefs.page = page.index;
    return page.rows;
  } };
}
