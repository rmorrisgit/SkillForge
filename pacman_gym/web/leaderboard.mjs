// SkillForge full-width arcade leaderboard (pacman_gym/web/leaderboard.mjs).
// Reuses the exact same read-only Lab endpoints (/api/library, /api/compare, /api/games/<run>) and ranking definitions as the Lab's
// Overview leaderboard (lab/static/overview.js), with a graceful standalone fallback from the loaded replay files when no Lab server is present.
// Strictly separates:
//   - Aggregate evaluations (multi-episode suite summaries) vs Individual recorded replays (single episodes)
//   - Cumulative PPO steps vs Current-run steps (never guessing when lineage is incomplete or unrecorded)
// Pure DOM (textContent only for all external/recorded strings); no dependencies.
import { formatClock, replayVariant, replayLineage, replayEngineMode, TICKS_PER_SECOND } from "./activity.mjs";
import { catalogueRecordings, recordingRef, replayWatchHref, sameCheckpoint } from "./public/replay_catalogue.mjs";
import { formatObjectiveLabel, modelDisplayName, canonicalReplayRun, publicModels } from "./public/model_info.mjs";

const LB_STORE = "sf.viewer.leaderboard.v1";
const PAGE_SIZES = [5, 10];
const NR = "not recorded";

// display names of the evaluation suites (the recorded ids stay in tooltips)
const SUITE_LABELS = {
    det_fixed: "Deterministic · Fixed start",
    det_noop30: "Deterministic · Variable start",
    sto_fixed: "Stochastic · Fixed start",
};
export const suiteLabel = (s) => SUITE_LABELS[s] || s;
const ALL_SUITES = "*";                           // the Aggregate view's "All suites" choice

const MODEL_VARIANTS = [
    ["standard", "Standard PPO"],
    ["skill_aware", "Skill-aware PPO"],
    ["hybrid_single_step", "Single-step Hybrid PPO"],
    ["hybrid_multi_step", "Multi-step Hybrid PPO"],
];

export const SORTS = {
    score_max: { label: "Highest score", a: (r) => r.scoreMax, g: (r) => r.score, dir: "desc" },
    score_mean: { label: "Average score", a: (r) => r.score, dir: "desc" },
    pellets: { label: "Most pellets", a: (r) => r.pellets, g: (r) => r.pellets, dir: "desc" },
    level: { label: "Highest level reached", a: (r) => r.levelsMax, g: (r) => r.levels, dir: "desc" },
    completion: { label: "Level completion rate", a: (r) => r.completion, dir: "desc" },
    fastest: { label: "Fastest completion", a: (r) => r.fastest, g: (r) => r.fastest, dir: "asc" },
    survival: { label: "Survival (fewest deaths)", a: (r) => r.deaths, g: (r) => r.deaths, dir: "asc", tie: (r) => r.steps },
};

const num = (v) => (typeof v === "number" && Number.isFinite(v) ? v : null);
const fmtInt = (v) => (num(v) === null ? "—" : Math.round(v).toLocaleString("en-US"));
const fmtNum = (v, d = 1) => (num(v) === null ? "—" : Number(v).toFixed(d));
const fmtPct = (v, d = 0) => (num(v) === null ? "—" : `${(100 * v).toFixed(d)}%`);
const fmtStepsShort = (v) => {
    if (num(v) === null) return "—";
    if (v >= 1e6) return `${Number((v / 1e6).toFixed(2))}M`;
    if (v >= 1e3) return `${(v / 1e3).toFixed(v >= 1e5 || v % 1e3 === 0 ? 0 : 1).replace(/\.0$/, "")}k`;
    return String(Math.round(v));
};
const fmtTicksClock = (ticks) => {
    if (num(ticks) === null) return "—";
    return formatClock(ticks / TICKS_PER_SECOND, ticks / TICKS_PER_SECOND >= 3600);
};
const objectiveLabel = formatObjectiveLabel;

export function selectAggregateReplay(replays, row) {
    const matches = (replays || []).filter((x) => sameCheckpoint(x, row));
    if (!matches.length) return null;
    let best = matches[0], bestScore = num(best.outcome?.score) ?? -Infinity;
    for (let i = 1; i < matches.length; i++) {
        const s = num(matches[i].outcome?.score) ?? -Infinity;
        if (s > bestScore) { best = matches[i]; bestScore = s; }
    }
    return best;
}

export function replayTooltip(rep, row = null) {
    if (!rep) return "";
    const parts = [];
    const total = num(rep.of) ?? num(row?.episodes);
    const ep = num(rep.episode);
    if (ep !== null) parts.push(total !== null ? `Game ${ep + 1} of ${total}` : `Episode ${ep}`);
    const repScore = num(rep.outcome?.score);
    const bestScore = row?.kind === "aggregate" ? num(row.scoreMax) : null;
    const differsFromBest = repScore !== null && bestScore !== null && repScore !== bestScore;
    const rank = num(rep.rank);
    if (!differsFromBest && rank !== null && (rank !== 1 || bestScore === null || repScore === bestScore)) {
        parts.push(`Rank ${rank} by score`);
    }
    if (repScore !== null) parts.push(`Score ${fmtInt(repScore)}`);
    if (differsFromBest) parts.push(`Suite best ${fmtInt(bestScore)}`);
    return parts.length ? parts.join(" · ") : (rep.title || `Watch ${rep.file}`);
}

function el(tag, attrs, ...kids) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
        if (v === null || v === undefined || v === false) continue;
        if (k === "class") n.className = v;
        else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
        else n.setAttribute(k, v === true ? "" : String(v));
    }
    for (const c of kids.flat()) {
        if (c !== null && c !== undefined && c !== false) n.append(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return n;
}

function entryKey(e) { return e.source === "local" ? e.name : e.id; }

function policyLabel(e) {
    const c = e?.classification;
    if (c?.label) return c.label;
    const map = { standard: "Standard PPO", skill_aware: "Skill-aware PPO", hybrid_single_step: "Single-step Hybrid PPO", hybrid_multi_step: "Multi-step Hybrid PPO" };
    return map[c?.variant] || "Standard PPO";
}

function entryEngineMode(e, replay = null) {
    if (replay?.engine?.collision_mode) return replay.engine.collision_mode;
    if (e?.collision_mode === "strict") return "strict";
    if (e?.provenance?.engine?.collision_mode === "strict") return "strict";
    return "legacy";
}

export function normalizeLineage(e, replay = null, at = null) {
    const rx = replay?.experiment;
    const st = replay?.training || {};
    const lin = replay ? rx?.lineage : e?.lineage;
    const current = replay ? num(rx?.checkpoint_timesteps) ?? num(replay.timesteps) ?? num(st.timesteps) ?? num(lin?.current_ppo_steps)
        : num(at) ?? num(lin?.current_ppo_steps) ?? num(e?.timesteps_done);
    const owner = replay?.classification ? e?.lineage : null;
    const status = lin?.status ?? st.lineage_status ?? rx?.lineage_status ?? owner?.status ?? null;
    const inherited = num(lin?.inherited_ppo_steps) ?? num(st.inherited_ppo_steps) ?? num(rx?.inherited_ppo_steps) ?? num(owner?.inherited_ppo_steps);
    const recorded = num(lin?.cumulative_ppo_steps) ?? num(st.cumulative_ppo_steps) ?? num(rx?.cumulative_ppo_steps);
    const cumulative = current !== null && inherited !== null && status === "complete" && (!replay || recorded === null || recorded === current + inherited)
        ? current + inherited : null;
    const verified = status === "complete" && cumulative !== null && inherited !== null;
    const hasInherited = verified && inherited > 0;
    const incomplete = status != null && !verified;
    const bcSamples = num(lin?.bc_samples) ?? num(lin?.behaviour_cloning?.total_samples) ?? num(owner?.bc_samples);
    const reasons = Array.isArray(lin?.unknown_reasons) ? lin.unknown_reasons : [];
    return { current, inherited, cumulative, status, verified, hasInherited, incomplete, bcSamples, reasons };
}

export function aggregateRow(e, c, suite) {
    const fe = c?.summary?.final_eval?.[suite];
    // the evaluated run's own engine (/api/compare reads it from the run's config), else the Library entry's
    const engineMode = c?.collision_mode === "strict" ? "strict" : entryEngineMode(e);
    const lineage = normalizeLineage(e, null, c?.summary?.total_timesteps);
    const base = {
        rowId: `agg:${entryKey(e)}:${suite}`,
        kind: "aggregate", e, c, suite, engineMode, lineage,
        evalHash: c?.eval_hash || e?.hashes?.evaluation || e?.hashes?.stored_evaluation || null,
    };
    if (fe) {
        const clear = fe.first_level_clear_ticks;
        return {
            ...base, source: "final", at: num(c.summary.total_timesteps), episodes: num(fe.episodes), checkpoint: "final",
            score: num(fe.score?.mean), scoreMax: num(fe.score?.max),
            pellets: num(fe.first_level_fraction?.mean), pelletsMax: num(fe.first_level_fraction?.max),
            levelsMax: num(fe.levels_cleared?.max), completion: num(fe.completion_rate),
            fastest: clear ? num(clear.min) : null, deaths: num(fe.deaths?.mean), steps: num(fe.steps?.mean),
        };
    }
    const rows = c?.history?.rows || [];
    const last = rows[rows.length - 1];
    if (last && num(last[`${suite}_score`]) !== null) {
        const label = String(last.label ?? "");
        return {
            ...base, source: "latest", at: num(last.timesteps), lineage: normalizeLineage(e, null, last.timesteps), episodes: null,
            checkpoint: /^\d+$/.test(label) ? Number(label) : label || null,
            score: num(last[`${suite}_score`]), scoreMax: num(last[`${suite}_score_max`]),
            pellets: num(last[`${suite}_first_level_fraction`]), pelletsMax: num(last[`${suite}_first_level_fraction_max`]),
            levelsMax: null, completion: num(last[`${suite}_completion_rate`]),
            fastest: num(last[`${suite}_first_level_clear_ticks_min`]), deaths: num(last[`${suite}_deaths`]), steps: num(last[`${suite}_steps`]),
        };
    }
    // fallback: embedded replay aggregate evaluation (e.g. standalone mode without Lab /api/compare)
    const embeddedReplay = (e.replays || []).filter(r => r.experiment?.aggregate?.suite === suite)
        .sort((a, b) => (b.experiment.aggregate.timesteps ?? 0) - (a.experiment.aggregate.timesteps ?? 0))[0];
    const emb = embeddedReplay?.experiment?.aggregate;
    if (emb) {
        return {
            ...base, source: emb.label === "final" ? "final" : "checkpoint", at: num(emb.timesteps), lineage: normalizeLineage(e, embeddedReplay),
            evalHash: emb.eval_hash || base.evalHash,
            episodes: num(emb.episodes), checkpoint: emb.label === "final" ? "final" : (/^\d+$/.test(String(emb.label)) ? Number(emb.label) : null),
            score: num(emb.score_mean), scoreMax: num(emb.score_max),
            pellets: num(emb.first_level_fraction_mean), pelletsMax: num(emb.first_level_fraction_max),
            levelsMax: num(emb.levels_cleared_max), completion: num(emb.completion_rate),
            fastest: num(emb.first_level_clear_ticks_min), deaths: num(emb.deaths_mean), steps: num(emb.steps_mean),
        };
    }
    return null;
}

function gameRowsFor(e) {
    const out = [];
    for (const r of e.replays || []) {
        const o = r.outcome || {};
        const ticks = (o.level_clear_ticks || []).filter((t) => num(t) !== null);
        const maxSteps = num(r.max_episode_steps) ?? num(r.engine?.max_episode_steps);
        const cfgSteps = num(r.configured_max_episode_steps) ?? num(e.max_episode_steps);
        const ext = Boolean(r.extended_evaluation || (maxSteps !== null && cfgSteps !== null && maxSteps !== cfgSteps));
        out.push({
            rowId: `rep:${recordingRef(r, e)?.recording_id}`,
            kind: "game", e, suite: r.suite || null, checkpoint: r.checkpoint ?? null, episode: r.episode ?? null,
            recording: recordingRef(r, e), termination: o.termination_reason || (o.terminated ? "game_over" : o.truncated ? "truncated" : null),
            maxEpisodeSteps: maxSteps, configuredMaxEpisodeSteps: cfgSteps, extendedEvaluation: ext,
            engineMode: entryEngineMode(e, r), lineage: normalizeLineage(e, r),
            evalHash: r.eval_hash || e?.hashes?.evaluation || null,
            score: num(o.score), pellets: num(o.pellets_total), levels: num(o.levels_cleared),
            fastest: ticks.length ? Math.min(...ticks) : null, deaths: num(o.deaths), steps: num(o.steps),
        });
    }
    return out;
}

// Builds synthetic Library-shaped entries directly from replay files (standalone mode with no Lab server).
function entriesFromReplays(listEntries, replayDataMap) {
    const byRun = new Map();
    for (const item of listEntries || []) {
        const data = replayDataMap.get(item.recording_id);
        if (!data) continue;
        const s = data.source || {}, o = data.outcome || {};
        const run = canonicalReplayRun(data) || item.file.replace(/\.json$/, "");
        const variant = replayVariant(data);
        const lin = replayLineage(data);
        const cm = replayEngineMode(data);
        const pellets = Array.isArray(o.pellets_per_level) ? o.pellets_per_level : [];
        const maxSteps = num(s.max_episode_steps) ?? num(data.engine?.max_episode_steps);
        const cfgSteps = num(s.configured_max_episode_steps) ?? num(data.experiment?.evaluation?.configured_max_episode_steps) ?? num(data.experiment?.config?.env?.max_episode_steps);
        const extended = Boolean(s.extended_evaluation || data.experiment?.evaluation?.extended || (maxSteps !== null && cfgSteps !== null && maxSteps !== cfgSteps));
        const replayObj = {
            ...item, file: item.file, title: data.title || item.title || item.file, url: `/?replay=${encodeURIComponent(item.file)}`,
            training: s.training || null,
            checkpoint: s.checkpoint ?? null, timesteps: lin.current, suite: s.suite ?? null,
            episode: s.episode ?? null, eval_hash: s.eval_hash ?? null, engine: data.engine || null,
            max_episode_steps: maxSteps, configured_max_episode_steps: cfgSteps, extended_evaluation: extended,
            experiment: data.experiment ? {
                aggregate: data.experiment.evaluation?.aggregate || null,
                trained_timesteps: data.experiment.training?.trained_timesteps ?? lin.current,
                inherited_ppo_steps: lin.inherited, cumulative_ppo_steps: lin.cumulative, lineage_status: lin.status,
                lineage: data.experiment.lineage || null,
            } : null,
            outcome: {
                score: o.score, levels_cleared: o.levels_cleared, level_clear_ticks: o.level_clear_ticks || [],
                pellets_total: Array.isArray(o.pellets_per_level) ? pellets.reduce((a, b) => a + (num(b) || 0), 0) : null, deaths: o.deaths, steps: o.steps,
                terminated: o.terminated, truncated: o.truncated, termination_reason: o.termination_reason || (o.terminated ? "game_over" : o.truncated ? (o.steps === data.engine?.max_episode_steps ? "time_limit" : "truncated") : null),
            },
        };
        if (!byRun.has(run)) {
            byRun.set(run, {
                id: `replay:${run}`, name: run, source: item.local ? "local" : "bundled", status: "finished",
                objective: s.objective || s.training?.objective || null,
                training_budget: data.experiment?.training?.requested_budget ?? lin.current,
                timesteps_done: lin.current, collision_mode: cm,
                classification: { variant: variant.variant, policy: variant.executesCapabilities ? "hybrid" : "standard", label: variant.label },
                hashes: { evaluation: s.eval_hash || null },
                lineage: lin.status ? {
                    status: lin.status, current_ppo_steps: lin.current, inherited_ppo_steps: lin.inherited,
                    cumulative_ppo_steps: lin.cumulative, bc_samples: lin.bcSamples, unknown_reasons: lin.reasons,
                } : null,
                replays: [],
            });
        }
        const entry = byRun.get(run);
        if (cm === "strict") entry.collision_mode = "strict";
        entry.replays.push(replayObj);
    }
    return [...byRun.values()];
}

export function mountLeaderboard(host, opts = {}) {
    // A recorded game opens in the shared viewer. Model links point to the public Models page.
    const { hasLab = false, initialEntries = null, onWatchRecording = null, getPlayback = () => ({}) } = opts;
    const saved = (() => { try { return JSON.parse(localStorage.getItem(LB_STORE)) || {}; } catch { return {}; } })();
    const state = {
        view: "games",          // always opens on Individual Replays (the Aggregate Evaluations tab is one click away)
        sort: SORTS[saved.sort] ? saved.sort : "score_max",
        suite: saved.suite ?? "",
        objective: saved.objective ?? "",
        type: saved.type ?? "",
        pageSize: PAGE_SIZES.includes(saved.pageSize) ? saved.pageSize : 10,
        search: "",
    };
    const lb = { entries: [], compare: {}, page: 0, loaded: false, error: null };

    host.replaceChildren();
    const head = el("div", { class: "lb-head" },
        el("div", { class: "lb-title-group" },
            el("h2", { class: "lb-title" }, "Leaderboard"),
        ),
        el("div", { class: "lb-view-tabs", role: "tablist", "aria-label": "Leaderboard view" },
            el("button", { type: "button", id: "sfv-lb-tab-agg", "data-view": "aggregate", role: "tab" }, "Aggregate Evaluations"),
            el("button", { type: "button", id: "sfv-lb-tab-games", "data-view": "games", role: "tab" }, "Individual Replays"),
        ),
    );
    const filters = el("div", { class: "lb-filters" },
        el("label", { class: "lb-f" }, el("span", {}, "Sort"), el("select", { id: "sfv-lb-sort" },
            ...Object.entries(SORTS).map(([k, v]) => el("option", { value: k }, v.label)))),
        el("label", { class: "lb-f" }, el("span", {}, "Suite"), el("select", { id: "sfv-lb-suite" })),
        el("label", { class: "lb-f" }, el("span", {}, "Policy"), el("select", { id: "sfv-lb-type" })),
        el("label", { class: "lb-f" }, el("span", {}, "Objective"), el("select", { id: "sfv-lb-objective" })),
        el("label", { class: "lb-f lb-f-search" }, el("span", {}, "Filter"), el("input", { id: "sfv-lb-search", type: "search", placeholder: "model name…" })),
    );
    const note = el("div", { class: "lb-note", id: "sfv-lb-note" }, "");
    const warn = el("div", { class: "lb-warn", id: "sfv-lb-warn", hidden: true }, "");
    const table = el("table", { class: "lb-table", id: "sfv-lb-table" });
    const tableWrap = el("div", { class: "lb-table-wrap" }, table);
    const foot = el("div", { class: "lb-foot lb-pager", id: "sfv-lb-pager" },
        el("label", { class: "lb-f lb-page-size" }, el("span", {}, "Per page"), el("select", { id: "sfv-lb-page-size" },
            ...PAGE_SIZES.map((n) => el("option", { value: n }, String(n))))),
        el("div", { class: "lb-page-nav" },
            el("button", { type: "button", id: "sfv-lb-prev", "aria-label": "Previous page" }, "‹ Prev"),
            el("span", { class: "lb-page-info", id: "sfv-lb-page-info", "aria-live": "polite" }, ""),
            el("button", { type: "button", id: "sfv-lb-next", "aria-label": "Next page" }, "Next ›"),
        ),
    );
    host.append(head, filters, note, warn, tableWrap, foot);

    const q = (id) => host.querySelector(`#${id}`);
    const saveState = () => {
        try { localStorage.setItem(LB_STORE, JSON.stringify({ view: state.view, sort: state.sort, suite: state.suite, objective: state.objective, type: state.type, pageSize: state.pageSize })); }
        catch { /* private mode */ }
    };

    function setSelectOptions(sel, items, keep) {
        sel.replaceChildren(...items.map(([v, label]) => el("option", { value: v }, label)));
        if (items.some(([v]) => v === keep)) sel.value = keep;
    }

    // every suite an entry has results or replays for
    function suitesOf(e) {
        if (state.view === "games") return (e.replays || []).map(r => r.suite).filter(Boolean);
        const c = lb.compare[entryKey(e)];
        return [...(e.suites || []), ...(c?.suites || []), ...Object.keys(c?.summary?.final_eval || {}),
            ...(c?.history?.columns || []).map((col) => col.match(/^(.*)_completion_rate$/)?.[1]),
            ...(e.replays || []).flatMap((r) => [r.suite, r.experiment?.aggregate?.suite])].filter((s) => typeof s === "string" && s);
    }

    function refreshFilters() {
        const es = lb.entries;
        const uniq = (xs) => [...new Set(xs.filter((x) => x !== null && x !== undefined && x !== ""))];
        const objectives = uniq(es.map((e) => e.objective)).sort();
        setSelectOptions(q("sfv-lb-objective"), [["", "All objectives"], ...objectives.map((o) => [o, objectiveLabel(o)])], state.objective);
        state.objective = q("sfv-lb-objective").value;

        const suites = uniq(es.flatMap(suitesOf)).sort();
        const agg = state.view === "aggregate";
        // "All suites": "" in Individual Replays (no suite filter); ALL_SUITES in Aggregate, where "" means "not chosen yet" (Stochastic by default)
        const suiteItems = [[agg ? ALL_SUITES : "", "All suites"], ...suites.map((x) => [x, suiteLabel(x)])];
        const defSuite = agg ? (suites.includes("sto_fixed") ? "sto_fixed" : (suites[0] || "")) : "";
        setSelectOptions(q("sfv-lb-suite"), suiteItems, state.suite || defSuite);
        if (agg && !q("sfv-lb-suite").value && suites.length) q("sfv-lb-suite").value = defSuite;
        state.suite = q("sfv-lb-suite").value;

        setSelectOptions(q("sfv-lb-type"), [["", "All policies"], ...MODEL_VARIANTS, ["hybrid", "All Hybrid PPO"]], state.type);
        state.type = q("sfv-lb-type").value;
        q("sfv-lb-page-size").value = String(state.pageSize);

        const sortSel = q("sfv-lb-sort");
        for (const o of sortSel.options) {
            const ok = agg ? !!SORTS[o.value].a : !!SORTS[o.value].g;
            o.disabled = !ok;
            o.textContent = (o.value === "fastest" ? (agg ? "Fastest first-level clear" : "Fastest level clear") : SORTS[o.value].label) + (ok ? "" : " (aggregate only)");
        }
        if (sortSel.selectedOptions[0]?.disabled) sortSel.value = "score_max";
        state.sort = sortSel.value;

        for (const btn of host.querySelectorAll(".lb-view-tabs button")) {
            const on = btn.dataset.view === state.view;
            btn.classList.toggle("active", on);
            btn.setAttribute("aria-selected", String(on));
        }
    }

    function filteredRows() {
        const agg = state.view === "aggregate";
        const needle = state.search.trim().toLowerCase();
        const es = lb.entries.filter((e) => {
            if (state.objective && e.objective !== state.objective) return false;
            if (state.type && (state.type === "hybrid" ? e.classification?.policy !== "hybrid" : e.classification?.variant !== state.type)) return false;
            if (needle && !`${e.display_name || ""} ${e.name || ""} ${e.id || ""} ${e.objective || ""}`.toLowerCase().includes(needle)) return false;
            return true;
        });
        const suitesFor = (e) => (state.suite === ALL_SUITES ? [...new Set(suitesOf(e))].sort() : [state.suite]);
        const owners = new Map(catalogueRecordings(lb.entries).map(r => [r.recording_id, r.owner_id]));
        let rows = agg
            ? es.flatMap((e) => suitesFor(e).map((s) => aggregateRow(e, lb.compare[entryKey(e)], s))).filter(Boolean)
            : es.flatMap(gameRowsFor).filter(r => r.recording && owners.get(r.recording.recording_id) === r.e.id && (!state.suite || r.suite === state.suite));

        const s = SORTS[state.sort] || SORTS.score_max;
        const get = agg ? s.a : s.g;
        return rows.sort((x, y) => {
            const a = get(x), b = get(y);
            if (a === null && b === null) return 0;
            if (a === null) return 1;
            if (b === null) return -1;
            const d = s.dir === "asc" ? a - b : b - a;
            if (d) return d;
            return s.tie ? (num(s.tie(y)) ?? -Infinity) - (num(s.tie(x)) ?? -Infinity) : 0;
        });
    }

    function matchingReplay(row) {
        if (row.kind === "game") return row.recording;
        return recordingRef(selectAggregateReplay(row.e.replays, row), row.e);
    }

    function openRowReplay(rep) {
        if (!rep) return;
        if (onWatchRecording) onWatchRecording(rep);
        else window.location.href = replayWatchHref(rep);
    }

    // whether a row can be opened at all: on the public site a link that only leads to a Lab page cannot
    function watchable(rep) {
        return Boolean(rep?.fetch_url);
    }

    function stepsCell(lin) {
        const tipParts = [];
        if (lin.verified) {
            tipParts.push(`${lin.hasInherited ? "Cumulative PPO" : "PPO"}: ${fmtInt(lin.cumulative)} steps`);
            if (lin.current !== null) tipParts.push(`Current run: ${fmtInt(lin.current)} steps`);
            if (lin.hasInherited) tipParts.push(`Inherited PPO: ${fmtInt(lin.inherited)} steps`);
            if (lin.bcSamples) tipParts.push(`BC (separate): ${fmtInt(lin.bcSamples)} samples`);
        } else if (lin.incomplete) {
            tipParts.push(`Cumulative PPO: unknown (lineage ${lin.status}${lin.reasons.length ? `: ${lin.reasons[0]}` : ""})`);
            if (lin.current !== null) tipParts.push(`Current run: ${fmtInt(lin.current)} steps`);
        } else if (lin.current !== null) {
            tipParts.push(`Current run: ${fmtInt(lin.current)} steps (lineage not recorded)`);
        }
        const td = el("td", { class: "num lb-steps", title: tipParts.join(" · ") || NR });
        if (lin.verified && lin.hasInherited) {
            td.append(
                el("div", { class: "lb-cum" }, fmtStepsShort(lin.cumulative)),
                el("div", { class: "lb-cum-label" }, "Cumulative PPO"),
                el("div", { class: "lb-cur" }, `${fmtStepsShort(lin.current)} current run`),
            );
        } else if (lin.verified) {
            td.append(
                el("div", { class: "lb-cum-single" }, fmtStepsShort(lin.cumulative)),
                el("div", { class: "lb-cum-label" }, "PPO steps"),
                el("div", { class: "lb-cur" }, "single run"),
            );
        } else if (lin.incomplete) {
            td.append(
                el("div", { class: "lb-cur-main" }, `${fmtStepsShort(lin.current)} current run`),
                el("div", { class: "lb-warn-txt" }, `Cumulative PPO unknown (${lin.status})`),
            );
        } else if (lin.current !== null) {
            td.append(
                el("div", { class: "lb-cur-main" }, `${fmtStepsShort(lin.current)} current run`),
                el("div", { class: "lb-cur" }, "lineage n/a"),
            );
        } else {
            td.append(el("span", { class: "lb-na", title: NR }, "—"));
        }
        return td;
    }


    function render() {
        const tbl = q("sfv-lb-table");
        host.dataset.loaded = lb.loaded ? "1" : "0";
        if (!lb.loaded) {
            const loadingNode = lb.error
                ? lb.error
                : el("div", { class: "sf-loader", role: "status", "aria-live": "polite" },
                    el("div", { class: "sf-progress-bar is-indeterminate", role: "progressbar", "aria-label": "Loading leaderboard", "aria-valuemin": "0", "aria-valuemax": "100" },
                        el("span", { class: "sf-progress-fill", "aria-hidden": "true" })),
                    el("span", { class: "sf-loader-label" }, "Loading leaderboard…"));
            tbl.replaceChildren(el("tbody", {}, el("tr", {}, el("td", { class: "lb-empty" }, loadingNode))));
            return;
        }
        saveState();
        const agg = state.view === "aggregate";
        const rows = filteredRows();
        const pages = Math.max(1, Math.ceil(rows.length / state.pageSize));
        lb.page = Math.min(Math.max(0, lb.page), pages - 1);
        const first = lb.page * state.pageSize;
        const shown = rows.slice(first, first + state.pageSize);
        const playback = getPlayback();

        q("sfv-lb-note").textContent = agg
            ? `Showing multi-episode aggregate evaluations ${state.suite === ALL_SUITES ? "on all suites, one row per model and suite"
                : `on suite "${suiteLabel(state.suite) || "?"}"`} (final evaluation when finished, else latest checkpoint). ` +
              "Aggregate means are never mixed with single-game replay scores."
            : "Showing individual recorded replays (single episodes, not evaluation averages). Click Watch to load any replay directly in the viewer above.";

        const hashesPresent = new Set(rows.filter((r) => r.kind === "aggregate" && r.evalHash).map((r) => r.evalHash));
        const warnBits = [];
        if (agg && hashesPresent.size > 1) warnBits.push(`${hashesPresent.size} different evaluation protocols (eval_hash) appear in ${state.suite === ALL_SUITES ? "these rows" : "this suite"}.`);
        const warnEl = q("sfv-lb-warn");
        warnEl.hidden = warnBits.length === 0;
        warnEl.textContent = warnBits.join(" ");

        if (!rows.length) {
            tbl.replaceChildren(el("tbody", {}, el("tr", {}, el("td", { class: "lb-empty" }, agg
                ? "No aggregate evaluation matches the active filters. Try switching suites or viewing Individual Replays."
                : "No recorded replay matches the active filters."))));
            q("sfv-lb-pager").hidden = true;
            return;
        }

        const v = (x, f) => (x === null || x === undefined ? el("span", { class: "lb-na", title: NR }, "—") : f(x));
        const sortCls = (k) => (state.sort === k ? " lb-sorted" : "");
        const tdNum = (k, content, title) => el("td", { class: "num" + sortCls(k), title: title || null }, content);

        const makeTh = ([label, cls, sortKey, title]) => {
            const th = el("th", { class: (cls || "").trim() + (sortKey ? " lb-sortable" : ""), title: title || null },
                label, sortKey && state.sort === sortKey ? el("span", { class: "lb-sort-ind" }, SORTS[sortKey].dir === "asc" ? " ▲" : " ▼") : null);
            if (sortKey) {
                th.addEventListener("click", () => {
                    const opt = [...q("sfv-lb-sort").options].find((o) => o.value === sortKey);
                    if (opt && !opt.disabled) { q("sfv-lb-sort").value = sortKey; state.sort = sortKey; render(); }
                });
            }
            return th;
        };

        const headCols = agg ? [
            ["#", "num", null, "Rank"],
            ["Model & Policy", "", null, "Trained model, policy architecture, and evaluation scope"],
            ["Training Steps", "num", null, "Verified cumulative PPO steps vs current-run steps"],
            ["Avg Score", "num" + sortCls("score_mean"), "score_mean", "Mean score across the evaluation suite's episodes"],
            ["Best Score", "num" + sortCls("score_max"), "score_max", "Best single episode inside this aggregate evaluation"],
            ["Pellets", "num" + sortCls("pellets"), "pellets", "First-level pellet fraction (mean / max)"],
            ["Max Lvl", "num" + sortCls("level"), "level", "Highest levels cleared in one episode (final evaluations)"],
            ["Clear %", "num" + sortCls("completion"), "completion", "Share of evaluation episodes clearing Level 1"],
            ["Fastest L1", "num" + sortCls("fastest"), "fastest", "Fastest Level 1 clear (game time / 60 Hz ticks)"],
            ["Deaths", "num" + sortCls("survival"), "survival", "Mean lives lost (fewer is better survival)"],
            ["Replay", "lb-c-act", null, "Watch associated replay in the viewer above"],
        ] : [
            ["#", "num", null, "Rank"],
            ["Model & Policy", "", null, "Model, policy architecture, and episode identity"],
            ["Training Steps", "num", null, "Verified cumulative PPO steps vs current-run steps"],
            ["Replay Score", "num" + sortCls("score_max"), "score_max", "Single-game replay score (not an evaluation average)"],
            ["Pellets", "num" + sortCls("pellets"), "pellets", "Total pellets collected in this replay"],
            ["Levels", "num" + sortCls("level"), "level", "Levels cleared in this replay"],
            ["Fastest level", "num" + sortCls("fastest"), "fastest", "Fastest clear of any level in this replay"],
            ["Deaths", "num" + sortCls("survival"), "survival", "Lives lost in this replay"],
            ["Steps", "num", null, "Agent steps in this replay"],
            ["Replay", "lb-c-act", null, "Watch this replay in the viewer above"],
        ];

        const renderRow = (r, idx) => {
            const rep = matchingReplay(r);
            const isActive = Boolean(playback.recordingId && rep?.recording_id === playback.recordingId);
            const phase = isActive ? playback.status : null;
            const isHybrid = r.e.classification?.policy === "hybrid";
            const scopeDetail = agg
                ? `${state.suite === ALL_SUITES ? `${suiteLabel(r.suite)} · ` : ""}${r.source === "final" ? "final" : r.source}${r.episodes ? ` · ${r.episodes} game${r.episodes === 1 ? "" : "s"}` : ""}`
                : [r.checkpoint === "final" ? "final" : r.checkpoint != null ? `checkpoint ${r.checkpoint}` : null, r.suite ? suiteLabel(r.suite) : null,
                    r.episode !== null ? `ep ${r.episode}` : null,
                    r.extendedEvaluation && r.maxEpisodeSteps != null ? `Extended · ${fmtInt(r.maxEpisodeSteps)} max steps` : null,
                    r.termination === "game_over" ? "Game over" : r.termination === "time_limit" ? "Time limit" : r.termination === "truncated" ? "Truncated" : null].filter(Boolean).join(" · ");
            const polCell = el("td", { class: "lb-policy" },
                el("div", { class: "lb-name-row" },
                    hasLab
                        ? el("a", { class: "lb-name", href: `/models.html?id=${encodeURIComponent(r.e.id)}`, title: r.e.name ? `Open in Models (${r.e.name})` : "Open in Models" }, modelDisplayName(r.e))
                        : el("span", { class: "lb-name", title: r.e.name || "" }, modelDisplayName(r.e)),
                    phase ? el("span", { class: "lb-playing-tag" }, phase.toUpperCase()) : null,
                ),
                el("div", { class: "lb-sub" },
                    el("span", { class: `lb-pol ${isHybrid ? "hybrid" : "standard"}` }, policyLabel(r.e)),
                    el("span", { class: "lb-meta-txt" }, [scopeDetail, objectiveLabel(r.e.objective)].filter(Boolean).join(" · ")),
                ),
            );
            const actionCell = el("td", { class: "lb-c-act" },
                watchable(rep)
                    ? el("button", {
                        type: "button",
                        class: `lb-watch-btn${isActive ? " active" : ""}`,
                        title: replayTooltip(rep, r),
                        disabled: phase === "loading",
                        onclick: () => openRowReplay(rep),
                    }, ({ loading: "Loading…", loaded: "Play", playing: "Pause", paused: "Resume", completed: "Replay" })[phase] || "Watch")
                    : el("span", { class: "lb-na", title: agg ? "No recording matches this checkpoint and evaluation suite" : NR }, agg ? "No matching replay" : "No replay"),
            );
            const rank = first + idx;
            const rankCls = rank === 0 ? "lb-rank r1" : rank === 1 ? "lb-rank r2" : rank === 2 ? "lb-rank r3" : "lb-rank";
            const cells = agg ? [
                el("td", { class: `num ${rankCls}` }, String(rank + 1)),
                polCell,
                stepsCell(r.lineage),
                tdNum("score_mean", v(r.score, fmtInt)),
                tdNum("score_max", v(r.scoreMax, fmtInt), "Best single episode inside this aggregate evaluation"),
                tdNum("pellets", v(r.pellets, (x) => `${fmtPct(x)} / ${r.pelletsMax !== null ? fmtPct(r.pelletsMax, 0) : "—"}`)),
                tdNum("level", v(r.levelsMax, fmtInt)),
                tdNum("completion", v(r.completion, (x) => fmtPct(x, 0))),
                tdNum("fastest", v(r.fastest, fmtTicksClock), r.fastest !== null ? `${fmtInt(r.fastest)} ticks (60 Hz)` : NR),
                tdNum("survival", v(r.deaths, (x) => fmtNum(x, 2)), r.steps !== null ? `mean ${fmtInt(r.steps)} steps` : null),
                actionCell,
            ] : [
                el("td", { class: `num ${rankCls}` }, String(rank + 1)),
                polCell,
                stepsCell(r.lineage),
                tdNum("score_max", el("span", { class: "lb-score-hi" }, v(r.score, fmtInt)), "Single-episode replay score"),
                tdNum("pellets", v(r.pellets, fmtInt)),
                tdNum("level", v(r.levels, fmtInt)),
                tdNum("fastest", v(r.fastest, fmtTicksClock), r.fastest !== null ? `${fmtInt(r.fastest)} ticks (60 Hz)` : NR),
                tdNum("survival", v(r.deaths, fmtInt)),
                el("td", { class: "num" }, v(r.steps, fmtInt)),
                actionCell,
            ];
            return el("tr", { class: isActive ? "lb-active" : null, "data-recording-id": rep?.recording_id }, ...cells);
        };

        tbl.replaceChildren(
            el("thead", {}, el("tr", {}, headCols.map(makeTh))),
            el("tbody", {}, shown.map(renderRow)),
        );
        q("sfv-lb-pager").hidden = false;
        q("sfv-lb-page-info").textContent = `${first + 1}–${first + shown.length} of ${rows.length}` + (pages > 1 ? ` · page ${lb.page + 1} of ${pages}` : "");
        q("sfv-lb-prev").disabled = lb.page === 0;
        q("sfv-lb-next").disabled = lb.page >= pages - 1;
        tbl.setAttribute("aria-label", `SkillForge leaderboard (${agg ? "aggregate evaluations" : "individual replays"})`);
    }

    // wire controls
    for (const btn of host.querySelectorAll(".lb-view-tabs button")) {
        btn.addEventListener("click", () => {
            if (state.view === btn.dataset.view) return;
            state.view = btn.dataset.view;
            state.suite = "";
            lb.page = 0;
            refreshFilters();
            render();
            if (state.view === "aggregate" && hasLab) ensureCompare();
        });
    }
    for (const [id, key] of [["sfv-lb-sort", "sort"], ["sfv-lb-suite", "suite"], ["sfv-lb-type", "type"], ["sfv-lb-objective", "objective"]]) {
        q(id).addEventListener("change", () => {
            state[key] = q(id).value;
            lb.page = 0;
            render();
        });
    }
    q("sfv-lb-search").addEventListener("input", () => {
        state.search = q("sfv-lb-search").value;
        lb.page = 0;
        render();
    });
    q("sfv-lb-page-size").addEventListener("change", () => { state.pageSize = Number(q("sfv-lb-page-size").value) || 10; lb.page = 0; render(); });
    q("sfv-lb-prev").addEventListener("click", () => { lb.page -= 1; render(); });
    q("sfv-lb-next").addEventListener("click", () => { lb.page += 1; render(); });

    let compareLoaded = false;
    let comparePromise = null;

    async function ensureCompare() {
        if (!hasLab || compareLoaded) return;
        if (comparePromise) return comparePromise;
        const evaluated = lb.entries.filter((e) => e.artifacts?.evaluation_history || e.artifacts?.training_summary).map(entryKey);
        if (!evaluated.length) {
            compareLoaded = true;
            return;
        }
        comparePromise = (async () => {
            try {
                const cr = await fetch(`/api/compare?runs=${encodeURIComponent(evaluated.join(","))}`);
                if (cr.ok) {
                    const d = await cr.json();
                    for (const r of d.runs || []) lb.compare[r.name] = r;
                }
            } catch { /* fall back gracefully */ }
            compareLoaded = true;
            comparePromise = null;
            refreshFilters();
            if (state.view === "aggregate" && filteredRows().length === 0) {
                state.view = "games";
                state.suite = "";
                refreshFilters();
            }
            render();
        })();
        return comparePromise;
    }

    async function loadFromLab(prefetched = null) {
        if (Array.isArray(prefetched)) {
            lb.entries = publicModels(prefetched);
        } else {
            try {
                const r = await fetch("/api/library");
                if (!r.ok) throw new Error(`HTTP ${r.status}`);
                const lib = await r.json();
                lb.entries = publicModels(lib.entries);
            } catch (err) {
                lb.error = `Leaderboard unavailable: ${err.message}`;
                lb.loaded = false;
                render();
                return;
            }
        }
        lb.compare = {};
        compareLoaded = false;
        comparePromise = null;
        lb.loaded = true;
        lb.error = null;
        refreshFilters();
        render();
        if (state.view === "aggregate") await ensureCompare();
    }

    function setReplayFallback(listEntries, replayDataMap) {
        if (hasLab) return;
        lb.entries = entriesFromReplays(listEntries, replayDataMap);
        lb.compare = {};
        lb.loaded = true;
        lb.error = null;
        refreshFilters();
        render();
    }

    if (hasLab) {
        if (Array.isArray(initialEntries)) {
            loadFromLab(initialEntries);
        } else {
            render();
            loadFromLab();
        }
    } else {
        render();
    }

    return {
        refresh: () => { if (hasLab) loadFromLab(); else render(); },
        setReplayFallback,
        syncActive: () => { if (lb.loaded) render(); },
    };
}
