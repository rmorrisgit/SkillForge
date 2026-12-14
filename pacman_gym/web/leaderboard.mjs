// SkillForge full-width arcade leaderboard (pacman_gym/web/leaderboard.mjs).
// Reuses the exact same read-only Lab endpoints (/api/library, /api/compare, /api/games/<run>) and ranking definitions as the Lab's
// Overview leaderboard (lab/static/overview.js), with a graceful standalone fallback from the loaded replay files when no Lab server is present.
// Strictly separates:
//   - Aggregate evaluations (multi-episode suite summaries) vs Individual recorded replays (single episodes)
//   - Cumulative PPO steps vs Current-run steps (never guessing when lineage is incomplete or unrecorded)
//   - Legacy-engine results vs Strict-engine results (collision_mode)
// Pure DOM (textContent only for all external/recorded strings); no dependencies.
import { formatClock, replayVariant, replayLineage, replayEngineMode, TICKS_PER_SECOND } from "./activity.mjs";

const LB_STORE = "sf.viewer.leaderboard.v1";
const LB_TOP = 10;
const NR = "not recorded";
const MAX_COMPARE = 4;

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
    if (v >= 1e6) return `${(v / 1e6).toFixed(v % 1e6 === 0 ? 0 : 2).replace(/\.?0+$/, "")}M`;
    if (v >= 1e3) return `${(v / 1e3).toFixed(v >= 1e5 || v % 1e3 === 0 ? 0 : 1).replace(/\.0$/, "")}k`;
    return String(Math.round(v));
};
const fmtTicksClock = (ticks) => {
    if (num(ticks) === null) return "—";
    return formatClock(ticks / TICKS_PER_SECOND, ticks / TICKS_PER_SECOND >= 3600);
};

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
    if (replay?.engine?.collision_mode === "strict") return "strict";
    if (e?.collision_mode === "strict") return "strict";
    if (e?.provenance?.engine?.collision_mode === "strict") return "strict";
    return "legacy";
}

function normalizeLineage(e, replay = null) {
    const rx = replay?.experiment;
    const lin = e?.lineage || rx?.lineage || null;
    const isN = (x) => typeof x === "number" && Number.isFinite(x);
    const current = isN(lin?.current_ppo_steps) ? lin.current_ppo_steps
        : isN(replay?.timesteps) ? replay.timesteps
        : isN(e?.timesteps_done) ? e.timesteps_done
        : isN(rx?.trained_timesteps) ? rx.trained_timesteps
        : isN(e?.training_budget) ? e.training_budget : null;
    const status = lin?.status ?? rx?.lineage_status ?? null;
    const inherited = isN(lin?.inherited_ppo_steps) ? lin.inherited_ppo_steps : (isN(rx?.inherited_ppo_steps) ? rx.inherited_ppo_steps : null);
    const cumulative = isN(lin?.cumulative_ppo_steps) ? lin.cumulative_ppo_steps : (isN(rx?.cumulative_ppo_steps) ? rx.cumulative_ppo_steps : null);
    const verified = status === "complete" && isN(cumulative) && isN(inherited);
    const hasInherited = verified && inherited > 0;
    const incomplete = status != null && status !== "complete";
    const bcSamples = isN(lin?.bc_samples) ? lin.bc_samples : (isN(lin?.behaviour_cloning?.total_samples) ? lin.behaviour_cloning.total_samples : null);
    const reasons = Array.isArray(lin?.unknown_reasons) ? lin.unknown_reasons : [];
    return { current, inherited, cumulative, status, verified, hasInherited, incomplete, bcSamples, reasons };
}

function aggregateRow(e, c, suite) {
    const fe = c?.summary?.final_eval?.[suite];
    // the evaluated run's own engine (/api/compare reads it from the run's config), else the Library entry's
    const engineMode = c?.collision_mode === "strict" ? "strict" : entryEngineMode(e);
    const lineage = normalizeLineage(e);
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
            ...base, source: "latest", at: num(last.timesteps), episodes: null,
            checkpoint: /^\d+$/.test(label) ? Number(label) : label || null,
            score: num(last[`${suite}_score`]), scoreMax: num(last[`${suite}_score_max`]),
            pellets: num(last[`${suite}_first_level_fraction`]), pelletsMax: num(last[`${suite}_first_level_fraction_max`]),
            levelsMax: null, completion: num(last[`${suite}_completion_rate`]),
            fastest: null, deaths: num(last[`${suite}_deaths`]), steps: num(last[`${suite}_steps`]),
        };
    }
    // fallback: embedded replay aggregate evaluation (e.g. standalone mode without Lab /api/compare)
    const emb = (e.replays || []).find((r) => r.experiment?.aggregate?.suite === suite)?.experiment?.aggregate;
    if (emb) {
        return {
            ...base, source: emb.label === "final" ? "final" : "checkpoint", at: num(emb.timesteps),
            episodes: num(emb.episodes), checkpoint: emb.label === "final" ? "final" : (num(Number(emb.label)) ?? emb.label ?? null),
            score: num(emb.score_mean), scoreMax: num(emb.score_max),
            pellets: num(emb.first_level_fraction_mean), pelletsMax: null,
            levelsMax: num(emb.levels_cleared_max), completion: num(emb.completion_rate),
            fastest: num(emb.first_level_clear_ticks_mean), deaths: num(emb.deaths_mean), steps: num(emb.steps_mean),
        };
    }
    return null;
}

function gameRowsFor(e, gamesMap) {
    const out = [];
    for (const r of e.replays || []) {
        const o = r.outcome || {};
        const ticks = (o.level_clear_ticks || []).filter((t) => num(t) !== null);
        out.push({
            rowId: `rep:${r.file || r.url || `${e.id}:${r.episode}`}`,
            kind: "game", e, suite: r.suite || null, checkpoint: r.checkpoint ?? null, episode: r.episode ?? null,
            origin: "replay", file: r.file || null, url: r.url || null, title: r.title || "",
            engineMode: entryEngineMode(e, r), lineage: normalizeLineage(e, r),
            evalHash: r.eval_hash || e?.hashes?.evaluation || null,
            score: num(o.score), pellets: num(o.pellets_total), levels: num(o.levels_cleared),
            fastest: ticks.length ? Math.min(...ticks) : null, deaths: num(o.deaths), steps: num(o.steps),
        });
    }
    for (const g of gamesMap[e.name] || []) {
        const pp = (g.pellets_per_level || []).filter((p) => num(p) !== null);
        out.push({
            rowId: `tr:${e.name}:${g.file}`,
            kind: "game", e, suite: g.suite || null,
            checkpoint: g.policy === "final" ? "final" : Number(String(g.policy).replace(/^ckpt/, "")) || g.policy,
            episode: g.episode ?? null, origin: "games", file: null,
            url: `/runs.html?run=${encodeURIComponent(e.name)}&tab=room&model=${encodeURIComponent(g.policy)}`,
            title: g.file || "", engineMode: entryEngineMode(e), lineage: normalizeLineage(e),
            evalHash: e?.hashes?.evaluation || null,
            score: num(g.score), pellets: pp.length ? pp.reduce((a, b) => a + b, 0) : null,
            levels: num(g.levels_cleared), fastest: null, deaths: num(g.deaths), steps: num(g.steps),
        });
    }
    return out;
}

// Builds synthetic Library-shaped entries directly from replay files (standalone mode with no Lab server).
function entriesFromReplays(listEntries, replayDataMap) {
    const byRun = new Map();
    for (const item of listEntries || []) {
        const data = replayDataMap.get(item.file);
        if (!data) continue;
        const s = data.source || {}, o = data.outcome || {};
        const run = s.run || item.file.replace(/\.json$/, "");
        const variant = replayVariant(data);
        const lin = replayLineage(data);
        const cm = replayEngineMode(data);
        const pellets = Array.isArray(o.pellets_per_level) ? o.pellets_per_level : [];
        const replayObj = {
            file: item.file, title: data.title || item.title || item.file, url: `/?replay=${encodeURIComponent(item.file)}`,
            checkpoint: s.checkpoint ?? null, timesteps: lin.current, suite: s.suite ?? null,
            episode: s.episode ?? null, eval_hash: s.eval_hash ?? null, engine: data.engine || null,
            experiment: data.experiment ? {
                aggregate: data.experiment.evaluation?.aggregate || null,
                trained_timesteps: data.experiment.training?.trained_timesteps ?? lin.current,
                inherited_ppo_steps: lin.inherited, cumulative_ppo_steps: lin.cumulative, lineage_status: lin.status,
                lineage: data.experiment.lineage || null,
            } : null,
            outcome: {
                score: o.score, levels_cleared: o.levels_cleared, level_clear_ticks: o.level_clear_ticks || [],
                pellets_total: pellets.reduce((a, b) => a + (num(b) || 0), 0), deaths: o.deaths, steps: o.steps,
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
    const { hasLab = false, inLab = false, onWatchFile = null, onWatchUrl = null, getActiveFile = () => null } = opts;
    const saved = (() => { try { return JSON.parse(localStorage.getItem(LB_STORE)) || {}; } catch { return {}; } })();
    const state = {
        view: saved.view === "games" ? "games" : (hasLab ? (saved.view || "aggregate") : "games"),
        sort: SORTS[saved.sort] ? saved.sort : "score_max",
        suite: saved.suite ?? "",
        objective: saved.objective ?? "",
        type: saved.type ?? "",
        engine: saved.engine ?? "",
        search: "",
    };
    const lb = { entries: [], compare: {}, games: {}, expanded: false, loaded: false, error: null, picked: new Set() };

    host.replaceChildren();
    const head = el("div", { class: "lb-head" },
        el("div", { class: "lb-title-group" },
            el("h2", { class: "lb-title" }, "Leaderboard"),
            el("span", { class: "lb-count", id: "sfv-lb-count" }, ""),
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
        el("label", { class: "lb-f" }, el("span", {}, "Engine"), el("select", { id: "sfv-lb-engine" },
            el("option", { value: "" }, "All engines"),
            el("option", { value: "legacy" }, "Legacy engine"),
            el("option", { value: "strict" }, "Strict engine"))),
        el("label", { class: "lb-f" }, el("span", {}, "Policy"), el("select", { id: "sfv-lb-type" })),
        el("label", { class: "lb-f" }, el("span", {}, "Objective"), el("select", { id: "sfv-lb-objective" })),
        el("label", { class: "lb-f lb-f-search" }, el("span", {}, "Filter"), el("input", { id: "sfv-lb-search", type: "search", placeholder: "model name…" })),
    );
    const note = el("div", { class: "lb-note", id: "sfv-lb-note" }, "");
    const warn = el("div", { class: "lb-warn", id: "sfv-lb-warn", hidden: true }, "");
    const compareTray = el("div", { class: "lb-compare", id: "sfv-lb-compare", hidden: true });
    const table = el("table", { class: "lb-table", id: "sfv-lb-table" });
    const tableWrap = el("div", { class: "lb-table-wrap" }, table);
    const foot = el("div", { class: "lb-foot" },
        el("button", { type: "button", id: "sfv-lb-more", hidden: true }, ""),
        el("span", { class: "lb-foot-hint", id: "sfv-lb-pick-hint" }, "Select 2–4 models to compare side by side."),
    );
    host.append(head, filters, note, warn, compareTray, tableWrap, foot);

    const q = (id) => host.querySelector(`#${id}`);
    const saveState = () => {
        try { localStorage.setItem(LB_STORE, JSON.stringify({ view: state.view, sort: state.sort, suite: state.suite, objective: state.objective, type: state.type, engine: state.engine })); }
        catch { /* private mode */ }
    };

    function setSelectOptions(sel, items, keep) {
        sel.replaceChildren(...items.map(([v, label]) => el("option", { value: v }, label)));
        if (items.some(([v]) => v === keep)) sel.value = keep;
    }

    function refreshFilters() {
        const es = lb.entries;
        const uniq = (xs) => [...new Set(xs.filter((x) => x !== null && x !== undefined && x !== ""))];
        const objectives = uniq(es.map((e) => e.objective)).sort();
        setSelectOptions(q("sfv-lb-objective"), [["", "All objectives"], ...objectives.map((o) => [o, o])], state.objective);
        state.objective = q("sfv-lb-objective").value;

        const suites = uniq(es.flatMap((e) => {
            const c = lb.compare[entryKey(e)];
            return [...(e.suites || []), ...(c?.suites || []), ...Object.keys(c?.summary?.final_eval || {}),
                ...(c?.history?.columns || []).map((col) => col.match(/^(.*)_completion_rate$/)?.[1]),
                ...(e.replays || []).flatMap((r) => [r.suite, r.experiment?.aggregate?.suite]),
                ...(lb.games[e.name] || []).map((g) => g.suite)];
        })).sort();
        const agg = state.view === "aggregate";
        const suiteItems = [...(agg ? [] : [["", "All suites"]]), ...suites.map((x) => [x, x])];
        const defSuite = agg ? (suites.includes("sto_fixed") ? "sto_fixed" : (suites[0] || "")) : "";
        setSelectOptions(q("sfv-lb-suite"), suiteItems, state.suite || defSuite);
        if (agg && !q("sfv-lb-suite").value && suites.length) q("sfv-lb-suite").value = defSuite;
        state.suite = q("sfv-lb-suite").value;

        setSelectOptions(q("sfv-lb-type"), [["", "All policies"], ...MODEL_VARIANTS, ["hybrid", "All Hybrid PPO"]], state.type);
        state.type = q("sfv-lb-type").value;
        q("sfv-lb-engine").value = state.engine;

        const sortSel = q("sfv-lb-sort");
        for (const o of sortSel.options) {
            const ok = agg ? !!SORTS[o.value].a : !!SORTS[o.value].g;
            o.disabled = !ok;
            o.textContent = SORTS[o.value].label + (ok ? "" : " (aggregate only)");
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
            if (needle && !`${e.name || ""} ${e.id || ""} ${e.objective || ""}`.toLowerCase().includes(needle)) return false;
            return true;
        });
        let rows = agg
            ? es.map((e) => aggregateRow(e, lb.compare[entryKey(e)], state.suite)).filter(Boolean)
            : es.flatMap((e) => gameRowsFor(e, lb.games)).filter((r) => !state.suite || r.suite === state.suite);
        if (state.engine) rows = rows.filter((r) => r.engineMode === state.engine);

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
        if (row.kind === "game") return { file: row.file, url: row.url, origin: row.origin, title: row.title };
        const list = row.e.replays || [];
        const exact = list.find((x) => x.suite === row.suite && (x.checkpoint === row.checkpoint
            || (x.checkpoint == null && row.at !== null && x.timesteps === row.at)));
        const fallback = exact || list.find((x) => x.suite === row.suite) || list[0] || null;
        return fallback ? { file: fallback.file, url: fallback.url, origin: "replay", title: fallback.title, exact: Boolean(exact) } : null;
    }

    function openRowReplay(rep) {
        if (!rep) return;
        if (rep.file && onWatchFile) {
            onWatchFile(rep.file);
            return;
        }
        if (rep.url && rep.url.includes("replay_url=") && onWatchUrl) {
            const m = rep.url.match(/replay_url=([^&]+)/);
            if (m) { onWatchUrl(decodeURIComponent(m[1])); return; }
        }
        if (rep.url) window.location.href = rep.url;
    }

    function stepsCell(lin) {
        const tipParts = [];
        if (lin.verified) {
            tipParts.push(`Cumulative PPO: ${fmtInt(lin.cumulative)} steps`);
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
                el("div", { class: "lb-cum-label" }, "Cumulative PPO"),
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

    function engineBadge(mode) {
        const strict = mode === "strict";
        return el("span", {
            class: `lb-eng ${strict ? "strict" : "legacy"}`,
            title: strict ? "Strict collision engine (separately versioned strict-collision core)" : "Legacy collision engine (default pacman.c core)",
        }, strict ? "STRICT" : "LEGACY");
    }

    function renderCompareTray(allRows) {
        const tray = q("sfv-lb-compare");
        const pickedRows = allRows.filter((r) => lb.picked.has(r.rowId)).slice(0, MAX_COMPARE);
        const hint = q("sfv-lb-pick-hint");
        if (pickedRows.length < 2) {
            tray.hidden = true;
            hint.textContent = pickedRows.length === 1
                ? "1 model selected — pick at least 1 more to compare side by side."
                : "Select 2–4 models to compare side by side.";
            return;
        }
        hint.textContent = `${pickedRows.length} models selected for side-by-side comparison.`;
        tray.hidden = false;
        const agg = state.view === "aggregate";
        const engines = new Set(pickedRows.map((r) => r.engineMode));
        const hashes = new Set(pickedRows.map((r) => r.evalHash).filter(Boolean));
        const warnings = [];
        if (engines.size > 1) warnings.push("Mixed collision engines (Legacy vs Strict) — physics differ; do not treat scores as identical-engine comparisons.");
        if (agg && hashes.size > 1) warnings.push("Different evaluation protocols (eval_hash) — compare like with like.");

        const labKeys = [...new Set(pickedRows.map((r) => entryKey(r.e)).filter(Boolean))];
        const header = el("div", { class: "lb-cmp-head" },
            el("b", {}, `Comparing ${pickedRows.length} ${agg ? "aggregate evaluations" : "recorded replays"}`),
            el("div", { class: "lb-cmp-actions" },
                hasLab && labKeys.length >= 2 ? el("a", { class: "lb-link-btn", href: `/compare.html?runs=${encodeURIComponent(labKeys.join(","))}` }, "Open in Lab Compare →") : null,
                el("button", { type: "button", class: "lb-clear-btn", onclick: () => { lb.picked.clear(); render(); } }, "Clear"),
            ),
        );
        const cards = el("div", { class: "lb-cmp-grid" }, pickedRows.map((r) => {
            const rep = matchingReplay(r);
            const lin = r.lineage;
            const rows = [
                ["Policy", policyLabel(r.e)],
                ["Engine", r.engineMode === "strict" ? "Strict engine" : "Legacy engine"],
                ["Cumulative PPO", lin.verified ? `${fmtInt(lin.cumulative)} steps` : lin.incomplete ? `unknown (lineage ${lin.status})` : "not recorded"],
                ["Current run", lin.current !== null ? `${fmtInt(lin.current)} steps` : "not recorded"],
                ...(lin.bcSamples ? [["BC (separate)", `${fmtInt(lin.bcSamples)} samples`]] : []),
                ["Objective", r.e.objective || NR],
                ...(agg ? [
                    ["Scope", `Aggregate (${r.suite}${r.episodes ? `, ${r.episodes} games` : ""})`],
                    ["Avg score", fmtInt(r.score)],
                    ["Best score (eval)", fmtInt(r.scoreMax)],
                    ["Pellets (mean / max)", r.pellets !== null ? `${fmtPct(r.pellets)} / ${r.pelletsMax !== null ? fmtPct(r.pelletsMax, 0) : "—"}` : "—"],
                    ["Max level", fmtInt(r.levelsMax)],
                    ["Clear rate", fmtPct(r.completion, 0)],
                    ["Avg deaths", fmtNum(r.deaths, 2)],
                ] : [
                    ["Scope", `Single replay (${r.suite || "?"}${r.episode !== null ? ` · ep ${r.episode}` : ""})`],
                    ["Replay score", fmtInt(r.score)],
                    ["Pellets", fmtInt(r.pellets)],
                    ["Levels cleared", fmtInt(r.levels)],
                    ["Fastest clear", r.fastest !== null ? `${fmtTicksClock(r.fastest)} (${fmtInt(r.fastest)} ticks)` : "—"],
                    ["Deaths", fmtInt(r.deaths)],
                    ["Steps", fmtInt(r.steps)],
                ]),
            ];
            return el("div", { class: "lb-cmp-card" },
                el("div", { class: "lb-cmp-card-head" },
                    el("span", { class: "lb-cmp-name", title: r.e.name }, r.e.name || r.e.id),
                    engineBadge(r.engineMode),
                ),
                el("dl", { class: "lb-cmp-dl" }, rows.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)])),
                rep ? el("button", { type: "button", class: "lb-watch-btn", onclick: () => openRowReplay(rep) },
                    rep.origin === "games" ? "Open Training room" : "Watch replay") : el("span", { class: "lb-na" }, "No replay recorded"),
            );
        }));
        tray.replaceChildren(...[
            header,
            warnings.length ? el("div", { class: "lb-cmp-warn" }, warnings.join(" ")) : null,
            cards,
        ].filter(Boolean));
    }

    function render() {
        const tbl = q("sfv-lb-table");
        host.dataset.loaded = lb.loaded ? "1" : "0";
        if (!lb.loaded) {
            const loadingNode = lb.error
                ? lb.error
                : el("div", { class: "sf-pac-loader", role: "status", "aria-live": "polite" },
                    el("div", { class: "sf-pac-track", "aria-hidden": "true" },
                        el("span", { class: "sf-pac-chomper" }),
                        el("span", { class: "sf-pac-pellets" }, el("i"), el("i"), el("i"), el("i"), el("i"))),
                    el("span", { class: "sf-pac-label" }, "Loading leaderboard…"));
            tbl.replaceChildren(el("tbody", {}, el("tr", {}, el("td", { class: "lb-empty" }, loadingNode))));
            return;
        }
        saveState();
        const agg = state.view === "aggregate";
        const rows = filteredRows();
        const shown = lb.expanded ? rows : rows.slice(0, LB_TOP);
        const activeFile = getActiveFile();

        q("sfv-lb-count").textContent = rows.length
            ? `${agg ? "Aggregate evaluations" : "Individual replays"} · ${shown.length} of ${rows.length}`
            : "0 matching";

        q("sfv-lb-note").textContent = agg
            ? `Showing multi-episode aggregate evaluations on suite "${state.suite || "?"}" (final evaluation when finished, else latest checkpoint). ` +
              "Aggregate means are never mixed with single-game replay scores."
            : "Showing individual recorded replays (single episodes, not evaluation averages). Click Watch to load any replay directly in the viewer above.";

        const enginesPresent = new Set(rows.map((r) => r.engineMode));
        const hashesPresent = new Set(rows.filter((r) => r.kind === "aggregate" && r.evalHash).map((r) => r.evalHash));
        const warnBits = [];
        if (enginesPresent.size > 1) warnBits.push("Both Legacy and Strict engine results are shown — filter by Engine to compare like with like.");
        if (agg && hashesPresent.size > 1) warnBits.push(`${hashesPresent.size} different evaluation protocols (eval_hash) appear in this suite.`);
        const warnEl = q("sfv-lb-warn");
        warnEl.hidden = warnBits.length === 0;
        warnEl.textContent = warnBits.join(" ");

        renderCompareTray(rows);

        if (!rows.length) {
            tbl.replaceChildren(el("tbody", {}, el("tr", {}, el("td", { class: "lb-empty" }, agg
                ? "No aggregate evaluation matches the active filters. Try switching suites or viewing Individual Replays."
                : "No recorded replay matches the active filters."))));
            q("sfv-lb-more").hidden = true;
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
            ["Cmp", "lb-c-cmp", null, "Select models to compare side by side"],
            ["Model & Policy", "", null, "Trained model, policy architecture, and evaluation scope"],
            ["Engine", "", null, "Collision engine version (Legacy vs Strict)"],
            ["Training Steps", "num", null, "Verified cumulative PPO steps vs current-run steps"],
            ["Avg Score", "num" + sortCls("score_mean"), "score_mean", "Mean score across the evaluation suite's episodes"],
            ["Best Score", "num" + sortCls("score_max"), "score_max", "Best single episode inside this aggregate evaluation"],
            ["Pellets", "num" + sortCls("pellets"), "pellets", "First-level pellet fraction (mean / max)"],
            ["Max Lvl", "num" + sortCls("level"), "level", "Highest levels cleared in one episode (final evaluations)"],
            ["Clear %", "num" + sortCls("completion"), "completion", "Share of evaluation episodes clearing Level 1"],
            ["Fastest", "num" + sortCls("fastest"), "fastest", "Fastest Level 1 clear (game time / 60 Hz ticks)"],
            ["Deaths", "num" + sortCls("survival"), "survival", "Mean lives lost (fewer is better survival)"],
            ["Replay", "lb-c-act", null, "Watch associated replay in the viewer above"],
        ] : [
            ["#", "num", null, "Rank"],
            ["Cmp", "lb-c-cmp", null, "Select replays to compare side by side"],
            ["Model & Policy", "", null, "Model, policy architecture, and episode identity"],
            ["Engine", "", null, "Collision engine version (Legacy vs Strict)"],
            ["Training Steps", "num", null, "Verified cumulative PPO steps vs current-run steps"],
            ["Replay Score", "num" + sortCls("score_max"), "score_max", "Single-game replay score (not an evaluation average)"],
            ["Pellets", "num" + sortCls("pellets"), "pellets", "Total pellets collected in this replay"],
            ["Levels", "num" + sortCls("level"), "level", "Levels cleared in this replay"],
            ["Fastest", "num" + sortCls("fastest"), "fastest", "Fastest level clear in this replay"],
            ["Deaths", "num" + sortCls("survival"), "survival", "Lives lost in this replay"],
            ["Steps", "num", null, "Agent steps in this replay"],
            ["Replay", "lb-c-act", null, "Watch this replay in the viewer above"],
        ];

        const renderRow = (r, idx) => {
            const rep = matchingReplay(r);
            const isActive = Boolean(activeFile && rep?.file && rep.file === activeFile);
            const isHybrid = r.e.classification?.policy === "hybrid";
            const picked = lb.picked.has(r.rowId);
            const cb = el("input", {
                type: "checkbox", checked: picked, "aria-label": `Compare ${r.e.name || r.e.id}`,
                disabled: !picked && lb.picked.size >= MAX_COMPARE,
                onchange: () => { if (cb.checked) lb.picked.add(r.rowId); else lb.picked.delete(r.rowId); render(); },
            });
            const scopeTag = agg
                ? el("span", { class: "lb-scope agg" }, "AGGREGATE")
                : el("span", { class: "lb-scope game" }, "SINGLE GAME");
            const scopeDetail = agg
                ? `${r.source === "final" ? "final" : r.source}${r.episodes ? ` · ${r.episodes} games` : ""}`
                : `${r.suite || "—"}${r.episode !== null ? ` · ep ${r.episode}` : ""}`;
            const polCell = el("td", { class: "lb-policy" },
                el("div", { class: "lb-name-row" },
                    hasLab
                        ? el("a", { class: "lb-name", href: r.e.source === "local" ? `/runs.html?run=${encodeURIComponent(r.e.name)}` : `/library.html?id=${encodeURIComponent(r.e.id)}`, title: "Open in Lab" }, r.e.name || r.e.id)
                        : el("span", { class: "lb-name" }, r.e.name || r.e.id),
                    isActive ? el("span", { class: "lb-playing-tag" }, "LOADED") : null,
                ),
                el("div", { class: "lb-sub" },
                    el("span", { class: `lb-pol ${isHybrid ? "hybrid" : "standard"}` }, policyLabel(r.e)),
                    scopeTag,
                    el("span", { class: "lb-meta-txt" }, [scopeDetail, r.e.objective].filter(Boolean).join(" · ")),
                ),
            );
            const actionCell = el("td", { class: "lb-c-act" },
                rep
                    ? el("button", {
                        type: "button",
                        class: `lb-watch-btn${isActive ? " active" : ""}`,
                        title: rep.title || (rep.file ? `Watch ${rep.file}` : "Open replay"),
                        onclick: () => openRowReplay(rep),
                    }, isActive ? "Playing" : (rep.origin === "games" ? "Room" : "Watch"))
                    : el("span", { class: "lb-na" }, "no replay"),
            );
            const rankCls = idx === 0 ? "lb-rank r1" : idx === 1 ? "lb-rank r2" : idx === 2 ? "lb-rank r3" : "lb-rank";
            const cells = agg ? [
                el("td", { class: `num ${rankCls}` }, String(idx + 1)),
                el("td", { class: "lb-c-cmp" }, cb),
                polCell,
                el("td", {}, engineBadge(r.engineMode)),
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
                el("td", { class: `num ${rankCls}` }, String(idx + 1)),
                el("td", { class: "lb-c-cmp" }, cb),
                polCell,
                el("td", {}, engineBadge(r.engineMode)),
                stepsCell(r.lineage),
                tdNum("score_max", el("span", { class: "lb-score-hi" }, v(r.score, fmtInt)), "Single-episode replay score"),
                tdNum("pellets", v(r.pellets, fmtInt)),
                tdNum("level", v(r.levels, fmtInt)),
                tdNum("fastest", v(r.fastest, fmtTicksClock), r.fastest !== null ? `${fmtInt(r.fastest)} ticks (60 Hz)` : NR),
                tdNum("survival", v(r.deaths, fmtInt)),
                el("td", { class: "num" }, v(r.steps, fmtInt)),
                actionCell,
            ];
            return el("tr", { class: (isActive ? "lb-active" : "") + (picked ? " lb-picked" : "") }, ...cells);
        };

        tbl.replaceChildren(
            el("thead", {}, el("tr", {}, headCols.map(makeTh))),
            el("tbody", {}, shown.map(renderRow)),
        );
        const moreBtn = q("sfv-lb-more");
        moreBtn.hidden = rows.length <= LB_TOP;
        moreBtn.textContent = lb.expanded ? `Show top ${LB_TOP}` : `Show all ${rows.length}`;
        tbl.setAttribute("aria-label", `SkillForge leaderboard (${agg ? "aggregate evaluations" : "individual replays"})`);
    }

    // wire controls
    for (const btn of host.querySelectorAll(".lb-view-tabs button")) {
        btn.addEventListener("click", () => {
            if (state.view === btn.dataset.view) return;
            state.view = btn.dataset.view;
            state.suite = "";
            lb.expanded = false;
            lb.picked.clear();
            refreshFilters();
            render();
        });
    }
    for (const [id, key] of [["sfv-lb-sort", "sort"], ["sfv-lb-suite", "suite"], ["sfv-lb-engine", "engine"], ["sfv-lb-type", "type"], ["sfv-lb-objective", "objective"]]) {
        q(id).addEventListener("change", () => {
            state[key] = q(id).value;
            lb.expanded = false;
            render();
        });
    }
    q("sfv-lb-search").addEventListener("input", () => {
        state.search = q("sfv-lb-search").value;
        render();
    });
    q("sfv-lb-more").addEventListener("click", () => { lb.expanded = !lb.expanded; render(); });

    async function loadFromLab() {
        try {
            const r = await fetch("/api/library");
            if (!r.ok) throw new Error(`HTTP ${r.status}`);
            const lib = await r.json();
            const all = (lib.entries || []).filter((e) => ["local", "reference", "bundled", "imported"].includes(e.source));
            const localNames = new Set(all.filter((e) => e.source === "local").map((e) => e.name));
            lb.entries = all.filter((e) => !((e.source === "bundled" && localNames.has(e.original_run || e.provenance?.original_name))
                                             || (e.source === "reference" && localNames.has(e.name))));
        } catch (err) {
            lb.error = `Leaderboard unavailable: ${err.message}`;
            lb.loaded = false;
            render();
            return;
        }
        const evaluated = lb.entries.filter((e) => e.artifacts?.evaluation_history || e.artifacts?.training_summary).map(entryKey);
        lb.compare = {};
        const take = (d) => { for (const r of d.runs || []) lb.compare[r.name] = r; };
        if (evaluated.length) {
            try {
                const cr = await fetch(`/api/compare?runs=${encodeURIComponent(evaluated.join(","))}`);
                if (cr.ok) take(await cr.json());
            } catch { /* fall back gracefully */ }
        }
        lb.games = {};
        const standard = lb.entries.filter((e) => e.source === "local" && !e.hybrid);
        for (let i = 0; i < standard.length; i += 6) {
            await Promise.all(standard.slice(i, i + 6).map((e) =>
                fetch(`/api/games/${encodeURIComponent(e.name)}`).then((g) => g.ok ? g.json() : null)
                    .then((g) => { if (g?.files?.length) lb.games[e.name] = g.files; }).catch(() => {})));
        }
        lb.loaded = true;
        lb.error = null;
        // If no aggregate evaluations exist at all, default gracefully to Individual Replays
        refreshFilters();
        if (state.view === "aggregate" && filteredRows().length === 0) {
            state.view = "games";
            state.suite = "";
            refreshFilters();
        }
        render();
    }

    function setReplayFallback(listEntries, replayDataMap) {
        if (hasLab) return;
        lb.entries = entriesFromReplays(listEntries, replayDataMap);
        lb.compare = {};
        lb.games = {};
        lb.loaded = true;
        lb.error = null;
        refreshFilters();
        render();
    }

    if (hasLab) {
        render();
        loadFromLab();
    } else {
        render();
    }

    return {
        refresh: () => { if (hasLab) loadFromLab(); else render(); },
        setReplayFallback,
        syncActive: () => { if (lb.loaded) render(); },
    };
}
