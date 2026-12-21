// SkillForge Lab compare page: pick experiments (local runs, bundled examples, imported packages), plot their evaluation
// curves, final results and settings diff. Only results with the same evaluation protocol (eval_hash) are shown together.

let RUNS = [];
let selected = [];              // experiment keys in selection order (colours follow this order): run name, or bundled:/imported: id
let data = null;                // /api/compare result
let protocol = null;            // eval_hash of the protocol being shown ("" = no hash recorded)
let standaloneProtocol = null;  // eval_hash of the standalone/extended evaluation group being shown
const params = new URLSearchParams(location.search);
let suite = params.get("suite") || "sto_fixed";
let metrics = (params.get("metrics") || "completion_rate,first_level_fraction").split(",").filter((m) => METRICS[m]);
selected = (params.get("runs") || "").split(",").filter(Boolean);
let groupSeeds = params.get("seeds") !== "lines";        // runs that differ only in their seed: one line (mean, with a min-max band)
let barMetric = params.get("bar") || "completion";
// the Models table shows one page at a time; the page size is remembered in this browser
const PAGE_SIZES = [5, 10, 15];
let pageSize = PAGE_SIZES.includes(Number(localStorage.getItem("skillforge.compare.pageSize"))) ? Number(localStorage.getItem("skillforge.compare.pageSize")) : 5;
let page = 0;

function colorOf(name) { return RUN_COLORS[selected.indexOf(name) % RUN_COLORS.length]; }
function labelOf(r) { return r.label || r.name; }

function weightsText(w) {
    if (!w) return "—";
    return Object.entries(w).filter(([, v]) => v !== 0).map(([k, v]) => `${k} ${v}`).join(" · ") || "all zero";
}

function syncUrl() {
    const p = new URLSearchParams();
    if (selected.length) p.set("runs", selected.join(","));
    if (suite !== "sto_fixed") p.set("suite", suite);
    if (metrics.join(",") !== "completion_rate,first_level_fraction") p.set("metrics", metrics.join(","));
    if (!groupSeeds) p.set("seeds", "lines");
    if (barMetric !== "completion") p.set("bar", barMetric);
    history.replaceState(null, "", location.pathname + (p.toString() ? "?" + p : ""));
}

async function loadRuns() {
    try {
        const d = await api("library");
        RUNS = d.entries.map((e) => ({
            name: e.source === "local" ? e.name : e.id, label: e.display_name || e.name, source: e.source, status: e.status, objective: e.objective, weights: e.weights,
            timesteps: e.training_budget, timesteps_done: e.timesteps_done, seed: e.seed, started: e.provenance.started,
            eval_hash: e.hashes.evaluation || e.hashes.stored_evaluation, hybrid: e.hybrid || null, classification: e.classification || null,
            lineage: e.lineage || null, replay_only: !e.artifacts.evaluation_history && !e.artifacts.training_summary,
        }));
        $("server-status").textContent = "";
    } catch (e) { $("server-status").textContent = "server not reachable"; return; }
    selected = selected.filter((n) => RUNS.some((r) => r.name === n));
    renderRuns();
}

function renderRuns() {
    const src = $("source-filter").value;
    const rows = RUNS.filter((r) => !src || r.source === src);
    $("run-count").textContent = `${rows.length} model${rows.length === 1 ? "" : "s"}`;
    const pages = Math.max(1, Math.ceil(rows.length / pageSize));
    page = Math.min(Math.max(0, page), pages - 1);
    renderPager(rows.length, pages);
    const tb = $("runs-table").querySelector("tbody");
    tb.innerHTML = "";
    if (!rows.length) tb.append(el("tr", {}, el("td", { colspan: 10, class: "empty" }, !RUNS.length ? el("span", {}, "No models to compare yet. ", el("a", { href: "/experiments.html" }, "Train a model"), " or ", el("a", { href: "/library.html" }, "import one"), "; trained models appear here with their evaluation curves.") : src === "local" ? "No runs in runs/ yet." : "Nothing here yet.")));
    for (const r of rows.slice(page * pageSize, (page + 1) * pageSize)) {
        const on = selected.includes(r.name);
        const tr = el("tr", { class: on ? "sel" : "", title: r.name },
            el("td", {}, el("input", { type: "checkbox", checked: on, tabindex: -1 })),
            el("td", { class: "mono" }, on ? el("i", { class: "swatch", style: `background:${colorOf(r.name)}` }) : null, labelOf(r)),
            el("td", {}, el("span", { class: "tag" }, { local: "local", reference: "reference", bundled: "bundled", imported: "imported" }[r.source] || r.source), r.replay_only ? el("span", { class: "tag", title: "no evaluation history; settings and replays only" }, "replay only") : null),
            el("td", {}, el("span", { class: `badge ${r.status === "replay_only" ? "" : r.status}` }, r.status.replace("_", " "))),
            el("td", {}, r.objective || "—"),
            el("td", { class: "hint" }, weightsText(r.weights)),
            el("td", { class: "num", title: r.lineage && (r.lineage.inherited_ppo_steps > 0 || r.lineage.status !== "complete")
                ? `Current run: ${fmt.int(r.timesteps_done)} steps · Inherited PPO: ${r.lineage.inherited_ppo_steps != null ? fmt.int(r.lineage.inherited_ppo_steps) + " steps" : "unknown"} · Cumulative PPO: ${r.lineage.cumulative_ppo_steps != null ? fmt.int(r.lineage.cumulative_ppo_steps) + " steps" : "unknown"}${r.lineage.bc_samples ? ` · BC samples (separate): ${fmt.int(r.lineage.bc_samples)}` : ""}` : "" },
                r.lineage && r.lineage.status === "complete" && r.lineage.inherited_ppo_steps > 0 && r.lineage.cumulative_ppo_steps != null
                    ? [el("div", {}, `Cumulative PPO: ${fmt.steps(r.lineage.cumulative_ppo_steps)}${r.lineage.provisional ? " (provisional)" : ""}`),
                       el("div", { class: "hint" }, `Current run: ${r.status === "finished" || r.status === "replay_only" ? fmt.steps(r.status === "finished" ? r.timesteps_done : r.timesteps) : `${fmt.steps(r.timesteps_done)} / ${fmt.steps(r.timesteps)}`}`)]
                    : [r.status === "finished" || r.status === "replay_only" ? fmt.steps(r.status === "finished" ? r.timesteps_done : r.timesteps) : `${fmt.steps(r.timesteps_done)} / ${fmt.steps(r.timesteps)}`,
                       r.lineage && r.lineage.status && r.lineage.status !== "complete"
                           ? el("div", { class: "hint" }, `Cumulative PPO: unknown (lineage ${r.lineage.status})`) : null]),
            el("td", { class: "num" }, r.seed ?? "—"),
            el("td", {}, r.started ? r.started.replace("T", " ") : "—"),
            el("td", { title: r.hybrid ? `skills: ${r.hybrid.skills.map((s) => s.skill_id).join(", ") || "not recorded"} · evaluation ${r.eval_hash || "not recorded"}` : `evaluation ${r.eval_hash || "not recorded"}` },
               modelClassBadge(r.classification)));
        tr.addEventListener("click", () => toggle(r.name));
        tb.append(tr);
    }
}

// the bar under the Models table: first / previous / page numbers / next / last, the range shown and the page size
function renderPager(total, pages) {
    const go = (p) => { page = p; renderRuns(); };
    const btn = (label, p, title, current) => {
        const b = el("button", { type: "button", class: "small" + (current ? " primary" : ""), title, disabled: !current && (p < 0 || p >= pages || p === page) }, label);
        if (!current) b.addEventListener("click", () => go(p));
        return b;
    };
    // the first, the last and the pages around the current one, with … for the gaps
    const nums = [...new Set([0, pages - 1, page - 1, page, page + 1].filter((p) => p >= 0 && p < pages))].sort((a, b) => a - b);
    const numbers = nums.flatMap((p, i) => [i && p - nums[i - 1] > 1 ? el("span", { class: "hint gap" }, "…") : null, btn(String(p + 1), p, `page ${p + 1}`, p === page)]);
    const size = el("select", { title: "models per page" }, PAGE_SIZES.map((n) => el("option", { value: n, selected: n === pageSize }, String(n))));
    size.addEventListener("change", () => {
        const first = page * pageSize;                     // keep the first row that was shown on the new page
        pageSize = Number(size.value);
        localStorage.setItem("skillforge.compare.pageSize", pageSize);
        page = Math.floor(first / pageSize);
        renderRuns();
    });
    $("runs-pager").replaceChildren(
        el("span", { class: "hint" }, total ? `${page * pageSize + 1}–${Math.min(total, (page + 1) * pageSize)} of ${total}` : "0 of 0",
           selected.length ? ` · ${selected.length} selected` : ""),
        el("span", { class: "pager-nav" }, btn("«", 0, "first page"), btn("‹", page - 1, "previous page"), numbers, btn("›", page + 1, "next page"), btn("»", pages - 1, "last page")),
        el("label", { class: "hint pager-size" }, "Per page", size));
}

function toggle(name) {
    selected = selected.includes(name) ? selected.filter((n) => n !== name) : [...selected, name];
    syncUrl();
    renderRuns();
    loadCompare();
}

let compareSeq = 0;
async function loadCompare() {
    const seq = ++compareSeq;
    if (!selected.length) { data = null; render(); return; }
    try {
        const d = await api(`compare?runs=${encodeURIComponent(selected.join(","))}`);
        if (seq === compareSeq) { data = d; render(); }
    } catch (e) { toast(e.message); }
}

// ---- evaluation protocols --------------------------------------------------------------------------------------

function groups() {
    const g = new Map();
    for (const r of data.runs) { const k = r.eval_hash || ""; g.set(k, [...(g.get(k) || []), r]); }
    return g;
}

function activeProtocol() {
    const g = groups();
    if (protocol === null || !g.has(protocol)) {
        const first = data.runs.find((r) => r.history.rows.length) || data.runs[0];
        protocol = first.eval_hash || "";
    }
    return protocol;
}

function visibleRuns() { return data.runs.filter((r) => (r.eval_hash || "") === activeProtocol()); }
function curveRuns() { return visibleRuns().filter((r) => r.history.rows.length); }

function render() {
    const show = !!data && data.runs.length > 0;
    $("results").style.display = show ? "" : "none";
    $("final-panel").style.display = show ? "" : "none";
    $("diff-panel").style.display = show ? "" : "none";
    $("cost-panel").style.display = show ? "" : "none";
    $("outcome-panel").style.display = show ? "" : "none";
    $("skilluse-panel").style.display = show && data.runs.some((r) => r.skill_history?.length) ? "" : "none";
    const hasStandalone = show && data.runs.some((r) => (r.standalone_evaluations || []).length);
    $("standalone-panel").style.display = hasStandalone ? "" : "none";
    $("replay-panel").style.display = show && data.runs.some((r) => r.replays?.length) ? "" : "none";
    if (!show) return;
    renderControls();
    renderWarnings();
    renderCharts();
    renderFinal();
    renderOutcomes();
    renderSkillUse();
    renderCost();
    if (hasStandalone) renderStandalone();
    renderReplays();
    renderDiff();
}

function availableSuites() {
    const s = new Set();
    for (const r of curveRuns()) for (const c of r.history.columns) { const m = c.match(/^(.*)_completion_rate$/); if (m) s.add(m[1]); }
    return [...s];
}

function renderControls() {
    const g = groups(), wrap = $("protocol-wrap"), psel = $("protocol");
    wrap.style.display = g.size > 1 ? "" : "none";
    psel.innerHTML = "";
    for (const [h, rs] of g) {
        const limits = [...new Set(rs.map((r) => r.max_episode_steps).filter((v) => Number.isInteger(v)))];
        const limStr = limits.length === 1 ? ` · ${fmt.int(limits[0])} max steps` : "";
        psel.append(el("option", { value: h }, `${h ? h.slice(0, 8) : "no hash recorded"}${limStr} · ${rs.map(labelOf).join(", ")}`));
    }
    psel.value = activeProtocol();
    const sel = $("suite");
    const suites = availableSuites();
    if (suites.length && !suites.includes(suite)) suite = suites.includes("sto_fixed") ? "sto_fixed" : suites[0];
    sel.innerHTML = "";
    for (const s of suites) sel.append(el("option", { value: s }, `${s}${SUITE_HELP[s] ? " (" + SUITE_HELP[s] + ")" : ""}`));
    sel.value = suite;
    const box = $("metric-checks");
    box.innerHTML = "";
    for (const [key, m] of Object.entries(METRICS)) {
        const cb = el("input", { type: "checkbox", checked: metrics.includes(key) });
        cb.addEventListener("change", () => {
            metrics = Object.keys(METRICS).filter((k) => (k === key ? cb.checked : metrics.includes(k)));
            syncUrl(); renderCharts();
        });
        box.append(el("label", {}, cb, m.label));
    }
}

function renderWarnings() {
    const box = $("warnings");
    box.innerHTML = "";
    const g = groups();
    if (g.size > 1) {
        const shown = visibleRuns().map(labelOf).join(", ");
        const others = data.runs.filter((r) => (r.eval_hash || "") !== activeProtocol());
        const allLimits = new Set(data.runs.map((r) => r.max_episode_steps).filter((v) => Number.isInteger(v)));
        const limitNote = allLimits.size > 1 ? " These runs have different episode step limits, so direct comparison is disabled." : "";
        box.append(el("div", { class: "msg warn" }, el("b", {}, "Different evaluation settings. "),
            `Evaluation results are only shown together when the evaluation protocol and episode step limit match.${limitNote} Showing: ${shown}. Not shown: `,
            others.map(labelOf).join(", "), ". Pick the other group under Evaluation protocol to see them.",
            el("span", { class: "hint", title: [...g.keys()].map((h) => h || "not recorded").join(", ") }, " (eval_hash)")));
    } else if (data.eval_hash_unknown?.length && data.runs.length > 1) {
        box.append(el("div", { class: "hint", style: "margin-bottom:8px" }, `Evaluation settings are not recorded for ${data.eval_hash_unknown.join(", ")}, so whether they match cannot be checked.`));
    }
    const types = new Set(visibleRuns().map((r) => RUNS.find((x) => x.name === r.name)?.classification?.policy || "standard"));
    if (types.size > 1 && types.has("hybrid")) box.append(el("div", { class: "msg info" }, "Runs with and without selectable capabilities: hybrid policies can also pick skills, so compare them on game metrics, which both record."));
    if (types.has("skill_aware") && types.size > 1) box.append(el("div", { class: "msg info" }, "Skill-aware PPO is the information-only control: it sees the capabilities but cannot select them. " +
        "Compare it with Standard PPO to see the effect of the extra observations alone, and with Hybrid PPO to see the effect of executing capabilities."));
    const objectives = new Set(visibleRuns().map((r) => r.objective));
    if (objectives.size > 1) {
        box.append(el("div", { class: "msg info" },
            "These runs use different objectives, so their training rewards are not comparable. The charts use game metrics, which are."));
    }
    const only = data.runs.filter((r) => !r.history.rows.length && !r.summary);
    if (only.length) box.append(el("div", { class: "msg info" }, `Replay-only, no evaluation curves or training history: ${only.map(labelOf).join(", ")}. Their settings and individual replays are shown below.`));
    if (selected.length === 1) box.append(el("div", { class: "hint", style: "margin-bottom:10px" }, "Select another experiment to compare."));
}

// ---- setups: runs with the same training settings except the seed --------------------------------------------------
// The training hash leaves the seed out, so seeds of one setup share it (and, being shown together, the evaluation hash).
// A run without a recorded training hash is a setup of its own.
function setups(runs) {
    const m = new Map();
    for (const r of runs) {
        const k = groupSeeds && r.training_hash ? `${r.training_hash}|${r.eval_hash || ""}` : `run:${r.name}`;
        m.set(k, [...(m.get(k) || []), r]);
    }
    return [...m.values()].map((list) => {
        const strip = (r) => labelOf(r).replace(/[_-]?(s|seed)\d+$/i, "");
        const base = list.every((r) => strip(r) === strip(list[0])) ? strip(list[0]) : `${labelOf(list[0])} …`;
        return { runs: list, color: colorOf(list[0].name), name: list.length > 1 ? `${base} · ${list.length} seeds` : labelOf(list[0]) };
    });
}

// one setup's curve: the mean of its seeds at each evaluation (matched by order; seeds evaluate at the same steps), and the
// lowest and highest seed as a band. Evaluations only some seeds reached (one still training) are left out.
function setupCurve(setup, column) {
    const per = setup.runs.map((r) => historyPoints(r.history, column).filter((p) => p.y !== null));
    if (per.length === 1) return { points: per[0], band: null };
    const n = Math.min(...per.map((p) => p.length)), points = [], band = [];
    for (let i = 0; i < n; i++) {
        const at = per.map((p) => p[i]), ys = at.map((p) => p.y), x = Math.round(at.reduce((a, p) => a + p.x, 0) / at.length);
        points.push({ x, y: ys.reduce((a, b) => a + b, 0) / ys.length, label: at.every((p) => p.label === "final") ? "final" : undefined });
        band.push({ x, lo: Math.min(...ys), hi: Math.max(...ys) });
    }
    return { points, band };
}

function renderCharts() {
    const box = $("charts");
    box.innerHTML = "";
    const runs = curveRuns(), groups = setups(runs);
    for (const key of metrics) {
        const m = METRICS[key];
        const c = el("div");
        box.append(c);
        const curves = groups.map((g) => ({ g, ...setupCurve(g, `${suite}_${key}`) }));
        drawChart(c, {
            title: `${m.label} · ${suite}`, sub: m.help + (curves.some((x) => x.band) ? " · line = mean of the seeds, band = lowest to highest seed" : ""),
            min: m.min, max: m.max, format: m.format,
            series: curves.map(({ g, points }) => ({ name: g.name, color: g.color, points })),
            bands: curves.filter((x) => x.band).map(({ g, band }) => ({ color: g.color, points: band })),
        });
    }
    if (!metrics.length) box.append(el("div", { class: "empty" }, "Choose at least one chart."));
    if (!runs.length) box.prepend(el("div", { class: "empty" }, "None of the selected models has evaluation history."));
}

function finalRow(r) {
    // final_eval summary when finished; otherwise the latest eval_history row
    const fe = r.summary?.final_eval?.[suite];
    if (fe) {
        return {
            source: "final", at: r.summary.total_timesteps, completion: fe.completion_rate,
            pellets: fe.first_level_fraction?.mean, pelletsMax: fe.first_level_fraction?.max,
            score: fe.score?.mean, scoreStd: fe.score?.std, scoreMax: fe.score?.max,
            deaths: fe.deaths?.mean, levels: fe.levels_cleared?.mean, episodes: fe.episodes,
            firstEval: r.summary.first_eval_completion_timesteps?.[suite] ?? null,
            trainClears: r.summary.training_episodes?.episodes_clearing_a_level,
            trainEpisodes: r.summary.training_episodes?.episodes,
            firstTrainClear: r.summary.training_episodes?.first_level_clear_timesteps,
        };
    }
    const rows = r.history.rows;
    const last = rows[rows.length - 1];
    if (!last) return { source: "none" };
    const firstEvalRow = rows.find((x) => (x[`${suite}_completion_rate`] || 0) > 0);
    return {
        source: "latest", at: last.timesteps, completion: last[`${suite}_completion_rate`],
        pellets: last[`${suite}_first_level_fraction`], pelletsMax: last[`${suite}_first_level_fraction_max`],
        score: last[`${suite}_score`], scoreStd: last[`${suite}_score_std`], scoreMax: last[`${suite}_score_max`],
        deaths: last[`${suite}_deaths`], levels: last[`${suite}_levels_cleared`],
        firstEval: firstEvalRow ? firstEvalRow.timesteps : null,
    };
}

// the final results as bars: one bar per setup (the mean of its seeds), one dot per run
const BAR_METRICS = {
    completion: { label: "Cleared level 1", help: "share of the evaluation games that cleared level 1", format: (v) => fmt.pct(v, 0), max: 1, get: (f) => f.completion },
    score: { label: "Game score", help: "mean points per evaluation game", format: (v) => fmt.int(v), get: (f) => f.score },
    pellets: { label: "Level 1 pellets eaten", help: "mean share of level 1's 244 pellets", format: (v) => fmt.pct(v, 0), max: 1, get: (f) => f.pellets },
    deaths: { label: "Lives lost", help: "mean lives lost per game (3 per game; fewer is better)", format: (v) => fmt.num(v, 2), max: 3, get: (f) => f.deaths, low: true },
};
function renderBars() {
    const M = BAR_METRICS[barMetric] || BAR_METRICS.completion;
    $("bar-metric").value = barMetric;
    const bars = setups(visibleRuns()).map((g) => {
        const pts = g.runs.map((r) => ({ y: M.get(finalRow(r)), label: labelOf(r) })).filter((p) => typeof p.y === "number");
        return { name: g.name, color: g.color, value: pts.length ? pts.reduce((a, p) => a + p.y, 0) / pts.length : null, points: g.runs.length > 1 ? pts : [] };
    }).filter((b) => b.value !== null).sort((a, b) => (M.low ? a.value - b.value : b.value - a.value));
    const best = bars[0];
    drawBars($("final-bars"), {
        title: `${M.label} · ${suite}`, help: M.help, format: M.format, max: M.max,
        sub: `${M.help}${bars.some((b) => b.points.length) ? " · bar = mean of the seeds, dots = each seed" : ""}`,
        headline: best && bars.length > 1 ? { value: M.format(best.value), text: `${best.name}, the ${M.low ? "lowest" : "highest"} of ${bars.length}` } : null,
        bars,
    });
}

function renderFinal() {
    $("final-suite").textContent = `· ${suite}`;
    renderBars();
    const rows = visibleRuns().map((r) => ({ r, f: finalRow(r) }));
    // best per column: higher is better unless noted; first clear timesteps: lower is better (null = never)
    const cols = [
        { k: "completion", label: "Completion rate", fmt: (f) => fmt.pct(f.completion, 0), better: "max" },
        { k: "pellets", label: "Pellet fraction (mean / max)", fmt: (f) => `${fmt.pct(f.pellets)} / ${fmt.pct(f.pelletsMax, 0)}`, better: "max" },
        { k: "score", label: "Score (mean ± std / max)", fmt: (f) => `${fmt.int(f.score)} ± ${fmt.int(f.scoreStd)} / ${fmt.int(f.scoreMax)}`, better: "max" },
        { k: "deaths", label: "Deaths", fmt: (f) => fmt.num(f.deaths, 2), better: "min" },
        { k: "levels", label: "Levels cleared", fmt: (f) => fmt.num(f.levels, 2), better: "max" },
        { k: "firstEval", label: "First eval clear at", fmt: (f) => f.firstEval ? fmt.int(f.firstEval) : "never", better: "min" },
        { k: "trainClears", label: "Training episodes clearing", fmt: (f) => f.trainClears === undefined ? "—" : `${fmt.int(f.trainClears)} / ${fmt.int(f.trainEpisodes)}`, better: "max" },
        { k: "firstTrainClear", label: "First training clear", fmt: (f) => f.trainClears === undefined ? "—" : f.firstTrainClear ? fmt.int(f.firstTrainClear) : "never", better: "min" },
    ];
    const best = {};
    const scored = rows.filter(({ f }) => f.source !== "none");
    if (scored.length > 1) {
        for (const c of cols) {
            const vals = scored.map(({ f }) => f[c.k]).filter((v) => typeof v === "number");
            if (vals.length) best[c.k] = c.better === "max" ? Math.max(...vals) : Math.min(...vals);
        }
    }
    const t = $("final-table");
    t.innerHTML = "";
    t.append(el("thead", {}, el("tr", {}, el("th", {}, "Experiment"), el("th", {}, "Evaluated"),
        cols.map((c) => el("th", { class: "num" }, c.label)))));
    t.append(el("tbody", {}, rows.map(({ r, f }) => el("tr", {},
        el("td", { class: "mono" }, el("i", { class: "swatch", style: `background:${colorOf(r.name)}` }), labelOf(r)),
        el("td", { class: "hint" }, f.source === "final" ? `final, ${fmt.steps(f.at)}` : f.source === "latest" ? `latest (${r.status}), ${fmt.steps(f.at)}` : "no aggregate evaluation (replay only)"),
        cols.map((c) => el("td", { class: "num" + (typeof f[c.k] === "number" && f[c.k] === best[c.k] ? " best" : "") }, f.source === "none" ? "—" : c.fmt(f)))))));
}

// ---- game outcomes: every game of the last evaluation ---------------------------------------------------------------

function episodesOf(r) { return r.episodes?.suites?.[suite] || []; }
function evalLabel(r) { return r.episodes ? (r.episodes.label === "final" ? "final" : `at ${fmt.steps(r.episodes.timesteps)}`) : ""; }

// the level a game reached: levels cleared + 1, with level 4 and beyond together
const LEVEL_PARTS = [
    { name: "Level 1 (never cleared it)", color: "#f2786c" },
    { name: "Level 2", color: "#e9a23b" },
    { name: "Level 3", color: "#5bc98a" },
    { name: "Level 4+", color: "#4fc3d0" },
];

function renderOutcomes() {
    $("outcome-suite").textContent = `· ${suite}`;
    const runs = visibleRuns().filter((r) => episodesOf(r).length);
    const missing = visibleRuns().filter((r) => !episodesOf(r).length).map(labelOf);
    const note = missing.length ? ` · no per-game results recorded for ${missing.join(", ")}` : "";
    drawBoxes($("score-boxes"), {
        title: `Game score, every game · ${suite}`, format: (v) => fmt.int(v),
        sub: "box = middle half of the games, line = median, whiskers = lowest and highest, dots = each game" + note,
        help: "A taller spread means a less consistent model. A model can have a good average from a few great games and many bad ones.",
        groups: runs.map((r) => ({ name: labelOf(r), color: colorOf(r.name), values: episodesOf(r).map((e) => e.score ?? 0),
                                   labels: episodesOf(r).map((e, k) => `${labelOf(r)} · game ${k + 1} (${evalLabel(r)})`) })),
        empty: "None of the selected models recorded per-game results.",
    });
    drawStackedBars($("level-bars"), {
        title: `Level reached · ${suite}`, sub: `share of the games that ended on each level${note}`,
        help: "The level each game was on when it ended: level 1 means it never cleared the first maze.",
        parts: LEVEL_PARTS,
        rows: runs.map((r) => {
            const counts = LEVEL_PARTS.map(() => 0);
            for (const e of episodesOf(r)) counts[Math.min(LEVEL_PARTS.length - 1, Math.max(0, e.levels_cleared ?? 0))] += 1;
            return { name: labelOf(r), counts };
        }),
        empty: "None of the selected models recorded per-game results.",
    });
    drawScatter($("score-scatter"), {
        title: `Score against game length · ${suite}`, xLabel: "game length (agent steps)", yLabel: "score", format: (v) => fmt.int(v), xFormat: (v) => fmt.int(v),
        sub: `one dot per game · up and to the left = scores by eating fast, up and to the right = scores by surviving long${note}`,
        help: "Each dot is one evaluation game: how many steps it lasted and how many points it scored.",
        series: runs.map((r) => ({ name: labelOf(r), color: colorOf(r.name),
            points: episodesOf(r).map((e, k) => ({ x: e.steps, y: e.score ?? 0, label: `game ${k + 1} · ${e.levels_cleared ?? 0} level${e.levels_cleared === 1 ? "" : "s"} cleared · ${e.deaths ?? "?"} lives lost · ${e.truncated ? "truncated at step limit" : "natural game over"}` }))
                .filter((p) => typeof p.x === "number") })),
        empty: "No game lengths recorded: this chart needs the Lab server restarted after the update, or runs with per-game results.",
    });
}

// ---- skill use over training: one chart per hybrid model -------------------------------------------------------------

const MOVE_NAMES = new Set(["noop", "up", "down", "left", "right"]);
function renderSkillUse() {
    $("skilluse-suite").textContent = `· evaluation suite ${suite}`;
    const box = $("skilluse-charts");
    box.querySelectorAll(".chart").forEach((c) => c._chart?.destroy());
    box.innerHTML = "";
    for (const r of data.runs.filter((x) => x.skill_history?.length)) {
        const evals = r.skill_history.filter((h) => h.suites?.[suite]);
        const skills = [...new Set(evals.flatMap((h) => Object.keys(h.suites[suite]).filter((a) => !MOVE_NAMES.has(a))))];
        const names = r.episodes?.skill_names || {};
        const series = skills.map((a, k) => ({
            name: names[a] || a, color: SKILL_COLORS[k % SKILL_COLORS.length],
            points: evals.map((h) => {
                const counts = h.suites[suite], total = Object.values(counts).reduce((x, y) => x + y, 0);
                return { x: h.timesteps, y: total ? (counts[a] || 0) / total : 0 };
            }),
        }));
        const c = el("div");
        box.append(c);
        const last = series.reduce((a, s) => a + (s.points[s.points.length - 1]?.y || 0), 0);
        drawStackedArea(c, {
            title: labelOf(r), format: (v) => fmt.pct(v, 0), max: 0.5,
            sub: `${evals.length} evaluation${evals.length === 1 ? "" : "s"} · skills made ${fmt.pct(last, 0)} of the decisions at the last one`,
            series, empty: `No evaluation of ${suite} recorded skill picks.`,
        });
    }
}

// recorded values only: null/undefined is "not recorded", which is different from a measured 0
const NR = "not recorded";
const rec = (v, f) => (v === null || v === undefined ? NR : f(v));

function renderCost() {
    $("cost-suite").textContent = `· evaluation suite ${suite}`;
    const runs = data.runs;
    const t = $("cost-table");
    t.replaceChildren(
        el("thead", {}, el("tr", {}, ["Experiment", "Policy", "Training duration", "Steps / s", "Steps / s excl. evaluation", "Evaluation time",
            "Skill selection (training)", `Skill selection (${suite})`, "Interpreter steps per step"].map((h, i) => el("th", { class: i >= 2 ? "num" : "" }, h)))),
        el("tbody", {}, runs.map((r) => {
            const m = r.metrics || {}, tr = m.training || {}, cap = m.capabilities;
            const hybrid = r.classification ? r.classification.policy === "hybrid" : m.experiment_type === "hybrid_ppo";      // skill-aware runs select no capabilities: no usage columns
            const ev = cap?.evaluation?.[suite];
            const skillCell = (u, src) => !hybrid ? "—" : !u ? NR : rec(u.selection_rate, (v) => fmt.pct(v, 2));
            return el("tr", {},
                el("td", { class: "mono" }, el("i", { class: "swatch", style: `background:${colorOf(r.name)}` }), labelOf(r)),
                el("td", {}, r.classification ? modelClassLabel(r.classification) : hybrid ? "hybrid PPO" : m.experiment_type ? "standard PPO" : NR),
                el("td", { class: "num" }, rec(tr.wall_seconds, fmt.dur)),
                el("td", { class: "num" }, rec(tr.steps_per_second, fmt.int)),
                el("td", { class: "num" }, rec(tr.steps_per_second_excluding_eval, fmt.int)),
                el("td", { class: "num" }, rec(tr.eval_seconds, fmt.dur)),
                el("td", { class: "num", title: cap?.training_source || "" }, skillCell(cap?.training)),
                el("td", { class: "num", title: cap?.evaluation_source ? `${cap.evaluation_source}, evaluation ${cap.evaluation_label}` : "" }, skillCell(ev)),
                el("td", { class: "num", title: cap?.cost_note || "" }, !hybrid ? "—" : rec(cap?.training?.mean_interpreter_steps, (v) => fmt.num(v, 1))));
        })));
    // one row per capability of every hybrid run: how often it was available and chosen
    const rows = runs.flatMap((r) => {
        const cap = r.metrics?.capabilities;
        if (!cap) return [];
        const ev = cap.evaluation?.[suite];
        const names = [...new Set([...(cap.training?.skills || []), ...(ev?.skills || [])].map((s) => s.name))];
        return names.map((n) => ({ r, n, tr: cap.training?.skills.find((s) => s.name === n), ev: ev?.skills.find((s) => s.name === n), never: cap.training?.never_chosen?.includes(n) }));
    });
    const s = $("skill-table");
    if (!rows.length) {
        s.replaceChildren(el("tbody", {}, el("tr", {}, el("td", { class: "empty" },
            runs.some((r) => r.classification ? r.classification.policy === "hybrid" : r.metrics?.experiment_type === "hybrid_ppo") ? "The hybrid runs selected here recorded no per-skill usage."
                : "No hybrid PPO run selected: standard and skill-aware PPO select no capabilities."))));
        return;
    }
    const pct = (v) => rec(v, (x) => fmt.pct(x, 2));
    s.replaceChildren(
        el("thead", {}, el("tr", {}, ["Experiment", "Capability", "Available (training)", "Chosen when available", "Chosen (training)", "Times chosen",
            `Available (${suite})`, `Chosen (${suite})`].map((h, i) => el("th", { class: i >= 2 ? "num" : "" }, h)))),
        el("tbody", {}, rows.map(({ r, n, tr, ev, never }) => el("tr", {},
            el("td", { class: "mono" }, el("i", { class: "swatch", style: `background:${colorOf(r.name)}` }), labelOf(r)),
            el("td", { class: "mono" }, n, never ? el("span", { class: "hint" }, " · never chosen") : null),
            el("td", { class: "num" }, pct(tr?.available_rate)), el("td", { class: "num" }, pct(tr?.chosen_when_available)),
            el("td", { class: "num" }, pct(tr?.chosen_rate)), el("td", { class: "num" }, rec(tr?.chosen, fmt.int)),
            el("td", { class: "num" }, pct(ev?.available_rate)), el("td", { class: "num" }, pct(ev?.chosen_rate))))));
}

function renderStandalone() {
    $("standalone-suite").textContent = `· ${suite}`;
    const all = [];
    for (const r of data.runs) {
        for (const ev of (r.standalone_evaluations || [])) {
            const eff = ev.max_episode_steps ?? ev.eval_protocol?.max_episode_steps ?? r.max_episode_steps ?? null;
            const cfg = ev.configured_max_episode_steps ?? r.max_episode_steps ?? null;
            const ext = !!ev.extended_evaluation || (eff != null && cfg != null && Number(eff) !== Number(cfg));
            all.push({ r, ev, eff, cfg, ext, key: `${ev.eval_hash || ""}|${eff ?? ""}` });
        }
    }
    const groupsMap = new Map();
    for (const item of all) {
        groupsMap.set(item.key, [...(groupsMap.get(item.key) || []), item]);
    }
    if (standaloneProtocol === null || !groupsMap.has(standaloneProtocol)) {
        const extFirst = [...groupsMap.entries()].find(([, list]) => list.some((x) => x.ext));
        standaloneProtocol = extFirst ? extFirst[0] : [...groupsMap.keys()][0];
    }
    const psel = $("standalone-protocol");
    psel.replaceChildren(...[...groupsMap.entries()].map(([k, list]) => {
        const sample = list[0];
        const tag = sample.ext ? "Extended" : "Default";
        const lim = sample.eff != null ? `${fmt.int(sample.eff)} max steps` : "unknown limit";
        const hash = sample.ev.eval_hash ? sample.ev.eval_hash.slice(0, 8) : "no hash";
        return el("option", { value: k }, `${tag} · ${lim} · ${hash} (${list.length} eval${list.length === 1 ? "" : "s"})`);
    }));
    psel.value = standaloneProtocol;
    const warnBox = $("standalone-warnings");
    warnBox.replaceChildren();
    if (groupsMap.size > 1) {
        warnBox.append(el("div", { class: "msg warn", style: "margin-bottom:8px" },
            el("b", {}, "Different episode step limits / evaluation protocols. "),
            "Standalone and extended evaluations are strictly separated by eval_hash and episode step limit to prevent misleading direct comparisons. Switch the protocol selector above to inspect another group."));
    }
    const active = groupsMap.get(standaloneProtocol) || [];
    const activeSample = active[0];
    if (activeSample?.ext) {
        warnBox.append(el("div", { class: "msg info", style: "margin-bottom:8px" },
            el("span", { class: "badge running", style: "margin-right:6px" }, `Extended · ${fmt.int(activeSample.eff)} steps`),
            "These results use an evaluation-only extended episode limit and are not directly comparable to training-time final_eval results above."));
    }
    const fmtEndings = (sm) => {
        const eps = sm?.episodes;
        if (!eps) return "—";
        const trunc = sm.truncated_episodes ?? Math.round((sm.truncated_rate || 0) * eps);
        const nat = sm.natural_end_episodes ?? (eps - trunc);
        return `${nat} natural / ${trunc} truncated`;
    };
    const t = $("standalone-table");
    t.replaceChildren(
        el("thead", {}, el("tr", {}, ["Experiment", "Checkpoint", "Episode limit", "Score (mean ± std / max)", "Levels cleared", "Steps (mean / max)", "Episode endings", "Completion", "Deaths", "Recorded"].map((h, i) => el("th", { class: (i >= 3 && i <= 5) || i === 7 || i === 8 ? "num" : "" }, h)))),
        el("tbody", {}, active.map(({ r, ev, eff, ext }) => {
            const sm = ev.suites?.[suite];
            const notEvaluated = !sm && ev.partial_evaluation;
            return el("tr", {},
                el("td", { class: "mono" }, el("i", { class: "swatch", style: `background:${colorOf(r.name)}` }), labelOf(r)),
                el("td", {}, ev.label === "final" ? "final model" : `ckpt ${fmt.int(ev.label)}`,
                    ev.partial_evaluation ? el("div", {}, el("span", { class: "badge diag" }, `Partial · ${(ev.selected_suites || []).length}/${(ev.configured_suites || []).length || "?"}`)) : null),
                el("td", {}, el("span", { class: ext ? "badge running" : "tag" }, `${ext ? "Extended · " : "Default · "}${eff != null ? fmt.int(eff) : "?"}`)),
                notEvaluated
                    ? el("td", { colspan: 6, class: "hint" }, `Suite ${suite} was not evaluated in this partial run (evaluated: ${(ev.selected_suites || Object.keys(ev.suites || {})).join(", ") || "none"})`)
                    : [
                        el("td", { class: "num" }, sm?.score?.mean != null ? `${fmt.int(sm.score.mean)} ± ${fmt.int(sm.score.std ?? 0)} / ${fmt.int(sm.score.max ?? sm.score.mean)}` : "—"),
                        el("td", { class: "num" }, sm?.levels_cleared?.mean != null ? fmt.num(sm.levels_cleared.mean, 2) : "—"),
                        el("td", { class: "num" }, sm?.steps?.mean != null ? `${fmt.int(sm.steps.mean)} / ${fmt.int(sm.steps.max ?? sm.steps.mean)}` : "—"),
                        el("td", {}, fmtEndings(sm)),
                        el("td", { class: "num" }, sm?.completion_rate != null ? fmt.pct(sm.completion_rate, 0) : "—"),
                        el("td", { class: "num" }, sm?.deaths?.mean != null ? fmt.num(sm.deaths.mean, 2) : "—"),
                    ],
                el("td", { class: "hint" }, ev.created || "—"));
        })));
}

function renderReplays() {
    const t = $("replay-table");
    t.innerHTML = "";
    const rows = data.runs.flatMap((r) => (r.replays || []).map((p) => ({ r, p })));
    if (!rows.length) return;
    const suitesSeen = new Set(rows.map(({ p }) => `${p.suite}|${p.eval_hash}|${p.max_episode_steps ?? ""}`));
    const limitsSeen = new Set(rows.map(({ p }) => p.max_episode_steps).filter((v) => Number.isInteger(v)));
    t.append(el("thead", {}, el("tr", {}, ["Experiment", "Model", "Suite", "Episode", "Score", "Levels", "Pellets", "Deaths", "Steps", "Limit", "eval_hash", ""].map((h, i) => el("th", { class: i >= 4 && i <= 8 ? "num" : "" }, h)))));
    t.append(el("tbody", {}, rows.map(({ r, p }) => { const o = p.outcome; return el("tr", {},
        el("td", { class: "mono" }, el("i", { class: "swatch", style: `background:${colorOf(r.name)}` }), labelOf(r)),
        el("td", {}, p.checkpoint === "final" ? "final model" : `checkpoint ${fmt.int(p.checkpoint)}`),
        el("td", {}, `${p.suite ?? "?"}${p.deterministic === null || p.deterministic === undefined ? "" : p.deterministic ? " (argmax)" : " (sampled)"}`),
        el("td", {}, `${p.episode ?? "?"}${p.selected_by ? ` · ${p.selected_by}` : ""}`),
        el("td", { class: "num" }, fmt.int(o.score)), el("td", { class: "num" }, fmt.int(o.levels_cleared)), el("td", { class: "num" }, fmt.int(o.pellets_total)),
        el("td", { class: "num" }, fmt.int(o.deaths)),
        el("td", { class: "num", title: o.truncated ? "truncated at step limit" : (o.terminated ? "natural game over" : "") }, fmt.int(o.steps), o.truncated ? el("div", { class: "hint" }, "truncated") : null),
        el("td", {}, p.max_episode_steps != null ? el("span", { class: p.extended_evaluation ? "badge running" : "tag" }, `${p.extended_evaluation ? "Ext " : ""}${fmt.int(p.max_episode_steps)}`) : "—"),
        el("td", { class: "mono hint" }, p.eval_hash ? p.eval_hash.slice(0, 8) : "—"),
        el("td", {}, el("a", { class: "btn", href: p.url, target: "_blank", rel: "noopener" }, "Watch"))); })));
    const msg = $("replay-panel").querySelector(".msg");
    msg.querySelectorAll(".suite-warn").forEach((n) => n.remove());
    if (suitesSeen.size > 1) msg.append(el("div", { class: "suite-warn" }, el("b", {}, limitsSeen.size > 1 ? "These replays use different episode step limits or evaluation protocols. " : "These replays come from different suites or evaluation protocols. "), "Do not compare their scores directly."));
}

function renderDiff() {
    const t = $("diff-table");
    t.innerHTML = "";
    if (data.runs.length < 2) { t.append(el("tbody", {}, el("tr", {}, el("td", { class: "empty" }, "Select two or more models to see which settings differ.")))); return; }
    t.append(el("thead", {}, el("tr", {}, el("th", {}, "Setting"),
        data.runs.map((r) => el("th", {}, el("i", { class: "swatch", style: `background:${colorOf(r.name)}` }), labelOf(r))))));
    if (!data.diff.length) {
        t.append(el("tbody", {}, el("tr", {}, el("td", { colspan: data.runs.length + 1, class: "empty" }, "All settings are identical."))));
        return;
    }
    t.append(el("tbody", {}, data.diff.map((d) => el("tr", {}, el("td", { class: "key" }, d.key),
        data.runs.map((r) => el("td", { class: "diffval" }, fmt.value(d.values[r.name])))))));
}

$("suite").addEventListener("change", () => { suite = $("suite").value; syncUrl(); renderCharts(); renderFinal(); renderOutcomes(); renderSkillUse(); renderCost(); if (data?.runs?.some((r) => (r.standalone_evaluations || []).length)) renderStandalone(); });
$("group-seeds").checked = groupSeeds;
$("group-seeds").addEventListener("change", () => { groupSeeds = $("group-seeds").checked; syncUrl(); if (data) { renderCharts(); renderBars(); } });
$("bar-metric").addEventListener("change", () => { barMetric = $("bar-metric").value; syncUrl(); if (data) renderBars(); });
$("protocol").addEventListener("change", () => { protocol = $("protocol").value; render(); });
$("standalone-protocol").addEventListener("change", () => { standaloneProtocol = $("standalone-protocol").value; if (data) renderStandalone(); });
$("source-filter").addEventListener("change", () => { page = 0; renderRuns(); });
$("refresh").addEventListener("click", async () => { await loadRuns(); loadCompare(); });
$("select-none").addEventListener("click", () => { selected = []; syncUrl(); renderRuns(); loadCompare(); });

// keep running runs fresh
setInterval(async () => {
    if (RUNS.some((r) => r.status === "running") || (data && data.runs.some((r) => r.status === "running"))) {
        await loadRuns();
        if (selected.length) loadCompare();
    }
}, 10000);

loadRuns().then(loadCompare);
