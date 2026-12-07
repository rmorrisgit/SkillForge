// SkillForge Lab compare page: pick runs, plot their evaluation curves, final results and settings diff.

let RUNS = [];
let selected = [];              // run names in selection order (colours follow this order)
let data = null;                // /api/compare result
const params = new URLSearchParams(location.search);
let suite = params.get("suite") || "sto_fixed";
let metrics = (params.get("metrics") || "completion_rate,first_level_fraction").split(",").filter((m) => METRICS[m]);
selected = (params.get("runs") || "").split(",").filter(Boolean);

function colorOf(name) { return RUN_COLORS[selected.indexOf(name) % RUN_COLORS.length]; }

function weightsText(w) {
    if (!w) return "—";
    return Object.entries(w).filter(([, v]) => v !== 0).map(([k, v]) => `${k} ${v}`).join(" · ") || "all zero";
}

function syncUrl() {
    const p = new URLSearchParams();
    if (selected.length) p.set("runs", selected.join(","));
    if (suite !== "sto_fixed") p.set("suite", suite);
    if (metrics.join(",") !== "completion_rate,first_level_fraction") p.set("metrics", metrics.join(","));
    history.replaceState(null, "", location.pathname + (p.toString() ? "?" + p : ""));
}

async function loadRuns() {
    try { RUNS = (await api("runs")).runs; $("server-status").textContent = ""; }
    catch (e) { $("server-status").textContent = "server not reachable"; return; }
    selected = selected.filter((n) => RUNS.some((r) => r.name === n));
    renderRuns();
}

function renderRuns() {
    $("run-count").textContent = `${RUNS.length} run${RUNS.length === 1 ? "" : "s"}`;
    const tb = $("runs-table").querySelector("tbody");
    tb.innerHTML = "";
    if (!RUNS.length) tb.append(el("tr", {}, el("td", { colspan: 9, class: "empty" }, "No runs in runs/ yet.")));
    for (const r of RUNS) {
        const on = selected.includes(r.name);
        const tr = el("tr", { class: on ? "sel" : "" },
            el("td", {}, el("input", { type: "checkbox", checked: on, tabindex: -1 })),
            el("td", { class: "mono" }, on ? el("i", { class: "swatch", style: `background:${colorOf(r.name)}` }) : null, r.name),
            el("td", {}, el("span", { class: `badge ${r.status}` }, r.status)),
            el("td", {}, r.objective || "—"),
            el("td", { class: "hint" }, weightsText(r.weights)),
            el("td", { class: "num" }, r.status === "finished" ? fmt.steps(r.timesteps_done) : `${fmt.steps(r.timesteps_done)} / ${fmt.steps(r.timesteps)}`),
            el("td", { class: "num" }, r.seed ?? "—"),
            el("td", {}, r.started ? r.started.replace("T", " ") : "—"),
            el("td", { class: "mono hint" }, r.eval_hash ? r.eval_hash.slice(0, 8) : "—"));
        tr.addEventListener("click", () => toggle(r.name));
        tb.append(tr);
    }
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

function render() {
    const show = !!data && data.runs.length > 0;
    $("results").style.display = show ? "" : "none";
    $("final-panel").style.display = show ? "" : "none";
    $("diff-panel").style.display = show ? "" : "none";
    if (!show) return;
    renderControls();
    renderWarnings();
    renderCharts();
    renderFinal();
    renderDiff();
}

function availableSuites() {
    const s = new Set();
    for (const r of data.runs) for (const c of r.history.columns) { const m = c.match(/^(.*)_completion_rate$/); if (m) s.add(m[1]); }
    return [...s];
}

function renderControls() {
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
    if (data.eval_hash_mismatch) {
        box.append(el("div", { class: "msg bad" }, el("b", {}, "Evaluation protocols differ. "),
            "These runs have different eval_hash values, so their evaluation results are not comparable: ",
            Object.entries(data.eval_hashes).map(([n, h]) => `${n} ${h ? h.slice(0, 8) : "?"}`).join(", ")));
    }
    const objectives = new Set(data.runs.map((r) => r.objective));
    if (objectives.size > 1) {
        box.append(el("div", { class: "msg info" },
            "These runs use different objectives, so their training rewards are not comparable. The charts use game metrics, which are."));
    }
    if (selected.length === 1) box.append(el("div", { class: "hint", style: "margin-bottom:10px" }, "Select another run to compare."));
}

function renderCharts() {
    const box = $("charts");
    box.innerHTML = "";
    for (const key of metrics) {
        const m = METRICS[key];
        const c = el("div");
        box.append(c);
        lineChart(c, {
            title: `${m.label} · ${suite}`, sub: m.help, min: m.min, max: m.max, format: m.format,
            series: data.runs.map((r) => ({ name: r.name, color: colorOf(r.name), points: historyPoints(r.history, `${suite}_${key}`) })),
        });
    }
    if (!metrics.length) box.append(el("div", { class: "empty" }, "Choose at least one chart."));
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

function renderFinal() {
    $("final-suite").textContent = `· ${suite}`;
    const rows = data.runs.map((r) => ({ r, f: finalRow(r) }));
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
    if (rows.length > 1) {
        for (const c of cols) {
            const vals = rows.map(({ f }) => f[c.k]).filter((v) => typeof v === "number");
            if (vals.length) best[c.k] = c.better === "max" ? Math.max(...vals) : Math.min(...vals);
        }
    }
    const t = $("final-table");
    t.innerHTML = "";
    t.append(el("thead", {}, el("tr", {}, el("th", {}, "Run"), el("th", {}, "Evaluated"),
        cols.map((c) => el("th", { class: "num" }, c.label)))));
    t.append(el("tbody", {}, rows.map(({ r, f }) => el("tr", {},
        el("td", { class: "mono" }, el("i", { class: "swatch", style: `background:${colorOf(r.name)}` }), r.name),
        el("td", { class: "hint" }, f.source === "final" ? `final, ${fmt.steps(f.at)}` : f.source === "latest" ? `latest (${r.status}), ${fmt.steps(f.at)}` : "no evaluations"),
        cols.map((c) => el("td", { class: "num" + (typeof f[c.k] === "number" && f[c.k] === best[c.k] ? " best" : "") }, f.source === "none" ? "—" : c.fmt(f)))))));
}

function renderDiff() {
    const t = $("diff-table");
    t.innerHTML = "";
    if (data.runs.length < 2) { t.append(el("tbody", {}, el("tr", {}, el("td", { class: "empty" }, "Select two or more runs to see which settings differ.")))); return; }
    t.append(el("thead", {}, el("tr", {}, el("th", {}, "Setting"),
        data.runs.map((r) => el("th", {}, el("i", { class: "swatch", style: `background:${colorOf(r.name)}` }), r.name)))));
    if (!data.diff.length) {
        t.append(el("tbody", {}, el("tr", {}, el("td", { colspan: data.runs.length + 1, class: "empty" }, "All settings are identical."))));
        return;
    }
    t.append(el("tbody", {}, data.diff.map((d) => el("tr", {}, el("td", { class: "key" }, d.key),
        data.runs.map((r) => el("td", { class: "diffval" }, fmt.value(d.values[r.name])))))));
}

$("suite").addEventListener("change", () => { suite = $("suite").value; syncUrl(); renderCharts(); renderFinal(); });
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
