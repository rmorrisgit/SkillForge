// SkillForge Lab page: configure and validate a run, queue it, watch it, record replays.

let INFO = null;            // /api/info
let RUNS = [];              // /api/runs
let nameAuto = true;        // the run name follows the suggestion until the user types one
let lastPlan = null;
let validateSeq = 0;
const openLogs = new Set();
let liveSuite = "sto_fixed";

// ---- form ------------------------------------------------------------------------------------------------------

function spec() {
    const weights = {}, advanced = {};
    for (const t of INFO.reward_terms) weights[t] = $(`w-${t}`).value;
    for (const a of INFO.advanced) advanced[a.key] = $(`adv-${a.key}`).value;
    return {
        objective: $("objective").value, timesteps: $("timesteps").value, seed: $("seed").value,
        name: $("name").value.trim(), weights, advanced, extra_sets: $("extra-sets").value, live: $("live").checked,
        auto_replay: $("auto-replay").checked, hybrid: hybridSpec(),
    };
}

function ppoType() { return document.querySelector('input[name="ppo-type"]:checked').value; }

function hybridSpec() {
    if (ppoType() !== "hybrid" || !$("manifest").value) return null;
    return { manifest: $("manifest").value, allow_non_production: $("allow-nonprod").checked };
}

function fillManifests() {
    const sel = $("manifest");
    sel.replaceChildren(...(INFO.manifests.length ? INFO.manifests.map((m) => el("option", { value: m.id },
        `${m.skills.join(", ") || "(no skills)"} · ${m.manifest_hash ? m.manifest_hash.slice(0, 12) : "?"}${m.production ? "" : " · non-production"}`))
        : [el("option", { value: "" }, "no skill manifests in runs/ (write one with: python -m skillforge.discovery library snapshot)")]));
    showManifest();
}

function showManifest() {
    const hybrid = ppoType() === "hybrid";
    $("hybrid-fields").hidden = !hybrid;
    const m = INFO.manifests.find((x) => x.id === $("manifest").value);
    $("manifest-info").textContent = !m ? "" : `Library ${m.library}${m.tier ? " · tier " + m.tier : ""}. ` +
        "Hybrid PPO uses mask.mode = stationary; the manifest hash becomes part of the training hash.";
    $("manifest-info").title = m ? m.file : "";
}

function setRunKind(text) { $("run-kind").textContent = text; }

function fillSaved(selected) {
    const sel = $("saved");
    sel.replaceChildren(el("option", { value: "" }, "configs/default.toml"),
        ...INFO.saved_configs.map((c) => el("option", { value: c.name, title: c.command || "" },
            `${c.name}${c.description ? " · " + c.description : ""}${c.experiment_type === "hybrid_ppo" ? " · hybrid" : ""}`)));
    if (selected) sel.value = selected;
}

async function loadSaved() {
    const name = $("saved").value;
    if (!name) { location.href = "/experiments.html"; return; }
    let r;
    try { r = await api(`configs/${encodeURIComponent(name)}`); } catch (e) { toast(e.message); return; }
    loadedCtx = null; renderLoaded(null);
    applySpec(r.spec);
    setRunKind(`New run from saved configuration ${name}`);
    $("save-name").value = name; $("save-desc").value = r.config.description || "";
    await validate();
}

let saveOverwrite = false;   // set after the server reported an existing file; the next click replaces it
function resetSave() { saveOverwrite = false; $("save-config").textContent = "Save configuration"; }

async function saveConfig() {
    const name = $("save-name").value.trim();
    try {
        const r = await api("configs/save", { name, description: $("save-desc").value, spec: spec(), overwrite: saveOverwrite });
        toast(`Saved ${r.saved}`);
        resetSave();
        INFO.saved_configs = (await api("configs")).configs;
        fillSaved(name);
    } catch (e) {
        if (!saveOverwrite && /exists/.test(e.message)) { saveOverwrite = true; $("save-config").textContent = "Replace existing file"; }
        toast(e.message);
    }
}

function fillWeights() {
    const preset = INFO.presets[$("objective").value];
    for (const t of INFO.reward_terms) {
        $(`w-${t}`).value = preset[t];
        $(`wp-${t}`).textContent = `preset ${preset[t]}`;
    }
    markChanged();
}

function markChanged() {
    const preset = INFO.presets[$("objective").value];
    for (const t of INFO.reward_terms) {
        const v = $(`w-${t}`).value.trim();
        $(`w-${t}`).classList.toggle("changed", v !== "" && Number(v) !== preset[t]);
    }
    for (const a of INFO.advanced) {
        const inp = $(`adv-${a.key}`);
        inp.classList.toggle("changed", inp.value.trim() !== "" && inp.value.replace(/\s/g, "") !== a.default.replace(/\s/g, ""));
    }
}

function buildForm() {
    const obj = $("objective");
    for (const o of INFO.objectives) obj.append(el("option", { value: o }, o));
    obj.value = INFO.default_objective;
    const w = $("weights");
    for (const t of INFO.reward_terms) {
        w.append(el("label", {}, el("span", {}, t, el("em", { id: `wp-${t}` })),
                    el("input", { type: "number", step: "any", id: `w-${t}` })));
    }
    const g = $("adv-grid");
    for (const a of INFO.advanced) {
        g.append(el("label", {}, el("span", {}, a.key), el("input", { type: "text", id: `adv-${a.key}`, value: a.start ?? a.default, spellcheck: "false" }),
                    el("small", {}, a.help)));
    }
    $("timesteps").value = INFO.default_timesteps;
    $("seed").value = INFO.default_seed;
    fillWeights();
    fillManifests();
    fillSaved();
    document.querySelectorAll('input[name="ppo-type"]').forEach((r) => r.addEventListener("change", () => { showManifest(); scheduleValidate(); }));
    $("manifest").addEventListener("change", showManifest);
    $("load-saved").addEventListener("click", loadSaved);
    $("save-config").addEventListener("click", saveConfig);
    $("save-name").addEventListener("input", resetSave);

    obj.addEventListener("change", () => { fillWeights(); scheduleValidate(); });
    $("reset-weights").addEventListener("click", () => { fillWeights(); scheduleValidate(); });
    document.querySelectorAll("[data-steps]").forEach((b) => b.addEventListener("click", () => {
        $("timesteps").value = b.dataset.steps; scheduleValidate();
    }));
    $("name").addEventListener("input", () => { nameAuto = $("name").value.trim() === ""; scheduleValidate(); });
    $("suggest-name").addEventListener("click", () => { nameAuto = true; $("name").value = ""; validate(); });
    $("new-run").addEventListener("input", (ev) => { if (ev.target.id !== "name") { markChanged(); scheduleValidate(); } });
    $("validate").addEventListener("click", () => validate());
    $("copy-command").addEventListener("click", () => lastPlan && copyText(lastPlan.command));
    $("add-queue").addEventListener("click", addToQueue);
}

let vTimer = null;
function scheduleValidate() { clearTimeout(vTimer); vTimer = setTimeout(validate, 350); }

async function validate() {
    const seq = ++validateSeq;
    let plan;
    try { plan = await api("validate", spec()); }
    catch (e) { showValidation({ ok: false, errors: [e.message], warnings: [] }); return; }
    if (seq !== validateSeq) return;
    if (nameAuto && plan.suggested_name && plan.suggested_name !== $("name").value) {
        $("name").value = plan.suggested_name;
        return validate();
    }
    lastPlan = plan;
    showValidation(plan);
}

function showValidation(plan) {
    const box = $("validation");
    box.innerHTML = "";
    if (plan.errors?.length) box.append(el("div", { class: "msg bad" }, el("ul", {}, plan.errors.map((e) => el("li", {}, e)))));
    if (plan.name_queued) box.append(el("div", { class: "msg bad" }, `A run named ${plan.name} is already in the queue.`));
    if (plan.warnings?.length) box.append(el("div", { class: "msg warn" }, el("ul", {}, plan.warnings.map((e) => el("li", {}, e)))));
    if (plan.ok && !plan.name_queued) {
        const w = plan.resolved.reward.weights;
        const nonzero = Object.entries(w).filter(([, v]) => v !== 0).map(([k, v]) => `${k} ${v}`).join(" · ") || "all zero";
        const kind = plan.experiment_type === "hybrid_ppo" ? `Hybrid PPO with ${plan.hybrid.manifest.skills.length} skill(s)` : "Standard PPO";
        box.append(el("div", { class: "msg ok" }, `Valid: load_config accepted these settings. ${kind}. Weights: ${nonzero}.`));
    }
    $("command").querySelector("span").textContent = plan.command || "";
    $("add-queue").disabled = !(plan.ok && !plan.name_queued);
    if (loadedCtx) renderLoaded(plan.ok ? plan : null);
}

async function addToQueue() {
    $("add-queue").disabled = true;
    try {
        const job = await api("queue", spec());
        toast(`Queued ${job.name}`);
        if (!nameAuto) { nameAuto = true; $("name").value = ""; }
        await refreshState();
    } catch (e) { toast(e.message); }
    validate();
}

// ---- queue -----------------------------------------------------------------------------------------------------

async function refreshState() {
    let st;
    try { st = await api("state"); $("server-status").textContent = ""; }
    catch { $("server-status").textContent = "server not reachable"; return; }
    $("pause").checked = st.paused;
    renderQueue(st.train_jobs, st.paused);
    renderReplayJobs(st.replay_jobs);
    const finishedNow = st.train_jobs.filter((j) => j.finished).length + st.replay_jobs.filter((j) => j.finished).length;
    if (finishedNow !== refreshState._finished) { refreshState._finished = finishedNow; loadRuns(); if (nameAuto) validate(); }
}

function jobButtons(job, kind) {
    const b = [];
    if (job.status === "queued") {
        b.push(el("button", { class: "small", title: "move up", onclick: () => act(job, "up") }, "↑"));
        b.push(el("button", { class: "small", title: "move down", onclick: () => act(job, "down") }, "↓"));
        b.push(el("button", { class: "small danger", onclick: () => act(job, "remove") }, "Remove"));
    } else if (job.status === "running") {
        const stop = el("button", { class: "small danger" }, "Stop");
        armedClick(stop, () => act(job, "stop"));
        b.push(stop);
    } else {
        if (kind === "train" && job.status === "done") {
            if (job.replay?.file) {
                b.push(el("a", { class: "small btn", href: `/replay.html?replay=${encodeURIComponent(job.replay.file)}`, target: "_blank", rel: "noopener",
                                 title: "the replay recorded automatically after training" }, "Watch replay"));
            }
            b.push(el("a", { class: "small btn", href: `/compare.html?runs=${encodeURIComponent(job.name)}` }, "Compare"));
            b.push(el("button", { class: "small", onclick: () => prefillReplay(job.name) }, "Record replay"));
        }
        b.push(el("button", { class: "small", onclick: () => toggleLog(job) }, openLogs.has(job.id) ? "Hide output" : "Output"));
        b.push(el("button", { class: "small", onclick: () => act(job, "remove") }, "Dismiss"));
    }
    return el("div", { class: "actions" }, b);
}

async function act(job, action) {
    try { await api(`jobs/${job.id}/${action}`, {}); }
    catch (e) { toast(e.message); }
    refreshState();
}

async function toggleLog(job) {
    if (openLogs.has(job.id)) openLogs.delete(job.id); else openLogs.add(job.id);
    refreshState();
}

const jobCache = new Map();   // id -> {sig, node}

function renderQueue(jobs, paused) {
    const box = $("queue");
    if (!jobs.length) { box.innerHTML = ""; box.append(el("div", { class: "empty" }, "No runs queued. Configure a run and press Add to queue.")); jobCache.clear(); return; }
    const nodes = [];
    for (const job of jobs) {
        const sig = JSON.stringify([job, openLogs.has(job.id), paused]);
        let c = jobCache.get(job.id);
        if (!c || c.sig !== sig || job.status === "running") {
            const node = job.status === "running" ? renderRunning(job, c?.node) : renderJob(job, paused);
            c = { sig, node };
            jobCache.set(job.id, c);
            if (openLogs.has(job.id) && job.status !== "running") loadLog(job, node);
        }
        nodes.push(c.node);
    }
    for (const id of [...jobCache.keys()]) if (!jobs.some((j) => j.id === id)) jobCache.delete(id);
    if (nodes.length !== box.children.length || nodes.some((n, i) => box.children[i] !== n)) box.replaceChildren(...nodes);
}

function jobMeta(job) {
    const i = job.info || {};
    const bits = [`${i.objective} · ${fmt.steps(i.timesteps)} · seed ${i.seed}`];
    if (i.sets?.length) bits.push(`${i.sets.length} override${i.sets.length > 1 ? "s" : ""}`);
    if (job.status === "queued") bits.push(`queued ${fmt.time(job.created)}`);
    if (job.finished && job.started) bits.push(`${fmt.dur(job.finished - job.started)}`);
    if (job.exit_code !== null && job.exit_code !== undefined) bits.push(`exit code ${job.exit_code}`);
    return bits.join(" · ");
}

// the automatic replay of a finished training run: its own job, so a failure here says nothing about the training
function replayLine(r) {
    if (r.status === "queued" || r.status === "running") return el("div", { class: "hint", style: "margin-top:6px" }, `Recording a replay of the final model (${r.status})…`);
    if (r.file) return el("div", { class: "hint", style: "margin-top:6px" }, `Replay saved as ${r.file} and listed in the `, el("a", { href: "/library.html" }, "Library"), ".");
    if (r.status === "dismissed") return null;
    return el("div", { class: "hint", style: "margin-top:6px;color:var(--warn)" },
        `Training finished successfully, but the automatic replay was not saved (${r.status === "not_started" ? "not started" : r.status}${r.error ? ": " + r.error : ""}). You can record one under Record a replay.`);
}

function renderJob(job, paused) {
    const status = job.status === "queued" && paused ? "queued (paused)" : job.status;
    const node = el("div", { class: `job ${job.status}` },
        el("div", { class: "head" }, el("span", { class: `badge ${job.status}` }, status), el("span", { class: "name" }, job.name),
           el("span", { class: "meta" }, jobMeta(job)), jobButtons(job, "train")),
        el("div", { class: "cmdline" }, job.command),
        job.error ? el("div", { class: "err" }, job.error) : null,
        job.status === "done" && job.replay ? replayLine(job.replay) : null,
        job.status === "stopped" ? el("div", { class: "hint", style: "margin-top:6px" },
            `Stopped. The partial folder runs/${job.name} stays on disk (no train_summary.json); delete it before reusing the name.`) : null);
    if (openLogs.has(job.id)) node.append(el("pre", { class: "log" }, "loading…"));
    return node;
}

async function loadLog(job, node) {
    try {
        const { lines } = await api(`jobs/${job.id}/log`);
        const pre = node.querySelector("pre.log");
        if (pre) { pre.textContent = lines.join("\n") + (job.log_file ? `\n\n(full log: ${job.log_file})` : ""); pre.scrollTop = pre.scrollHeight; }
    } catch { /* job dismissed */ }
}

function renderRunning(job, old) {
    const p = job.progress || {};
    // keep the log's scroll position if the user scrolled up
    const oldPre = old?.querySelector("pre.log");
    const stick = !oldPre || oldPre.scrollTop + oldPre.clientHeight >= oldPre.scrollHeight - 8;
    const prevScroll = oldPre?.scrollTop;

    const node = el("div", { class: "job running" },
        el("div", { class: "head" }, el("span", { class: "badge running" }, "running"), el("span", { class: "name" }, job.name),
           el("span", { class: "meta" }, jobMeta(job)),
           el("a", { class: "btn", href: `/runs.html?run=${encodeURIComponent(job.name)}&tab=training`,
                     title: "How the run is going, on the Runs page (Training stats)" }, "Watch training"),
           jobButtons(job, "train")),
        el("div", { class: "cmdline" }, job.command));
    node.append(el("div", { class: "progress" }, el("div", { style: `width:${(100 * (p.fraction || 0)).toFixed(1)}%` })));
    node.append(el("div", { class: "stats" },
        stat("Timesteps", p.timesteps !== null && p.timesteps !== undefined ? `${fmt.int(p.timesteps)} / ${fmt.steps(p.total)}` : "starting…"),
        stat("Steps / s", fmt.int(p.fps)),
        stat("Elapsed", fmt.dur(p.elapsed)),
        stat("ETA", p.eta_seconds !== null && p.eta_seconds !== undefined ? fmt.dur(p.eta_seconds) : "—")));

    const hist = p.history;
    if (hist?.rows?.length) {
        const suites = [...new Set(hist.columns.filter((c) => c.endsWith("_completion_rate")).map((c) => c.replace(/_completion_rate$/, "")))];
        const last = hist.rows[hist.rows.length - 1];
        node.append(el("h3", {}, `Latest evaluation · ${last.label === "final" ? "final" : fmt.int(last.timesteps) + " steps"}`));
        node.append(el("table", { class: "data compact" },
            el("thead", {}, el("tr", {}, el("th", {}, "suite"), el("th", { class: "num" }, "completion"), el("th", { class: "num" }, "pellet fraction"),
                               el("th", { class: "num" }, "score"), el("th", { class: "num" }, "deaths"))),
            el("tbody", {}, suites.map((s) => el("tr", {}, el("td", { title: SUITE_HELP[s] || "" }, s),
                el("td", { class: "num" }, fmt.pct(last[`${s}_completion_rate`], 0)),
                el("td", { class: "num" }, fmt.pct(last[`${s}_first_level_fraction`])),
                el("td", { class: "num" }, fmt.int(last[`${s}_score`])),
                el("td", { class: "num" }, fmt.num(last[`${s}_deaths`], 2)))))));
        if (!suites.includes(liveSuite)) liveSuite = suites[0];
        const chartBox = el("div", { style: "margin-top:12px" });
        node.append(chartBox);
        requestAnimationFrame(() => lineChart(chartBox, {
            title: `${liveSuite}: pellet fraction and completion rate`, small: true, height: 170, min: 0, max: 1, xMax: p.total,
            format: (v) => fmt.pct(v, 0),
            series: [
                { name: "pellet fraction", color: RUN_COLORS[0], points: historyPoints(hist, `${liveSuite}_first_level_fraction`) },
                { name: "completion rate", color: RUN_COLORS[1], points: historyPoints(hist, `${liveSuite}_completion_rate`) },
            ],
        }));
    } else {
        node.append(el("div", { class: "hint", style: "margin-top:10px" }, "First evaluation after eval.freq steps (200k by default)."));
    }
    const pre = el("pre", { class: "log" }, (job.log_tail || []).join("\n"));
    node.append(pre);
    requestAnimationFrame(() => { pre.scrollTop = stick ? pre.scrollHeight : prevScroll; });
    return node;
}

function stat(k, v) { return el("div", { class: "stat" }, el("div", { class: "k" }, k), el("div", { class: "v" }, v)); }

// ---- replays ---------------------------------------------------------------------------------------------------

async function loadRuns() {
    try { RUNS = (await api("runs")).runs; } catch { return; }
    const sel = $("rp-run"), keep = sel.value;
    const usable = RUNS.filter((r) => r.has_model || r.checkpoints.length);
    sel.innerHTML = "";
    if (!usable.length) sel.append(el("option", { value: "" }, "no runs with a model yet"));
    for (const r of usable) sel.append(el("option", { value: r.name }, `${r.name}${r.status !== "finished" ? ` (${r.status})` : ""}`));
    if (keep && usable.some((r) => r.name === keep)) sel.value = keep;
    fillReplayRun();
}

function fillReplayRun() {
    const r = RUNS.find((x) => x.name === $("rp-run").value);
    const ck = $("rp-checkpoint"), su = $("rp-suite");
    const keepCk = ck.value, keepSu = su.value;
    ck.innerHTML = ""; su.innerHTML = "";
    if (r) {
        if (r.has_model) ck.append(el("option", { value: "final" }, `final model (${fmt.steps(r.timesteps_done)})`));
        for (const c of r.checkpoints) ck.append(el("option", { value: c }, `checkpoint ${fmt.steps(c)} (${fmt.int(c)})`));
        for (const s of (r.suites.length ? r.suites : INFO.suites)) su.append(el("option", { value: s }, s));
        if ([...ck.options].some((o) => o.value === keepCk)) ck.value = keepCk;
        su.value = [...su.options].some((o) => o.value === keepSu) ? keepSu : (r.suites.includes("sto_fixed") ? "sto_fixed" : su.options[0]?.value);
    }
    suggestTitle();
    planReplay();
}

let titleAuto = true;
function suggestTitle() {
    if (!titleAuto) return;
    const run = $("rp-run").value;
    if (!run) { $("rp-title").value = ""; return; }
    const ck = $("rp-checkpoint").value;
    $("rp-title").value = `${run}${ck && ck !== "final" ? " @" + fmt.steps(Number(ck)) : ""}: ${replaySelect()} (${$("rp-suite").value})`;
}

function replaySelect() {
    return $("rp-select").value === "index" ? `index:${$("rp-index").value || 0}` : $("rp-select").value;
}

function replayBody() {
    return { run: $("rp-run").value, checkpoint: $("rp-checkpoint").value, suite: $("rp-suite").value,
             select: replaySelect(), title: $("rp-title").value };
}

let rpTimer = null;
function planReplay() {
    clearTimeout(rpTimer);
    rpTimer = setTimeout(async () => {
        const msg = $("rp-msg");
        msg.innerHTML = "";
        if (!$("rp-run").value) { $("rp-record").disabled = true; $("rp-command").querySelector("span").textContent = ""; return; }
        try {
            const plan = await api("replay-plan", replayBody());
            $("rp-command").querySelector("span").textContent = plan.command;
            $("rp-record").disabled = false;
        } catch (e) {
            msg.append(el("div", { class: "msg bad" }, e.message));
            $("rp-record").disabled = true;
        }
    }, 200);
}

function prefillReplay(run) {
    $("rp-run").value = run;
    titleAuto = true;
    fillReplayRun();
    $("replay-panel").scrollIntoView({ behavior: "smooth", block: "start" });
}

function setupReplay() {
    $("rp-run").addEventListener("change", () => { titleAuto = true; fillReplayRun(); });
    for (const id of ["rp-checkpoint", "rp-suite", "rp-select", "rp-index"]) {
        $(id).addEventListener("input", () => {
            $("rp-index-wrap").style.display = $("rp-select").value === "index" ? "" : "none";
            suggestTitle(); planReplay();
        });
    }
    $("rp-title").addEventListener("input", () => { titleAuto = $("rp-title").value.trim() === ""; planReplay(); });
    $("rp-copy").addEventListener("click", () => copyText($("rp-command").querySelector("span").textContent));
    $("rp-record").addEventListener("click", async () => {
        try { const job = await api("replay", replayBody()); toast(`Recording replay of ${job.name}`); }
        catch (e) { toast(e.message); }
        refreshState();
    });
}

function renderReplayJobs(jobs) {
    const box = $("replay-jobs");
    const sig = JSON.stringify(jobs);
    if (box._sig === sig) return;
    box._sig = sig;
    box.innerHTML = "";
    for (const job of [...jobs].reverse()) {
        const i = job.info || {};
        const file = i.replay_file;
        const actions = [];
        if (job.status === "running") {
            const stop = el("button", { class: "small danger" }, "Stop");
            armedClick(stop, () => act(job, "stop"));
            actions.push(stop);
        } else if (job.status === "queued") {
            actions.push(el("button", { class: "small danger", onclick: () => act(job, "remove") }, "Remove"));
        } else {
            if (file) actions.push(el("a", { href: `/replay.html?replay=${encodeURIComponent(file)}`, target: "_blank" }, "Open in viewer"));
            actions.push(el("button", { class: "small", onclick: () => act(job, "remove") }, "Dismiss"));
        }
        box.append(el("div", { class: `job ${job.status}` },
            el("div", { class: "head" }, el("span", { class: `badge ${job.status}` }, job.status), el("span", { class: "name" }, job.name),
               el("span", { class: "meta" }, `${i.checkpoint ?? "final"} · ${i.suite} · ${i.select}${job.exit_code !== null && job.exit_code !== undefined ? " · exit code " + job.exit_code : ""}`),
               el("div", { class: "actions" }, actions)),
            el("div", { class: "cmdline" }, job.command),
            job.error ? el("div", { class: "err" }, job.error) : null,
            (job.log_tail?.length && job.status !== "queued") ? el("pre", { class: "log", style: "max-height:120px" },
                job.log_tail.slice(job.status === "running" ? -6 : -3).join("\n")) : null));
    }
}


// ---- loading settings from the experiment library --------------------------------------------------------------
// Fills the form from a stored experiment configuration. It never queues or starts anything: the user reviews and edits
// the settings, then presses Add to queue. Retraining always starts a new model from scratch.

let loadedCtx = null;       // the /api/library/settings answer the form was last filled from

async function loadSettingsFromLibrary(id, replay, budget) {
    let fs;
    try {
        fs = await api(`library/settings?id=${encodeURIComponent(id)}&replay=${encodeURIComponent(replay || "")}&budget=${encodeURIComponent(budget || "original")}`);
    } catch (e) { toast(e.message); return false; }
    applySpec(fs.spec);
    loadedCtx = fs;
    setRunKind(`Retrain ${fs.entry.name} (same settings, new model)`);
    renderLoaded(null);
    await validate();
    $("new-run").scrollIntoView({ behavior: "smooth", block: "start" });
    return true;
}

function applySpec(s) {
    $("objective").value = s.objective;
    for (const t of INFO.reward_terms) {
        $(`w-${t}`).value = s.weights[t];
        $(`wp-${t}`).textContent = `preset ${INFO.presets[s.objective][t]}`;
    }
    $("timesteps").value = s.timesteps;
    $("seed").value = s.seed;
    for (const a of INFO.advanced) $(`adv-${a.key}`).value = s.advanced[a.key] ?? a.default;
    $("extra-sets").value = s.extra_sets || "";
    $("live").checked = s.live !== false;
    const hy = s.hybrid && INFO.manifests.some((m) => m.id === s.hybrid.manifest) ? s.hybrid : null;
    document.querySelector(`input[name="ppo-type"][value="${hy ? "hybrid" : "standard"}"]`).checked = true;
    if (hy) { $("manifest").value = hy.manifest; $("allow-nonprod").checked = !!hy.allow_non_production; }
    showManifest();
    $("name").value = s.name;
    nameAuto = false;
    $("advanced").open = true;
    markChanged();
}

function renderLoaded(plan) {
    const box = $("loaded");
    if (!loadedCtx) { box.hidden = true; return; }
    const fs = loadedCtx, b = fs.budget;
    const cur = plan?.training_hash;
    const orig = fs.original_training_hash;
    let hashLine;
    if (!cur) hashLine = "Current settings are not valid yet.";
    else if (orig && cur === orig) hashLine = `Training hash ${cur} matches the original experiment's: these settings reproduce it (the trained weights and gameplay will still differ).`;
    else hashLine = `Training hash ${cur} differs from the original experiment's ${orig || "(unknown)"}: this is a different experiment, not a reproduction.`;
    box.hidden = false;
    box.replaceChildren(
        el("div", { class: "loaded-head" },
            el("b", {}, `Loaded settings: ${fs.entry.name}`),
            el("button", { class: "small", type: "button", onclick: () => { loadedCtx = null; renderLoaded(null); setRunKind("New training run"); } }, "Dismiss")),
        el("div", {}, `${b.label}${fs.replay ? ` · from the ${fs.replay.title.split(" | ")[2] || "recorded replay"}` : ""}`),
        el("div", { class: "hint loaded-hash" }, hashLine),
        el("ul", {}, fs.notes.map((n) => el("li", {}, n))),
        el("div", { class: "hint" }, "Nothing is queued. Change any setting you like, then press Add to queue."));
}

function handleQuery() {
    const q = new URLSearchParams(location.search);
    const load = q.get("load"), record = q.get("record"), config = q.get("config");
    if (config) { history.replaceState(null, "", location.pathname); fillSaved(config); return loadSaved(); }
    if (!load && !record) return Promise.resolve();
    history.replaceState(null, "", location.pathname);
    if (record) {
        $("rp-run").value = record;
        titleAuto = true;
        fillReplayRun();
        if (q.get("checkpoint")) { $("rp-checkpoint").value = q.get("checkpoint"); suggestTitle(); planReplay(); }
        $("replay-panel").scrollIntoView({ block: "start" });
        return Promise.resolve();
    }
    return loadSettingsFromLibrary(load, q.get("replay"), q.get("budget"));
}

// ---- start -----------------------------------------------------------------------------------------------------

async function start() {
    try { INFO = await api("info"); }
    catch (e) { $("server-status").textContent = "server not reachable"; return; }
    buildForm();
    setupReplay();
    $("pause").addEventListener("change", async () => { await api("pause", { paused: $("pause").checked }); refreshState(); });
    $("clear-finished").addEventListener("click", async () => { await api("clear", {}); openLogs.clear(); refreshState(); });
    await loadRuns();
    await handleQuery();
    validate();
    refreshState();
    setInterval(refreshState, 2000);
}

start();
