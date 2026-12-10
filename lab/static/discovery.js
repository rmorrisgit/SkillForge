// SkillForge Lab Discovery page: builds `python -m skillforge.discovery ...` commands, queues them, and shows what the runs record
// (events.jsonl, result.json, candidate evaluations). Options, defaults and validation come from the server (lab/discovery.py), which
// takes them from skillforge.discovery and the configs/discovery*.toml files; nothing here decides what is discovered or accepted.
(function () {
    let OPT = null;             // /api/discovery/options
    let LIBS = [];              // /api/discovery/libraries
    let lastPlan = null;
    let validateSeq = 0;
    let detailDir = null;       // run directory shown in the detail panel
    const openLogs = new Set();
    const TOOL_LABEL = { evidence: "evidence", references: "reference library", manifest: "manifest" };

    const val = (id) => $(id).value;
    const mode = () => document.querySelector('input[name="mode"]:checked')?.value;
    const capType = () => document.querySelector('input[name="cap-type"]:checked')?.value;
    const preset = () => OPT.presets.find((p) => p.file === val("preset"));

    function radios(host, name, items, selected) {
        host.replaceChildren(...items.map((it) => el("label", { class: "hint", title: it.unavailable_reason || it.help || "" },
            el("input", { type: "radio", name, value: it.key, checked: it.key === selected, disabled: it.available === false }),
            " ", it.label, it.available === false ? " (not available)" : "")));
    }

    function options(sel, items, keep) {
        const cur = keep ?? sel.value;
        sel.replaceChildren(...items.map(([v, label]) => el("option", { value: v }, label)));
        if (items.some(([v]) => v === cur)) sel.value = cur;
    }

    function spec() {
        const s = {
            capability_type: capType(), config: val("preset"), mode: mode(), model: val("model"), knowledge: val("knowledge"), search: val("search"),
            sampling_budget: val("sampling_budget"), shortlist: val("shortlist"), max_revisions: val("max_revisions"),
            proposals_per_revision: val("proposals_per_revision"), optimize_parameters: $("optimize_parameters").checked,
            optimizer_total_evaluations: val("optimizer_total_evaluations"), library: val("library"), backend: val("backend"),
        };
        // only the inputs of the chosen mode are sent: nothing from another mode can reach the agents
        if (s.mode === "failure") s.evidence = val("evidence");
        if (s.mode === "knowledge") s.research = val("research");
        if (s.mode === "human") {
            if (val("objective-file")) s.objective_file = val("objective-file");
            else s.objective = { name: val("o-name").trim(), situation: val("o-situation"), metric: val("o-metric"), description: val("o-description").trim(),
                                 weakness: val("o-weakness").trim(), min_effect: val("o-effect"), min_coverage: val("o-coverage") };
        }
        return s;
    }

    // ---- form ---------------------------------------------------------------------------------------------------------

    function fillPresets(keepFile) {
        const kind = capType();
        const rows = OPT.presets.filter((p) => !p.error && p.capability_kind === kind);
        options($("preset"), rows.map((p) => [p.file, `${p.file.replace(/^configs\//, "")}${p.label ? " · " + p.label.slice(0, 70) : ""}`]),
            keepFile || OPT.default_preset[kind]);
        applyPreset();
    }

    // the chosen configuration file's own values fill the form; the command then carries only what you change
    function applyPreset() {
        const p = preset();
        if (!p) return;
        const d = p.defaults;
        options($("knowledge"), OPT.knowledge.map((k) => [k, k]), d.knowledge);
        $("knowledge").value = d.knowledge;
        options($("backend"), OPT.backends.map((b) => [b, b]), d.backend);
        $("backend").value = d.backend;
        $("search").value = d.search;
        for (const k of ["sampling_budget", "shortlist", "max_revisions", "proposals_per_revision", "optimizer_total_evaluations"]) $(k).value = d[k];
        $("optimize_parameters").checked = !!d.optimize_parameters;
        $("library").value = d.library;
        if (d.model && [...$("model").options].some((o) => o.value === d.model)) $("model").value = d.model;
        fillMetrics();
    }

    function showMode() {
        const m = OPT.modes.find((x) => x.key === mode());
        $("mode-help").textContent = m ? m.help : "";
        document.querySelectorAll(".mode-block").forEach((b) => { b.hidden = b.dataset.mode !== mode(); });
        const c = OPT.capability_types.find((x) => x.key === capType());
        const p = preset();
        $("cap-help").textContent = (c ? c.help : "") + (p ? ` Acceptance: ${p.defaults.acceptance_mode}.` : "");
        $("objective-form").hidden = val("objective-file") !== "";
        const indep = val("search") === "independent";
        document.querySelectorAll(".search-independent").forEach((n) => { n.hidden = !indep; });
        document.querySelectorAll(".search-refine").forEach((n) => { n.hidden = indep; });
        $("opt-budget-wrap").hidden = !(indep && $("optimize_parameters").checked);
    }

    function fillMetrics() {
        const sit = val("o-situation");
        const ok = Object.keys(OPT.metrics).filter((m) => OPT.compatible[m].includes(sit));
        options($("o-metric"), ok.map((m) => [m, m]));
        const p = preset()?.defaults || {};
        $("o-help").textContent = `${sit}: ${OPT.situations[sit]}. ${val("o-metric")}: ${OPT.metrics[val("o-metric")] || ""}. ` +
            `Thresholds below the floors (effect ${p.min_effect_floor}, coverage ${p.min_coverage_floor}) are raised to them.`;
    }

    function fillModels() {
        const llm = OPT.llm;
        const names = llm?.models || [];
        const configured = OPT.presets.map((p) => p.defaults?.model).filter(Boolean);
        const items = names.map((n) => [n, n]);
        for (const m of new Set(configured)) if (!names.includes(m)) items.push([m, `${m} (configured, not installed)`]);
        if (!items.length) items.push(["", llm?.available ? "no models installed (ollama pull <model>)" : "no models: Ollama is not reachable"]);
        options($("model"), items, $("model").value || preset()?.defaults.model);
        $("llm-status").textContent = !llm ? "" : llm.available ? `Ollama at ${llm.endpoint}: ${names.length} installed` : `Ollama at ${llm.endpoint} not reachable`;
        $("llm-status").title = llm?.error || "";
    }

    function fillObjectives() {
        const cats = [...new Set(OPT.objectives.map((o) => o.catalogue))];
        const sel = $("objective-file"), keep = sel.value;
        sel.replaceChildren(el("option", { value: "" }, "define an objective here"),
            ...cats.map((c) => el("optgroup", { label: `catalogue: ${c}` },
                OPT.objectives.filter((o) => o.catalogue === c).map((o) => el("option", { value: o.file, title: o.description || "" }, `${o.name || o.file} · ${o.situation}/${o.metric}`)))));
        if ([...sel.options].some((o) => o.value === keep)) sel.value = keep;
    }

    function fillInputs() {
        options($("evidence"), OPT.evidence.length ? OPT.evidence.map((e) => [e.file, `${e.file}${e.primary ? " · " + e.primary : ""}${e.games ? " · " + e.games + " games" : ""}`])
            : [["", "no evidence files yet: build one below"]]);
        options($("research"), OPT.research.length ? OPT.research.map((f) => [f, f]) : [["", "no research files (configs/research*.json)"]]);
        fillObjectives();
    }

    function buildForm() {
        $("config-file").textContent = "";
        radios($("cap-type"), "cap-type", OPT.capability_types, "reactive");
        radios($("mode"), "mode", OPT.modes, "autonomous");
        options($("o-situation"), Object.keys(OPT.situations).map((s) => [s, s]), "danger_near");
        fillInputs();
        fillModels();
        fillPresets();
        showMode();
        $("disc-form").addEventListener("input", (ev) => {
            const id = ev.target.id || "";
            if (id.startsWith("ev-") || id.startsWith("mf-") || id.startsWith("rf-")) return;
            if (ev.target.name === "cap-type") fillPresets();
            if (id === "preset") applyPreset();
            if (id === "o-situation" || id === "o-metric") fillMetrics();
            showMode();
            scheduleValidate();
        });
        $("validate").addEventListener("click", validate);
        $("copy-command").addEventListener("click", () => lastPlan?.command && copyText(lastPlan.command));
        $("add-queue").addEventListener("click", addToQueue);
        $("ev-run").addEventListener("input", () => planTool("ev"));
        $("ev-games").addEventListener("input", () => planTool("ev"));
        $("mf-library").addEventListener("input", () => { fillOrigins(); planTool("mf"); });
        $("mf-origin").addEventListener("input", () => planTool("mf"));
        $("rf-library").addEventListener("input", () => planTool("rf"));
        for (const p of ["ev", "mf", "rf"]) {
            $(`${p}-copy`).addEventListener("click", () => copyText($(`${p}-command`).querySelector("span").textContent));
            $(`${p}-queue`).addEventListener("click", () => queueTool(p));
        }
        $("pause").addEventListener("change", async () => { await api("discovery/pause", { paused: $("pause").checked }); refreshState(); });
    }

    let vTimer = null;
    function scheduleValidate() { clearTimeout(vTimer); vTimer = setTimeout(validate, 350); }

    async function validate() {
        const seq = ++validateSeq;
        let plan;
        try { plan = await api("discovery/validate", spec()); }
        catch (e) { plan = { ok: false, errors: [e.message], warnings: [] }; }
        if (seq !== validateSeq) return;
        lastPlan = plan;
        const box = $("validation");
        box.replaceChildren();
        if (plan.errors?.length) box.append(el("div", { class: "msg bad" }, el("ul", {}, plan.errors.map((e) => el("li", {}, e)))));
        if (plan.warnings?.length) box.append(el("div", { class: "msg warn" }, el("ul", {}, plan.warnings.map((e) => el("li", {}, e)))));
        if (plan.ok) box.append(el("div", { class: "msg ok" }, `Valid: skillforge.discovery accepted these settings (${plan.capability_kind}, ${plan.config}).` +
            (plan.objective_to_write ? ` The objective is written to runs/_lab/objectives/${plan.objective_to_write.name}.json when you queue the run.` : "")));
        $("command").querySelector("span").textContent = plan.command || "";
        $("add-queue").disabled = !plan.ok;
    }

    async function addToQueue() {
        $("add-queue").disabled = true;
        try { const job = await api("discovery/queue", spec()); toast(`Queued ${job.name}`); }
        catch (e) { toast(e.message); }
        await refreshState();
        validate();
    }

    // ---- discovery tools: evidence, reference library, manifest snapshot ------------------------------------------------

    function toolSpec(p) {
        if (p === "ev") return { tool: "evidence", run: val("ev-run"), games: val("ev-games") };
        if (p === "mf") return { tool: "manifest", library: val("mf-library"), origin: val("mf-origin") };
        return { tool: "references", library: val("rf-library") };
    }

    const toolTimers = {};
    function planTool(p) {
        clearTimeout(toolTimers[p]);
        toolTimers[p] = setTimeout(async () => {
            $(`${p}-msg`).replaceChildren();
            try {
                const plan = await api("discovery/tool-plan", toolSpec(p));
                $(`${p}-command`).querySelector("span").textContent = plan.command;
                $(`${p}-queue`).disabled = false;
            } catch (e) {
                $(`${p}-command`).querySelector("span").textContent = "";
                $(`${p}-msg`).append(el("div", { class: "msg bad" }, e.message));
                $(`${p}-queue`).disabled = true;
            }
        }, 200);
    }

    async function queueTool(p) {
        try { const j = await api("discovery/tool", toolSpec(p)); toast(`Queued ${TOOL_LABEL[j.kind]} job ${j.name}`); }
        catch (e) { toast(e.message); }
        refreshState();
    }

    async function loadPpoRuns() {
        let runs = [];
        try { runs = (await api("runs")).runs.filter((r) => r.has_model); } catch { /* server down */ }
        options($("ev-run"), runs.length ? runs.map((r) => [r.name, r.name]) : [["", "no finished PPO runs in runs/"]]);
        planTool("ev");
    }

    async function loadLibraries() {
        try { LIBS = (await api("discovery/libraries")).libraries; } catch { LIBS = []; }
        options($("mf-library"), LIBS.length ? LIBS.map((l) => [l.library, `${l.library} · ${l.capability_kind} · ${l.origins.join(", ") || "empty"}`])
            : [["", "no capability libraries under runs/"]]);
        fillOrigins();
        planTool("mf");
        planTool("rf");
    }

    function fillOrigins() {
        const l = LIBS.find((x) => x.library === val("mf-library"));
        const pred = l?.capability_kind === "predictive";
        $("mf-origin-wrap").hidden = !pred;
        options($("mf-origin"), pred ? l.origins.map((o) => [o, o]) : []);
    }

    // ---- queue and progress ---------------------------------------------------------------------------------------------

    function stat(k, v) { return el("div", { class: "stat" }, el("div", { class: "k" }, k), el("div", { class: "v" }, v)); }

    function progressBlock(p) {
        if (!p) return el("div", { class: "hint" }, "Waiting for the run directory…");
        const c = p.counts;
        const obj = p.objectives[p.objectives.length - 1];
        return el("div", {},
            el("div", { class: "stats" }, stat("Stage", p.stage_label), stat("Elapsed", fmt.dur(p.elapsed)),
               stat("Evaluated", fmt.int(c.evaluated)), stat("Accepted", fmt.int(c.accepted)), stat("Rejected", fmt.int(c.rejected))),
            obj ? el("div", { class: "hint", style: "margin-top:6px" }, `Objective (${obj.source || "curriculum"}): ${obj.name} · ${obj.situation}/${obj.metric} · ${obj.description || ""}`) : null,
            el("div", { class: "hint" }, `Duplicates: ${c.code_duplicates} code, ${c.behaviour_duplicates} behaviour · unreadable replies ${c.unreadable} · shortlisted ${c.shortlisted} · optimised ${c.optimised}`));
    }

    async function act(job, action) {
        try { await api(`jobs/${job.id}/${action}`, {}); } catch (e) { toast(e.message); }
        refreshState();
    }

    function queuedText(job, st) {
        if (st.discovery_paused) return "queued (paused)";
        const h = st.heavy?.running;
        return h && st.heavy.exclusive && h.id !== job.id ? `queued (waits for ${h.kind} ${h.name})` : "queued";
    }

    function jobNode(job, st) {
        const actions = [];
        if (job.status === "queued") actions.push(el("button", { class: "small", title: "move up", onclick: () => act(job, "up") }, "↑"),
            el("button", { class: "small", title: "move down", onclick: () => act(job, "down") }, "↓"),
            el("button", { class: "small danger", onclick: () => act(job, "remove") }, "Remove"));
        else if (job.status === "running") { const b = el("button", { class: "small danger" }, "Cancel"); armedClick(b, () => act(job, "stop")); actions.push(b); }
        else {
            if (job.run_dir) actions.push(el("button", { class: "small", onclick: () => showRun(job.run_dir) }, "Results"));
            actions.push(el("button", { class: "small", onclick: () => { if (openLogs.has(job.id)) openLogs.delete(job.id); else openLogs.add(job.id); refreshState(); } },
                openLogs.has(job.id) ? "Hide output" : "Output"), el("button", { class: "small", onclick: () => act(job, "remove") }, "Dismiss"));
        }
        const i = job.info || {};
        const meta = job.kind === "discovery" ? `${i.capability_kind || "reactive"} · ${i.mode} · ${(i.sets || []).length} setting(s)` : `${TOOL_LABEL[job.kind]} → ${i.out}`;
        const node = el("div", { class: `job ${job.status}` },
            el("div", { class: "head" }, el("span", { class: `badge ${job.status}` }, job.status === "queued" ? queuedText(job, st) : job.status),
               el("span", { class: "name" }, job.name), el("span", { class: "meta" }, meta + (job.exit_code !== null && job.exit_code !== undefined ? ` · exit code ${job.exit_code}` : "")),
               el("div", { class: "actions" }, actions)),
            el("div", { class: "cmdline" }, job.command),
            job.error ? el("div", { class: "err" }, job.error) : null,
            job.kind === "discovery" && job.status !== "queued" ? progressBlock(job.progress) : null,
            job.kind !== "discovery" && job.status === "done" ? el("div", { class: "hint" }, `Written ${i.written || i.out}.`) : null);
        if (job.status === "running") node.append(el("pre", { class: "log", style: "max-height:160px" }, (job.log_tail || []).slice(-12).join("\n")));
        else if (openLogs.has(job.id)) {
            const pre = el("pre", { class: "log" }, "loading…");
            node.append(pre);
            api(`jobs/${job.id}/log`).then(({ lines }) => { pre.textContent = lines.join("\n") + (job.log_file ? `\n\n(full log: ${job.log_file})` : ""); }).catch(() => {});
        }
        return node;
    }

    let lastSig = null, finishedSeen = null;
    async function refreshState() {
        let st;
        try { st = await api("state"); $("server-status").textContent = ""; }
        catch { $("server-status").textContent = "server not reachable"; return; }
        $("pause").checked = st.discovery_paused;
        const jobs = st.discovery_jobs;
        const sig = JSON.stringify([jobs, [...openLogs], st.heavy, st.discovery_paused]);
        if (sig !== lastSig) {
            lastSig = sig;
            $("queue").replaceChildren(...(jobs.length ? [...jobs].reverse().map((j) => jobNode(j, st))
                : [el("div", { class: "empty" }, "No discovery jobs queued. Configure a run and press Add to queue.")]));
        }
        const finished = jobs.filter((j) => j.finished).length;
        if (finished !== finishedSeen) {
            if (finishedSeen !== null) { reloadOptions(); loadLibraries(); }
            finishedSeen = finished;
            loadRuns();
        }
        const running = jobs.find((j) => j.status === "running" && j.run_dir);
        if (running && detailDir === running.run_dir) showRun(detailDir, true);
    }

    async function reloadOptions() {
        try {
            const o = await api("discovery/options?models=0");
            OPT = { ...OPT, evidence: o.evidence, objectives: o.objectives, research: o.research };
        } catch { return; }
        fillInputs();
    }

    // ---- recorded runs ------------------------------------------------------------------------------------------------

    async function loadRuns() {
        let runs = [];
        try { runs = (await api("discovery/runs")).runs; } catch { return; }
        $("runs-count").textContent = runs.length ? `${runs.length} newest` : "";
        const body = $("runs").querySelector("tbody");
        body.replaceChildren(...(runs.length ? runs.map((r) => el("tr", { class: r.dir === detailDir ? "sel" : "", onclick: () => showRun(r.dir), title: r.dir },
            el("td", { class: "mono" }, r.run_id), el("td", {}, r.capability_kind), el("td", {}, r.status), el("td", {}, r.model || "—"), el("td", {}, r.knowledge || "—"),
            el("td", {}, r.search || "—"), el("td", {}, r.objective_source || "—")))
            : [el("tr", {}, el("td", { colspan: 7, class: "empty" }, "No discovery runs recorded under runs/ yet."))]));
    }

    function predictiveTable(rows) {
        if (!rows?.length) return null;
        const v = (x) => (x === null || x === undefined ? "not recorded" : x);
        return el("details", { class: "advanced", open: true }, el("summary", {}, `Predictive development evaluation (${rows.length} candidate${rows.length > 1 ? "s" : ""})`),
            el("div", { class: "hint" }, "Branched advice: where the capability acts and differs from the pathfinding controller, both first moves are simulated from the same snapshot. Diagnostic only."),
            el("table", { class: "data compact" },
                el("thead", {}, el("tr", {}, ["candidate", "status", "branched", "benefit", "harm", "neutral", "life-loss Δ", "pellets Δ", "failed requirements"].map((h) => el("th", {}, h)))),
                el("tbody", {}, rows.map((r) => el("tr", {}, el("td", { class: "mono" }, r.candidate), el("td", {}, r.status),
                    ...(r.advice ? [r.advice.branched, r.advice.benefit, r.advice.harm, r.advice.neutral, r.advice.life_lost_delta, r.advice.pellets_delta].map((x) => el("td", { class: "num" }, String(v(x))))
                        : [el("td", { colspan: 6, class: "hint" }, "not run (an earlier stage failed)")]),
                    el("td", {}, r.failed.join(", ")))))));
    }

    async function showRun(dir, quiet) {
        detailDir = dir;
        const box = $("run-detail");
        let p;
        try { p = await api(`discovery/run?dir=${encodeURIComponent(dir)}`); }
        catch (e) { if (!quiet) toast(e.message); return; }
        const s = p.settings, m = p.metrics || {};
        const rows = [["Capability type", s.capability_kind], ["Model", s.model], ["Knowledge", s.knowledge], ["Search", s.search], ["Objective source", s.objective_source],
                      ["Evidence", s.evidence], ["Acceptance protocol", s.acceptance_mode], ["Origin", s.origin], ["Started", s.started], ["Author", s.author]].filter(([, x]) => x);
        box.hidden = false;
        box.replaceChildren(
            el("h2", {}, `Run ${p.run_id}`, el("span", { class: "right" }, el("button", { class: "small", onclick: () => { box.hidden = true; detailDir = null; loadRuns(); } }, "Close"))),
            el("div", { class: "actions", style: "margin-bottom:8px" }, el("span", { class: "hint mono" }, p.dir),
                el("a", { class: "btn small", href: `/api/skills/run-export?run=${encodeURIComponent(p.dir)}`, title: "records, events, results and candidates; repository-relative paths" }, "Export run (.zip)"),
                el("a", { class: "btn small", href: `/api/skills/run-export?run=${encodeURIComponent(p.dir)}&llm=1`, title: "also every prompt and reply (llm_calls.json; large)" }, "Export with LLM calls")),
            p.imported ? el("div", { class: "msg info" }, "Imported discovery run: the exporter's records, shown for inspection. No candidate was executed, accepted or registered here.") : null,
            p.finished ? el("div", { class: `msg ${p.accepted.length ? "ok" : "warn"}` }, `Status: ${p.status}.`,
                p.accepted.length ? el("ul", {}, p.accepted.map((a) => el("li", {}, `${a.objective}: accepted as `, el("a", { href: "/skills.html" }, a.skill_id)))) : null,
                p.note ? el("div", { class: "hint" }, p.note) : null)
                : el("div", { class: "msg info" }, `In progress or interrupted (no result.json yet): ${p.stage_label}.`),
            progressBlock(p),
            el("table", { class: "data compact", style: "margin-top:10px" }, el("tbody", {}, rows.map(([k, x]) => el("tr", {}, el("td", { class: "key" }, k), el("td", {}, String(x)))))),
            p.metrics ? el("div", { class: "hint", style: "margin-top:8px" },
                `Candidates ${fmt.int(m.candidates_total)} (evaluated ${fmt.int(m.candidates_evaluated)}, unreadable ${fmt.int(m.malformed_responses)}, distinct behaviours ${fmt.int(m.distinct_behaviours)}) · ` +
                `generation ${fmt.dur(m.generation_seconds)} · evaluation ${fmt.dur(m.evaluation_seconds)}`) : null,
            (p.objective_results || []).length ? el("table", { class: "data compact", style: "margin-top:10px" },
                el("thead", {}, el("tr", {}, el("th", {}, "objective"), el("th", {}, "result"), el("th", {}, "reason"))),
                el("tbody", {}, p.objective_results.map((o) => el("tr", {}, el("td", {}, o.objective || "—"), el("td", {}, o.status), el("td", {}, o.reason || ""))))) : null,
            predictiveTable(p.predictive),
            p.rejected.length ? el("details", { class: "advanced", open: !p.accepted.length && !p.predictive?.length },
                el("summary", {}, `Rejected candidates (${p.rejected.length})`),
                el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, el("th", {}, "candidate"), el("th", {}, "stage"), el("th", {}, "failed requirements"))),
                   el("tbody", {}, p.rejected.map((r) => el("tr", {}, el("td", { class: "mono" }, r.candidate), el("td", {}, r.stage || r.status), el("td", {}, r.failed.join(", "))))))) : null,
            p.malformed.length ? el("details", { class: "advanced" }, el("summary", {}, `Unreadable replies (${p.malformed.length})`),
                el("ul", {}, p.malformed.map((x) => el("li", {}, `${x.candidate}: ${x.problems.join("; ")}`)))) : null);
        if (!quiet) { loadRuns(); box.scrollIntoView({ behavior: "smooth", block: "nearest" }); }
    }

    async function importRun(ev) {
        const file = ev.target.files[0];
        if (!file) return;
        const box = $("run-import-msg");
        box.replaceChildren(el("div", { class: "hint" }, `Importing ${file.name}…`));
        try {
            const res = await fetch("/api/skills/run-import", { method: "POST", headers: { "Content-Type": "application/zip" }, body: file });
            const d = await res.json();
            if (!res.ok) throw new Error(d.error || `HTTP ${res.status}`);
            box.replaceChildren(el("div", { class: "msg ok" }, `Imported ${d.run_id || "run"} as ${d.run} (${d.files} files).`));
            await loadRuns();
            showRun(d.run);
        } catch (e) {
            box.replaceChildren(el("div", { class: "msg bad" }, `Import refused: ${e.message}`));
        }
        ev.target.value = "";
    }

    async function start() {
        $("run-import").addEventListener("change", importRun);
        try { OPT = await api("discovery/options"); }
        catch (e) { $("server-status").textContent = "server not reachable"; $("validation").append(el("div", { class: "msg bad" }, e.message)); return; }
        buildForm();
        loadPpoRuns();
        loadLibraries();
        loadRuns();
        validate();
        refreshState();
        setInterval(refreshState, 3000);
    }

    start();
})();
