// SkillForge Lab, Replay page › Record replay: records an evaluation episode of a trained run as a replay file. It only drives the existing
// backend (/api/replay-plan for the command preview, /api/replay to queue a job on the replay queue, /api/state for the jobs, /api/jobs/<id>/...)
// which runs `python -m skillforge.replay record`; nothing is simulated or inferred in the browser. A finished recording is added to the viewer's
// list (viewer.mjs listens for "sfv:reload" on #viewer-root), and Open in viewer switches to the Replay viewer tab with that file.
// Links: /replay.html?tab=record&run=<run>[&checkpoint=<steps|final>] preselects a run and model; ?replay=<file> stays the viewer's deep link.
"use strict";

(function () {
    let RUNS = [], SUITES = ["sto_fixed"], titleAuto = true, rpTimer = null;
    const q = new URLSearchParams(location.search);
    const seenStatus = new Map();                                              // job id -> last status, to notice a recording that has just finished

    // ---- the form ---------------------------------------------------------------------------------------------------------------------------
    async function loadRuns() {
        try { RUNS = (await api("runs")).runs; } catch { return; }
        const sel = $("rp-run"), keep = sel.value;
        const usable = RUNS.filter((r) => r.has_model || r.checkpoints.length);
        sel.replaceChildren(...(usable.length ? usable.map((r) => el("option", { value: r.name },
            `${r.name}${r.source === "reference" ? " (reference)" : ""}${r.status !== "finished" ? ` (${r.status})` : ""}`))
            : [el("option", { value: "" }, "no runs with a model yet")]));
        if (keep && usable.some((r) => r.name === keep)) sel.value = keep;
        fillRun();
    }

    function fillRun() {
        const r = RUNS.find((x) => x.name === $("rp-run").value);
        const ck = $("rp-checkpoint"), su = $("rp-suite");
        const keepCk = ck.value, keepSu = su.value;
        ck.replaceChildren(); su.replaceChildren();
        if (r) {
            if (r.has_model) ck.append(el("option", { value: "final" }, `final model (${fmt.steps(r.timesteps_done)})`));
            for (const c of r.checkpoints) ck.append(el("option", { value: c }, `checkpoint ${fmt.steps(c)} (${fmt.int(c)})`));
            for (const s of (r.suites.length ? r.suites : SUITES)) su.append(el("option", { value: s }, s));
            if ([...ck.options].some((o) => o.value === keepCk)) ck.value = keepCk;
            su.value = [...su.options].some((o) => o.value === keepSu) ? keepSu : (r.suites.includes("sto_fixed") ? "sto_fixed" : su.options[0]?.value);
        }
        suggestTitle();
        plan();
    }

    function selectHow() { return $("rp-select").value === "index" ? `index:${$("rp-index").value || 0}` : $("rp-select").value; }

    function suggestTitle() {
        if (!titleAuto) return;
        const run = $("rp-run").value;
        if (!run) { $("rp-title").value = ""; return; }
        const ck = $("rp-checkpoint").value;
        $("rp-title").value = `${run}${ck && ck !== "final" ? " @" + fmt.steps(Number(ck)) : ""}: ${selectHow()} (${$("rp-suite").value})`;
    }

    function body() {
        return { run: $("rp-run").value, checkpoint: $("rp-checkpoint").value, suite: $("rp-suite").value, select: selectHow(), title: $("rp-title").value };
    }

    function plan() {
        clearTimeout(rpTimer);
        rpTimer = setTimeout(async () => {
            const msg = $("rp-msg"), cmd = $("rp-command").querySelector("span");
            msg.replaceChildren();
            if (!$("rp-run").value) { $("rp-record").disabled = true; cmd.textContent = ""; return; }
            try {
                const p = await api("replay-plan", body());
                cmd.textContent = p.command;
                $("rp-record").disabled = false;
            } catch (e) {
                msg.append(el("div", { class: "msg bad" }, e.message));
                cmd.textContent = "";
                $("rp-record").disabled = true;
            }
        }, 200);
    }

    // ---- the jobs (the replay queue: manual recordings and the automatic one after training) ------------------------------------------------
    async function act(job, action) {
        try { await api(`jobs/${job.id}/${action}`, {}); } catch (e) { toast(e.message); }
        refresh();
    }

    function openInViewer(file) {
        const u = new URL(location.href);
        u.searchParams.delete("tab"); u.searchParams.delete("run"); u.searchParams.delete("checkpoint");
        u.searchParams.set("replay", file);
        history.replaceState(null, "", u);                                    // the address is the viewer's own deep link to this replay
        window.SFShell?.showTab("rp", "viewer");
        $("viewer-root").dispatchEvent(new CustomEvent("sfv:reload", { detail: { open: file } }));
        $("viewer-root").scrollIntoView({ behavior: "smooth", block: "start" });
    }

    function progressText(job) {
        if (job.status === "queued") return `queued ${fmt.time(job.created)}`;
        const lines = (job.log_tail || []).filter((l) => l.trim());
        if (job.status === "running") return lines.length ? lines[lines.length - 1].trim().slice(0, 160) : "starting: loading the model and playing the evaluation episodes";
        if (job.status === "done") return job.info?.replay_file ? `saved ${job.info.replay_file}` : "finished";
        if (job.status === "stopped") return "stopped before it finished";
        return job.error || (lines.length ? lines[lines.length - 1].trim().slice(0, 160) : `exit code ${job.exit_code}`);
    }

    function jobNode(job) {
        const i = job.info || {}, file = i.replay_file;
        const actions = [terminalButton({ job: job.id, stream: "replay" })];
        if (job.status === "running") {
            const stop = el("button", { class: "small danger", type: "button" }, "Stop");
            armedClick(stop, () => act(job, "stop"));
            actions.push(stop);
        } else if (job.status === "queued") {
            actions.push(el("button", { class: "small danger", type: "button", onclick: () => act(job, "remove") }, "Remove"));
        } else {
            if (file) actions.push(el("button", { class: "small primary", type: "button", "data-act": "open", onclick: () => openInViewer(file) }, "Open in viewer"));
            actions.push(el("button", { class: "small", type: "button", onclick: () => act(job, "remove") }, "Dismiss"));
        }
        const elapsed = job.started ? fmt.dur((job.finished || Date.now() / 1000) - job.started) : null;
        return el("div", { class: `job ${job.status}`, "data-job": job.id },
            el("div", { class: "head" }, el("span", { class: `badge ${job.status}` }, job.status), el("span", { class: "name" }, job.name),
               el("span", { class: "meta" }, `${i.checkpoint ?? "final"} · ${i.suite} · ${i.select}${i.auto ? " · automatic, after training" : ""}${elapsed ? " · " + elapsed : ""}` +
                   `${job.exit_code !== null && job.exit_code !== undefined ? " · exit code " + job.exit_code : ""}`),
               el("div", { class: "actions" }, actions)),
            job.status === "running" ? el("div", { class: "progress rp-indeterminate", role: "progressbar", "aria-label": "recording" }, el("div")) : null,
            el("div", { class: job.status === "failed" ? "err" : "hint" }, progressText(job)),
            el("div", { class: "cmdline" }, job.command),
            (job.log_tail?.length && job.status === "running") ? el("pre", { class: "log", style: "max-height:120px" }, job.log_tail.slice(-6).join("\n")) : null);
    }

    let sig = null;
    function renderJobs(jobs) {
        const s = JSON.stringify(jobs.map((j) => [j.id, j.status, j.info?.replay_file, (j.log_tail || []).slice(-1)[0], j.finished])) + (jobs.some((j) => j.status === "running") ? Math.floor(Date.now() / 3000) : "");
        if (s === sig) return;
        sig = s;
        $("rp-jobs-count").textContent = jobs.length ? `${jobs.filter((j) => j.status === "queued" || j.status === "running").length} active · ${jobs.length} listed` : "";
        $("replay-jobs").replaceChildren(...(jobs.length ? [...jobs].reverse().map(jobNode)
            : [el("div", { class: "empty" }, "No recordings yet. Choose a run and press Record replay; the job appears here with its progress.")]));
    }

    async function refresh() {
        let st;
        try { st = await api("state"); } catch { window.SFShell?.stateError(); return; }
        window.SFShell?.state(st);
        const jobs = st.replay_jobs || [];
        let added = false;
        for (const j of jobs) {                                               // a recording that has just finished: the viewer's list gains it
            if (seenStatus.has(j.id) && seenStatus.get(j.id) !== "done" && j.status === "done" && j.info?.replay_file) added = true;
            seenStatus.set(j.id, j.status);
        }
        renderJobs(jobs);
        if (added) {
            $("viewer-root").dispatchEvent(new CustomEvent("sfv:reload", { detail: {} }));   // keeps the replay that is playing
            loadRuns();
        }
    }

    // ---- start ------------------------------------------------------------------------------------------------------------------------------
    async function start() {
        try { const info = await api("info"); if (Array.isArray(info.suites) && info.suites.length) SUITES = info.suites; } catch { /* the runs' own suites are used */ }
        $("rp-run").addEventListener("change", () => { titleAuto = true; fillRun(); });
        for (const id of ["rp-checkpoint", "rp-suite", "rp-select", "rp-index"]) {
            $(id).addEventListener("input", () => {
                $("rp-index-wrap").style.display = $("rp-select").value === "index" ? "" : "none";
                suggestTitle(); plan();
            });
        }
        $("rp-title").addEventListener("input", () => { titleAuto = $("rp-title").value.trim() === ""; plan(); });
        $("rp-copy").addEventListener("click", () => copyText($("rp-command").querySelector("span").textContent));
        $("rp-record").addEventListener("click", async () => {
            $("rp-record").disabled = true;
            try { const job = await api("replay", body()); toast(`Recording a replay of ${job.name}`); }
            catch (e) { $("rp-msg").replaceChildren(el("div", { class: "msg bad" }, e.message)); }
            $("rp-record").disabled = false;
            refresh();
        });
        await loadRuns();
        const run = q.get("run");                                             // ?tab=record&run=<run>[&checkpoint=...]: Model Library, Training
        if (run && RUNS.some((r) => r.name === run)) {
            $("rp-run").value = run;
            titleAuto = true;
            fillRun();
            const ck = q.get("checkpoint");
            if (ck && [...$("rp-checkpoint").options].some((o) => o.value === ck)) { $("rp-checkpoint").value = ck; suggestTitle(); plan(); }
        } else if (run) $("rp-msg").replaceChildren(el("div", { class: "msg warn" }, `No run ${run} with a model or checkpoint under runs/.`));
        await refresh();
        setInterval(() => { if (!document.hidden) refresh(); }, 2000);
    }
    start();
})();
