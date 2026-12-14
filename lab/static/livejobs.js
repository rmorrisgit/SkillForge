// Runs page, Jobs panel: every queued and running Lab job (training, discovery, evidence, replay, evaluation, and the heatmaps and
// game replays queued after training) with its progress and the queue controls. Reads /api/state, the same answer the Experiments
// and Discovery pages use.

(function () {
    const KIND = { train: "Training", discovery: "Discovery", evidence: "Evidence", replay: "Replay", evaluate: "Evaluation",
                   capability_eval: "Capability vs PPO", library_validate: "Validate import", library_refine: "Refine capability",
                   heatmap: "Heatmap", games: "Run replays" };

    let armedStop = { id: null, until: 0, timer: null };

    function showError(msg) {
        const box = $("jobs-error");
        if (box) { box.textContent = msg || ""; box.hidden = !msg; }
        if (msg) toast(msg);
    }

    function clearArmed() {
        clearTimeout(armedStop.timer);
        armedStop = { id: null, until: 0, timer: null };
    }

    function armStop(job) {
        const now = Date.now();
        if (armedStop.id === job.id && now < armedStop.until) {
            clearArmed();
            act(job, "stop");
            return;
        }
        clearArmed();
        armedStop = {
            id: job.id,
            until: now + 3500,
            timer: setTimeout(() => { clearArmed(); sig = null; renderTable(lastJobs, lastPaused); }, 3500),
        };
        sig = null;
        renderTable(lastJobs, lastPaused);
    }

    async function act(job, action) {
        showError("");
        try {
            const res = await api(`jobs/${job.id}/${action}`, {});
            if (res && res.ok === false) showError(`Could not ${action} job #${job.id} (${job.name}).`);
        } catch (e) {
            showError(`Job #${job.id} (${job.name}) ${action} failed: ${e.message}`);
        }
        sig = null;
        refresh();
    }

    function progressText(job) {
        if (job.status === "queued") return `queued ${fmt.time(job.created)}`;
        const p = job.progress;
        if (job.kind === "train" && p) {
            const steps = p.timesteps !== null && p.timesteps !== undefined ? `${fmt.int(p.timesteps)} / ${fmt.steps(p.total)}` : "starting";
            return `${steps} · ${fmt.int(p.fps)} steps/s · ETA ${p.eta_seconds !== null && p.eta_seconds !== undefined ? fmt.dur(p.eta_seconds) : "—"}` +
                (p.ep_rew_mean !== undefined && p.ep_rew_mean !== null ? ` · episode reward ${fmt.num(p.ep_rew_mean, 1)}` : "");
        }
        if (job.kind === "discovery") {
            if (!p) return "starting";
            const c = p.counts, o = p.objectives[p.objectives.length - 1];
            return `${p.stage_label}${o ? " · " + o.name : ""} · evaluated ${c.evaluated}, accepted ${c.accepted}, rejected ${c.rejected}, unreadable ${c.unreadable}`;
        }
        const last = (job.log_tail || []).filter((l) => l.trim()).slice(-1)[0];
        return last ? last.slice(0, 140) : "running";
    }

    function row(job, paused, pos) {
        const actions = [];
        if (job.status === "queued") {
            actions.push(el("button", { class: "small", type: "button", title: "Move up in queue", disabled: pos.first, onclick: () => act(job, "up") }, "↑"),
                         el("button", { class: "small", type: "button", title: "Move down in queue", disabled: pos.last, onclick: () => act(job, "down") }, "↓"),
                         el("button", { class: "small danger", type: "button", title: `Remove queued job #${job.id}`, onclick: () => act(job, "remove") }, "Remove"));
        } else {
            const armed = armedStop.id === job.id && Date.now() < armedStop.until;
            actions.push(el("button", {
                class: "small danger" + (armed ? " armed" : ""),
                type: "button",
                title: armed ? `Click again to stop job #${job.id}` : `Stop running job #${job.id}`,
                onclick: () => armStop(job),
            }, armed ? "Click again to confirm" : "Cancel"));
        }
        const link = job.kind === "train" || job.kind === "heatmap" || job.kind === "games"
            ? el("a", { href: `/runs.html?run=${encodeURIComponent(job.name)}&tab=${{ train: "training", heatmap: "heatmaps", games: "room" }[job.kind]}` }, job.name)
            : job.kind === "discovery" ? el("a", { href: "/discovery.html" }, job.name)
            : job.kind === "evidence" ? el("a", { href: `/library.html?id=${encodeURIComponent("local:" + (job.info?.run || job.name))}&analyze=1`, title: "Model Library: this model's Policy weakness analysis" }, job.name)
            : job.kind === "capability_eval" ? el("a", { href: `/evaluation.html?job=${job.id}`, title: "Open this evaluation in Evaluation" }, job.name) : job.name;
        return el("tr", { "data-job-id": job.id }, el("td", {}, KIND[job.kind] || job.kind), el("td", {}, link),
            el("td", {}, el("span", { class: `badge ${job.status}` }, job.status === "queued" && paused[job.kind] ? "queued (paused)" : job.status)),
            el("td", {}, progressText(job)), el("td", { class: "num" }, job.kind === "train" && job.progress ? fmt.dur(job.progress.elapsed)       // the server's clock, as on the Training page
                : job.started ? fmt.dur(Date.now() / 1000 - job.started) : "—"),
            el("td", {}, el("div", { class: "actions" }, actions)));
    }

    let sig = null, lastJobs = [], lastPaused = {};

    function renderTable(jobs, paused) {
        const queuedByQueue = new Map();
        for (const j of jobs) {
            if (j.status !== "queued") continue;
            const qk = j._queue || j.kind;
            if (!queuedByQueue.has(qk)) queuedByQueue.set(qk, []);
            queuedByQueue.get(qk).push(j.id);
        }
        const t = $("jobs-table");
        t.replaceChildren(jobs.length
            ? el("tbody", {}, jobs.map((j) => {
                const qlist = queuedByQueue.get(j._queue || j.kind) || [];
                const idx = qlist.indexOf(j.id);
                return row(j, paused, { first: idx <= 0, last: idx < 0 || idx >= qlist.length - 1 });
            }))
            : el("tbody", {}, el("tr", {}, el("td", { class: "empty" }, "Nothing queued or running. Start training on ", el("a", { href: "/experiments.html" }, "Training"),
                " or a run on ", el("a", { href: "/discovery.html" }, "Discovery"), "."))));
    }

    async function refresh() {
        let st;
        try { st = await api("state"); } catch { window.SFShell?.stateError(); return; }
        window.SFShell?.state(st);
        document.dispatchEvent(new CustomEvent("sf:state", { detail: st }));   // the Runs page reads its run's training job from it
        const paused = { train: st.paused, discovery: st.discovery_paused, evidence: st.discovery_paused };
        // Preserve each queue's exact backend order (running first, then queued in worker order so ↑/↓ reorder is reflected immediately).
        const tagged = [
            ...(st.train_jobs || []).map((j) => ({ ...j, _queue: "train" })),
            ...(st.discovery_jobs || []).map((j) => ({ ...j, _queue: "discovery" })),
            ...(st.replay_jobs || []).map((j) => ({ ...j, _queue: "replay" })),
            ...(st.eval_jobs || []).map((j) => ({ ...j, _queue: "evaluate" })),
            ...(st.heatmap_jobs || []).map((j) => ({ ...j, _queue: "heatmap" })),
            ...(st.games_jobs || []).map((j) => ({ ...j, _queue: "games" })),
        ].filter((j) => j.status === "queued" || j.status === "running");
        const jobs = [...tagged.filter((j) => j.status === "running"), ...tagged.filter((j) => j.status === "queued")];
        if (armedStop.id !== null && !jobs.some((j) => j.id === armedStop.id && j.status === "running")) clearArmed();
        $("q-train").checked = st.paused;
        $("q-discovery").checked = st.discovery_paused;
        const finished = ["train_jobs", "discovery_jobs", "eval_jobs", "replay_jobs", "heatmap_jobs", "games_jobs"].map((k) => (st[k] || []).filter((j) => j.finished).length);
        const fsig = JSON.stringify(finished);
        if (fsig !== refresh._fsig && $("queue-finished") && typeof WS !== "undefined") { refresh._fsig = fsig; WS.finishedQueues($("queue-finished"), st, refresh); }
        const s = JSON.stringify([jobs, paused, armedStop.id]);
        if (s === sig) return;
        sig = s;
        lastJobs = jobs;
        lastPaused = paused;
        renderTable(jobs, paused);
    }

    $("q-train").addEventListener("change", async () => { try { await api("pause", { paused: $("q-train").checked }); showError(""); } catch (e) { showError(e.message); } refresh(); });
    $("q-discovery").addEventListener("change", async () => { try { await api("discovery/pause", { paused: $("q-discovery").checked }); showError(""); } catch (e) { showError(e.message); } refresh(); });
    refresh();
    setInterval(refresh, 2000);
})();
