// Runs page, Jobs panel: every queued and running Lab job (training, discovery, evidence, replay, evaluation, and the heatmaps and
// game replays queued after training) with its progress and the queue controls. Reads /api/state, the same answer the Experiments
// and Discovery pages use.

(function () {
    const KIND = { train: "Training", discovery: "Discovery", evidence: "Evidence", replay: "Replay", evaluate: "Evaluation",
                   capability_eval: "Capability vs PPO", library_validate: "Validate import", library_refine: "Refine capability",
                   heatmap: "Heatmap", games: "Run replays" };

    async function act(job, action) {
        try { await api(`jobs/${job.id}/${action}`, {}); } catch (e) { toast(e.message); }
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

    function row(job, paused) {
        const actions = [];
        if (job.status === "queued") {
            actions.push(el("button", { class: "small", title: "move up", onclick: () => act(job, "up") }, "↑"),
                         el("button", { class: "small", title: "move down", onclick: () => act(job, "down") }, "↓"),
                         el("button", { class: "small danger", onclick: () => act(job, "remove") }, "Remove"));
        } else {
            const stop = el("button", { class: "small danger" }, "Cancel");
            armedClick(stop, () => act(job, "stop"));
            actions.push(stop);
        }
        const link = job.kind === "train" || job.kind === "heatmap" || job.kind === "games"
            ? el("a", { href: `/runs.html?run=${encodeURIComponent(job.name)}&tab=${{ train: "training", heatmap: "heatmaps", games: "room" }[job.kind]}` }, job.name)
            : job.kind === "discovery" ? el("a", { href: "/discovery.html" }, job.name)
            : job.kind === "evidence" ? el("a", { href: `/library.html?id=${encodeURIComponent("local:" + (job.info?.run || job.name))}&analyze=1`, title: "Model Library: this model's Policy weakness analysis" }, job.name)
            : job.kind === "capability_eval" ? el("a", { href: `/evaluation.html?job=${job.id}`, title: "Open this evaluation in Evaluation" }, job.name) : job.name;
        return el("tr", {}, el("td", {}, KIND[job.kind] || job.kind), el("td", {}, link),
            el("td", {}, el("span", { class: `badge ${job.status}` }, job.status === "queued" && paused[job.kind] ? "queued (paused)" : job.status)),
            el("td", {}, progressText(job)), el("td", { class: "num" }, job.kind === "train" && job.progress ? fmt.dur(job.progress.elapsed)       // the server's clock, as on the Training page
                : job.started ? fmt.dur(Date.now() / 1000 - job.started) : "—"),
            el("td", {}, el("div", { class: "actions" }, actions)));
    }

    let sig = null;
    async function refresh() {
        let st;
        try { st = await api("state"); } catch { window.SFShell?.stateError(); return; }
        window.SFShell?.state(st);
        document.dispatchEvent(new CustomEvent("sf:state", { detail: st }));   // the Runs page reads its run's training job from it
        const paused = { train: st.paused, discovery: st.discovery_paused, evidence: st.discovery_paused };
        const jobs = [...st.train_jobs, ...(st.discovery_jobs || []), ...st.replay_jobs, ...st.eval_jobs, ...(st.heatmap_jobs || []), ...(st.games_jobs || [])]
            .filter((j) => j.status === "queued" || j.status === "running")
            .sort((a, b) => (a.status === "running" ? 0 : 1) - (b.status === "running" ? 0 : 1) || a.created - b.created);
        $("q-train").checked = st.paused;
        $("q-discovery").checked = st.discovery_paused;
        const finished = ["train_jobs", "discovery_jobs", "eval_jobs", "replay_jobs", "heatmap_jobs", "games_jobs"].map((k) => (st[k] || []).filter((j) => j.finished).length);
        const fsig = JSON.stringify(finished);
        if (fsig !== refresh._fsig && $("queue-finished") && typeof WS !== "undefined") { refresh._fsig = fsig; WS.finishedQueues($("queue-finished"), st, refresh); }
        const s = JSON.stringify([jobs, paused]);
        if (s === sig) return;
        sig = s;
        const t = $("jobs-table");
        t.replaceChildren(jobs.length
            ? el("tbody", {}, jobs.map((j) => row(j, paused)))
            : el("tbody", {}, el("tr", {}, el("td", { class: "empty" }, "Nothing queued or running. Start training on ", el("a", { href: "/experiments.html" }, "Training"),
                " or a run on ", el("a", { href: "/discovery.html" }, "Discovery"), "."))));
    }

    $("q-train").addEventListener("change", async () => { await api("pause", { paused: $("q-train").checked }); refresh(); });
    $("q-discovery").addEventListener("change", async () => { await api("discovery/pause", { paused: $("q-discovery").checked }); refresh(); });
    refresh();
    setInterval(refresh, 2000);
})();
