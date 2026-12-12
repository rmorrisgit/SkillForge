// SkillForge Lab · Runs page, Training tab: how a run is going, in plain words. Reads /api/training/<run> (the run's
// evaluation history, PPO's own statistics from progress.csv and its training summary) and draws: a one-line verdict,
// learning curves at each checkpoint, stuck metrics (standing still, stalls), PPO health checks and a checkpoint table.
// The progress tiles come from runs.js (the live snapshot, LIVE) when the run has one, else from the training data here.
// Uses common.js (el, fmt, api, RUN_COLORS, suiteLabel) and charts.js.

const Training = (function () {
    const STORE = "skillforge.training.";
    const REFRESH_MS = 5000;                 // while the tab is open and the run is training
    const STEPS_PER_S = 15;                  // game steps per second of real play (frame_skip 4 at 60 frames/s)

    let run = null, data = null, timer = null, open = false;
    let suite = localStorage.getItem(STORE + "suite") || "sto_fixed";

    // ---- metrics ----------------------------------------------------------------------------------------------------

    const METRIC = {
        score: { label: "Game score", unit: "points", fmt: (v) => fmt.int(v), pct: false },
        completion_rate: { label: "Level 1 cleared", unit: "of games", fmt: (v) => fmt.pct(v, 0), pct: true },
        first_level_fraction: { label: "Level 1 pellets eaten", unit: "of 244", fmt: (v) => fmt.pct(v, 0), pct: true },
    };

    // the metric the objective is judged by: score for score and balanced runs; for speedrun runs the share of level 1
    // eaten until a level is cleared at all, then how often it is cleared
    function mainMetric(objective, rows) {
        if (objective !== "speedrun") return "score";
        return rows.some((r) => (r[`${suite}_completion_rate`] || 0) > 0) ? "completion_rate" : "first_level_fraction";
    }

    function col(rows, key) { return rows.map((r) => r[`${suite}_${key}`]).map((v) => (v === "" || v === undefined ? null : v)); }

    function avgLast(rows, key, n = 10) {
        const v = rows.slice(-n).map((r) => r[key]).filter((x) => typeof x === "number");
        return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
    }

    // ---- verdict ----------------------------------------------------------------------------------------------------

    function verdict() {
        const rows = data.history.rows, info = data.run;
        const key = mainMetric(info.objective, rows), M = METRIC[key];
        const running = info.status === "running";
        if (!rows.length) {
            const first = data.eval_freq && info.timesteps ? Math.min(data.eval_freq, info.timesteps) : data.eval_freq || info.timesteps;
            const at = !first ? "" : first === info.timesteps && first !== data.eval_freq ? " when training ends"
                     : ` at ${fmt.steps(first)} steps`;
            return { state: "wait", head: running ? "Training: no evaluation yet" : "No evaluations recorded",
                     sub: running ? `The first evaluation comes${at}.` : "This run has no evaluations to judge it by." };
        }
        const v = col(rows, key), last = v[v.length - 1], t = rows[rows.length - 1].timesteps;
        let best = -Infinity, bestAt = null;
        v.forEach((x, i) => { if (x !== null && x > best) { best = x; bestAt = rows[i].timesteps; } });
        const where = `${M.label.toLowerCase()} ${M.fmt(last)} at ${fmt.steps(t)} steps`;
        const bestNote = best > last && bestAt !== t ? ` Best: ${M.fmt(best)} at ${fmt.steps(bestAt)}.` : "";
        // compare with the evaluation about one interval earlier: the final evaluation comes only a few steps after the
        // last checkpoint's, so comparing those two would show noise, not a trend
        const gap = 0.5 * (data.eval_freq || 0);
        let j = rows.length - 2;
        while (j >= 0 && rows[j].timesteps > t - gap) j--;
        if (j < 0 || v[j] === null) return { state: "wait", head: `First evaluation: ${where}`, sub: "One more checkpoint is needed to see a trend." };
        const prev = v[j];
        // change from the earlier checkpoint: percent for points, percentage points for shares
        const change = M.pct ? 100 * (last - prev) : prev ? 100 * (last - prev) / Math.abs(prev) : 0;
        const unit = M.pct ? " points" : "%";
        const sign = change >= 0 ? "up" : "down";
        const delta = `${sign} ${Math.abs(change).toFixed(M.pct ? 1 : 0)}${unit} since ${fmt.steps(rows[j].timesteps)}`;
        // is the change bigger than the luck of the draw? Two standard errors of the difference between the two means
        // (from each checkpoint's spread over its n games), else a fixed rule of thumb when the spread is not recorded
        const n = data.suite_episodes?.[suite] || 0, a = rows[rows.length - 1], b = rows[j];
        let noise = null;
        if (n > 1 && key === "score" && typeof a[`${suite}_score_std`] === "number" && typeof b[`${suite}_score_std`] === "number")
            noise = 2 * Math.sqrt((a[`${suite}_score_std`] ** 2 + b[`${suite}_score_std`] ** 2) / n);
        else if (n > 1 && key === "completion_rate")
            noise = 2 * Math.sqrt((last * (1 - last) + prev * (1 - prev)) / n);
        const diff = last - prev;
        const real = noise !== null ? Math.abs(diff) > noise : Math.abs(change) > (M.pct ? 2 : 5);
        let state, head;
        if (real && diff > 0) { state = "ok"; head = "Improving"; }
        else if (real && diff < 0) { state = "bad"; head = "Getting worse"; }
        else { state = "flat"; head = "Levelling off"; }
        if (!running && info.status === "finished") head += " (finished)";
        const noiseNote = noise !== null && n > 1
            ? ` Changes under ${M.pct ? `${(100 * noise).toFixed(0)} points` : fmt.int(noise)} can be luck.`
            : n === 1 ? " One game per evaluation, so treat it with care." : "";
        return { state, head: `${head}: ${where}, ${delta}.`, sub: (bestNote.trim() || "Its best so far.") + noiseNote };
    }

    // ---- PPO health -------------------------------------------------------------------------------------------------

    const HEALTH = [
        { key: "entropy", label: "Exploration", series: (r) => (typeof r.entropy_loss === "number" ? -r.entropy_loss : null), num: (v) => v.toFixed(2),
          help: "Entropy of the policy's move choice: 1.61 = all five moves equally likely, 0 = always the same move.",
          judge: (v) => v < 0.25 ? ["bad", "Collapsed: almost always the same move."]
              : v < 0.5 ? ["warn", "Narrowing to a few moves."]
              : ["ok", "Still trying different moves."] },
        { key: "approx_kl", label: "Update size", series: (r) => r.approx_kl, num: (v) => v.toFixed(3),
          help: "How far each update moves the policy (approximate KL divergence between the old and new policy).",
          judge: (v) => v > 0.05 ? ["bad", "Very large updates: may be unstable."]
              : v > 0.03 ? ["warn", "Large updates."] : ["ok", "Small, steady updates."] },
        { key: "clip_fraction", label: "Clipping", series: (r) => r.clip_fraction, num: (v) => fmt.pct(v, 0),
          help: "Share of training samples where PPO's clip limited the update.",
          judge: (v) => v > 0.3 ? ["bad", "Most updates hit PPO's limit."]
              : v > 0.2 ? ["warn", "Many updates hit PPO's limit."] : ["ok", "Within PPO's limit."] },
        { key: "explained_variance", label: "Value predictions", series: (r) => r.explained_variance, num: (v) => v.toFixed(2),
          help: "How well the value network predicts the returns (explained variance: 1 = perfectly, 0 = no better than the average).",
          judge: (v, early) => v < 0 ? (early ? ["warn", "Not predicting yet (normal early on)."]
                                              : ["bad", "Worse than a constant guess."])
              : v < 0.5 ? ["warn", early ? "Still learning (normal early on)." : "Weak predictions."]
              : ["ok", "Predicts returns well."] },
    ];
    const MARK = { ok: "✓", warn: "!", bad: "✕", wait: "…", flat: "→" };
    const WORD = { ok: "Good", warn: "Watch", bad: "Problem" };

    // ---- drawing ----------------------------------------------------------------------------------------------------

    function points(rows, key) {
        return rows.map((r) => ({ x: r.timesteps, y: r[`${suite}_${key}`] ?? null }));
    }

    function chart(id, opts) {
        const box = $(id);
        box.innerHTML = "";
        drawChart(box, { height: 200, xMax: data.run.timesteps || undefined, ...opts });
    }

    function series(key, scale = 1) {
        return [{ name: run, color: RUN_COLORS[0], points: points(data.history.rows, key).map((p) => ({ ...p, y: p.y === null ? null : p.y * scale })) }];
    }

    function renderTiles() {
        if (data.has_live && typeof LIVE !== "undefined" && LIVE) return;     // runs.js shows the live tiles (from the same server numbers)
        // while this Lab trains the run, data.live is the server's live_progress (the Training page's queue numbers); else the run's files
        const p = data.progress[data.progress.length - 1] || {}, info = data.run, L = data.live;
        const total = (L && L.total) || info.timesteps, done = L && L.timesteps !== null && L.timesteps !== undefined ? L.timesteps : info.timesteps_done ?? p.timesteps;
        $("bar").style.width = `${(100 * (total && done ? Math.min(1, done / total) : 0)).toFixed(1)}%`;
        const eta = L ? L.eta_seconds : info.status === "running" && p.fps && total ? (total - done) / p.fps : null;
        const s = data.summary;
        const live = typeof liveState === "function" ? liveState(L, null) : null;
        if (live) { $("run-badge").replaceChildren(el("span", { class: `badge ${live.cls}` }, live.text)); $("tr-live").textContent = live.line; }
        else $("tr-live").textContent = info.status === "finished" ? "Training finished: these are the run's final numbers." : "";
        $("stats").replaceChildren(
            stat("Timesteps", `${fmt.int(done)}${total ? " / " + fmt.steps(total) : ""}`),
            stat("Steps / s", fmt.int(L ? L.fps : s?.steps_per_second ?? p.fps)),
            stat("Elapsed", fmt.dur(L ? L.elapsed : s?.wall_seconds ?? p.elapsed)),
            stat("ETA", eta === null || eta === undefined ? "—" : fmt.dur(eta)),
            stat("Training episodes", fmt.int(s?.training_episodes?.episodes)),
            stat("Mean training reward", fmt.int(p.ep_rew_mean)),
            stat("Evaluations", fmt.int(data.history.rows.length)),
            stat("Checkpoints", fmt.int(info.checkpoints.length)));
    }

    function renderVerdict() {
        const v = verdict();
        $("tr-verdict").replaceChildren(
            el("span", { class: `tr-mark ${v.state}` }, MARK[v.state]),
            el("div", {}, el("div", { class: "tr-head" }, v.head), el("div", { class: "hint" }, v.sub)));
    }

    // ---- the standard-PPO reference line ----------------------------------------------------------------------------
    // The average final result of every finished Standard PPO run evaluated on the same test games (same eval hash), this run
    // excepted: a dashed line on the score and level-1 charts, so a run's curve can be read against plain PPO at a glance.
    const REF = new Map();                // eval hash -> Promise of {n, names, bySuite: {suite: {score, pellets, clears}}}
    function standardReference(hash) {
        if (!hash) return Promise.resolve(null);
        if (!REF.has(hash)) REF.set(hash, (async () => {
            const runs = (await api("runs")).runs.filter((r) => r.status === "finished" && r.eval_hash === hash && r.classification?.policy === "standard");
            if (!runs.length) return null;
            const d = await api(`compare?runs=${encodeURIComponent(runs.map((r) => r.name).join(","))}`);
            const bySuite = {};
            for (const r of d.runs) for (const [sname, fe] of Object.entries(r.summary?.final_eval || {})) {
                (bySuite[sname] ||= []).push({ name: r.name, score: fe.score?.mean, pellets: fe.first_level_fraction?.mean, clears: fe.completion_rate });
            }
            return bySuite;
        })().catch(() => null));
        return REF.get(hash);
    }
    function refLine(key, scale = 1) {
        const all = (data._ref && data._ref[suite]) || [], list = all.filter((r) => r.name !== run && typeof r[key] === "number");
        if (!list.length) return [];
        const y = scale * list.reduce((a, r) => a + r[key], 0) / list.length;
        return [{ name: `Standard PPO (average of ${list.length} runs)`, y, color: "#8a94a8" }];
    }

    function renderLearning() {
        const rows = data.history.rows, lastRow = rows[rows.length - 1], firstRow = rows[0];
        const val = (r, k) => (r && typeof r[`${suite}_${k}`] === "number" ? r[`${suite}_${k}`] : null);
        const change = (k, f) => rows.length > 1 && val(firstRow, k) !== null ? `from ${f(val(firstRow, k))} at ${fmt.steps(firstRow.timesteps)}` : "";
        chart("tr-score", { title: "Game score", help: `Mean points per evaluation game (${suite})`, min: 0,
                            headline: { value: val(lastRow, "score") === null ? null : fmt.int(val(lastRow, "score")), text: `points per game ${change("score", fmt.int)}` },
                            refs: refLine("score"), format: (v) => fmt.int(v), series: series("score") });
        const lvl = [{ name: "pellets eaten (level 1)", color: RUN_COLORS[0], points: points(rows, "first_level_fraction").map((p) => ({ ...p, y: p.y === null ? null : 100 * p.y })) },
                     { name: "cleared level 1", color: RUN_COLORS[1], points: points(rows, "completion_rate").map((p) => ({ ...p, y: p.y === null ? null : 100 * p.y })) }];
        const pct = (v) => `${Math.round(100 * v)}%`;
        chart("tr-level", { title: "Level 1 progress", help: "Share of level 1's 244 pellets eaten, and share of games that cleared it",
                            headline: { value: val(lastRow, "completion_rate") === null ? null : pct(val(lastRow, "completion_rate")),
                                        text: `of games cleared level 1 ${change("completion_rate", pct)}` },
                            refs: refLine("clears", 100).map((r) => ({ ...r, name: r.name.replace("Standard PPO", "Standard PPO clears") })),
                            min: 0, max: 100, format: (v) => `${Math.round(v)}%`, series: lvl });
        // lives lost and levels cleared as numbers under the charts (their chart is under More details)
        const last = rows[rows.length - 1], first = rows[0], box = $("tr-level-facts");
        if (!last) { box.replaceChildren(); return; }
        const num = (r, k) => (r && typeof r[`${suite}_${k}`] === "number" ? r[`${suite}_${k}`] : null);
        const since = (k) => rows.length > 1 && num(first, k) !== null ? ` (${fmt.num(num(first, k), 2)} at ${fmt.steps(first.timesteps)})` : "";
        box.replaceChildren(
            el("span", {}, "Lives lost ", el("b", {}, num(last, "deaths") === null ? "—" : `${fmt.num(num(last, "deaths"), 2)} of 3`), ` per game${since("deaths")}`),
            el("span", {}, "levels cleared ", el("b", {}, num(last, "levels_cleared") === null ? "—" : fmt.num(num(last, "levels_cleared"), 2)), ` per game${since("levels_cleared")}`));
    }

    // the charts under "More details": drawn only while it is open
    function renderMore() {
        if (!$("tr-more").open) return;
        const rows = data.history.rows;
        chart("tr-lives", { title: "Lives lost and levels cleared", help: `Per evaluation game (${suite}); 3 lives per game`, min: 0,
                            format: (v) => fmt.num(v, 2), series: [
                                { name: "lives lost", color: RUN_COLORS[3], points: points(rows, "deaths") },
                                { name: "levels cleared", color: RUN_COLORS[2], points: points(rows, "levels_cleared") }] });
        // PPO's own episode reward (progress.csv): shaped by the objective, so not comparable across objectives and not the game score
        const reward = data.progress.filter((r) => typeof r.ep_rew_mean === "number").map((r) => ({ x: r.timesteps, y: r.ep_rew_mean }));
        chart("tr-reward", { title: "Training reward", help: "Mean episode reward in training, shaped by the objective: not the game score, not comparable across objectives",
                             format: (v) => fmt.num(v, 0), series: [{ name: "ep_rew_mean", color: RUN_COLORS[0], points: reward }] });
        chart("tr-still", { title: "Standing still", help: "Share of steps stopped against a wall", min: 0,
                            format: (v) => `${fmt.num(v, 1)}%`, series: series("stationary_pct") });
        chart("tr-stalls", { title: "Lives lost after a stall", help: "Per game: caught while standing still", min: 0,
                             format: (v) => fmt.num(v, 2), series: series("stall_deaths") });
        const prog = data.progress.filter((r) => typeof r.approx_kl === "number"), hc = $("tr-health-charts");
        hc.replaceChildren(...HEALTH.map((H) => {
            const c = el("div", {});
            requestAnimationFrame(() => drawChart(c, { title: H.label, help: H.help, height: 150, legend: false, xMax: data.run.timesteps || undefined,
                format: H.num, series: [{ name: H.label, color: RUN_COLORS[0], points: prog.map((r) => ({ x: r.timesteps, y: H.series(r) })).filter((p) => typeof p.y === "number") }] }));
            return c;
        }));
    }

    function renderStuck() {
        const rows = data.history.rows, last = rows[rows.length - 1];
        const box = $("tr-stuck-facts");
        if (!last) { box.replaceChildren(el("span", { class: "hint" }, "No evaluation yet.")); }
        else {
            const still = last[`${suite}_stationary_pct`], longest = last[`${suite}_longest_stop`], deaths = last[`${suite}_stall_deaths`];
            const first = rows[0][`${suite}_stationary_pct`];
            const trend = rows.length > 1 && typeof first === "number" && typeof still === "number"
                ? ` (${still <= first ? "down" : "up"} from ${first.toFixed(1)}% at ${fmt.steps(rows[0].timesteps)})` : "";
            box.replaceChildren(
                el("span", {}, "Standing still ", el("b", {}, typeof still === "number" ? `${still.toFixed(1)}%` : "—"), ` of steps${trend}`),
                el("span", {}, "longest stop ", el("b", {}, typeof longest === "number" ? `${fmt.int(longest)} steps` : "—"),
                   typeof longest === "number" ? ` (${fmt.num(longest / STEPS_PER_S, 1)} s)` : ""),
                el("span", {}, "lives lost after a stall ", el("b", {}, typeof deaths === "number" ? fmt.num(deaths, 2) : "—"), " per game"));
        }
    }

    function renderHealth() {
        const prog = data.progress.filter((r) => typeof r.approx_kl === "number");
        const box = $("tr-health");
        if (!prog.length) { box.replaceChildren(el("div", { class: "hint" }, "No PPO update yet (progress.csv is written after the first rollout).")); return; }
        const t = prog[prog.length - 1].timesteps, total = data.run.timesteps;
        const early = t < 100000 || (total && t < 0.1 * total);
        box.replaceChildren(...HEALTH.map((H) => {
            const vals = prog.map((r) => ({ x: r.timesteps, y: H.series(r) })).filter((p) => typeof p.y === "number");
            const recent = vals.slice(-10).map((p) => p.y), v = recent.length ? recent.reduce((a, b) => a + b, 0) / recent.length : null;
            const [state, text] = v === null ? ["wait", "No data yet."] : H.judge(v, early);
            const card = el("div", { class: `tr-hcard ${state}`, title: H.help },
                el("div", { class: "tr-hhead" }, el("span", { class: `tr-mark small ${state}` }, MARK[state]),
                   el("b", {}, H.label), el("span", { class: "tr-hval" }, v === null ? "—" : H.num(v)),
                   el("span", { class: "hint" }, WORD[state] || "")),
                el("div", { class: "tr-htext" }, text));
            return card;
        }));
    }

    // evaluation rows, plus a row for every saved checkpoint with no evaluation at its step; latest first
    function tableRows(rows, ckpts, finalT) {
        const evaluated = new Set(rows.map((r) => r.timesteps));
        const extra = ckpts.filter((c) => !evaluated.has(c) && !(finalT && c >= finalT && data.run.has_model))
            .map((c) => ({ timesteps: c, ckptOnly: true }));
        return rows.concat(extra).sort((a, b) => b.timesteps - a.timesteps || (a.label === "final" ? -1 : 1));
    }

    function renderCheckpoints() {
        const rows = data.history.rows, key = mainMetric(data.run.objective, rows);
        const best = Math.max(...col(rows, key).filter((v) => v !== null));
        $("tr-ckpt-note").textContent = rows.length ? `bold = best ${METRIC[key].label.toLowerCase()}` : "";
        const head = ["Steps", "Score", "Level 1 pellets", "Cleared level 1", "Deaths", "Standing still", "Longest stop", "Open model"];
        // the saved model at this step (the final model, or a checkpoint) in the Training room (its games) or Heatmaps (its heatmap)
        const ckpts = data.run.checkpoints || [];
        const watch = (tsteps, isFinal) => {
            const policy = isFinal && data.run.has_model ? "final" : ckpts.includes(tsteps) ? `ckpt${tsteps}` : null;
            if (!policy) return "—";
            const go = (tab, text, title) => el("a", { href: `?run=${encodeURIComponent(run)}&tab=${tab}${policy === "final" ? "" : `&model=${policy}`}`, title,
                                                   onclick: (e) => { e.preventDefault(); Games.show(policy, tab); } }, text);
            return el("span", { class: "tr-open" }, go("room", "games", "This model's 8 recorded games and its deaths, in the Training room"), " · ",
                      go("heatmaps", "heatmap", "This model's heatmap, on the Heatmaps tab"));
        };
        const finalT = data.summary?.total_timesteps;
        $("tr-ckpts").replaceChildren(
            el("thead", {}, el("tr", {}, head.map((h, i) => el("th", { class: i && i < 7 ? "num" : "" }, h)))),
            el("tbody", {}, rows.length ? tableRows(rows, ckpts, finalT).map((r) => {
                if (r.ckptOnly) {
                    return el("tr", { class: "ckpt-only" },
                        el("td", {}, `${fmt.steps(r.timesteps)} (checkpoint)`),
                        el("td", { colspan: 6, class: "hint", title: "Evaluations and checkpoints run on different schedules" }, "saved model, not evaluated"),
                        el("td", {}, watch(r.timesteps, false)));
                }
                const g = (k) => r[`${suite}_${k}`];
                const isBest = g(key) === best;
                return el("tr", {},
                    el("td", {}, r.label === "final" ? `${fmt.steps(r.timesteps)} (final)` : fmt.steps(r.timesteps)),
                    el("td", { class: "num" + (key === "score" && isBest ? " best" : "") }, fmt.int(g("score"))),
                    el("td", { class: "num" + (key === "first_level_fraction" && isBest ? " best" : "") }, fmt.pct(g("first_level_fraction"), 0)),
                    el("td", { class: "num" + (key === "completion_rate" && isBest ? " best" : "") }, fmt.pct(g("completion_rate"), 0)),
                    el("td", { class: "num" }, fmt.num(g("deaths"), 2)),
                    el("td", { class: "num" }, typeof g("stationary_pct") === "number" ? `${fmt.num(g("stationary_pct"), 1)}%` : "—"),
                    el("td", { class: "num" }, typeof g("longest_stop") === "number" ? `${fmt.int(g("longest_stop"))} steps` : "—"),
                    el("td", {}, watch(r.timesteps, r.label === "final" || r.timesteps === finalT)));
            }) : el("tr", {}, el("td", { colspan: head.length, class: "hint" }, "No evaluation yet."))));
    }

    function fillSelects() {
        const suites = data.run.suites.length ? data.run.suites : ["sto_fixed"];
        if (!suites.includes(suite)) suite = suites.includes("sto_fixed") ? "sto_fixed" : suites[0];
        // readable labels; the option values stay the evaluation protocol ids (det_fixed, sto_fixed, det_noop30) that name the data columns
        $("tr-suite").replaceChildren(...suites.map((s) => el("option", { value: s, title: s }, suiteLabel(s, data.suite_episodes?.[s]))));
        $("tr-suite").value = suite;
    }

    // hybrid runs: what PPO did with its capabilities at each evaluation (hybrid_eval.jsonl): how often it started one, how much of the game
    // the capabilities played, how long a multi-step execution lasted and why it ended; and the capability-removed evaluation when it exists
    // Selection telemetry of a hybrid run (hybrid_telemetry.json, hybrid_eval.jsonl, any circumstances analysis): the same /api/skills/experiment
    // answer and renderer (skillview.js) the Model Library used. Loaded when the section is opened, once per run.
    let usageFor = null;
    function loadUsage() {
        const d = $("tr-caps-usage");
        if (d.hidden || !d.open || usageFor === run) return;
        usageFor = run;
        const want = run, body = $("tr-caps-usage-body");
        body.replaceChildren(el("div", { class: "hint" }, "Loading…"));
        api(`skills/experiment?id=${encodeURIComponent("local:" + want)}`)
            .then((x) => { if (want === run) renderExperimentSkills(body, x); })
            .catch((e) => { if (want === run) { usageFor = null; body.replaceChildren(el("span", { class: "na" }, `Selection telemetry unavailable: ${e.message}`)); } });
    }
    $("tr-caps-usage").addEventListener("toggle", loadUsage);

    function renderCapabilities() {
        const c = data.capabilities, box = $("tr-caps");
        const hybrid = data.run.classification?.policy === "hybrid";        // selectable capabilities: there is selection telemetry to show
        $("tr-caps-panel").hidden = !c && !hybrid;
        $("tr-caps-usage").hidden = !hybrid;
        loadUsage();
        if (!c) {
            $("tr-caps-note").textContent = "";
            box.replaceChildren(el("div", { class: "hint" }, "No hybrid_eval.jsonl for this run: capability use at each evaluation is not recorded."));
            return;
        }
        const multi = c.max_option_steps > 1;
        $("tr-caps-note").textContent = multi ? `multi-step: a capability keeps control for up to ${c.max_option_steps} steps` : "single-step: one step per selection";
        const rows = c.evaluations.slice().reverse().map((e) => ({ e, s: e.suites[suite] })).filter((x) => x.s);
        const capNames = [...new Set(rows.flatMap((x) => Object.keys(x.s.capabilities || {})))];
        const head = ["Steps", "Decisions", "Selected (share of decisions)", "Steps played by capabilities"].concat(multi ? ["Starts", "Mean duration", "Durations", "Ended by"] : []);
        const fmtMap = (m) => m ? Object.entries(m).map(([k, v]) => `${k}: ${v}`).join(", ") : "—";
        const body = rows.map(({ e, s }) => {
            const per = capNames.map((n) => s.capabilities?.[n]).filter(Boolean);
            const starts = per.reduce((a, p) => a + (p.initiations || 0), 0);
            const steps = per.reduce((a, p) => a + (p.mean_duration || 0) * (p.initiations || 0), 0);
            const hist = {}, why = {};
            for (const p of per) {
                for (const [k, v] of Object.entries(p.durations || {})) hist[k] = (hist[k] || 0) + v;
                for (const [k, v] of Object.entries(p.reasons || {})) why[k] = (why[k] || 0) + v;
            }
            return el("tr", {},
                el("td", {}, e.label === "final" ? `${fmt.steps(e.timesteps)} (final)` : fmt.steps(e.timesteps)),
                el("td", { class: "num" }, fmt.int(s.decisions)),
                el("td", { class: "num" }, fmt.pct(s.selection_rate, 1)),
                el("td", { class: "num" }, fmt.pct(s.capability_step_share, 1)),
                ...(multi ? [el("td", { class: "num" }, fmt.int(starts)), el("td", { class: "num" }, starts ? fmt.num(steps / starts, 1) : "—"),
                             el("td", { class: "hint" }, fmtMap(hist)), el("td", { class: "hint" }, fmtMap(why))] : []));
        });
        const parts = [el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, head.map((h) => el("th", {}, h)))),
            el("tbody", {}, body.length ? body : el("tr", {}, el("td", { colspan: head.length, class: "hint" }, "No evaluation yet."))))];
        for (const r of c.removed || []) {
            const a = r.available?.[suite], x = r.removed?.[suite];
            if (!a || !x) continue;
            parts.push(el("div", { class: "hint", style: "margin-top:8px" },
                `Capability removed (${r.label}, ${suite}): score ${fmt.int(a.score_mean)} → ${fmt.int(x.score_mean)}, level 1 pellets ${fmt.pct(a.first_level_pellet_fraction, 0)} → ` +
                `${fmt.pct(x.first_level_pellet_fraction, 0)}, cleared ${fmt.pct(a.completion_rate, 0)} → ${fmt.pct(x.completion_rate, 0)}, lives lost ${fmt.num(a.lives_lost_mean, 2)} → ${fmt.num(x.lives_lost_mean, 2)}, ` +
                `training return ${fmt.num(a.return_mean, 0)} → ${fmt.num(x.return_mean, 0)} (the same trained policy with every capability masked out).`));
        }
        box.replaceChildren(...parts);
    }

    // The latest completed evaluation, every protocol side by side (formerly in the Training page's queue card). It says the step it was
    // measured at, so it never reads as the current state of a run that is still training. The selected protocol's row is marked.
    function renderLatest() {
        const rows = data.history.rows, last = rows[rows.length - 1], cols = data.history.columns || [];
        const fromCols = [...new Set(cols.filter((c) => c.endsWith("_completion_rate")).map((c) => c.replace(/_completion_rate$/, "")))];
        const suites = fromCols.length ? fromCols : data.run.suites;
        const running = data.run.status === "running";
        if (!last) {
            const first = data.eval_freq ? ` The first comes at ${fmt.steps(data.eval_freq)} steps.` : "";
            $("tr-latest-note").textContent = "";
            $("tr-latest").replaceChildren(el("tbody", {}, el("tr", {}, el("td", { class: "hint" }, `No evaluation yet.${running ? first : ""}`))));
            return;
        }
        const at = `${fmt.int(last.timesteps)} steps`;
        $("tr-latest-note").textContent = last.label === "final" ? `final model, evaluated at ${at}`
            : `evaluated at ${at}${running ? " · training has continued since" : ""}`;
        // the aggregate over all of a protocol's games (formerly also in the Model Library): mean ± spread, the best game, survival and speed
        const v = (s, k) => last[`${s}_${k}`];
        const has = (x) => x !== null && x !== undefined && x !== "";
        const head = [["Evaluation protocol"], ["Level completion rate"], ["Pellet fraction", "share of level 1's pellets eaten (mean); pellets per level below"],
                      ["Game score", "mean ± standard deviation; the best game below"], ["Deaths", "lives lost per game, of 3"], ["Levels cleared", "mean per game"],
                      ["Survival", "mean agent steps per game"], ["Level 1 clear time", "mean game ticks, over the games that cleared level 1"]];
        $("tr-latest").replaceChildren(
            el("thead", {}, el("tr", {}, head.map(([h, t], i) => el("th", { class: i ? "num" : "", title: t || "" }, h)))),
            el("tbody", {}, suites.map((s) => el("tr", { class: s === suite ? "sel" : "", title: s === suite ? "the protocol the charts below use" : "" },
                el("td", {}, suiteLabel(s, data.suite_episodes?.[s]), " ", el("code", { class: "hint" }, s)),
                el("td", { class: "num" }, fmt.pct(v(s, "completion_rate"), 0)),
                el("td", { class: "num" }, fmt.pct(v(s, "first_level_fraction")),
                   has(v(s, "pellets_per_level")) ? el("div", { class: "hint" }, `${fmt.num(v(s, "pellets_per_level"), 0)} per level`) : null),
                el("td", { class: "num" }, fmt.int(v(s, "score")), has(v(s, "score_std")) ? ` ± ${fmt.int(v(s, "score_std"))}` : "",
                   has(v(s, "score_max")) ? el("div", { class: "hint" }, `best ${fmt.int(v(s, "score_max"))}`) : null),
                el("td", { class: "num" }, fmt.num(v(s, "deaths"), 2)),
                el("td", { class: "num" }, fmt.num(v(s, "levels_cleared"), 2)),
                el("td", { class: "num" }, has(v(s, "steps")) ? `${fmt.int(v(s, "steps"))} steps` : "—"),
                el("td", { class: "num" }, has(v(s, "first_level_clear_ticks")) ? `${fmt.int(v(s, "first_level_clear_ticks"))} ticks` : el("span", { class: "hint" }, "not cleared"))))));
    }

    // What the training summary adds to the tiles (formerly in the Model Library): time spent evaluating, throughput without it, and the
    // training episodes that cleared a level. Only for a run that has finished (train_summary.json); a running run shows the live tiles.
    function renderFacts() {
        const s = data.summary, t = s?.training_episodes, box = $("tr-facts");
        if (!s) { box.replaceChildren(); return; }
        const bits = [];
        if (s.wall_seconds) bits.push(`Training took ${fmt.dur(s.wall_seconds)}${s.eval_seconds ? `, ${fmt.dur(s.eval_seconds)} of it evaluating` : ""}`);
        if (s.steps_per_second) bits.push(`${fmt.int(s.steps_per_second)} steps/s${s.steps_per_second_excluding_eval ? ` (${fmt.int(s.steps_per_second_excluding_eval)} excluding evaluation)` : ""}`);
        if (t) bits.push(`${fmt.int(t.episodes)} training episodes, ${fmt.int(t.episodes_clearing_a_level)} cleared a level`,
                         t.first_level_clear_timesteps ? `first level cleared in training at ${fmt.int(t.first_level_clear_timesteps)} steps` : "no level cleared in training");
        box.replaceChildren(...bits.flatMap((b, i) => [i ? el("span", { class: "sep" }, " · ") : null, el("span", {}, b)]).filter(Boolean));
    }

    function render() {
        if (!data || !open) return;
        fillSelects();
        renderTiles();
        renderFacts();
        renderLatest();
        renderVerdict();
        renderLearning();
        renderStuck();
        renderHealth();
        renderMore();
        renderCheckpoints();
        renderCapabilities();
    }

    // ---- loading ----------------------------------------------------------------------------------------------------

    async function load() {
        clearTimeout(timer);
        if (!run || !open) return;
        const want = run;
        try {
            const d = await api(`training/${encodeURIComponent(want)}`);
            if (want !== run) return;
            d._ref = data && data.run?.eval_hash === d.run.eval_hash ? data._ref : null;
            data = d;
            if (!data._ref) standardReference(data.run.eval_hash).then((ref) => { if (data === d && ref) { d._ref = ref; render(); } });
        } catch (e) {
            $("tr-verdict").replaceChildren(el("span", { class: "hint" }, `Cannot load the training data: ${e.message}`));
            return;
        }
        render();
        if (data.run.status === "running") timer = setTimeout(load, REFRESH_MS);
    }

    $("tr-more").addEventListener("toggle", () => { if (data && open) renderMore(); });
    $("tr-suite").addEventListener("change", () => { suite = $("tr-suite").value; localStorage.setItem(STORE + "suite", suite); render(); });

    return {
        // runs.js: the selected run changed
        setRun(name) { if (name === run) return; run = name; data = null; usageFor = null; load(); },
        // runs.js: the Training tab was opened or closed
        setOpen(on) { open = on; if (on) { if (data) render(); load(); } else clearTimeout(timer); },
        // runs.js: the run's status changed (e.g. training just finished): reload now instead of at the next refresh
        reload() { if (open) load(); },
    };
})();
