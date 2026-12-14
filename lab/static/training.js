// SkillForge Lab · Runs page, Training tab: how a run is going, in plain words. Reads /api/training/<run> (the run's
// evaluation history, PPO's own statistics from progress.csv and its training summary) and draws: a one-line verdict,
// learning curves at each checkpoint, stuck metrics (standing still, stalls), PPO health checks and a checkpoint table.
// The progress tiles come from runs.js (the live snapshot, LIVE) when the run has one, else from the training data here.
// Uses common.js (el, fmt, api, RUN_COLORS, suiteLabel) and charts.js.

const Training = (function () {
    const STORE = "skillforge.training.";
    const REFRESH_MS = 5000;                 // while the tab is open and the run is training
    const STEPS_PER_S = 15;                  // game steps per second of real play (frame_skip 4 at 60 frames/s)

    let run = null, data = null, replays = [], libraryId = null, libraryEntry = null, replayToken = 0, replaysLoading = false, timer = null, open = false, point = "final";
    let browserOpen = false, replaySort = { key: "score", dir: "desc" };
    // the third game card: which game it shows (remembered in this browser); skill use per replay file, read once
    let thirdPick = localStorage.getItem("skillforge.runs.thirdGame") || "median";
    const skillUse = new Map();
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

    function statTile(k, v, sub = "", title = "") {
        return el("div", { class: "stat", title },
            el("div", { class: "k" }, k),
            el("div", { class: "v" }, v),
            sub ? el("div", { class: "sub" }, sub) : null);
    }

    function statLine(k, v, sub = "", title = "") {
        return el("div", { class: "run-stat-row", title: title || null },
            el("span", { class: "run-stat-k" }, `${k}: `),
            el("span", { class: "run-stat-v" }, v),
            sub ? el("span", { class: "run-stat-sub" }, ` (${sub})`) : null);
    }

    function renderTiles() {
        if (data.has_live && typeof LIVE !== "undefined" && LIVE) return;     // runs.js shows the live tiles (from the same server numbers)
        // while this Lab trains the run, data.live is the server's live_progress (the Training page's queue numbers); else the run's files
        const p = data.progress[data.progress.length - 1] || {}, info = data.run, L = data.live;
        const total = (L && L.total) || info.timesteps, done = L && L.timesteps !== null && L.timesteps !== undefined ? L.timesteps : info.timesteps_done ?? p.timesteps;
        $("bar").style.width = `${(100 * (total && done ? Math.min(1, done / total) : 0)).toFixed(1)}%`;
        const finished = info.status === "finished";
        const eta = L ? L.eta_seconds : info.status === "running" && p.fps && total ? (total - done) / p.fps : null;
        const s = data.summary, te = s?.training_episodes;
        const live = typeof liveState === "function" ? liveState(L, null) : null;
        if (live) { $("run-badge")?.replaceChildren(el("span", { class: `badge ${live.cls}` }, live.text)); $("tr-live").textContent = live.line; }
        else $("tr-live").textContent = "";
        const lin = data.lineage || info.lineage;
        const progressStats = [];
        if (lin && (lin.inherited_ppo_steps > 0 || lin.status !== "complete")) {
            // verified inherited PPO steps + this run's recorded PPO steps; provisional until train_summary.json finalizes the current run
            const cumVal = lin.status === "complete" && lin.cumulative_ppo_steps != null
                ? `${fmt.int(lin.cumulative_ppo_steps)} steps`
                : lin.status === "complete" ? "unknown (current-run steps not recorded yet)" : `unknown (lineage ${lin.status || "unknown"})`;
            const inhTxt = lin.status === "complete" && lin.inherited_ppo_steps != null ? `${fmt.steps(lin.inherited_ppo_steps)} inherited` : "";
            const state = lin.status === "complete" && lin.cumulative_ppo_steps != null ? (lin.provisional ? "provisional" : "final") : "";
            progressStats.push(statLine("Cumulative PPO", cumVal, [inhTxt, state].filter(Boolean).join(" · ")));
        }
        progressStats.push(statLine("Current run", `${fmt.int(done)}${total ? " / " + fmt.steps(total) : ""} steps`));
        progressStats.push(statLine(
            "Steps / s",
            fmt.int(L ? L.fps : s?.steps_per_second ?? p.fps),
            !L && s?.steps_per_second_excluding_eval ? `${fmt.int(s.steps_per_second_excluding_eval)} excl. eval` : ""));
        progressStats.push(statLine(
            "Elapsed",
            fmt.dur(L ? L.elapsed : s?.wall_seconds ?? p.elapsed),
            !L && s?.eval_seconds ? `${fmt.dur(s.eval_seconds)} evaluating` : ""));
        if (!finished) progressStats.push(statLine("ETA", eta === null || eta === undefined ? "—" : fmt.dur(eta)));
        const gameplayStats = [
            statLine("Training episodes", fmt.int(te?.episodes),
                te ? `${fmt.int(te.episodes_clearing_a_level)} cleared a level` : ""),
            statLine("Mean training reward", fmt.int(p.ep_rew_mean)),
            statLine("Evaluations", fmt.int(data.history.rows.length)),
            statLine("Checkpoints", fmt.int(info.checkpoints.length)),
        ];
        $("stats").replaceChildren(
            el("div", { class: "run-stats-col" }, ...progressStats),
            el("div", { class: "run-stats-col" }, ...gameplayStats));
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
            // /api/results: every run's final evaluation per suite, read from its train_summary.json (one small request)
            const runs = (await api("results")).runs.filter((r) => r.status === "finished" && r.eval_hash === hash && r.policy === "standard");
            if (!runs.length) return null;
            const bySuite = {};
            for (const r of runs) for (const [sname, f] of Object.entries(r.results || {})) {
                if (f.source === "final") (bySuite[sname] ||= []).push({ name: r.name, score: f.score, pellets: f.pellets, clears: f.clears });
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
        const reward = data.progress.filter((r) => typeof r.ep_rew_mean === "number");
        const empty = !rows.length && !reward.length;
        $("tr-learning-charts").hidden = empty;
        $("tr-learning-empty").hidden = !empty;
        if (empty) {
            $("tr-learning-note").textContent = "";
            $("tr-level-facts").replaceChildren();
            $("tr-learning-empty").textContent = data.run.status === "running"
                ? "Waiting for the first evaluation checkpoint or PPO reward update."
                : "No evaluation checkpoints or training reward history recorded for this run.";
            return;
        }
        $("tr-learning-note").textContent = !rows.length
            ? "No evaluation checkpoints yet · training reward is under More details"
            : rows.length === 1
                ? `1 checkpoint (${suiteLabel(suite, data.suite_episodes?.[suite])}) · trend curves appear after 2+ checkpoints`
                : `${rows.length} checkpoints · ${suiteLabel(suite, data.suite_episodes?.[suite])}`;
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
        const reward = data.progress.filter((r) => typeof r.ep_rew_mean === "number").map((r) => ({ x: r.timesteps, y: r.ep_rew_mean }));
        chart("tr-lives", { title: "Lives lost and levels cleared", help: `Per evaluation game (${suite}); 3 lives per game`, min: 0,
                            format: (v) => fmt.num(v, 2), series: [
                                { name: "lives lost", color: RUN_COLORS[3], points: points(rows, "deaths") },
                                { name: "levels cleared", color: RUN_COLORS[2], points: points(rows, "levels_cleared") }] });
        // PPO's own episode reward (progress.csv): shaped by the objective, so not comparable across objectives and not the game score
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
        if (!last) {
            box.replaceChildren(el("span", { class: "hint" }, data.run.status === "running"
                ? "Waiting for the first evaluation checkpoint."
                : "No evaluation checkpoints recorded for this run."));
            return;
        }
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

    const PROTOCOLS = ["det_fixed", "sto_fixed", "det_noop30"];

    function suiteState(s) {
        const rows = data.history?.rows || [];
        const configured = (data.run?.suites || []).includes(s);
        const running = data.run?.status === "running";
        const recordedCount = rows.filter((r) =>
            [r[`${s}_score`], r[`${s}_completion_rate`], r[`${s}_first_level_fraction`]]
                .some((v) => v !== "" && v !== undefined && v !== null)
        ).length;
        if (recordedCount > 0) return { kind: "ready", configured, running, recordedCount };
        if (configured && running) return { kind: "pending", configured, running, recordedCount: 0 };
        return { kind: "unavailable", configured, running, recordedCount: 0 };
    }

    function selectSuite(next) {
        if (!next || next === suite) return;
        suite = next;
        localStorage.setItem(STORE + "suite", suite);
        render();
    }

    function syncSuite() {
        const configured = data.run.suites || [];
        const cols = data.history?.columns || [];
        const fromCols = [...new Set(cols.filter((c) => c.endsWith("_completion_rate")).map((c) => c.replace(/_completion_rate$/, "")))];
        const extra = [...new Set([...configured, ...fromCols])].filter((s) => !PROTOCOLS.includes(s));
        const allSuites = [...PROTOCOLS, ...extra];
        const states = new Map(allSuites.map((s) => [s, suiteState(s)]));
        const ready = allSuites.filter((s) => states.get(s).kind === "ready");
        const pending = allSuites.filter((s) => states.get(s).kind === "pending");
        const cur = states.get(suite);
        if (!cur || cur.kind === "unavailable") {
            if (ready.length) suite = ready.includes("sto_fixed") ? "sto_fixed" : ready[0];
            else if (pending.length) suite = pending.includes("sto_fixed") ? "sto_fixed" : pending[0];
            else suite = configured.includes("sto_fixed") ? "sto_fixed" : (configured[0] || "sto_fixed");
        }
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
        const eid = `${data?.run?.source === "reference" ? "reference" : "local"}:${want}`;
        body.replaceChildren(el("div", { class: "hint" }, "Loading…"));
        api(`skills/experiment?id=${encodeURIComponent(eid)}`)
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

    // The latest completed evaluation, every protocol side by side. Clicking a row selects that protocol for the verdict,
    // episode highlights, and charts below.
    function renderLatest() {
        const rows = data.history.rows, last = rows[rows.length - 1], cols = data.history.columns || [];
        const fromCols = [...new Set(cols.filter((c) => c.endsWith("_completion_rate")).map((c) => c.replace(/_completion_rate$/, "")))];
        const suites = fromCols.length ? fromCols : data.run.suites;
        const running = data.run.status === "running";
        if (!last) {
            const first = data.eval_freq ? ` The first evaluation is scheduled at ${fmt.steps(data.eval_freq)} steps.` : "";
            $("tr-latest-note").textContent = "";
            $("tr-latest").replaceChildren(el("tbody", {}, el("tr", {}, el("td", { class: "hint tr-empty-cell" },
                running ? `No evaluation completed yet.${first}` : "No evaluations were recorded for this run."))));
            return;
        }
        const at = `${fmt.int(last.timesteps)} steps`;
        $("tr-latest-note").textContent = (last.label === "final" ? `final model, evaluated at ${at}`
            : `evaluated at ${at}${running ? " · training has continued since" : ""}`) + (suites.length > 1 ? " · click a row to filter charts" : "");
        const v = (s, k) => last[`${s}_${k}`];
        const has = (x) => x !== null && x !== undefined && x !== "";
        const head = [["Evaluation protocol"], ["Level completion rate"], ["Pellet fraction", "share of level 1's pellets eaten (mean); pellets per level below"],
                      ["Game score", "mean ± standard deviation; the best game below"], ["Deaths", "lives lost per game, of 3"], ["Levels cleared", "mean per game"],
                      ["Survival", "mean agent steps per game"], ["Level 1 clear time", "mean game ticks, over the games that cleared level 1"]];
        const moveFocus = (idx, delta) => {
            const next = suites[(idx + delta + suites.length) % suites.length];
            selectSuite(next);
            $("tr-latest").querySelector(`tr[data-suite="${next}"]`)?.focus();
        };
        $("tr-latest").replaceChildren(
            el("thead", {}, el("tr", {}, head.map(([h, t], i) => el("th", { class: i ? "num" : "", title: t || "" }, h)))),
            el("tbody", {}, suites.map((s, idx) => {
                const selected = s === suite;
                const tip = `${SUITE_HELP[s] ? SUITE_HELP[s] + " · " : ""}${selected ? "Selected protocol for verdict and charts" : "Click to select this protocol for verdict and charts"}`;
                return el("tr", {
                    class: "tr-proto-row" + (selected ? " sel" : ""),
                    "data-suite": s,
                    tabindex: 0,
                    "aria-selected": String(selected),
                    title: tip,
                    onclick: () => selectSuite(s),
                    onkeydown: (e) => {
                        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); selectSuite(s); }
                        else if (e.key === "ArrowDown") { e.preventDefault(); moveFocus(idx, 1); }
                        else if (e.key === "ArrowUp") { e.preventDefault(); moveFocus(idx, -1); }
                    },
                },
                    el("td", {}, el("span", { class: "tr-proto-dot", "aria-hidden": "true" }), suiteLabel(s, data.suite_episodes?.[s]), " ", el("code", { class: "hint" }, s)),
                    el("td", { class: "num" }, fmt.pct(v(s, "completion_rate"), 0)),
                    el("td", { class: "num" }, fmt.pct(v(s, "first_level_fraction")),
                       has(v(s, "pellets_per_level")) ? el("div", { class: "hint" }, `${fmt.num(v(s, "pellets_per_level"), 0)} per level`) : null),
                    el("td", { class: "num" }, fmt.int(v(s, "score")), has(v(s, "score_std")) ? ` ± ${fmt.int(v(s, "score_std"))}` : "",
                       has(v(s, "score_max")) ? el("div", { class: "hint" }, `best ${fmt.int(v(s, "score_max"))}`) : null),
                    el("td", { class: "num" }, fmt.num(v(s, "deaths"), 2)),
                    el("td", { class: "num" }, fmt.num(v(s, "levels_cleared"), 2)),
                    el("td", { class: "num" }, has(v(s, "steps")) ? `${fmt.int(v(s, "steps"))} steps` : "—"),
                    el("td", { class: "num" }, has(v(s, "first_level_clear_ticks")) ? `${fmt.int(v(s, "first_level_clear_ticks"))} ticks` : el("span", { class: "hint" }, "not cleared")));
            })));
    }

    function normalizePolicy(ck, file = "") {
        if (ck === "final") return "final";
        if (typeof ck === "number" && Number.isFinite(ck)) return `ckpt${ck}`;
        if (typeof ck === "string" && ck) {
            if (ck === "final") return "final";
            if (/^ckpt\d+$/.test(ck)) return ck;
            if (/^\d+$/.test(ck)) return `ckpt${ck}`;
            return ck;
        }
        if (typeof file === "string") {
            if (/(?:^|[_/])final(?:[_.]|$)/.test(file)) return "final";
            const m = /(?:^|[_/])ckpt(\d+)(?:[_.]|$)/.exec(file);
            if (m) return `ckpt${m[1]}`;
        }
        return null;
    }

    function buildReplayRecord(r, runName, kind) {
        const isCat = kind === "catalogue";
        const o = isCat ? (r.outcome || {}) : r;
        const pelletsList = Array.isArray(o.pellets_per_level) ? o.pellets_per_level.filter((p) => typeof p === "number") : [];
        const lc = typeof o.levels_cleared === "number" ? o.levels_cleared : null;
        const dotsFinal = typeof o.dots_eaten_final_level === "number" ? o.dots_eaten_final_level : null;
        const pelletsTotal = pelletsList.length ? pelletsList.reduce((a, b) => a + b, 0)
            : (typeof o.pellets_total === "number" ? o.pellets_total : dotsFinal);
        const pelletsNext = lc !== null && lc >= 0 && lc < pelletsList.length ? pelletsList[lc] : dotsFinal;
        const steps = typeof o.steps === "number" ? o.steps : null;
        const ticks = typeof o.game_ticks === "number" ? o.game_ticks : null;
        const durationS = ticks !== null ? ticks / 60 : (steps !== null ? steps / 15 : null);
        const policy = normalizePolicy(isCat ? r.checkpoint : r.policy, r.file);
        const url = isCat
            ? (r.url || (r.file ? `/replay.html?replay=${encodeURIComponent(r.file)}` : null))
            : (r.file ? `/replay.html?replay_url=/api/games/${encodeURIComponent(runName)}/${encodeURIComponent(r.file)}` : null);
        return {
            policy,
            suite: r.suite || null,
            episode: r.episode ?? null,
            file: r.file || null,
            url,
            score: typeof o.score === "number" ? o.score : null,
            levels_cleared: lc,
            pellets_total: pelletsTotal,
            pellets_next_level: pelletsNext,
            pellets_per_level: pelletsList,
            steps,
            game_ticks: ticks,
            duration_s: durationS,
            deaths: typeof o.deaths === "number" ? o.deaths : null,
            rank: isCat ? null : r.rank ?? null,
            of: isCat ? null : r.of ?? null,
            in_run: !isCat,
        };
    }

    function renderLibraryLink() {
        const slot = $("run-library-link");
        if (!slot) return;
        slot.replaceChildren(libraryId
            ? el("a", {
                class: "btn small",
                href: `/library.html?id=${encodeURIComponent(libraryId)}`,
                title: "Open this run's model entry in the Model Library",
            }, "Open in Model Library")
            : el("button", {
                type: "button",
                class: "small",
                disabled: true,
                title: replaysLoading ? "Checking Model Library…" : "No matching entry in the Model Library for this run",
            }, "Open in Model Library"));
    }

    async function loadReplays(want, mine) {
        replaysLoading = true;
        renderLibraryLink();
        const preferRef = data?.run?.source === "reference" || (window.RUNS?.find?.((r) => r.name === want)?.source === "reference");
        const firstId = `${preferRef ? "reference" : "local"}:${want}`;
        const altId = `${preferRef ? "local" : "reference"}:${want}`;
        const fetchEntry = () => api(`library/${encodeURIComponent(firstId)}`).catch(() => api(`library/${encodeURIComponent(altId)}`).catch(() => null));
        const [entry, games] = await Promise.all([
            fetchEntry(),
            api(`games/${encodeURIComponent(want)}`).catch(() => null),
        ]);
        if (mine !== replayToken || want !== run) return;
        libraryId = entry?.id || null;
        libraryEntry = entry || null;
        const merged = [], seen = new Set();
        const add = (rec) => {
            const key = `${rec.policy}|${rec.suite}|${rec.episode}|${rec.score}|${rec.steps}`;
            if (seen.has(key)) return;
            seen.add(key);
            merged.push(rec);
        };
        for (const r of (games?.files || [])) add(buildReplayRecord(r, want, "game"));
        for (const r of (entry?.replays || [])) add(buildReplayRecord(r, want, "catalogue"));
        replays = merged;
        replaysLoading = false;
        renderLibraryLink();
        if (data) { renderRunMeta(); renderHighlights(); }
    }

    function activeReplays() {
        return Array.isArray(data?.replays) && data.replays.length ? data.replays : replays;
    }

    function targetPoint() {
        const list = activeReplays();
        const p = normalizePolicy(point) || "final";
        if (p !== "final") return p;
        if (data.run?.status !== "finished" && !list.some((r) => normalizePolicy(r.policy, r.file) === "final")) {
            const ckpts = data.run?.checkpoints || [];
            if (ckpts.length) return `ckpt${ckpts[ckpts.length - 1]}`;
        }
        return "final";
    }

    function pointLabel(p) {
        if (!p || p === "final") return "final model";
        const m = /^ckpt(\d+)$/.exec(p);
        return m ? `${fmt.steps(Number(m[1]))} checkpoint` : p;
    }

    function pickBestScore(list) {
        let best = null;
        for (const r of list) {
            if (typeof r.score !== "number") continue;
            if (!best
                || r.score > best.score
                || (r.score === best.score && (r.levels_cleared ?? -1) > (best.levels_cleared ?? -1))
                || (r.score === best.score && (r.levels_cleared ?? -1) === (best.levels_cleared ?? -1) && (r.pellets_total ?? -1) > (best.pellets_total ?? -1))) {
                best = r;
            }
        }
        return best;
    }

    function pickHighestLevel(list) {
        let best = null;
        for (const r of list) {
            if (typeof r.levels_cleared !== "number") continue;
            const lc = r.levels_cleared, blc = best ? best.levels_cleared : -1;
            const pn = r.pellets_next_level ?? -1, bpn = best ? (best.pellets_next_level ?? -1) : -1;
            const sc = r.score ?? -Infinity, bsc = best ? (best.score ?? -Infinity) : -Infinity;
            if (!best || lc > blc || (lc === blc && pn > bpn) || (lc === blc && pn === bpn && sc > bsc)) {
                best = r;
            }
        }
        return best;
    }

    function replayMetaNodes(rep) {
        const tagParts = [];
        if (rep.suite) tagParts.push(rep.suite);
        if (rep.episode !== null && rep.episode !== undefined) tagParts.push(`ep ${rep.episode + 1}`);
        const epTag = tagParts.length ? el("span", { title: SUITE_HELP[rep.suite] || "" }, tagParts.join(" · ")) : null;
        const link = rep.url
            ? el("a", { class: "btn small", href: rep.url, target: "_blank", rel: "noopener",
                title: "Open this recorded replay in the replay viewer" }, "Watch replay")
            : null;
        return [epTag, link].filter(Boolean);
    }

    function hlCard(title, badges, rep, tilesFn, emptyText, combined = false) {
        const head = el("div", { class: "tr-hl-head" },
            el("h3", {}, title),
            ...badges.map((b) => el("span", { class: "badge tr-ach" }, b)),
            el("span", { class: "right hint" }, ...(rep ? replayMetaNodes(rep) : [])));
        const body = rep
            ? el("div", { class: "stats tr-hl-stats" + (combined ? " combined" : "") }, ...tilesFn(rep))
            : el("div", { class: "hint" }, emptyText);
        return el("div", { class: "tr-hl-card" }, head, el("div", { class: "tr-hl-body" }, body));
    }

    function sortReplays(list) {
        const mul = replaySort.dir === "asc" ? 1 : -1;
        const num = (v) => (typeof v === "number" ? v : -Infinity);
        return [...list].sort((a, b) => {
            let d = 0;
            if (replaySort.key === "level") {
                d = num(a.levels_cleared) - num(b.levels_cleared);
                if (!d) d = num(a.pellets_next_level) - num(b.pellets_next_level);
                if (!d) d = num(a.score) - num(b.score);
            } else if (replaySort.key === "duration") {
                d = num(a.duration_s) - num(b.duration_s);
                if (!d) d = num(a.steps) - num(b.steps);
                if (!d) d = num(a.score) - num(b.score);
            } else {
                d = num(a.score) - num(b.score);
                if (!d) d = num(a.levels_cleared) - num(b.levels_cleared);
                if (!d) d = num(a.pellets_total) - num(b.pellets_total);
            }
            return d * mul;
        });
    }

    function setReplaySort(key) {
        if (replaySort.key === key) replaySort.dir = replaySort.dir === "desc" ? "asc" : "desc";
        else replaySort = { key, dir: "desc" };
        if (data) renderHighlights();
    }

    function renderReplayBrowser(matching) {
        const box = $("tr-hl-browser");
        if (!browserOpen || !matching.length) {
            box.hidden = true;
            box.replaceChildren();
            return;
        }
        box.hidden = false;
        const durText = (r) => r.duration_s !== null && r.duration_s !== undefined ? fmt.dur(r.duration_s) : "—";
        const durTitle = (r) => r.steps !== null && r.steps !== undefined ? `${fmt.int(r.steps)} steps` : "";
        const pelTitle = (r) => Array.isArray(r.pellets_per_level) && r.pellets_per_level.length
            ? `Per level: ${r.pellets_per_level.join(", ")}` : "";
        const arrow = (k) => replaySort.key === k ? (replaySort.dir === "desc" ? " ↓" : " ↑") : "";
        const sortBtn = (k, label) => el("button", {
            type: "button",
            class: "small tr-sort-btn" + (replaySort.key === k ? " on" : ""),
            onclick: () => setReplaySort(k),
        }, `${label}${arrow(k)}`);
        const sorted = sortReplays(matching);
        const head = [
            ["Protocol", false],
            ["Episode", false],
            ["Score", true, "score"],
            ["Level reached", true, "level"],
            ["Pellets", true],
            ["Duration", true, "duration"],
            ["", false],
        ];
        box.replaceChildren(
            el("div", { class: "tr-hl-sortbar" },
                el("span", { class: "hint" }, "Sort by"),
                sortBtn("score", "Score"),
                sortBtn("level", "Level reached"),
                sortBtn("duration", "Duration")),
            el("div", { class: "table-wrap tr-hl-table-wrap" },
                el("table", { class: "data compact tr-hl-table" },
                    el("thead", {}, el("tr", {}, head.map(([lbl, isNum, sortKey]) =>
                        el("th", {
                            class: (isNum ? "num" : "") + (sortKey ? " sortable" : ""),
                            onclick: sortKey ? () => setReplaySort(sortKey) : null,
                            title: sortKey ? `Sort by ${lbl.toLowerCase()}` : "",
                        }, sortKey ? `${lbl}${arrow(sortKey)}` : lbl)))),
                    el("tbody", {}, sorted.map((r) => el("tr", {},
                        el("td", { title: SUITE_HELP[r.suite] || "" }, r.suite ? el("code", {}, r.suite) : "—"),
                        el("td", {}, r.episode !== null && r.episode !== undefined ? `ep ${r.episode + 1}` : "—"),
                        el("td", { class: "num" }, r.score !== null && r.score !== undefined ? fmt.int(r.score) : "—"),
                        el("td", { class: "num", title: r.levels_cleared !== null && r.levels_cleared !== undefined ? `${fmt.int(r.levels_cleared)} cleared` : "" },
                            r.levels_cleared !== null && r.levels_cleared !== undefined ? `Level ${fmt.int(r.levels_cleared + 1)}` : "—"),
                        el("td", { class: "num", title: pelTitle(r) },
                            r.pellets_total !== null && r.pellets_total !== undefined ? fmt.int(r.pellets_total) : "—"),
                        el("td", { class: "num", title: durTitle(r) }, durText(r)),
                        el("td", { class: "num" }, r.url
                            ? el("a", { class: "btn small", href: r.url, target: "_blank", rel: "noopener",
                                title: "Open this recorded replay in the replay viewer" }, "Watch replay")
                            : el("span", { class: "hint" }, "—"))))))));
    }

    // ---- the three game cards: the best game, the worst game and a third one the user picks ------------------------------

    const THIRD_PICKS = {
        median: { label: "Median game", help: "the middle game by score" },
        average: { label: "Closest to average", help: "the game whose score is closest to the mean of these games" },
        level: { label: "Highest level", help: "the game that got furthest (levels, then pellets on the last level)" },
        longest: { label: "Longest game", help: "the game that lasted the most steps" },
        shortest: { label: "Shortest game", help: "the game that ended soonest" },
    };
    const num = (v) => (typeof v === "number" ? v : null);

    // the games of one suite only: games of different suites are not comparable (sto_fixed if it is there, else the one with most games)
    function cardPool(list) {
        const by = new Map();
        for (const r of list) if (num(r.score) !== null) by.set(r.suite || "", [...(by.get(r.suite || "") || []), r]);
        if (!by.size) return { suite: null, games: [] };
        const suite = by.has("sto_fixed") ? "sto_fixed" : [...by.keys()].sort((a, b) => by.get(b).length - by.get(a).length)[0];
        return { suite, games: by.get(suite) };
    }

    function pickThird(games, how) {
        const byScore = [...games].sort((a, b) => a.score - b.score);
        if (how === "average") {
            const mean = games.reduce((a, r) => a + r.score, 0) / games.length;
            return byScore.reduce((best, r) => (Math.abs(r.score - mean) < Math.abs(best.score - mean) ? r : best));
        }
        if (how === "level") return pickHighestLevel(games);
        if (how === "longest" || how === "shortest") {
            const s = games.filter((r) => num(r.steps) !== null);
            if (!s.length) return null;
            return s.reduce((best, r) => ((how === "longest" ? r.steps > best.steps : r.steps < best.steps) ? r : best));
        }
        return byScore[Math.floor((byScore.length - 1) / 2)];          // median (the lower middle for an even count)
    }

    // how often PPO picked each move and skill in one recorded game (hybrid runs), from the replay's telemetry
    async function loadSkillUse(r) {
        const key = `${run}|${r.file}`;
        if (skillUse.has(key)) return skillUse.get(key);
        let out = null;
        try {
            const rep = await api(`games/${encodeURIComponent(run)}/${encodeURIComponent(r.file)}`);
            const t = rep.telemetry || {}, hy = t.hybrid;
            if (hy && Array.isArray(t.decisions)) {
                const counts = new Array(hy.action_map.length).fill(0);
                for (const d of t.decisions) if (d >= 0 && d < counts.length) counts[d] += 1;
                out = { total: t.decisions.length, moves: counts.slice(0, hy.n_primitive).reduce((a, b) => a + b, 0),
                        skills: hy.skills.map((sk, k) => ({ name: sk.name || `${sk.skill_id}@v${sk.version}`, count: counts[hy.n_primitive + k] || 0,
                                                            color: SKILL_COLORS[k % SKILL_COLORS.length] })) };
            } else {
                out = { total: (rep.actions || []).length, moves: (rep.actions || []).length, skills: [] };
            }
        } catch (e) { out = null; }
        skillUse.set(key, out);
        return out;
    }

    // a bar split into the moves and each skill, with every part's share listed under it
    function skillBreakdown(u) {
        if (!u) return el("div", { class: "hint" }, "Skill use not recorded for this game.");
        if (!u.skills.length) return el("div", { class: "hint" }, "No skills: every decision was a move (Standard PPO).");
        const parts = [{ name: "Moves", count: u.moves, color: "#5b6478" }, ...u.skills];
        const pct = (n) => (u.total ? (100 * n) / u.total : 0);
        return el("div", { class: "gc-skills" },
            el("div", { class: "gc-skillbar", title: "share of this game's decisions" },
                parts.filter((p) => p.count).map((p) => el("span", { style: `width:${pct(p.count).toFixed(2)}%;background:${p.color}`, title: `${p.name}: ${pct(p.count).toFixed(1)}%` }))),
            el("div", { class: "gc-skill-rows" }, parts.map((p) => el("div", { class: "gc-skill-row" },
                el("i", { class: "swatch", style: `background:${p.color}` }), el("span", { class: "name" }, p.name),
                el("b", {}, `${pct(p.count).toFixed(1)}%`), el("span", { class: "hint" }, fmt.int(p.count))))));
    }

    function gameCard(kind, title, r, extraHead, tone) {
        const lvl = num(r?.levels_cleared);
        const head = el("div", { class: "tr-hl-head" }, el("h3", {}, title), extraHead || null,
            el("span", { class: "right hint" }, ...(r ? replayMetaNodes(r) : [])));
        if (!r) return el("div", { class: `tr-hl-card game-card ${tone}` }, head, el("div", { class: "hint" }, "No recorded game."));
        const tiles = el("div", { class: "stats tr-hl-stats gc-stats" },
            statTile("Score", fmt.int(r.score), r.rank && r.of ? `#${r.rank} of ${r.of} games` : ""),
            statTile("Level reached", lvl === null ? "—" : `Level ${fmt.int(lvl + 1)}`, lvl === null ? "" : `${fmt.int(lvl)} cleared`),
            statTile("Pellets", num(r.pellets_total) === null ? "—" : fmt.int(r.pellets_total),
                     num(r.pellets_next_level) === null || lvl === null ? "" : `${fmt.int(r.pellets_next_level)} on level ${lvl + 1}`),
            statTile("Lives lost", num(r.deaths) === null ? "—" : fmt.int(r.deaths)),
            statTile("Length", r.duration_s === null || r.duration_s === undefined ? "—" : fmt.dur(r.duration_s),
                     num(r.steps) === null ? "" : `${fmt.int(r.steps)} steps`));
        const skills = el("div", { class: "gc-skill-slot" }, el("div", { class: "hint" }, r.in_run ? "Loading skill use…" : "Skill use not recorded for this game."));
        if (r.in_run && r.file) {
            const want = `${run}|${r.file}`;
            loadSkillUse(r).then((u) => { if (skills.isConnected && skills.dataset.key === want) skills.replaceChildren(skillBreakdown(u)); });
            skills.dataset.key = want;
        }
        return el("div", { class: `tr-hl-card game-card ${tone}`, "data-kind": kind }, head, tiles,
            el("div", { class: "gc-sub" }, "Skill use"), skills);
    }

    function renderGameCards(matching, emptyText) {
        const grid = $("tr-highlights");
        grid.classList.remove("single");
        grid.classList.add("three");
        const { suite, games } = cardPool(matching);
        if (!games.length) { grid.replaceChildren(el("div", { class: "hint" }, emptyText)); return; }
        const best = pickBestScore(games);
        const worst = [...games].sort((a, b) => a.score - b.score || (a.levels_cleared ?? 0) - (b.levels_cleared ?? 0))[0];
        const third = pickThird(games, thirdPick);
        const pick = el("select", { class: "gc-pick", title: "which game this card shows" },
            Object.entries(THIRD_PICKS).map(([k, v]) => el("option", { value: k, selected: k === thirdPick, title: v.help }, v.label)));
        pick.addEventListener("change", () => { thirdPick = pick.value; localStorage.setItem("skillforge.runs.thirdGame", thirdPick); renderGameCards(matching, emptyText); });
        const highest = pickHighestLevel(games);
        grid.replaceChildren(
            gameCard("best", "Best game", best, best === highest && games.some((g) => (g.levels_cleared ?? 0) < (best.levels_cleared ?? 0)) ? el("span", { class: "badge tr-ach" }, "Highest level too") : null, "best"),
            gameCard("worst", "Worst game", worst, null, "worst"),
            gameCard("third", "", third, pick, "third"));
        grid.querySelector('[data-kind="third"] h3')?.remove();          // the picker is the third card's title
        $("tr-hl-point").textContent = `${pointLabel(targetPoint())} · ${games.length} recorded ${suite || ""} games`;
    }

    function renderHighlights() {
        const pt = targetPoint(), ptLbl = pointLabel(pt);
        const list = activeReplays();
        const matching = list.filter((r) => normalizePolicy(r.policy, r.file) === pt);
        $("tr-hl-point").textContent = ptLbl;
        const countBtn = $("tr-hl-count");
        const loadingOnly = replaysLoading && !matching.length;
        const countLabel = loadingOnly ? "Loading replays…" : `${matching.length} recorded replay${matching.length === 1 ? "" : "s"}`;
        if (!matching.length) browserOpen = false;
        countBtn.disabled = !matching.length;
        countBtn.setAttribute("aria-expanded", String(browserOpen && matching.length > 0));
        countBtn.textContent = matching.length ? `${countLabel} ${browserOpen ? "▴" : "▾"}` : countLabel;
        countBtn.title = matching.length ? "Click to browse and sort all recorded replays for this checkpoint" : `No recorded replays for ${ptLbl}`;

        const emptyText = loadingOnly ? "Loading recorded replays…" : `No recorded replay for ${ptLbl}.`;
        const durText = (r) => r.duration_s !== null && r.duration_s !== undefined ? fmt.dur(r.duration_s) : "—";
        const durTitle = (r) => r.steps !== null && r.steps !== undefined ? `${fmt.int(r.steps)} steps` : "";
        const pelTitle = (r) => Array.isArray(r.pellets_per_level) && r.pellets_per_level.length
            ? `Per level: ${r.pellets_per_level.join(", ")}` : "";
        renderGameCards(matching, emptyText);
        renderReplayBrowser(matching);
    }

    // Lineage and milestone notes under the summary tiles (elapsed, throughput, and episode counts are consolidated into the tiles above).
    function renderFacts() {
        const s = data.summary, t = s?.training_episodes, box = $("tr-facts");
        const lin = data.lineage || data.run?.lineage;
        const pipe = data.pipeline;
        if (!s && !lin && !pipe && !data.live?.stage_label) { box.replaceChildren(); return; }
        const bits = [];
        if (data.live?.stage_label) {
            const lp = data.live;
            const prog = lp.stage_current != null && lp.stage_total ? ` (${fmt.int(lp.stage_current)} / ${fmt.int(lp.stage_total)} ${lp.stage_unit || ""})` : "";
            bits.push(`Pipeline stage: ${lp.stage_label}${prog}${lp.stage_detail ? ` · ${lp.stage_detail}` : ""}`);
        }
        if (pipe) {
            if (pipe.demos_pairs != null) bits.push(`Demonstrations: ${fmt.int(pipe.demos_pairs)} pairs${pipe.demos_validation_pairs != null ? ` (${fmt.int(pipe.demos_validation_pairs)} val)` : ""}`);
            if (pipe.bc_best_epoch != null) {
                const acc = pipe.bc_val_acc != null ? ` · val acc ${(100 * pipe.bc_val_acc).toFixed(1)}%` : "";
                const nll = pipe.bc_val_nll != null ? ` · val loss ${pipe.bc_val_nll}` : "";
                bits.push(`BC selected epoch: ${pipe.bc_best_epoch}${pipe.bc_epochs ? "/" + pipe.bc_epochs : ""}${acc}${nll}`);
            }
        }
        if (lin && (lin.inherited_ppo_steps > 0 || lin.status !== "complete" || lin.behaviour_cloning?.stages)) {
            if (lin.status === "complete" && lin.inherited_ppo_steps > 0) {
                const par = lin.parent?.source_run ? ` from ${lin.parent.source_run} (${lin.parent.source_checkpoint === "final" ? "final" : "ckpt " + fmt.int(lin.parent.source_checkpoint)})` : "";
                const cur = lin.current_ppo_steps != null ? ` + current run ${fmt.int(lin.current_ppo_steps)} steps${lin.provisional ? " recorded so far" : ""}` : "";
                const state = lin.cumulative_ppo_steps == null ? "" : lin.provisional ? " · provisional: the run has not finished, so this is not a finalized training total" : " · final";
                bits.push(`Cumulative PPO: ${lin.cumulative_ppo_steps != null ? fmt.int(lin.cumulative_ppo_steps) + " steps" : "unknown (current-run steps not recorded yet)"} (Inherited PPO: ${fmt.int(lin.inherited_ppo_steps)} steps${par}${cur})${state}`);
            } else if (lin.status && lin.status !== "complete") {
                bits.push(`Cumulative PPO: unknown (lineage ${lin.status}${lin.unknown_reasons?.length ? `: ${lin.unknown_reasons[0]}` : ""})`);
            }
            if (lin.behaviour_cloning?.stages) {
                bits.push(`BC (separate): ${fmt.int(lin.behaviour_cloning.total_samples)} samples across ${lin.behaviour_cloning.stages} stage${lin.behaviour_cloning.stages === 1 ? "" : "s"}`);
            }
        }
        if (t) {
            bits.push(t.first_level_clear_timesteps ? `First level cleared in training at ${fmt.int(t.first_level_clear_timesteps)} steps` : "No level cleared in training");
        }
        box.replaceChildren(...bits.flatMap((b, i) => [i ? el("span", { class: "sep" }, " · ") : null, el("span", {}, b)]).filter(Boolean));
    }

    function renderRunMeta() {
        const titleEl = $("run-title"), cfgEl = $("run-config");
        if (!titleEl || !cfgEl) return;
        const info = data?.run || {};
        titleEl.textContent = info.name || run || "";
        const le = libraryEntry;
        const envBase = data?.environment || (le?.environment === "pacman" ? "Pac-Man" : le?.environment) || "Pac-Man";
        const cm = info.collision_mode;
        const envTxt = cm ? `${envBase} (${cm})` : envBase;
        const policyTxt = info.classification ? modelClassLabel(info.classification) : null;
        const seed = info.seed ?? le?.seed;
        const obj = info.objective ?? le?.objective;
        const mask = data?.action_mask ?? le?.action_mask;
        const lr = data?.learning_rate ?? le?.training?.learning_rate;
        const ent = data?.ent_coef ?? le?.training?.ent_coef;
        const fmtRate = (v) => (v === null || v === undefined || v === "") ? null : String(v);
        const line1 = [
            `Environment: ${envTxt}`,
            policyTxt ? `Policy: ${policyTxt}` : null,
            seed !== null && seed !== undefined ? `Seed: ${seed}` : null,
        ].filter(Boolean).join(" · ");
        const line2 = [
            obj ? `Objective: ${obj}` : null,
            mask ? `Action mask: ${mask}` : null,
        ].filter(Boolean).join(" · ");
        const line3 = [
            fmtRate(lr) ? `Learning rate: ${fmtRate(lr)}` : null,
            fmtRate(ent) ? `Entropy coef: ${fmtRate(ent)}` : null,
        ].filter(Boolean).join(" · ");
        const lines = [line1, line2, line3].filter(Boolean);
        cfgEl.replaceChildren(...lines.map((t) => el("div", { class: "run-config-line" }, t)));
    }

    function render() {
        if (!data) return;
        syncSuite();
        renderRunMeta();
        renderHighlights();
        renderTiles();
        renderFacts();
        renderVerdict();
        if (!open) return;
        renderLatest();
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
        if (!run) return;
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
        if (Array.isArray(data.replays) && data.replays.length) {
            replays = data.replays;
            replaysLoading = false;
        }
        render();
        if (data.run.status === "running") timer = setTimeout(load, REFRESH_MS);
    }

    $("tr-more").addEventListener("toggle", () => { if (data && open) renderMore(); });
    $("tr-hl-count").addEventListener("click", () => {
        if ($("tr-hl-count").disabled) return;
        browserOpen = !browserOpen;
        if (data) renderHighlights();
    });

    return {
        // runs.js: the selected run changed
        setRun(name) {
            if (name === run) return;
            run = name; data = null; replays = []; libraryId = null; libraryEntry = null; browserOpen = false; usageFor = null;
            if ($("run-title")) $("run-title").textContent = name || "";
            if ($("run-config")) $("run-config").replaceChildren();
            const mine = ++replayToken;
            if (name) loadReplays(name, mine);
            else { replaysLoading = false; renderLibraryLink(); }
            load();
        },
        // runs.js: the selected checkpoint/model changed
        setPoint(next) { const p = next || "final"; if (p === point) return; point = p; if (data) renderHighlights(); },
        // runs.js: the Training tab was opened or closed
        setOpen(on) { open = on; if (on) { if (data) render(); else if (run) load(); } },
        // runs.js: the run's status changed (e.g. training just finished): reload now instead of at the next refresh
        reload() { load(); },
    };
})();
