// SkillForge Lab · Runs page, Training tab: how a run is going, in plain words. Reads /api/training/<run> (the run's
// evaluation history, PPO's own statistics from progress.csv and its training summary) and draws: a one-line verdict,
// learning curves at each checkpoint, stuck metrics (standing still, stalls), PPO health checks and a checkpoint table.
// The progress tiles come from runs.js (the live snapshot, LIVE) when the run has one, else from the training data here.
// Uses common.js (el, fmt, api, RUN_COLORS, SUITE_HELP) and linechart.js.

const Training = (function () {
    const STORE = "skillforge.training.";
    const REFRESH_MS = 5000;                 // while the tab is open and the run is training
    const STEPS_PER_S = 15;                  // game steps per second of real play (frame_skip 4 at 60 frames/s)
    const OTHER_COLOR = "#9aa6c2";

    let run = null, data = null, other = null, timer = null, open = false, runs = [];
    let suite = localStorage.getItem(STORE + "suite") || "sto_fixed";
    let otherName = "";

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
        lineChart(box, { height: 200, xMax: data.run.timesteps || undefined, ...opts });
    }

    function series(key, scale = 1) {
        const mine = { name: run, color: RUN_COLORS[0], points: points(data.history.rows, key).map((p) => ({ ...p, y: p.y === null ? null : p.y * scale })) };
        if (!other) return [mine];
        return [mine, { name: other.run.name, color: OTHER_COLOR,
                        points: points(other.history.rows, key).map((p) => ({ ...p, y: p.y === null ? null : p.y * scale })) }];
    }

    function renderTiles() {
        if (data.has_live && typeof LIVE !== "undefined" && LIVE) return;     // runs.js shows the live tiles
        const p = data.progress[data.progress.length - 1] || {}, info = data.run;
        const total = info.timesteps, done = info.timesteps_done ?? p.timesteps;
        $("bar").style.width = `${(100 * (total && done ? Math.min(1, done / total) : 0)).toFixed(1)}%`;
        const eta = info.status === "running" && p.fps && total ? (total - done) / p.fps : null;
        const s = data.summary;
        $("stats").replaceChildren(
            stat("Timesteps", `${fmt.int(done)}${total ? " / " + fmt.steps(total) : ""}`),
            stat("Steps / s", fmt.int(s?.steps_per_second ?? p.fps)),
            stat("Elapsed", fmt.dur(s?.wall_seconds ?? p.elapsed)),
            stat("ETA", eta === null ? "—" : fmt.dur(eta)),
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

    function renderLearning() {
        const rows = data.history.rows;
        chart("tr-score", { title: "Game score", help: `Mean points per evaluation game (${suite})`, min: 0,
                            format: (v) => fmt.int(v), series: series("score") });
        const lvl = [{ name: "pellets eaten (level 1)", color: RUN_COLORS[0], points: points(rows, "first_level_fraction").map((p) => ({ ...p, y: p.y === null ? null : 100 * p.y })) },
                     { name: "cleared level 1", color: RUN_COLORS[1], points: points(rows, "completion_rate").map((p) => ({ ...p, y: p.y === null ? null : 100 * p.y })) }];
        if (other) lvl.push({ name: `${other.run.name}: pellets eaten`, color: OTHER_COLOR,
                              points: points(other.history.rows, "first_level_fraction").map((p) => ({ ...p, y: p.y === null ? null : 100 * p.y })) });
        chart("tr-level", { title: "Level 1 progress", help: "Share of level 1's 244 pellets eaten, and share of games that cleared it",
                            min: 0, max: 100, format: (v) => `${Math.round(v)}%`, series: lvl });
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
        chart("tr-still", { title: "Standing still", help: "Share of steps stopped against a wall", min: 0,
                            format: (v) => `${fmt.num(v, 1)}%`, series: series("stationary_pct") });
        chart("tr-stalls", { title: "Lives lost after a stall", help: "Per game: caught while standing still", min: 0,
                             format: (v) => fmt.num(v, 2), series: series("stall_deaths") });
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
            const c = el("div", {});
            card.append(c);
            requestAnimationFrame(() => lineChart(c, { small: true, height: 110, legend: false, xMax: total || undefined,
                format: H.num, series: [{ name: H.label, color: RUN_COLORS[0], points: vals }] }));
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
        const head = ["Steps", "Score", "Level 1 pellets", "Cleared level 1", "Deaths", "Standing still", "Longest stop", "Games & heatmap"];
        // the model's games on the Games tab, when that model was saved (the final model, or a checkpoint at this step)
        const ckpts = data.run.checkpoints || [];
        const watch = (tsteps, isFinal) => {
            const policy = isFinal && data.run.has_model ? "final" : ckpts.includes(tsteps) ? `ckpt${tsteps}` : null;
            return policy ? el("a", { href: "#", title: "This model's 8 games and its heatmap, on the Games tab",
                                      onclick: (e) => { e.preventDefault(); Games.show(policy); } }, "watch") : "—";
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
        $("tr-suite").replaceChildren(...suites.map((s) => el("option", { value: s }, `${s}${SUITE_HELP[s] ? ` (${SUITE_HELP[s]})` : ""}`)));
        $("tr-suite").value = suite;
        // other runs with evaluations: same objective first
        const others = runs.filter((r) => r.name !== run && r.evaluations > 0)
            .sort((a, b) => (b.objective === data.run.objective) - (a.objective === data.run.objective) || a.name.localeCompare(b.name));
        $("tr-other").replaceChildren(el("option", { value: "" }, "none"),
            ...others.map((r) => el("option", { value: r.name }, `${r.name} · ${r.objective}`)));
        if (!others.some((r) => r.name === otherName)) { otherName = ""; other = null; }
        $("tr-other").value = otherName;
        const objs = other && other.run.objective !== data.run.objective;
        $("tr-note").textContent = objs ? `${other.run.name} has another objective (${other.run.objective}); game score and level progress still compare.` : "";
    }

    function render() {
        if (!data || !open) return;
        fillSelects();
        renderTiles();
        renderVerdict();
        renderLearning();
        renderStuck();
        renderHealth();
        renderCheckpoints();
    }

    // ---- loading ----------------------------------------------------------------------------------------------------

    async function load() {
        clearTimeout(timer);
        if (!run || !open) return;
        const want = run;
        try {
            const [d, list] = await Promise.all([api(`training/${encodeURIComponent(want)}`), api("runs")]);
            if (want !== run) return;
            data = d; runs = list.runs;
            if (otherName && (!other || other.run.name !== otherName)) other = await api(`training/${encodeURIComponent(otherName)}`).catch(() => null);
        } catch (e) {
            $("tr-verdict").replaceChildren(el("span", { class: "hint" }, `Cannot load the training data: ${e.message}`));
            return;
        }
        render();
        if (data.run.status === "running") timer = setTimeout(load, REFRESH_MS);
    }

    $("tr-suite").addEventListener("change", () => { suite = $("tr-suite").value; localStorage.setItem(STORE + "suite", suite); render(); });
    $("tr-other").addEventListener("change", async () => {
        otherName = $("tr-other").value;
        other = otherName ? await api(`training/${encodeURIComponent(otherName)}`).catch(() => null) : null;
        render();
    });

    return {
        // runs.js: the selected run changed
        setRun(name) { if (name === run) return; run = name; data = null; other = null; otherName = ""; load(); },
        // runs.js: the Training tab was opened or closed
        setOpen(on) { open = on; if (on) { if (data) render(); load(); } else clearTimeout(timer); },
    };
})();
