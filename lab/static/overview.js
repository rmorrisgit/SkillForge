// SkillForge Lab, Overview page: workspace facts, job status, recent experiments and discovery runs.
// Read only: it reads existing endpoints (/api/state, /api/health, /api/runs, /api/library, /api/compare, /api/games/<run>, /api/discovery/libraries,
// /api/discovery/runs) and starts nothing. The policy leaderboard ranks recorded results only.

(function () {
    const fact = (k, v, href, title) => el(href ? "a" : "div", { class: "ov-fact", href, title }, el("div", { class: "k" }, k), el("div", { class: "v" }, v));
    const started = (r) => typeof r.started === "number" ? r.started : (Date.parse(r.started || "") / 1000 || 0);
    const when = (t) => t ? new Date(t * 1000).toLocaleString([], { year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "—";
    const count = (jobs, s) => (jobs || []).filter((j) => j.status === s).length;

    let runs = [], libs = [], health = null;

    function renderWorkspace() {
        const finished = runs.filter((r) => r.status === "finished").length;
        $("ov-facts").replaceChildren(
            fact("Training runs", `${runs.length}`, "/library.html", `${finished} finished; folders under runs/`),
            fact("With a model", `${runs.filter((r) => r.has_model).length}`, "/runs.html"),
            fact("Capability libraries", `${libs.length}`, "/skills.html?tab=libraries",
                 `${libs.filter((l) => l.capability_kind === "predictive").length} predictive, ${libs.filter((l) => l.capability_kind !== "predictive").length} reactive`),
            fact("Ollama", !health ? "…" : !health.llm?.available ? "not reachable"
                     : health.llm.model ? (health.llm.model_installed ? "ready" : "model missing") : `${health.llm.installed_models || 0} models`, "/discovery.html",
                 health?.llm ? `${health.llm.endpoint || ""} · model ${health.llm.model || "?"}${health.llm.error ? " · " + health.llm.error : ""}` : ""));
        const f = health?.workspace_view;
        $("ov-focus").textContent = !f ? "" : f.focus
            ? `The workspace is focused on ${f.focus}: the Skill Library and Discovery show this library alone (Capabilities always lists every library). Use "Clear focus" on either page to lift it.`
            : "No library focus: every capability library is shown.";
    }

    function renderJobs(st) {
        const other = ["replay_jobs", "eval_jobs", "heatmap_jobs", "games_jobs"];
        $("ov-jobfacts").replaceChildren(
            fact("Training", `${count(st.train_jobs, "running")} running · ${count(st.train_jobs, "queued")} queued`, "/experiments.html", st.paused ? "queue paused" : ""),
            fact("Discovery", `${count(st.discovery_jobs, "running")} running · ${count(st.discovery_jobs, "queued")} queued`, "/discovery.html", st.discovery_paused ? "queue paused" : ""),
            fact("Other jobs", `${other.reduce((n, k) => n + count(st[k], "running"), 0)} running · ${other.reduce((n, k) => n + count(st[k], "queued"), 0)} queued`, "/runs.html",
                 "replays, evaluations, heatmaps, game recordings"));
        const all = [...st.train_jobs, ...(st.discovery_jobs || []), ...st.replay_jobs, ...st.eval_jobs, ...(st.heatmap_jobs || []), ...(st.games_jobs || [])];
        const live = all.filter((j) => j.status === "running" || j.status === "queued");
        const notes = [];
        if (st.paused) notes.push("Training queue paused.");
        if (st.discovery_paused) notes.push("Discovery queue paused.");
        $("ov-running").replaceChildren(
            ...(notes.length ? [el("div", { class: "msg warn" }, notes.join(" "))] : []),
            live.length ? el("table", { class: "data compact" }, el("tbody", {}, live.slice(0, 8).map((j) => {
                const p = j.progress || {};
                return el("tr", {}, el("td", {}, el("span", { class: `badge ${j.status}` }, j.status)), el("td", {}, j.kind),
                          el("td", { class: "mono" }, j.kind === "train" && j.status === "running"
                              ? el("a", { href: `/runs.html?run=${encodeURIComponent(j.name)}&tab=training` }, j.name)
                              : j.kind === "capability_eval" ? el("a", { href: `/evaluation.html?job=${j.id}`, title: "Open this evaluation in Evaluation" }, j.name) : j.name),
                          el("td", { class: "num" }, p.fraction !== undefined && p.fraction !== null ? fmt.pct(p.fraction, 0) : ""));
            }))) : el("div", { class: "empty" }, "Nothing running or queued."));
    }

    function renderRuns() {
        const rows = [...runs].sort((a, b) => started(b) - started(a)).slice(0, 10);
        $("ov-recent-count").textContent = runs.length > rows.length ? `newest ${rows.length} of ${runs.length}` : "";
        if (!rows.length) { $("ov-runs").replaceChildren(el("tbody", {}, el("tr", {}, el("td", { class: "empty" }, "No training runs yet. Start one on the Training page.")))); return; }
        $("ov-runs").replaceChildren(
            el("thead", {}, el("tr", {}, ["Run", "Status", "Objective", "Steps", "Seed", "Started", ""].map((h) => el("th", {}, h)))),
            el("tbody", {}, rows.map((r) => el("tr", {},
                el("td", { title: r.name }, r.display_name || r.name), el("td", {}, el("span", { class: `badge ${r.status}` }, r.status)), el("td", {}, r.objective || "—"),
                el("td", { class: "num", title: r.lineage && (r.lineage.inherited_ppo_steps > 0 || r.lineage.status !== "complete")
                    ? `Current run: ${fmt.int(r.timesteps_done)} steps · Inherited PPO: ${r.lineage.inherited_ppo_steps != null ? fmt.int(r.lineage.inherited_ppo_steps) + " steps" : "unknown"} · Cumulative PPO: ${r.lineage.cumulative_ppo_steps != null ? fmt.int(r.lineage.cumulative_ppo_steps) + " steps" : "unknown"}${r.lineage.bc_samples ? ` · BC samples (separate): ${fmt.int(r.lineage.bc_samples)}` : ""}` : "" },
                    r.lineage && r.lineage.status === "complete" && r.lineage.inherited_ppo_steps > 0 && r.lineage.cumulative_ppo_steps != null
                        ? [el("div", {}, `Cumulative PPO: ${fmt.steps(r.lineage.cumulative_ppo_steps)}${r.lineage.provisional ? " (provisional)" : ""}`),
                           el("div", { class: "hint" }, `Current run: ${fmt.steps(r.timesteps_done)} / ${fmt.steps(r.timesteps)}`)]
                        : [`${fmt.steps(r.timesteps_done)} / ${fmt.steps(r.timesteps)}`,
                           r.lineage && r.lineage.status && r.lineage.status !== "complete"
                               ? el("div", { class: "hint" }, `Cumulative PPO: unknown (lineage ${r.lineage.status})`) : null]),
                el("td", { class: "num" }, r.seed ?? "—"),
                el("td", {}, when(started(r))),
                el("td", {}, el("div", { class: "actions" },
                    el("a", { class: "btn", href: `/runs.html?run=${encodeURIComponent(r.name)}` }, "Open"),
                    r.evaluations ? el("a", { class: "btn", href: `/compare.html?runs=${encodeURIComponent(r.name)}` }, "Compare") : null,
                    r.has_model || r.checkpoints?.length ? el("a", { class: "btn", href: `/library.html?id=${encodeURIComponent("local:" + r.name)}&analyze=1`, title: "Model Library: measure this policy's weaknesses for failure-driven discovery" }, "Analyze weaknesses") : null,
                    r.has_model || r.checkpoints?.length ? el("a", { class: "btn", href: `/evaluation.html?run=${encodeURIComponent(r.name)}`, title: "evaluate capabilities against this policy" }, "Evaluate capabilities") : null))))));
    }

    // ---- policy leaderboard ---------------------------------------------------------------------------------------------
    // Recorded results only, from existing read-only endpoints: /api/library (experiments, policy type, single-game replays from the replay index),
    // /api/compare (the final evaluation in train_summary.json, else the latest eval_history.csv row: the Compare page's own definition) and, for
    // standard runs, /api/games/<run> (games recorded by skillforge.run_replays). A value a file does not record is shown as "not recorded", never
    // estimated. Aggregate evaluations (a suite's episodes summarised) and individual games (one recorded episode) are separate views, never one ranking.
    const LB_STORE = "sf.overview.leaderboard";
    const LB_TOP = 5;
    const NR = "not recorded";
    // sort keys: how to read a value from an aggregate row (a) and from a game row (g); "asc" = lower is better. A missing reader = not defined there.
    const SORTS = {
        score_max: { label: "Highest score", a: (r) => r.scoreMax, g: (r) => r.score, dir: "desc" },
        score_mean: { label: "Average score", a: (r) => r.score, dir: "desc" },
        pellets: { label: "Most pellets", a: (r) => r.pellets, g: (r) => r.pellets, dir: "desc" },
        level: { label: "Highest level reached", a: (r) => r.levelsMax, g: (r) => r.levels, dir: "desc" },
        completion: { label: "Level completion rate", a: (r) => r.completion, dir: "desc" },
        fastest: { label: "Fastest completion", a: (r) => r.fastest, g: (r) => r.fastest, dir: "asc" },
        // survival: fewest lives lost, then the longest games (more agent steps survived)
        survival: { label: "Survival", a: (r) => r.deaths, g: (r) => r.deaths, dir: "asc", tie: (r) => r.steps },
    };
    const lb = { entries: [], compare: {}, games: {}, expanded: false, loaded: false, error: null,
                 state: (() => { try { return JSON.parse(localStorage.getItem(LB_STORE)) || {}; } catch { return {}; } })() };
    const num = (v) => (typeof v === "number" && Number.isFinite(v) ? v : null);
    const val = (id) => $(id).value;
    const entryKey = (e) => (e.source === "local" ? e.name : e.id);          // the name /api/compare takes (compare.js does the same)

    // Model classification from the server (lab/model_class.py: config, meta and manifest, never the name); the label is shared with the Library, Runs and Compare.
    function policyType(e) {
        const c = e.classification;
        return modelClassLabel(c) + (c && c.policy === "hybrid" && c.max_option_steps ? ` · max option ${c.max_option_steps}` : "");
    }
    // the Compare page's "final results" (compare.js finalRow): final_eval when finished, else the latest evaluation row
    function aggregateRow(e, c, suite) {
        const fe = c?.summary?.final_eval?.[suite];
        const base = { kind: "aggregate", e, c, suite };
        if (fe) {
            const clear = fe.first_level_clear_ticks;
            return { ...base, source: "final", at: num(c.summary.total_timesteps), episodes: num(fe.episodes), checkpoint: "final",
                     score: num(fe.score?.mean), scoreMax: num(fe.score?.max), pellets: num(fe.first_level_fraction?.mean), pelletsMax: num(fe.first_level_fraction?.max),
                     levelsMax: num(fe.levels_cleared?.max), completion: num(fe.completion_rate), fastest: clear ? num(clear.min) : null,
                     deaths: num(fe.deaths?.mean), steps: num(fe.steps?.mean) };
        }
        const rows = c?.history?.rows || [];
        const last = rows[rows.length - 1];
        if (!last || num(last[`${suite}_score`]) === null) return null;
        const label = String(last.label ?? "");
        // eval_history.csv records means and the score / pellet-fraction maxima; the maximum level and the fastest clear are only in final_eval
        return { ...base, source: "latest", at: num(last.timesteps), episodes: null, checkpoint: /^\d+$/.test(label) ? Number(label) : label || null,
                 score: num(last[`${suite}_score`]), scoreMax: num(last[`${suite}_score_max`]), pellets: num(last[`${suite}_first_level_fraction`]),
                 pelletsMax: num(last[`${suite}_first_level_fraction_max`]), levelsMax: null, completion: num(last[`${suite}_completion_rate`]),
                 fastest: null, deaths: num(last[`${suite}_deaths`]), steps: num(last[`${suite}_steps`]) };
    }

    function gameRows(e) {
        const out = [];
        for (const r of e.replays || []) {                                 // replay index (pacman_gym/web/replays): kind single_episode
            const o = r.outcome || {};
            const ticks = (o.level_clear_ticks || []).filter((t) => num(t) !== null);
            out.push({ kind: "game", e, suite: r.suite || null, checkpoint: r.checkpoint ?? null, episode: r.episode ?? null, origin: "replay",
                       score: num(o.score), pellets: num(o.pellets_total), levels: num(o.levels_cleared), fastest: ticks.length ? Math.min(...ticks) : null,
                       deaths: num(o.deaths), steps: num(o.steps), url: r.url || null, title: r.title });
        }
        for (const g of lb.games[e.name] || []) {                          // runs/<run>/replays (Runs page, Training room); no clear times recorded there
            if (g.owner_id !== e.id || (e.replays || []).some(r => r.recording_id === g.recording_id)) continue;
            const pp = (g.pellets_per_level || []).filter((p) => num(p) !== null);
            out.push({ kind: "game", e, suite: g.suite, checkpoint: g.policy === "final" ? "final" : Number(String(g.policy).replace(/^ckpt/, "")) || g.policy,
                       episode: g.episode, origin: "games", score: num(g.score), pellets: pp.length ? pp.reduce((a, b) => a + b, 0) : null,
                       levels: num(g.levels_cleared), fastest: null, deaths: num(g.deaths), steps: num(g.steps),
                       url: `/runs.html?run=${encodeURIComponent(e.name)}&tab=room&model=${encodeURIComponent(g.policy)}`, title: g.file });
        }
        return out;
    }

    const pointLabel = (ck) => (ck === "final" ? "final model" : typeof ck === "number" ? `checkpoint ${fmt.steps(ck)}` : ck ? String(ck) : NR);
    const runHref = (e) => (e.source === "local" ? `/runs.html?run=${encodeURIComponent(e.name)}` : `/library.html?id=${encodeURIComponent(e.id)}`);

    // the model a row was measured with, linked to the Runs page's games at that point when the file is on this machine
    function modelCell(row) {
        const e = row.e, ck = row.checkpoint, label = pointLabel(ck);
        const art = e.artifacts || {};
        const onDisk = e.source === "local" && (ck === "final" ? art.model : typeof ck === "number" && (art.checkpoints || []).includes(ck));
        if (!onDisk) return el("span", { class: "hint", title: e.source === "local" ? "model file not on disk" : "no model file in this Library entry" }, label);
        const point = ck === "final" ? "final" : `ckpt${ck}`;
        return el("a", { href: `/runs.html?run=${encodeURIComponent(e.name)}&tab=room&model=${point}`,
                         title: ck === "final" ? `runs/${e.name}/model.zip` : `runs/${e.name}/checkpoints/model_${ck}_steps.zip` }, label);
    }

    // a recorded replay of the same run, suite and training point (aggregate rows), or the game itself
    function replayLink(row) {
        if (row.kind === "game") return row.url ? el("a", { class: "btn", href: row.url, title: row.title || "" }, row.origin === "games" ? "Training room" : "Watch") : "—";
        // same suite and training point; a replay without a checkpoint label counts only when its recorded timesteps are the evaluation's
        const r = (row.e.replays || []).find((x) => x.suite === row.suite && (x.checkpoint === row.checkpoint
            || ((x.checkpoint === null || x.checkpoint === undefined) && row.at !== null && x.timesteps === row.at)));
        return r?.url ? el("a", { class: "btn", href: r.url, title: r.title || "" }, "Replay") : el("span", { class: "hint" }, "no replay");
    }

    function lbOptions(sel, items, keep) {
        sel.replaceChildren(...items.map(([v, label]) => el("option", { value: v }, label)));
        if (items.some(([v]) => v === keep)) sel.value = keep;
    }

    function fillBoardFilters() {
        const es = lb.entries, s = lb.state;
        const uniq = (xs) => [...new Set(xs.filter((x) => x !== null && x !== undefined && x !== ""))];
        const objectives = uniq(es.map((e) => e.objective)).sort();
        lbOptions($("lb-objective"), [["", "all"], ...objectives.map((o) => [o, o])], s.objective ?? "");
        const suites = uniq(es.flatMap((e) => {
            const c = lb.compare[entryKey(e)];
            return [...(e.suites || []), ...(c?.suites || []), ...Object.keys(c?.summary?.final_eval || {}),
                    ...(c?.history?.columns || []).map((col) => col.match(/^(.*)_completion_rate$/)?.[1]),
                    ...(e.replays || []).map((r) => r.suite), ...(lb.games[e.name] || []).map((g) => g.suite)];
        })).sort();
        const aggregate = val("lb-view") === "aggregate";
        // an aggregate ranking compares one suite (its episodes and start conditions); individual games may span suites
        const suiteItems = [...(aggregate ? [] : [["", "all"]]), ...suites.map((x) => [x, x])];
        lbOptions($("lb-suite"), suiteItems, s.suite ?? (aggregate ? (suites.includes("sto_fixed") ? "sto_fixed" : suites[0]) : ""));
        if (aggregate && !$("lb-suite").value && suites.length) $("lb-suite").value = suites.includes("sto_fixed") ? "sto_fixed" : suites[0];
        const budgets = uniq(es.map((e) => e.training_budget)).sort((a, b) => a - b);
        lbOptions($("lb-budget"), [["", "all"], ...budgets.map((b) => [String(b), fmt.steps(b)])], s.budget ?? "");
        // the four policy variants are always listed (a variant with no model yet shows an empty table); "hybrid" keeps its earlier meaning: both hybrid variants
        lbOptions($("lb-type"), [["", "all"], ...MODEL_VARIANTS.map((v) => [v.id, v.label]), ["hybrid", "Hybrid PPO (single- and multi-step)"]], s.type ?? "");
        for (const o of $("lb-sort").options) {
            const defined = aggregate ? !!SORTS[o.value].a : !!SORTS[o.value].g;
            o.disabled = !defined;
            o.textContent = SORTS[o.value].label + (defined ? "" : " (aggregate only)");
        }
        if ($("lb-sort").selectedOptions[0]?.disabled) $("lb-sort").value = "score_max";
    }

    function boardRows() {
        const view = val("lb-view"), suite = val("lb-suite"), obj = val("lb-objective"), budget = val("lb-budget"), type = val("lb-type");
        const es = lb.entries.filter((e) => (!obj || e.objective === obj) && (!budget || String(e.training_budget) === budget) &&
            (!type || (type === "hybrid" ? e.classification?.policy === "hybrid" : e.classification?.variant === type)));
        const rows = view === "aggregate"
            ? es.map((e) => aggregateRow(e, lb.compare[entryKey(e)], suite)).filter(Boolean)
            : es.flatMap(gameRows).filter((r) => !suite || r.suite === suite);
        const s = SORTS[val("lb-sort")], get = view === "aggregate" ? s.a : s.g;
        const cmp = (x, y) => {
            const a = get(x), b = get(y);
            if (a === null && b === null) return 0;
            if (a === null) return 1;                                      // not recorded: after every recorded value
            if (b === null) return -1;
            const d = s.dir === "asc" ? a - b : b - a;
            if (d) return d;
            return s.tie ? (num(s.tie(y)) ?? -Infinity) - (num(s.tie(x)) ?? -Infinity) : 0;
        };
        return rows.sort(cmp);
    }

    function renderBoard() {
        if (!lb.loaded) { $("lb-table").replaceChildren(el("tbody", {}, el("tr", {}, el("td", { class: "empty" }, lb.error || "Reading recorded results…")))); return; }
        const s = lb.state;
        Object.assign(s, { view: val("lb-view"), sort: val("lb-sort"), objective: val("lb-objective"), suite: val("lb-suite"), budget: val("lb-budget"), type: val("lb-type") });
        try { localStorage.setItem(LB_STORE, JSON.stringify(s)); } catch { /* private mode */ }
        const aggregate = s.view === "aggregate";
        const rows = boardRows();
        const shown = lb.expanded ? rows : rows.slice(0, LB_TOP);
        const sortLabel = SORTS[s.sort].label;
        $("lb-count").textContent = rows.length ? `${aggregate ? "aggregate evaluations" : "individual games"} · ${shown.length} of ${rows.length}` : "";
        const hashes = new Set(rows.filter((r) => r.kind === "aggregate").map((r) => r.c?.eval_hash || "not recorded"));
        $("lb-note").textContent = aggregate
            ? `Each row summarises one evaluation suite's episodes (${s.suite || "?"}): the final model's evaluation when training finished, otherwise the latest `
              + "evaluation row. Highest score and the pellet maximum are the best game within that evaluation; the highest level and the fastest clear are "
              + "recorded only in final evaluations. Survival ranks fewest lives lost, then the longest games. — = not recorded."
              + (hashes.size > 1 ? ` These rows use ${hashes.size} different evaluation protocols (eval_hash); the Compare page shows like with like.` : "")
            : "Each row is one recorded game (a replay or a Runs-page game recording), not an evaluation summary. Clear times are recorded only in replay files. "
              + "Survival ranks fewest lives lost, then the longest games. — = not recorded.";
        if (!rows.length) {
            $("lb-table").replaceChildren(el("tbody", {}, el("tr", {}, el("td", { class: "empty" }, aggregate
                ? "No recorded evaluation matches these filters." : "No recorded game matches these filters (replays and Runs-page game recordings)."))));
            $("lb-more").hidden = true;
            return;
        }
        // "—" = not recorded in the run's files (the tooltip says so); a recorded 0 is shown as 0
        const v = (x, f) => (x === null || x === undefined ? el("span", { class: "hint", title: NR }, "—") : f(x));
        const sorted = (k) => (s.sort === k ? " lb-sorted" : "");
        // the sorted column gets a ranking bar (longest = best shown) when higher is better
        const sortGet = aggregate ? SORTS[s.sort].a : SORTS[s.sort].g, higher = SORTS[s.sort].dir === "desc";
        const top = Math.max(0, ...shown.map((r) => num(sortGet?.(r)) ?? 0));
        const td = (k, content, title, r) => {
            const x = r && s.sort === k && higher && top > 0 ? num(sortGet(r)) : null;
            return el("td", { class: "num" + sorted(k), title: title || null }, content,
                x === null ? null : el("span", { class: "lb-bar" }, el("i", { style: `width:${(100 * x / top).toFixed(1)}%` })));
        };
        const policyCell = (r) => el("td", { class: "lb-policy" },
            el("a", { class: "mono", href: runHref(r.e), title: r.e.id }, r.e.name || r.e.id),
            el("div", { class: "hint" }, modelClassBadge(r.e.classification), " ", [policyType(r.e).replace(modelClassLabel(r.e.classification), "").replace(/^ · /, ""), r.e.objective || `objective ${NR}`,
                r.e.training_budget ? `${fmt.steps(r.e.training_budget)} budget` : `budget ${NR}`, r.e.source !== "local" ? r.e.source : null].filter(Boolean).join(" · ")));
        const links = (r) => el("td", {}, el("div", { class: "lb-links" }, modelCell(r), replayLink(r)));
        const head = aggregate
            ? [["#", ""], ["Policy", ""], ["Evaluation", ""], ["Avg score", "num" + sorted("score_mean")], ["Best score", "num" + sorted("score_max")],
               ["Pellets mean / max", "num" + sorted("pellets")], ["Max level", "num" + sorted("level")], ["Completion", "num" + sorted("completion")],
               ["Fastest clear (ticks)", "num" + sorted("fastest")], ["Deaths", "num" + sorted("survival")], ["Model · replay", ""]]
            : [["#", ""], ["Policy", ""], ["Game", ""], ["Score", "num" + sorted("score_max")], ["Pellets", "num" + sorted("pellets")],
               ["Levels", "num" + sorted("level")], ["Fastest clear (ticks)", "num" + sorted("fastest")], ["Deaths", "num" + sorted("survival")], ["Steps", "num"], ["Model · replay", ""]];
        const titles = { "Best score": "best single game within the evaluation", "Max level": "most levels cleared in one game (final evaluations only)",
                         "Fastest clear (ticks)": "fastest first-level clear, in 60 Hz game ticks", "Deaths": "lives lost (fewer is better survival)", "Completion": "share of games that cleared the first level",
                         "Pellets mean / max": "first-level pellet fraction", "Levels": "levels cleared in this game" };
        $("lb-table").replaceChildren(
            el("thead", {}, el("tr", {}, head.map(([h, c]) => el("th", { class: c.trim(), title: titles[h] || null }, h)))),
            el("tbody", {}, shown.map((r, i) => aggregate
                ? el("tr", {}, el("td", { class: "num" }, String(i + 1)), policyCell(r),
                    el("td", { class: "lb-eval", title: r.c?.eval_hash ? `eval_hash ${r.c.eval_hash}` : "evaluation protocol not recorded" },
                       el("span", { class: "tag" }, "aggregate"), ` ${r.source === "final" ? "final" : `latest · ${r.e.status}`} · ${r.at === null ? "—" : fmt.steps(r.at)}`,
                       r.episodes !== null ? ` · ${r.episodes} games` : ""),
                    td("score_mean", v(r.score, fmt.int), null, r), td("score_max", v(r.scoreMax, fmt.int), null, r),
                    td("pellets", v(r.pellets, (x) => `${fmt.pct(x)} / ${r.pelletsMax === null ? "—" : fmt.pct(r.pelletsMax, 0)}`), null, r),
                    td("level", v(r.levelsMax, fmt.int), null, r), td("completion", v(r.completion, (x) => fmt.pct(x, 0)), null, r),
                    td("fastest", v(r.fastest, fmt.int), "first-level clear, 60 Hz game ticks", r),
                    td("survival", v(r.deaths, (x) => fmt.num(x, 2)), r.steps !== null ? `mean lives lost; mean ${fmt.int(r.steps)} agent steps` : "mean lives lost", r),
                    links(r))
                : el("tr", {}, el("td", { class: "num" }, String(i + 1)), policyCell(r),
                    el("td", { class: "lb-eval" }, el("span", { class: "tag" }, "single game"),
                       ` ${r.suite || "—"}${r.episode !== null ? ` · ep ${r.episode}` : ""}`),
                    td("score_max", v(r.score, fmt.int), null, r), td("pellets", v(r.pellets, fmt.int), null, r), td("level", v(r.levels, fmt.int), null, r),
                    td("fastest", v(r.fastest, fmt.int), "first-level clear in this game, 60 Hz game ticks", r),
                    td("survival", v(r.deaths, fmt.int), "lives lost in this game", r), el("td", { class: "num" }, v(r.steps, fmt.int)),
                    links(r)))));
        $("lb-more").hidden = rows.length <= LB_TOP;
        $("lb-more").textContent = lb.expanded ? `Show top ${LB_TOP}` : `Show all ${rows.length}`;
        $("lb-table").setAttribute("aria-label", `Policy leaderboard sorted by ${sortLabel}`);
    }

    async function loadBoard() {
        try {
            const lib = await api("library");
            const all = (lib.entries || []).filter((e) => ["local", "reference", "bundled", "imported"].includes(e.source));
            // a bundled example or reference run is skipped when a local run of the same name exists in runs/ (no duplicates)
            const localNames = new Set(all.filter((e) => e.source === "local").map((e) => e.name));
            lb.entries = all.filter((e) => !((e.source === "bundled" && localNames.has(e.original_run || e.provenance?.original_name))
                                             || (e.source === "reference" && localNames.has(e.name))));
        } catch (err) { lb.error = `Library not readable: ${err.message}`; lb.loaded = false; renderBoard(); return; }
        const evaluated = lb.entries.filter((e) => e.artifacts?.evaluation_history || e.artifacts?.training_summary).map(entryKey);
        lb.compare = {};
        const take = (d) => { for (const r of d.runs || []) lb.compare[r.name] = r; };
        if (evaluated.length) {
            try { take(await api(`compare?runs=${encodeURIComponent(evaluated.join(","))}`)); }
            catch {                                                         // one unreadable experiment must not hide the others
                for (const k of evaluated) { try { take(await api(`compare?runs=${encodeURIComponent(k)}`)); } catch { /* left out */ } }
            }
        }
        lb.games = {};
        const standard = lb.entries.filter((e) => e.source === "local" && !e.hybrid);       // hybrid runs have no Runs-page game recordings
        for (let i = 0; i < standard.length; i += 6) {
            await Promise.all(standard.slice(i, i + 6).map((e) => api(`games/${encodeURIComponent(e.name)}`)
                .then((g) => { if (g.files?.length) lb.games[e.name] = g.files; }).catch(() => {})));
        }
        lb.loaded = true;
        lb.error = null;
        fillBoardFilters();
        renderBoard();
    }

    function wireBoard() {
        lbOptions($("lb-type"), [["", "all"], ...MODEL_VARIANTS.map((v) => [v.id, v.label]), ["hybrid", "Hybrid PPO (single- and multi-step)"]], lb.state.type ?? "");   // listed before any data is read
        if (lb.state.view) $("lb-view").value = lb.state.view;
        if (lb.state.sort && SORTS[lb.state.sort]) $("lb-sort").value = lb.state.sort;
        for (const id of ["lb-view", "lb-sort", "lb-objective", "lb-suite", "lb-budget", "lb-type"]) {
            $(id).addEventListener("change", () => {
                if (id === "lb-view") { delete lb.state.suite; lb.expanded = false; fillBoardFilters(); }
                renderBoard();
            });
        }
        $("lb-more").addEventListener("click", () => { lb.expanded = !lb.expanded; renderBoard(); });
        renderBoard();
    }

    async function loadDiscovery() {
        let rows = [];
        try { rows = (await api("discovery/runs?limit=6")).runs.filter((r) => !r.hidden); } catch { /* shown as empty */ }
        $("ov-disc").replaceChildren(rows.length
            ? el("tbody", {}, rows.map((r) => el("tr", {}, el("td", { class: "mono" }, r.run_id), el("td", {}, r.status), el("td", {}, r.capability_kind),
                el("td", {}, r.knowledge || "—"), el("td", {}, r.model || "—"), el("td", { class: "hint" }, r.library || ""), el("td", {}, when(r.updated)))))
            : el("tbody", {}, el("tr", {}, el("td", { class: "empty" }, "No discovery runs yet."))));
    }

    async function refreshState() {
        let st;
        try { st = await api("state"); } catch { window.SFShell?.stateError(); return; }
        window.SFShell?.state(st);
        renderJobs(st);
        const finished = st.train_jobs.filter((j) => j.finished).length;
        if (finished !== refreshState._f) { if (refreshState._f !== undefined) { loadRuns(); loadBoard(); } refreshState._f = finished; }
    }

    async function loadRuns() {
        try { runs = (await api("runs")).runs; } catch { runs = []; }
        renderRuns(); renderWorkspace();
    }

    async function start() {
        wireBoard();
        loadBoard();
        refreshState();
        setInterval(() => { if (!document.hidden) refreshState(); }, 4000);
        await Promise.all([
            loadRuns(),
            api("discovery/libraries").then((r) => { libs = r.libraries; }).catch(() => {}),
            api("health").then((h) => { health = h; }).catch(() => {}),
        ]);
        renderWorkspace();
        loadDiscovery();
    }

    start();
})();
