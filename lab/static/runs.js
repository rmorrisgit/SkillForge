// SkillForge Lab · Runs: one run, in two sub-tabs.
// Games & heatmap: replays of the finished run's final model and checkpoints (8 of each model's 30 sto_fixed evaluation
// games, spread from the best to the worst, recorded by python -m skillforge.run_replays into runs/<name>/replays/ once
// training finishes), re-played move by move in the
// browser's game engine (pacman_core.wasm, from pacman_gym/web, served by the Lab at /), with every death investigated (deaths.mjs)
// and the run's heatmap underneath.
// Training stats: training.js (progress, verdict, learning curves, stuck metrics, PPO health, checkpoints), plus, for
// runs trained with --live, the skills table and training-episode chart from runs/<name>/live.json (skillforge.live).
// The page only reads files the trainer writes, so it cannot slow training.

const POLL_MS = 1000, IDLE_MS = 3000, CURVE_MS = 2000, STALE_S = 5, GAMES_POLL_MS = 2000;
const TILE = 8, MAZE_W = 28 * TILE, MAZE_H = 31 * TILE, MAZE_TOP = 3 * TILE;  // game pixels; the maze starts at row 3
const GHOST_COLORS = ["#ff2b2b", "#ffb8ff", "#2bffff", "#ffb852"];           // Blinky, Pinky, Inky, Clyde
const GHOST_NAMES = ["Blinky", "Pinky", "Inky", "Clyde"];
const DIR_ANGLE = [0, Math.PI / 2, Math.PI, 1.5 * Math.PI];                   // pacman dir: 0 right, 1 down, 2 left, 3 up
const EYES = 4, FRIGHTENED = 3;
const STEPS_PER_S = 15;       // game steps per second of real play (4 frames at 60 frames/s)
const ACTION_NAMES = ["noop", "up", "down", "left", "right"];

let RUN = null;               // selected run name
let RUNS = [];                // /api/runs
let SNAP = null;              // what the boards show: {actions, envs: [...], replays: true}, built from the replays
let LIVE = null;              // latest live.json snapshot of the run (runs trained with --live), for the Training tab
let lastWritten = null;
let boards = [];              // per game: {card, canvas, info, probs}
let zoomIndex = null;
let lastCurve = 0;
let pollTimer = null;

// which games are drawn: null = all, else a Set of 0-based env indices. Kept in the URL (?games=1,4, 1-based)
// and in localStorage, so a reload or a link shows the same games.
const STORE = "skillforge.live.";
let SHOWN = readShown();
const BOARD_GAP = 14;                                   // .boards gap in style.css
const chrome = { full: { w: 22, h: 175 }, compact: { w: 16, h: 52 } };   // card size around the canvas; re-measured
const AUTO_COMPACT_BELOW = 180;                         // Auto cards: compact when a full card's maze would be narrower

function readShown() {
    const raw = new URLSearchParams(location.search).get("games") ?? localStorage.getItem(STORE + "games");
    if (raw === null || raw === "all") return null;
    return new Set(raw.split(",").map((s) => parseInt(s, 10) - 1).filter((i) => Number.isInteger(i) && i >= 0));
}

function isShown(i) { return SHOWN === null || SHOWN.has(i); }

function setShown(next) {
    SHOWN = next;
    const value = SHOWN === null ? "all" : [...SHOWN].sort((a, b) => a - b).map((i) => i + 1).join(",");
    localStorage.setItem(STORE + "games", value);
    updateUrl();
    applyShown();
}

// which sub-tab is open: "games" (the games and the heatmap) or "training" (progress, stats, skills and the learning
// curve). Kept in the URL (?tab=training) and in localStorage. A hidden tab is not drawn; opening it draws it at once.
let TAB = readTab();

function readTab() {
    const t = new URLSearchParams(location.search).get("tab") ?? localStorage.getItem(STORE + "tab");
    return t === "training" ? "training" : "games";
}

function setTab(t) {
    TAB = t;
    localStorage.setItem(STORE + "tab", t);
    updateUrl();
    applyTab();
}

function applyTab() {
    for (const e of document.querySelectorAll("[data-pane]")) e.hidden = e.dataset.pane !== TAB;
    for (const b of document.querySelectorAll(".subtab")) {
        const on = b.dataset.tab === TAB;
        b.classList.toggle("on", on);
        b.setAttribute("aria-selected", String(on));
    }
    Training.setOpen(TAB === "training");
    if (TAB === "games") { Games.refresh(); layout(); if (SNAP) renderBoards(SNAP); }
    else { closeZoom(); Games.pause(); renderLivePanels(); }
}

function updateUrl() {
    const q = new URLSearchParams();
    if (RUN) q.set("run", RUN);
    if (TAB !== "games") q.set("tab", TAB);
    if (GAME_POINT !== "final") q.set("model", GAME_POINT);
    if (SHOWN !== null) q.set("games", [...SHOWN].sort((a, b) => a - b).map((i) => i + 1).join(","));
    history.replaceState(null, "", q.toString() ? `?${q}` : location.pathname);
}

function shownIndices() { return boards.map((_, i) => i).filter(isShown); }

// ---- drawing ---------------------------------------------------------------------------------------------------

function drawMaze(ctx, env) {
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, MAZE_W, MAZE_H);
    const t = env.tiles, wall = (r, c) => r >= 0 && r < 31 && c >= 0 && c < 28 && t[r * 28 + c] === 1;
    ctx.fillStyle = "#0a1450";
    ctx.strokeStyle = "#3d5cff";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let r = 0; r < 31; r++) {
        for (let c = 0; c < 28; c++) {
            const ch = t[r * 28 + c], x = c * TILE, y = r * TILE;
            if (ch === 1) {
                ctx.fillRect(x, y, TILE, TILE);
                if (!wall(r - 1, c)) { ctx.moveTo(x, y + 0.5); ctx.lineTo(x + TILE, y + 0.5); }
                if (!wall(r + 1, c)) { ctx.moveTo(x, y + TILE - 0.5); ctx.lineTo(x + TILE, y + TILE - 0.5); }
                if (!wall(r, c - 1)) { ctx.moveTo(x + 0.5, y); ctx.lineTo(x + 0.5, y + TILE); }
                if (!wall(r, c + 1)) { ctx.moveTo(x + TILE - 0.5, y); ctx.lineTo(x + TILE - 0.5, y + TILE); }
            }
        }
    }
    ctx.stroke();
    for (let r = 0; r < 31; r++) {
        for (let c = 0; c < 28; c++) {
            const ch = t[r * 28 + c], cx = c * TILE + TILE / 2, cy = r * TILE + TILE / 2;
            if (ch === 2) { ctx.fillStyle = "#ffcfae"; ctx.fillRect(cx - 1, cy - 1, 2, 2); }
            else if (ch === 3) { ctx.fillStyle = "#ffcfae"; ctx.beginPath(); ctx.arc(cx, cy, 3.2, 0, 2 * Math.PI); ctx.fill(); }
            else if (ch === 4) { ctx.fillStyle = "#ffb8de"; ctx.fillRect(c * TILE, r * TILE + 3, TILE, 2); }
        }
    }
}

function drawPacman(ctx, p, tick) {
    const x = p[0], y = p[1] - MAZE_TOP, a = DIR_ANGLE[p[2]] ?? 0;
    const mouth = 0.18 + 0.5 * Math.abs(Math.sin(tick / 2));
    ctx.fillStyle = "#ffe600";
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.arc(x, y, 6.5, a + mouth, a + 2 * Math.PI - mouth);
    ctx.closePath();
    ctx.fill();
}

function drawGhost(ctx, g, i) {
    const x = g[0], y = g[1] - MAZE_TOP, state = g[3], frightened = g[4];
    if (state !== EYES) {
        ctx.fillStyle = frightened || state === FRIGHTENED ? "#2a3cff" : GHOST_COLORS[i];
        ctx.beginPath();
        ctx.arc(x, y - 1, 6.5, Math.PI, 0);
        ctx.lineTo(x + 6.5, y + 6);
        for (let k = 0; k < 3; k++) {          // wavy skirt
            const sx = x + 6.5 - (k + 1) * (13 / 3);
            ctx.lineTo(sx + 13 / 6, y + 3.5);
            ctx.lineTo(sx, y + 6);
        }
        ctx.closePath();
        ctx.fill();
    }
    if (frightened || state === FRIGHTENED) {
        ctx.fillStyle = "#ffd0c0";
        ctx.fillRect(x - 3, y - 2, 2, 2); ctx.fillRect(x + 1, y - 2, 2, 2);
        return;
    }
    const dx = [1, 0, -1, 0][g[2]] ?? 0, dy = [0, 1, 0, -1][g[2]] ?? 0;
    for (const ex of [x - 2.6, x + 2.6]) {
        ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(ex, y - 2, 2.2, 0, 2 * Math.PI); ctx.fill();
        ctx.fillStyle = "#1b2bd6"; ctx.beginPath(); ctx.arc(ex + dx, y - 2 + dy, 1.1, 0, 2 * Math.PI); ctx.fill();
    }
}

function drawBoard(canvas, env, scale) {
    const dpr = window.devicePixelRatio || 1, w = Math.round(MAZE_W * scale * dpr), h = Math.round(MAZE_H * scale * dpr);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(scale * dpr, 0, 0, scale * dpr, 0, 0);
    drawMaze(ctx, env);
    env.ghosts.forEach((g, i) => drawGhost(ctx, g, i));
    drawPacman(ctx, env.pacman, env.episode_steps || 0);
}

// ---- per-env panels ----------------------------------------------------------------------------------------------

function lives(n) { return n > 0 ? "●".repeat(Math.min(n, 6)) : "–"; }

// hybrid runs (PPO choosing among the 5 moves and N skills): actions from n_primitive on are skills, named "id@vN".
// The game cards use the replays' own description (telemetry.hybrid, kept in SNAP.hybrid); the Training tab's skills
// table uses the live snapshot's.
function hybridInfo() { return SNAP?.hybrid || LIVE?.hybrid || null; }
function nPrimitive() { return hybridInfo() ? hybridInfo().n_primitive : Infinity; }
function isSkill(a) { return a >= nPrimitive(); }
function clip(text, max) { return text.length > max ? text.slice(0, max - 1) + "…" : text; }
// a skill's readable name from the manifest ("first_neighbour"), else its action name ("skill_001@v1")
function skillLabel(a, actions) { return hybridInfo()?.skill_names?.[a - nPrimitive()] || actions[a] || "?"; }
function skillName(a, actions, max = 16) { return clip(skillLabel(a, actions), max); }
function actionTitle(a, actions) {
    const label = skillLabel(a, actions);
    return isSkill(a) && label !== actions[a] ? `${label} (${actions[a]})` : actions[a] ?? "?";
}

// the chosen action as text: a move ("UP"), or a skill and the move it made ("chase_pellet → UP")
function chosenText(env, actions, max = 16) {
    const name = actions[env.action] ?? "?";
    if (!isSkill(env.action)) return name;
    const move = env.move === null || env.move === undefined ? "" : ` → ${actions[env.move] ?? "?"}`;
    const held = env.option_step ? ` · step ${env.option_step + 1}` : "";   // a multi-step skill still in control
    return `⚙ ${skillName(env.action, actions, max)}${move}${held}`;
}

function probBars(env, actions) {
    if (!env.probs && env.p !== undefined && env.p !== null) {          // playback frame: only the chosen action's
        return el("div", { class: "hint play-prob" },                     // probability is known for every step
            el("b", { title: actionTitle(env.action, actions) }, `${chosenText(env, actions, 22)} ${(100 * env.p).toFixed(0)}%`),
            " chosen", el("br"), `all ${actions.length} probabilities at Max speed`);
    }
    if (!env.probs) return el("div", { class: "hint" }, "no action probabilities yet");
    const bar = (p, a) => {
        const masked = env.mask && !env.mask[a], skill = isSkill(a);
        return el("div", { class: "prob" + (a === env.action ? " chosen" : "") + (masked ? " masked" : "") + (skill ? " skill" : ""),
                           title: `${actionTitle(a, actions)}: ` + (masked ? "masked (not applicable here)" : `${(100 * p).toFixed(1)}%`) },
            el("span", { class: "a" }, skill ? skillName(a, actions, 12) : actions[a]),
            el("span", { class: "track" }, el("span", { class: "fill", style: `width:${(100 * p).toFixed(1)}%` })),
            el("span", { class: "p" }, masked ? "×" : (100 * p).toFixed(0) + "%"));
    };
    const n = Math.min(nPrimitive(), env.probs.length);
    const rows = env.probs.slice(0, n).map((p, a) => bar(p, a));
    if (n < env.probs.length) {
        const skillP = env.probs.slice(n).reduce((x, y) => x + y, 0);
        rows.push(el("div", { class: "prob-group" }, `skills · ${(100 * skillP).toFixed(0)}% together`
                      + (isSkill(env.action) && env.move !== null && env.move !== undefined ? ` · made ${actions[env.move]}` : "")),
                  ...env.probs.slice(n).map((p, k) => bar(p, n + k)));
    }
    return el("div", { class: "probs" + (n < env.probs.length ? " hybrid" : "") }, rows);
}

function envInfo(env, big) {
    const rows = [
        ["Score", fmt.int(env.score)], ["Lives", lives(env.lives)], ["Level", env.level + 1], ["Pellets", fmt.int(env.episode_pellets)],
    ];
    if (big) rows.push(["Step", `${fmt.int(env.episode_steps)} of ${fmt.int(env.steps_total)}`], ["Lives lost", fmt.int(env.deaths)],
                       ["Final score", fmt.int(env.final_score)], ["Levels cleared (game)", fmt.int(env.levels_cleared)],
                       ["Value estimate", fmt.num(env.value, 2)], ["Evaluation game", `${env.episode} of ${env.suite}`]);
    if (big && env.skill_share !== null && env.skill_share !== undefined) rows.push(["Moves made by skills", fmt.pct(env.skill_share, 1)]);
    return el("div", { class: "env-info" + (big ? " big" : "") }, rows.map(([k, v]) => el("div", {}, el("span", {}, k), el("b", {}, v))));
}

// one line for compact cards: score, lives, level, pellets and the chosen action
function miniLine(env, actions) {
    const p = env.probs ? env.probs[env.action] : env.p, skill = isSkill(env.action);
    return [el("span", {}, el("b", {}, fmt.int(env.score)), " pts"), el("span", { title: "lives" }, lives(env.lives)),
            el("span", {}, "L", el("b", {}, env.level + 1)), el("span", {}, el("b", {}, fmt.int(env.episode_pellets)), " pellets"),
            el("span", { class: "act" + (skill ? " skill" : ""),
                         title: (skill ? `skill ${actionTitle(env.action, actions)}` : "chosen action") + " and its probability" },
               `${chosenText(env, actions, 12)}${p === null || p === undefined ? "" : " " + (100 * p).toFixed(0) + "%"}`),
            ...(env.skill_share === null || env.skill_share === undefined ? [] :
                [el("span", { class: "skill-share", title: "share of this game's moves so far that a skill made" }, `⚙ ${fmt.pct(env.skill_share, 0)}`)])];
}

function buildBoards(n) {
    const root = $("boards");
    root.innerHTML = "";
    boards = [];
    for (let i = 0; i < n; i++) {
        const canvas = el("canvas", { class: "maze" });
        const head = el("div", { class: "board-head" });
        const info = el("div", {}), probs = el("div", { class: "probs-box" }), mini = el("div", { class: "mini" });
        const card = el("div", { class: "board", onclick: () => openZoom(i) }, head, canvas, mini, info, probs);
        root.append(card);
        boards.push({ card, canvas, head, info, probs, mini });
    }
    if (SHOWN !== null && SHOWN.size && ![...SHOWN].some((i) => i < n)) SHOWN = null;   // run with fewer games
    buildPicks(n);
    applyShown();
}

// a game's name: its rank by score among the suite's games ("Best of 30", "#5 of 30", "Worst of 30"), or "Game i"
function gameLabel(i, short = false) {
    const e = view(i), r = e?.rank, n = e?.of;
    if (!r || !n) return `Game ${i + 1}`;
    const name = r === 1 ? "Best" : r === n ? "Worst" : `#${r}`;
    return short ? name : `${name} of ${n}`;
}

function buildPicks(n) {
    $("game-picks").replaceChildren(...Array.from({ length: n }, (_, i) =>
        el("button", { class: "small chip-btn", type: "button", "data-index": i, title: "Show or hide this game",
                       onclick: () => togglePick(i) }, gameLabel(i, true))));
}

function togglePick(i) {
    const next = new Set(SHOWN === null ? boards.map((_, k) => k) : SHOWN);
    next.has(i) ? next.delete(i) : next.add(i);
    setShown(next.size === boards.length ? null : next);
}

// show/hide cards and chips for the current selection, then re-fit
function applyShown() {
    boards.forEach((b, i) => { b.card.hidden = !isShown(i); });
    for (const chip of $("game-picks").children) chip.classList.toggle("on", isShown(Number(chip.dataset.index)));
    const none = boards.length > 0 && shownIndices().length === 0;
    $("boards-empty").hidden = !none;
    if (zoomIndex !== null && !isShown(zoomIndex)) closeZoom();
    layout();
    if (SNAP) renderBoards(SNAP);                      // hidden cards are not drawn, so newly shown ones need a frame
}

function renderBoards(snap) {
    if (boards.length !== snap.envs.length) buildBoards(snap.envs.length);
    snap.envs.forEach((_, i) => { if (isShown(i)) renderBoard(i); });
    if ($("fit").checked) layout();                    // re-measure with real content (cheap when nothing changed)
    if (zoomIndex !== null) renderZoom();
}

function renderBoard(i) {
    const b = boards[i], env = view(i);
    if (!b || !env) return;
    drawBoard(b.canvas, env, Math.max(1, b.canvas.clientWidth / MAZE_W));   // sharp at any card size
    b.card.classList.toggle("ended", !!env.ended);
    b.head.replaceChildren(el("b", { title: env.rank ? `rank ${env.rank} of the ${env.of} evaluation games by score (1 = best)` : "" }, gameLabel(i)),
        env.ended ? el("span", { class: "over", title: `final score ${fmt.int(env.final_score)} after ${fmt.int(env.steps_total)} steps` }, "game over")
                  : el("span", { title: "step of this game" }, el("span", { class: "long" }, "step "), fmt.int(env.episode_steps)),
        el("span", { class: "value", title: "value estimate" }, env.ended || env.value === null || env.value === undefined ? "" : `V ${fmt.num(env.value, 2)}`));
    b.mini.replaceChildren(...miniLine(env, SNAP.actions));
    b.info.replaceChildren(envInfo(env, false));
    b.probs.replaceChildren(probBars(env, SNAP.actions));
}

// ---- deaths: the Games tab's death investigation ---------------------------------------------------------------------
// Every life lost in the loaded games (deaths.mjs reads each game's frames: who caught Pac-Man, from where, what it did
// in the seconds before), listed with the 10 seconds before it replayed in its own copy of the game engine.

const Deaths = (function () {
    let D = null;                 // deaths.mjs
    let list = [];                // [{game, replay, d}] for every death, in game order
    let filter = null;            // a cause, or null for all
    let sel = -1;                 // index into list
    let wCreate = null;           // replay.mjs createPlayer
    let player = null, clipGame = null, playing = false, pos = 0, budget = 0, lastTick = 0, token = 0;

    const shown = () => list.map((x, i) => i).filter((i) => !filter || list[i].d.cause === filter);
    const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

    function clear() {
        token++; list = []; sel = -1; filter = null; playing = false; player = null;
        $("deaths-panel").hidden = true;
    }

    // loaded: [{replay}] of the games on the boards; w: the engine loader ({loadPacman, createPlayer, bytes})
    async function load(loaded, w) {
        const mine = ++token;
        try {
            D = D || await import("/deaths.mjs");
            clipGame = clipGame || await w.loadPacman(w.bytes);
            const out = [];
            for (let i = 0; i < loaded.length; i++) {
                if (mine !== token) return;
                const replay = loaded[i].replay;
                const deaths = D.analyseDeaths(D.recordFrames(w.createPlayer(clipGame, replay)), replay);
                for (const d of deaths) out.push({ game: i, replay, d });
                await new Promise((r) => setTimeout(r, 0));          // keep the page responsive between games
            }
            if (mine !== token) return;
            list = out; filter = null;
            render();
            select(list.length ? 0 : -1, false);
        } catch (e) {
            $("deaths-panel").hidden = false;
            $("deaths-note").textContent = `cannot analyse the deaths: ${e.message}`;
        }
    }

    function render() {
        $("deaths-panel").hidden = false;
        const games = new Set(list.map((x) => x.game)).size;
        $("deaths-note").textContent = list.length ? `${list.length} lives lost in ${games} of ${SNAP?.envs.length ?? games} games`
                                                   : "no lives lost in these games";
        $("death-causes").replaceChildren(...(list.length ? [
            el("button", { type: "button", class: "small chip-btn" + (filter ? "" : " on"), onclick: () => setFilter(null) }, `All ${list.length}`),
            ...D.causeCounts(list.map((x) => x.d)).map(([c, n]) => el("button", {
                type: "button", class: "small chip-btn" + (filter === c ? " on" : ""), onclick: () => setFilter(c),
                title: `Show only: ${D.CAUSES[c]}` }, `${D.CAUSES[c]} ${n}`))] : []));
        document.querySelector("#deaths-panel .death-view").hidden = !list.length;
        renderTable();
    }

    function renderTable() {
        $("deaths-table").replaceChildren(
            el("thead", {}, el("tr", {}, ["Game", "Life", "At", "What went wrong"].map((h) => el("th", {}, h)))),
            el("tbody", {}, shown().map((i) => {
                const { game, d } = list[i];
                return el("tr", { class: i === sel ? "on" : "", onclick: () => select(i, true) },
                    el("td", {}, gameLabel(game, true)), el("td", {}, `${d.index + 1} of ${d.of}`),
                    el("td", {}, clock(d.seconds)),
                    el("td", {}, el("i", { class: "swatch", style: `background:${GHOST_COLORS[d.ghost]}` }), d.headline));
            })));
    }

    function setFilter(c) {
        filter = c;
        render();
        const s = shown();
        if (!s.includes(sel)) select(s.length ? s[0] : -1, false);
    }

    function select(i, play) {
        sel = i;
        renderTable();
        if (i < 0) { playing = false; return; }
        const { game, replay, d } = list[i];
        const s = shown(), k = s.indexOf(i);
        $("death-which").textContent = `${k + 1} of ${s.length}`;
        $("death-headline").textContent = d.headline;
        $("death-notes").replaceChildren(
            el("li", { class: "hint" }, `${gameLabel(game)} · life ${d.index + 1} of ${d.of} · ${clock(d.seconds)} into the game · score ${fmt.int(d.score)}`),
            ...d.notes.map((n) => el("li", {}, n)));
        player = wCreate(clipGame, replay);
        $("death-timeline").max = String(d.last_alive - d.start);
        seek(play ? 0 : d.last_alive - d.start);
        setPlaying(play);
    }

    function current() { return sel >= 0 ? list[sel].d : null; }

    function seek(t) {
        const d = current();
        if (!d || !player) return;
        pos = Math.max(0, Math.min(d.last_alive - d.start, t));
        player.seek(d.start + pos);
        draw();
    }

    function draw() {
        const d = current();
        if (!d || !player) return;
        const o = player.obs, canvas = $("death-canvas");
        const scale = Math.max(1, Math.min(2, (canvas.parentElement.clientWidth || MAZE_W * 1.5) / MAZE_W));
        const env = { tiles: o.tiles, pacman: [o.pacman.x, o.pacman.y, o.pacman.dir],
                      ghosts: o.ghosts.map((x) => [x.x, x.y, x.dir, x.state, x.frightened]), episode_steps: player.k };
        drawBoard(canvas, env, scale);
        canvas.style.width = `${MAZE_W * scale}px`;
        // ring the ghost that catches Pac-Man; at the end, mark where it happened
        const ctx = canvas.getContext("2d"), g = env.ghosts[d.ghost], end = pos >= d.last_alive - d.start;
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = GHOST_COLORS[d.ghost];
        ctx.beginPath(); ctx.arc(g[0], g[1] - MAZE_TOP, 10, 0, 2 * Math.PI); ctx.stroke();
        if (end) {
            ctx.strokeStyle = "#ff4d4d"; ctx.lineWidth = 2;
            ctx.beginPath(); ctx.arc(env.pacman[0], env.pacman[1] - MAZE_TOP, 13, 0, 2 * Math.PI); ctx.stroke();
        }
        $("death-timeline").value = String(pos);
        const left = (d.last_alive - d.start - pos) / STEPS_PER_S;
        $("death-time").textContent = end ? "caught" : `${left.toFixed(1)} s before`;
    }

    function setPlaying(on) {
        const d = current();
        playing = !!on && !!d && pos < d.last_alive - d.start;
        $("death-play").textContent = playing ? "❚❚ Pause" : d && pos >= d.last_alive - d.start ? "▶ Replay" : "▶ Play";
        lastTick = performance.now(); budget = 0;
    }

    function tick(now) {
        const dt = Math.min(now - lastTick, 250);
        lastTick = now;
        const d = current();
        if (playing && d && TAB === "games" && !$("deaths-panel").hidden) {
            budget += dt / 1000 * (Number($("death-speed").value) || 1) * STEPS_PER_S;
            const n = Math.floor(budget);
            if (n > 0) {
                budget -= n;
                const end = d.last_alive - d.start;
                pos = Math.min(end, pos + n);
                while (player.k < d.start + pos) player.step();
                draw();
                if (pos >= end) setPlaying(false);
            }
        }
        requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);

    function move(dir) {
        const s = shown();
        if (!s.length) return;
        const k = s.indexOf(sel);
        select(s[(k + dir + s.length) % s.length], true);
    }

    $("death-play").addEventListener("click", () => {
        const d = current();
        if (!d) return;
        if (pos >= d.last_alive - d.start) seek(0);
        setPlaying(!playing);
    });
    $("death-timeline").addEventListener("input", () => { seek(Number($("death-timeline").value)); setPlaying(false); });
    $("death-prev").addEventListener("click", () => move(-1));
    $("death-next").addEventListener("click", () => move(1));
    window.addEventListener("resize", () => draw());

    return {
        clear,
        load(loaded, w) { wCreate = w.createPlayer; return load(loaded, w); },
        pause() { setPlaying(false); },
    };
})();

// ---- replays: the Games tab ------------------------------------------------------------------------------------------
// The finished run's game replays (GET /api/games/<run>) are loaded, each into its own instance of the game engine
// (pacman_core.wasm, the same module the replay viewer uses), and played back together, move by move, at the chosen
// speed. All games share one timeline: step k of every game (a game that has ended stays on its last frame).
// The replay's recorded action probabilities and value estimate are shown for each move.

function speed() { return Number($("speed").value) || 1; }

function view(i) { return SNAP?.envs[i] || null; }

// which training point's model plays the games: "final" or "ckpt<N>" (kept in the URL as ?model=ckpt500000)
let GAME_POINT = new URLSearchParams(location.search).get("model") || "final";

const Games = (function () {
    let wasm = null;                  // {loadPacman, createPlayer, bytes}, loaded once
    let state = null;                 // /api/games/<run>
    let games = [];                   // per game: {replay, player, file}
    let loadedFor = null;             // run whose replays are loaded
    let playing = false, pos = 0, maxSteps = 0, budget = 0, lastTick = performance.now();
    let pollTimer = null, loading = false, shownHeatmap = null;

    async function engine() {
        if (wasm) return wasm;
        const [{ loadPacman }, { createPlayer }] = await Promise.all([import("/pacman_wasm.js"), import("/replay.mjs")]);
        const res = await fetch("/pacman_core.wasm");
        if (!res.ok) throw new Error(`pacman_core.wasm: HTTP ${res.status}`);
        wasm = { loadPacman, createPlayer, bytes: await res.arrayBuffer() };
        return wasm;
    }

    function status(content) {
        const box = $("games-status");
        box.hidden = !content;
        if (content) box.replaceChildren(...[].concat(content));
    }

    function showControls(on) {
        $("player-controls").hidden = !on;
        for (const e of document.querySelectorAll('.game-controls[data-pane="games"]:not(.player-controls):not(.point-row)')) e.hidden = !on;
    }

    function clearBoards() {
        games = []; loadedFor = null; SNAP = null; playing = false; pos = 0; maxSteps = 0;
        closeZoom();
        $("boards").innerHTML = ""; boards = [];
        Deaths.clear();
        $("boards-empty").hidden = true;
        showControls(false);
    }

    const active = (job) => !!job && (job.status === "queued" || job.status === "running");
    const busy = (p) => active(p.job) || active(p.heatmap_job);     // its replays or its heatmap are being made

    // "500k steps" or "1M steps · final model"
    function pointLabel(p) { return `${fmt.steps(p.steps)} steps${p.policy === "final" ? " · final model" : ""}`; }

    // the training-point picker: every checkpoint and the final model, with whether its replays exist
    function renderPoints() {
        const pts = state?.points || [];
        $("point-row").hidden = pts.length < 2 || !!state.unsupported;
        $("games-point").replaceChildren(...pts.map((p) => el("option", { value: p.policy },
            pointLabel(p) + (busy(p) ? " · recording…" : !p.recorded ? " · not recorded" : !p.heatmap ? " · no heatmap" : ""))));
        $("games-point").value = GAME_POINT;
        const missing = pts.filter((p) => (!p.recorded || !p.heatmap) && !busy(p));
        $("point-all").hidden = !missing.length || state.unsupported;
        $("point-all").textContent = `Record the ${missing.length} missing`;
        const p = pts.find((x) => x.policy === GAME_POINT), total = pts[pts.length - 1]?.steps;
        $("point-note").textContent = !p ? "" : p.policy === "final" ? "the model at the end of training"
            : `the model as it was ${total ? `${Math.round(100 * p.steps / total)}% of the way through training` : "during training"}`
              + " (saved checkpoint)";
    }

    // what the page shows for a training point without replays (still training, not recorded yet, recording, failed)
    function explain(p) {
        const s = state, job = p?.job, run = s.run;
        const make = (label) => el("button", { type: "button", onclick: () => makeReplays(p.policy) }, label);
        const which = p ? (p.policy === "final" ? "the final model" : `the ${fmt.steps(p.steps)}-step checkpoint`) : "the final model";
        if (active(job)) {
            return [el("h2", {}, `Recording the replays of ${which}…`),
                    el("div", { class: "hint" }, `Playing ${which} through the ${s.suite} evaluation (about a minute) and keeping ${s.games} games, `
                        + "from the best to the worst. "
                        + (job.status === "queued" ? "Waiting for the replays before it to finish. " : "")
                        + "They appear here as soon as they are written."),
                    el("pre", { class: "log-tail" }, (job.log_tail || []).join("\n"))];
        }
        if (s.unsupported && s.status !== "running") {
            return [el("h2", {}, "No replays for this run"),
                    el("div", {}, `Replays cannot be recorded here: ${s.unsupported}. `,
                       el("a", { href: "#", onclick: (e) => { e.preventDefault(); setTab("training"); } }, "Training stats"),
                       " still shows how the run went.")];
        }
        if (s.status === "running" || !p) {
            const lab = s.status === "running" ? " This run was started from the Lab, so they are recorded automatically." : "";
            return [el("h2", {}, s.status === "running" ? "Training is still running" : "No model to play yet"),
                    el("div", {}, `The ${s.games} replays are recorded from the final model and every checkpoint once training finishes.`
                       + `${s.status === "running" ? lab : ""} `,
                       "Meanwhile, ", el("a", { href: "#", onclick: (e) => { e.preventDefault(); setTab("training"); } }, "Training stats"),
                       " shows how the run is going.")];
        }
        const failed = job && job.status === "failed";
        const flag = p.checkpoint === null ? "" : ` --checkpoint ${p.checkpoint}`;
        return [el("h2", {}, failed ? `Recording the replays of ${which} failed` : `No replays of ${which} yet`),
                el("div", { class: "hint" }, `The Games tab shows ${s.games} of the ${s.suite} evaluation games, spread from the best to the worst by `
                    + `score, played by ${which}. Recording plays that evaluation once (about a minute) and writes the files to `
                    + `runs/${run}/replays/.`),
                failed ? el("pre", { class: "log-tail" }, (job.log_tail || []).join("\n")) : null,
                el("div", { class: "games-actions" }, make(failed ? "Try again" : `Record ${s.games} replays`),
                   el("code", { class: "hint" }, `python -m skillforge.run_replays runs\\${run}${flag}`))].filter(Boolean);
    }

    async function makeReplays(policy) {
        try { state = await api("games", { run: RUN, policy }); }
        catch (e) { toast(e.message); return; }
        refresh();
    }

    // one training point's replays of the default suite, in game order
    function pointFiles(policy) {
        return state.files.filter((f) => f.policy === policy && f.suite === state.suite && f.pick === state.pick)
            .sort((a, b) => (a.rank ?? a.episode) - (b.rank ?? b.episode));           // best game first
    }

    const keyOf = (run, policy) => `${run}|${policy}`;

    async function load(run, files, key) {
        loading = true;
        status([el("h2", {}, "Loading the replays…")]);
        try {
            const w = await engine();
            const out = [];
            for (const f of files) {
                const replay = await api(`games/${encodeURIComponent(run)}/${encodeURIComponent(f.file)}`);
                const game = await w.loadPacman(w.bytes);
                out.push({ file: f.file, replay, player: w.createPlayer(game, replay).reset(), skillPrefix: skillPrefix(replay) });
            }
            if (key !== keyOf(RUN, GAME_POINT)) return;      // the run or training point changed while loading
            games = out; loadedFor = key; pos = 0;
            maxSteps = Math.max(...games.map((g) => g.player.n));
            $("timeline").max = String(maxSteps);
            status(null);
            showControls(true);
            const hy = games.map((g) => g.replay.telemetry?.hybrid).find(Boolean);       // hybrid run: moves + skills
            SNAP = { replays: true, actions: hy?.action_map || ACTION_NAMES, hybrid: hy ? hybridOf(hy) : null,
                     envs: games.map((g, i) => frame(g, i)) };
            renderBoards(SNAP);
            setPlaying(true);
            Deaths.load(games, w);                           // after the boards: it plays each game through once
        } catch (e) {
            if (key === keyOf(RUN, GAME_POINT)) status([el("h2", {}, "Cannot play the replays"), el("div", { class: "hint" }, e.message)]);
        } finally {
            loading = false;
            if (key !== keyOf(RUN, GAME_POINT) && TAB === "games") refresh();   // another point was picked meanwhile
        }
    }

    // a hybrid replay's telemetry.hybrid in the shape the card helpers read (as the live snapshot's hybrid info)
    function hybridOf(hy) {
        return { n_primitive: hy.n_primitive, multi: hy.steps_per_selection === "variable",
                 skill_names: hy.skills.map((s) => s.name || `${s.skill_id}@v${s.version}`) };
    }

    // hybrid replays: prefix[k] = how many of the first k moves a skill made (decisions from n_primitive on)
    function skillPrefix(replay) {
        const dec = replay.telemetry?.decisions, n = replay.telemetry?.hybrid?.n_primitive;
        if (!dec || n === undefined) return null;
        const out = [0];
        for (const d of dec) out.push(out[out.length - 1] + (d >= n ? 1 : 0));
        return out;
    }

    // a board's view of game g at its current step, in the shape the board drawing expects
    function frame(g, i) {
        const p = g.player, o = p.obs, r = g.replay, k = p.k, t = r.telemetry || {};
        const at = Math.min(k, p.n - 1);                    // telemetry of the move about to be made (the last one at the end)
        return {
            index: i, tiles: o.tiles, pacman: [o.pacman.x, o.pacman.y, o.pacman.dir],
            ghosts: o.ghosts.map((x) => [x.x, x.y, x.dir, x.state, x.frightened]),
            score: o.score, lives: o.lives, level: o.level, episode_pellets: o.dotsEaten, episode_steps: k, steps_total: p.n,
            deaths: p.deaths(), final_score: r.outcome?.score, levels_cleared: r.outcome?.levels_cleared,
            episode: (r.source?.episode ?? i) + 1, suite: r.source?.suite ?? "", rank: r.source?.rank, of: r.source?.of,
            // the decision made from the board shown: its move, with the probabilities and value it was chosen from. In a hybrid
            // run the decision can be a skill (telemetry.decisions) and `actions` holds the move it made.
            action: t.decisions ? t.decisions[at] : r.actions[at], move: r.actions[at],
            option_step: t.option_step?.[at] ?? null,
            skill_share: g.skillPrefix && k > 0 ? g.skillPrefix[Math.min(k, g.skillPrefix.length - 1)] / Math.min(k, g.skillPrefix.length - 1) : null,
            probs: t.action_probs?.[at] ?? null, value: t.value?.[at] ?? null, mask: null, ended: k >= p.n,
        };
    }

    function seek(k) {
        pos = Math.max(0, Math.min(maxSteps, k));
        for (const g of games) g.player.seek(Math.min(pos, g.player.n));
        redraw();
        setPlaying(playing);                                 // stops at the end; the button reads Play / Play again
    }

    function redraw() {
        if (!SNAP) return;
        SNAP.envs = games.map((g, i) => frame(g, i));
        for (const i of shownIndices()) renderBoard(i);
        if (zoomIndex !== null) renderZoom();
        $("timeline").value = String(pos);
        const left = games.filter((g) => g.player.k < g.player.n).length;
        const p = state?.points?.find((x) => x.policy === GAME_POINT);
        $("play-note").textContent = (p && state.points.length > 1 ? `${pointLabel(p)} · ` : "")
            + `step ${fmt.int(pos)} of ${fmt.int(maxSteps)} · ${fmt.dur(pos / STEPS_PER_S)} of play`
            + (left ? ` · ${left} of ${games.length} games still playing` : " · every game has ended");
    }

    function setPlaying(on) {
        playing = on && pos < maxSteps;
        $("play").textContent = playing ? "❚❚ Pause" : pos >= maxSteps && maxSteps ? "▶ Play again" : "▶ Play";
        lastTick = performance.now(); budget = 0;
    }

    function tick(now) {
        const dt = Math.min(now - lastTick, 250);           // a background tab pauses animation: do not jump ahead
        lastTick = now;
        if (playing && TAB === "games" && games.length) {
            budget += dt / 1000 * speed() * STEPS_PER_S;
            const n = Math.floor(budget);
            if (n > 0) {
                budget -= n;
                pos = Math.min(maxSteps, pos + n);
                for (const g of games) { while (g.player.k < Math.min(pos, g.player.n)) g.player.step(); }
                redraw();
                if (pos >= maxSteps) setPlaying(false);
            }
        }
        requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);

    async function refresh() {
        clearTimeout(pollTimer);
        const run = RUN;
        if (!run || TAB !== "games") return;
        try { state = await api(`games/${encodeURIComponent(run)}`); }
        catch (e) { if (run === RUN) { clearBoards(); status([el("h2", {}, "Cannot load the replays"), el("div", { class: "hint" }, e.message)]); } return; }
        if (run !== RUN) return;
        const pts = state.points || [];
        // the chosen point, or the final model (or the latest checkpoint of a run that did not finish)
        if (!pts.some((p) => p.policy === GAME_POINT)) {
            const fallback = (pts.find((p) => p.policy === "final") || pts[pts.length - 1])?.policy || "final";
            if (fallback !== GAME_POINT) { GAME_POINT = fallback; updateUrl(); }
        }
        renderPoints();
        const point = pts.find((p) => p.policy === GAME_POINT), key = keyOf(run, GAME_POINT);
        // keep polling while any replays are being recorded (the picker shows their progress) or the run trains
        if (pts.some(busy) || state.status === "running") pollTimer = setTimeout(refresh, GAMES_POLL_MS);
        // the heatmap under the games: this model's (heat.refresh picks up a heatmap that was just made)
        heat.setRun(run, point ? (point.checkpoint ?? "final") : null);
        // a heatmap's file name (final__sto_fixed__30ep.json) is the same in every run, so the key includes the run
        const heatKey = point?.heatmap ? `${run}/${point.heatmap}` : null;
        if (heatKey && heatKey !== shownHeatmap) { shownHeatmap = heatKey; heat.refresh(); }
        const files = point ? pointFiles(point.policy) : [];
        if (files.length) {
            if (loadedFor !== key && !loading) { clearBoards(); load(run, files, key); }
            else if (loadedFor === key) status(null);
            return;
        }
        clearBoards();
        status(explain(point));
    }

    // switch to another training point (from the picker, or from the Training tab's checkpoint table)
    function show(policy) {
        GAME_POINT = policy;
        updateUrl();
        if (TAB !== "games") setTab("games");               // applyTab refreshes
        else refresh();
    }

    $("games-point").addEventListener("change", () => show($("games-point").value));
    $("point-all").addEventListener("click", () => makeReplays("all"));

    $("play").addEventListener("click", () => { if (pos >= maxSteps) seek(0); setPlaying(!playing); });
    $("restart").addEventListener("click", () => { seek(0); setPlaying(true); });
    $("timeline").addEventListener("input", () => { seek(Number($("timeline").value)); });
    document.addEventListener("keydown", (e) => {
        if (e.key !== " " || TAB !== "games" || !games.length || /^(INPUT|SELECT|TEXTAREA|BUTTON)$/.test(e.target.tagName)) return;
        e.preventDefault();
        if (pos >= maxSteps) seek(0);
        setPlaying(!playing);
    });

    let resets = 0;
    return {
        refresh, show,
        points: () => state?.points || null,
        pause() { setPlaying(false); clearTimeout(pollTimer); Deaths.pause(); },
        // the selected run changed: back to its final model (the first time, keep the point from the URL)
        reset() {
            clearTimeout(pollTimer); clearBoards(); status(null); state = null; $("point-row").hidden = true;
            if (resets++) GAME_POINT = "final";
        },
    };
})();

// ---- fit to window -------------------------------------------------------------------------------------------------
// Picks the number of columns that gives the largest maze while every shown card fits in the space below the
// summary. If the summary leaves too little room (short windows), the cards fill the window below the header
// instead, and one scroll brings them all into view.

function bestFit(n, width, height, c) {
    let best = { cols: 1, w: 0 };
    for (let cols = 1; cols <= n; cols++) {
        const rows = Math.ceil(n / cols);
        const byWidth = (width - BOARD_GAP * (cols - 1)) / cols - c.w;
        const byHeight = ((height - BOARD_GAP * (rows - 1)) / rows - c.h) * MAZE_W / MAZE_H;
        const w = Math.floor(Math.min(byWidth, byHeight));
        if (w > best.w) best = { cols, w };
    }
    return best;
}

function measureChrome(mode) {
    const b = boards.find((x) => !x.card.hidden);
    if (!b || !b.canvas.offsetWidth) return false;
    const m = { w: b.card.offsetWidth - b.canvas.offsetWidth, h: b.card.offsetHeight - b.canvas.offsetHeight };
    const changed = Math.abs(m.w - chrome[mode].w) > 2 || Math.abs(m.h - chrome[mode].h) > 2;
    chrome[mode] = m;
    return changed;
}

let layoutPass = 0;
function layout() {
    const root = $("boards"), n = shownIndices().length, want = $("details").value;
    if (!$("fit").checked || n === 0) {
        root.classList.remove("fit");
        root.classList.toggle("compact", want === "compact");
        root.style.gridTemplateColumns = "";
        return;
    }
    // the window height the page itself has: the sidebar (fixed, on the left) takes none of it, the status bar does
    const top_ = document.querySelector("header.top");
    const statusBar = document.getElementById("statusbar")?.offsetHeight || 0;
    const header = (getComputedStyle(top_).position === "fixed" ? 0 : top_.offsetHeight) + statusBar;
    const top = root.getBoundingClientRect().top + window.scrollY;        // position with the page scrolled to the top
    let height = window.innerHeight - top - 12 - statusBar;
    if (height < 0.6 * (window.innerHeight - header)) height = window.innerHeight - header - 28;
    const width = root.clientWidth;
    let mode = want === "compact" ? "compact" : "full";
    let fit = bestFit(n, width, height, chrome[mode]);
    if (want === "auto" && fit.w < AUTO_COMPACT_BELOW) { mode = "compact"; fit = bestFit(n, width, height, chrome.compact); }
    fit.w = Math.max(fit.w, 90);
    root.classList.add("fit");
    root.classList.toggle("compact", mode === "compact");
    root.style.gridTemplateColumns = `repeat(${fit.cols}, ${fit.w + chrome[mode].w}px)`;
    // the card's real size around the canvas depends on fonts and content: measure it and fit again if it was off
    if (measureChrome(mode) && layoutPass < 2) { layoutPass++; layout(); layoutPass--; }
}

let resizeTimer = null;
window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { layout(); if (SNAP) renderBoards(SNAP); }, 80);
});

// ---- zoom --------------------------------------------------------------------------------------------------------

function openZoom(i) { zoomIndex = i; $("zoom").style.display = ""; renderZoom(); }
// next/previous shown game (arrows and buttons skip hidden games)
function stepZoom(dir) {
    const shown = shownIndices();
    if (!shown.length) return;
    const k = shown.indexOf(zoomIndex);
    openZoom(shown[(k + dir + shown.length) % shown.length]);
}
function closeZoom() { zoomIndex = null; $("zoom").style.display = "none"; $("zoom").innerHTML = ""; }

function renderZoom() {
    if (!SNAP || zoomIndex === null) return;
    const env = view(zoomIndex), z = $("zoom");
    let canvas = z.querySelector("canvas");
    if (!canvas || z.dataset.index !== String(zoomIndex)) {
        z.innerHTML = "";
        z.dataset.index = String(zoomIndex);
        canvas = el("canvas", { class: "maze" });
        const body = el("div", { class: "zoom-body", onclick: (e) => e.stopPropagation() },
            el("div", { class: "zoom-head" },
                el("button", { class: "small", type: "button", onclick: () => stepZoom(-1) }, "◀"),
                el("b", { id: "zoom-title" }),
                el("button", { class: "small", type: "button", onclick: () => stepZoom(1) }, "▶"),
                el("span", { class: "spacer", style: "flex:1" }),
                el("button", { class: "small", type: "button", onclick: closeZoom }, "Close")),
            el("div", { class: "zoom-grid" }, canvas, el("div", { id: "zoom-side" })));
        z.append(body);
        z.onclick = closeZoom;
    }
    $("zoom-title").textContent = `${gameLabel(zoomIndex)} · step ${env.episode_steps} of ${env.steps_total}${env.ended ? " · game over" : ""}`;
    const scale = Math.max(1.5, Math.min(3, (window.innerHeight - 140) / MAZE_H));
    drawBoard(canvas, env, scale);
    canvas.style.width = `${MAZE_W * scale}px`;
    const ghosts = el("table", { class: "data compact" }, el("tbody", {}, env.ghosts.map((g, i) => el("tr", {},
        el("td", {}, el("i", { class: "swatch", style: `background:${GHOST_COLORS[i]}` }), GHOST_NAMES[i]),
        el("td", {}, ["none", "chase", "scatter", "frightened", "eyes", "in house", "leaving house", "entering house"][g[3]] ?? g[3])))));
    $("zoom-side").replaceChildren(envInfo(env, true), el("h3", {}, "Action probabilities"), probBars(env, SNAP.actions),
                                   el("h3", {}, "Ghosts"), ghosts);
}

document.addEventListener("keydown", (e) => {
    if (zoomIndex === null || !SNAP) return;
    if (e.key === "Escape") closeZoom();
    if (e.key === "ArrowRight") stepZoom(1);
    if (e.key === "ArrowLeft") stepZoom(-1);
});

// ---- summary and learning curve ------------------------------------------------------------------------------------

function stat(k, v) { return el("div", { class: "stat" }, el("div", { class: "k" }, k), el("div", { class: "v" }, v)); }

function mean(xs) { return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null; }

function renderSummary(data) {
    const s = data.snapshot, eps = s.recent_episodes || [];
    const total = s.total_timesteps, frac = total ? Math.min(1, s.timesteps / total) : 0;
    $("bar").style.width = `${(100 * frac).toFixed(1)}%`;
    const last20 = eps.slice(-20);
    const sum = (k) => s.envs.reduce((a, e) => a + (e[k] || 0), 0);
    const eta = s.fps && total && !s.finished ? (total - s.timesteps) / s.fps : null;
    $("stats").replaceChildren(
        stat("Timesteps", `${fmt.int(s.timesteps)}${total ? " / " + fmt.steps(total) : ""}`),
        stat("Steps / s", fmt.int(s.fps)),
        stat("Elapsed", fmt.dur(s.elapsed)),
        stat("ETA", eta === null ? "—" : fmt.dur(eta)),
        stat("Episodes finished", fmt.int(sum("episodes_done"))),
        stat("Mean score, last 20", fmt.int(mean(last20.map((e) => e[1])))),
        stat("Levels cleared", fmt.int(sum("levels_cleared"))),
        stat("Deaths", fmt.int(sum("deaths"))));
    let badge;
    if (s.finished) badge = el("span", { class: "badge finished" }, "finished");
    else if (data.status === "running" && data.age !== null && data.age < STALE_S) badge = el("span", { class: "badge running" }, "live");
    else if (data.status === "running") badge = el("span", { class: "badge stopped" }, `no update for ${fmt.dur(data.age)}`);
    else badge = el("span", { class: "badge stopped" }, "stopped");
    $("run-badge").replaceChildren(badge);
}

// hybrid runs: how often PPO picks each move and skill, recently (last few thousand steps of all games) and in total
function renderSkills(s) {
    const h = s.hybrid, panel = $("skills-panel");
    panel.hidden = !h;
    if (!h) return;
    const n = h.n_primitive, names = s.actions, rec = h.recent, tot = h.total;
    const pct = (a, b) => (b ? `${(100 * a / b).toFixed(1)}%` : "—");
    const sumFrom = (xs) => xs.slice(n).reduce((a, b) => a + b, 0);
    const never = names.slice(n).filter((_, k) => !tot.chosen[n + k]);
    $("skills-note").textContent = `${fmt.int(rec.decisions)} recent decisions · ${fmt.int(tot.decisions)} since the start`
        + (h.manifest_hash ? ` · manifest ${String(h.manifest_hash).slice(0, 10)}` : "");
    $("skills-stats").replaceChildren(
        stat("Skill picks, recent", pct(sumFrom(rec.chosen), rec.decisions)),
        stat("Skill picks, total", pct(sumFrom(tot.chosen), tot.decisions)),
        stat("Skills", fmt.int(names.length - n)),
        stat("Never picked", never.length ? `${never.length} of ${names.length - n}` : "none"));
    const row = (name, i) => {
        const skill = i >= n, avail = rec.available[i];
        return el("tr", { class: (skill ? "skill" : "") + (skill && !tot.chosen[i] ? " never" : "") },
            el("td", { title: actionTitle(i, names) }, skill ? "⚙ " + skillName(i, names, 28) : name),
            el("td", {}, skill ? "skill" : "move"),
            el("td", { class: "num" }, pct(rec.chosen[i], rec.decisions),
               el("span", { class: "track mini" }, el("span", { class: "fill", style: `width:${rec.decisions ? (100 * rec.chosen[i] / rec.decisions).toFixed(1) : 0}%` }))),
            el("td", { class: "num" }, pct(avail, rec.decisions)),
            el("td", { class: "num", title: "how often it was picked when it was allowed" }, pct(rec.chosen[i], avail)),
            el("td", { class: "num" }, fmt.int(tot.chosen[i])));
    };
    $("skills-table").replaceChildren(
        el("thead", {}, el("tr", {}, ["Action", "Kind", "Picked (recent)", "Allowed (recent)", "Picked when allowed", "Picked (total)"]
            .map((t, k) => el("th", { class: k > 1 ? "num" : "" }, t)))),
        el("tbody", {}, names.map(row)));
}

function renderCurve(s) {
    const eps = s.recent_episodes || [];
    $("curve-note").textContent = eps.length ? `last ${eps.length} episodes` : "";
    if (!eps.length) { $("curve").innerHTML = "<div class='empty'>No training episode has finished yet.</div>"; return; }
    const raw = eps.map((e) => ({ x: e[0], y: e[1], label: `score ${e[1]} · ${e[2]} level(s) · ${e[3]} steps` }));
    const avg = eps.map((e, i) => ({ x: e[0], y: mean(eps.slice(Math.max(0, i - 19), i + 1).map((r) => r[1])) }));
    $("curve").innerHTML = "";
    drawChart($("curve"), {
        title: "Game score per training episode", help: "Each point is one finished episode; the line is the mean of the last 20",
        height: 220, min: 0, xMax: s.total_timesteps, format: (v) => fmt.int(v),
        series: [{ name: "episode score", color: "#9aa6c2", points: raw }, { name: "mean of last 20", color: RUN_COLORS[0], points: avg }],
    });
}

// ---- runs and the live snapshot ------------------------------------------------------------------------------------

function runBadge(status) {
    const cls = { finished: "finished", running: "running", incomplete: "stopped" }[status] || "stopped";
    return el("span", { class: `badge ${cls}` }, status === "running" ? "training" : status || "—");
}

async function loadRuns() {
    let runs = [];
    try { runs = (await api("runs")).runs; } catch (e) { $("server-status").textContent = "server unreachable"; return runs; }
    // only training runs: other folders in runs/ (skill libraries, imported packages) have no config.json
    runs = runs.filter((r) => r.has_config !== false || r.status === "running");
    // newest first: the run that is training, then by start time
    runs.sort((a, b) => (b.status === "running") - (a.status === "running") || String(b.started || "").localeCompare(String(a.started || "")));
    RUNS = runs;
    const sel = $("run"), keep = sel.value;
    sel.replaceChildren(...runs.map((r) => el("option", { value: r.name }, `${r.name} · ${modelClassLabel(r.classification)} · ${r.status}`)));
    const want = new URLSearchParams(location.search).get("run");
    const running = runs.find((r) => r.status === "running");
    const has = (n) => runs.some((r) => r.name === n);
    const pick = ($("follow").checked && running) ? running.name : has(keep) ? keep : has(want) ? want : runs[0]?.name;
    if (pick) sel.value = pick;
    $("empty").style.display = runs.length ? "none" : "";
    $("summary").style.display = runs.length ? "" : "none";
    $("empty").innerHTML = "No runs yet. Start one from the <a href='/'>Lab</a> or with <code>python -m skillforge.train</code>.";
    const status = runs.find((r) => r.name === pick)?.status;
    if (pick !== RUN) selectRun(pick || null);
    else if (status !== runStatus) { runStatus = status; Games.refresh(); }   // e.g. training just finished
    if (!LIVE || LIVE.finished || status !== "running") $("run-badge").replaceChildren(runBadge(status));
    return runs;
}
let runStatus = null;

function selectRun(name) {
    RUN = name; heat.setRun(name); Training.setRun(name);
    runStatus = RUNS.find((r) => r.name === name)?.status ?? null;
    const cls = RUNS.find((r) => r.name === name)?.classification, slot = $("run-class");      // the run's policy variant, next to the selector
    if (slot) slot.replaceChildren(...(cls ? [modelClassBadge(cls), " ", el("span", { class: "variant-obs-exec" }, modelClassObserveExecute(cls))] : []));
    LIVE = null; lastWritten = null; lastCurve = 0;
    $("skills-panel").hidden = true;
    $("curve-panel").hidden = true;
    Games.reset();
    updateUrl();
    Games.refresh();
    schedule(0);
}

function schedule(ms) { clearTimeout(pollTimer); pollTimer = setTimeout(poll, ms); }

// the Training tab's live panels (skills table, training-episode chart), for runs trained with --live
function renderLivePanels() {
    $("curve-panel").hidden = !LIVE;
    if (!LIVE) { $("skills-panel").hidden = true; return; }
    lastCurve = performance.now();
    renderCurve(LIVE);
    renderSkills(LIVE);
}

async function poll() {
    if (!RUN || document.hidden) return schedule(IDLE_MS);
    const run = RUN;
    const info = RUNS.find((r) => r.name === run);
    if (info && info.has_live === false && info.status !== "running") {     // never trained with --live: nothing to poll
        LIVE = null; $("curve-panel").hidden = true;
        return schedule(IDLE_MS * 5);
    }
    let data;
    try { data = await api(`live/${encodeURIComponent(run)}`); }
    catch (e) {                                         // 404: trained without --live (fine: the Training tab uses its files)
        if (run === RUN) { $("server-status").textContent = ""; LIVE = null; $("curve-panel").hidden = true; }
        return schedule(IDLE_MS * 5);
    }
    if (run !== RUN) return;
    $("server-status").textContent = data.age === null || data.status !== "running" ? "" : `snapshot ${fmt.num(data.age, 1)} s old`;
    const s = data.snapshot;
    renderSummary(data);
    if (s.written !== lastWritten) {
        lastWritten = s.written;
        LIVE = s;
        $("curve-panel").hidden = false;
        if (TAB === "training" && (performance.now() - lastCurve > CURVE_MS || s.finished)) renderLivePanels();
    }
    schedule(data.status === "running" && !s.finished ? POLL_MS : IDLE_MS * 5);
}

$("run").addEventListener("change", () => { $("follow").checked = false; selectRun($("run").value); });
$("follow").addEventListener("change", loadRuns);
for (const b of document.querySelectorAll(".subtab")) b.addEventListener("click", () => setTab(b.dataset.tab));
$("games-all").addEventListener("click", () => setShown(null));
$("games-none").addEventListener("click", () => setShown(new Set()));
{
    const saved = localStorage.getItem(STORE + "replay-speed");
    if (saved !== null && [...$("speed").options].some((o) => o.value === saved)) $("speed").value = saved;
    $("speed").addEventListener("change", () => localStorage.setItem(STORE + "replay-speed", $("speed").value));
}
for (const id of ["fit", "details"]) {
    const saved = localStorage.getItem(STORE + id);
    if (saved !== null) id === "fit" ? ($("fit").checked = saved === "1") : ($("details").value = saved);
    $(id).addEventListener("change", () => {
        localStorage.setItem(STORE + id, id === "fit" ? ($("fit").checked ? "1" : "0") : $("details").value);
        layout();
        if (SNAP) renderBoards(SNAP);
    });
}
// ---- heatmap: one static maze under the games, with the run's heatmap on its floor ----------------------------------

const HEAT_SCALE = 3;                             // canvas pixels per game pixel (672 x 744 for the 224 x 248 maze)

function drawStaticHeat() {
    const overlay = heat.current(), h = overlay?.h, canvas = $("heat-canvas");
    $("heat-body").hidden = !$("heat-on").checked;
    $("heat-source").replaceChildren();
    $("heat-help").textContent = "";
    canvas._heat = null;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(HEAT_SCALE, 0, 0, HEAT_SCALE, 0, 0);
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, MAZE_W, MAZE_H);
    if (!h) return;
    HeatOverlay.draw(ctx, overlay);                // heat on the floor, then the walls and the starting pellets on top
    const wall = (r, c) => r >= 0 && r < 31 && c >= 0 && c < 28 && h.maze[r][c] === "1";
    ctx.fillStyle = "#0a1450";
    ctx.strokeStyle = "#3d5cff";
    ctx.lineWidth = 1 / HEAT_SCALE * 2;
    ctx.beginPath();
    for (let r = 0; r < 31; r++) for (let c = 0; c < 28; c++) {
        if (!wall(r, c)) continue;
        const x = c * TILE, y = r * TILE;
        ctx.fillRect(x, y, TILE, TILE);
        if (!wall(r - 1, c)) { ctx.moveTo(x, y + 0.5); ctx.lineTo(x + TILE, y + 0.5); }
        if (!wall(r + 1, c)) { ctx.moveTo(x, y + TILE - 0.5); ctx.lineTo(x + TILE, y + TILE - 0.5); }
        if (!wall(r, c - 1)) { ctx.moveTo(x + 0.5, y); ctx.lineTo(x + 0.5, y + TILE); }
        if (!wall(r, c + 1)) { ctx.moveTo(x + TILE - 0.5, y); ctx.lineTo(x + TILE - 0.5, y + TILE); }
    }
    ctx.stroke();
    ctx.fillStyle = "rgba(255,207,174,0.55)";
    for (let r = 0; r < 31; r++) for (let c = 0; c < 28; c++) {
        const ch = h.maze[r][c], cx = c * TILE + TILE / 2, cy = r * TILE + TILE / 2;
        if (ch === "2") ctx.fillRect(cx - 0.75, cy - 0.75, 1.5, 1.5);
        else if (ch === "3") { ctx.beginPath(); ctx.arc(cx, cy, 2.5, 0, 2 * Math.PI); ctx.fill(); }
    }
    canvas._heat = overlay;
    const s = h.summary || {}, mean = (k) => s[k]?.mean;
    $("heat-source").replaceChildren(el("b", {}, h.run), " · ", HeatOverlay.policyName(h.policy),
        el("span", { class: "hint" }, ` · ${h.suite} · ${HeatOverlay.games(h.episodes)}`),
        el("div", { class: "heat-facts" },
            el("span", {}, "score ", el("b", {}, fmt.int(mean("score")))),
            el("span", {}, "deaths ", el("b", {}, fmt.num(mean("deaths"), 2)), " / game"),
            el("span", {}, "cleared level 1 in ", el("b", {}, fmt.pct(s.completion_rate, 0)))));
    $("heat-help").textContent = overlay.layer.help;
    // say so when the heatmap is not of the model playing the games above
    const point = h.run === RUN ? (GAME_POINT === "final" ? "final" : GAME_POINT) : null;
    if (point && h.policy !== point && h.kind !== "reference") {
        const p = (Games.points() || []).find((x) => x.policy === GAME_POINT);
        const making = p && p.heatmap_job && (p.heatmap_job.status === "queued" || p.heatmap_job.status === "running");
        $("heat-source").append(el("div", { class: "hint warn-text" }, p?.heatmap
            ? `Not the model playing above: pick ${HeatOverlay.policyName(GAME_POINT)} in the list to see its heatmap.`
            : `Not the model playing above: its heatmap ${making ? "is being made" : "has not been made yet"}.`));
    }
}

function heatHover(e) {
    const canvas = $("heat-canvas"), overlay = canvas._heat, tip = $("heat-tip");
    if (!overlay) { tip.hidden = true; return; }
    const rect = canvas.getBoundingClientRect();
    const c = Math.floor((e.clientX - rect.left) / rect.width * 28), r = Math.floor((e.clientY - rect.top) / rect.height * 31);
    if (r < 0 || r >= 31 || c < 0 || c >= 28) { tip.hidden = true; return; }
    const i = r * 28 + c, v = overlay.values[i], L = overlay.layer;
    tip.replaceChildren(el("b", {}, `row ${r}, column ${c} · ${HeatOverlay.area(r, c)}`),
        el("div", {}, `${L.label}: `, el("b", {}, v > 0 ? HeatOverlay.valueText(v, L) : "none"),
           el("span", { class: "hint" }, ` (${overlay.h.layers[L.key][i]} in ${HeatOverlay.games(overlay.h.episodes)})`)));
    tip.hidden = false;
    tip.style.left = `${Math.min(e.clientX + 14, window.innerWidth - tip.offsetWidth - 8)}px`;
    tip.style.top = `${e.clientY + 14}px`;
}

$("heat-canvas").addEventListener("mousemove", heatHover);
$("heat-canvas").addEventListener("mouseleave", () => { $("heat-tip").hidden = true; });
const heat = HeatOverlay.controls({ on: $("heat-on"), file: $("heat-file"), layer: $("heat-layer"), legend: $("heat-legend"),
                                    note: $("heat-note"), onChange: drawStaticHeat, store: "skillforge.liveheat.", defaultOn: true });
heat.refresh();
applyTab();
loadRuns();
setInterval(loadRuns, 3000);                   // pick up new runs, follow the running job, notice when training finishes
