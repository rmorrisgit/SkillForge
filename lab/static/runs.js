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
let SKELETON = false;         // the Training room shows placeholder cards (a model still training, or its replays being recorded)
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

function isShown(i) { return SKELETON || SHOWN === null || SHOWN.has(i); }       // placeholders ignore the games picked: all eight show

function setShown(next) {
    SHOWN = next;
    const value = SHOWN === null ? "all" : [...SHOWN].sort((a, b) => a - b).map((i) => i + 1).join(",");
    localStorage.setItem(STORE + "games", value);
    updateUrl();
    applyShown();
}

// which tab is open: "training" (Training stats: progress, evaluations, health, checkpoints; the default), "heatmaps" (the heatmap of
// the chosen model) or "room" (Training room: the recorded games, their player and the deaths). Kept in the URL (?tab=heatmaps);
// a run opens on Training stats unless the address names a tab. ?tab=games (links from before the Training room) opens the room.
// Switching tabs keeps the run, the model, the games picked and the player's position; a hidden tab is not drawn.
const TABS = ["training", "heatmaps", "room"];
let TAB = readTab();

function readTab() {
    const t = new URLSearchParams(location.search).get("tab");
    if (t === "games") return "room";
    return TABS.includes(t) ? t : "training";
}

function setTab(t) {
    TAB = TABS.includes(t) ? t : "training";
    updateUrl();
    applyTab();
    if (TAB === "training" && $("follow").checked) loadRuns();   // back on Training stats: follow active training now, not at the next poll
}

// which panes show: data-pane lists the tabs an element belongs to ("heatmaps room" for the shared model picker). A class, so the
// controls' own hidden flags (a run with one model, no replays loaded yet) are left alone
function applyTab() {
    for (const e of document.querySelectorAll("[data-pane]")) e.classList.toggle("pane-off", !e.dataset.pane.split(" ").includes(TAB));
    for (const b of document.querySelectorAll(".subtab")) {
        const on = b.dataset.tab === TAB;
        b.classList.toggle("on", on);
        b.setAttribute("aria-selected", String(on));
        b.tabIndex = on ? 0 : -1;
    }
    Training.setOpen(TAB === "training");
    if (TAB !== "room") { closeZoom(); Games.pause(); }
    if (TAB === "room") { Games.refresh(); layout(); if (SNAP) renderBoards(SNAP); }
    else if (TAB === "heatmaps") Games.refresh();             // the model list and its heatmap; the games stay loaded for the room
    else renderLivePanels();
}

function updateUrl() {
    const q = new URLSearchParams();
    if (RUN) q.set("run", RUN);
    if (TAB !== "training") q.set("tab", TAB);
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

// ---- placeholder cards: the Training room while the model trains or its replays are recorded ------------------------------------------
// Eight cards built from the real card's own classes (board, board-head, env-info, probs-box, mini), so they sit in the same responsive
// grid, get the same fitted width and keep the maze's aspect ratio; the muted bars stand for the title, the game and its statistics.
// UI only: nothing is streamed or generated here. loadReplays replaces them as soon as the recorded games are read.
const SKELETON_CARDS = 8;

function skeletonCard() {
    const bar = (w, cls = "") => el("i", { class: `sk-bar ${cls}`.trim(), style: `width:${w}%` });
    const cell = () => el("div", {}, bar(60, "thin"), bar(40));
    return el("div", { class: "board skeleton", "aria-hidden": "true" },
        el("div", { class: "board-head" }, bar(34), bar(16, "end")),
        el("div", { class: "sk-maze" }),
        el("div", { class: "mini" }, bar(18), bar(12), bar(14), bar(22, "end")),
        el("div", { class: "env-info" }, cell(), cell(), cell(), cell()),
        el("div", { class: "probs-box" }, ...[78, 52, 40, 30, 22].map((w) => el("div", { class: "sk-prob" }, bar(14, "thin"), bar(w)))));
}

function showSkeleton() {
    const root = $("boards");
    root.innerHTML = "";
    boards = [];
    SKELETON = true;
    for (let i = 0; i < SKELETON_CARDS; i++) {
        const card = skeletonCard();
        root.append(card);
        boards.push({ card, canvas: card.querySelector(".sk-maze") });
    }
    root.setAttribute("aria-busy", "true");
    $("boards-empty").hidden = true;
    layout();
}

function dropSkeleton() {
    if (!SKELETON) return;
    $("boards").innerHTML = "";
    $("boards").removeAttribute("aria-busy");
    boards = [];
    SKELETON = false;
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

// ---- deaths: the Training room's death investigation ---------------------------------------------------------------------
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
        if (playing && d && TAB === "room" && !$("deaths-panel").hidden) {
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

// ---- replays: the Training room ------------------------------------------------------------------------------------------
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
    let pollTimer = null, loading = false;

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
        for (const e of document.querySelectorAll('.game-controls[data-pane="room"]:not(.player-controls):not(.point-row)')) e.hidden = !on;
    }

    function clearBoards() {
        games = []; loadedFor = null; SNAP = null; playing = false; pos = 0; maxSteps = 0;
        closeZoom();
        $("boards").innerHTML = ""; boards = []; SKELETON = false; $("boards").removeAttribute("aria-busy");
        Deaths.clear();
        $("boards-empty").hidden = true;
        showControls(false);
    }

    const active = (job) => !!job && (job.status === "queued" || job.status === "running");
    const busy = (p) => active(p.job) || active(p.heatmap_job);     // its replays or its heatmap are being made

    // Which placeholder state a training point without replays gets, if any: "generating" while its replays are recorded, "training" while the run
    // itself trains. Failed, cancelled and finished runs (and runs that cannot be recorded) get the empty state instead, never a skeleton.
    function skeletonKind(p) {
        if (!state || state.unsupported) return null;
        if (p && active(p.job)) return "generating";
        return state.status === "running" ? "training" : null;
    }

    function skeletonBadge(kind) {
        return el("div", { class: "sk-kind", role: "status" }, el("span", { class: `badge ${kind === "generating" ? "queued" : "running"}` },
            kind === "generating" ? "Generating replays" : "Training in progress"));
    }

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
        $("point-all").hidden = !missing.length || state.unsupported || state.read_only;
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
        if (s.read_only) {
            return [el("h2", {}, "Bundled reference run (read-only)"),
                    el("div", { class: "hint" }, "Reference runs in reference_runs/ are read-only, so multi-game Training room replays are not generated into them. ",
                       "See ", el("a", { href: "#", onclick: (e) => { e.preventDefault(); setTab("training"); } }, "Training stats"),
                       " for recorded evaluation results and representative replays, or use ",
                       el("a", { href: `/replay.html?tab=record&run=${encodeURIComponent(run)}` }, "Replay › Record replay"),
                       " to record a new replay locally.")];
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
                el("div", { class: "hint" }, `The Training room shows ${s.games} of the ${s.suite} evaluation games, spread from the best to the worst by `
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
            dropSkeleton();                                  // the placeholders give way to the real cards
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
            dropSkeleton();
            if (key === keyOf(RUN, GAME_POINT)) status([el("h2", {}, "Cannot play the replays"), el("div", { class: "hint" }, e.message)]);
        } finally {
            loading = false;
            if (key !== keyOf(RUN, GAME_POINT) && TAB !== "training") refresh();   // another point was picked meanwhile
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
        if (playing && TAB === "room" && games.length) {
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
        if (!run || TAB === "training") return;
        try { state = await api(`games/${encodeURIComponent(run)}`); }
        catch (e) { if (run === RUN) { clearBoards(); Heat.sync(run, null); status([el("h2", {}, "Cannot load the replays"), el("div", { class: "hint" }, e.message)]); } return; }
        if (run !== RUN) return;
        const pts = state.points || [];
        // the chosen point, or the final model (or the latest checkpoint of a run that did not finish)
        if (!pts.some((p) => p.policy === GAME_POINT)) {
            const fallback = (pts.find((p) => p.policy === "final") || pts[pts.length - 1])?.policy || "final";
            if (fallback !== GAME_POINT) { GAME_POINT = fallback; Training.setPoint(GAME_POINT); updateUrl(); }
        }
        renderPoints();
        const point = pts.find((p) => p.policy === GAME_POINT), key = keyOf(run, GAME_POINT);
        // keep polling while any replays are being recorded (the picker shows their progress) or the run trains
        if (pts.some(busy) || state.status === "running") pollTimer = setTimeout(refresh, GAMES_POLL_MS);
        // the Heatmaps tab: this run's heatmap at this model (one that was just made appears on the next poll)
        Heat.sync(run, point);
        if (TAB !== "room") return;                         // the games load when the Training room opens (already loaded ones stay)
        const files = point ? pointFiles(point.policy) : [];
        if (files.length) {
            if (loadedFor !== key && !loading) { if (!SKELETON) clearBoards(); load(run, files, key); }       // placeholders stay until the games are read
            else if (loadedFor === key) status(null);
            return;
        }
        const kind = skeletonKind(point);
        if (!kind || !SKELETON) clearBoards();               // an unchanged placeholder grid is kept between polls: no flicker, no restarted animation
        if (kind && !SKELETON) showSkeleton();
        status(kind ? [skeletonBadge(kind), ...explain(point)] : explain(point));
    }

    // switch to another training point (from the picker, or from the Training tab's checkpoint table)
    // switch to another training point: from the model picker (shared by Heatmaps and the Training room, so both always show the same
    // model), or from the Training stats checkpoint table, which names the tab to open ("room" or "heatmaps")
    function show(policy, tab) {
        if (policy !== GAME_POINT) Heat.clear();            // the old model's heatmap is not drawn while the new one's is looked up
        GAME_POINT = policy;
        Training.setPoint(GAME_POINT);
        updateUrl();
        const want = tab || (TAB === "training" ? "room" : TAB);
        if (want !== TAB) setTab(want);                     // applyTab refreshes
        else refresh();
    }

    $("games-point").addEventListener("change", () => show($("games-point").value));
    $("point-all").addEventListener("click", () => makeReplays("all"));

    $("play").addEventListener("click", () => { if (pos >= maxSteps) seek(0); setPlaying(!playing); });
    $("restart").addEventListener("click", () => { seek(0); setPlaying(true); });
    $("timeline").addEventListener("input", () => { seek(Number($("timeline").value)); });
    document.addEventListener("keydown", (e) => {
        if (e.key !== " " || TAB !== "room" || !games.length || /^(INPUT|SELECT|TEXTAREA|BUTTON)$/.test(e.target.tagName)) return;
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
            Training.setPoint(GAME_POINT);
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
    if (SKELETON) return false;                          // placeholder cards are no measure of the real ones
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
    $("zoom-side").replaceChildren(envInfo(env, true), el("h3", { class: "sub-head" }, "Action probabilities"), probBars(env, SNAP.actions),
                                   el("h3", { class: "sub-head" }, "Ghosts"), ghosts);
}

document.addEventListener("keydown", (e) => {
    if (zoomIndex === null || !SNAP) return;
    if (e.key === "Escape") closeZoom();
    if (e.key === "ArrowRight") stepZoom(1);
    if (e.key === "ArrowLeft") stepZoom(-1);
});

// ---- summary and learning curve ------------------------------------------------------------------------------------

function stat(k, v) { return el("div", { class: "stat" }, el("div", { class: "k" }, k), el("div", { class: "v" }, v)); }
function statLine(k, v, sub = "", title = "") {
    return el("div", { class: "run-stat-row", title: title || null },
        el("span", { class: "run-stat-k" }, `${k}: `),
        el("span", { class: "run-stat-v" }, v),
        sub ? el("span", { class: "run-stat-sub" }, ` (${sub})`) : null);
}

function mean(xs) { return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null; }

// The run's status badge and the live line under the progress tiles, while this Lab trains the run. Freshness comes from progress.csv
// (written after every PPO update) through the server's live_progress, the same source as the Training page's queue. live.json, the
// game view, is written only while rollouts are collected: it pauses during every PPO update and evaluation, so its age alone made
// the page say "no update" while training was moving. The stale warning stays for a real stall: no progress for PROGRESS_STALE_S.
const PROGRESS_STALE_S = 120;          // longer than an evaluation takes; progress.csv is not written while one runs

function liveState(p, snapAge) {
    if (!p) return null;
    if (p.timesteps === null || p.timesteps === undefined) return { cls: "running", text: "starting", line: "Training is starting: no PPO update yet." };
    const age = p.progress_age;
    const game = snapAge === null || snapAge === undefined ? "" : snapAge < STALE_S ? " · game view live"
        : ` · game view ${fmt.dur(snapAge)} old (it pauses while PPO updates and evaluates)`;
    if (age !== null && age !== undefined && age > PROGRESS_STALE_S)
        return { cls: "stopped", text: `no progress for ${fmt.dur(age)}`, line: `No training progress for ${fmt.dur(age)}: an evaluation may be running, or training has stalled (View in Terminal shows its output)${game}.` };
    return { cls: "running", text: "training", line: `Live training progress, updated ${fmt.dur(age ?? 0)} ago${game}. Evaluation results below are from the latest completed checkpoint evaluation, not live.` };
}

function renderSummary(data) {
    const s = data.snapshot, p = data.progress, eps = s.recent_episodes || [];
    // the progress numbers: the server's (same as the queue) while it trains the run, else the snapshot's (a finished or stopped run)
    const has = (v) => v !== null && v !== undefined;
    const steps = p && has(p.timesteps) ? p.timesteps : s.timesteps, total = (p && p.total) || s.total_timesteps;
    const fps = p ? p.fps : s.fps, elapsed = p ? p.elapsed : s.elapsed;
    const eta = p ? p.eta_seconds : (s.fps && total && !s.finished ? (total - s.timesteps) / s.fps : null);
    $("bar").style.width = `${(100 * (total ? Math.min(1, steps / total) : 0)).toFixed(1)}%`;
    const last20 = eps.slice(-20);
    const sum = (k) => s.envs.reduce((a, e) => a + (e[k] || 0), 0);
    const finished = Boolean(s.finished || data.status === "finished");
    const progressStats = [
        statLine("Timesteps", `${fmt.int(steps)}${total ? " / " + fmt.steps(total) : ""}`),
        statLine("Steps / s", fmt.int(fps)),
        statLine("Elapsed", fmt.dur(elapsed)),
    ];
    if (!finished) progressStats.push(statLine("ETA", has(eta) ? fmt.dur(eta) : "—"));
    const gameplayStats = [
        statLine("Episodes finished", fmt.int(sum("episodes_done"))),
        statLine("Mean score, last 20", fmt.int(mean(last20.map((e) => e[1])))),
        statLine("Levels cleared", fmt.int(sum("levels_cleared"))),
        statLine("Deaths", fmt.int(sum("deaths"))),
    ];
    $("stats").replaceChildren(
        el("div", { class: "run-stats-col" }, ...progressStats),
        el("div", { class: "run-stats-col" }, ...gameplayStats));
    const live = data.status === "running" ? liveState(p, data.age) : null;
    const badgeSlot = $("run-badge");
    if (badgeSlot) {
        let badge;
        if (finished) badge = el("span", { class: "badge finished" }, "finished");
        else if (live) badge = el("span", { class: `badge ${live.cls}` }, live.text);
        else badge = el("span", { class: "badge stopped" }, data.status === "running" ? "training" : "stopped");
        badgeSlot.replaceChildren(badge);
    }
    $("tr-live").textContent = live ? live.line : "";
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
    renderSkillPies(h, names);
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

// the same counts as two doughnuts, for the whole run: every decision (the five moves together, then each skill), and which skill
// it was when PPO picked one. A skill keeps its colour in both, in manifest order.
function renderSkillPies(h, names) {
    const n = h.n_primitive, tot = h.total;
    const skills = names.slice(n).map((_, k) => ({ name: h.skill_names?.[k] || names[n + k], value: tot.chosen[n + k] || 0, color: SKILL_COLORS[k % SKILL_COLORS.length] }));
    const moves = tot.chosen.slice(0, n).reduce((a, b) => a + b, 0), picked = skills.reduce((a, s) => a + s.value, 0);
    const share = (a, b) => (b ? `${(100 * a / b).toFixed(1)}%` : "—");
    drawPie($("skills-pie-all"), {
        title: "Every decision", sub: `whole run · ${fmt.int(tot.decisions)} decisions`,
        help: "Each step PPO picks one of the five moves or a skill. The grey slice is the five moves together.",
        slices: [{ name: "Moves (up, down, left, right, no-op)", value: moves, color: "#5b6478" }, ...skills],
        center: { value: share(picked, tot.decisions), text: "skills" }, empty: "No decisions recorded yet." });
    drawPie($("skills-pie-skills"), {
        title: "Which skill was picked", sub: `whole run · ${fmt.int(picked)} skill picks`,
        help: "Only the steps where PPO picked a skill: the share of those picks each skill got.",
        slices: skills, center: { value: fmt.int(picked), text: "skill picks" }, empty: "PPO has not picked a skill yet." });
}

function renderCurve(s) {
    const eps = s.recent_episodes || [];
    $("curve-note").textContent = eps.length ? `last ${eps.length} episodes` : "";
    if (!eps.length) { $("curve").innerHTML = "<div class='empty'>No training episode has finished yet.</div>"; return; }
    // the mean of the last 20 episodes as the line, and the middle half of those 20 scores (25th to 75th percentile) as a band
    const q = (sorted, f) => { const i = (sorted.length - 1) * f, lo = Math.floor(i); return sorted[lo] + (sorted[Math.ceil(i)] - sorted[lo]) * (i - lo); };
    const avg = [], band = [];
    eps.forEach((e, i) => {
        const win = eps.slice(Math.max(0, i - 19), i + 1).map((r) => r[1]), sorted = [...win].sort((a, b) => a - b);
        avg.push({ x: e[0], y: mean(win) });
        band.push({ x: e[0], lo: q(sorted, 0.25), hi: q(sorted, 0.75) });
    });
    const recent = eps.slice(-20).map((e) => e[1]);
    $("curve").innerHTML = "";
    drawChart($("curve"), {
        title: "Game score per training episode", help: "The line is the mean score of the last 20 training episodes; the band holds the middle half of those 20 scores",
        height: 220, min: 0, xMax: s.total_timesteps, format: (v) => fmt.int(v),
        headline: { value: fmt.int(mean(recent)), text: `mean score of the last ${recent.length} training games (best ${fmt.int(Math.max(...recent))})` },
        bands: [{ name: "middle half of the last 20", color: RUN_COLORS[0], points: band }],
        series: [{ name: "mean of last 20", color: RUN_COLORS[0], points: avg, fill: false }],
    });
}

// ---- runs and the live snapshot ------------------------------------------------------------------------------------

function runBadge(status) {
    const cls = { finished: "finished", running: "running", failed: "failed", incomplete: "stopped", interrupted: "stopped", cancelled: "stopped" }[status] || "stopped";
    return el("span", { class: `badge ${cls}` }, status === "running" ? "training" : status || "—");
}

async function loadRuns() {
    let runs = [];
    try { runs = (await api("runs")).runs; } catch (e) { $("server-status").textContent = "server unreachable"; return runs; }
    // training runs and hybrid pipelines (including interrupted pre-PPO pipelines with persisted lifecycle state)
    runs = runs.filter((r) => r.has_config !== false || r.status === "running" || !!r.lifecycle);
    // newest first: the run that is training, then by start time
    runs.sort((a, b) => (b.status === "running") - (a.status === "running") || String(b.started || "").localeCompare(String(a.started || "")));
    RUNS = runs;
    const want = new URLSearchParams(location.search).get("run");
    const running = runs.find((r) => r.status === "running");
    const has = (n) => runs.some((r) => r.name === n);
    setFollowAvailable(!!running);
    // a link that names a run (View run in the Model Library, a checkpoint link) is the user's choice, like a click on its row: the page opens
    // on it instead of jumping to the training run. A link to the training run itself (Watch training) keeps following.
    if (!urlRunTaken && runs.length) {
        urlRunTaken = true;
        if (want && has(want) && want !== running?.name && !$("follow").disabled) $("follow").checked = false;
    }
    // Follow active training switches runs only while Training stats is open: Heatmaps and the Training room keep the run (and model) chosen there
    const following = $("follow").checked && TAB === "training";
    const pick = (following && running) ? running.name : has(RUN) ? RUN : has(want) ? want : runs[0]?.name;
    $("empty").style.display = runs.length ? "none" : "";
    $("run-overview").style.display = runs.length ? "" : "none";
    $("summary").style.display = runs.length ? "" : "none";
    $("empty").innerHTML = "No runs yet. Start one from the <a href='/'>Lab</a> or with <code>python -m skillforge.train</code>.";
    const status = runs.find((r) => r.name === pick)?.status;
    if ((pick || null) !== RUN) selectRun(pick || null);                       // also redraws the run list
    else {
        renderRunList();
        if (status !== runStatus) { runStatus = status; Games.refresh(); Training.reload(); }     // e.g. training just finished
    }
    if (!LIVE || LIVE.finished || status !== "running") $("run-badge")?.replaceChildren(runBadge(status));
    return runs;
}
let runStatus = null;
let urlRunTaken = false;           // the address's ?run= has been honoured once (it then stops Follow active training, see loadRuns)

// ---- the run picker: a policy-type filter and compact, clickable rows ------------------------------------------------
// The rows are drawn from RUNS (/api/runs: name, status, timesteps, classification), so no run data is copied anywhere else.

let runFilter = "all";               // "all", a policy variant id (MODEL_VARIANTS in common.js), or "none" (runs with no classification)
let runStatusFilter = "all";         // "all", "running", "finished", or "incomplete"
let runListSig = "", runRevealed = null;

function runVariant(r) { return r.classification?.variant || "none"; }

// "500k" for a run that is done, "120k / 1M" while it is still training or stopped early
function runSteps(r) {
    const total = r.timesteps, done = r.timesteps_done;
    return done !== null && done !== undefined && total && done < total ? `${fmt.steps(done)} / ${fmt.steps(total)}` : fmt.steps(total ?? done);
}

function fillRunFilter() {
    const present = new Map(RUNS.map((r) => [runVariant(r), r.classification?.label]));
    const known = new Set(MODEL_VARIANTS.map((v) => v.id));
    const options = [["all", "All policies"], ...MODEL_VARIANTS.map((v) => [v.id, v.label]),
                     ...[...present].filter(([id]) => id !== "none" && !known.has(id)).map(([id, label]) => [id, label || id]),
                     ...(present.has("none") ? [["none", "Unclassified"]] : [])];
    const sel = $("run-filter"), sig = JSON.stringify(options);
    if (sel.dataset.sig !== sig) { sel.replaceChildren(...options.map(([v, t]) => el("option", { value: v }, t))); sel.dataset.sig = sig; }
    if (!options.some(([v]) => v === runFilter)) runFilter = "all";
    sel.value = runFilter;
}

function renderRunList() {
    fillRunFilter();
    const list = $("run-list");
    const shown = RUNS.filter((r) =>
        (runFilter === "all" || runVariant(r) === runFilter)
        && (runStatusFilter === "all"
            || r.status === runStatusFilter
            || (runStatusFilter === "incomplete" && ["incomplete", "interrupted", "failed", "cancelled"].includes(r.status))));
    const hidden = RUN && RUNS.some((r) => r.name === RUN) && !shown.some((r) => r.name === RUN);
    $("run-count").textContent = !RUNS.length ? "" : (shown.length === RUNS.length ? `${RUNS.length} run${RUNS.length === 1 ? "" : "s"}` : `${shown.length} of ${RUNS.length} runs`)
        + (hidden ? " · the selected run is hidden by the active filters" : "");
    const sig = JSON.stringify([runFilter, runStatusFilter, RUN, shown.map((r) => [r.name, r.source, r.status, r.timesteps, r.timesteps_done, runVariant(r)])]);
    if (sig === runListSig) return;                              // nothing visible changed: keep scroll position and focus
    runListSig = sig;
    const scroll = list.scrollTop, focused = list.contains(document.activeElement) ? document.activeElement.dataset.run : null;
    list.replaceChildren(...(shown.length ? shown.map((r) => el("button", { type: "button", class: "run-row" + (r.name === RUN ? " on" : ""), "data-run": r.name,
            title: r.source === "reference" ? `${r.name} (bundled reference run, read-only)` : r.name, "aria-current": r.name === RUN ? "true" : null, onclick: () => chooseRun(r.name) },
        el("span", { class: "rn" }, r.display_name || r.name),
        el("span", { class: "rp" }, modelClassBadge(r.classification), r.source === "reference" ? el("span", { class: "tag", style: "margin-left:4px" }, "reference") : null),
        el("span", { class: "rs", title: "training timesteps" }, runSteps(r)),
        runBadge(r.status))) : [el("div", { class: "run-list-empty" }, RUNS.length ? "No runs match the current filters." : "No runs yet.")]));
    list.scrollTop = scroll;
    if (focused) [...list.querySelectorAll(".run-row")].find((b) => b.dataset.run === focused)?.focus();
    const on = list.querySelector(".run-row.on");
    if (on && runRevealed !== RUN) {                             // a run chosen elsewhere (following, the address): bring its row into view
        const lr = list.getBoundingClientRect(), rr = on.getBoundingClientRect();
        if (rr.top < lr.top) list.scrollTop -= lr.top - rr.top; else if (rr.bottom > lr.bottom) list.scrollTop += rr.bottom - lr.bottom;
    }
    if (on) runRevealed = RUN;
}

// a click on a row is the user's own choice, so the page stops following active training (as picking in the old list did)
function chooseRun(name) {
    if (name === RUN) return;
    if (!$("follow").disabled) $("follow").checked = false;     // with no training job there is nothing to stop following: the choice is kept
    selectRun(name);
}

// Follow active training is usable only while the Lab trains a run (the run list's "running" status, which only training jobs set;
// discovery, replay, evaluation and heatmap jobs do not). Disabled, it keeps its on/off value, so the user's choice returns with the
// next training job. It decides only which run is selected: the selected run's data refreshes either way.
function setFollowAvailable(on) {
    const box = $("follow"), label = box.closest("label");
    if (box.disabled === !on) return;
    box.disabled = !on;
    label.classList.toggle("disabled", !on);
    label.title = on ? label.dataset.title : "No active training job.";
}

function selectRun(name) {
    RUN = name; Heat.clear(); Training.setRun(name);
    if (!name) Heat.sync(null, null);                           // no run at all: nothing to show a heatmap of
    renderRunList();
    runStatus = RUNS.find((r) => r.name === name)?.status ?? null;
    const cls = RUNS.find((r) => r.name === name)?.classification, slot = $("run-class");
    if (slot) slot.replaceChildren(...(cls ? [el("span", { class: "variant-obs-exec" }, modelClassObserveExecute(cls))] : []));
    LIVE = null; lastWritten = null; lastCurve = 0;
    $("skills-panel").hidden = true;
    $("curve-panel").hidden = true;
    $("tr-live").textContent = "";
    renderTerminal();
    Games.reset();
    updateUrl();
    Games.refresh();
    schedule(0);
}

function schedule(ms) { clearTimeout(pollTimer); pollTimer = setTimeout(poll, ms); }

// View in Terminal: the Lab terminal filtered to this run's training job (its raw output). The job comes from the /api/state answer the
// Jobs panel already polls (livejobs.js, "sf:state"), so this adds no request. A run this Lab server did not train since it started has no job
// whose output the terminal can show.
let STATE_JOBS = [], terminalSig = null;
function trainJobOf(name) { return STATE_JOBS.filter((j) => j.name === name).sort((a, b) => b.id - a.id)[0] || null; }
function renderTerminal() {
    const job = RUN ? trainJobOf(RUN) : null, sig = `${RUN}|${job?.id ?? ""}`;
    if (sig === terminalSig) return;
    terminalSig = sig;
    $("tr-terminal").replaceChildren(job ? terminalButton({ job: job.id }) : el("button", { class: "small", type: "button", disabled: true,
        title: "The Lab terminal shows the output of the jobs this Lab server ran since it started; this run's training was not one of them" }, "View in Terminal"));
}
document.addEventListener("sf:state", (ev) => { STATE_JOBS = ev.detail?.train_jobs || []; renderTerminal(); });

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
    $("server-status").textContent = "";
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

$("run-filter").addEventListener("change", () => { runFilter = $("run-filter").value; renderRunList(); });
$("run-status-filter").addEventListener("change", () => { runStatusFilter = $("run-status-filter").value; renderRunList(); });
$("run-list").addEventListener("keydown", (e) => {              // Up/Down/Home/End move between rows (Tab, Enter and Space work as on any button)
    const rows = [...$("run-list").querySelectorAll(".run-row")], i = rows.indexOf(document.activeElement);
    const j = { ArrowDown: i + 1, ArrowUp: i - 1, Home: 0, End: rows.length - 1 }[e.key];
    if (j === undefined || i < 0) return;
    e.preventDefault();
    rows[Math.max(0, Math.min(rows.length - 1, j))]?.focus();
});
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
// The heatmap is always the one of the selected run at the model the games show (final model or checkpoint), taken from the
// replay list's own entry for that point (point.heatmap). There is no heatmap picker and no fallback: a run or checkpoint with
// no heatmap shows "No heatmap available." and never another run's.

const HEAT_SCALE = 3;                             // canvas pixels per game pixel (672 x 744 for the 224 x 248 maze)
const HEAT_STORE = "skillforge.liveheat.";        // the chosen heatmap type (kept from before the picker was removed)

const Heat = (function () {
    const layerSel = $("heat-layer");
    const fileSel = $("heat-file");
    let state = "loading";                        // "loading" (nothing shown yet), "ready" or "none" (No heatmap available.)
    let wanted;                                   // "run/file" being shown or loaded; undefined = nothing requested yet
    let data = null;                              // the loaded heatmap (heatmaps/*.json)
    let token = 0;                                // a newer request supersedes a load still in flight
    let curRun = null, curPoint = null;

    layerSel.replaceChildren(...HeatOverlay.LAYERS.map((L) => new Option(L.label, L.key)));
    layerSel.value = HeatOverlay.layerOf(localStorage.getItem(HEAT_STORE + "layer") || "deaths").key;

    function render() {
        $("heat-empty").hidden = state !== "none";
        $("heat-body").hidden = state !== "ready";
        layerSel.hidden = state !== "ready";
        if (fileSel) fileSel.hidden = state !== "ready" || fileSel.options.length < 2;
        if (state === "ready") drawStaticHeat(data, HeatOverlay.image(data, layerSel.value));
        else clearCanvas();
    }

    function loadFile(run, point, file) {
        const key = run && file ? `${run}/${file}` : null;
        if (key === wanted) return;                // already shown or loading
        wanted = key;
        const mine = ++token;
        data = null;
        if (!key) { state = "none"; render(); return; }
        state = "loading"; render();
        HeatOverlay.load(run, file).then((h) => {
            if (mine !== token) return;
            // belt and braces: only a heatmap that says it is of this run and this model is ever drawn
            const ok = h && h.run === run && h.policy === point.policy && Array.isArray(h.maze) && h.layers;
            data = ok ? h : null; state = ok ? "ready" : "none";
            render();
        }).catch(() => { if (mine === token) { data = null; state = "none"; render(); } });
    }

    // the Heatmaps tab and the Training room show this run's model at this training point (null = none to show): show its heatmap
    function sync(run, point) {
        curRun = run; curPoint = point;
        const list = (run && Array.isArray(point?.heatmaps) && point.heatmaps.length)
            ? point.heatmaps
            : (run && point?.heatmap ? [{ file: point.heatmap }] : []);
        if (fileSel) {
            const prev = fileSel.value;
            const labelOf = (f) => {
                const parts = [f.suite, f.episodes ? `${f.episodes} ep` : null, f.created || f.heatmap_id || f.file].filter(Boolean);
                return parts.join(" · ");
            };
            fileSel.replaceChildren(...list.map((f) => new Option(labelOf(f), f.file)));
            if (prev && list.some((f) => f.file === prev)) fileSel.value = prev;
            else if (point?.heatmap && list.some((f) => f.file === point.heatmap)) fileSel.value = point.heatmap;
            else if (list.length) fileSel.value = list[0].file;
        }
        const chosen = (fileSel && fileSel.value) || (run && point?.heatmap ? point.heatmap : null);
        loadFile(run, point, chosen);
    }

    // the selected run changed: drop what is shown until the new run's replay list says which heatmap it has
    function clear() { curRun = null; curPoint = null; wanted = undefined; token++; data = null; state = "loading"; if (fileSel) fileSel.replaceChildren(); render(); }

    layerSel.addEventListener("change", () => { localStorage.setItem(HEAT_STORE + "layer", layerSel.value); if (state === "ready") render(); });
    if (fileSel) fileSel.addEventListener("change", () => { if (curRun && curPoint && fileSel.value) loadFile(curRun, curPoint, fileSel.value); });
    return { sync, clear };
})();

function clearCanvas() {
    const canvas = $("heat-canvas");
    canvas._heat = null;
    $("heat-tip").hidden = true;
    $("heat-source").replaceChildren();
    $("heat-help").textContent = "";
    $("heat-legend").replaceChildren();
}

function drawStaticHeat(h, overlay) {
    const canvas = $("heat-canvas");
    clearCanvas();
    const ctx = canvas.getContext("2d");
    ctx.setTransform(HEAT_SCALE, 0, 0, HEAT_SCALE, 0, 0);
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, MAZE_W, MAZE_H);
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
    const L = overlay.layer, ramp = el("span", { class: "overlay-ramp" });
    ramp.style.background = `linear-gradient(90deg,${Array.from({ length: 11 }, (_, i) => HeatOverlay.heatColor(i / 10, 0.75, 0.25)).join(",")})`;
    $("heat-legend").replaceChildren(L.pct ? "0%" : "0", ramp, overlay.max ? HeatOverlay.valueText(overlay.max, L) : "nothing recorded");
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
applyTab();
loadRuns();
setInterval(loadRuns, 3000);                   // pick up new runs, follow active training (Training stats only), notice when training finishes
