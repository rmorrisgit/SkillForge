// SkillForge Lab · Live: the training environments of one run, drawn from runs/<name>/live.json (skillforge.live).
// The page polls the snapshot about 10 times per second; it never talks to the trainer, so it cannot slow training.
// Each snapshot carries every step of every game since the snapshot before (the "trail"), so below Max speed the
// page plays the games back move by move; training outruns real time, so playback jumps ahead every few seconds.

const POLL_MS = 100, IDLE_MS = 1000, CURVE_MS = 2000, STALE_S = 5;
const TILE = 8, MAZE_W = 28 * TILE, MAZE_H = 31 * TILE, MAZE_TOP = 3 * TILE;  // game pixels; the maze starts at row 3
const GHOST_COLORS = ["#ff2b2b", "#ffb8ff", "#2bffff", "#ffb852"];           // Blinky, Pinky, Inky, Clyde
const GHOST_NAMES = ["Blinky", "Pinky", "Inky", "Clyde"];
const DIR_ANGLE = [0, Math.PI / 2, Math.PI, 1.5 * Math.PI];                   // pacman dir: 0 right, 1 down, 2 left, 3 up
const EYES = 4, FRIGHTENED = 3;
const STEPS_PER_S = 15;       // game steps per second of real play (4 frames at 60 frames/s)
const STRETCH_S = 4;          // below Max: play this long, then jump to the latest moment if playback fell behind
// A jump keeps one whole stretch of moves in reserve: training stops producing moves while it updates the network
// (about a second every couple of seconds) and while it evaluates, and the reserve carries playback through that.
const KEEP_FRAMES = 2000;     // per game, frames kept for playback (older ones are dropped)

let RUN = null;               // selected run name
let SNAP = null;              // latest snapshot
let lastWritten = null;
let boards = [];              // per env: {card, canvas, info, probs}
let zoomIndex = null;
let lastCurve = 0;
let pollTimer = null;
let players = [];             // per env: {queue: [frame...], pos, tiles (after queue[pos]), end (tiles after the last frame)}
let lastJump = 0;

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

function updateUrl() {
    const q = new URLSearchParams();
    if (RUN) q.set("run", RUN);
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

// hybrid runs (PPO choosing among the 5 moves and N skills): actions from n_primitive on are skills, named "id@vN"
function nPrimitive() { return SNAP?.hybrid ? SNAP.hybrid.n_primitive : Infinity; }
function isSkill(a) { return a >= nPrimitive(); }
function clip(text, max) { return text.length > max ? text.slice(0, max - 1) + "…" : text; }
// a skill's readable name from the manifest ("first_neighbour"), else its action name ("skill_001@v1")
function skillLabel(a, actions) { return SNAP?.hybrid?.skill_names?.[a - nPrimitive()] || actions[a] || "?"; }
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
    return `⚙ ${skillName(env.action, actions, max)}${move}`;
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
    if (big) rows.push(["Episode steps", fmt.int(env.episode_steps)], ["Deaths (all episodes)", fmt.int(env.deaths)],
                       ["Episodes finished", fmt.int(env.episodes_done)], ["Levels cleared", fmt.int(env.levels_cleared)],
                       ["Best score", fmt.int(env.best_score)], ["Last score", fmt.int(env.last_score)],
                       ["Value estimate", fmt.num(env.value, 2)]);
    if (big && SNAP?.hybrid) rows.push(["Skill steps this episode", fmt.int(env.episode_skill_steps)]);
    return el("div", { class: "env-info" + (big ? " big" : "") }, rows.map(([k, v]) => el("div", {}, el("span", {}, k), el("b", {}, v))));
}

// one line for compact cards: score, lives, level, pellets and the chosen action
function miniLine(env, actions) {
    const p = env.probs ? env.probs[env.action] : env.p, skill = isSkill(env.action);
    return [el("span", {}, el("b", {}, fmt.int(env.score)), " pts"), el("span", { title: "lives" }, lives(env.lives)),
            el("span", {}, "L", el("b", {}, env.level + 1)), el("span", {}, el("b", {}, fmt.int(env.episode_pellets)), " pellets"),
            el("span", { class: "act" + (skill ? " skill" : ""),
                         title: (skill ? `skill ${actionTitle(env.action, actions)}` : "chosen action") + " and its probability" },
               `${chosenText(env, actions, 12)}${p === null || p === undefined ? "" : " " + (100 * p).toFixed(0) + "%"}`)];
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

function buildPicks(n) {
    $("game-picks").replaceChildren(...Array.from({ length: n }, (_, i) =>
        el("button", { class: "small chip-btn", type: "button", "data-index": i, title: "Show or hide this game",
                       onclick: () => togglePick(i) }, `Game ${i + 1}`)));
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
    b.head.replaceChildren(el("b", {}, `Game ${i + 1}`),
        el("span", {}, el("span", { class: "long" }, "episode "), el("span", { class: "short" }, "ep "), env.episode),
        el("span", { class: "value", title: "value estimate" }, env.value === null ? "" : `V ${fmt.num(env.value, 2)}`));
    b.mini.replaceChildren(...miniLine(env, SNAP.actions));
    b.info.replaceChildren(envInfo(env, false));
    b.probs.replaceChildren(probBars(env, SNAP.actions));
}

// ---- playback ------------------------------------------------------------------------------------------------------
// A trail frame (skillforge/live.py FRAME_FIELDS): [t, px, py, pdir, 4 x (gx, gy, gdir, gstate, gfrightened), score,
// lives, level, episode, episode_steps, episode_pellets, action, p, value, changes, move]; changes = [[row*28+col, old,
// new]]; action is the policy's choice (a skill in a hybrid run when >= n_primitive), move the primitive move executed.

function speed() { return $("speed").value === "max" ? null : Number($("speed").value); }

function flatTiles(rows) {
    const t = new Int8Array(31 * 28);
    rows.forEach((row, r) => { for (let c = 0; c < 28; c++) t[r * 28 + c] = row.charCodeAt(c) - 48; });
    return t;
}

// the snapshot's own frame (Max speed, or runs written before trails existed)
function latestView(i) {
    const env = SNAP?.envs[i];
    if (!env) return null;
    env.flat ??= flatTiles(env.tiles);
    const last = env.trail?.length ? env.trail[env.trail.length - 1] : null;
    return { ...env, tiles: env.flat, move: last ? last[34] : env.action };
}

// what board i shows now: the playback frame below Max speed, else the latest snapshot
function view(i) {
    const p = players[i], latest = latestView(i);
    if (speed() === null || !p || p.pos < 0 || !p.queue.length) return latest;
    const f = p.queue[p.pos];
    return { ...latest, tiles: p.tiles, pacman: [f[1], f[2], f[3]],
             ghosts: [0, 1, 2, 3].map((g) => f.slice(4 + 5 * g, 9 + 5 * g)),
             score: f[24], lives: f[25], level: f[26], episode: f[27], episode_steps: f[28], episode_pellets: f[29],
             action: f[30], p: f[31], value: f[32], move: f[34], probs: null, mask: null, t: f[0] };
}

// tiles after queue[k]: undo, from the last frame back, every change made after frame k
function tilesAt(p, k) {
    const t = p.end.slice();
    for (let j = p.queue.length - 1; j > k; j--) for (const [idx, old] of p.queue[j][33]) t[idx] = old;
    return t;
}

// add a snapshot's trails to the players (consecutive snapshots overlap; frames already queued are skipped)
function ingest(snap) {
    snap.envs.forEach((env, i) => {
        const p = (players[i] ??= { queue: [], pos: -1, tiles: null, end: null });
        const trail = env.trail || [];
        const last = p.queue.length ? p.queue[p.queue.length - 1][0] : 0;
        const fresh = trail.filter((f) => f[0] > last);
        p.end = flatTiles(env.tiles);                  // tiles after the snapshot's last frame
        if (!fresh.length) return;
        if (!p.queue.length || fresh[0][0] !== last + 1) {
            p.queue = fresh;                           // first data, or a gap (snapshots missed): start over
            p.pos = 0;
            p.tiles = tilesAt(p, 0);
            return;
        }
        p.queue.push(...fresh);
        if (p.pos > KEEP_FRAMES) { p.queue.splice(0, p.pos - 50); p.pos = 50; }
        if (p.queue.length > KEEP_FRAMES * 2) jumpToLatest(p, 0);   // far behind (e.g. a hidden tab): skip ahead
    });
}

function jumpToLatest(p, leadFrames) {
    const k = Math.max(p.pos, p.queue.length - 1 - leadFrames);
    if (k === p.pos) return;
    p.pos = k;
    p.tiles = tilesAt(p, k);
    p.queue.splice(0, Math.max(0, k - 50));            // keep a little history only
    p.pos = Math.min(k, 50);
}

function step(p) {
    if (p.pos + 1 >= p.queue.length) return false;     // caught up: wait for the next snapshot
    p.pos++;
    for (const [idx, , val] of p.queue[p.pos][33]) p.tiles[idx] = val;
    return true;
}

let lastTick = performance.now(), budget = 0, lastText = 0;
function tick(now) {
    const dt = Math.min(now - lastTick, 2000);          // browsers slow animation in background tabs: keep real time
    lastTick = now;
    const sp = speed();
    if (sp !== null && SNAP && !$("paused").checked && players.length) {
        budget += dt / 1000 * sp * STEPS_PER_S;
        const n = Math.floor(budget);
        budget -= n;
        const moved = new Set();
        players.forEach((p, i) => { for (let k = 0; k < n; k++) if (step(p)) moved.add(i); });
        if (now - lastJump > STRETCH_S * 1000) {      // end of a stretch: catch up with training
            lastJump = now;
            const lead = Math.round(STRETCH_S * sp * STEPS_PER_S);
            players.forEach((p, i) => { const before = p.pos; jumpToLatest(p, lead); if (p.pos !== before) moved.add(i); });
        }
        if (moved.size) {
            // canvases every frame; text and bars at most 15 times per second (cheaper, and readable)
            const text = now - lastText > 66;
            if (text) lastText = now;
            for (const i of moved) {
                if (!isShown(i)) continue;
                if (text) renderBoard(i);
                else { const b = boards[i], env = view(i); if (b && env) drawBoard(b.canvas, env, Math.max(1, b.canvas.clientWidth / MAZE_W)); }
            }
            if (zoomIndex !== null && moved.has(zoomIndex) && text) renderZoom();
        }
        // how far the shown moment trails training, in real seconds (each game makes fps / n_envs steps per second)
        const behind = players.length ? Math.max(...players.map((p) => p.queue.length - 1 - p.pos)) : 0;
        const rate = SNAP.fps && SNAP.envs.length ? SNAP.fps / SNAP.envs.length : null;
        const waiting = shownIndices().every((i) => !players[i] || players[i].pos + 1 >= players[i].queue.length);
        $("play-note").textContent = !players.some((p) => p.queue.length) ? "no move-by-move data in this run (trained before it existed)"
            : SNAP.finished ? "training finished: its last moves were shown; choose Max to see the final state"
            : waiting ? "caught up: waiting for training (it pauses to update the network and to evaluate)"
            : rate ? `${fmt.num(behind / rate, 1)} s behind training · jumps ahead every ${STRETCH_S} s` : "";
    } else {
        $("play-note").textContent = "";
    }
    requestAnimationFrame(tick);
}
requestAnimationFrame(tick);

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
    const header = document.querySelector("header.top").offsetHeight;
    const top = root.getBoundingClientRect().top + window.scrollY;        // position with the page scrolled to the top
    let height = window.innerHeight - top - 12;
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
    $("zoom-title").textContent = `Game ${zoomIndex + 1} · episode ${env.episode}`;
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
    $("curve-note").textContent = eps.length ? `last ${eps.length} finished training episodes (all games)` : "";
    if (!eps.length) { $("curve").innerHTML = "<div class='empty'>No training episode has finished yet.</div>"; return; }
    const raw = eps.map((e) => ({ x: e[0], y: e[1], label: `score ${e[1]} · ${e[2]} level(s) · ${e[3]} steps` }));
    const avg = eps.map((e, i) => ({ x: e[0], y: mean(eps.slice(Math.max(0, i - 19), i + 1).map((r) => r[1])) }));
    $("curve").innerHTML = "";
    lineChart($("curve"), {
        title: "Game score per training episode", sub: "each point is one finished episode; the line is the mean of the last 20",
        height: 220, min: 0, xMax: s.total_timesteps, format: (v) => fmt.int(v),
        series: [{ name: "episode score", color: "#9aa6c2", points: raw }, { name: "mean of last 20", color: RUN_COLORS[0], points: avg }],
    });
}

// ---- polling -------------------------------------------------------------------------------------------------------

async function loadRuns() {
    let runs = [];
    try { runs = (await api("live")).runs; } catch (e) { $("server-status").textContent = "server unreachable"; return runs; }
    const sel = $("run"), keep = sel.value;
    sel.replaceChildren(...runs.map((r) => el("option", { value: r.name }, `${r.name} · ${r.status}`)));
    const want = new URLSearchParams(location.search).get("run");
    const running = runs.find((r) => r.status === "running");
    const pick = ($("follow").checked && running) ? running.name
        : runs.some((r) => r.name === keep) ? keep : runs.some((r) => r.name === want) ? want : runs[0]?.name;
    if (pick) sel.value = pick;
    $("empty").style.display = runs.length ? "none" : "";
    $("summary").style.display = runs.length ? "" : "none";
    $("empty").innerHTML = "No run has a live view yet. Start one from the <a href='/'>Lab</a> (live view is on by default) or with " +
                           "<code>python -m skillforge.train --live</code>.";
    if (pick !== RUN) selectRun(pick || null);
    return runs;
}

function selectRun(name) {
    RUN = name; SNAP = null; lastWritten = null; lastCurve = 0; players = [];
    $("skills-panel").hidden = true;
    closeZoom();
    $("boards").innerHTML = ""; boards = [];
    updateUrl();
    schedule(0);
}

function schedule(ms) { clearTimeout(pollTimer); pollTimer = setTimeout(poll, ms); }

async function poll() {
    if (!RUN) return schedule(IDLE_MS);
    if ($("paused").checked || document.hidden) return schedule(250);
    let data;
    try { data = await api(`live/${encodeURIComponent(RUN)}`); }
    catch (e) { $("server-status").textContent = e.message; return schedule(IDLE_MS); }
    $("server-status").textContent = data.age === null ? "" : `snapshot ${fmt.num(data.age, 1)} s old`;
    const s = data.snapshot;
    renderSummary(data);
    if (s.written !== lastWritten) {
        lastWritten = s.written;
        SNAP = s;
        ingest(s);
        if (speed() === null || boards.length !== s.envs.length) renderBoards(s);   // below Max the player draws
        if (performance.now() - lastCurve > CURVE_MS || s.finished) { lastCurve = performance.now(); renderCurve(s); renderSkills(s); }
    }
    const active = data.status === "running" && !s.finished;
    // below Max, poll twice as often: snapshots overlap by one, so a gap needs two missed in a row
    schedule(active ? (speed() === null ? POLL_MS : POLL_MS / 2) : IDLE_MS);
}

$("run").addEventListener("change", () => { $("follow").checked = false; selectRun($("run").value); });
$("follow").addEventListener("change", loadRuns);
$("games-all").addEventListener("click", () => setShown(null));
$("games-none").addEventListener("click", () => setShown(new Set()));
{
    const saved = localStorage.getItem(STORE + "speed");
    if (saved !== null && [...$("speed").options].some((o) => o.value === saved)) $("speed").value = saved;
    $("speed").addEventListener("change", () => {
        localStorage.setItem(STORE + "speed", $("speed").value);
        lastJump = 0;                                  // start the new speed from the latest moment
        if (SNAP) renderBoards(SNAP);
    });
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
loadRuns();
setInterval(loadRuns, 3000);                   // pick up new runs and follow the running job
