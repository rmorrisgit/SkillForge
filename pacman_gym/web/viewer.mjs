// The SkillForge replay viewer: pathfinding baseline, replay playback (verified in WASM), Activity panel, heatmap overlay.
// ONE implementation, loaded by two pages:
//   pacman_gym/web/index.html        the standalone page (the site root, also when the Lab serves it)
//   lab/static/replay.html           the Lab's Replay page (same module, inside the Lab's header and navigation)
// Both put <div id="viewer-root"></div> on the page and load this module; the markup below is mounted into it. Files are located
// relative to this module (pacman_wasm.js, replay.mjs, activity.mjs, pacman_core.wasm, replays/), so the page's own URL does not matter.
// The page's <body> carries the dataset flags the browser checks read (replayVerified, replayEnd, activity..., replayList ...).
import { loadPacman, ROWS, COLS, ACTIONS } from "./pacman_wasm.js";
import { createPlayer, verifyReplay, FORMAT } from "./replay.mjs";
import { analyzeReplay, feedEntries, visibleCount, summaryAt, actionLabel, moveSummary, ARROWS, replayVariant } from "./activity.mjs";

const VIEWER_MARKUP = `
<div id="tabs"><button id="mode-baseline">Pathfinding baseline</button> <button id="mode-replay">Replays</button></div>
<div id="hud">loading...</div>
<div id="main">
<aside id="replays" hidden aria-label="Recorded replays">
  <div id="rl-head"><b>Replays</b> <span id="rl-count"></span></div>
  <div id="replay-list" role="listbox" aria-label="Recorded replays"></div>
  <div id="replay-pick">
    <!-- the selection model behind the list (value = the listed file; set it and dispatch "change" to load another listed replay) -->
    <select id="replay-select" hidden aria-hidden="true" tabindex="-1"></select>
    <label class="dim">open a replay file <input id="replay-file" type="file" accept=".json"></label>
    <div id="rl-opened" class="dim" hidden></div>
  </div>
</aside>
<div id="stage">
<canvas id="c" width="224" height="248"></canvas>
<div id="baseline-panel">Pathfinding baseline driving pacman_core.wasm. Each step holds an action for 4 ticks (15 steps/s at real-time speed).
  <label><input id="fast" type="checkbox"> 10x speed</label></div>
<div id="replay-panel" hidden>
  <div id="probs-box">
    <div id="replay-action"></div>
    <div id="probs"></div>
    <div id="replay-skill" class="dim"></div>
  </div>
  <div id="controls">
    <button id="play">Play</button> <button id="restart">Restart</button>
    speed <select id="speed">
      <option value="0.25">0.25x</option><option value="0.5">0.5x</option><option value="1" selected>1x</option>
      <option value="2">2x</option><option value="4">4x</option><option value="10">10x</option><option value="20">20x</option>
    </select> <span class="dim">(1x = real time, 15 steps/s)</span>
  </div>
  <div><input id="timeline" type="range" min="0" max="0" value="0"></div>
  <div id="heat-row" hidden><label><input id="heat-on" type="checkbox"> heatmap overlay</label>
    <select id="heat-layer"></select>
    <!-- the heatmaps of the replay's own run only; it starts on the replay's own model (HeatOverlay.pick) and is hidden when the run has none -->
    <select id="heat-file" aria-label="Heatmap of this run" hidden></select>
    <div id="heat-name" class="dim" aria-live="polite"></div>
    <div><span id="heat-legend" class="dim"></span> <span id="heat-note" class="dim"></span></div></div>
  <div id="replay-meta" class="dim"></div>
  <div id="replay-extra" class="dim"></div>
  <div id="replay-verify" class="dim"></div>
  <div id="replay-result"></div>
</div>
</div>
<aside id="activity" hidden aria-label="Replay activity">
  <div id="act-head"><b>Activity</b> <button id="act-toggle" aria-expanded="true" title="Collapse or expand the activity panel">hide</button></div>
  <div id="act-body">
    <details id="act-about"><summary id="act-info-line"></summary><div id="act-info"></div></details>
    <div id="act-summary"></div>
    <div id="act-modes" role="tablist">
      <button id="act-mode-moves" data-mode="moves" role="tab" title="the chosen moves, with repeats grouped">Moves</button>
      <button id="act-mode-moments" data-mode="moments" role="tab">Key moments</button>
      <button id="act-mode-skills" data-mode="skills" role="tab">Skills</button>
    </div>
    <div id="act-note"></div>
    <div id="act-feed" tabindex="-1"><button id="act-earlier" hidden>show earlier entries</button><div id="act-rows"></div><div id="act-empty" class="afoot"></div><button id="act-latest" hidden>jump to latest</button></div>
  </div>
</aside>
</div>
`;
const root = document.getElementById("viewer-root");
root.innerHTML = VIEWER_MARKUP;

const wasm = await (await fetch(new URL("pacman_core.wasm", import.meta.url))).arrayBuffer();     // beside this file, on whichever page loads it
const game = await loadPacman(wasm);          // pathfinding baseline
const rgame = await loadPacman(wasm);         // replay playback
const vgame = await loadPacman(wasm);         // whole-replay verification, independent of playback
const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");
const hud = document.getElementById("hud");
const $ = (id) => document.getElementById(id);
const GHOST_COLORS = ["#f00", "#fbb", "#0ff", "#fb5"];
const BONUS_COLOR = "#0f8";
const STEP_MS = 1000 / 15;
const REPLAY_DIR = new URL("replays/", import.meta.url).href;   // pacman_gym/web/replays/index.json lists the replays
let obs = game.reset(), done = false, games = 1, best = 0, acc = 0, last = performance.now();
// the standalone page opens on the pathfinding baseline unless ?mode=replay; the Lab's Replay page (data-default-mode="replay") opens on replays
const wantMode = new URLSearchParams(location.search).get("mode");
let mode = wantMode === "replay" || (wantMode !== "baseline" && root.dataset.defaultMode === "replay") ? "replay" : "baseline";

function draw(o, overlay = null) {
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, 224, 248);
    if (overlay) HeatOverlay.draw(ctx, overlay);   // heatmap on the floor: walls, pellets and sprites go on top (tile rows = maze rows)
    for (let y = 0; y < ROWS; y++) {
        for (let x = 0; x < COLS; x++) {
            const t = o.tiles[y * COLS + x];
            if (t === 1) { ctx.fillStyle = "#22d"; ctx.fillRect(x * 8 + 1, y * 8 + 1, 6, 6); }
            else if (t === 2) { ctx.fillStyle = "#fcb"; ctx.fillRect(x * 8 + 3, y * 8 + 3, 2, 2); }
            else if (t === 3) { ctx.fillStyle = "#fcb"; ctx.beginPath(); ctx.arc(x * 8 + 4, y * 8 + 4, 3, 0, 7); ctx.fill(); }
            else if (t === 4) { ctx.fillStyle = "#fbf"; ctx.fillRect(x * 8, y * 8 + 3, 8, 2); }
        }
    }
    // bonus item: generic diamond at the game's fixed bonus position (centre pixel 112,164; tile 14,20)
    if (o.fruitActive) {
        const bx = 112, by = 164 - 24;
        ctx.fillStyle = BONUS_COLOR; ctx.beginPath();
        ctx.moveTo(bx, by - 5); ctx.lineTo(bx + 5, by); ctx.lineTo(bx, by + 5); ctx.lineTo(bx - 5, by); ctx.fill();
    }
    canvas.dataset.bonusActive = o.fruitActive ? "1" : "0";  // exposed for automated checks
    const circle = (x, y, color) => { ctx.fillStyle = color; ctx.beginPath(); ctx.arc(x, y - 24, 6, 0, 7); ctx.fill(); };
    o.ghosts.forEach((g, i) => circle(g.x, g.y, g.state === 4 ? "#fff" : g.frightened ? "#22f" : GHOST_COLORS[i]));
    circle(o.pacman.x, o.pacman.y, "#ff0");
}

function drawBaseline() {
    draw(obs);
    hud.textContent = `game ${games}  score ${obs.score}  lives ${obs.lives}  level ${obs.level + 1}  ` +
        `dots ${obs.dotsEaten}/244  best ${best}` + (done ? "  GAME OVER" : "");
}

// ---- replays -------------------------------------------------------------------------------------------------
let replay = null, player = null, playing = false, ends = 0;

function pelletsLeft(o) { let n = 0; for (const t of o.tiles) n += t === 2 || t === 3; return n; }

// hybrid recordings keep the executed primitive actions in `actions` and the policy's own choice (a move or a skill) in hybrid.selected
const hy = () => (replay && replay.hybrid) || null;
const actionName = (a) => { const m = hy() && hy().action_map; return (m && m[a]) || ACTIONS[a] || String(a); };
const isSkill = (a) => a >= ACTIONS.length;

// ---- activity panel ------------------------------------------------------------------------------------------------
// The whole activity log of the loaded replay is computed once (activity.mjs); the panel only shows the entries the replay has
// reached (entry.k <= player.k), so seeking, restarting and any playback speed give the same feed.
let analysis = null, analysisError = "", loadToken = 0, feedMode = "moves", actStick = true;
const ROW_WINDOW = 300;                         // rows kept in the page; older ones are fetched with "show earlier entries"
const feed = { mode: null, analysis: null, start: 0, end: 0, latest: null };
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
const pct = (p) => `${(p * 100).toFixed(p > 0 && p < 0.1 ? 1 : 0)}%`;
const arrow = (a) => (a < ARROWS.length ? ARROWS[a] : "◆");
const MOVE_ARROW = { up: "▲", down: "▼", left: "◀", right: "▶" };

function eventRow(e) {
    const row = el("div", `arow event ${e.type}`);
    row.append(el("span", "t", `${e.tick !== undefined ? tickText(e.tick) : ""} · step ${e.k}  `), el("b", "", e.label ?? ""), ` ${e.text}`, el("span", "src", e.source));
    return row;
}
function tickText(t) { const s = t / 60, m = Math.floor(s / 60); return `${m}:${(s - m * 60).toFixed(1).padStart(4, "0")}`; }

function skillRow(s, A) {
    const row = el("div", "arow skill");
    if (s.subtype === "selected") {
        row.append(el("span", "t", `step ${s.k}  `), el("span", "sel", s.skill.label), el("span", "pp", s.p !== null ? `  ${pct(s.p)}` : ""),
            el("span", "chip skill", s.continuing ? `still running, step ${s.decision.optionStep + 1}` : s.newStreak ? (s.decision.optionStep === 0 ? "started by the policy" : "selected")
                : `re-selected ×${s.runLength}`),
            el("div", "exec", `skill executed ${arrow(s.executed)} ${actionLabel(A, s.executed)}`));
        row.lastChild.append(el("span", "src", "recorded"));
    } else {
        const acts = s.actions.map((x) => `${x.action}${x.count > 1 ? "×" + x.count : ""}`).join(" ");
        const option = A.decisions.some((d) => d.optionStep !== null);       // multi-step recording: one row per execution, with its recorded end
        row.append(el("span", "t", `steps ${s.startStep}–${s.endStep}  `), el("span", "sel", s.skill.label),
            el("span", "chip", option ? `ran ${s.length} step${s.length === 1 ? "" : "s"}` : `run of ${s.length}`),
            el("div", "exec", (option ? `execution ended (${s.reason}): ${acts}` : `consecutive selections ended: ${acts}`) +
                (s.next ? `; next decision: ${s.next.label}` : option ? "" : `; ${s.reason}`)));
        row.lastChild.append(el("span", "src", option ? "recorded" : "reconstructed from the recorded selections"));
    }
    return row;
}

// Moves view: one line per move, shown as of position k (a move still in progress shows only the steps played so far).
// Wording never claims a movement that did not happen: a requested direction that Pac-Man did not take is marked as such.
function moveRow(m, A, k) {
    const s = moveSummary(A, m, k), dirArrow = (dir) => MOVE_ARROW[dir] ?? "";
    const row = el("div", `arow move ${m.type}` + (m.type === "skill" ? " skill" : "") + (s.outcome === "blocked" || s.outcome === "not_taken" ? " weak" : ""));
    const main = el("span", "main");                 // kept on one line; only the notes after it wrap
    main.append(el("span", "t", s.time), " ", el("span", "sel", `${arrow(s.selected)} ${actionLabel(A, s.selected)}`));
    if (s.p !== null) main.append(" ", el("span", "pp", pct(s.p)));
    if (s.chosen > 1) main.append(el("span", "n", `×${s.chosen}`));
    row.append(main);
    let note = "";
    if (m.type === "direction") {
        note = s.outcome === "blocked" ? "blocked"
            : s.outcome === "not_taken" ? `not taken, kept ${dirArrow(s.lastOtherDir)}`
            : s.outcome === "delayed" ? `taken after ${s.delay}`
            : s.outcome === "partly" ? `taken ${s.taken}/${s.chosen - s.reset}` : "";
    } else if (m.type === "noop") {
        note = s.outcome === "stopped" ? "stood still" : s.outcome === "partly_stopped" ? `stood still on ${s.stopped}` : "kept moving";
    } else {
        note = "ran " + s.executed.map((x) => `${arrow(x.action)}${x.count > 1 ? "×" + x.count : ""}`).join(" ");
    }
    if (note) row.append(el("span", "note", note));
    if (s.routineNoops) row.append(el("span", "note", `+${s.routineNoops} noop`));
    const pr = s.pMin !== null && s.chosen > 1 ? `; probability ${pct(s.pMin)}–${pct(s.pMax)} over the ${s.chosen} choices` : "";
    const how = { blocked: "Pac-Man did not move on any of these steps", not_taken: `Pac-Man did not turn ${actionLabel(A, s.selected)}; he kept moving ${s.lastOtherDir}`,
        delayed: `Pac-Man kept going for ${s.delay} step${s.delay === 1 ? "" : "s"}, then moved ${actionLabel(A, s.selected)}`,
        partly: `Pac-Man moved ${actionLabel(A, s.selected)} on ${s.taken} of ${s.chosen - s.reset} steps` }[s.outcome];
    row.title = `steps ${s.step}–${s.endStep}: the policy chose ${actionLabel(A, s.selected)} ${s.chosen}×` +
        (s.p !== null ? ` (recorded probability ${pct(s.p)} at step ${s.step}${pr})` : " (probabilities not recorded)") +
        (s.routineNoops ? `; ${s.routineNoops} routine noop decision${s.routineNoops > 1 ? "s" : ""} while Pac-Man kept moving` : "") +
        (how ? `. ${how}` : "") + `. Movement reconstructed from the game state. Click to go to step ${s.step}.`;
    row.dataset.rk = String(s.endStep);
    return row;
}

function compactEventRow(e) {
    const row = el("div", `arow event compact ${e.type}`);
    row.append(el("span", "t", e.tick !== undefined ? tickText(e.tick) : ""), " ", el("b", "", e.text));
    row.title = `step ${e.k}: ${e.label} (${e.source === "recorded" ? "recorded outcome" : "reconstructed from the game state"}). Click to go there.`;
    return row;
}

function makeRow(entry, A, k) {
    const row = entry.kind === "move" ? moveRow(entry, A, k)
        : entry.kind === "event" ? (feed.mode === "moves" ? compactEventRow(entry) : eventRow(entry)) : skillRow(entry, A);
    row.dataset.k = String(entry.k);
    row._entry = entry;
    row.tabIndex = 0; row.setAttribute("role", "button");
    if (!row.title) row.title = `go to step ${entry.k}`;
    return row;
}

// A move row shows the move as of the position; re-render it when the part played changed (only the newest move can be in progress).
function refreshRow(row, A, k) {
    const e = row?._entry;
    if (!e || e.kind !== "move" || !row.isConnected) return row;
    if (row.dataset.rk === String(Math.min(e.i1, k - 1) + 1)) return row;
    const fresh = makeRow(e, A, k);
    row.replaceWith(fresh);
    return fresh;
}

function seekTo(k) {                             // used by activity entries: jump there and pause, like scrubbing the timeline
    if (!player) return;
    player.seek(k); playing = false; acc = 0;
    drawReplay();
    if (player.k === player.n) reachedEnd();
}

function resetFeed() {
    $("act-rows").replaceChildren();
    Object.assign(feed, { mode: null, analysis: null, start: 0, end: 0, latest: null, prevLast: null, expanded: false });
    actStick = true;
}

function renderInfo() {
    const A = analysis, box = $("act-info");
    box.replaceChildren();
    const line = (t, cls) => box.append(el("div", cls, t));
    if (!A) {
        const msg = analysisError || (player ? "analysing the replay…" : "no replay loaded");
        line(msg, analysisError ? "bad" : ""); $("act-info-line").textContent = msg; return;
    }
    line(A.deterministic === null ? "evaluation: deterministic or sampled is not recorded in this file"
        : A.deterministic ? "evaluation: deterministic (argmax of the policy)" : "evaluation: stochastic (actions sampled from the policy)");
    line(!A.hasProbs ? "action probabilities: not recorded in this file"
        : "action probabilities: recorded, the distribution the action was chosen from" + (A.hasMask ? " (masked)" : ""));
    line(A.hasMask ? "action mask: recorded for every decision"
        : A.maskMode && A.maskMode !== "none" ? `action mask: this run used "${A.maskMode}" masking; the per-step mask is not recorded in this file`
        : A.maskMode === "none" ? "action mask: none (all actions available)" : "action mask: not recorded");
    line(`${A.n} policy decisions` + (A.noopStart ? `, after a no-op start of ${A.noopStart} steps (not decisions)` : ""));
    line("Moves and gameplay events are reconstructed by replaying the recorded actions on the engine; the chosen actions, their probabilities, the mask and skill selections are recorded.");
    for (const note of A.notes) line(note, "bad");
    // one-line summary shown while the details are closed
    $("act-info-line").textContent = [A.deterministic === null ? "eval mode not recorded" : A.deterministic ? "deterministic" : "sampled",
        A.hasProbs ? "probabilities recorded" : "no probabilities", A.hasMask ? "mask recorded" : "mask not recorded",
        replay ? replayVariant(replay).label : (A.isHybrid ? "hybrid" : null)].filter(Boolean).join(" · ") + (A.notes.length ? " · telemetry problems" : "");
}

function renderSummary(k) {
    const A = analysis, box = $("act-summary");
    box.replaceChildren();
    if (!A) return;
    const s = summaryAt(A, k);
    const cell = (label, value, title) => { const c = el("div", "", ""); c.append(el("div", "k", label), el("div", "v", value)); if (title) c.title = title; box.append(c); };
    cell("decisions", String(s.decisions), "policy decisions played so far (the no-op start is not counted)");
    if (s.hybrid) {                                  // for a standard replay every decision is primitive, so the count would repeat "decisions"
        cell("primitive", String(s.primitive), "decisions that chose a primitive action");
        cell("skills", String(s.skill), "decisions that chose a skill");
        cell("skill % decisions", s.skillDecisionPct === null ? "–" : `${s.skillDecisionPct.toFixed(1)}%`, "share of policy decisions that selected a skill");
        cell("skill % env steps", s.skillStepPct === null ? "–" : `${s.skillStepPct.toFixed(1)}%`,
            `share of environment steps executed by a skill (one decision covers ${A.stepsPerSelection} step${A.stepsPerSelection === 1 ? "" : "s"}, so the two shares match here)`);
    }
    cell("pellets", String(s.pellets), "pellets collected by the decisions so far, reconstructed from the game state" + (A.startPellets ? ` (${A.startPellets} more were eaten during the no-op start)` : ""));
    cell("lives lost", String(s.livesLost), "reconstructed from the game state");
}

function setModeButtons() {
    const A = analysis;
    for (const b of document.querySelectorAll("#act-modes button")) {
        const m = b.dataset.mode, off = m === "skills" && !(A && A.isHybrid);
        b.disabled = off || !A; b.classList.toggle("active", m === feedMode);
        b.title = off ? "only hybrid replays carry skill telemetry" : "";
    }
    $("act-note").textContent = feedMode === "skills" && A?.isHybrid
        ? "A skill runs for one environment step; the policy decides again at every step. Runs of repeated selections are reconstructed from the recorded choices; skill commitment and termination are not recorded and do not exist in this setup."
        : feedMode === "moves" ? "Repeated choices are grouped (×n); the probability is the first choice's. Noops while Pac-Man keeps moving are counted inside the move. Hover a row for details."
        : feedMode === "moments" ? "Pellet-by-pellet collection is not listed; see the summary."
        : "";
}

function renderFeed(k) {
    const A = analysis, rows = $("act-rows"), box = $("act-feed");
    if (!A) { if (feed.analysis !== null || feed.end) resetFeed(); $("act-empty").textContent = ""; return; }
    if (feedMode === "skills" && !A.isHybrid) feedMode = "moves";
    if (feed.analysis !== A || feed.mode !== feedMode) { resetFeed(); feed.analysis = A; feed.mode = feedMode; }
    const entries = feedEntries(A, feedMode), count = visibleCount(entries, k);
    const before = rows.childElementCount;
    // The rows shown depend only on the position: the latest ROW_WINDOW entries up to it (more only after "show earlier entries"
    // or while the user reads further back), however the position was reached.
    const target = Math.max(0, count - ROW_WINDOW);
    if (count < feed.start || count - feed.end > ROW_WINDOW) { rows.replaceChildren(); feed.start = feed.end = target; }
    while (feed.end > count) { rows.lastChild.remove(); feed.end--; }          // seeking back: drop the rows of the future
    while (feed.end < count) { rows.append(makeRow(entries[feed.end], A, k)); feed.end++; }
    if (actStick && !feed.expanded) while (feed.start < target) { rows.firstChild.remove(); feed.start++; }
    if (feed.start > target) {                   // after seeking back, refill the earlier rows of the window
        const h = box.scrollHeight;
        rows.prepend(...entries.slice(target, feed.start).map((e) => makeRow(e, A, k)));
        feed.start = target;
        if (!actStick) box.scrollTop += box.scrollHeight - h;
    }
    // the move that was newest at the last render may have finished since, and the newest one may have grown or shrunk
    refreshRow(feed.prevLast, A, k);
    const last = refreshRow(rows.lastChild, A, k);
    feed.prevLast = last;
    // highlight the newest entry: the move or event the replay is at
    if (feed.latest) feed.latest.classList.remove("latest");
    feed.latest = last && (feed.mode === "moves" || Number(last.dataset.k) === k) ? last : null;
    feed.latest?.classList.add("latest");
    $("act-earlier").hidden = feed.start === 0;
    $("act-empty").textContent = count === 0 ? (entries.length === 0 ? "nothing of this kind in this replay" : "nothing yet: entries appear as the replay reaches them") : "";
    if (actStick && rows.childElementCount !== before) box.scrollTop = box.scrollHeight;
    $("act-latest").hidden = actStick || count === 0;
    document.body.dataset.activityMode = feedMode;
    document.body.dataset.activityShown = String(count);
    document.body.dataset.activityRows = String(rows.childElementCount);
    document.body.dataset.activityTotal = String(entries.length);
}

let renderedK = -1, renderedAnalysis = null, renderedMode = null;
function renderActivity() {
    const panel = $("activity");
    if (mode !== "replay") return;
    const k = player ? player.k : 0;
    if (renderedAnalysis !== analysis) { renderedAnalysis = analysis; renderedK = -1; renderInfo(); setModeButtons(); }
    if (renderedK !== k || renderedMode !== feedMode) {
        renderedK = k; renderedMode = feedMode;
        renderSummary(k);
        if (!panel.classList.contains("collapsed")) renderFeed(k);
        document.body.dataset.activityK = String(k);
    }
}

$("act-modes").addEventListener("click", (ev) => {
    const b = ev.target.closest("button[data-mode]");
    if (!b || b.disabled) return;
    feedMode = b.dataset.mode; setModeButtons(); renderedK = -1; actStick = true; renderActivity();
});
$("act-toggle").addEventListener("click", () => {
    const collapsed = $("activity").classList.toggle("collapsed");
    $("act-toggle").textContent = collapsed ? "show" : "hide";
    $("act-toggle").setAttribute("aria-expanded", String(!collapsed));
    try { localStorage.setItem("skillforge.activity.collapsed", collapsed ? "1" : "0"); } catch { /* storage may be unavailable */ }
    renderedK = -1; renderActivity();
});
try { if (localStorage.getItem("skillforge.activity.collapsed") === "1") { $("activity").classList.add("collapsed"); $("act-toggle").textContent = "show"; $("act-toggle").setAttribute("aria-expanded", "false"); } } catch { /* ignore */ }
$("act-feed").addEventListener("scroll", () => {
    const box = $("act-feed");
    actStick = box.scrollHeight - box.scrollTop - box.clientHeight < 30;         // following the latest entry until the user scrolls back
    $("act-latest").hidden = actStick || feed.end === 0;
});
$("act-latest").addEventListener("click", () => { actStick = true; feed.expanded = false; renderedK = -1; renderActivity(); const box = $("act-feed"); box.scrollTop = box.scrollHeight; $("act-latest").hidden = true; });
$("act-earlier").addEventListener("click", () => {
    if (!analysis || feed.start === 0) return;
    const entries = feedEntries(analysis, feedMode), box = $("act-feed"), rows = $("act-rows"), h = box.scrollHeight;
    const from = Math.max(0, feed.start - ROW_WINDOW);
    rows.prepend(...entries.slice(from, feed.start).map((e) => makeRow(e, analysis, player ? player.k : 0)));
    feed.start = from; feed.expanded = true;
    box.scrollTop += box.scrollHeight - h;
    $("act-earlier").hidden = feed.start === 0;
});
$("act-rows").addEventListener("click", (ev) => { const r = ev.target.closest(".arow"); if (r) seekTo(Number(r.dataset.k)); });
$("act-rows").addEventListener("keydown", (ev) => {
    if (ev.key !== "Enter" && ev.key !== " ") return;
    const r = ev.target.closest(".arow");
    if (r) { ev.preventDefault(); seekTo(Number(r.dataset.k)); }
});

function drawReplay() {
    if (!player) { hud.textContent = "no replay loaded"; renderActivity(); return; }
    const o = player.obs;
    draw(o, heat?.current());
    renderActivity();
    hud.textContent = `step ${player.k}/${player.n}  score ${o.score}  lives ${o.lives}  level ${o.level + 1}  ` +
        `pellets left ${pelletsLeft(o)}  deaths ${player.deaths()}` + (player.k === player.n ? "  END" : "");
    $("timeline").value = player.k;
    $("play").textContent = playing ? "Pause" : "Play";
    // telemetry of the step just played (the policy's distribution before it chose that action)
    const i = Math.max(0, player.k - 1), tel = replay.telemetry;
    // a hybrid replay's `actions` are the executed primitive actions; the policy's own choice is the activity analysis' `selected`
    // (telemetry.decisions) or, in recordings with the top-level hybrid block, hybrid.selected
    const h = hy(), executed = replay.actions[i], how = replay.source?.deterministic ? "argmax" : "sampled";
    const chosen = analysis?.decisions[i]?.selected ?? (h ? h.selected[i] : executed);
    const nameOf = (a) => (analysis ? actionLabel(analysis, a) : actionName(a) ?? `action ${a}`);
    // multi-step hybrid recordings (telemetry.option_step): 0 = a policy decision, j > 0 = step j + 1 of a capability that kept control
    // (the policy did not decide; its probabilities and value are those of the decision that started the capability)
    const optStep = Array.isArray(tel?.option_step) ? tel.option_step[i] : undefined;
    const optEnd = Array.isArray(tel?.option_end) ? tel.option_end[i] : "";
    let optLen = 0;
    if (optStep !== undefined) { let j = i - optStep; optLen = 1; while (j + optLen < tel.option_step.length && tel.option_step[j + optLen] > 0) optLen++; }
    const optText = optStep === undefined || !isSkill(chosen) ? "" :
        `   [capability step ${optStep + 1} of ${optLen}${optStep > 0 ? ", still running (no new policy decision)" : ", started by the policy"}` +
        `${optEnd ? `; ended: ${optEnd.replace(/_/g, " ")}` : ""}]`;
    $("replay-action").textContent = player.k === 0 ? `next action: ${nameOf(chosen)}` :
        `step ${i + 1}: ${h || analysis?.isHybrid ? `policy chose ${nameOf(chosen)}, executed ${ACTIONS[executed]}` : nameOf(chosen)} (${how})` +
        (tel?.value ? `   value estimate ${tel.value[i].toFixed(2)}` : "") + optText;
    // skill availability: telemetry.action_mask (decoded by activity.mjs, one bit per move and skill) or the legacy hybrid.available
    const avail = analysis?.decisions[i]?.available ?? (h ? h.available[i] : null);
    if (h || analysis?.isHybrid) {
        const manifest = h?.manifest_hash ?? tel?.hybrid?.manifest_hash;
        const skills = (avail || []).map((ok, a) => [a, ok]).filter(([a]) => isSkill(a));
        $("replay-skill").textContent = "skills available at this step: " +
            (skills.length ? skills.map(([a, ok]) => `${nameOf(a)} ${ok ? "yes" : "no"}`).join(", ") : avail ? "none" : "not recorded") +
            ` | manifest ${String(manifest || "?").slice(0, 12)}`;
    } else $("replay-skill").textContent = "";
    // further per-step series a recording may carry (record(..., extra_telemetry)); shown only where recorded. The series the
    // Activity panel already shows (action_mask, decisions) are left out.
    const shown = new Set(["action_probs", "value", "action_mask", "decisions", "option_step", "option_end"]);
    const extra = Object.entries(tel || {}).filter(([k, v]) => !shown.has(k) && Array.isArray(v) && v[i] !== undefined);
    $("replay-extra").textContent = extra.map(([k, v]) => `${k}: ${typeof v[i] === "object" ? JSON.stringify(v[i]) : v[i]}`).join(" | ");
    const probs = tel?.action_probs?.[i];
    const box = $("probs");
    box.replaceChildren();
    if (!probs) { box.textContent = "no action-probability telemetry in this recording"; return; }
    probs.forEach((p, a) => {
        const label = String(nameOf(a));
        const name = document.createElement("span"); name.textContent = label.slice(0, 24); name.title = label;
        if (avail && avail[a] === false) name.style.textDecoration = "line-through";
        const bar = document.createElement("div"); bar.className = "bar" + (isSkill(a) ? " skill" : "") + (a === chosen ? " chosen" : ""); bar.style.width = `${(p * 100).toFixed(1)}%`;
        const val = document.createElement("span"); val.textContent = p.toFixed(3);
        box.append(name, bar, val);
    });
}

async function reachedEnd() {
    const r = await player.check();
    ends++;
    document.body.dataset.replayEnd = r.ok ? "match" : "mismatch";
    document.body.dataset.replayEnds = String(ends);
    const o = r.outcome;
    $("replay-result").className = r.ok ? "ok" : "bad";
    $("replay-result").textContent = r.ok
        ? `Playback end matches the recording: score ${o.score}, pellets ${JSON.stringify(o.pellets_per_level)}, ` +
          `levels cleared ${o.levels_cleared}, deaths ${o.deaths}, ${o.game_ticks} ticks, digest ${o.final_obs_digest}`
        : `Playback end differs from the recording: ${r.problems.join("; ")}`;
}

function replayProblem(data) {
    if (data === null || typeof data !== "object") return "not a JSON object";
    if (data.format !== FORMAT) return `unsupported format ${JSON.stringify(data.format)} (expected ${FORMAT})`;
    if (!Array.isArray(data.actions) || !data.actions.every((a) => Number.isInteger(a) && a >= 0 && a < ACTIONS.length))
        return "actions must be a list of action numbers 0..4";
    if (!Number.isInteger(data.noop_start) || data.noop_start < 0) return "noop_start must be a non-negative integer";
    if (!data.outcome || typeof data.outcome !== "object") return "missing outcome";
    return null;
}

// load a replay given as text (an opened file) or as parsed JSON; problems are shown instead of thrown.
// fromList: the replay is the listed file `name` (highlighted in the list); otherwise an opened file or a replay_url, and no row is selected
async function openReplay(source, name, fromList = false) {
    try {
        const data = typeof source === "string" ? JSON.parse(source) : source;
        const problem = replayProblem(data);
        if (problem) throw new Error(problem);
        await loadReplay(data, name);
        document.body.dataset.replayError = "";
        if (fromList && !listInfo.has(name)) { listInfo.set(name, fileInfo(data)); renderList(); }
        listFile = fromList ? name : null;
        markSelected(true);
        $("rl-opened").hidden = fromList;
        $("rl-opened").textContent = fromList ? "" : `showing ${name} (not in this list)`;
    } catch (e) {
        showOpenError(`${name}: cannot open replay: ${e.message}`);
    }
}

function showOpenError(msg) {
    $("replay-meta").textContent = msg;
    $("replay-verify").className = "bad";
    $("replay-verify").textContent = player ? "(the previously loaded replay is still shown)" : "";
    document.body.dataset.replayError = msg;
    document.body.dataset.replayErrors = String(Number(document.body.dataset.replayErrors || 0) + 1);
}

// short selector label from an index title "objective[, variation] | seed N | 1,001,472 steps (final model) | ...":
// "objective[ variation] · seed N · final|600k"; falls back to the title or file name
function shortLabel(entry) {
    const parts = (entry.title || "").split(" | ");
    const steps = (parts[2] || "").match(/^([\d,]+) steps(?: \((.+)\))?/);
    if (parts.length < 3 || !/^seed \d+$/.test(parts[1]) || !steps) return entry.title || entry.file;
    const objective = parts[0].replace(", ", " ").replace("ent_coef ", "ent ");
    const n = Number(steps[1].replace(/,/g, ""));
    const ck = steps[2] === "final model" ? "final" : n >= 1e6 && n % 1e6 === 0 ? `${n / 1e6}M` : `${Math.round(n / 1e3)}k`;
    return `${objective} · ${parts[1]} · ${ck}`;
}

// ---- the replay list (left column) -------------------------------------------------------------------------------
// One row per index entry. Rows start from the index title; each replay file's own source block (run, checkpoint, suite, episode, seed)
// and policy variant then replace that, and recordings of the same run are grouped. The hidden #replay-select stays the selection model:
// a row click sets it and dispatches "change", exactly like the URL (?replay=) and the automated checks do.
let listEntries = [], listFile = null, listGrouped = false;
const listInfo = new Map();                          // file -> fileInfo(replay), filled in the background after the first replay loads
const LIST_ENRICH_MAX = 400;                         // replay files read for their metadata (about 50 KB each); later rows keep their index title

const fmtSteps = (n) => (n >= 1e6 && n % 1e5 === 0 ? `${n / 1e6}M` : n >= 1e3 ? `${Math.round(n / 1e3)}k` : String(n));
const ckLabel = (ck, steps) => (ck === "final" ? "final model" : ck != null && ck !== "" ? `checkpoint ${typeof ck === "number" ? fmtSteps(ck) : ck}` : "model ?") +
    (steps ? ` · ${Number(steps).toLocaleString("en-US")} steps` : "");

function fileInfo(data) {
    const s = data.source ?? {};
    let policy = null;
    try { const v = replayVariant(data); policy = v.label + (v.inferred ? " (inferred)" : ""); } catch { /* no policy line */ }
    return { run: s.run ?? null, checkpoint: s.checkpoint ?? null, timesteps: s.timesteps ?? null, suite: s.suite ?? null, episode: s.episode ?? null,
             seed: s.seed ?? s.training?.seed ?? null, policy, score: data.outcome?.score ?? null };
}

// what a row shows: from the replay file once read, else what the index title says ("run or objective | seed N | steps (model) | suite ep N | ...")
function describe(e) {
    const i = listInfo.get(e.file);
    if (i && !i.missing) {
        return { run: i.run ?? "run ?", ck: ckLabel(i.checkpoint, i.timesteps), policy: i.policy,
                 ids: [i.suite != null ? `${i.suite} ep ${i.episode ?? "?"}` : null, i.seed != null ? `seed ${i.seed}` : null, i.score != null ? `score ${i.score}` : null] };
    }
    const p = (e.title || "").split(" | ");
    const steps = (p[2] || "").match(/^([\d,]+) steps(?: \((.+)\))?/);
    const known = p.length >= 3 && /^seed \d+$/.test(p[1]) && steps;
    return { run: known ? p[0] : e.title || e.file, ck: known ? ckLabel(steps[2] === "final model" ? "final" : "", Number(steps[1].replace(/,/g, ""))) : "",
             policy: null, ids: [known && p[3] ? p[3] : null, known ? p[1] : null, i?.missing ? "replay file not found" : null] };
}

function listRow(e, inGroup) {
    const d = describe(e);
    const b = el("button", "rrow" + (inGroup ? " in-group" : ""));
    b.type = "button"; b.dataset.file = e.file; b.setAttribute("role", "option"); b.setAttribute("aria-selected", "false");
    b.title = [e.title, e.file].filter(Boolean).join("\n");
    if (!inGroup) b.append(el("span", "r-run", d.run));
    const ck = el("span", "r-ck", d.ck || (inGroup ? e.file : ""));
    if (e.local) ck.append(el("span", "r-tag", "recorded here"));
    b.append(ck);
    if (d.policy) b.append(el("span", "r-pol", d.policy));
    const ids = d.ids.filter(Boolean).join(" · ");
    if (ids) b.append(el("span", "r-id", ids));
    b.append(el("span", "r-file", e.file));
    return b;
}

function renderList() {
    const box = $("replay-list");
    if (!listEntries.length) return;
    const top = box.scrollTop, focused = document.activeElement?.closest?.(".rrow")?.dataset.file;
    const nodes = [];
    if (listGrouped) {
        const groups = new Map();
        for (const e of listEntries) { const r = describe(e).run; if (!groups.has(r)) groups.set(r, []); groups.get(r).push(e); }
        for (const [run, list] of groups) {
            if (list.length === 1) { nodes.push(listRow(list[0], false)); continue; }
            const g = el("div", "rgroup"); g.setAttribute("role", "group"); g.setAttribute("aria-label", run);
            g.append(el("div", "rgroup-head", run), ...list.map((e) => listRow(e, true)));
            g.firstChild.append(el("span", "r-count", `${list.length} recordings`));
            nodes.push(g);
        }
    } else nodes.push(...listEntries.map((e) => listRow(e, false)));
    box.replaceChildren(...nodes);
    box.scrollTop = top;
    if (focused) box.querySelector(`.rrow[data-file="${CSS.escape(focused)}"]`)?.focus({ preventScroll: true });
    markSelected(false);
}

// highlight the listed replay that is loaded (none for an opened file); reveal: scroll the list (only the list, never the page) to it
function markSelected(reveal) {
    const box = $("replay-list");
    let on = null;
    for (const r of box.querySelectorAll(".rrow")) { const s = r.dataset.file === listFile; r.setAttribute("aria-selected", String(s)); r.tabIndex = s ? 0 : -1; if (s) on = r; }
    if (!on) { const first = box.querySelector(".rrow"); if (first) first.tabIndex = 0; }
    if (on && reveal) {
        const t = on.offsetTop, b = t + on.offsetHeight;
        if (t < box.scrollTop) box.scrollTop = t - 24; else if (b > box.scrollTop + box.clientHeight) box.scrollTop = b - box.clientHeight;
    }
}

// read each listed replay's own metadata (a few at a time), then show the list grouped by run
async function enrichList() {
    const todo = listEntries.filter((e) => !listInfo.has(e.file)).slice(0, LIST_ENRICH_MAX);
    let next = 0;
    const worker = async () => {
        while (next < todo.length) {
            const e = todo[next++];
            try {
                const r = await fetch(REPLAY_DIR + e.file);
                listInfo.set(e.file, r.ok ? fileInfo(await r.json()) : { missing: true });
            } catch { /* unreadable: the row keeps its index title */ }
        }
    };
    await Promise.all([worker(), worker(), worker(), worker()]);
    listGrouped = true;
    renderList();
}

$("replay-list").addEventListener("click", (ev) => {
    const r = ev.target.closest(".rrow");
    if (!r) return;
    const sel = $("replay-select");
    if (sel.value === r.dataset.file && listFile === r.dataset.file) return;
    sel.value = r.dataset.file;
    sel.dispatchEvent(new Event("change"));
});
$("replay-list").addEventListener("keydown", (ev) => {
    const rows = [...$("replay-list").querySelectorAll(".rrow")], i = rows.indexOf(document.activeElement);
    const to = ev.key === "ArrowDown" ? i + 1 : ev.key === "ArrowUp" ? i - 1 : ev.key === "Home" ? 0 : ev.key === "End" ? rows.length - 1 : null;
    if (to === null || i < 0 || !rows[to]) return;
    ev.preventDefault();
    rows[to].focus();
});

// training settings of the recorded model (source.training, read from the run's config when the replay was
// recorded); older files without it show what the source block has and mark the rest as not recorded
function trainingLine(s) {
    const t = s.training;
    const v = (x) => (x === undefined || x === null ? "not recorded" : String(x));
    if (!t) {
        return `training: objective ${v(s.objective)} | mask ${v(s.action_mask)} | seed ${v(s.seed)} | ` +
            `ent_coef, gamma, learning rate, life-loss penalty not recorded in this file`;
    }
    const ck = t.checkpoint === "final" ? "final model" : `checkpoint ${v(t.checkpoint)}`;
    return `training: objective ${v(t.objective)} | ent_coef ${v(t.ent_coef)} | gamma ${v(t.gamma)} | ` +
        `learning rate ${v(t.learning_rate)} | life-loss penalty ${v(t.life_loss)} | mask ${v(t.action_mask)} | ` +
        `seed ${v(t.seed)} | ${ck}` + (t.timesteps ? ` (${t.timesteps.toLocaleString("en-US")} steps)` : "");
}

// the policy variant (same labels as the Lab's Model Library, Training and Compare), from the replay's own configuration and telemetry
function policyLine(data) {
    const v = replayVariant(data);
    const obs = v.observesCapabilities ? `observes capabilities (${v.observationLevel === "availability" ? "availability only" : v.observationLevel === "outcomes" ? "availability, action and predicted outcomes" : "availability and primitive action"})` : "no capability observations";
    const exe = !v.executesCapabilities ? "executes no capabilities" : v.maxOptionSteps > 1 ? `selects and executes capabilities as options of up to ${v.maxOptionSteps} steps` : "selects and executes capabilities, one step each";
    return `policy: ${v.label}${v.inferred ? " (inferred: no training configuration in this file)" : ""} | ${obs} | ${exe}`;
}

// full metadata of the loaded replay, one fact group per line
function showMeta(data, name) {
    const s = data.source ?? {}, o = data.outcome ?? {};
    const pellets = o.pellets_per_level ?? [];
    const levels = o.levels_cleared ?? 0;
    const checkpoint = s.checkpoint === "final" ? "final model" : s.checkpoint != null ? `checkpoint ${s.checkpoint}` : "?";
    const lines = [
        [data.title || data.note || name, "title"],
        [`run ${s.run ?? "?"} | ${checkpoint}` + (s.timesteps ? ` (${s.timesteps.toLocaleString("en-US")} steps)` : "") +
         (s.objective ? ` | objective ${s.objective}` : "") + (s.seed != null ? ` | seed ${s.seed}` : "") +
         (s.action_mask ? ` | mask ${s.action_mask}` : "")],
        [policyLine(data), "policy"],
        [trainingLine(s), "training"],
        [`suite ${s.suite ?? "?"}` + (s.deterministic != null ? ` (${s.deterministic ? "argmax" : "sampled"} actions)` : "") +
         ` | episode ${s.episode ?? "?"} | no-op start ${data.noop_start} | ${data.actions.length} actions`],
        [`recorded: score ${o.score ?? "?"} | pellets ${pellets.reduce((a, b) => a + b, 0)} (per level ${JSON.stringify(pellets)}) | ` +
         (levels ? `level cleared ${levels}x, first in ${o.level_clear_ticks?.[0] ?? "?"} ticks` : "no level cleared") +
         ` | deaths ${o.deaths ?? "?"}`],
    ];
    $("replay-meta").replaceChildren(...lines.map(([text, cls]) => {
        const div = document.createElement("div"); div.textContent = text; if (cls) div.className = cls; return div;
    }));
}

async function loadReplay(data, name) {
    const p = createPlayer(rgame, data).reset();     // may throw; the current replay stays loaded then
    replay = data; player = p; playing = false; acc = 0;
    heat?.setRun(data.source?.run ?? null, data.source?.checkpoint ?? null);
    const token = ++loadToken;                       // a newer load makes this one's late results obsolete
    analysis = null; analysisError = ""; resetFeed();
    $("timeline").max = player.n;
    showMeta(data, name);
    $("replay-result").textContent = "";
    document.body.dataset.replayEnd = "";
    const v = await verifyReplay(vgame, data);
    $("replay-verify").className = v.ok ? "ok" : "bad";
    $("replay-verify").textContent = v.ok ? `Recording verified in WASM (outcome and final state digest ${v.outcome.final_obs_digest})`
                                          : `Recording does not verify in WASM: ${v.problems.join("; ")}`;
    document.body.dataset.replayVerified = v.ok ? "ok" : "fail";
    document.body.dataset.replayFile = name;
    if (token === loadToken) {
        try { analysis = analyzeReplay(vgame, data); }       // after the verification above, on the same independent engine instance
        catch (e) { analysis = null; analysisError = `activity log unavailable: ${e.message}`; }
        document.body.dataset.activity = analysis ? (analysis.isHybrid ? "hybrid" : "ok") : "error";
    }
    drawReplay();
}

// index.json: the bundled examples; index.local.json (optional, git-ignored): replays recorded on this machine
async function localEntries() {
    try {
        const r = await fetch(REPLAY_DIR + "index.local.json", { cache: "no-cache" });
        const list = r.ok ? (await r.json()).replays : [];
        return Array.isArray(list) ? list.map((e) => ({ ...e, local: true })) : [];
    } catch { return []; }
}

// want: the file to select (default ?replay=); select: false keeps the replay that is playing (a list refresh). The list can be loaded again.
async function loadList({ want = new URLSearchParams(location.search).get("replay"), select = true } = {}) {
    const sel = $("replay-select");
    const playingFile = sel.value;
    sel.replaceChildren();
    let entries;
    try {
        const r = await fetch(REPLAY_DIR + "index.json", { cache: "no-cache" });
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        entries = (await r.json()).replays;
        if (!Array.isArray(entries)) throw new Error("no replay list");
        entries = [...entries, ...(await localEntries())];
    } catch {
        sel.hidden = true;
        $("replay-list").replaceChildren(el("div", "afoot", "Replay list not available (replays/index.json could not be loaded). Open a replay file below."));
        $("replay-meta").textContent = "Replay list not available (replays/index.json could not be loaded); open a replay file.";
        document.body.dataset.replayList = "missing";
        document.body.dataset.replaysLoaded = "0";
        return;
    }
    if (entries.length === 0) {
        sel.hidden = true;
        $("replay-list").replaceChildren(el("div", "afoot", "No replays yet. Open a replay file below, or record one from a trained model."));
        $("rl-count").textContent = "0";
        $("replay-meta").textContent = "No replays yet. Record one from a trained model (Lab Replay page, Record replay, or " +
            "python -m skillforge.replay record runs/<run>), import a model package that carries replays, or open a replay file.";
        document.body.dataset.replayList = "empty";
        document.body.dataset.replaysLoaded = "0";
        return;
    }
    for (const e of entries) {
        const opt = document.createElement("option");
        opt.value = e.file; opt.textContent = shortLabel(e) + (e.local ? " · recorded here" : ""); opt.title = e.title || e.file;
        if (e.local) opt.dataset.local = "1";
        sel.append(opt);
    }
    if (want && entries.some((e) => e.file === want)) sel.value = want;
    else if (!select && playingFile && entries.some((e) => e.file === playingFile)) sel.value = playingFile;
    listEntries = entries;
    $("rl-count").textContent = String(entries.length);
    renderList();
    document.body.dataset.replayList = "ok";
    document.body.dataset.replaysLoaded = String(entries.length);
    if (select || !playingFile) await selectReplay();
    enrichList();                                    // in the background: the selected replay is already playing
}

// A host page that records replays (the Lab's Replay page) asks for the list again after a recording, optionally opening one file:
// viewer-root.dispatchEvent(new CustomEvent("sfv:reload", { detail: { open: "<file>.json" } })). The standalone page never sends it.
root.addEventListener("sfv:reload", (ev) => {
    const open = ev.detail && ev.detail.open;
    listLoaded = true;                                // before setMode, so switching mode does not load the list a second time
    if (mode !== "replay") setMode("replay");
    loadList(open ? { want: open, select: true } : { want: null, select: false });
});

async function selectReplay() {
    const f = $("replay-select").value;
    let text;
    try {
        const r = await fetch(REPLAY_DIR + f);
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        text = await r.text();
    } catch (e) {
        showOpenError(`${f}: cannot load: ${e.message}`);
        return;
    }
    await openReplay(text, f, true);
}

// ?replay_url=/api/library/replay/<experiment>/<file>.json opens a replay of an imported Library experiment (served by the
// Lab server, same origin; any other value is ignored). It is checked like any other replay file before it plays.
async function openUrlParam() {
    const u = new URLSearchParams(location.search).get("replay_url");
    if (!u || !/^\/api\/library\/replay\/[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*\.json$/.test(u)) return;
    try {
        const r = await fetch(u);
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        await openReplay(await r.text(), u.split("/").pop());
    } catch (e) {
        showOpenError(`${u}: cannot load: ${e.message}`);
    }
}

$("replay-select").addEventListener("change", selectReplay);
$("replay-file").addEventListener("change", async (ev) => {
    const file = ev.target.files[0];
    if (file) await openReplay(await file.text(), file.name);
});
$("play").addEventListener("click", () => {
    if (!player) return;
    if (!playing && player.k === player.n) player.seek(0);
    playing = !playing; acc = 0; drawReplay();
});
$("restart").addEventListener("click", () => { if (player) { player.seek(0); playing = true; acc = 0; actStick = true; drawReplay(); } });
$("timeline").addEventListener("input", () => {
    if (!player) return;
    player.seek(Number($("timeline").value)); drawReplay();
    if (player.k === player.n) { playing = false; reachedEnd(); }
});

// ---- heatmap overlay ----------------------------------------------------------------------------------------------
// Offered only when the viewer is served by the Lab (the home page or the Replay page): the heatmaps come from the Lab's /api/heatmaps and the
// shared drawing code from the Lab's heatoverlay.js. Opened on its own (pacman_gym/web), the viewer works as before.
let heat = null;
try {
    await import(new URL("/heatoverlay.js", location.href).href);
    const r = await fetch("/api/heatmaps");
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    heat = HeatOverlay.controls({ on: $("heat-on"), file: $("heat-file"), layer: $("heat-layer"), legend: $("heat-legend"), name: $("heat-name"),
                                  note: $("heat-note"), onChange: () => { if (mode === "replay") drawReplay(); } });
    $("heat-row").hidden = false;
    heat.refresh();
} catch { heat = null; }

// ---- modes and main loop -----------------------------------------------------------------------------------------
let listLoaded = false;
function setMode(m) {
    mode = m;
    $("mode-baseline").classList.toggle("active", m === "baseline");
    $("mode-replay").classList.toggle("active", m === "replay");
    $("baseline-panel").hidden = m !== "baseline";
    $("replay-panel").hidden = m !== "replay";
    $("replays").hidden = m !== "replay";
    $("activity").hidden = m !== "replay";
    renderedK = -1;
    last = performance.now(); acc = 0;
    if (m === "replay" && !listLoaded) { listLoaded = true; loadList().then(openUrlParam); }
}
$("mode-baseline").addEventListener("click", () => setMode("baseline"));
$("mode-replay").addEventListener("click", () => setMode("replay"));
setMode(mode);

function frame(now) {
    const dt = Math.min(now - last, 100);
    last = now;
    if (mode === "baseline") {
        acc += dt * ($("fast").checked ? 10 : 1);
        while (acc >= STEP_MS) {
            acc -= STEP_MS;
            if (done) { obs = game.reset(); done = false; games++; continue; }
            ({ obs, done } = game.step(game.baselineAction(), 4));
            best = Math.max(best, obs.score);
        }
        drawBaseline();
    } else {
        if (playing && player) {
            acc += dt * Number($("speed").value);
            while (acc >= STEP_MS && player.k < player.n) { acc -= STEP_MS; player.step(); }
            if (player.k === player.n) { playing = false; acc = 0; reachedEnd(); }
        }
        drawReplay();
    }
    requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
