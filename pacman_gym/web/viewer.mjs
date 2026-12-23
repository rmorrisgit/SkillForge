// The SkillForge replay viewer: pathfinding baseline, replay playback (verified in WASM), Activity panel, heatmap overlay.
// ONE implementation, loaded by two pages:
//   pacman_gym/web/index.html        the standalone page (the site root, also when the Lab serves it)
//   lab/static/replay.html           the Lab's Replay page (same module, inside the Lab's header and navigation)
// Both put <div id="viewer-root"></div> on the page and load this module; the markup below is mounted into it. Files are located
// relative to this module (pacman_wasm.js, replay.mjs, activity.mjs, pacman_core.wasm, replays/), so the page's own URL does not matter.
// The page's <body> carries the dataset flags the browser checks read (replayVerified, replayEnd, activity..., replayList ...).
import { loadPacman, ROWS, COLS, ACTIONS } from "./pacman_wasm.js";
import { createPlayer, verifyReplay, FORMAT } from "./replay.mjs";
import { analyzeReplay, feedEntries, visibleCount, summaryAt, actionLabel, moveSummary, ARROWS, replayVariant,
         replayTiming, elapsedSecondsAt, totalDurationSeconds, formatClock, formatTicks, replayLineage, replayEngineMode, replayEnding } from "./activity.mjs";
import { mountLeaderboard } from "./leaderboard.mjs";
import { statusColor, createAbilityIcon } from "./public/ability_icons.mjs";
import { formatObjectiveLabel, modelDisplayName, canonicalReplayRun, publicModels, modelForReplay, effectiveReplayCapabilities, effectiveReplayLineage } from "./public/model_info.mjs";
import { catalogueRecordings, recordingRef, recordingUrl, findRecording } from "./public/replay_catalogue.mjs";
import { createRewardStore, rewardStateAt, rewardEventSummary, formatComponentName, formatRewardValue, valueTone } from "./rewards_card.mjs";

// SkillForge start-page logo: unified 10-path pixel SVG wordmark (exact 5-row block geometry, zero subpixel seams)
const SKILLFORGE_BANNER_SVG = `<svg id="landing-banner" class="landing-banner" viewBox="0 0 1002 125" role="img" aria-label="SkillForge" shape-rendering="crispEdges" fill="currentColor"><path d="M0 0H90V25H30V50H90V125H0V100H60V75H0Z"/><path d="M108 0H138V25H168V75H138V125H108ZM168 0H198V25H168ZM168 75H198V125H168Z"/><path d="M216 0H246V125H216Z"/><path d="M264 0H294V100H354V125H264Z"/><path d="M372 0H402V100H462V125H372Z"/><path d="M480 0H570V25H510V50H540V75H510V125H480Z"/><path d="M588 0H678V125H588ZM618 25V100H648V25Z" fill-rule="evenodd"/><path d="M696 0H786V50H756V25H726V50H756V75H726V125H696ZM756 75H786V125H756Z"/><path d="M804 0H894V25H834V100H864V50H894V125H804Z"/><path d="M912 0H1002V25H942V50H1002V75H942V100H1002V125H912Z"/></svg>`;

// The standalone page ships the logo link and the splash as static HTML (so they paint immediately); the Lab's Replay page does not, and
// gets them here. The replay interface starts hidden and is shown by setMode() once the start screen is known to be the replays.
const LANDING_MARKUP = `
<section id="landing-screen" hidden aria-label="SkillForge">
  ${SKILLFORGE_BANNER_SVG}
  <div class="landing-copy">
    <p id="landing-desc" class="landing-desc">A RESEARCH PLATFORM FOR LLM-DRIVEN CAPABILITY<br>DISCOVERY AND HYBRID REINFORCEMENT LEARNING.</p>
  </div>
  <div class="landing-cta">
    <button type="button" id="enter-prompt" class="enter-prompt"><span class="enter-prompt-stripes" aria-hidden="true"></span><span class="enter-prompt-label">ENTER</span><span class="enter-prompt-stripes" aria-hidden="true"></span><span class="enter-prompt-progress sf-progress-bar is-indeterminate" role="progressbar" aria-label="Loading SkillForge" aria-valuemin="0" aria-valuemax="100" hidden><span class="sf-progress-fill" aria-hidden="true"></span></span></button>
    <div id="landing-error" class="landing-error" role="alert" hidden></div>
  </div>
</section>`;
const BRAND_MARKUP = `<a id="brand-splash" class="sfv-logo" href="/">SkillForge</a>`;
const VIEWER_MARKUP = `
<div id="viewer-shell" hidden>
<div id="main">
<div id="left-col">
  <aside id="replays" hidden aria-label="Recorded replays">
    <div id="rl-head"><b>Replays</b> <span id="rl-count"></span></div>
    <div id="rl-filters" hidden role="tablist" aria-label="Filter replays">
      <button type="button" data-filter="all" class="active" role="tab" aria-selected="true">All</button>
      <button type="button" data-filter="hybrid" role="tab" aria-selected="false">Hybrid</button>
      <button type="button" data-filter="standard" role="tab" aria-selected="false">Standard</button>
    </div>
    <div id="replay-list" role="listbox" aria-label="Recorded replays"></div>
    <!-- the selection model behind the list (value = the listed file; set it and dispatch "change" to load another listed replay) -->
    <select id="replay-select" hidden aria-hidden="true" tabindex="-1"></select>
    <div id="replay-pick" hidden>
      <div id="rl-opened" class="dim" hidden></div>
    </div>
  </aside>
  <section id="about-panel" hidden aria-label="About this replay">
    <div id="about-head"><b>About</b></div>
    <div id="dossier-col">
      <div id="replay-meta" class="dim"></div>
      <div id="replay-extra" class="dim"></div>
      <div id="replay-verify" class="dim"></div>
      <div id="replay-result"></div>
    </div>
  </section>
</div>
<div id="stage">
<section id="game-viewport" class="game-viewport" data-env="pacman" aria-label="Game viewport">
  <header class="game-viewport-header" data-slot="hud">
    <div id="hud">loading...</div>
  </header>
  <div class="game-viewport-stage" data-slot="renderer">
    <div class="board-wrap">
      <canvas id="c" width="224" height="248" title="Click to play or pause"></canvas>
      <div id="viewport-idle" class="viewport-idle" hidden>Select a replay to watch.</div>
    </div>
  </div>
</section>
<div id="baseline-panel" hidden>Pathfinding baseline driving pacman_core.wasm. Each step holds an action for 4 ticks (15 steps/s at real-time speed).
  <label><input id="fast" type="checkbox"> 10x speed</label></div>
  <div id="replay-panel" hidden>
  <div id="controls">
    <button id="play" type="button" title="Play or pause (Space)">Play</button>
    <button id="step-back" type="button" title="Step back 1 (Left arrow; Shift for 15)">-1</button>
    <button id="step-fwd" type="button" title="Step forward 1 (Right arrow; Shift for 15)">+1</button>
    <button id="restart" type="button" title="Restart from step 0 (R)">Restart</button>
    <span class="ctrl-speed">speed <select id="speed" aria-label="Playback speed">
      <option value="0.25">0.25x</option><option value="0.5">0.5x</option><option value="1" selected>1x</option>
      <option value="2">2x</option><option value="4">4x</option><option value="10">10x</option><option value="20">20x</option>
    </select> <span id="speed-note" class="dim">(1x = real time, 15 steps/s)</span></span>
  </div>
  <div id="timeline-box">
    <div id="timeline-row">
      <span id="time-elapsed" class="tl-time" title="Elapsed game time">00:00</span>
      <div id="timeline-wrap">
        <div id="timeline-markers" aria-hidden="true"></div>
        <div id="timeline-tip" class="tl-tip" role="tooltip" hidden></div>
        <input id="timeline" type="range" min="0" max="0" value="0" aria-label="Replay timeline">
      </div>
      <span id="time-total" class="tl-time" title="Total replay duration">00:00</span>
    </div>
    <div id="timeline-meta" class="dim">
      <span id="timeline-step">Step 0 / 0</span>
      <span id="timeline-legend" class="tl-legend" hidden></span>
      <span class="tl-hints">Space play · ←/→ step · R restart</span>
    </div>
  </div>
  <div id="inspector-grid">
    <div id="probs-box">
      <div class="probs-head">
        <span class="probs-title"><b class="probs-label">Action Probabilities</b><span class="sfv-tip"><button type="button" class="sfv-tip-btn" aria-label="About action probabilities" aria-describedby="probs-tip" aria-expanded="false">?</button><span class="sfv-tip-pop" role="tooltip" id="probs-tip">The policy's action probabilities and value estimate at the current step. The highlighted action is the one the policy chose; crossed-out capabilities were not available at this step.</span></span></span>
        <span class="probs-sel"><span id="probs-step" class="probs-step"></span><span class="sfv-tip" id="sel-tip-wrap" hidden><button type="button" class="sfv-tip-btn" aria-label="About deterministic and stochastic selection" aria-describedby="sel-tip" aria-expanded="false">?</button><span class="sfv-tip-pop" role="tooltip" id="sel-tip"><span class="tip-line"><b>Deterministic selection:</b> The policy selects the available action with the highest probability (argmax).</span><span class="tip-line"><b>Stochastic selection:</b> Actions are sampled from the policy's probability distribution. Lower-probability actions can still be selected.</span></span></span></span>
      </div>
      <div id="replay-action"></div>
      <div id="probs"></div>
      <div id="probs-note" hidden>Crossed-out actions are unavailable at the current step.</div>
      <div id="replay-skill" class="dim"></div>
    </div>
  </div>
</div>
</div>
<div id="right-col">
  <section id="heat-row" hidden aria-label="Heatmap overlay">
    <div id="heat-head">
      <span class="heat-title"><b>Heatmap</b><span class="sfv-tip"><button type="button" class="sfv-tip-btn" aria-label="About heatmap overlay" aria-describedby="heat-head-tip" aria-expanded="false">?</button><span class="sfv-tip-pop" role="tooltip" id="heat-head-tip">Visualizes gameplay behaviour across one or more games from the selected evaluation.</span></span></span>
      <label class="heat-toggle" title="Show or hide the selected heatmap (H)"><input id="heat-on" type="checkbox" disabled> <span>overlay</span></label>
    </div>
    <div id="heat-body">
      <div class="heat-controls">
        <div class="heat-field">
          <label class="heat-label" for="heat-layer">Heatmap type</label>
          <select id="heat-layer" aria-label="Heatmap type"></select>
        </div>
        <!-- the heatmaps of the replay's own run only; starts on the replay's own model (HeatOverlay.pick) and is hidden when the run has none -->
        <div class="heat-field" id="heat-file-wrap" hidden>
          <label class="heat-label" for="heat-file">Evaluation source</label>
          <select id="heat-file" aria-label="Evaluation source"></select>
        </div>
      </div>
      <div id="heat-name" class="dim" aria-live="polite"></div>
      <div class="heat-foot"><span id="heat-legend" class="dim"></span> <span id="heat-note" class="dim"></span></div>
    </div>
  </section>
  <aside id="activity" hidden aria-label="Replay activity">
    <div id="act-head"><b>Activity</b> <button id="act-toggle" aria-expanded="true" title="Collapse or expand the activity panel">hide</button></div>
    <div id="act-body">
      <details id="act-about"><summary id="act-info-line"></summary><div id="act-info"></div></details>
      <div id="act-summary"></div>
      <div id="act-modes" role="tablist">
        <button id="act-mode-moves" data-mode="moves" role="tab" title="Chosen moves with repeats grouped; click any row to seek">Moves</button>
        <button id="act-mode-moments" data-mode="moments" role="tab" title="Key gameplay events and skill streaks; pellet-by-pellet collection is omitted">Key moments</button>
        <button id="act-mode-skills" data-mode="skills" role="tab" title="Recorded capability selections, grouped single-step selections and recorded multi-step executions">Skills</button>
        <button id="act-mode-rewards" data-mode="rewards" role="tab" title="Grouped reward events and cumulative episode reward; click any row to seek">Rewards</button>
      </div>
      <div id="act-note"><span id="act-note-text"></span><span class="sfv-tip" hidden><button type="button" class="sfv-tip-btn" aria-label="About this list" aria-describedby="act-note-tip" aria-expanded="false">?</button><span class="sfv-tip-pop" role="tooltip" id="act-note-tip"></span></span></div>
      <div id="act-rew-sub" class="act-rew-sub" hidden><span id="act-rew-obj" class="act-rew-obj">—</span><span class="act-rew-provenance"><span id="act-rew-scale" class="act-rew-scale">—</span></span></div>
      <div id="act-rew-head" hidden>
        <div class="act-rew-row"><span class="act-rew-k">Episode reward</span><span id="act-rew-total" class="rew-num zero">0.00</span></div>
      </div>
      <div id="act-feed" tabindex="-1"><button id="act-earlier" hidden>show earlier entries</button><div id="act-rows"></div><div id="act-empty" class="afoot"></div><button id="act-latest" hidden>jump to latest</button></div>
    </div>
  </aside>
</div>
</div>
<section id="leaderboard-section" hidden aria-label="Model Leaderboard"></section>
</div>
`;
const root = document.getElementById("viewer-root");
if (!document.getElementById("landing-screen")) root.insertAdjacentHTML("afterbegin", LANDING_MARKUP);
if (!document.getElementById("brand-splash")) root.insertAdjacentHTML("afterbegin", BRAND_MARKUP);
root.insertAdjacentHTML("beforeend", VIEWER_MARKUP);

let game = null;                              // pathfinding baseline (created lazily only if ?mode=baseline is requested)
let legacyWasm = null, rgame = null, vgame = null;
let strictWasm = null, rgameStrict = null, vgameStrict = null;
async function loadLegacyWasm() {
    if (!legacyWasm) {
        const res = await fetch(new URL("pacman_core.wasm", import.meta.url));     // beside this file, on whichever page loads it
        if (!res.ok) {
            throw new Error(`WASM engine (pacman_core.wasm) is unavailable (HTTP ${res.status}). Run python bootstrap.py to build it.`);
        }
        legacyWasm = await res.arrayBuffer();
    }
    return legacyWasm;
}
async function enginesFor(data) {
    if (replayEngineMode(data) !== "strict") {
        if (!rgame || !vgame) {
            const buf = await loadLegacyWasm();
            const play = await loadPacman(buf);         // legacy-engine replay playback
            const ver = await loadPacman(buf);          // legacy-engine whole-replay verification
            rgame = play;
            vgame = ver;
        }
        return [rgame, vgame];
    }
    if (!strictWasm) {
        const res = await fetch(new URL("pacman_core_strict.wasm", import.meta.url));
        if (!res.ok) {
            throw new Error(`Strict WASM engine (pacman_core_strict.wasm) is unavailable (HTTP ${res.status}). Run python bootstrap.py to build it.`);
        }
        const buf = await res.arrayBuffer();
        const play = await loadPacman(buf);
        const ver = await loadPacman(buf);
        strictWasm = buf;
        rgameStrict = play;
        vgameStrict = ver;
    }
    return [rgameStrict, vgameStrict];
}
const canvas = document.getElementById("c");
// ---- crisp board rendering ------------------------------------------------------------------------------------------------------
// The frame is drawn in game pixels (224 x 248, the engine's coordinates; the heatmap overlay uses the same grid) on an offscreen
// canvas, then copied to the visible canvas with nearest-neighbour scaling at the canvas's real device-pixel size, so the browser never
// rescales it and every game pixel has hard edges at any viewport size or browser zoom.
const BOARD_W = 224, BOARD_H = 248;
const boardFrame = document.createElement("canvas");             // not "frame": that name is the animation loop below
boardFrame.width = BOARD_W; boardFrame.height = BOARD_H;
const ctx = boardFrame.getContext("2d");
const screenCtx = canvas.getContext("2d");
let deviceSize = null;                                   // [width, height] of the canvas in device pixels, from the ResizeObserver
function fallbackDeviceSize(el, logicalW, logicalH) {
    const dpr = window.devicePixelRatio || 1;
    const r = el.getBoundingClientRect();
    if (r.width > 0 && r.height > 0) {
        return [Math.max(1, Math.round(r.width * dpr)), Math.max(1, Math.round(r.height * dpr))];
    }
    return [Math.max(1, Math.round(logicalW * dpr)), Math.max(1, Math.round(logicalH * dpr))];
}
// Hard-edged pixel masks of the simple shapes (no antialiased rim): a pixel is filled when its centre lies inside the shape, the same
// footprint, centre and size as the canvas arc/path they replace. Rows are [dy, left, width] relative to the shape's centre point.
function maskRows(radius, inside) {
    const rows = [];
    for (let dy = -radius; dy < radius; dy++) {
        let w = 0;
        while (w < radius && inside(w + 0.5, dy + 0.5)) w++;
        if (w) rows.push([dy, -w, 2 * w]);
    }
    return rows;
}
const disc = (r) => maskRows(r, (x, y) => x * x + y * y <= r * r);
const ACTOR_MASK = disc(6), PILL_MASK = disc(3), BONUS_MASK = maskRows(5, (x, y) => Math.abs(x) + Math.abs(y) <= 5);
function fillMask(rows, cx, cy, color, target = ctx) {
    target.fillStyle = color;
    for (const [dy, dx, w] of rows) target.fillRect(cx + dx, cy + dy, w, 1);
}
function present() {
    const [w, h] = deviceSize || fallbackDeviceSize(canvas, BOARD_W, BOARD_H);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }   // resizing clears the context state
    screenCtx.imageSmoothingEnabled = false;
    screenCtx.drawImage(boardFrame, 0, 0, w, h);
}
function measureCanvas(entry) {
    const dpr = window.devicePixelRatio || 1;
    const box = entry?.devicePixelContentBoxSize?.[0];                     // exact device pixels where supported (Chromium, Firefox)
    const r = canvas.getBoundingClientRect();
    const scaledW = Math.round(r.width * dpr), scaledH = Math.round(r.height * dpr);
    const rawW = box && Math.abs(box.inlineSize - scaledW) <= 2 ? box.inlineSize : scaledW;
    const rawH = box && Math.abs(box.blockSize - scaledH) <= 2 ? box.blockSize : scaledH;
    if (rawW <= 0 || rawH <= 0) return;                                    // hidden (e.g. landing screen); wait until laid out
    const w = Math.max(1, rawW), h = Math.max(1, rawH);
    if (!deviceSize || deviceSize[0] !== w || deviceSize[1] !== h) { deviceSize = [w, h]; present(); }
}
if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver((entries) => measureCanvas(entries[0]));
    try { ro.observe(canvas, { box: "device-pixel-content-box" }); } catch { ro.observe(canvas); }
}
window.addEventListener("resize", () => { measureCanvas(null); });  // browser zoom changes devicePixelRatio (also seen by the observer)
// Self-contained game viewport slots: header (HUD metrics), and stage (environment renderer).
const gameViewport = {
    root: document.getElementById("game-viewport"),
    hud: document.getElementById("hud"),
    stage: document.querySelector("#game-viewport [data-slot='renderer']"),
};
const hud = gameViewport.hud;
const $ = (id) => document.getElementById(id);
const GHOST_COLORS = ["#f00", "#fbb", "#0ff", "#fb5"];
const BONUS_COLOR = "#0f8";
const STEP_MS = 1000 / 15;
const REPLAY_DIR = new URL("replays/", import.meta.url).href;   // pacman_gym/web/replays/index.json lists the replays
// the public-only deployment marks its page <html data-sf-public="1"> (lab/server.py): public wording, and nothing links into the Lab
const PUBLIC_SITE = document.documentElement.dataset.sfPublic === "1";
let obs = null, done = false, games = 1, best = 0, acc = 0, last = performance.now();
// Standalone homepage shows the splash screen once per browser session (sessionStorage) and again on explicit page reload,
// unless bypassed by a direct replay link (?replay=, ?replay_url=), ?mode=replay, ?mode=baseline, or returning from the Lab.
// The Lab's Replay page (data-default-mode="replay") always opens directly on replays unless ?mode=baseline is explicitly requested.
const SPLASH_SEEN_KEY = "skillforge.splash.seen.v1";
const splashSeen = () => { try { return sessionStorage.getItem(SPLASH_SEEN_KEY) === "1"; } catch { return false; } };
const markSplashSeen = () => { try { sessionStorage.setItem(SPLASH_SEEN_KEY, "1"); } catch { /* ignore */ } };
const isReload = (() => {
    try { return performance.getEntriesByType?.("navigation")?.[0]?.type === "reload"; }
    catch { return false; }
})();
const urlParams = new URLSearchParams(location.search);
const wantMode = urlParams.get("mode");
const hasDirectReplay = Boolean(urlParams.get("replay") || urlParams.get("replay_url"));
// index.html decides before first paint (html[data-sf-start]); the computation below is the same rule, used where that script is absent
// (the Lab's Replay page).
const bootMode = document.documentElement.dataset.sfStart;
let mode = (bootMode === "baseline" || bootMode === "replay" || bootMode === "landing" ) && !root.dataset.defaultMode ? bootMode
    : wantMode === "baseline" ? "baseline"
    : (wantMode === "replay" || hasDirectReplay || root.dataset.defaultMode === "replay" || (splashSeen() && !isReload)) ? "replay"
    : "landing";

function drawIdleCanvas() {
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, 224, 248);
    canvas.dataset.bonusActive = "0";
    present();
    canvas.closest(".board-wrap")?.classList.add("is-idle");
    const idleEl = $("viewport-idle");
    if (idleEl) idleEl.hidden = false;
}

function draw(o, overlay = null) {
    canvas.closest(".board-wrap")?.classList.remove("is-idle");
    const idleEl = $("viewport-idle");
    if (idleEl) idleEl.hidden = true;
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, 224, 248);
    if (overlay) HeatOverlay.draw(ctx, overlay);   // heatmap on the floor: walls, pellets and sprites go on top (tile rows = maze rows)
    for (let y = 0; y < ROWS; y++) {
        for (let x = 0; x < COLS; x++) {
            const t = o.tiles[y * COLS + x];
            if (t === 1) { ctx.fillStyle = "#22d"; ctx.fillRect(x * 8 + 1, y * 8 + 1, 6, 6); }
            else if (t === 2) { ctx.fillStyle = "#ff0"; ctx.fillRect(x * 8 + 3, y * 8 + 3, 2, 2); }
            else if (t === 3) fillMask(PILL_MASK, x * 8 + 4, y * 8 + 4, "#ff0");
            else if (t === 4) { ctx.fillStyle = "#fbf"; ctx.fillRect(x * 8, y * 8 + 3, 8, 2); }
        }
    }
    // bonus item: generic diamond at the game's fixed bonus position (centre pixel 112,164; tile 14,20)
    if (o.fruitActive) {
        fillMask(BONUS_MASK, 112, 164 - 24, BONUS_COLOR);
    }
    canvas.dataset.bonusActive = o.fruitActive ? "1" : "0";  // exposed for automated checks
    // actors: radius-6 discs centred on the engine's integer position (24 px above the maze is the score area)
    const circle = (x, y, color) => fillMask(ACTOR_MASK, Math.round(x), Math.round(y) - 24, color);
    o.ghosts.forEach((g, i) => circle(g.x, g.y, g.state === 4 ? "#fff" : g.frightened ? "#22f" : GHOST_COLORS[i]));
    circle(o.pacman.x, o.pacman.y, "#ff0");
    present();
}

let lastHudKey = "";
function renderHud(items, badge = null) {
    const key = items.map((x) => `${x[0]}${x[1]}`).join("|") + (badge ? `|${badge[0]}` : "");
    if (key === lastHudKey) return;
    lastHudKey = key;
    const nodes = [];
    items.forEach(([k, v, cls]) => {
        const wrap = el("span", "hud-item");
        wrap.append(el("span", "hud-k", `${k} `), el("span", cls ? `hud-v ${cls}` : "hud-v", String(v)));
        nodes.push(wrap);
    });
    if (badge) {
        nodes.push(el("span", badge[1], badge[0]));
    }
    hud.replaceChildren(...nodes);
}

function drawBaseline() {
    draw(obs);
    renderHud([
        ["game", fmtInt(games)],
        ["score", fmtInt(obs.score), "hud-score"],
        ["lives", fmtInt(obs.lives)],
        ["level", fmtInt(obs.level + 1)],
        ["dots", `${fmtInt(obs.dotsEaten)}/244`],
        ["best", fmtInt(best), "hud-score"],
    ], done ? ["GAME OVER", "hud-over"] : null);
}

// ---- replays -------------------------------------------------------------------------------------------------
let replay = null, player = null, playing = false, ends = 0, probsBoxMinH = 0;
let loadedRecording = null, pendingRecording = null, replayStarted = false, lastPlaybackKey = null;

function playbackState() {
    if (pendingRecording) return { recordingId: pendingRecording.recording_id, status: "loading" };
    if (!player || !loadedRecording) return {};
    return { recordingId: loadedRecording.recording_id, status: player.k === player.n ? "completed" : playing ? "playing" : replayStarted ? "paused" : "loaded" };
}

function syncPlayback() {
    const state = playbackState();
    const key = `${state.recordingId || ""}|${state.status || ""}`;
    if (key === lastPlaybackKey) return;
    lastPlaybackKey = key;
    document.body.dataset.recordingId = state.recordingId || "";
    document.body.dataset.loadedRecordingId = loadedRecording?.recording_id || "";
    document.body.dataset.playbackState = state.status || "";
    markSelected(false);
    leaderboard?.syncActive();
}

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

function eventTitleAndDetail(e) {
    const label = e.label ?? "", text = e.text ?? "";
    if (!label) return [text, ""];
    if (!text) return [label, ""];
    if (text.toLowerCase().startsWith(label.toLowerCase())) {
        return [label, text.slice(label.length).trim()];
    }
    if (e.type === "level_complete" || e.type === "fruit" || e.type === "ghost_eaten") {
        const paren = text.indexOf(" (");
        return paren > 0 ? [text.slice(0, paren), text.slice(paren + 1)] : [text, ""];
    }
    return [label, text];
}

function eventRow(e) {
    const row = el("div", `arow event ${e.type}`);
    const [heading, detail] = eventTitleAndDetail(e);
    const prefix = `${e.tick !== undefined ? `${tickText(e.tick)} · ` : ""}step ${fmtInt(e.k)}  `;
    row.append(el("span", "t", prefix), el("b", "", heading));
    if (detail) row.append(` ${detail}`);
    // Shared provenance ("reconstructed" from verified replay simulation) lives in the Key Moments tooltip;
    // preserve individual provenance badges only where an entry's source genuinely differs (e.g. "recorded").
    if (e.source && e.source !== "reconstructed") row.append(el("span", "src", e.source));
    row.title = `step ${fmtInt(e.k)}: ${e.source === "recorded" ? "recorded replay outcome" : "reconstructed from verified replay simulation"}. Click to go there.`;
    return row;
}
function tickText(t) { return formatTicks(t, Boolean(replay && totalDurationSeconds(replay, analysis) >= 3600)); }

function skillRow(s, A) {
    const row = el("div", "arow skill");
    if (s.subtype === "selected") {
        row.append(el("span", "t", `step ${fmtInt(s.k)}  `), el("span", "sel", s.skill.label), el("span", "pp", s.p !== null ? `  ${pct(s.p)}` : ""),
            el("span", "chip skill", s.continuing ? `still running, step ${s.decision.optionStep + 1}` : s.newStreak ? (s.decision.optionStep === 0 ? "started by the policy" : "selected")
                : `re-selected ×${fmtInt(s.runLength)}`),
            el("div", "exec", `skill executed ${arrow(s.executed)} ${actionLabel(A, s.executed)}`));
        row.lastChild.append(el("span", "src", "recorded"));
    } else {
        const acts = s.actions.map((x) => `${x.action}${x.count > 1 ? "×" + fmtInt(x.count) : ""}`).join(" ");
        const option = A.decisions.some((d) => d.optionStep !== null);       // multi-step recording: one row per execution, with its recorded end
        row.append(el("span", "t", `steps ${fmtInt(s.startStep)}–${fmtInt(s.endStep)}  `), el("span", "sel", s.skill.label),
            el("span", "chip", option ? `ran ${fmtInt(s.length)} step${s.length === 1 ? "" : "s"}` : s.length === 1 ? "1 selection" : `${fmtInt(s.length)} consecutive selections`),
            el("div", "exec", (option ? `execution ended (${s.reason}): ${acts}` : `consecutive selections ended: ${acts}`) +
                (s.next ? `; next decision: ${s.next.label}` : option ? "" : `; ${s.reason}`)));
        row.lastChild.append(el("span", "src", option ? "recorded" : "Grouped from recorded selections"));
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

function rewardRow(entry, A, k) {
    const rs = rewardStore?.getState();
    const tl = rs?.timeline ?? null;
    const s = rewardEventSummary(tl, entry, k);
    const tone = valueTone(s.total);
    const row = el("div", `arow reward ${tone}`);
    const tick = A?.stepTicks?.[s.startStep];
    const timeStr = tick !== undefined ? tickText(tick) : `step ${s.startStep}`;
    const main = el("div", "rew-line");
    const left = el("span", "rew-left");
    left.append(el("span", "t", `${timeStr}  `), el("span", "rew-comp", formatComponentName(s.component)));
    if (s.count > 1) left.append(el("span", "n", `×${s.count}`));
    main.append(left, el("span", `rew-num ${tone}`, formatRewardValue(s.total)));
    row.append(main);
    const w = tl?.weights?.[s.component];
    const wTxt = Number.isFinite(w) ? ` (weight ${w > 0 ? "+" : ""}${w})` : "";
    const stepTxt = s.count > 1 ? `steps ${s.startStep}–${s.endStep} (${s.count}×)` : `step ${s.startStep}`;
    row.title = `${stepTxt}: ${s.component}${wTxt} = ${formatRewardValue(s.total)}. Click to go to step ${s.startStep}.`;
    row.dataset.rk = String(s.endStep);
    return row;
}

function makeRow(entry, A, k) {
    const row = entry.kind === "move" ? moveRow(entry, A, k)
        : entry.kind === "reward" ? rewardRow(entry, A, k)
        : entry.kind === "event" ? (feed.mode === "moves" ? compactEventRow(entry) : eventRow(entry)) : skillRow(entry, A);
    row.dataset.k = String(entry.k);
    row._entry = entry;
    row.tabIndex = 0; row.setAttribute("role", "button");
    if (!row.title) row.title = `go to step ${entry.k}`;
    return row;
}

// A move or grouped reward row shows the run as of position k; re-render it when the part played changed.
function refreshRow(row, A, k) {
    const e = row?._entry;
    if (!e || !row.isConnected) return row;
    if (e.kind === "move") {
        if (row.dataset.rk === String(Math.min(e.i1, k - 1) + 1)) return row;
    } else if (e.kind === "reward") {
        if (e.count <= 1) return row;
        const want = String(Math.max(e.startStep, Math.min(e.endStep, k)));
        if (row.dataset.rk === want) return row;
    } else {
        return row;
    }
    const fresh = makeRow(e, A, k);
    row.replaceWith(fresh);
    return fresh;
}

function seekTo(k) {                             // used by activity entries: jump there and pause, like scrubbing the timeline
    if (!player || pendingRecording) return;
    player.seek(k); playing = false; acc = 0;
    replayStarted = true;
    drawReplay();
    if (player.k === player.n) reachedEnd();
}

function resetFeed() {
    $("act-rows").replaceChildren();
    Object.assign(feed, { mode: null, analysis: null, start: 0, end: 0, latest: null, prevLast: null, expanded: false });
    actStick = true;
    $("act-earlier").hidden = true;                   // a new replay or mode has no earlier rows until renderFeed finds some
}

// The entries of the current Activity mode: the reward events once the reward store is ready, else the analysis' own list.
function currentFeedEntries(A) {
    if (feedMode !== "rewards") return feedEntries(A, feedMode);
    const rs = rewardStore?.getState();
    return rs?.status === "ready" ? rs.events : [];
}

// "show earlier entries" only while entries before the shown rows exist (feed.start rows are reached but not in the page)
function syncEarlierButton() {
    $("act-earlier").hidden = !(analysis && feed.end > 0 && feed.start > 0);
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
    line(`${fmtInt(A.n)} policy decisions` + (A.noopStart ? `, after a no-op start of ${fmtInt(A.noopStart)} steps (not decisions)` : ""));
    line("Moves and gameplay events are reconstructed by replaying the recorded actions on the engine; the chosen actions, their probabilities, the mask and skill selections are recorded.");
    for (const note of A.notes) line(note, "bad");
    // one-line summary shown while the details are closed
    $("act-info-line").textContent = [A.deterministic === null ? "eval mode not recorded" : A.deterministic ? "deterministic" : "sampled",
        A.hasProbs ? "probabilities recorded" : "no probabilities", A.hasMask ? "mask recorded" : "mask not recorded",
        replay ? replayVariant(replay, loadedRecording?.classification).label : (A.isHybrid ? "hybrid" : null)].filter(Boolean).join(" · ") + (A.notes.length ? " · telemetry problems" : "");
}

function renderSummary(k) {
    const A = analysis, box = $("act-summary");
    box.replaceChildren();
    if (!A) return;
    const s = summaryAt(A, k);
    const isMultiStep = s.hybrid && A.decisions.some((d) => d.optionStep !== null);
    const cell = (label, value, title, cls = "") => {
        const c = el("div", cls ? `stat-row ${cls}` : "stat-row");
        c.append(el("span", "k", label), el("span", "v", value));
        if (title) c.title = title;
        box.append(c);
    };
    cell("decisions", fmtInt(s.decisions), "policy decisions played so far (the no-op start is not counted)");
    if (s.hybrid) {                                  // for a standard replay every decision is primitive, so the count would repeat "decisions"
        cell("primitive", fmtInt(s.primitive), "decisions that chose a primitive action", "is-prim");
        cell("skills", fmtInt(s.skill), isMultiStep ? "environment steps executed under capability control" : "decisions that chose a skill", "is-skill");
        cell("skill % decisions", s.skillDecisionPct === null ? "–" : `${s.skillDecisionPct.toFixed(1)}%`, "share of policy decisions that selected a skill", "is-skill");
        cell("skill % env steps", s.skillStepPct === null ? "–" : `${s.skillStepPct.toFixed(1)}%`,
            `share of environment steps executed by a skill (one decision covers ${A.stepsPerSelection} step${A.stepsPerSelection === 1 ? "" : "s"})`, "is-skill");
        if (isMultiStep) {
            let runs = 0;
            for (let i = 0; i < s.decisions; i++) {
                const d = A.decisions[i];
                if (d.skill && d.optionStep === 0) runs++;
            }
            cell("option runs", fmtInt(runs), "multi-step capability executions started up to this step", "is-skill");
            if (runs > 0) cell("mean option len", (s.skill / runs).toFixed(1), "average environment steps per capability execution so far", "is-skill");
        }
    }
    cell("pellets", fmtInt(s.pellets), "pellets collected by the decisions so far, reconstructed from the game state" + (A.startPellets ? ` (${fmtInt(A.startPellets)} more were eaten during the no-op start)` : ""));
    if (s.powerPellets > 0) cell("power pellets", fmtInt(s.powerPellets), "power pellets collected so far, reconstructed from the game state");
    if (s.ghostsEaten > 0) cell("ghosts eaten", fmtInt(s.ghostsEaten), "frightened ghosts eaten so far, reconstructed from the game state");
    cell("lives lost", fmtInt(s.livesLost), "reconstructed from the game state", s.livesLost > 0 ? "is-warn" : "");
}

function setModeButtons() {
    const A = analysis;
    const isMultiStep = A?.isHybrid && A.decisions.some((d) => d.optionStep !== null);
    for (const b of document.querySelectorAll("#act-modes button")) {
        const m = b.dataset.mode, off = m === "skills" && !(A && A.isHybrid);
        b.disabled = off || !A; b.classList.toggle("active", m === feedMode);
        if (m === "skills" && off) b.title = "Only hybrid replays carry skill telemetry";
    }
    const noteText = $("act-note-text"), noteTip = $("act-note-tip");
    if (feedMode === "skills" && A?.isHybrid) {
        noteText.textContent = isMultiStep ? "Multi-step capability executions (hover for details)" : "Single-step capability selections (hover for details)";
        noteTip.textContent = isMultiStep
            ? "Each capability execution starts on a policy decision (option_step = 0) and continues until its termination condition or max_option_steps."
            : "A single-step capability executes one environment step per selection. The policy makes a new decision at every step. Consecutive selections of the same capability are grouped for display.";
    } else if (feedMode === "moves") {
        noteText.textContent = "Grouped moves · click any row to seek";
        noteTip.textContent = "Repeated choices are grouped (×n); the probability is the first choice's. Routine noops while Pac-Man keeps moving are counted inside the move. Hover any row for details.";
    } else if (feedMode === "moments") {
        noteText.textContent = "Key gameplay events · click to seek";
        noteTip.textContent = "Power pellets, ghosts eaten, fruit, lives lost, level clears, and long pellet-less stretches. Gameplay events are reconstructed by deterministically re-running the recorded actions in the verified WASM engine (and skill streaks from consecutive recorded selections); entries taken directly from the replay's recorded outcome are labelled \"recorded\". Pellet-by-pellet counts are in the summary above.";
    } else if (feedMode === "rewards") {
        noteText.textContent = "Grouped reward events · click any row to seek";
        updateRewardsNoteTip();
        $("act-note").querySelector(".sfv-tip").hidden = false;
        return;
    } else {
        noteText.textContent = "";
        noteTip.textContent = "";
    }
    $("act-note").querySelector(".sfv-tip").hidden = !noteTip.textContent;
}

function updateRewardsNoteTip() {
    if (feedMode !== "rewards") return;
    const noteTip = $("act-note-tip");
    const rs = rewardStore?.getState();
    const reconstructed = rs?.status === "ready" && rs.timeline?.source === "reconstructed";
    const paragraphs = [
        "Shows raw environment rewards, distinct from gameplay score and normalized training rewards. Consecutive identical events are grouped, and zero-reward steps are hidden. Hover any row to view component weights.",
        ...(reconstructed ? ["Reconstructed rewards are calculated using the recording's saved reward weights and current core reward formulas."] : []),
    ];
    noteTip.replaceChildren(...paragraphs.map((text) => {
        const p = document.createElement("p");
        p.textContent = text;
        return p;
    }));
}

function renderRewardHeader(k) {
    const sub = $("act-rew-sub");
    const head = $("act-rew-head");
    const show = feedMode === "rewards";
    sub.hidden = !show;
    head.hidden = !show;
    if (!show) return;
    updateRewardsNoteTip();
    const rs = rewardStore?.getState();
    const totalEl = $("act-rew-total");
    const objEl = $("act-rew-obj");
    const scaleEl = $("act-rew-scale");
    if (!rs || rs.status === "idle") {
        objEl.textContent = "—";
        scaleEl.textContent = "—";
        totalEl.textContent = "—";
        totalEl.className = "rew-num zero";
        return;
    }
    objEl.textContent = rs.objective || "custom";
    if (rs.status === "loading") {
        scaleEl.textContent = "Loading…";
        totalEl.textContent = "…";
        totalEl.className = "rew-num zero";
        return;
    }
    if (rs.status !== "ready" || !rs.timeline) {
        scaleEl.textContent = "Unavailable";
        totalEl.textContent = "—";
        totalEl.className = "rew-num zero";
        return;
    }
    const st = rewardStateAt(rs.timeline, k);
    const tone = valueTone(st.total);
    totalEl.textContent = formatRewardValue(st.total);
    totalEl.className = `rew-num ${tone}`;
    const reconstructed = rs.timeline.source === "reconstructed";
    scaleEl.textContent = reconstructed ? "Reconstructed" : "Recorded";
}

function renderFeed(k) {
    const A = analysis, rows = $("act-rows"), box = $("act-feed");
    renderRewardHeader(k);
    if (!A) { if (feed.analysis !== null || feed.end) resetFeed(); $("act-empty").textContent = ""; syncEarlierButton(); return; }
    if (feedMode === "skills" && !A.isHybrid) feedMode = "moves";
    if (feed.analysis !== A || feed.mode !== feedMode) { resetFeed(); feed.analysis = A; feed.mode = feedMode; }
    const rs = feedMode === "rewards" ? rewardStore?.getState() : null;
    const entries = feedMode === "rewards" ? (rs?.status === "ready" ? rs.events : []) : feedEntries(A, feedMode);
    const count = visibleCount(entries, k);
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
    // refresh in-progress grouped rows (moves: only newest; rewards: any active component streak)
    if (feed.mode === "rewards") {
        for (const child of [...rows.children]) refreshRow(child, A, k);
    } else {
        refreshRow(feed.prevLast, A, k);
    }
    const last = refreshRow(rows.lastChild, A, k);
    feed.prevLast = last;
    // highlight the newest entry: the move or event the replay is at
    if (feed.latest) feed.latest.classList.remove("latest");
    feed.latest = last && (feed.mode === "moves" || Number(last.dataset.k) === k || (feed.mode === "rewards" && last._entry && last._entry.startStep <= k && k <= last._entry.endStep)) ? last : null;
    feed.latest?.classList.add("latest");
    syncEarlierButton();
    if (feedMode === "rewards" && rs && rs.status !== "ready") {
        $("act-empty").textContent = rs.reason || "";
    } else {
        $("act-empty").textContent = count === 0 ? (entries.length === 0 ? "nothing of this kind in this replay" : "nothing yet: entries appear as the replay reaches them") : "";
    }
    // while following, stay at the bottom after every render, also when rows only grew taller (a grouped row extending) without a new row
    if (actStick && (rows.childElementCount !== before || box.scrollHeight - box.scrollTop - box.clientHeight > 1)) box.scrollTop = box.scrollHeight;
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
// Following the latest entry (actStick) switches OFF only when the user scrolls UP away from the bottom, and back ON whenever the feed is at
// the bottom. A scroll event that is not an upward move (layout shifts from rows growing or being trimmed, our own scroll to the bottom) never
// switches it off, which is what used to lose the "follow" state after "jump to latest".
let feedLastTop = 0;
$("act-feed").addEventListener("scroll", () => {
    const box = $("act-feed");
    if (box.scrollHeight - box.scrollTop - box.clientHeight < 30) actStick = true;
    else if (box.scrollTop < feedLastTop) actStick = false;
    feedLastTop = box.scrollTop;
    $("act-latest").hidden = actStick || feed.end === 0;
});
$("act-latest").addEventListener("click", () => {
    actStick = true; feed.expanded = false; renderedK = -1; renderActivity();
    const box = $("act-feed"); box.scrollTop = box.scrollHeight; feedLastTop = box.scrollTop;
    $("act-latest").hidden = true;
});
$("act-earlier").addEventListener("click", () => {
    if (!analysis || feed.start === 0) { syncEarlierButton(); return; }
    // the same entries the feed shows (Rewards: the reward events, not the move list)
    const entries = currentFeedEntries(analysis), box = $("act-feed"), rows = $("act-rows"), h = box.scrollHeight;
    const from = Math.max(0, feed.start - ROW_WINDOW);
    rows.prepend(...entries.slice(from, feed.start).map((e) => makeRow(e, analysis, player ? player.k : 0)));
    feed.start = from; feed.expanded = true;
    box.scrollTop += box.scrollHeight - h;
    document.body.dataset.activityRows = String(rows.childElementCount);
    syncEarlierButton();
});
$("act-rows").addEventListener("click", (ev) => { const r = ev.target.closest(".arow"); if (r) seekTo(Number(r.dataset.k)); });
$("act-rows").addEventListener("keydown", (ev) => {
    if (ev.key !== "Enter" && ev.key !== " ") return;
    const r = ev.target.closest(".arow");
    if (r) { ev.preventDefault(); seekTo(Number(r.dataset.k)); }
});

function fmtStepRate(rate) {
    return Number.isInteger(rate) ? String(rate) : rate.toFixed(1).replace(/\.0$/, "");
}

function renderTimeline() {
    const tl = $("timeline");
    if (!player || !replay) {
        $("time-elapsed").textContent = "00:00";
        $("time-total").textContent = "00:00";
        $("timeline-step").textContent = "Step 0 / 0";
        tl.style.setProperty("--tl-pct", "0%");
        return;
    }
    const totalSec = totalDurationSeconds(replay, analysis);
    const elapsedSec = elapsedSecondsAt(replay, analysis, player.k);
    const useHours = totalSec >= 3600;
    $("time-elapsed").textContent = formatClock(elapsedSec, useHours);
    $("time-total").textContent = formatClock(totalSec, useHours);
    $("timeline-step").textContent = `Step ${player.k.toLocaleString("en-US")} / ${player.n.toLocaleString("en-US")}`;
    const pctPos = player.n > 0 ? (player.k / player.n) * 100 : 0;
    tl.style.setProperty("--tl-pct", `${pctPos.toFixed(2)}%`);
}

const MARKER_TYPES = new Set(["level_complete", "life_lost", "ghost_eaten", "power_pellet"]);
function renderTimelineMarkers() {
    const host = $("timeline-markers"), leg = $("timeline-legend");
    host.replaceChildren();
    leg.replaceChildren();
    leg.hidden = true;
    if (!analysis || !player || player.n <= 0) return;
    const seenTypes = new Set();
    const marks = [];
    for (const ev of analysis.events) {
        if (!MARKER_TYPES.has(ev.type)) continue;
        seenTypes.add(ev.type);
        const m = el("span", `tl-mark ${ev.type}`);
        m.style.left = `${(Math.min(player.n, Math.max(0, ev.k)) / player.n * 100).toFixed(2)}%`;
        marks.push(m);
    }
    host.append(...marks);
    const bits = [];
    if (seenTypes.has("level_complete")) bits.push(["lvl", "level"]);
    if (seenTypes.has("life_lost")) bits.push(["life", "life"]);
    if (seenTypes.has("ghost_eaten")) bits.push(["ghost", "ghost"]);
    if (bits.length) {
        for (const [cls, label] of bits) {
            const s = el("span", "");
            s.append(el("span", `tl-dot ${cls}`), label);
            leg.append(s);
        }
        leg.hidden = false;
    }
}

let timelineHovering = false, timelineScrubbing = false;
function stepForClientX(clientX) {
    const tl = $("timeline");
    const rect = tl.getBoundingClientRect();
    if (!player || rect.width <= 0) return 0;
    const f = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    return Math.round(f * player.n);
}
function showSeekTip(step) {
    if (!player || !replay) return;
    const tip = $("timeline-tip"), wrap = $("timeline-wrap");
    const pos = Math.max(0, Math.min(player.n, Math.round(step)));
    const totalSec = totalDurationSeconds(replay, analysis);
    const sec = elapsedSecondsAt(replay, analysis, pos);
    tip.textContent = `${formatClock(sec, totalSec >= 3600)} · Step ${pos.toLocaleString("en-US")}`;
    tip.hidden = false;
    const wrapW = wrap.clientWidth, tipW = tip.offsetWidth;
    const rawX = player.n > 0 ? (pos / player.n) * wrapW : 0;
    const clampedX = wrapW > tipW ? Math.max(tipW / 2, Math.min(wrapW - tipW / 2, rawX)) : wrapW / 2;
    tip.style.left = `${clampedX}px`;
}
function hideSeekTip() {
    $("timeline-tip").hidden = true;
}

function drawReplay() {
    syncPlayback();
    if (!player) {
        drawIdleCanvas();
        setReplayControlsEnabled(false);
        lastHudKey = "";
        hud.replaceChildren();
        if (!$("replay-meta").textContent) {
            $("replay-meta").textContent = "Select a replay to view its model details, training configuration, and WASM verification.";
        }
        renderTimeline();
        renderActivity();
        return;
    }
    const o = player.obs;
    draw(o, heat?.current());
    renderActivity();
    renderHud([
        ["step", `${fmtInt(player.k)}/${fmtInt(player.n)}`],
        ["score", fmtInt(o.score), "hud-score"],
        ["lives", fmtInt(o.lives)],
        ["level", fmtInt(o.level + 1)],
        ["pellets left", fmtInt(pelletsLeft(o))],
        ["deaths", fmtInt(player.deaths())],
    ], player.k === player.n ? ["END", "hud-end"] : null);
    $("timeline").value = player.k;
    renderTimeline();
    $("play").textContent = playing ? "Pause" : "Play";
    // telemetry of the step just played (the policy's distribution before it chose that action)
    const i = Math.max(0, player.k - 1), tel = replay.telemetry;
    // a hybrid replay's `actions` are the executed primitive actions; the policy's own choice is the activity analysis' `selected`
    // (telemetry.decisions) or, in recordings with the top-level hybrid block, hybrid.selected
    const h = hy(), executed = replay.actions[i];
    const chosen = analysis?.decisions[i]?.selected ?? (h ? h.selected[i] : executed);
    // the five moves read "No option", "Up", "Down", "Left", "Right"; skill names stay as recorded
    const fmtMove = (label) => { const s = label === "noop" ? "no option" : String(label); return s.charAt(0).toUpperCase() + s.slice(1); };
    const nameOf = (a) => { const s = analysis ? actionLabel(analysis, a) : actionName(a) ?? `action ${a}`; return isSkill(a) ? String(s) : fmtMove(s); };
    const execName = fmtMove(ACTIONS[executed] ?? String(executed));
    const withArrow = (a, name) => (a >= 1 && a < ARROWS.length ? `${ARROWS[a]} ${name}` : name);       // ▲ ▼ ◀ ▶ for the four moves
    // multi-step hybrid recordings (telemetry.option_step): 0 = a policy decision, j > 0 = step j + 1 of a capability that kept control
    // (the policy did not decide; its probabilities and value are those of the decision that started the capability)
    const optStep = Array.isArray(tel?.option_step) ? tel.option_step[i] : undefined;
    const optEnd = Array.isArray(tel?.option_end) ? tel.option_end[i] : "";
    let optLen = 0;
    if (optStep !== undefined) { let j = i - optStep; optLen = 1; while (j + optLen < tel.option_step.length && tel.option_step[j + optLen] > 0) optLen++; }
    const optText = optStep === undefined || !isSkill(chosen) ? "" :
        `   [capability step ${optStep + 1} of ${optLen}${optStep > 0 ? ", still running (no new policy decision)" : ", started by the policy"}` +
        `${optEnd ? `; ended: ${optEnd.replace(/_/g, " ")}` : ""}]`;
    const isHybridReplay = Boolean(h || analysis?.isHybrid);
    $("probs-box").classList.toggle("is-hybrid", isHybridReplay);
    const selection = replay.source?.deterministic ? "Deterministic selection" : "Stochastic selection";
    $("probs-step").textContent = player.k === 0 ? `Next: step 1 · ${selection}` : `Step ${fmtInt(i + 1)} · ${selection}`;
    $("sel-tip-wrap").hidden = false;                // its help tip explains both selection modes
    // the three cells are built once and updated in place every step, so a help tip the pointer is on stays open while the replay plays
    const fact = (k, v, sub = "", title = "", tip = "", vCls = "") => {
        let c = actionCells.get(k);
        if (!c) {
            c = el("div", "ra-cell");
            c.append(el("span", "ra-k", k), el("span", "ra-v"));
            actionCells.set(k, c);
        }
        const key = c.querySelector(".ra-k"), val = c.querySelector(".ra-v");
        if (tip) {
            const t = helpTip(`ra-tip-${k.replace(/\W+/g, "-").toLowerCase()}`, `About ${k.toLowerCase()}`, tip);   // updates its text
            if (t.parentNode !== key) key.append(t);
        }
        const cls = "ra-v" + (vCls ? ` ${vCls}` : "");
        if (val.className !== cls) val.className = cls;
        if (val.textContent !== v) val.textContent = v;
        let subEl = c.querySelector(".ra-sub");
        if (sub && !subEl) c.append(subEl = el("span", "ra-sub"));
        if (subEl) { if (sub) subEl.textContent = sub; else subEl.remove(); }
        if (title) c.title = title; else c.removeAttribute("title");
        return c;
    };
    const capSub = optText ? optText.trim().replace(/^\[|\]$/g, "") : "";
    const cells = [
        fact("Policy Selected", nameOf(chosen), capSub, "", "", isSkill(chosen) ? "chip" : ""),   // cyan marks skills only, never plain moves
        fact("Executed Action", isHybridReplay ? withArrow(executed, execName) : withArrow(chosen, nameOf(chosen)), "",
            isHybridReplay ? "The primitive move the game received this step" : "The move the game received this step"),
        fact("Value Estimate", tel?.value ? tel.value[i].toFixed(2) : "—", "", "",
            tel?.value ? "The critic's estimate of the reward still to come from this state, discounted the way PPO was trained. "
                + "It is a prediction, not points scored: it usually rises near pellets and power pellets and falls just before a life is lost."
                : "Value estimates are not recorded in this replay file."),
    ];
    const ra = $("replay-action");
    if (ra.children.length !== cells.length || cells.some((c, n) => ra.children[n] !== c)) ra.replaceChildren(...cells);
    // skill availability: telemetry.action_mask (decoded by activity.mjs, one bit per move and skill) or the legacy hybrid.available
    const avail = analysis?.decisions[i]?.available ?? (h ? h.available[i] : null);
    if (isHybridReplay && root.classList.contains("in-lab")) {
        const manifest = h?.manifest_hash ?? tel?.hybrid?.manifest_hash;
        const skills = (avail || []).map((ok, a) => [a, ok]).filter(([a]) => isSkill(a));
        $("replay-skill").textContent = "skills available at this step: " +
            (skills.length ? skills.map(([a, ok]) => `${nameOf(a)} ${ok ? "yes" : "no"}`).join(", ") : avail ? "none" : "not recorded") +
            ` | manifest ${String(manifest || "?").slice(0, 12)}`;
    } else $("replay-skill").textContent = "";
    // lock #probs-box height to its high-water mark for the loaded replay so wrapping never bounces the layout during playback
    const pb = $("probs-box");
    const curH = pb.offsetHeight;
    if (curH > probsBoxMinH) { probsBoxMinH = curH; pb.style.minHeight = `${probsBoxMinH}px`; }
    // further per-step series a recording may carry (record(..., extra_telemetry)); shown only where recorded. The series the
    // Activity panel already shows (action_mask, decisions) are left out.
    const shown = new Set(["action_probs", "value", "action_mask", "decisions", "option_step", "option_end", "rewards"]);
    const extra = Object.entries(tel || {}).filter(([k, v]) => !shown.has(k) && Array.isArray(v) && v[i] !== undefined);
    $("replay-extra").textContent = extra.map(([k, v]) => `${k}: ${typeof v[i] === "object" ? JSON.stringify(v[i]) : v[i]}`).join(" | ");
    const probs = tel?.action_probs?.[i];
    const box = $("probs");
    box.replaceChildren();
    $("probs-note").hidden = !(probs && isHybridReplay && avail);
    if (!probs) { box.textContent = "no action-probability telemetry in this recording"; return; }
    probs.forEach((p, a) => {
        const label = String(nameOf(a));
        const skill = isSkill(a), picked = a === chosen, masked = Boolean(avail && avail[a] === false);
        const name = el("span", "p-name" + (skill ? " skill" : "") + (picked ? " chosen" : "") + (masked ? " masked" : ""), label.slice(0, 24));
        name.title = label + (masked ? " (masked / unavailable)" : "");
        const track = el("div", "bar-track");
        const bar = el("div", "bar" + (skill ? " skill" : "") + (picked ? " chosen" : ""));
        bar.style.width = `${(p * 100).toFixed(1)}%`;
        track.append(bar);
        const val = el("span", "p-val" + (skill ? " skill" : "") + (picked ? " chosen" : ""), `${(p * 100).toFixed(1)}%`);
        box.append(name, track, val);
    });
}

async function reachedEnd() {
    const ended = player, token = loadToken;
    const r = await ended.check();
    if (token !== loadToken || player !== ended || ended.k !== ended.n) return;
    ends++;
    document.body.dataset.replayEnd = r.ok ? "match" : "mismatch";
    document.body.dataset.replayEnds = String(ends);
    const o = r.outcome;
    $("replay-result").className = r.ok ? "ok" : "bad";
    const pList = Array.isArray(o.pellets_per_level) ? o.pellets_per_level : [];
    const pText = pList.length > 6 ? `${fmtInt(pList.reduce((a, b) => a + b, 0))} total (${fmtInt(pList.length)} levels)` : JSON.stringify(pList);
    $("replay-result").textContent = r.ok
        ? `Playback end matches the recording: score ${fmtInt(o.score)}, pellets ${pText}, ` +
          `levels cleared ${fmtInt(o.levels_cleared)}, deaths ${fmtInt(o.deaths)}, ${fmtInt(o.game_ticks)} ticks, digest ${o.final_obs_digest}`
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
function beginReplayRequest(ref) {
    const token = ++loadToken;
    pendingRecording = ref;
    playing = false; acc = 0;
    setReplayControlsEnabled(false);
    syncPlayback();
    return token;
}

function failReplayRequest(token, message) {
    if (token !== loadToken) return;
    pendingRecording = null;
    setReplayControlsEnabled(Boolean(player));
    if (listFile) $("replay-select").value = listFile;
    syncPlayback();
    showOpenError(message);
}

async function openReplay(source, ref, token) {
    try {
        const data = typeof source === "string" ? JSON.parse(source) : source;
        const problem = replayProblem(data);
        if (problem) throw new Error(problem);
        if (token !== loadToken || !await loadReplay(data, ref, token) || token !== loadToken) return;
        document.body.dataset.replayError = "";
        const fromList = listEntries.some(e => e.recording_id === ref.recording_id);
        if (fromList) {
            listInfo.set(ref.recording_id, fileInfo(data, ref)); replayDataMap.set(ref.recording_id, data);
            listFile = ref.recording_id;
            $("replay-select").value = listFile;
            const info = listInfo.get(listFile);
            if (listFilter !== "all" && (listFilter === "hybrid") !== info.isHybrid) listFilter = "all";
            renderList();
        } else listFile = null;
        pendingRecording = null;
        setReplayControlsEnabled(true);
        markSelected(true);
        syncPlayback();
        $("replay-pick").hidden = fromList;
        $("rl-opened").hidden = fromList;
        $("rl-opened").textContent = fromList ? "" : `showing ${ref.file} (not in this list)`;
    } catch (e) {
        failReplayRequest(token, `${ref.file}: cannot open replay: ${e.message}`);
    }
}

function setReplayControlsEnabled(enabled) {
    for (const id of ["play", "step-back", "step-fwd", "restart", "timeline", "speed"]) {
        const ctrl = $(id);
        if (ctrl) ctrl.disabled = !enabled;
    }
}

function showOpenError(msg) {
    if (!player) $("replay-meta").textContent = msg;
    $("replay-verify").className = "bad";
    $("replay-verify").textContent = player ? `${msg} (the previously loaded replay is still shown)` : msg;
    if (!player) setReplayControlsEnabled(false);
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
// One row per index entry. The catalogue shows a simple "Loading…" placeholder until entries and their metadata
// are ready, then renders the grouped cards with proper model names and metadata. The hidden #replay-select stays
// the selection model: a row click sets it and dispatches "change", exactly like the URL (?replay=) and checks do.
let listEntries = [], listFile = null, listGrouped = false, listFilter = "all", listReady = false, listLoadToken = 0;

function hideInitialPageLoader() {
    const loader = $("replays-loader");
    if (loader) loader.hidden = true;
}
const listInfo = new Map();                          // file -> fileInfo(replay), filled in the background after the first replay loads
const replayDataMap = new Map();                     // file -> parsed replay JSON (for standalone leaderboard fallback)
const LIST_ENRICH_MAX = 400;                         // replay files read for their metadata (about 50 KB each); later rows keep their index title

const fmtSteps = (n) => (n >= 1e6 && n % 1e5 === 0 ? `${n / 1e6}M` : n >= 1e3 ? `${Math.round(n / 1e3)}k` : String(n));
const fmtInt = (n) => Number(n).toLocaleString("en-US");
const ckName = (ck) => (ck === "final" ? "final model" : ck != null && ck !== "" ? `checkpoint ${typeof ck === "number" ? fmtSteps(ck) : ck}` : "model ?");

function replayStepLimits(data, entry = null) {
    const s = data?.source ?? {};
    const expEv = data?.experiment?.evaluation ?? {};
    const eff = s.max_episode_steps ?? data?.engine?.max_episode_steps ?? entry?.max_episode_steps ?? null;
    const cfg = s.configured_max_episode_steps ?? expEv.configured_max_episode_steps ?? data?.experiment?.config?.env?.max_episode_steps ?? entry?.configured_max_episode_steps ?? null;
    const extended = Boolean(s.extended_evaluation || expEv.extended || entry?.extended_evaluation || (eff != null && cfg != null && Number(eff) !== Number(cfg)));
    return { maxEpisodeSteps: eff, configuredMaxEpisodeSteps: cfg, extendedEvaluation: extended };
}

function fileInfo(data, entry = null) {
    const s = data.source ?? {};
    let policy = null, isHybrid = false;
    try { const v = replayVariant(data, entry?.classification); policy = v.label + (v.inferred ? " (inferred)" : ""); isHybrid = v.executesCapabilities; } catch { /* no policy line */ }
    const lineage = replayLineage(data);
    const limits = replayStepLimits(data, entry);
    return { run: entry?.owner_display_name ?? entry?.owner_name ?? canonicalReplayRun(data) ?? null, checkpoint: s.checkpoint ?? null, timesteps: lineage.current, lineage, isHybrid,
             engineMode: replayEngineMode(data),
             suite: s.suite ?? null, episode: s.episode ?? null, deterministic: s.deterministic ?? entry?.deterministic ?? null,
             evalHash: s.eval_hash ?? entry?.eval_hash ?? null,
             ...limits,
             seed: s.seed ?? s.training?.seed ?? null, policy,
             score: data.outcome?.score ?? null,
             levelsCleared: data.outcome?.levels_cleared ?? null };
}

// what a row shows: from the replay file once read, else what the index title says
function describe(e) {
    const i = listInfo.get(e.recording_id);
    if (i && !i.missing) {
        return { run: i.run ?? "run ?", checkpoint: i.checkpoint, suite: i.suite, episode: i.episode,
                 maxEpisodeSteps: i.maxEpisodeSteps, configuredMaxEpisodeSteps: i.configuredMaxEpisodeSteps, extendedEvaluation: i.extendedEvaluation,
                 lineage: i.lineage, steps: i.timesteps, policy: i.policy, isHybrid: i.isHybrid,
                 score: i.score, levelsCleared: i.levelsCleared, missing: false };
    }
    const p = (e.title || "").split(" | ");
    const steps = (p[2] || "").match(/^([\d,]+) steps(?: \((.+)\))?/);
    const known = p.length >= 3 && /^seed \d+$/.test(p[1]) && steps;
    return { run: e.owner_display_name || (known ? p[0] : e.title || e.file), checkpoint: e.checkpoint ?? null, suite: e.suite ?? null, episode: e.episode ?? null,
             maxEpisodeSteps: e.max_episode_steps ?? null, configuredMaxEpisodeSteps: e.configured_max_episode_steps ?? null, extendedEvaluation: Boolean(e.extended_evaluation),
             lineage: null, steps: known ? Number(steps[1].replace(/,/g, "")) : null, isHybrid: false,
             policy: null, score: null, levelsCleared: null, missing: Boolean(i?.missing) };
}

function groupRowTitle(d) {
    const parts = [];
    if (d.suite) parts.push(d.suite);
    if (d.episode != null) parts.push(`ep ${fmtInt(d.episode)}`);
    if (d.checkpoint != null && d.checkpoint !== "final") parts.push(ckName(d.checkpoint));
    return parts.length ? parts.join(" · ") : (d.run || "recording");
}

function listRow(e, inGroup) {
    const d = describe(e), lin = d.lineage;
    const b = el("button", "rrow" + (inGroup ? " in-group" : "") + (d.isHybrid ? " is-hybrid" : ""));
    b.type = "button"; b.dataset.file = e.file; b.dataset.recordingId = e.recording_id; b.setAttribute("role", "option"); b.setAttribute("aria-selected", "false");
    b.title = e.title || d.run;
    const extTag = d.extendedEvaluation && d.maxEpisodeSteps != null
        ? el("span", "r-tag r-ext", `${fmtInt(d.maxEpisodeSteps)} max steps`)
        : null;
    if (!inGroup) {
        const head = el("span", "r-run", d.run);
        if (extTag) head.append(extTag);
        b.append(head);
    } else {
        const head = el("span", "r-ck", groupRowTitle(d));
        if (extTag) head.append(extTag);
        b.append(head);
    }
    if (d.policy) b.append(el("span", "r-pol", d.policy));
    const metaParts = [];
    if (d.score != null) metaParts.push(`Score ${fmtInt(d.score)}`);
    if (d.levelsCleared != null) metaParts.push(`${fmtInt(d.levelsCleared)} ${d.levelsCleared === 1 ? "level" : "levels"} cleared`);
    const ppoSteps = lin?.verified && lin.cumulative != null ? lin.cumulative : (!lin?.incomplete && d.steps != null ? d.steps : null);
    if (ppoSteps != null) metaParts.push(`${fmtInt(ppoSteps)} PPO steps`);
    if (metaParts.length) b.append(el("span", "r-id", metaParts.join(" · ")));
    else if (d.missing) b.append(el("span", "r-id", "replay file not found"));
    const status = el("span", "r-id r-playback"); status.hidden = true; b.append(status);
    return b;
}

function updateListFilters() {
    let hasHybrid = false, hasStandard = false;
    for (const e of listEntries) {
        const info = listInfo.get(e.recording_id);
        if (!info || info.missing) continue;
        if (info.isHybrid) hasHybrid = true; else hasStandard = true;
    }
    const bar = $("rl-filters");
    bar.hidden = !(hasHybrid && hasStandard);
    if (bar.hidden) listFilter = "all";
    for (const btn of bar.querySelectorAll("button[data-filter]")) {
        const on = btn.dataset.filter === listFilter;
        btn.classList.toggle("active", on);
        btn.setAttribute("aria-selected", String(on));
    }
}

function showListLoading() {
    const box = $("replay-list");
    if (!box) return;
    const msg = el("div", "afoot", "Loading…");
    msg.setAttribute("role", "status");
    msg.setAttribute("aria-live", "polite");
    box.replaceChildren(msg);
    $("rl-count").textContent = "";
    $("rl-filters").hidden = true;
}

function renderList() {
    const box = $("replay-list");
    if (!listReady || !listEntries.length) return;
    updateListFilters();
    const visible = listFilter === "all" ? listEntries : listEntries.filter((e) => {
        const info = listInfo.get(e.recording_id);
        if (!info || info.missing) return true;
        return listFilter === "hybrid" ? info.isHybrid : !info.isHybrid;
    });
    $("rl-count").textContent = listFilter === "all" ? String(listEntries.length) : `${visible.length}/${listEntries.length}`;
    const top = box.scrollTop, focused = document.activeElement?.closest?.(".rrow")?.dataset.recordingId;
    const nodes = [];
    if (listGrouped) {
        const groups = new Map();
        for (const e of visible) { const r = e.owner_id || describe(e).run; if (!groups.has(r)) groups.set(r, []); groups.get(r).push(e); }
        for (const list of groups.values()) {
            const run = describe(list[0]).run;
            if (list.length === 1) { nodes.push(listRow(list[0], false)); continue; }
            const g = el("div", "rgroup"); g.setAttribute("role", "group"); g.setAttribute("aria-label", run);
            g.append(el("div", "rgroup-head", run), ...list.map((e) => listRow(e, true)));
            g.firstChild.append(el("span", "r-count", `${list.length} recordings`));
            nodes.push(g);
        }
    } else nodes.push(...visible.map((e) => listRow(e, false)));
    box.replaceChildren(...nodes);
    box.scrollTop = top;
    if (focused) box.querySelector(`.rrow[data-recording-id="${CSS.escape(focused)}"]`)?.focus({ preventScroll: true });
    markSelected(false);
}

// highlight the listed replay that is loaded (none for an opened file); reveal: scroll the list (only the list, never the page) to it
function markSelected(reveal) {
    const box = $("replay-list");
    let on = null;
    const state = playbackState();
    for (const r of box.querySelectorAll(".rrow")) {
        const s = r.dataset.recordingId === listFile && !pendingRecording;
        r.setAttribute("aria-selected", String(s)); r.tabIndex = s ? 0 : -1; if (s) on = r;
        const phase = r.dataset.recordingId === state.recordingId ? state.status : "";
        r.dataset.playbackState = phase || "";
        const status = r.querySelector(".r-playback");
        status.hidden = !phase; status.textContent = phase ? phase[0].toUpperCase() + phase.slice(1) : "";
    }
    if (!on) { const first = box.querySelector(".rrow"); if (first) first.tabIndex = 0; }
    if (on && reveal) {
        const t = on.offsetTop, b = t + on.offsetHeight;
        if (t < box.scrollTop) box.scrollTop = t - 24; else if (b > box.scrollTop + box.clientHeight) box.scrollTop = b - box.clientHeight;
    }
}

// read each listed replay's own metadata (a few at a time), then show the list grouped by run
async function enrichList(token = listLoadToken) {
    const todo = listEntries.filter((e) => !listInfo.has(e.recording_id)).slice(0, LIST_ENRICH_MAX);
    let next = 0;
    const worker = async () => {
        while (next < todo.length) {
            const e = todo[next++];
            try {
                const r = await fetch(e.fetch_url || (REPLAY_DIR + e.file));
                if (r.ok) {
                    const data = await r.json();
                    listInfo.set(e.recording_id, fileInfo(data, e));
                    replayDataMap.set(e.recording_id, data);
                } else listInfo.set(e.recording_id, { missing: true });
            } catch { /* unreadable: the row keeps its index title */ }
        }
    };
    await Promise.all([worker(), worker(), worker(), worker()]);
    if (token !== listLoadToken) return;
    listGrouped = true;
    listReady = true;
    renderList();
    document.body.dataset.replayList = "ok";
    document.body.dataset.replaysLoaded = String(listEntries.length);
    if (listFile) markSelected(true);
    leaderboard?.setReplayFallback(listEntries, replayDataMap);
}

$("replay-list").addEventListener("click", (ev) => {
    const r = ev.target.closest(".rrow");
    if (!r) return;
    const sel = $("replay-select");
    if (sel.value === r.dataset.recordingId && listFile === r.dataset.recordingId && !pendingRecording) return;
    sel.value = r.dataset.recordingId;
    sel.dispatchEvent(new Event("change"));
});
$("replay-list").addEventListener("keydown", (ev) => {
    const rows = [...$("replay-list").querySelectorAll(".rrow")], i = rows.indexOf(document.activeElement);
    const to = ev.key === "ArrowDown" ? i + 1 : ev.key === "ArrowUp" ? i - 1 : ev.key === "Home" ? 0 : ev.key === "End" ? rows.length - 1 : null;
    if (to === null || i < 0 || !rows[to]) return;
    ev.preventDefault();
    rows[to].focus();
});

// ---- About panel: the model that played (left) and the recorded game (below) ---------------------------------------------------
// Model facts come from the replay's own metadata; the Recorded game block is the FINAL result of the recording, not the live values during playback.
const ORIGIN_STATUS = { llm_experimental: "experimental", human_reference: "human_reference", llm_predictive: "predictive_dev", diagnostic: "diagnostic", llm: "registered_production" };

function replayCapabilities(data) {
    const exp = data.experiment ?? {};
    const lin = exp.lineage ?? exp.extensions?.lineage;
    const rows = Array.isArray(lin?.capabilities) && lin.capabilities.length ? lin.capabilities
        : Array.isArray(exp.extensions?.skills?.skills) ? exp.extensions.skills.skills : [];
    return rows.filter((c) => c && (c.skill_id || c.name)).map((c) => ({
        name: c.name || c.skill_id, skill_id: c.skill_id ?? null, version: c.version ?? null, origin: c.origin ?? null,
        status: ORIGIN_STATUS[c.origin] ?? "registered_other",
    }));
}

function aboutFact(label, value, title, tip) {
    const row = el("div", "ab-fact");
    const k = el("span", "ab-k", label);
    if (tip) k.append(tip);
    row.append(k);
    const v = el("span", "ab-v");
    if (value instanceof Node) v.append(value); else v.textContent = value;
    if (title) v.title = title;
    row.append(v);
    return row;
}

function aboutStat(label, value, big) {
    const s = el("div", "ab-stat" + (big ? " big" : ""));
    s.append(el("span", "ab-stat-v", value), el("span", "ab-stat-k", label));
    return s;
}

// duration, shown in the same clock format as the timeline total; refreshed once the verified analysis has the exact engine ticks
function updateAboutDuration() {
    const cell = $("ab-duration");
    if (cell && replay) cell.textContent = formatClock(totalDurationSeconds(replay, analysis), totalDurationSeconds(replay, analysis) >= 3600);
}

function buildAboutFacts(data, ref, model = null, skills = []) {
    const s = data.source ?? {};
    const lin = effectiveReplayLineage(replayLineage(data), model);
    const variant = replayVariant(data, ref.classification ?? model?.classification);
    const caps = effectiveReplayCapabilities(replayCapabilities(data), model, skills);
    const inLab = root.classList.contains("in-lab");
    const facts = el("div", "ab-facts");
    facts.append(aboutFact("Policy", variant.label + (variant.inferred ? " (inferred)" : ""),
        variant.inferred ? "This file has no training configuration, so the policy type is inferred" : null));
    if (inLab) {
        facts.append(aboutFact("Engine", replayEngineMode(data) === "strict" ? "Strict" : "Legacy"));
    }
    const rawObjective = s.objective || s.training?.objective || model?.objective;
    if (rawObjective) {
        const objLabel = formatObjectiveLabel(rawObjective);
        facts.append(aboutFact("Reward objective", objLabel, rawObjective !== objLabel ? rawObjective : null));
    }
    if (caps.length) {
        const icons = el("span", "ab-icons");
        for (const c of caps) {
            const href = c.id ? (inLab ? `/skills.html?id=${encodeURIComponent(c.id)}` : `/discoveries.html?id=${encodeURIComponent(c.id)}`) : null;
            const frame = href ? el("a", "ab-ico") : el("span", "ab-ico");
            if (href) {
                frame.href = href;
                frame.setAttribute("aria-label", c.name);
            }
            frame.style.setProperty("--status-border", statusColor(c.status));
            frame.title = c.skill_id && c.version != null ? `${c.name} (${c.skill_id}@v${c.version})` : c.name;
            frame.append(createAbilityIcon(c, { size: 16 }));
            icons.append(frame);
        }
        facts.append(aboutFact("Capabilities", icons));
    }
    if (lin.verified) facts.append(aboutFact(lin.hasInherited ? "Cumulative PPO" : "PPO steps", `${fmtInt(lin.cumulative)} steps`, lin.hasInherited ? `${fmtInt(lin.inherited)} inherited + ${fmtInt(lin.current)} this run` : null));
    else if (lin.current != null) facts.append(aboutFact(lin.incomplete ? "PPO (this run)" : "PPO steps", `${fmtInt(lin.current)} steps`,
        lin.incomplete ? `Cumulative PPO steps are not verified (lineage ${lin.status}${lin.reasons[0] ? ": " + lin.reasons[0] : ""})` : null));
    if (lin.bcStages > 0) facts.append(aboutFact("BC samples", lin.bcSamples != null ? fmtInt(lin.bcSamples) : "unknown", "Supervised behaviour-cloning samples, separate from PPO steps"));
    return facts;
}

function showMeta(data, name, ref = {}) {
    const s = data.source ?? {}, o = data.outcome ?? {};
    const checkpoint = s.checkpoint === "final" ? "final model" : s.checkpoint != null ? `checkpoint ${typeof s.checkpoint === "number" ? fmtSteps(s.checkpoint) : s.checkpoint}` : null;
    const box = $("replay-meta");

    const head = el("div", "ab-head");
    const displayName = ref.owner_display_name ?? ref.owner_name ?? canonicalReplayRun(data) ?? data.title ?? data.note ?? name;
    const title = el("div", "ab-title", displayName);
    title.title = ref.owner_name || canonicalReplayRun(data) || data.title || data.note || name;
    head.append(title);
    if (checkpoint) head.append(el("div", "ab-sub", checkpoint));

    const facts = buildAboutFacts(data, ref, null, []);

    const pellets = (o.pellets_per_level ?? []).reduce((a, b) => a + b, 0);
    const recorded = el("div", "ab-recorded");
    recorded.setAttribute("aria-label", "Recorded game: final result of this recording");
    const rhead = el("div", "ab-rhead");
    rhead.append(el("b", "", "Recorded game"), el("span", "ab-note", "final result"));
    const stats = el("div", "ab-stats");
    stats.append(aboutStat("Score", o.score != null ? fmtInt(o.score) : "?", true), aboutStat("Levels cleared", o.levels_cleared != null ? fmtInt(o.levels_cleared) : "?", true));
    const small = el("div", "ab-facts");
    if (Array.isArray(o.pellets_per_level)) small.append(aboutFact("Pellets collected", fmtInt(pellets)));
    const dur = el("span", ""); dur.id = "ab-duration";
    small.append(aboutFact("Duration", dur));
    small.append(aboutFact("Ending", replayEnding(data)));
    // the evaluation suite in plain words (det_noop30 = deterministic, variable start) instead of its internal name
    const evalFacts = el("div", "ab-facts ab-eval-facts");
    if (s.deterministic != null) evalFacts.append(aboutFact("Action selection", s.deterministic ? "Deterministic" : "Stochastic"));
    const variable = /noop/.test(s.suite ?? "") ? true : /fixed/.test(s.suite ?? "") ? false : Number.isInteger(data.noop_start) ? data.noop_start > 0 : null;
    if (variable != null) evalFacts.append(aboutFact("Starting conditions", variable ? "Variable" : "Fixed"));
    if (Number.isInteger(data.noop_start)) evalFacts.append(aboutFact("Start delay", `${data.noop_start} ${data.noop_start === 1 ? "step" : "steps"}`, null,
        helpTip("start-delay-tip", "About the start delay", "Steps where Pac-Man does nothing before the policy takes over. With variable starting conditions it is chosen at random (up to 30 steps), so each game begins from a different position of the ghosts; with fixed starting conditions it is 0.")));
    if (s.episode != null) evalFacts.append(aboutFact("Episode", String(s.episode)));
    if (s.suite) evalFacts.append(aboutFact("Evaluation suite", s.suite));
    const limits = replayStepLimits(data, ref);
    if (limits.extendedEvaluation && limits.maxEpisodeSteps != null) {
        const cfgNote = limits.configuredMaxEpisodeSteps != null ? ` (extended; model default ${fmtInt(limits.configuredMaxEpisodeSteps)})` : " (extended)";
        evalFacts.append(aboutFact("Episode step limit", `${fmtInt(limits.maxEpisodeSteps)} steps${cfgNote}`,
            "Evaluation-only episode step cap, separate from PPO training steps and BC samples"));
    }
    recorded.append(rhead, stats, small);
    if (evalFacts.childElementCount) recorded.append(evalFacts);

    const link = el("a", "ab-model-link", "View in Models →");
    link.id = "about-model-link"; link.hidden = true;
    const notes = (ref.metadata_notes || []).map(note => el("div", "afoot", note));
    box.replaceChildren(head, facts, recorded, ...notes, link);
    updateAboutDuration();
    document.body.dataset.aboutModel = "";
    resolveAboutModel(data, name, ref, link, facts, title);
}

// the model this replay belongs to, from the public catalogue (/api/library): local, reference or imported id. Hidden when there is none (no Lab behind this page, or an unlisted model).
let aboutCatalogue = null;
let aboutSkillsCache = null;
function aboutModels() {
    aboutCatalogue ??= fetch("/api/library", { cache: "no-cache" }).then((r) => (r.ok ? r.json() : null)).then((d) => publicModels(d?.entries)).catch(() => []);
    return aboutCatalogue;
}
function aboutSkills() {
    aboutSkillsCache ??= fetch("/api/skills", { cache: "no-cache" }).then((r) => (r.ok ? r.json() : null)).then((d) => (Array.isArray(d?.entries) ? d.entries : [])).catch(() => []);
    return aboutSkillsCache;
}
function replayHeatContext(data, ref = {}) {
    const limits = replayStepLimits(data, ref);
    return {
        evalHash: data?.source?.eval_hash ?? ref?.eval_hash ?? null,
        maxEpisodeSteps: limits.maxEpisodeSteps,
        extendedEvaluation: limits.extendedEvaluation,
    };
}
async function resolveAboutModel(data, name, ref, link, factsEl, titleEl = null) {
    const token = loadToken;
    const [models, skills] = await Promise.all([aboutModels(), aboutSkills()]);
    if (token !== loadToken) return;                       // another replay loaded meanwhile
    const id = modelForReplay(models, {
        file: ref.file ?? name,
        run: canonicalReplayRun(data) ?? data.source?.run ?? null,
        modelId: ref.owner_id ?? null,
        url: ref.fetch_url ?? null,
        configFrom: data.source?.training?.from ?? data.experiment?.config_source?.from ?? null,
        artifactsRun: data.experiment?.artifacts?.run ?? null,
        trainingHash: data.source?.training_hash ?? data.source?.training?.training_hash ?? null,
    });
    const model = id ? models.find((m) => m.id === id) ?? null : null;
    if (model && titleEl?.isConnected) {
        const disp = modelDisplayName(model);
        if (disp) {
            titleEl.textContent = disp;
            titleEl.title = model.name || disp;
        }
    }
    if (model) {
        heat?.setRun(model.name, data.source?.checkpoint ?? null, modelDisplayName(model), replayHeatContext(data, ref));
    }
    if (factsEl?.isConnected && (model || skills.length)) {
        factsEl.replaceWith(buildAboutFacts(data, ref, model, skills));
    }
    if (!id) return;
    link.href = `/models.html?id=${encodeURIComponent(id)}`;
    link.hidden = false;
    document.body.dataset.aboutModel = id;
}

async function loadReplay(data, sourceRef, token) {
    const [playEng, verEng] = await enginesFor(data);
    if (token !== loadToken) return false;
    const v = await verifyReplay(verEng, data);
    if (token !== loadToken) return false;
    const p = createPlayer(playEng, data).reset();
    replay = data; player = p; playing = false; acc = 0; replayStarted = false;
    loadedRecording = sourceRef;
    probsBoxMinH = 0; $("probs-box").style.minHeight = "";
    const timing = replayTiming(data);
    $("speed-note").textContent = `(1x = real time, ${fmtStepRate(timing.stepsPerSecond)} steps/s)`;
    heat?.setRun(sourceRef.owner_name ?? canonicalReplayRun(data) ?? data.source?.run ?? null, data.source?.checkpoint ?? null, sourceRef.owner_display_name ?? null, replayHeatContext(data, sourceRef));
    analysis = null; analysisError = ""; resetFeed();
    $("timeline").max = player.n;
    hideSeekTip();
    showMeta(data, sourceRef.file, sourceRef);
    $("replay-result").textContent = "";
    document.body.dataset.replayEnd = "";
    $("replay-verify").className = v.ok ? "ok" : "bad";
    $("replay-verify").textContent = v.ok ? "Recording verified in WASM" : `Recording does not verify in WASM: ${v.problems.join("; ")}`;
    $("replay-verify").title = v.ok ? `Outcome and final state digest ${v.outcome.final_obs_digest}` : "";
    document.body.dataset.replayVerified = v.ok ? "ok" : "fail";
    document.body.dataset.replayFile = sourceRef.file;
    if (token === loadToken) {
        try { analysis = analyzeReplay(verEng, data); }       // after the verification above, on the same independent engine instance
        catch (e) { analysis = null; analysisError = `activity log unavailable: ${e.message}`; }
        document.body.dataset.activity = analysis ? (analysis.isHybrid ? "hybrid" : "ok") : "error";
        renderTimelineMarkers();
        updateAboutDuration();
        const staticFile = sourceRef.fetch_url?.startsWith("/replays/");
        const rewardUrl = sourceRef.fetch_url;
        const rewardOpts = { engine: verEng, file: staticFile ? sourceRef.file : null, url: staticFile ? null : rewardUrl };
        if (rewardStore) rewardStore.load(data, rewardOpts);
        else pendingRewardLoad = [data, rewardOpts];
    }
    drawReplay();
    return true;
}

// index.json: the bundled examples; index.local.json (optional, git-ignored): replays recorded on this machine
async function localEntries() {
    if (PUBLIC_SITE) return [];
    try {
        const r = await fetch(REPLAY_DIR + "index.local.json", { cache: "no-cache" });
        const list = r.ok ? (await r.json()).replays : [];
        return Array.isArray(list) ? list.map((e) => ({ ...e, local: true })) : [];
    } catch { return []; }
}

async function catalogueEntries() {
    const models = await aboutModels();
    return catalogueRecordings(models);
}

// Model-owned recordings come from the same catalogue used by Models and the leaderboard.
// Legacy static indexes are a fallback for standalone recordings, identified by their global URL.
async function loadList({ want = new URLSearchParams(location.search).get("replay"), select = true, forceReload = false, onProgress = null } = {}) {
    const myListToken = ++listLoadToken;
    const sel = $("replay-select");
    if (!listReady) showListLoading();
    const entries = new Map();
    if (forceReload) aboutCatalogue = null;
    for (const ref of await catalogueEntries()) {
        entries.set(ref.recording_id, ref);
        const source = {run: ref.source_run, checkpoint: ref.checkpoint, timesteps: ref.timesteps,
                        training: ref.training, suite: ref.suite, episode: ref.episode,
                        deterministic: ref.deterministic, eval_hash: ref.eval_hash,
                        max_episode_steps: ref.max_episode_steps, configured_max_episode_steps: ref.configured_max_episode_steps,
                        extended_evaluation: ref.extended_evaluation};
        listInfo.set(ref.recording_id, fileInfo({source, outcome: ref.outcome, engine: ref.engine, experiment: ref.experiment}, ref));
    }
    onProgress?.(50);
    try {
        const r = await fetch(REPLAY_DIR + "index.json", { cache: "no-cache" });
        const indexed = r.ok ? (await r.json()).replays : [];
        for (const e of [...(Array.isArray(indexed) ? indexed : []), ...await localEntries()]) {
            const ref = recordingRef(e);
            if (ref && !entries.has(ref.recording_id)) entries.set(ref.recording_id, ref);
        }
    } catch { /* the model catalogue may still be available */ }
    onProgress?.(100);
    if (myListToken !== listLoadToken) return;
    listEntries = [...entries.values()];
    sel.replaceChildren();
    for (const e of listEntries) {
        const opt = document.createElement("option");
        opt.value = e.recording_id; opt.textContent = shortLabel(e); opt.title = e.title || e.file;
        sel.append(opt);
    }
    if (!listEntries.length) {
        listReady = true;
        $("replay-list").replaceChildren(el("div", "afoot", PUBLIC_SITE ? "No replays have been published yet." : "No recorded replays."));
        $("rl-count").textContent = "0";
        document.body.dataset.replayList = "empty";
        document.body.dataset.replaysLoaded = "0";
        return;
    }
    const requested = want ? findRecording(listEntries, want) : null;
    if (requested) sel.value = requested.recording_id;
    else if (listFile && listEntries.some(e => e.recording_id === listFile)) sel.value = listFile;
    enrichList(myListToken);
    if (select) {
        if (requested || !want) await selectReplay();
        else if (/^[A-Za-z0-9][A-Za-z0-9._-]*\.json$/.test(want) && !listEntries.some(e => e.file === want)) {
            const ref = recordingRef({file: want});
            if (ref) await requestReplay(ref);
        } else showOpenError(`${want}: recording identity is ambiguous or not found; open its Models link instead.`);
    }
}

// A host page that records replays (the Lab's Replay page) asks for the list again after a recording, optionally opening one file:
// viewer-root.dispatchEvent(new CustomEvent("sfv:reload", { detail: { open: "<file>.json" } })). The standalone page never sends it.
root.addEventListener("sfv:reload", (ev) => {
    const open = ev.detail && ev.detail.open;
    listLoaded = true;                                // before setMode, so switching mode does not load the list a second time
    if (mode !== "replay") setMode("replay");
    loadList(open ? { want: open, select: true, forceReload: true } : { want: null, select: !player, forceReload: true });
});

async function requestReplay(ref) {
    const token = beginReplayRequest(ref);
    if (!player) $("replay-meta").textContent = `Loading ${ref.file}?`;
    try {
        const r = await fetch(ref.fetch_url, { cache: "no-cache" });
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        if (token !== loadToken) return;
        await openReplay(await r.text(), ref, token);
    } catch (e) {
        failReplayRequest(token, `${ref.file}: cannot load: ${e.message}`);
    }
}

async function selectReplay() {
    const ref = findRecording(listEntries, $("replay-select").value);
    if (ref) await requestReplay(ref);
}

async function openUrlParam() {
    const url = new URLSearchParams(location.search).get("replay_url");
    if (!url) return;
    const id = recordingUrl(url);
    if (!id) {
        showOpenError(`${url}: unsupported replay URL`);
        return;
    }
    const entry = findRecording(listEntries, id);
    await requestReplay(entry || {recording_id: id, fetch_url: id, file: id.split("/").pop()});
}

function togglePlay() {
    if (!player || pendingRecording) return;
    if (!playing && player.k === player.n) player.seek(0);
    playing = !playing; replayStarted = true; acc = 0; drawReplay();
}
function stepBy(delta) {
    if (!player || pendingRecording) return;
    playing = false; acc = 0;
    replayStarted = true;
    player.seek(player.k + delta);
    drawReplay();
    if (player.k === player.n) reachedEnd();
}

$("replay-select").addEventListener("change", selectReplay);
$("rl-filters").addEventListener("click", (ev) => {
    const b = ev.target.closest("button[data-filter]");
    if (!b) return;
    listFilter = b.dataset.filter;
    renderList();
});
// delegated: public/nav.mjs may replace the static header (and its #brand-splash) after this module runs, so a listener on the element
// itself would depend on which script finished first
document.addEventListener("click", (ev) => { if (ev.target?.closest?.("#brand-splash")) markSplashSeen(); });
canvas.addEventListener("click", () => { if (mode === "replay") togglePlay(); });
$("play").addEventListener("click", togglePlay);
$("step-back").addEventListener("click", () => stepBy(-1));
$("step-fwd").addEventListener("click", () => stepBy(1));
$("restart").addEventListener("click", () => { if (player && !pendingRecording) { player.seek(0); playing = true; replayStarted = true; acc = 0; actStick = true; drawReplay(); } });
$("speed").addEventListener("change", () => { acc = 0; drawReplay(); });
$("timeline").addEventListener("input", () => {
    if (!player || pendingRecording) return;
    player.seek(Number($("timeline").value)); replayStarted = true;
    if (player.k === player.n) playing = false;
    drawReplay();
    if (timelineScrubbing || timelineHovering || document.activeElement === $("timeline")) showSeekTip(player.k);
    if (player.k === player.n) { playing = false; reachedEnd(); }
});
const onTimelineMove = (ev) => { timelineHovering = true; showSeekTip(timelineScrubbing && player ? player.k : stepForClientX(ev.clientX)); };
const onTimelineLeave = () => { timelineHovering = false; if (!timelineScrubbing) hideSeekTip(); };
$("timeline").addEventListener("pointerenter", onTimelineMove);
$("timeline").addEventListener("pointermove", onTimelineMove);
$("timeline").addEventListener("mousemove", onTimelineMove);
$("timeline").addEventListener("pointerdown", (ev) => { timelineScrubbing = true; showSeekTip(stepForClientX(ev.clientX)); });
$("timeline").addEventListener("pointerleave", onTimelineLeave);
$("timeline").addEventListener("mouseleave", onTimelineLeave);
$("timeline").addEventListener("blur", () => { if (!timelineHovering && !timelineScrubbing) hideSeekTip(); });
window.addEventListener("pointerup", () => { if (!timelineScrubbing) return; timelineScrubbing = false; if (!timelineHovering) hideSeekTip(); });
window.addEventListener("pointercancel", () => { if (!timelineScrubbing) return; timelineScrubbing = false; if (!timelineHovering) hideSeekTip(); });

// ---- heatmap overlay & leaderboard ---------------------------------------------------------------------------------
// Offered when the viewer is served by the Lab (the home page or the Replay page): heatmaps come from /api/heatmaps, and the
// full-width leaderboard reuses /api/library + /api/compare. Opened on its own (pacman_gym/web), the viewer works cleanly
// with a standalone replay-derived leaderboard and zero Lab requests.
let heat = null, leaderboard = null, rewardStore = null, pendingRewardLoad = null;
let backendInitStarted = false;
function watchRecording(ref) {
    const entry = findRecording(listEntries, ref.recording_id) || ref;
    if (loadedRecording?.recording_id === entry.recording_id && !pendingRecording) togglePlay();
    else requestReplay(entry);
    (gameViewport.root || $("hud")).scrollIntoView({ behavior: "smooth", block: "start" });
}
async function initHeatmaps() {
    try {
        const [, r] = await Promise.all([
            import(new URL("/heatoverlay.js", location.href).href),
            fetch("/api/heatmaps"),
        ]);
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const heatData = await r.json();
        // The main page always opens with the overlay off (a choice saved by an earlier visit is not restored); the Lab's Replay page keeps its saved choice.
        // (nor a layer: the heatmap picker starts on "Select heatmap…")
        if (!root.classList.contains("in-lab")) { try { localStorage.removeItem("skillforge.overlay.on"); localStorage.removeItem("skillforge.overlay.layer"); } catch { /* ignore */ } }
        heat = HeatOverlay.controls({ on: $("heat-on"), file: $("heat-file"), fileWrap: $("heat-file-wrap"), layer: $("heat-layer"), legend: $("heat-legend"), name: $("heat-name"),
                                      note: $("heat-note"), onChange: () => { if (mode === "replay") drawReplay(); } });
        $("heat-row").hidden = false;
        heat.refresh(heatData);
        if (loadedRecording && replay) {
            heat.setRun(loadedRecording.owner_name ?? canonicalReplayRun(replay) ?? replay.source?.run ?? null, replay.source?.checkpoint ?? null, loadedRecording.owner_display_name ?? null, replayHeatContext(replay, loadedRecording));
        }
        return true;
    } catch {
        heat = null;
        return false;
    }
}
function mountLabStores(hasLab, initialEntries = null) {
    rewardStore = createRewardStore({
        // Public hosting can read published reconstruction artifacts, but cannot reconstruct shaped rewards on demand.
        hasLab: hasLab && !PUBLIC_SITE,
        hasPublishedRewards: PUBLIC_SITE,
        onChange: () => {
            if (feed.mode === "rewards") resetFeed();
            renderedK = -1;
            renderActivity();
        },
    });
    if (pendingRewardLoad) {
        const [d, opts] = pendingRewardLoad;
        pendingRewardLoad = null;
        rewardStore.load(d, opts);
    }
    leaderboard = mountLeaderboard($("leaderboard-section"), {
        hasLab,
        initialEntries: hasLab ? initialEntries : null,
        onWatchRecording: watchRecording,
        getPlayback: playbackState,
    });
    if (listReady && listEntries.length) leaderboard.setReplayFallback(listEntries, replayDataMap);
    if (loadedRecording) leaderboard.syncActive();
}
async function initBackendFeatures() {
    if (backendInitStarted) return;
    backendInitStarted = true;
    const models = await aboutModels();
    const hasLab = Boolean(root.classList.contains("in-lab") || models.length);
    mountLabStores(hasLab, models);
    // Initialize heatmaps non-blockingly in the background (single /api/heatmaps request).
    // If the server had no published models yet (e.g. fresh Lab with empty runs/), check heatmaps too.
    const heatOk = await initHeatmaps();
    if (heatOk && !hasLab) mountLabStores(true, null);
}
function scheduleBackendFeatures() {
    if (backendInitStarted) return;
    const run = () => { initBackendFeatures(); };
    if (typeof requestAnimationFrame === "function") requestAnimationFrame(() => setTimeout(run, 0));
    else setTimeout(run, 0);
}

// ---- modes and main loop -----------------------------------------------------------------------------------------
let listLoaded = false, loopRunning = false;
function startLoop() {
    if (loopRunning) return;
    loopRunning = true;
    last = performance.now();
    requestAnimationFrame(frame);
}

async function ensureBaseline() {
    if (!game) {
        game = await loadPacman(await loadLegacyWasm());
        obs = game.reset();
        done = false;
    }
}

function setMode(m) {
    if (m !== "replay") { playing = false; syncPlayback(); }
    mode = m;
    const onLanding = m === "landing";
    hideInitialPageLoader();
    $("landing-screen").hidden = !onLanding;
    $("viewer-shell").hidden = onLanding;
    document.body.classList.toggle("on-landing", onLanding);
    document.body.dataset.viewerMode = m;
    $("baseline-panel").hidden = m !== "baseline";
    $("replay-panel").hidden = m !== "replay";
    $("replays").hidden = m !== "replay";
    $("about-panel").hidden = m !== "replay";
    $("right-col").hidden = m !== "replay";
    $("activity").hidden = m !== "replay";
    $("leaderboard-section").hidden = m !== "replay";
    renderedK = -1;
    last = performance.now(); acc = 0;
    if (onLanding) {
        markSplashSeen();
    } else if (m === "replay") {
        if (!listLoaded) {
            listLoaded = true;
            const q = new URLSearchParams(location.search);
            const hasReplayUrl = Boolean(q.get("replay_url"));
            const hasReplayParam = Boolean(q.get("replay"));
            const autoSelect = !hasReplayUrl && (root.classList.contains("in-lab") || hasReplayParam);
            if (!autoSelect && !hasReplayUrl && !player) drawReplay();
            const token = loadToken;
            loadList({ select: autoSelect }).then(() => {
                scheduleBackendFeatures();
                if (loadToken === token) openUrlParam();
            });
        } else {
            scheduleBackendFeatures();
            if (!player) drawReplay();
        }
        startLoop();
    } else if (m === "baseline") {
        ensureBaseline()
            .then(() => { if (mode === "baseline") { drawBaseline(); startLoop(); } })
            .catch((e) => { if (mode === "baseline") $("baseline-panel").textContent = e.message; });
    }
}

let landingEntering = false;

function setEnterButtonLoading(loading, { pct = null } = {}) {
    const btn = $("enter-prompt");
    if (!btn) return;
    const bar = btn.querySelector(".enter-prompt-progress");
    btn.disabled = loading;
    btn.classList.toggle("is-loading", loading);
    if (loading) btn.setAttribute("aria-busy", "true");
    else btn.removeAttribute("aria-busy");
    if (!bar) return;
    bar.hidden = !loading;
    if (!loading) {
        bar.classList.add("is-indeterminate");
        bar.removeAttribute("aria-valuenow");
        bar.style.removeProperty("--sf-progress");
        return;
    }
    if (typeof pct === "number" && Number.isFinite(pct)) {
        const clamped = Math.max(0, Math.min(100, Math.round(pct)));
        bar.classList.remove("is-indeterminate");
        bar.setAttribute("aria-valuenow", String(clamped));
        bar.style.setProperty("--sf-progress", `${clamped}%`);
    } else {
        bar.classList.add("is-indeterminate");
        bar.removeAttribute("aria-valuenow");
        bar.style.removeProperty("--sf-progress");
    }
}

// Dashboard stylesheets (viewer.css, public/public.css) load asynchronously while the splash screen is visible.
// Track explicit loaded / error states so failed stylesheets are never treated as loaded and never hang loading.
const DASHBOARD_STYLE_IDS = ["sf-css-viewer", "sf-css-public"];
const DASHBOARD_STYLE_TIMEOUT_MS = 15000;

function dashboardStyleLinks() {
    return DASHBOARD_STYLE_IDS.map((id) => document.getElementById(id)).filter(Boolean);
}
function isStyleLoaded(link) {
    return link.dataset.sfCssState === "loaded" || (link.media === "all" && link.dataset.sfCssState !== "error");
}
function dashboardStylesReady() {
    const links = dashboardStyleLinks();
    return links.every(isStyleLoaded);
}
function recreateStyleLink(oldLink) {
    const fresh = document.createElement("link");
    fresh.id = oldLink.id;
    fresh.rel = "stylesheet";
    fresh.href = oldLink.getAttribute("href");
    fresh.media = "print";
    oldLink.replaceWith(fresh);
    return fresh;
}
let dashboardStylesPromise = null;
function ensureDashboardStyles({ retry = false } = {}) {
    if (!retry && dashboardStylesReady()) return Promise.resolve({ ok: true, failed: [] });
    if (!retry && dashboardStylesPromise) return dashboardStylesPromise;
    if (retry) dashboardStylesPromise = null;

    const links = dashboardStyleLinks().map((link) => (
        retry && !isStyleLoaded(link) ? recreateStyleLink(link) : link
    ));
    const pending = Promise.all(links.map((link) => {
        const href = link.getAttribute("href") || link.id;
        if (isStyleLoaded(link)) return Promise.resolve({ ok: true, href });
        if (link.dataset.sfCssState === "error") return Promise.resolve({ ok: false, href });
        return new Promise((resolve) => {
            let settled = false;
            const finish = (ok) => {
                if (settled) return;
                settled = true;
                clearTimeout(timer);
                if (ok) {
                    link.media = "all";
                    link.dataset.sfCssState = "loaded";
                } else {
                    link.dataset.sfCssState = "error";
                }
                resolve({ ok, href });
            };
            const timer = setTimeout(() => finish(false), DASHBOARD_STYLE_TIMEOUT_MS);
            link.addEventListener("load", () => finish(true), { once: true });
            link.addEventListener("error", () => finish(false), { once: true });
            if (isStyleLoaded(link)) finish(true);
            else if (link.dataset.sfCssState === "error") finish(false);
        });
    })).then((results) => {
        const failed = results.filter((r) => !r.ok).map((r) => r.href);
        const ok = failed.length === 0;
        if (!ok && dashboardStylesPromise === pending) dashboardStylesPromise = null;
        return { ok, failed };
    });
    dashboardStylesPromise = pending;
    return pending;
}

function setLandingStyleError(failed = null) {
    const box = $("landing-error");
    if (!box) return;
    if (!failed || !failed.length) {
        box.hidden = true;
        box.replaceChildren();
        return;
    }
    const retryBtn = el("button", "landing-retry-btn", "Retry");
    retryBtn.type = "button";
    retryBtn.addEventListener("click", () => { enterFromLanding({ retryStyles: true }); });
    box.replaceChildren(
        el("span", null, "Could not load dashboard styles."),
        retryBtn,
    );
    box.hidden = false;
}

function showDirectStyleError(targetMode) {
    const loader = $("replays-loader");
    if (!loader) return;
    loader.hidden = false;
    const retryBtn = el("button", "landing-retry-btn", "Retry");
    retryBtn.type = "button";
    retryBtn.addEventListener("click", () => {
        loader.replaceChildren(
            el("div", "sf-progress-bar is-indeterminate"),
            el("span", "sf-loader-label", "Retrying…"),
        );
        const bar = loader.querySelector(".sf-progress-bar");
        if (bar) {
            bar.setAttribute("role", "progressbar");
            bar.setAttribute("aria-label", "Loading replays");
            bar.setAttribute("aria-valuemin", "0");
            bar.setAttribute("aria-valuemax", "100");
            const fill = el("span", "sf-progress-fill");
            fill.setAttribute("aria-hidden", "true");
            bar.appendChild(fill);
        }
        ensureDashboardStyles({ retry: true }).then((res) => {
            if (res.ok) setMode(targetMode);
            else showDirectStyleError(targetMode);
        });
    });
    const box = el("div", "landing-error");
    box.setAttribute("role", "alert");
    box.append(el("span", null, "Could not load dashboard styles."), retryBtn);
    loader.replaceChildren(box);
}

async function enterFromLanding({ keepIndeterminate = false, retryStyles = false } = {}) {
    if (mode !== "landing" || landingEntering) return;
    markSplashSeen();
    delete document.documentElement.dataset.sfEnterPending;
    const hadError = Boolean($("landing-error") && !$("landing-error").hidden);
    setLandingStyleError(null);
    if (listLoaded && !retryStyles && !hadError && dashboardStylesReady()) {
        document.documentElement.dataset.sfStart = "replay";
        setEnterButtonLoading(false);
        setMode("replay");
        return;
    }
    landingEntering = true;
    const needList = !listLoaded;
    const useDeterminate = !keepIndeterminate && needList;
    setEnterButtonLoading(true, { pct: useDeterminate ? 12 : null });
    const token = loadToken;
    const styleTask = ensureDashboardStyles({ retry: retryStyles || hadError });
    const listTask = needList ? (() => {
        listLoaded = true;
        const q = new URLSearchParams(location.search);
        const hasReplayUrl = Boolean(q.get("replay_url"));
        const hasReplayParam = Boolean(q.get("replay"));
        const autoSelect = !hasReplayUrl && (root.classList.contains("in-lab") || hasReplayParam);
        return loadList({
            select: autoSelect,
            onProgress: useDeterminate ? (pct) => {
                if (landingEntering) setEnterButtonLoading(true, { pct });
            } : null,
        });
    })() : Promise.resolve();
    let styleResult = { ok: true, failed: [] };
    try {
        [styleResult] = await Promise.all([styleTask, listTask]);
    } finally {
        landingEntering = false;
        setEnterButtonLoading(false);
    }
    if (mode !== "landing") return;
    if (!styleResult.ok) {
        setLandingStyleError(styleResult.failed);
        return;
    }
    document.documentElement.dataset.sfStart = "replay";
    setMode("replay");
    if (needList && loadToken === token) openUrlParam();
}
$("enter-prompt").addEventListener("click", () => {
    enterFromLanding();
});
// a help icon built in script, the same markup as the ones in the page template. One element per id, reused (its text updated) so a
// panel redrawn every step keeps an open or hovered tip open
const helpTips = new Map();
const actionCells = new Map();   // the Policy Selected / Executed Action / Value Estimate cells, reused every step
function helpTip(id, label, text) {
    const known = helpTips.get(id);
    if (known) { known.querySelector(".sfv-tip-pop").textContent = text; return known; }
    const tip = el("span", "sfv-tip"), btn = el("button", "sfv-tip-btn", "?"), pop = el("span", "sfv-tip-pop", text);
    helpTips.set(id, tip);
    btn.type = "button"; btn.setAttribute("aria-label", label); btn.setAttribute("aria-describedby", id); btn.setAttribute("aria-expanded", "false");
    pop.id = id; pop.setAttribute("role", "tooltip");
    tip.append(btn, pop);
    return tip;
}

// help icons (.sfv-tip): shown on hover and keyboard focus (CSS); a click or tap pins one open, a click elsewhere or Escape closes it
document.addEventListener("click", (ev) => {
    const btn = ev.target.closest?.(".sfv-tip-btn");
    for (const t of document.querySelectorAll(".sfv-tip.open")) {
        if (btn && t.contains(btn)) continue;
        t.classList.remove("open"); t.querySelector(".sfv-tip-btn")?.setAttribute("aria-expanded", "false");
    }
    if (!btn) return;
    const tip = btn.closest(".sfv-tip"), open = !tip.classList.contains("open");
    tip.classList.toggle("open", open);
    btn.setAttribute("aria-expanded", String(open));
});
document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") for (const t of document.querySelectorAll(".sfv-tip.open")) { t.classList.remove("open"); t.querySelector(".sfv-tip-btn")?.setAttribute("aria-expanded", "false"); }
});
document.addEventListener("keydown", (ev) => {
    if (mode === "landing") {
        if (ev.key !== "Enter" || ev.altKey || ev.ctrlKey || ev.metaKey || ev.shiftKey) return;
        if (document.activeElement && document.activeElement.closest?.("#to-workspace, .sf-topnav, .sf-github-link")) return;
        ev.preventDefault();
        enterFromLanding();
        return;
    }
    if (mode !== "replay" || !player || pendingRecording || ev.altKey || ev.ctrlKey || ev.metaKey) return;
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    if (document.activeElement?.closest?.("#replay-list, #act-rows")) return;
    if (ev.key === " " && tag !== "BUTTON" && tag !== "A") { ev.preventDefault(); togglePlay(); }
    else if (ev.key === "ArrowLeft") { ev.preventDefault(); stepBy(ev.shiftKey ? -15 : -1); }
    else if (ev.key === "ArrowRight") { ev.preventDefault(); stepBy(ev.shiftKey ? 15 : 1); }
    else if ((ev.key === "r" || ev.key === "R") && tag !== "BUTTON") { ev.preventDefault(); player.seek(0); playing = true; acc = 0; actStick = true; drawReplay(); }
    else if ((ev.key === "h" || ev.key === "H") && !$("heat-row").hidden) {
        ev.preventDefault();
        const cb = $("heat-on");
        if (cb.disabled) return;                           // no heatmap chosen or available: nothing to switch on
        cb.checked = !cb.checked; cb.dispatchEvent(new Event("change"));
    }
});

// Re-check html[data-sf-start] and pre-JS splash activation in case the user activated ENTER while viewer.mjs was loading.
document.documentElement.dataset.sfViewerReady = "1";
const enterPending = mode === "landing" && document.documentElement.dataset.sfEnterPending === "1";
if (mode === "landing" && document.documentElement.dataset.sfStart === "replay") {
    mode = "replay";
}
if (mode === "landing") {
    setMode("landing");
    if (enterPending) enterFromLanding({ keepIndeterminate: true });
} else if (dashboardStylesReady()) {
    setMode(mode);
} else {
    // Direct entry into Replays/Baseline: keep the striped loader visible until dashboard CSS is ready so there is no FOUC.
    ensureDashboardStyles().then((res) => {
        if (res.ok) setMode(mode);
        else showDirectStyleError(mode);
    });
}

function frame(now) {
    if (mode === "landing") { loopRunning = false; return; }
    const dt = Math.min(now - last, 100);
    last = now;
    if (mode === "baseline") {
        if (game && obs) {
            acc += dt * ($("fast").checked ? 10 : 1);
            while (acc >= STEP_MS) {
                acc -= STEP_MS;
                if (done) { obs = game.reset(); done = false; games++; continue; }
                ({ obs, done } = game.step(game.baselineAction(), 4));
                best = Math.max(best, obs.score);
            }
            drawBaseline();
        }
    } else {
        if (playing && player) {
            const stepMs = replay ? replayTiming(replay).stepMs : STEP_MS;
            acc += dt * Number($("speed").value);
            while (acc >= stepMs && player.k < player.n) { acc -= stepMs; player.step(); }
            if (player.k === player.n) { playing = false; acc = 0; reachedEnd(); }
        }
        drawReplay();
    }
    requestAnimationFrame(frame);
}
