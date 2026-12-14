// Replay player for skillforge-replay/1 files (written by python -m skillforge.replay) on pacman_core.wasm.
// Works in browsers and Node (ES module). The outcome (score, levels, pellets, deaths, steps, ticks) and the final
// observation digest are computed exactly as skillforge/replay.py does on the native engine.
//
//   import { loadPacman } from "./pacman_wasm.js";
//   import { createPlayer, playReplay, verifyReplay } from "./replay.mjs";
//   const result = await verifyReplay(game, replay);       // { ok, problems, outcome }
//   const p = createPlayer(game, replay).reset(); p.seek(500); p.obs;   // step-by-step playback
//
// Node CLI: node pacman_gym/web/replay.mjs pacman_gym/web/replays/*.json
export const FORMAT = "skillforge-replay/1";
export const INDEX_FORMAT = "skillforge-replay-index/1";   // pacman_gym/web/replays/index.json
export const PELLETS_PER_LEVEL = 244;
const OUTCOME_KEYS = ["score", "levels_cleared", "level_clear_ticks", "pellets_per_level", "deaths", "steps",
    "game_ticks", "terminated", "truncated", "noop_start"];

async function sha1hex16(bytes) {
    const d = await globalThis.crypto.subtle.digest("SHA-1", bytes);
    return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, "0")).join("").slice(0, 16);
}

// Step-by-step player (used by the browser demo and by playReplay). After reset() the engine is at action 0
// (no-op start already taken); step() applies the next recorded action; seek(k) puts the engine at action k
// (forward from the current position, or from a reset when going back). Bookkeeping is the same as
// skillforge/metrics.py EpisodeTracker.
export function createPlayer(game, replay) {
    const frameSkip = replay.engine.frame_skip, n = replay.actions.length;
    const p = { n, k: 0, obs: null, done: false };
    let lives, level, startLevel, levelStart, deaths, clearTicks, pellets;
    p.reset = () => {
        let obs = game.reset();
        for (let i = 0; i < replay.noop_start; i++) {
            const r = game.step(0, frameSkip);
            if (r.done) throw new Error("episode ended during the no-op start");
            obs = r.obs;
        }
        p.obs = obs; p.k = 0; p.done = false;
        lives = obs.lives; level = startLevel = obs.level; levelStart = 0; deaths = 0; clearTicks = []; pellets = [];
        return p;
    };
    p.step = () => {
        if (p.k >= n) return p;
        if (p.done) throw new Error(`game over before action ${p.k} of ${n}`);
        const a = replay.actions[p.k];
        const r = game.step(a, frameSkip);
        p.obs = r.obs; p.done = r.done;
        if (p.obs.lives < lives) deaths += lives - p.obs.lives;
        lives = p.obs.lives;
        if (p.obs.level > level) {
            clearTicks.push(p.obs.ticks - levelStart); pellets.push(PELLETS_PER_LEVEL); levelStart = p.obs.ticks; level = p.obs.level;
        }
        p.k++;
        return p;
    };
    p.seek = (k) => {
        k = Math.max(0, Math.min(n, k));
        if (k < p.k || p.obs === null) p.reset();
        while (p.k < k) p.step();
        return p;
    };
    p.deaths = () => deaths;
    // the episode outcome, as stored in replay.outcome (meaningful once k == n)
    p.outcome = () => ({
        score: p.obs.score, levels_cleared: level - startLevel, level_clear_ticks: [...clearTicks],
        pellets_per_level: [...pellets, p.obs.dotsEaten], deaths, steps: p.k, game_ticks: p.obs.ticks,
        terminated: p.done, truncated: !p.done, noop_start: replay.noop_start,
    });
    // compares the engine's current state with the recorded outcome; call at k == n
    p.check = async () => compareOutcome(replay, { ...p.outcome(), final_obs_digest: await sha1hex16(game.obsBytes()) });
    return p;
}

function compareOutcome(replay, outcome) {
    const problems = [];
    for (const k of [...OUTCOME_KEYS, "final_obs_digest"]) {
        if (JSON.stringify(outcome[k]) !== JSON.stringify(replay.outcome[k])) {
            problems.push(`${k}: replay says ${JSON.stringify(replay.outcome[k])}, WASM gives ${JSON.stringify(outcome[k])}`);
        }
    }
    return { ok: problems.length === 0, problems, outcome };
}

// Plays a replay. onStep(i, obs, action) is called after every primitive action (i = 0-based action index).
export function playReplay(game, replay, onStep) {
    const p = createPlayer(game, replay).reset();
    while (p.k < p.n) {
        const i = p.k;
        p.step();
        onStep?.(i, p.obs, replay.actions[i]);
    }
    return p.outcome();
}

export async function verifyReplay(game, replay) {
    if (replay.format !== FORMAT) return { ok: false, problems: [`unsupported format ${replay.format}`] };
    const wantMode = replay.engine?.collision_mode === "strict" ? "strict" : "legacy";
    const gotMode = typeof game.collisionMode === "function" ? game.collisionMode() : "legacy";
    if (wantMode !== gotMode) {
        return { ok: false, problems: [`engine collision_mode mismatch: replay requires ${wantMode}, WASM core is ${gotMode}`] };
    }
    const p = createPlayer(game, replay);
    try { p.seek(p.n); } catch (e) { return { ok: false, problems: [e.message] }; }
    return p.check();
}

// Node CLI
if (typeof process !== "undefined" && process.argv?.[1] && /replay\.mjs$/.test(process.argv[1])) {
    const { readFileSync } = await import("node:fs");
    const { loadPacman } = await import("./pacman_wasm.js");
    const legacyGame = await loadPacman(readFileSync(new URL("./pacman_core.wasm", import.meta.url)));
    let strictGame = null;
    const gameFor = async (data) => {
        if (data.engine?.collision_mode === "strict") {
            strictGame ??= await loadPacman(readFileSync(new URL("./pacman_core_strict.wasm", import.meta.url)));
            return strictGame;
        }
        return legacyGame;
    };
    let bad = 0;
    for (const path of process.argv.slice(2)) {
        const t0 = performance.now();
        const data = JSON.parse(readFileSync(path, "utf8"));
        if (data.format === INDEX_FORMAT) { console.log(`skip  ${path}  (replay index)`); continue; }
        const r = await verifyReplay(await gameFor(data), data);
        bad += r.ok ? 0 : 1;
        console.log(`${r.ok ? "OK  " : "FAIL"}  ${path}  (${r.outcome ? `score ${r.outcome.score}, pellets ${JSON.stringify(r.outcome.pellets_per_level)}, ` : ""}` +
            `${(performance.now() - t0).toFixed(0)} ms)${r.problems.length ? "  " + r.problems.join("; ") : ""}`);
    }
    process.exitCode = bad ? 1 : 0;
}
