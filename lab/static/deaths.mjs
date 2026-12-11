// Death investigation: for every life lost in a replay, the 10 seconds of play before it and what went wrong.
// Works in browsers (the Runs page's Games tab) and in Node:  node lab/static/deaths.mjs <replay.json>...  prints JSON.
//
//   const frames = recordFrames(player);          // the game's state after every move (a player from replay.mjs)
//   const deaths = analyseDeaths(frames, replay); // one entry per life lost, in order
//
// A death shows in the engine as lives dropping during a move: the frame after that move is already the restarted
// board, so the analysis reads the frame just before it ("the last frame alive"). Positions are game pixels
// (8 per tile; y counts from the top of the screen, the maze starts 3 tiles down). The tunnel wraps around.

export const STEPS_PER_S = 15;                    // moves per second of real play (4 frames at 60 frames/s)
export const WINDOW_S = 10;                       // seconds of play shown and analysed before each death
const TRAP_TILES = 6;                             // a second ghost this close, on the other side: trapped
const TILE = 8, MAZE_W = 28 * TILE, MAZE_TOP = 3 * TILE;
const CHASE = 1, SCATTER = 2, FRIGHTENED = 3;
const DIRS = [[1, 0], [0, 1], [-1, 0], [0, -1]];  // dir: 0 right, 1 down, 2 left, 3 up (Pac-Man and ghosts)
export const GHOST_NAMES = ["Blinky", "Pinky", "Inky", "Clyde"];
const MOVE_NAMES = ["no move", "up", "down", "left", "right"];

export const CAUSES = {
    power_off: "Power pellet wore off",
    trapped: "Trapped between ghosts",
    stopped: "Stopped and got caught",
    head_on: "Ran into a ghost",
    from_behind: "Caught from behind",
    cut_off: "Cut off at a junction",
};

// the state after every move: frames[0] is the start, frames[j] the state after j moves
export function recordFrames(player) {
    player.reset();
    const grab = () => {
        const o = player.obs;
        return { pac: [o.pacman.x, o.pacman.y, o.pacman.dir], lives: o.lives, score: o.score, tiles: o.tiles,
                 ghosts: o.ghosts.map((g) => [g.x, g.y, g.dir, g.state, g.frightened ? 1 : 0]) };
    };
    const frames = [grab()];
    while (player.k < player.n) { player.step(); frames.push(grab()); }
    return frames;
}

const dangerous = (g) => (g[3] === CHASE || g[3] === SCATTER) && !g[4];
const scared = (g) => g[4] || g[3] === FRIGHTENED;

// from Pac-Man to a point, in pixels, the short way round through the tunnel
function vec(pac, x, y) {
    let dx = x - pac[0];
    if (dx > MAZE_W / 2) dx -= MAZE_W; else if (dx < -MAZE_W / 2) dx += MAZE_W;
    return [dx, y - pac[1]];
}
const len = (v) => Math.hypot(v[0], v[1]);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
const tiles = (px) => px / TILE;
const secs = (steps) => steps / STEPS_PER_S;

// where a point is relative to Pac-Man's heading: ahead, behind or to the side
function side(pac, v) {
    const d = DIRS[pac[2]] || [0, 0], l = len(v);
    if (l < 1e-9) return "on";
    const c = dot(v, d) / l;
    return c > 0.6 ? "ahead" : c < -0.6 ? "behind" : "side";
}

function nearestPowerPellet(f) {
    let best = null;
    const pc = f.pac[0] / TILE, pr = (f.pac[1] - MAZE_TOP) / TILE;
    for (let i = 0; i < f.tiles.length; i++) {
        if (f.tiles[i] !== 3) continue;
        const r = Math.floor(i / 28) + 0.5, c = (i % 28) + 0.5;
        let dc = Math.abs(c - pc); dc = Math.min(dc, 28 - dc);
        const d = Math.hypot(dc, r - pr);
        if (best === null || d < best) best = d;
    }
    return best;
}

// the steps at which a life was lost: lives dropped during move k (frames[k] has fewer lives than frames[k-1])
export function deathSteps(frames) {
    const out = [];
    for (let k = 1; k < frames.length; k++) if (frames[k].lives < frames[k - 1].lives) out.push(k);
    return out;
}

export function analyseDeaths(frames, replay) {
    const tel = replay?.telemetry || {}, acts = replay?.actions || [], ks = deathSteps(frames), total = ks.length;
    return ks.map((k, i) => analyseOne(frames, tel, acts, k, i, total, i ? ks[i - 1] : 0));
}

function analyseOne(frames, tel, acts, k, index, total, since) {
    const a = k - 1, f = frames[a], pac = f.pac;          // the last frame alive
    const start = Math.max(since, a - WINDOW_S * STEPS_PER_S);
    // the ghost that caught Pac-Man: the nearest dangerous one (else the nearest one not in its house)
    const dist = f.ghosts.map((g) => len(vec(pac, g[0], g[1])));
    const pick = (ok) => f.ghosts.map((g, j) => j).filter((j) => ok(f.ghosts[j])).sort((x, y) => dist[x] - dist[y])[0];
    let killer = pick(dangerous);
    if (killer === undefined) killer = pick((g) => g[3] !== 4 && g[3] < 5);
    if (killer === undefined) killer = dist.indexOf(Math.min(...dist));
    const kg = f.ghosts[killer], kv = vec(pac, kg[0], kg[1]), where = side(pac, kv);
    const gd = DIRS[kg[2]] || [0, 0], towards = dot(gd, [-kv[0], -kv[1]]) > 0;

    // another dangerous ghost close by, on the other side of Pac-Man: no way out
    const others = f.ghosts.map((g, j) => ({ j, g, v: vec(pac, g[0], g[1]) }))
        .filter((o) => o.j !== killer && dangerous(o.g) && len(o.v) <= TRAP_TILES * TILE);
    const pincer = others.find((o) => len(kv) > 0 && dot(o.v, kv) / (len(o.v) * len(kv)) < -0.5);

    // was the killer frightened (blue) in the last 3 seconds?
    let blueAgo = null;
    for (let j = a; j >= Math.max(since, a - 3 * STEPS_PER_S); j--) {
        if (scared(frames[j].ghosts[killer])) { blueAgo = a - j; break; }
    }
    // standing still in the last second (5 or more moves without moving, as the stall metrics count it)
    let still = 0;
    for (let j = Math.max(since + 1, a - STEPS_PER_S + 1); j <= a; j++) {
        const p = frames[j].pac, q = frames[j - 1].pac;
        if (p[0] === q[0] && p[1] === q[1]) still++;
    }
    // turn-backs in the last 3 seconds
    let turns = 0;
    for (let j = Math.max(since + 1, a - 3 * STEPS_PER_S + 1); j <= a; j++) {
        const d0 = frames[j - 1].pac[2], d1 = frames[j].pac[2];
        if (d0 !== d1 && (d0 + 2) % 4 === d1) turns++;
    }
    // how long the killer had been within 5 tiles
    let close = 0;
    for (let j = a; j >= start; j--) {
        const g = frames[j].ghosts[killer];
        if (len(vec(frames[j].pac, g[0], g[1])) > 5 * TILE) break;
        close++;
    }
    const pellet = nearestPowerPellet(f);
    // the model's own view: its value estimate over the last 3 seconds, and its last move
    const vals = tel.value ? tel.value.slice(Math.max(since, a - 3 * STEPS_PER_S), a + 1).filter((x) => typeof x === "number") : [];
    const vNow = vals.length ? vals[vals.length - 1] : null, vMax = vals.length ? Math.max(...vals) : null;
    const vDrop = vals.length && vMax > 0 ? (vMax - vNow) / vMax : null;
    const probs = tel.action_probs?.[a] || null, move = acts[a] ?? null;      // the move made from the last frame alive
    // hybrid runs: the decision may have been a skill (telemetry.decisions; `acts` holds the move it made). Its name, and for how
    // many moves before the death a skill had been making the moves
    const hy = tel.hybrid, decision = tel.decisions?.[a] ?? move;
    const skill = hy && decision !== null && decision >= hy.n_primitive ? hy.skills[decision - hy.n_primitive] : null;
    const skillName = skill ? (skill.name || `${skill.skill_id}@v${skill.version}`) : null;
    let skillMoves = 0;
    if (skill) for (let j = a; j >= since && tel.decisions[j] === decision; j--) skillMoves++;

    let cause;
    if (blueAgo !== null) cause = "power_off";
    else if (pincer) cause = "trapped";
    else if (still >= 5) cause = "stopped";
    else if (where === "ahead" || where === "on") cause = "head_on";
    else if (where === "behind") cause = "from_behind";
    else cause = "cut_off";

    const name = GHOST_NAMES[killer];
    const headline = {
        power_off: `Power pellet wore off: caught by ${name}`,
        trapped: `Trapped between ${name} and ${GHOST_NAMES[pincer?.j]}`,
        stopped: `Stopped and got caught by ${name}`,
        head_on: towards ? `Ran into ${name} head-on` : `Ran into ${name}`,
        from_behind: `Caught from behind by ${name}`,
        cut_off: `Cut off at a junction by ${name}`,
    }[cause];

    const notes = [];
    if (blueAgo !== null) notes.push(blueAgo === 0 ? `${name} was still turning back from blue.`
        : `${name} stopped being blue ${secs(blueAgo).toFixed(1)} s before${where === "ahead" ? ", and Pac-Man was still heading for it" : ""}.`);
    if (close <= 3) notes.push(`${name} closed in fast: within 5 tiles for only ${secs(close).toFixed(1)} s.`);
    else notes.push(`${name} was within 5 tiles for ${secs(close).toFixed(1)} s before it struck.`);
    if (still >= 5 && cause !== "stopped") notes.push(`Pac-Man stood still for ${still} of its last ${STEPS_PER_S} moves.`);
    if (turns >= 3) notes.push(`Pac-Man turned back ${turns} times in the last 3 s.`);
    if (pellet !== null && pellet <= 6 && cause !== "power_off") notes.push(`A power pellet was ${pellet.toFixed(0)} tiles away.`);
    if (vDrop !== null) notes.push(vDrop >= 0.25 ? `Its value estimate fell ${(100 * vDrop).toFixed(0)}% in the last 3 s: it saw the danger.`
                                                 : "Its value estimate hardly changed: it did not see this coming.");
    if (skill) notes.push(`Last move: ${MOVE_NAMES[move] ?? move}, made by the skill ${skillName}`
        + `${probs ? ` (the model gave the skill ${(100 * probs[decision]).toFixed(0)}%)` : ""}`
        + `${skillMoves > 1 ? `; the skill had made the last ${skillMoves} moves (${secs(skillMoves).toFixed(1)} s)` : ""}.`);
    else if (move !== null) notes.push(`Last move: ${MOVE_NAMES[move] ?? move}${probs ? ` (the model gave it ${(100 * probs[move]).toFixed(0)}%)` : ""}.`);

    return {
        index, of: total, step: k, last_alive: a, start, seconds: secs(a), cause, headline, notes,
        ghost: killer, ghost_name: name, side: where, ghost_towards: towards, ghost_tiles: +tiles(len(kv)).toFixed(1),
        trapped_by: pincer ? pincer.j : null, blue_ago_s: blueAgo === null ? null : +secs(blueAgo).toFixed(2),
        still, turns, close_s: +secs(close).toFixed(2), power_pellet_tiles: pellet === null ? null : +pellet.toFixed(1),
        value_drop: vDrop === null ? null : +vDrop.toFixed(3), last_move: move,
        last_skill: skillName, skill_moves: skillMoves,
        lives_left: frames[k].lives, score: f.score,
    };
}

// counts per cause, most common first: [[cause, n], ...]
export function causeCounts(deaths) {
    const n = {};
    for (const d of deaths) n[d.cause] = (n[d.cause] || 0) + 1;
    return Object.entries(n).sort((x, y) => y[1] - x[1]);
}

// Node CLI: node lab/static/deaths.mjs <replay.json>...
if (typeof process !== "undefined" && process.argv?.[1] && /deaths\.mjs$/.test(process.argv[1])) {
    const { readFileSync } = await import("node:fs");
    const web = new URL("../../pacman_gym/web/", import.meta.url);
    const { loadPacman } = await import(new URL("pacman_wasm.js", web));
    const { createPlayer } = await import(new URL("replay.mjs", web));
    const wasm = readFileSync(new URL("pacman_core.wasm", web));
    const out = [];
    for (const path of process.argv.slice(2)) {
        const replay = JSON.parse(readFileSync(path, "utf8"));
        const frames = recordFrames(createPlayer(await loadPacman(wasm), replay));
        out.push({ file: path, deaths_recorded: replay.outcome?.deaths ?? null, deaths: analyseDeaths(frames, replay) });
    }
    console.log(JSON.stringify(out));
}
