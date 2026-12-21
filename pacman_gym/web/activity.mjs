// Activity log of a replay: the policy's decisions and the significant gameplay events, as data for the page's Activity panel.
// Works in browsers and Node (ES module); no DOM.
//
//   import { analyzeReplay, feedEntries, visibleCount, summaryAt } from "./activity.mjs";
//   const a = analyzeReplay(game, replay);              // one pass over the whole replay on its own engine instance
//   const entries = feedEntries(a, "moves");            // "moves" | "moments" | "skills"; each entry has .k
//   const shown = entries.slice(0, visibleCount(entries, player.k));   // what the replay has reached; nothing later
//
// Everything is derived from the replay file alone, so the feed depends only on the playback position k (the number of
// policy decisions played), never on playback speed or on how the position was reached. Decision i is played by step
// i + 1, so an entry for decision i has k = i + 1 and appears when the replay has played that step.
//
// Data integrity. Each item says where it comes from:
//   recorded       taken from the file: the executed action, the policy's probabilities, the value estimate, the action mask,
//                  the hybrid selection and the skill names, the deterministic/sampled setting, the recorded outcome
//   reconstructed  derived by re-running the recorded actions on the engine: pellets, power pellets, ghosts eaten, fruit,
//                  lives, levels, how Pac-Man actually moved, pellet-less stretches, and runs of repeated skill selections
// Missing or inconsistent telemetry is left out (and listed in analysis.notes); nothing is filled in.
import { createPlayer, PELLETS_PER_LEVEL } from "./replay.mjs";

export const ACTION_NAMES = ["noop", "up", "down", "left", "right"];
export const ARROWS = ["•", "▲", "▼", "◀", "▶"];
export const TICKS_PER_SECOND = 60;
export const NO_PELLET_STEPS = 60;           // a pellet-less stretch is reported once it reaches this many decisions (4 s at 15 steps/s)
export const SKILL_STREAK_KEY_MIN = 3;       // a run of the same skill selected this often in a row is a key moment
const GHOST_NAMES = ["Blinky", "Pinky", "Inky", "Clyde"];
const GHOST_EYES = 4;
const FRUIT_POINTS = new Set([100, 300, 500, 700, 1000, 2000, 3000, 5000]);
const PELLET_POINTS = 10, POWER_POINTS = 50;
const EVENT_LABELS = {
    power_pellet: "Power pellet collected", ghost_eaten: "Ghost eaten", fruit: "Fruit collected", life_lost: "Life lost",
    level_complete: "Level completed", episode_end: "Episode ended", no_pellet: "No pellet collected", skill_streak: "Skill streak ended",
};

export function formatTicks(ticks, forceHours = false) {
    const totalSec = Math.max(0, Number.isFinite(ticks) ? ticks / TICKS_PER_SECOND : 0);
    const h = Math.floor(totalSec / 3600);
    const rem = totalSec - h * 3600;
    const m = Math.floor(rem / 60);
    const sec = (rem - m * 60).toFixed(1).padStart(4, "0");
    if (forceHours || h > 0) {
        return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${sec}`;
    }
    return `${m}:${sec}`;
}

// Engine timing for a replay: derived from the recording's own tick rate and frame_skip metadata (never hardcoded to a playback speed).
export function replayTiming(replay) {
    const eng = replay?.engine ?? {};
    const tps = Number.isFinite(eng.ticks_per_second) && eng.ticks_per_second > 0 ? eng.ticks_per_second
        : Number.isFinite(eng.hz) && eng.hz > 0 ? eng.hz : TICKS_PER_SECOND;
    const frameSkip = Number.isFinite(eng.frame_skip) && eng.frame_skip > 0 ? eng.frame_skip : 4;
    const stepsPerSecond = tps / frameSkip;
    return { ticksPerSecond: tps, frameSkip, stepsPerSecond, stepMs: 1000 / stepsPerSecond };
}

// Game time (seconds) elapsed from replay start (step 0) to step k. Uses actual engine ticks recorded during analysis when available,
// falling back to frame_skip * k / ticksPerSecond. Always independent of playback speed.
export function elapsedSecondsAt(replay, analysis, k) {
    const n = replay?.actions?.length ?? 0;
    const pos = Math.max(0, Math.min(n, Math.round(Number(k) || 0)));
    const { ticksPerSecond, frameSkip } = replayTiming(replay);
    if (analysis?.stepTicks && analysis.stepTicks.length > pos) {
        return Math.max(0, (analysis.stepTicks[pos] - analysis.stepTicks[0]) / ticksPerSecond);
    }
    if (pos === n && Number.isFinite(replay?.outcome?.game_ticks)) {
        const startTicks = (Number.isInteger(replay?.noop_start) ? replay.noop_start : 0) * frameSkip;
        return Math.max(0, (replay.outcome.game_ticks - startTicks) / ticksPerSecond);
    }
    return (pos * frameSkip) / ticksPerSecond;
}

export function totalDurationSeconds(replay, analysis) {
    return elapsedSecondsAt(replay, analysis, replay?.actions?.length ?? 0);
}

// Formats a duration in seconds as MM:SS, or HH:MM:SS when >= 1 hour (or when forceHours is true so elapsed matches total).
export function formatClock(seconds, forceHours = false) {
    const sec = Math.max(0, Number.isFinite(seconds) ? Math.floor(seconds) : 0);
    const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
    const pad = (x) => String(x).padStart(2, "0");
    return forceHours || h > 0 ? `${pad(h)}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
}

export function replayEnding(replay) {
    const o = replay?.outcome || {};
    if (o.terminated === true) return "Game over";
    if (o.truncated === true) {
        const limit = replay?.engine?.max_episode_steps;
        return o.termination_reason === "time_limit" || (Number.isInteger(limit) && o.steps === limit)
            ? "Truncated at the step limit" : "Truncated (reason not recorded)";
    }
    return "Replay ended";
}

// The optional telemetry of a replay, checked for consistency. Series that do not fit the recorded actions are dropped
// (with a note) instead of being shown.
export function readTelemetry(replay) {
    const n = replay.actions.length, tel = replay.telemetry ?? {}, notes = [];
    const series = (name, ok) => {
        const s = tel[name];
        if (s === undefined || s === null) return null;
        if (!Array.isArray(s) || s.length !== n || !s.every(ok)) { notes.push(`telemetry ${name} does not match the ${n} recorded actions and was ignored`); return null; }
        return s;
    };
    const num = (x) => typeof x === "number" && Number.isFinite(x);
    let hybrid = null;
    if (tel.hybrid !== undefined && tel.hybrid !== null) {
        const h = tel.hybrid;
        if (h && Number.isInteger(h.n_primitive) && Array.isArray(h.skills) && h.skills.length > 0) hybrid = h;
        else notes.push("telemetry hybrid is malformed and was ignored");
    }
    // recordings with only the top-level hybrid block (skillforge.replay before telemetry.hybrid was added): the policy's choices are
    // hybrid.selected and the skills are named by hybrid.action_map ("<skill_id>@v<version>" after the primitive moves)
    let legacyDecisions = null;
    const top = replay.hybrid;
    if (!hybrid && tel.decisions == null && top && Array.isArray(top.action_map) && Array.isArray(top.selected)) {
        const skills = top.action_map.slice(ACTION_NAMES.length).map((name, k) => {
            const m = /^(.+)@v(\d+)$/.exec(String(name));
            return { index: ACTION_NAMES.length + k, skill_id: m ? m[1] : String(name), version: m ? Number(m[2]) : null, name: null };
        });
        if (skills.length > 0) { hybrid = { n_primitive: ACTION_NAMES.length, skills }; legacyDecisions = top.selected; }
    }
    const size = hybrid ? hybrid.n_primitive + hybrid.skills.length : ACTION_NAMES.length;
    const probs = series("action_probs", (r) => Array.isArray(r) && r.length === size && r.every(num));
    const value = series("value", num);
    const mask = series("action_mask", (m) => Number.isInteger(m) && m >= 0 && m < 2 ** size);
    let decisions = series("decisions", (d, i) => Number.isInteger(d) && d >= 0 && d < size);
    if (legacyDecisions) {
        const ok = legacyDecisions.length === n && legacyDecisions.every((d) => Number.isInteger(d) && d >= 0 && d < size);
        if (ok) decisions = legacyDecisions; else notes.push(`hybrid.selected does not match the ${n} recorded actions and was ignored`);
    }
    if (hybrid && !decisions) { notes.push("hybrid telemetry without usable decisions was ignored"); hybrid = null; }
    if (!hybrid && decisions) decisions = null;
    // multi-step hybrid recordings: option_step[i] = 0 for a policy decision, j > 0 when a capability started j steps earlier still had
    // control (no new decision); option_end[i] = why that execution ended, on its last step
    const optionStep = hybrid ? series("option_step", (x) => Number.isInteger(x) && x >= 0) : null;
    const optionEnd = optionStep ? series("option_end", (x) => typeof x === "string") : null;
    return { probs, value, mask, decisions, hybrid, size, notes, optionStep, optionEnd };
}

function skillInfo(hybrid, index) {
    const s = hybrid.skills.find((x) => x.index === index);
    if (!s) return { index, id: `skill ${index}`, label: `skill ${index}` };
    const id = `${s.skill_id}@v${s.version}`;
    return { index, id, label: s.name || id, name: s.name || null };
}

export function actionLabel(a, index) {
    if (index < ACTION_NAMES.length) return ACTION_NAMES[index];
    return a.hybrid ? skillInfo(a.hybrid, index).label : `action ${index}`;
}

function movementOf(before, after, reset) {
    if (reset) return { kind: "reset", dir: null };
    let dx = after.pacman.x - before.pacman.x, dy = after.pacman.y - before.pacman.y;
    if (Math.abs(dx) > 100) dx = -Math.sign(dx);            // through the side tunnel
    if (dx === 0 && dy === 0) return { kind: "stopped", dir: null };
    const dir = Math.abs(dx) >= Math.abs(dy) ? (dx > 0 ? "right" : "left") : (dy > 0 ? "down" : "up");
    return { kind: "moved", dir };
}

function countTile(tiles, v) { let c = 0; for (let i = 0; i < tiles.length; i++) if (tiles[i] === v) c++; return c; }

// One pass over the replay on `game` (a pacman_core.wasm instance; it is reset and left at the end of the replay).
export function analyzeReplay(game, replay) {
    const n = replay.actions.length, T = readTelemetry(replay), src = replay.source ?? {};
    const p = createPlayer(game, replay).reset();
    const useHours = totalDurationSeconds(replay, null) >= 3600;
    // every recorded action is one primitive step; multi-step recordings ("variable") list each step a capability executed
    const hybrid = T.hybrid, stepsPerSelection = Number.isInteger(hybrid?.steps_per_selection) ? hybrid.steps_per_selection : 1;
    const A = { n, hybrid, size: T.size, notes: T.notes, decisions: [], events: [], noopStart: replay.noop_start,
        deterministic: typeof src.deterministic === "boolean" ? src.deterministic : null,
        maskMode: src.action_mask ?? null, hasProbs: !!T.probs, hasMask: !!T.mask, hasValue: !!T.value, isHybrid: !!hybrid,
        stepsPerSelection,
        startPellets: p.obs.dotsEaten };       // eaten during the no-op start, before the first policy decision; not counted below
    const cum = (key) => (A.cum[key] = new Int32Array(n + 1));
    A.cum = {};
    for (const key of ["pellets", "lives_lost", "power", "ghosts", "primitive", "skill", "skillSteps"]) cum(key);
    A.stepTicks = new Int32Array(n + 1);
    A.stepTicks[0] = p.obs.ticks;
    let seq = 0, sinceTick = 0, gap = 0;
    const addEvent = (k, type, text, source, extra = {}) => {
        const ev = { id: `e${seq}`, seq: seq++, kind: "event", k, type, label: EVENT_LABELS[type], text, source, ...extra };
        A.events.push(ev);
        return ev;
    };
    for (let i = 0; i < n; i++) {
        const before = p.obs;
        p.step();
        const after = p.obs, k = i + 1;
        const lifeLost = Math.max(0, before.lives - after.lives), levelUp = after.level > before.level;
        const sameLevel = !levelUp;
        let pellets = sameLevel ? after.dotsEaten - before.dotsEaten : PELLETS_PER_LEVEL - before.dotsEaten + after.dotsEaten;
        if (pellets < 0) pellets = 0;
        let power = 0;
        if (pellets > 0) power = sameLevel ? Math.max(0, countTile(before.tiles, 3) - countTile(after.tiles, 3)) : countTile(before.tiles, 3);
        const ghostsEaten = [];
        if (!lifeLost && !levelUp) {
            for (let g = 0; g < 4; g++) if (before.ghosts[g].state !== GHOST_EYES && after.ghosts[g].state === GHOST_EYES) ghostsEaten.push(g);
        }
        let fruit = 0;
        if (before.fruitActive && !after.fruitActive && !lifeLost && !levelUp && ghostsEaten.length === 0) {
            const residual = after.score - before.score - PELLET_POINTS * (pellets - power) - POWER_POINTS * power;
            if (FRUIT_POINTS.has(residual)) fruit = residual;
        }
        const selected = T.decisions ? T.decisions[i] : replay.actions[i];
        const executed = replay.actions[i];
        const skill = hybrid && selected >= hybrid.n_primitive ? skillInfo(hybrid, selected) : null;
        const row = T.probs ? T.probs[i] : null;
        let argmax = null;
        if (row) { argmax = 0; for (let a = 1; a < row.length; a++) if (row[a] > row[argmax]) argmax = a; }
        let available = null, masked = null;
        if (T.mask) {
            available = Array.from({ length: T.size }, (_, a) => !!(T.mask[i] >> a & 1));   // size < 31 in practice
            masked = available.map((v, a) => (v ? -1 : a)).filter((a) => a >= 0);
        }
        const d = {
            id: `d${i}`, kind: "decision", k, step: i + 1, tick: before.ticks, time: formatTicks(before.ticks, useHours),
            selected, executed, type: skill ? "skill" : "primitive", skill,
            p: row ? row[selected] : null, probs: row, value: T.value ? T.value[i] : null,
            argmax, topChoice: row ? argmax === selected : null, available, masked,
            maskAffected: masked ? masked.length > 0 : null,
            how: A.deterministic === null ? null : A.deterministic ? "argmax" : "sampled",
            movement: movementOf(before, after, lifeLost > 0 || levelUp),
            pellets, lifeLost, levelUp, power, ghostsEaten, fruit, tags: [],
            optionStep: T.optionStep ? T.optionStep[i] : null, optionEnd: T.optionEnd ? T.optionEnd[i] || null : null,
        };
        A.decisions.push(d);
        // reconstructed events of this step
        if (power > 0) { addEvent(k, "power_pellet", `Power pellet collected (score ${after.score})`, "reconstructed", { tick: after.ticks }); d.tags.push("power_pellet"); }
        for (const g of ghostsEaten) { addEvent(k, "ghost_eaten", `${GHOST_NAMES[g]} eaten`, "reconstructed", { tick: after.ticks }); d.tags.push("ghost_eaten"); }
        if (fruit) { addEvent(k, "fruit", `Bonus item collected (+${fruit})`, "reconstructed", { tick: after.ticks }); d.tags.push("fruit"); }
        if (lifeLost) { addEvent(k, "life_lost", `Life lost (${after.lives} left)`, "reconstructed", { tick: after.ticks }); d.tags.push("life_lost"); }
        if (levelUp) { addEvent(k, "level_complete", `Level ${before.level + 1} completed (score ${after.score})`, "reconstructed", { tick: after.ticks }); d.tags.push("level_complete"); }
        if (pellets > 0 || lifeLost || levelUp) gap = 0; else gap++;
        if (gap === NO_PELLET_STEPS) { addEvent(k, "no_pellet", `No pellet collected for ${NO_PELLET_STEPS} decisions`, "reconstructed", { tick: after.ticks }); d.tags.push("no_pellet"); }
        // cumulative statistics after step k
        const c = A.cum;
        c.pellets[k] = c.pellets[k - 1] + pellets; c.lives_lost[k] = c.lives_lost[k - 1] + lifeLost;
        c.power[k] = c.power[k - 1] + power; c.ghosts[k] = c.ghosts[k - 1] + ghostsEaten.length;
        c.primitive[k] = c.primitive[k - 1] + (skill ? 0 : 1); c.skill[k] = c.skill[k - 1] + (skill ? 1 : 0);
        c.skillSteps[k] = c.skillSteps[k - 1] + (skill ? stepsPerSelection : 0);
        A.stepTicks[k] = after.ticks;
    }
    // the end of the episode, from the recorded outcome
    const o = replay.outcome ?? {};
    if (n > 0) {
        const text = `${replayEnding(replay)}: score ${o.score ?? p.obs.score}`;
        const ev = addEvent(n, "episode_end", text, o.terminated !== undefined ? "recorded" : "reconstructed", { tick: p.obs.ticks });
        A.decisions[n - 1].tags.push("episode_end");
        ev.final = true;
    }
    if (hybrid) buildSkillEntries(A);
    return A;
}

// Runs of one skill selected on consecutive decisions. Skills last one environment step and the policy decides again at every
// step, so a run is not a recorded commitment: it is reconstructed from the sequence of recorded selections.
function buildSkillEntries(A) {
    const ds = A.decisions, entries = [], streaks = [];
    let cur = null, seq = 0;
    const close = (endDecision, k, reason) => {
        const len = cur.end - cur.start + 1, runs = [];
        for (const a of cur.actions) { const last = runs[runs.length - 1]; if (last && last[0] === a) last[1]++; else runs.push([a, 1]); }
        const next = endDecision ? { selected: endDecision.selected, type: endDecision.type, label: actionLabel(A, endDecision.selected) } : null;
        const streak = { id: `s${seq++}`, kind: "skill", subtype: "streak_end", k, skill: cur.skill, startStep: cur.start + 1, endStep: cur.end + 1,
            length: len, steps: len * A.stepsPerSelection, actions: runs.map(([a, c]) => ({ action: ACTION_NAMES[a], count: c })), next, reason, source: "reconstructed" };
        streaks.push(streak);
        entries.push(streak);
        cur = null;
    };
    const multi = A.decisions.some((d) => d.optionStep !== null);
    ds.forEach((d, i) => {
        // multi-step recordings: one streak per EXECUTION (a new policy decision, option_step 0, starts a new one), ended by its recorded reason
        if (cur && multi && d.skill && d.selected === cur.skill.index && d.optionStep === 0) close(d, d.k, cur.endReason || "capability started again");
        if (cur && !(d.skill && d.selected === cur.skill.index)) close(d, d.k, cur.endReason || "different selection");
        if (!d.skill) return;
        if (!cur) cur = { skill: d.skill, start: i, end: i, actions: [] };
        cur.end = i; cur.actions.push(d.executed);
        if (d.optionEnd) cur.endReason = d.optionEnd.replace(/_/g, " ");
        const runLength = i - cur.start + 1;
        entries.push({ id: `k${i}`, kind: "skill", subtype: "selected", k: d.k, decision: d, skill: d.skill, p: d.p, executed: d.executed,
            newStreak: runLength === 1, reselected: runLength > 1 && !multi, continuing: multi && d.optionStep > 0, runLength, source: "recorded" });
    });
    if (cur) close(null, A.n, "episode ended");
    A.skillEntries = entries;
    A.streaks = streaks;
}

// ---- moves: the concise default history --------------------------------------------------------------------------------------
// Consecutive decisions that chose the same action form one move. A NOOP while Pac-Man keeps moving in the direction he was already
// moving (or while the game resets him after a death or a level) is routine: it is counted inside the current move instead of being
// listed. Any other NOOP is a move of its own. The gameplay events below end the current move and are listed between moves.
// A move entry is placed at its first decision (k); what it shows is computed by moveSummary(A, move, k) from the decisions played so
// far, so a move still in progress never reveals its later length or outcome.
export const MOVE_EVENTS = new Set(["power_pellet", "ghost_eaten", "fruit", "life_lost", "level_complete", "episode_end"]);

function buildMoves(A) {
    const list = [], ds = A.decisions;
    let cur = null, lastDir = null, seq = 0;
    for (let i = 0; i < ds.length; i++) {
        const d = ds[i], mv = d.movement;
        const routineNoop = d.selected === 0 && (mv.kind === "reset" || (mv.kind === "moved" && mv.dir === lastDir));
        if (routineNoop && cur) cur.i1 = i;
        else {
            const key = d.selected === 0 ? "noop" : String(d.selected);
            if (cur && cur.key === key) cur.i1 = i;
            else {
                cur = { id: `v${seq++}`, kind: "move", k: d.k, i0: i, i1: i, key, selected: d.selected,
                        type: d.skill ? "skill" : d.selected === 0 ? "noop" : "direction", skill: d.skill };
                list.push(cur);
            }
        }
        if (mv.kind === "moved") lastDir = mv.dir;
        else if (mv.kind === "reset") lastDir = null;
        for (const t of d.tags) {
            if (!MOVE_EVENTS.has(t)) continue;
            for (const e of A.events) if (e.k === d.k && e.type === t && !list.includes(e)) list.push(e);
            cur = null;
        }
    }
    return list;
}

// What a move shows at replay position k (k >= move.k). Counts only decisions 1..k.
export function moveSummary(A, move, k) {
    const last = Math.min(move.i1, k - 1), ds = A.decisions, first = ds[move.i0];
    const s = { k: move.k, time: first.time, step: first.step, endStep: last + 1, selected: move.selected, type: move.type, skill: move.skill,
                p: first.p, pMin: null, pMax: null, chosen: 0, routineNoops: 0, taken: 0, continued: 0, stopped: 0, reset: 0, lastOtherDir: null, executed: [] };
    const dirName = ACTION_NAMES[move.selected];
    for (let i = move.i0; i <= last; i++) {
        const d = ds[i], mv = d.movement;
        if (d.selected !== move.selected) { s.routineNoops++; continue; }
        s.chosen++;
        if (d.p !== null) { s.pMin = s.pMin === null ? d.p : Math.min(s.pMin, d.p); s.pMax = s.pMax === null ? d.p : Math.max(s.pMax, d.p); }
        const ex = s.executed[s.executed.length - 1];
        if (ex && ex.action === d.executed) ex.count++; else s.executed.push({ action: d.executed, count: 1 });
        if (mv.kind === "reset") s.reset++;
        else if (mv.kind === "stopped") s.stopped++;
        else if (move.type === "direction" && mv.dir === dirName) { s.taken++; if (s.firstTaken === undefined) s.firstTaken = s.chosen - s.reset - 1; }
        else { s.continued++; s.lastOtherDir = mv.dir; if (s.firstTaken !== undefined) s.untakenAfter = true; }
        if (mv.kind === "stopped" && s.firstTaken !== undefined) s.untakenAfter = true;
    }
    // how the requested direction turned out; null when every counted step moved Pac-Man that way (nothing to qualify).
    // "delayed": Pac-Man kept going (or stood) for the first `delay` steps, then moved the requested way on every later step.
    if (move.type === "direction") {
        const judged = s.chosen - s.reset;
        s.delay = s.firstTaken ?? null;
        s.outcome = judged === 0 ? null : s.taken === judged ? null : s.taken === 0
            ? (s.stopped === judged ? "blocked" : "not_taken") : !s.untakenAfter ? "delayed" : "partly";
    } else if (move.type === "noop") {
        s.outcome = s.stopped === s.chosen - s.reset && s.stopped > 0 ? "stopped" : s.stopped > 0 ? "partly_stopped" : "moving";
    } else s.outcome = null;
    return s;
}

// Entries of one view, ordered by k (stable): "moves" | "moments" | "skills".
export function feedEntries(A, mode) {
    if (A._feeds?.[mode]) return A._feeds[mode];
    let list;
    if (mode === "moves") list = buildMoves(A);
    else if (mode === "moments") {
        list = [...A.events];
        for (const s of A.streaks ?? []) {
            if (s.length >= SKILL_STREAK_KEY_MIN) {
                list.push({ ...s, kind: "event", type: "skill_streak", label: EVENT_LABELS.skill_streak, id: `m${s.id}`,
                    text: `${s.skill.label} selected ${s.length} times in a row` });
            }
        }
        list.sort((x, y) => x.k - y.k || (x.type === "episode_end") - (y.type === "episode_end"));
    } else if (mode === "skills") list = A.skillEntries ?? [];
    else throw new Error(`unknown feed ${mode}`);
    (A._feeds ??= {})[mode] = list;
    return list;
}

// Number of entries (ordered by k) the replay has reached at position k.
export function visibleCount(entries, k) {
    let lo = 0, hi = entries.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (entries[mid].k <= k) lo = mid + 1; else hi = mid; }
    return lo;
}

// Statistics of the part of the replay played so far (position k).
export function summaryAt(A, k) {
    k = Math.max(0, Math.min(A.n, k));
    const c = A.cum, s = {
        k, decisions: k, primitive: c.primitive[k], skill: c.skill[k], pellets: c.pellets[k], livesLost: c.lives_lost[k],
        powerPellets: c.power[k], ghostsEaten: c.ghosts[k], hybrid: A.isHybrid,
        skillDecisionPct: null, skillStepPct: null,
    };
    if (A.isHybrid && k > 0) {
        s.skillDecisionPct = 100 * s.skill / k;                                  // share of policy decisions that selected a skill
        s.skillStepPct = 100 * c.skillSteps[k] / (k * A.stepsPerSelection);       // share of environment steps a skill controlled
    }
    return s;
}


// ---- policy variant of a replay -------------------------------------------------------------------------------------------
// The same four variants as the Lab's model classification (lab/model_class.py), read from what the replay itself records: the embedded training
// configuration (replay.experiment.config) and the hybrid telemetry. Never from the run's name. A replay without either (the bundled ones recorded
// before the experiment block existed) is reported as Standard with `inferred: true`, because nothing in it says otherwise.
export const POLICY_VARIANTS = {
    standard: "Standard", skill_aware: "Skill-aware", hybrid_single_step: "Single-step Hybrid", hybrid_multi_step: "Multi-step Hybrid",
};

export function replayVariant(replay, classification = null) {
    const cfg = replay?.experiment?.config ?? null, hy = cfg?.hybrid ?? {}, tel = replay?.telemetry ?? {}, th = tel.hybrid ?? null;
    const algo = replay?.experiment?.policy?.algorithm ?? null;
    const family = !algo ? "PPO" : /PPO/i.test(algo) ? "PPO" : algo;
    const selects = (!!th && Array.isArray(tel.decisions)) || Array.isArray(replay?.hybrid?.selected);
    const steps = Number.isInteger(hy.max_option_steps) ? hy.max_option_steps : Number.isInteger(th?.steps_per_selection) ? th.steps_per_selection : th?.steps_per_selection === "variable" ? 2 : 1;
    if (!cfg && classification?.variant && (!selects || classification.policy === "hybrid")) {
        return { variant: classification.variant, label: classification.label, inferred: false,
                 executesCapabilities: classification.policy === "hybrid", observesCapabilities: classification.observations?.capabilities,
                 observationLevel: classification.observations?.level ?? "none", maxOptionSteps: classification.max_option_steps ?? null,
                 manifest: classification.capability_set?.manifest ?? null };
    }
    let variant, inferred = false;
    if (hy.manifest && hy.availability_only && !selects) variant = "skill_aware";
    else if (selects || hy.manifest) variant = steps > 1 ? "hybrid_multi_step" : "hybrid_single_step";
    else { variant = "standard"; inferred = !cfg; }
    const level = hy.skill_obs_outcomes ? "outcomes" : hy.skill_obs ? "skill" : variant === "skill_aware" ? "availability" : "none";
    return { variant, label: `${POLICY_VARIANTS[variant]} ${family}`, inferred, observesCapabilities: level !== "none", observationLevel: level,
             executesCapabilities: variant.startsWith("hybrid"), maxOptionSteps: variant.startsWith("hybrid") ? steps : null,
             manifest: hy.manifest ?? null };
}

// ---- training lineage of a replay -----------------------------------------------------------------------------------------
// Extracts verified cumulative PPO steps, inherited PPO steps and current-run steps without guessing.
// Older recordings without lineage metadata keep status = null and cumulative = null; incomplete/unknown lineage keeps verified = false.
export function replayLineage(replay) {
    const s = replay?.source ?? {};
    const st = s.training ?? {};
    const et = replay?.experiment?.training ?? {};
    const lin = replay?.experiment?.lineage ?? replay?.experiment?.extensions?.lineage ?? null;
    const isNum = (x) => typeof x === "number" && Number.isFinite(x);
    const current = isNum(et.checkpoint_timesteps) ? et.checkpoint_timesteps
        : isNum(s.timesteps) ? s.timesteps
        : isNum(st.timesteps) ? st.timesteps
        : isNum(lin?.current_ppo_steps) ? lin.current_ppo_steps : null;
    const status = lin?.status ?? st.lineage_status ?? et.lineage_status ?? null;
    const inherited = isNum(lin?.inherited_ppo_steps) ? lin.inherited_ppo_steps
        : isNum(st.inherited_ppo_steps) ? st.inherited_ppo_steps
        : isNum(et.inherited_ppo_steps) ? et.inherited_ppo_steps : null;
    const cumulative = isNum(lin?.cumulative_ppo_steps) ? lin.cumulative_ppo_steps
        : isNum(st.cumulative_ppo_steps) ? st.cumulative_ppo_steps
        : isNum(et.cumulative_ppo_steps) ? et.cumulative_ppo_steps : null;
    const verified = status === "complete" && isNum(current) && isNum(cumulative) && isNum(inherited) && cumulative === current + inherited;
    const hasInherited = verified && inherited > 0;
    const incomplete = status != null && !verified;
    const reasons = Array.isArray(lin?.unknown_reasons) ? lin.unknown_reasons : [];
    const bcStages = lin?.behaviour_cloning?.stages || 0;
    const bcSamples = isNum(lin?.behaviour_cloning?.total_samples) ? lin.behaviour_cloning.total_samples : null;
    return { current, inherited, cumulative, status, verified, hasInherited, incomplete, reasons, bcStages, bcSamples };
}

// Engine collision mode recorded in a replay ("strict" or "legacy"; older recordings omit collision_mode and use the legacy engine).
export function replayEngineMode(replay) {
    const cm = replay?.engine?.collision_mode ?? replay?.experiment?.engine?.collision_mode ?? replay?.experiment?.config?.env?.collision_mode;
    return cm === "strict" ? "strict" : "legacy";
}
