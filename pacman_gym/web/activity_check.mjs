// Checks of the activity log (activity.mjs) on the WASM engine; no browser needed.
//   node pacman_gym/web/activity_check.mjs [replay.json ...]      (default: the bundled replays)
// Covers: bundled (standard PPO) replays, a SYNTHETIC hybrid replay built here from a bundled one (a test fixture: it exercises the
// hybrid code paths and is never shipped or shown as research data), missing and corrupt telemetry, event/decision ordering, the
// "nothing from the future" rule, and agreement of the reconstructed counts with the recorded outcome.
import { readFileSync, readdirSync } from "node:fs";
import { loadPacman } from "./pacman_wasm.js";
import { createPlayer } from "./replay.mjs";
import { analyzeReplay, feedEntries, visibleCount, summaryAt, moveSummary, MOVE_EVENTS, SKILL_STREAK_KEY_MIN, NO_PELLET_STEPS,
         replayTiming, elapsedSecondsAt, totalDurationSeconds, formatClock, replayLineage, replayEngineMode } from "./activity.mjs";

const here = new URL(".", import.meta.url);
const game = await loadPacman(readFileSync(new URL("pacman_core.wasm", here)));
const game2 = await loadPacman(readFileSync(new URL("pacman_core.wasm", here)));
let failed = 0, passed = 0;
const check = (name, ok, detail = "") => { ok ? passed++ : failed++; console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : "  " + detail}`); };
const clone = (x) => JSON.parse(JSON.stringify(x));
const sum = (a) => a.reduce((x, y) => x + y, 0);

const args = process.argv.slice(2);
const dir = new URL("replays/", here);
// the bundled replays (listed in index.json); this machine's own recordings (index.local.json, git-ignored) are not part of the check
const bundled = new Set(JSON.parse(readFileSync(new URL("index.json", dir), "utf8")).replays.map((e) => e.file));
const files = args.length ? args : readdirSync(dir).filter((f) => bundled.has(f)).map((f) => new URL(f, dir).pathname.replace(/^\/([A-Za-z]:)/, "$1"));
const replays = files.map((f) => [f.split(/[\\/]/).pop(), JSON.parse(readFileSync(decodeURIComponent(f), "utf8"))]);

function orderOk(entries) { return entries.every((e, i) => i === 0 || entries[i - 1].k <= e.k); }
function noFuture(A, mode) {
    const entries = feedEntries(A, mode);
    for (const k of new Set([0, 1, 2, Math.floor(A.n / 3), Math.floor(A.n / 2), A.n - 1, A.n])) {
        const c = visibleCount(entries, k);
        if (c > 0 && entries[c - 1].k > k) return `k=${k}: shown entry has k=${entries[c - 1].k}`;
        if (c < entries.length && entries[c].k <= k) return `k=${k}: entry with k=${entries[c].k} hidden`;
        if (k > 0 && visibleCount(entries, k - 1) > c) return `k=${k}: feed shrinks when playing forward`;
    }
    return "";
}

// The moves feed (default view): checks against the decisions themselves, independent of how activity.mjs groups them.
function truncated(r, k) {
    const t = clone(r);
    t.actions = t.actions.slice(0, k);
    for (const key of Object.keys(t.telemetry ?? {})) if (Array.isArray(t.telemetry[key])) t.telemetry[key] = t.telemetry[key].slice(0, k);
    t.outcome = {};
    return t;
}
function checkMoves(name, A, r, compress = true) {
    const M = feedEntries(A, "moves"), moves = M.filter((e) => e.kind === "move"), ds = A.decisions;
    check(`${name}: moves feed ordered and reveals nothing from the future`, orderOk(M) && !noFuture(A, "moves"), noFuture(A, "moves"));
    check(`${name}: moves cover every decision exactly once, in order`,
        moves.every((m, j) => m.i0 <= m.i1 && (j === 0 ? m.i0 === 0 : m.i0 === moves[j - 1].i1 + 1)) && moves[moves.length - 1].i1 === A.n - 1 && moves.every((m) => m.k === m.i0 + 1));
    // every decision in a move chose the move's action, or is a NOOP while Pac-Man kept moving the way he was moving (or was being reset)
    let lastDir = null, bad = "";
    const owner = new Array(A.n);
    moves.forEach((m) => { for (let i = m.i0; i <= m.i1; i++) owner[i] = m; });
    ds.forEach((d, i) => {
        const m = owner[i], mv = d.movement;
        const routine = d.selected === 0 && (mv.kind === "reset" || (mv.kind === "moved" && mv.dir === lastDir));
        if (d.selected !== m.selected && !(routine && i > m.i0)) bad ||= `step ${d.k}: ${d.selected} in a move of ${m.selected}`;
        if (d.selected === 0 && !routine && m.selected !== 0) bad ||= `step ${d.k}: non-routine noop hidden in a move`;
        if (mv.kind === "moved") lastDir = mv.dir; else if (mv.kind === "reset") lastDir = null;
    });
    check(`${name}: a move holds only its own choices and routine noops; every other noop is shown`, !bad, bad);
    const events = M.filter((e) => e.kind === "event");
    check(`${name}: moves feed keeps power pellets, ghosts, fruit, lives, levels and the end, and nothing else as events`,
        events.length === A.events.filter((e) => MOVE_EVENTS.has(e.type)).length && events.every((e) => MOVE_EVENTS.has(e.type)));
    check(`${name}: consecutive moves differ in action unless an event separates them`,
        M.every((e, j) => e.kind !== "move" || j === 0 || M[j - 1].kind !== "move" || M[j - 1].key !== e.key));
    if (compress) check(`${name}: repeated choices are collapsed (rows ≤ 60% of decisions)`, M.length <= 0.6 * A.n, `${M.length} rows for ${A.n} decisions`);
    // what a move says about movement must match the reconstructed movement of its steps
    let claim = "";
    for (const m of moves) {
        const s = moveSummary(A, m, A.n), mine = ds.slice(m.i0, m.i1 + 1).filter((d) => d.selected === m.selected);
        if (s.chosen !== mine.length) claim ||= `move at ${m.k}: chosen ${s.chosen} vs ${mine.length}`;
        if (s.p !== ds[m.i0].p) claim ||= `move at ${m.k}: probability is not the first choice's`;
        if (m.type !== "direction") continue;
        const judged = mine.filter((d) => d.movement.kind !== "reset"), took = judged.filter((d) => d.movement.kind === "moved" && d.movement.dir === DIRS[m.selected]);
        if (s.taken !== took.length) claim ||= `move at ${m.k}: taken ${s.taken} vs ${took.length}`;
        if (s.outcome === null && took.length !== judged.length) claim ||= `move at ${m.k}: shown as plain move but not taken on every step`;
        if (s.outcome === "blocked" && !judged.every((d) => d.movement.kind === "stopped")) claim ||= `move at ${m.k}: blocked but moved`;
        if (s.outcome === "not_taken" && took.length) claim ||= `move at ${m.k}: not taken but taken`;
        if (s.outcome === "delayed" && !(judged.slice(0, s.delay).every((d) => !took.includes(d)) && judged.slice(s.delay).every((d) => took.includes(d)))) claim ||= `move at ${m.k}: delay wrong`;
    }
    check(`${name}: move wording matches the movement (plain only when every step went that way; blocked, not taken, delayed, partly)`, !claim, claim);
    // a move in progress: what it shows at k must not depend on anything after k (compared with the replay cut at k)
    let leak = "";
    for (const k of [Math.floor(A.n / 5), Math.floor(A.n / 2), Math.floor(A.n * 0.83), A.n - 1]) {
        const At = analyzeReplay(game2, truncated(r, k)), Mt = feedEntries(At, "moves").filter((e) => e.kind === "move");
        const vis = moves.slice(0, visibleCount(moves, k));
        if (vis.length !== Mt.length) { leak ||= `k=${k}: ${vis.length} moves visible vs ${Mt.length} in the cut replay`; continue; }
        vis.forEach((m, j) => {
            const a = JSON.stringify(moveSummary(A, m, k)), b = JSON.stringify(moveSummary(At, Mt[j], k));
            if (a !== b) leak ||= `k=${k}, move at step ${m.k}: ${a} vs ${b}`;
        });
    }
    check(`${name}: moves shown at a position are exactly those of the replay cut there (no future information)`, !leak, leak.slice(0, 300));
}
const DIRS = [null, "up", "down", "left", "right"];

// ---- standard PPO replays as bundled ----------------------------------------------------------------------------------------
for (const [name, r] of replays) {
    checkMoves(name, analyzeReplay(game, r), r);
    const A = analyzeReplay(game, r), o = r.outcome, n = r.actions.length;
    check(`${name}: one decision per recorded action`, A.decisions.length === n && A.n === n, `${A.decisions.length} vs ${n}`);
    check(`${name}: lives lost = recorded deaths`, summaryAt(A, n).livesLost === o.deaths, `${summaryAt(A, n).livesLost} vs ${o.deaths}`);
    check(`${name}: pellets + no-op-start pellets = recorded pellets`, summaryAt(A, n).pellets + A.startPellets === sum(o.pellets_per_level),
        `${summaryAt(A, n).pellets} + ${A.startPellets} vs ${sum(o.pellets_per_level)}`);
    check(`${name}: level completions = recorded levels cleared`, A.events.filter((e) => e.type === "level_complete").length === o.levels_cleared);
    check(`${name}: selected action = executed action and is the recorded one`, A.decisions.every((d, i) => d.selected === r.actions[i] && d.executed === r.actions[i] && d.type === "primitive"));
    check(`${name}: recorded probability of the chosen action is shown unchanged`, A.decisions.every((d, i) => d.p === r.telemetry.action_probs[i][r.actions[i]]));
    if (r.source?.deterministic) check(`${name}: deterministic replay: every choice is the argmax of the recorded probabilities`, A.decisions.every((d) => d.topChoice));
    check(`${name}: legacy file: no mask or hybrid data invented`, !A.hasMask && !A.isHybrid && A.decisions.every((d) => d.available === null && d.masked === null && d.maskAffected === null));
    check(`${name}: not a hybrid replay: no skill entries, no skill percentages`, feedEntries(A, "skills").length === 0 && summaryAt(A, n).skillDecisionPct === null);
    check(`${name}: telemetry notes empty`, A.notes.length === 0, A.notes.join("; "));
    for (const m of ["moments", "skills"]) check(`${name}: ${m} feed is ordered and reveals nothing from the future`, orderOk(feedEntries(A, m)) && !noFuture(A, m), noFuture(A, m));
    check(`${name}: every event sits on the step that produced it, and every tagged step has its event`,
        A.events.every((e) => A.decisions[e.k - 1].tags.includes(e.type)) && A.events.length === sum(A.decisions.map((d) => d.tags.length)));
    const moments = feedEntries(A, "moments");
    check(`${name}: key moments are sparse (no per-pellet entries)`, moments.length < n / 10 && moments.every((e) => e.type !== "pellet"), `${moments.length} of ${n}`);
    check(`${name}: key moments end with the recorded outcome`, moments[moments.length - 1].type === "episode_end" && moments[moments.length - 1].source === "recorded");
    // ghost-eaten events: the score must jump by at least one ghost's points on that step
    const p = createPlayer(game2, r).reset(); let ok = true, bad = "";
    for (const d of A.decisions) {
        const s0 = p.obs.score; p.step();
        if (d.ghostsEaten.length && p.obs.score - s0 < 200) { ok = false; bad = `step ${d.k}`; }
        if (d.tags.includes("life_lost") !== (d.lifeLost > 0)) { ok = false; bad = `tags at ${d.k}`; }
    }
    check(`${name}: each reconstructed ghost-eaten step raised the score by >= 200`, ok, bad);
    check(`${name}: pellet-less stretches are reported once per stretch`, A.events.filter((e) => e.type === "no_pellet").every((e, i, all) => i === 0 || e.k - all[i - 1].k >= NO_PELLET_STEPS));
    const again = analyzeReplay(game2, r);
    check(`${name}: analysis is deterministic (same result on another engine instance)`, JSON.stringify(A.decisions) === JSON.stringify(again.decisions) && JSON.stringify(A.events) === JSON.stringify(again.events));
}

const base = replays.find(([n]) => /seed3_600000/.test(n)) ?? replays[0];
if (!base) { console.log("no replay to check: none are bundled (replays/index.json is empty). Pass replay files, for example the test replays " +
    "written by python -c \"from skillforge.check import write_web_fixtures; write_web_fixtures('<dir>')\" (pacman_gym/run_web_checks.py does this)."); process.exit(1); }
const [baseName, baseReplay] = base;

// ---- missing and corrupt telemetry ------------------------------------------------------------------------------------------
{
    const r = clone(baseReplay); r.telemetry = null;
    const A = analyzeReplay(game, r);
    check("no telemetry: decisions still listed from the recorded actions, no probabilities or values invented",
        A.decisions.length === r.actions.length && A.decisions.every((d) => d.probs === null && d.p === null && d.value === null && d.argmax === null) && !A.hasProbs);
    checkMoves("no telemetry", A, r);
    check("no telemetry: moves list no probability", feedEntries(A, "moves").every((e) => e.kind !== "move" || moveSummary(A, e, A.n).p === null));
    check("no telemetry: events still reconstructed", A.events.length > 0 && summaryAt(A, A.n).livesLost === r.outcome.deaths);
    const r2 = clone(baseReplay); delete r2.source.deterministic;
    check("source without deterministic flag: evaluation mode reported as unknown", analyzeReplay(game, r2).deterministic === null);
    const r3 = clone(baseReplay); r3.telemetry.action_probs = r3.telemetry.action_probs.slice(0, 10);
    const A3 = analyzeReplay(game, r3);
    check("truncated action_probs: ignored with a note, value series kept", !A3.hasProbs && A3.hasValue && A3.notes.some((x) => /action_probs/.test(x)), A3.notes.join("; "));
    const r4 = clone(baseReplay); r4.telemetry.action_probs[5] = [0.2, 0.2];
    check("one malformed probability row: whole series ignored, not partly shown", !analyzeReplay(game, r4).hasProbs);
    const r5 = clone(baseReplay); r5.telemetry.hybrid = { n_primitive: 5, skills: [{ index: 5, skill_id: "x", version: 1 }] };
    const A5 = analyzeReplay(game, r5);
    check("hybrid block without decisions: not treated as hybrid", !A5.isHybrid && A5.notes.length > 0);
    const r6 = clone(baseReplay); r6.telemetry.action_mask = r6.telemetry.action_probs.map(() => 99999);
    check("mask with impossible bits: ignored with a note", !analyzeReplay(game, r6).hasMask);
}

// ---- recorded masks ---------------------------------------------------------------------------------------------------------
{
    const r = clone(baseReplay), P = r.telemetry.action_probs;
    // available: every action with probability > 0, and on every third step one more action is withheld (the least likely one that
    // was not chosen), so the replay has masked steps whatever policy recorded it; the chosen action is always available
    r.telemetry.action_mask = P.map((row, i) => {
        let m = row.reduce((acc, p, a) => acc | ((p > 0 || a === r.actions[i]) ? 1 << a : 0), 0);
        if (i % 3 === 0) { const off = row.map((p, a) => [p, a]).filter(([, a]) => a !== r.actions[i]).sort((x, y) => x[0] - y[0])[0]; if (off) m &= ~(1 << off[1]); }
        return m;
    });
    const A = analyzeReplay(game, r);
    const withMask = A.decisions.filter((d) => d.maskAffected);
    check("recorded mask: unavailable actions are listed per decision and never include the chosen one",
        A.hasMask && withMask.length > 0 && A.decisions.every((d) => d.available[d.selected]) && withMask.every((d) => d.masked.length > 0));
}

// ---- synthetic hybrid replay (test fixture) ---------------------------------------------------------------------------------
function hybridFixture(stepsPerSelection = 1) {
    const r = clone(baseReplay), P = r.telemetry.action_probs, n = r.actions.length;
    const skills = [{ index: 5, skill_id: "fixture_alpha", version: 1, name: "Fixture Alpha", sha256: "0" }, { index: 6, skill_id: "fixture_beta", version: 2, name: null, sha256: "1" }];
    const decisions = r.actions.map((a, i) => (a > 0 && i % 7 < 4 ? 5 + (Math.floor(i / 7) % 2) : a));
    r.telemetry.decisions = decisions;
    r.telemetry.action_probs = P.map((row, i) => [...row.map((p) => +(p * 0.8).toFixed(4)), decisions[i] === 5 ? 0.15 : 0.05, decisions[i] === 6 ? 0.15 : 0.05]);
    r.telemetry.action_mask = P.map((row, i) => row.reduce((m, p, a) => m | ((p > 0 || a === r.actions[i]) ? 1 << a : 0), 0b1100000));
    r.telemetry.hybrid = { n_primitive: 5, steps_per_selection: stepsPerSelection, manifest_hash: "fixture", action_map: ["noop", "up", "down", "left", "right", "fixture_alpha@v1", "fixture_beta@v2"], skills };
    r.source.synthetic_test_fixture = true;
    return { r, decisions, n };
}
{
    const { r, decisions, n } = hybridFixture();
    const A = analyzeReplay(game, r), skillCount = decisions.filter((d) => d >= 5).length;
    checkMoves("hybrid fixture", A, r, false);
    const skillMoves = feedEntries(A, "moves").filter((e) => e.kind === "move" && e.type === "skill");
    check("hybrid fixture: skill selections are their own moves, with the skill name and the primitive actions they ran",
        skillMoves.length > 0 && skillMoves.every((m) => { const s = moveSummary(A, m, A.n); return s.skill && s.skill.label && s.executed.reduce((x, e) => x + e.count, 0) === s.chosen; }));
    check("hybrid fixture: recognised as hybrid with both skills", A.isHybrid && A.size === 7 && A.hybrid.skills.length === 2, A.notes.join("; "));
    check("hybrid fixture: policy decision and executed primitive action kept apart",
        A.decisions.every((d, i) => d.selected === decisions[i] && d.executed === r.actions[i] && d.type === (decisions[i] >= 5 ? "skill" : "primitive")));
    check("hybrid fixture: registered skill name shown, id@version when no name recorded",
        A.decisions.find((d) => d.selected === 5).skill.label === "Fixture Alpha" && A.decisions.find((d) => d.selected === 6).skill.label === "fixture_beta@v2");
    check("hybrid fixture: skill selection probability is the recorded one", A.decisions.every((d, i) => d.p === r.telemetry.action_probs[i][decisions[i]]));
    const s = summaryAt(A, n);
    check("hybrid fixture: summary counts", s.decisions === n && s.skill === skillCount && s.primitive === n - skillCount && s.hybrid, JSON.stringify(s));
    check("hybrid fixture: % of decisions and % of environment steps both reported", Math.abs(s.skillDecisionPct - 100 * skillCount / n) < 1e-9 && Math.abs(s.skillStepPct - 100 * skillCount / n) < 1e-9);
    const half = Math.floor(n / 2), sh = summaryAt(A, half);
    check("hybrid fixture: summary of a partial replay counts only elapsed decisions", sh.skill === decisions.slice(0, half).filter((d) => d >= 5).length && sh.decisions === half);
    const sk = feedEntries(A, "skills"), sel = sk.filter((e) => e.subtype === "selected"), ends = sk.filter((e) => e.subtype === "streak_end");
    check("hybrid fixture: one skills entry per selection", sel.length === skillCount);
    check("hybrid fixture: streaks cover every selection exactly once", sum(ends.map((e) => e.length)) === skillCount);
    check("hybrid fixture: streak lengths match the recorded runs", (() => {
        const runs = []; let cur = 0;
        decisions.forEach((d, i) => { if (d >= 5 && i > 0 && decisions[i - 1] === d) cur++; else { if (cur) runs.push(cur); cur = d >= 5 ? 1 : 0; } });
        if (cur) runs.push(cur);
        return JSON.stringify(runs) === JSON.stringify(ends.map((e) => e.length));
    })());
    check("hybrid fixture: re-selection flagged from the second consecutive selection", sel.every((e) => (e.runLength === 1) === e.newStreak && e.reselected === (e.runLength > 1)));
    check("hybrid fixture: a streak ends at the first later decision that is not that skill (reconstructed)", ends.every((e) => e.source === "reconstructed" && (e.next === null ? e.k === n : A.decisions[e.k - 1].selected !== e.skill.index)));
    check("hybrid fixture: streak lists the executed primitive actions", ends.every((e) => sum(e.actions.map((a) => a.count)) === e.length));
    const km = feedEntries(A, "moments").filter((e) => e.type === "skill_streak");
    check("hybrid fixture: only streaks of >= " + SKILL_STREAK_KEY_MIN + " selections are key moments", km.every((e) => e.length >= SKILL_STREAK_KEY_MIN) && km.length === ends.filter((e) => e.length >= SKILL_STREAK_KEY_MIN).length);
    for (const m of ["moments", "skills"]) check(`hybrid fixture: ${m} feed ordered, nothing from the future`, orderOk(feedEntries(A, m)) && !noFuture(A, m), noFuture(A, m));
    const r2 = hybridFixture(2).r, A2 = analyzeReplay(game, r2), s2 = summaryAt(A2, n);
    check("hybrid fixture with 2 steps per selection: step share computed from steps, decision share from decisions",
        Math.abs(s2.skillDecisionPct - 100 * skillCount / n) < 1e-9 && Math.abs(s2.skillStepPct - 100 * (2 * skillCount) / (2 * n)) < 1e-9);
    const r3 = hybridFixture().r; r3.telemetry.decisions[3] = 99;
    check("hybrid fixture with an invalid decision index: hybrid data ignored with a note", !analyzeReplay(game, r3).isHybrid);
}

// ---- synthetic MULTI-STEP hybrid replay (test fixture): consecutive selections of a skill split into executions by option_step -----------
{
    const { r, decisions, n } = hybridFixture();
    r.telemetry.hybrid.steps_per_selection = "variable";
    r.telemetry.hybrid.max_option_steps = 3;
    // executions of at most 3 steps: inside a run of the same skill, every third step is a new policy decision (option_step 0)
    const optionStep = [], optionEnd = [];
    let j = 0;
    decisions.forEach((d, i) => {
        j = d >= 5 && i > 0 && decisions[i - 1] === d && j < 2 ? j + 1 : 0;
        optionStep.push(d >= 5 ? j : 0);
    });
    optionStep.forEach((s, i) => {
        const lastOfExecution = decisions[i] >= 5 && (i === n - 1 || decisions[i + 1] !== decisions[i] || optionStep[i + 1] === 0);
        optionEnd.push(lastOfExecution ? (s === 2 ? "max_steps" : "capability_none") : "");
    });
    r.telemetry.option_step = optionStep;
    r.telemetry.option_end = optionEnd;
    const A = analyzeReplay(game, r);
    const sk = feedEntries(A, "skills"), sel = sk.filter((e) => e.subtype === "selected"), ends = sk.filter((e) => e.subtype === "streak_end");
    const executions = optionStep.filter((s, i) => decisions[i] >= 5 && s === 0).length;
    check("multi-step fixture: recognised as hybrid; every recorded action is one primitive step", A.isHybrid && A.stepsPerSelection === 1, A.notes.join("; "));
    check("multi-step fixture: one execution entry per policy decision that started a capability", ends.length === executions, `${ends.length} vs ${executions}`);
    check("multi-step fixture: executions cover every capability step exactly once", sum(ends.map((e) => e.length)) === decisions.filter((d) => d >= 5).length);
    check("multi-step fixture: no execution is longer than the bound", ends.every((e) => e.length <= 3));
    check("multi-step fixture: continuation steps are marked and never called re-selections",
        sel.every((e) => e.continuing === (e.decision.optionStep > 0) && !e.reselected));
    check("multi-step fixture: each execution carries its recorded end", ends.every((e) => ["max steps", "capability none", "episode ended"].includes(e.reason)), ends.map((e) => e.reason).join(","));
    for (const m of ["moments", "skills"]) check(`multi-step fixture: ${m} feed ordered, nothing from the future`, orderOk(feedEntries(A, m)) && !noFuture(A, m), noFuture(A, m));
    const bad = clone(r); bad.telemetry.option_step = optionStep.slice(1);
    check("multi-step fixture: an option_step series of the wrong length is ignored with a note", analyzeReplay(game, bad).notes.some((x) => x.includes("option_step")));
}

// ---- replay timing (engine tick rate + frame_skip) and clock formatting ---------------------------------------------------
{
    check("formatClock: MM:SS under one hour", formatClock(0) === "00:00" && formatClock(65.9) === "01:05" && formatClock(752.13) === "12:32");
    check("formatClock: HH:MM:SS at/over one hour and forceHours", formatClock(3600) === "01:00:00" && formatClock(3661) === "01:01:01" && formatClock(65, true) === "00:01:05");
    const t4 = replayTiming({ engine: { frame_skip: 4 } });
    const t8 = replayTiming({ engine: { frame_skip: 8 } });
    const t30 = replayTiming({ engine: { frame_skip: 3, ticks_per_second: 30 } });
    check("replayTiming: derives stepsPerSecond and stepMs from frame_skip and ticks_per_second",
        t4.stepsPerSecond === 15 && t8.stepsPerSecond === 7.5 && Math.abs(t8.stepMs - 1000 / 7.5) < 1e-9 && t30.stepsPerSecond === 10);
    const A = analyzeReplay(game, baseReplay);
    check("elapsedSecondsAt: starts at 0, increases monotonically, matches total at end",
        elapsedSecondsAt(baseReplay, A, 0) === 0 &&
        elapsedSecondsAt(baseReplay, A, Math.floor(A.n / 2)) > 0 &&
        elapsedSecondsAt(baseReplay, A, A.n) === totalDurationSeconds(baseReplay, A) &&
        A.stepTicks.length === A.n + 1);
    const noAnalysis = { engine: { frame_skip: 8 }, actions: new Array(150).fill(0), noop_start: 0 };
    check("elapsedSecondsAt: fallback without analysis uses frame_skip metadata",
        Math.abs(elapsedSecondsAt(noAnalysis, null, 75) - 10) < 1e-9 && Math.abs(totalDurationSeconds(noAnalysis, null) - 20) < 1e-9);
}

// ---- training lineage extraction (verified, scratch, incomplete/unknown, legacy) ------------------------------------------
{
    const fin = replayLineage({
        source: { timesteps: 200704, training: { timesteps: 200704, inherited_ppo_steps: 800704, cumulative_ppo_steps: 1001408, lineage_status: "complete" } },
        experiment: { lineage: { status: "complete", current_ppo_steps: 200704, inherited_ppo_steps: 800704, cumulative_ppo_steps: 1001408,
            behaviour_cloning: { stages: 2, total_samples: 82876 } } },
    });
    check("replayLineage: verified fine-tune distinguishes cumulative PPO from current run",
        fin.verified && fin.hasInherited && fin.cumulative === 1001408 && fin.current === 200704 && fin.inherited === 800704 && fin.bcSamples === 82876);
    const scratch = replayLineage({
        source: { timesteps: 100352, training: { timesteps: 100352, inherited_ppo_steps: 0, cumulative_ppo_steps: 100352, lineage_status: "complete" } },
    });
    check("replayLineage: verified from-scratch run reports cumulative equal to current",
        scratch.verified && !scratch.hasInherited && scratch.cumulative === 100352 && scratch.current === 100352);
    const partial = replayLineage({
        source: { timesteps: 200704, training: { timesteps: 200704, inherited_ppo_steps: null, cumulative_ppo_steps: null, lineage_status: "partial" } },
        experiment: { lineage: { status: "partial", current_ppo_steps: 200704, inherited_ppo_steps: null, cumulative_ppo_steps: null, unknown_reasons: ["missing parent"] } },
    });
    check("replayLineage: incomplete lineage is marked unverified without guessing cumulative",
        !partial.verified && partial.incomplete && partial.cumulative === null && partial.current === 200704 && partial.reasons[0] === "missing parent");
    const legacy = replayLineage({ source: { timesteps: 1001472, training: { timesteps: 1001472 } } });
    check("replayLineage: older recording without lineage keeps current steps and does not invent cumulative",
        !legacy.verified && !legacy.incomplete && legacy.cumulative === null && legacy.status === null && legacy.current === 1001472);
    check("replayEngineMode: distinguishes legacy default from strict collision mode",
        replayEngineMode({ engine: { frame_skip: 4 } }) === "legacy" &&
        replayEngineMode({ engine: { frame_skip: 4, collision_mode: "strict" } }) === "strict" &&
        replayEngineMode({ experiment: { config: { env: { collision_mode: "strict" } } } }) === "strict");
}

console.log(`${failed ? "FAIL" : "PASS"}: ${passed} checks passed, ${failed} failed (${baseName} used for fixtures)`);
process.exitCode = failed ? 1 : 0;
