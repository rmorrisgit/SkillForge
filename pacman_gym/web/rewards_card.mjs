// Reward telemetry, reconstruction, and grouped reward event feed for the SkillForge replay viewer.
// Used by the Activity panel's Rewards tab (shared by the public homepage and SkillForge Lab).
//
// Pure data helpers (`buildRewardTimeline`, `reconstructCoreRewards`, `rewardStateAt`,
// `buildRewardEvents`, `rewardEventSummary`, `formatRewardValue`) have no DOM dependencies so
// they can be unit-tested directly in Node.

import { createPlayer, PELLETS_PER_LEVEL } from "./replay.mjs";

export const CORE_REWARD_TERMS = ["score", "pellet", "level_clear", "step", "life_loss"];
const CORE_TERM_SET = new Set(CORE_REWARD_TERMS);

export const ALL_REWARD_TERMS = [
    "score", "pellet", "level_clear", "step", "life_loss",
    "ghost", "fruit", "power_pellet", "pellet_progress",
    "stagnation", "reversal", "repetition", "region_clear", "pill_timing",
    "danger_margin", "escape_routes", "isolation", "exploration",
];

export function cleanFloat(x) {
    const v = Math.round(Number(x) * 1e6) / 1e6;
    return Object.is(v, -0) || Math.abs(v) < 1e-12 ? 0 : v;
}

export function extractRewardConfig(replay) {
    const src = replay?.source ?? {};
    const trn = src?.training ?? {};
    const expReward = replay?.experiment?.config?.reward ?? {};
    const weights = (trn.reward_weights && typeof trn.reward_weights === "object")
        ? trn.reward_weights
        : (expReward.weights && typeof expReward.weights === "object" ? expReward.weights : null);
    const objective = trn.objective || src.objective || expReward.objective || null;
    return { objective, weights, gamma: trn.gamma ?? replay?.experiment?.config?.ppo?.gamma ?? null };
}

export function activeComponentsFromWeights(weights) {
    if (!weights || typeof weights !== "object") return [];
    const seen = new Set();
    const out = [];
    for (const term of ALL_REWARD_TERMS) {
        const w = Number(weights[term]);
        if (Number.isFinite(w) && w !== 0) {
            out.push(term);
            seen.add(term);
        }
    }
    for (const [k, raw] of Object.entries(weights)) {
        if (seen.has(k)) continue;
        const w = Number(raw);
        if (Number.isFinite(w) && w !== 0) out.push(k);
    }
    return out;
}

export function isCoreOnlyWeights(weights) {
    const active = activeComponentsFromWeights(weights);
    return active.length > 0 && active.every((c) => CORE_TERM_SET.has(c));
}

// The reward-terms version the recorded model trained with (meta.json reward_configuration.terms_version, embedded in the
// replay's experiment record), or null. Mirrors skillforge.replay.recorded_terms_version.
export function recordedTermsVersion(replay) {
    const find = (node, depth = 0) => {
        if (depth > 6 || !node || typeof node !== "object") return null;
        if (!Array.isArray(node) && typeof node.terms_version === "string" && node.terms_version) return node.terms_version;
        for (const v of Array.isArray(node) ? node : Object.values(node)) {
            const got = find(v, depth + 1);
            if (got) return got;
        }
        return null;
    };
    return find(replay?.experiment) || find(replay?.source?.training) || null;
}

// Reconstruct exact raw per-step rewards in the browser for replays whose active terms are all CORE_REWARD_TERMS.
// Mirrors skillforge.envs.RewardObjective.step() identically.
export function reconstructCoreRewards(engine, replay) {
    const { objective, weights } = extractRewardConfig(replay);
    if (!isCoreOnlyWeights(weights)) return null;
    const active = activeComponentsFromWeights(weights);
    const n = Array.isArray(replay?.actions) ? replay.actions.length : 0;
    const p = createPlayer(engine, replay).reset();
    let lastScore = p.obs.score;
    let lastDots = p.obs.dotsEaten;
    let lastLevel = p.obs.level;
    let lastLives = p.obs.lives;

    const stepTotal = new Array(n);
    const stepComponents = {};
    for (const c of active) stepComponents[c] = new Array(n);

    for (let i = 0; i < n; i++) {
        p.step();
        const o = p.obs;
        const levels = o.level - lastLevel;
        const terms = {
            score: o.score - lastScore,
            pellet: o.dotsEaten - lastDots + PELLETS_PER_LEVEL * levels,
            level_clear: levels,
            step: 1,
            life_loss: Math.max(lastLives - o.lives, 0),
        };
        lastScore = o.score;
        lastDots = o.dotsEaten;
        lastLevel = o.level;
        lastLives = o.lives;

        let total = 0;
        for (const c of active) {
            const contrib = cleanFloat(Number(weights[c]) * terms[c]);
            stepComponents[c][i] = contrib;
            total += contrib;
        }
        stepTotal[i] = cleanFloat(total);
    }

    const activeWeights = {};
    for (const c of active) activeWeights[c] = Number(weights[c]);
    return {
        objective,
        scale: "raw",
        weights: activeWeights,
        components: active,
        step_total: stepTotal,
        step_components: stepComponents,
    };
}

// Precompute prefix sums so querying any step k (0..n) is O(1) and always exact when seeking backward or restarting.
export function buildRewardTimeline(rewardsObj, source = "recorded") {
    if (!rewardsObj || !Array.isArray(rewardsObj.step_total)) return null;
    const n = rewardsObj.step_total.length;
    if (rewardProblems(rewardsObj, n)) return null;
    const components = rewardsObj.components;
    const weights = rewardsObj.weights && typeof rewardsObj.weights === "object" ? rewardsObj.weights : {};

    const stepTotal = new Float64Array(n);
    const cumTotal = new Float64Array(n + 1);
    const stepComp = {};
    const cumComp = {};
    for (const c of components) {
        stepComp[c] = new Float64Array(n);
        cumComp[c] = new Float64Array(n + 1);
    }

    for (let i = 0; i < n; i++) {
        let sum = 0;
        for (const c of components) {
            const v = cleanFloat(rewardsObj.step_components[c][i] ?? 0);
            stepComp[c][i] = v;
            cumComp[c][i + 1] = cleanFloat(cumComp[c][i] + v);
            sum += v;
        }
        const tot = cleanFloat(sum);
        stepTotal[i] = tot;
        cumTotal[i + 1] = cleanFloat(cumTotal[i] + tot);
    }

    return {
        n,
        source,
        objective: rewardsObj.objective || null,
        scale: rewardsObj.scale || "raw",
        termsVersion: typeof rewardsObj.terms_version === "string" ? rewardsObj.terms_version : null,
        weights,
        components,
        stepTotal,
        cumTotal,
        stepComp,
        cumComp,
    };
}

function rewardProblems(telemetry, n, expectedWeights = null, objective = null, gamma = null) {
    if (!telemetry || !telemetry.weights || typeof telemetry.weights !== "object") return "missing reward weights";
    const weights = telemetry.weights;
    const validWeights = (w) => Object.entries(w).every(([k, v]) => ALL_REWARD_TERMS.includes(k) && Number.isFinite(v));
    if (!validWeights(weights) || (expectedWeights && !validWeights(expectedWeights))) return "invalid reward weights";
    const active = activeComponentsFromWeights(weights);
    if (expectedWeights && (active.length !== activeComponentsFromWeights(expectedWeights).length || active.some(c => weights[c] !== expectedWeights[c]))) return "reward weights differ from the recording";
    if (telemetry.objective != null && objective != null && telemetry.objective !== objective) return "reward objective differs from the recording";
    if (telemetry.gamma != null && (!Number.isFinite(telemetry.gamma) || (gamma != null && telemetry.gamma !== gamma))) return "reward gamma differs from the recording";
    if (telemetry.scale != null && telemetry.scale !== "raw") return "reward telemetry must use raw environment rewards";
    if (telemetry.provenance != null && (!["captured", "reconstructed"].includes(telemetry.provenance) || typeof telemetry.terms_version !== "string" || !telemetry.terms_version || !Number.isFinite(telemetry.gamma))) return "invalid reward implementation version, gamma or provenance";
    const components = telemetry.components;
    const series = telemetry.step_components;
    if (!Array.isArray(components) || components.length !== active.length || new Set(components).size !== active.length || active.some(c => !components.includes(c))) return "incomplete reward components";
    if (!series || Object.keys(series).length !== active.length) return "incomplete reward component series";
    const valid = (v) => Array.isArray(v) && v.length === n && v.every(Number.isFinite);
    if (!valid(telemetry.step_total) || active.some(c => !valid(series[c]))) return "invalid step count or non-finite reward value";
    for (let i = 0; i < n; i++) {
        if (Math.abs(active.reduce((s, c) => s + series[c][i], 0) - telemetry.step_total[i]) > 0.000002) return "reward component sums differ from step totals";
    }
    return null;
}

// Query reward values at playback position k (0 = initial state before action 0; k >= 1 = after action k-1).
export function rewardStateAt(timeline, k) {
    if (!timeline) return null;
    const pos = Math.max(0, Math.min(timeline.n, Math.floor(k || 0)));
    const idx = pos - 1;
    const step = idx >= 0 ? timeline.stepTotal[idx] : 0;
    const total = timeline.cumTotal[pos];
    const rows = timeline.components.map((name) => ({
        name,
        weight: timeline.weights[name],
        step: idx >= 0 ? timeline.stepComp[name][idx] : 0,
        total: timeline.cumComp[name][pos],
    }));
    return { k: pos, step, total, rows };
}

// Build chronological, grouped reward events for the Activity feed:
// - Omits all zero-value component contributions.
// - Groups consecutive non-zero steps of the same component and sign into a single run
//   (so repetitive per-step terms like `step`, `stagnation`, or shaping streaks never flood the log).
// - Sorted by (startStep, componentIndex) so `entry.k` is non-decreasing for binary-search visibility.
export function buildRewardEvents(timeline) {
    if (!timeline || timeline.n <= 0) return [];
    const events = [];
    const compIndex = new Map();
    timeline.components.forEach((c, idx) => compIndex.set(c, idx));

    for (const comp of timeline.components) {
        const series = timeline.stepComp[comp];
        let run = null;
        for (let i = 0; i < timeline.n; i++) {
            const v = series[i];
            if (v === 0) {
                if (run) { events.push(run); run = null; }
                continue;
            }
            const sign = v > 0 ? 1 : -1;
            const step = i + 1;
            if (run && run.sign === sign && run.endStep === step - 1) {
                run.endStep = step;
                run.count += 1;
                run.total = cleanFloat(run.total + v);
            } else {
                if (run) events.push(run);
                run = {
                    kind: "reward",
                    k: step,
                    startStep: step,
                    endStep: step,
                    component: comp,
                    sign,
                    count: 1,
                    total: v,
                };
            }
        }
        if (run) events.push(run);
    }

    events.sort((a, b) => (a.startStep - b.startStep) || ((compIndex.get(a.component) ?? 0) - (compIndex.get(b.component) ?? 0)));
    return events;
}

// Live summary of a grouped reward event as of playback position k (clamps in-progress streaks to k).
export function rewardEventSummary(timeline, entry, k) {
    const pos = Math.max(entry.startStep, Math.min(entry.endStep, Math.floor(k || entry.startStep)));
    const count = pos - entry.startStep + 1;
    const cum = timeline?.cumComp?.[entry.component];
    const total = cum
        ? cleanFloat(cum[pos] - cum[entry.startStep - 1])
        : entry.total;
    return {
        startStep: entry.startStep,
        endStep: pos,
        count,
        total,
        sign: entry.sign,
        component: entry.component,
    };
}

export function formatComponentName(name) {
    return String(name || "").replace(/_/g, " ");
}

export function formatRewardValue(value) {
    const v = cleanFloat(value);
    if (v === 0) return "0.00";
    const abs = Math.abs(v);
    const decimals = abs >= 1000 ? 1 : abs >= 100 ? 2 : abs < 0.01 ? 3 : 2;
    const fixed = abs.toFixed(decimals);
    return (v > 0 ? "+" : "-") + fixed;
}

export function valueTone(value) {
    const v = cleanFloat(value);
    return v > 0 ? "pos" : v < 0 ? "neg" : "zero";
}

// Non-DOM reward loader/cache shared by the Activity panel's Rewards tab.
export function createRewardStore({ hasLab = false, hasPublishedRewards = false, onChange = null } = {}) {
    const cache = new Map();
    let activeToken = 0;
    let state = { status: "idle", objective: null, reason: "", timeline: null, events: [] };

    function setState(next) {
        state = next;
        onChange?.(state);
    }

    async function load(replay, { engine = null, file = null, url = null } = {}) {
        const token = ++activeToken;
        if (!replay) {
            setState({ status: "idle", objective: null, reason: "", timeline: null, events: [] });
            return;
        }

        const { objective, weights, gamma } = extractRewardConfig(replay);
        const n = Array.isArray(replay.actions) ? replay.actions.length : 0;

        // 1. Prefer recorded per-step reward telemetry when present in the replay file.
        const rec = replay.telemetry?.rewards;
        if (rec != null) {
            const problem = rewardProblems(rec, n, weights, objective, gamma);
            if (problem) {
                setState({ status: "unavailable", objective, reason: `Invalid reward telemetry: ${problem}.`, timeline: null, events: [] });
                return;
            }
            const captured = rec.provenance === "captured";
            const tl = buildRewardTimeline({ ...rec, objective: rec.objective || objective }, captured ? "recorded" : rec.provenance === "reconstructed" ? "reconstructed" : "saved");
            if (tl) {
                setState({ status: "ready", objective: tl.objective || objective, reason: "", timeline: tl, events: buildRewardEvents(tl),
                           exact: captured || rec.provenance === "reconstructed", note: captured ? "Captured during gameplay." : rec.provenance === "reconstructed" ? "Reconstructed after gameplay with the evaluation reward implementation." : "Saved reward telemetry; capture method is unspecified." });
                return;
            }
        }

        // 2. No reward weights -> honest unavailable state (never fabricate).
        if (!weights || activeComponentsFromWeights(weights).length === 0) {
            setState({
                status: "unavailable",
                objective,
                reason: "Per-step reward telemetry is not recorded in this replay and no reward weights were saved.",
                timeline: null,
                events: [],
            });
            return;
        }

        // 3. Core-only objectives reconstructed deterministically in WASM: exact when the recording names no reward-terms version or
        //    names "core" (the unversioned core terms); a recording that names another version goes to the server's version check.
        const coreOnly = isCoreOnlyWeights(weights);
        const recordedVersion = recordedTermsVersion(replay);
        let localProblem = null;
        if (coreOnly && engine && (!recordedVersion || recordedVersion === "core")) {
            try {
                const core = reconstructCoreRewards(engine, replay);
                const tl = buildRewardTimeline(core, "reconstructed");
                if (token === activeToken && tl) {
                    setState({ status: "ready", objective: tl.objective || objective, reason: "", timeline: tl, events: buildRewardEvents(tl),
                               exact: true, note: "Reconstructed using the recording’s saved reward weights and the current core reward formulas." });
                    return;
                }
            } catch { localProblem = "the in-browser reconstruction failed"; }
        } else if (coreOnly && !engine) {
            localProblem = "the game engine did not load in this browser";
        }

        // 4. Shaped-reward historical replays via Lab server (cached in memory).
        const address = file ? `file:${file}` : url ? `url:${url}` : null;
        const cacheKey = address && JSON.stringify([address, replay.noop_start, replay.actions, replay.engine, weights, gamma, objective, recordedVersion]);
        if (cacheKey && cache.has(cacheKey)) {
            const hit = cache.get(cacheKey);
            if (token !== activeToken) return;
            setState(hit);
            return;
        }

        if ((hasLab || hasPublishedRewards) && cacheKey) {
            setState({ status: "loading", objective, reason: "Loading reward telemetry…", timeline: null, events: [] });
            try {
                const qs = file ? `file=${encodeURIComponent(file)}` : `url=${encodeURIComponent(url)}`;
                const resp = await fetch(`/api/replay/rewards?${qs}`);
                if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
                const payload = await resp.json();
                if (token !== activeToken) return;
                if (payload.available && payload.rewards) {
                    if (payload.recording_id && payload.recording_id !== url) {
                        setState({ status: "unavailable", objective, reason: "Reward reconstruction belongs to a different recording.", timeline: null, events: [] });
                        return;
                    }
                    const problem = rewardProblems(payload.rewards, n, weights, objective, gamma);
                    if (problem) {
                        setState({ status: "unavailable", objective, reason: `Invalid reward telemetry: ${problem}.`, timeline: null, events: [] });
                        return;
                    }
                    const tl = buildRewardTimeline(
                        { ...payload.rewards, objective: payload.rewards.objective || objective },
                        payload.source || "reconstructed",
                    );
                    // exact only when the server's reward-version check says so (skillforge.replay.reward_version_check)
                    const next = { status: "ready", objective: tl.objective || objective, reason: "", timeline: tl, events: buildRewardEvents(tl),
                                   exact: payload.exact === true, note: payload.note || "" };
                    cache.set(cacheKey, next);
                    setState(next);
                } else {
                    const next = {
                        status: "unavailable",
                        objective,
                        reason: payload.reason || "This historical recording lacks sufficient telemetry to reconstruct rewards.",
                        timeline: null,
                        events: [],
                    };
                    cache.set(cacheKey, next);
                    setState(next);
                }
                return;
            } catch (err) {
                if (token !== activeToken) return;
                localProblem = `the SkillForge server could not reconstruct them (${err?.message || "request failed"})`;   // not cached: retried next time
            }
        }

        // 5. Unavailable, saying why (never a reason that does not apply to this replay)
        let reason;
        if (localProblem) {
            reason = `Per-step rewards are not recorded in this replay, and ${localProblem}.`;
        } else if (coreOnly && recordedVersion && recordedVersion !== "core") {
            reason = `This recording names reward terms version ${recordedVersion}, which cannot be checked without the SkillForge server.`;
        } else if (hasLab && !cacheKey) {
            reason = "This replay was not opened from a file the SkillForge server can read, so its shaped reward terms cannot be reconstructed.";
        } else {
            reason = "This historical recording uses shaped reward terms and has no saved per-step reward telemetry. Open via the SkillForge server to reconstruct reward events where compatible.";
        }
        setState({ status: "unavailable", objective, reason, timeline: null, events: [] });
    }

    function clear() {
        activeToken++;
        setState({ status: "idle", objective: null, reason: "", timeline: null, events: [] });
    }

    return { load, clear, getState: () => state };
}
