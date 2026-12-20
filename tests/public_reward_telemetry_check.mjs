import assert from "node:assert/strict";
import { loadPacman } from "../pacman_gym/web/pacman_wasm.js";
import { catalogueRecordings } from "../pacman_gym/web/public/replay_catalogue.mjs";
import { createRewardStore, activeComponentsFromWeights, extractRewardConfig, rewardStateAt } from "../pacman_gym/web/rewards_card.mjs";

const base = process.argv[2];
const nativeFetch = globalThis.fetch;
let lookups = 0;
globalThis.fetch = async (path, opts) => {
    if (path.startsWith("/api/replay/rewards?")) lookups++;
    return nativeFetch(new URL(path, base), opts);
};
const catalogue = await (await fetch("/api/library")).json();
const refOwners = catalogue.entries.filter(e => e.source === "reference");
assert.equal(refOwners.length, 7);
assert.ok(refOwners.every(e => Array.isArray(e.replays) && e.replays.length > 0), "every reference run should have a published recording");
const records = catalogueRecordings(catalogue.entries);
const engine = await loadPacman(await (await fetch("/pacman_core_strict.wasm")).arrayBuffer());
const store = createRewardStore({ hasLab: false, hasPublishedRewards: true });
let malformed;
let shapedCount = 0;
let coreOnlyCount = 0;
for (const row of records) {
    const r = await (await fetch(row.fetch_url)).json();
    const beforeLookups = lookups;
    await store.load(r, { engine, url: row.fetch_url });
    const state = store.getState();
    assert.equal(state.status, "ready", `${row.recording_id}: ${state.reason}`);
    const timeline = state.timeline;
    assert.equal(timeline.n, r.actions.length);
    const active = activeComponentsFromWeights(extractRewardConfig(r).weights);
    assert.deepEqual(new Set(timeline.components), new Set(active));
    const isCoreOnly = active.every(c => ["score", "pellet", "level_clear", "step", "life_loss"].includes(c));
    if (isCoreOnly) {
        coreOnlyCount++;
        assert.equal(lookups, beforeLookups, `${row.recording_id}: core-only recording should reconstruct in browser`);
    } else {
        shapedCount++;
        assert.equal(lookups, beforeLookups + 1, `${row.recording_id}: shaped recording should load published sidecar`);
    }
    const end = rewardStateAt(timeline, timeline.n);
    assert.ok(Number.isFinite(end.total));
    assert.equal(rewardStateAt(timeline, 0).total, 0);
    assert.equal(rewardStateAt(timeline, timeline.n).total, end.total);
    malformed = { ...r, telemetry: { rewards: { weights: timeline.weights, components: timeline.components,
        step_total: Array.from(timeline.stepTotal), step_components: Object.fromEntries(timeline.components.map(c => [c, Array.from(timeline.stepComp[c])])) } } };
    console.log(row.recording_id, timeline.components.length, end.total);
}
assert.equal(records.length, refOwners.reduce((n, e) => n + e.replays.length, 0));
assert.ok(shapedCount > 0 && coreOnlyCount > 0, "curated inventory should exercise both shaped sidecars and core-only browser reconstruction");
assert.equal(lookups, shapedCount);
const publishedLookups = lookups;
malformed.telemetry.rewards.step_total[0] += 100;
await store.load(malformed, { engine });
assert.equal(store.getState().status, "unavailable");
assert.match(store.getState().reason, /component sums/);
const shaped = records.find(row => row.training?.objective === "profile_combined");
const shapedReplay = await (await fetch(shaped.fetch_url)).json();
const originalFetch = globalThis.fetch;
globalThis.fetch = async path => {
    const payload = await (await originalFetch(path)).json();
    return { ok: true, json: async () => ({ ...payload, recording_id: "/api/library/replay/reference:wrong/recording.json" }) };
};
const wrongOwner = createRewardStore({ hasPublishedRewards: true });
await wrongOwner.load(shapedReplay, { engine, url: shaped.fetch_url });
assert.equal(wrongOwner.getState().status, "unavailable");
assert.match(wrongOwner.getState().reason, /different recording/);
globalThis.fetch = originalFetch;
console.log(`${records.length} recordings, ${publishedLookups} published reconstructions`);
