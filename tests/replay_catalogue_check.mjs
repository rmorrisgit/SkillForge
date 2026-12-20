import assert from "node:assert/strict";
import { catalogueRecordings, findRecording, ownerRecordings, recordingUrl, replayWatchHref, sameCheckpoint } from "../pacman_gym/web/public/replay_catalogue.mjs";
import { formatObjectiveLabel, modelDisplayName, modelForReplay } from "../pacman_gym/web/public/model_info.mjs";
import { aggregateRow, normalizeLineage, replayTooltip, selectAggregateReplay } from "../pacman_gym/web/leaderboard.mjs";
import { replayEnding, replayVariant } from "../pacman_gym/web/activity.mjs";

const file = "same.json";
const ref = (id, extra = {}) => ({ file, fetch_url: `/api/library/replay/${id}/${file}`, suite: "sto_fixed", checkpoint: 51200, timesteps: 51200, eval_hash: "e", ...extra });
const a = { id: "reference:a", name: "a", replays: [ref("reference:a")] };
const b = { id: "reference:b", name: "b", replays: [ref("reference:b")] };
const records = catalogueRecordings([a, b]);
assert.equal(records.length, 2);
assert.equal(findRecording(records, file), null);
assert.equal(findRecording(records, a.replays[0].fetch_url).owner_id, a.id);
assert.equal(modelForReplay([a, b], { file, url: b.replays[0].fetch_url }), b.id);
assert.equal(modelForReplay([a, b], { file }), null);
assert.match(replayWatchHref(a.replays[0]), /reference%3Aa/);
assert.deepEqual(ownerRecordings(records, { id: a.id, name: a.name }, [a, b]).map(r => r.recording_id), [a.replays[0].fetch_url]);
assert.deepEqual(ownerRecordings(records, { name: b.name }, [a, b]).map(r => r.recording_id), [b.replays[0].fetch_url]);
assert.deepEqual(ownerRecordings(records, { name: "a" }, [a, { id: "local:a", name: "a", replays: [] }]), []);
assert.deepEqual(ownerRecordings(records, { id: "local:a", name: "a" }, [a, b]), []);
assert.equal(recordingUrl("/api/games/test/same.json"), "/api/games/test/same.json");
assert.equal(findRecording(records, "/api/games/a/same.json").recording_id, a.replays[0].fetch_url);
assert.equal(modelForReplay([a, b], {file, url: "/api/games/a/same.json"}), a.id);
assert.equal(recordingUrl("/api/library/replay/pkg/same.json"), "/api/library/replay/imported:pkg/same.json");
assert.equal(recordingUrl("https://example.com/same.json"), null);

const match = { suite: "sto_fixed", checkpoint: 51200, at: 51200, evalHash: "e" };
assert(sameCheckpoint(a.replays[0], match));
for (const override of [{ suite: "det_fixed" }, { checkpoint: "final" }, { at: 100000 }, { evalHash: "other" }]) {
    assert(!sameCheckpoint(a.replays[0], { ...match, ...override }));
}
assert(!sameCheckpoint({ ...a.replays[0], timesteps: null }, match));
assert(!sameCheckpoint({ ...a.replays[0], eval_hash: null }, match));

const lineage = { status: "complete", current_ppo_steps: 1000000, inherited_ppo_steps: 20000, cumulative_ppo_steps: 1020000 };
const replay = { ...a.replays[0], training: { lineage_status: "complete", inherited_ppo_steps: 20000, cumulative_ppo_steps: 71200 } };
assert.equal(normalizeLineage({ lineage }, replay).cumulative, 71200);
assert.equal(normalizeLineage({ lineage }, null, 51200).cumulative, 71200);
const embed = { ...replay, experiment: { checkpoint_timesteps: 51200, aggregate: { suite: "sto_fixed", label: "51200", timesteps: 51200, first_level_clear_ticks_mean: 6000, first_level_clear_ticks_min: 4000 } } };
assert.equal(aggregateRow({ ...a, replays: [embed] }, null, "sto_fixed").fastest, 4000);
delete embed.experiment.aggregate.first_level_clear_ticks_min;
assert.equal(aggregateRow({ ...a, replays: [embed] }, null, "sto_fixed").fastest, null);
assert(replayVariant({}).inferred);
assert.equal(replayVariant({hybrid:{selected:[5]}}).variant, "hybrid_single_step");
assert(!replayVariant({}, { variant: "standard", policy: "standard", label: "Standard PPO" }).inferred);
assert.equal(replayEnding({ outcome: { terminated: true } }), "Game over");
assert.equal(replayEnding({ outcome: { truncated: true, steps: 10000 }, engine: { max_episode_steps: 10000 } }), "Truncated at the step limit");
assert.equal(modelDisplayName({ id: "reference:a", name: "a", display_name: "Standard Combined 1Mil Ent0.01" }), "Standard Combined 1Mil Ent0.01");
assert.equal(modelDisplayName({ id: "reference:a", name: "a" }), "a");
assert.equal(formatObjectiveLabel("profile_combined"), "Combined");
assert.equal(formatObjectiveLabel("speedrun"), "Speedrun");
assert.equal(formatObjectiveLabel("safe_speedrun"), "Safe Speedrun");

// Aggregate replay selection prefers the highest-scoring matching replay without relaxing sameCheckpoint
const low = ref("reference:a", { file: "low.json", episode: 0, outcome: { score: 19530 } });
const high = ref("reference:a", { file: "high.json", episode: 10, rank: 1, of: 30, outcome: { score: 25250 } });
const wrongSuite = ref("reference:a", { file: "wrong.json", suite: "det_fixed", outcome: { score: 99999 } });
assert.equal(selectAggregateReplay([low, wrongSuite, high], match).file, "high.json");
assert.equal(selectAggregateReplay([wrongSuite], match), null);

// Watch button tooltips reflect recorded score and explicitly flag mismatch against suite best (omitting unreliable rank)
assert.equal(
    replayTooltip({ file: "ep21.json", episode: 21, rank: 1, of: 30, outcome: { score: 25840 } }, { kind: "aggregate", episodes: 30, scoreMax: 25840 }),
    "Game 22 of 30 · Rank 1 by score · Score 25,840",
);
assert.equal(
    replayTooltip({ file: "ep0.json", episode: 0, rank: 1, of: 30, outcome: { score: 19530 } }, { kind: "aggregate", episodes: 30, scoreMax: 25250 }),
    "Game 1 of 30 · Score 19,530 · Suite best 25,250",
);
assert.equal(
    replayTooltip({ file: "ep0.json", episode: 0, outcome: { score: 19530 } }, { kind: "aggregate", episodes: 30, scoreMax: 25250 }),
    "Game 1 of 30 · Score 19,530 · Suite best 25,250",
);
console.log("Replay catalogue regression checks passed");
