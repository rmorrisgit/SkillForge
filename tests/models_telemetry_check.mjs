// Regression checks for selecting existing evaluation evidence and paginating long-horizon charts.
import assert from "node:assert/strict";

globalThis.document ??= { addEventListener() {} };
const { episodeEvaluations, preferredEvaluation, levelPage } = await import("../pacman_gym/web/public/evaluation_episode_selection.mjs");
const { levelsReached } = await import("../pacman_gym/web/public/level_progress_card.mjs");
const { pelletsByLevel } = await import("../pacman_gym/web/public/pellet_level_chart.mjs");
const { recordedTrainingCounts } = await import("../pacman_gym/web/public/action_usage_chart.mjs");

const short = { levels_cleared: 1, pellets_per_level: [244, 20] };
const long = { levels_cleared: 155, pellets_per_level: [...Array(155).fill(244), 198] };
const records = episodeEvaluations({ episode_history: [
  { id: "earlier", label: "100", source: "periodic", max_episode_steps: 10000, suites: { sto_fixed: [short] } },
  { id: "final", label: "final", source: "periodic", max_episode_steps: 10000, suites: { sto_fixed: [short] } },
  { id: "extended", label: "final", source: "standalone", max_episode_steps: 200000, suites: { det_fixed: [long] } },
  { id: "another", label: "final", source: "standalone", max_episode_steps: 200000, suites: { det_fixed: [short] } },
] }, null, (g) => Number.isInteger(g.levels_cleared));
assert.equal(preferredEvaluation(records, 10000, {}).record.id, "final");
assert.equal(preferredEvaluation(records, 10000, { limit: "10000", record: "earlier" }).record.id, "earlier");
const extended = preferredEvaluation(records, 10000, { limit: "200000", record: "extended", suite: "sto_fixed" });
assert.equal(extended.suite, "det_fixed");
assert.deepEqual(extended.record.suites.det_fixed, [long]);
assert.equal(extended.choices.length, 2);
const reached = levelsReached([long.levels_cleared]);
const pellets = pelletsByLevel([long.pellets_per_level]);
assert.equal(reached.length, 156);
assert.equal(pellets.length, 156);
assert.equal(levelPage(reached, 12).rows.at(-1).level, 156);
assert.equal(levelPage(pellets, 12).rows.at(-1).mean, 198 / 244);
assert.deepEqual(Array.from({ length: 13 }, (_, i) => levelPage(reached, i).rows).flat(), reached);
// Missing pellet telemetry for a level cannot shift the following recorded level to an earlier index.
assert.deepEqual(pelletsByLevel([[244, null, 20]]).map((r) => r.level), [1, 3]);
assert.deepEqual(recordedTrainingCounts({ actions: [{ name: "noop", chosen: 4 }, { name: "up", chosen: 8 }] }), { noop: 4, up: 8 });
assert.equal(recordedTrainingCounts({ actions: [{ name: "up", chosen: null }] }), null);
console.log("Models telemetry selection, long-horizon pagination and recorded counts passed.");
