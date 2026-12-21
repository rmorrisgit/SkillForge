// Targeted regression checks for extended replay presentation, pipeline model ownership,
// hour-aware timestamps, and WASM verification against real extended and reference recordings.
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

import { formatClock, formatTicks } from "../pacman_gym/web/activity.mjs";
import { canonicalReplayRun, modelForReplay } from "../pacman_gym/web/public/model_info.mjs";
import { loadPacman } from "../pacman_gym/web/pacman_wasm.js";
import { verifyReplay } from "../pacman_gym/web/replay.mjs";

globalThis.document ??= { addEventListener() {} };
const {
    defaultExtendedSuite,
    extendedRowsBySuite,
    extractExtendedEvaluations,
    partialSuiteBadgeText,
    progressionPoints,
    standardBaselinePoint,
} = await import("../pacman_gym/web/public/extended_evals_section.mjs");

const ROOT = dirname(dirname(fileURLToPath(import.meta.url)));

// 1. Hour-aware timestamp formatting consistency between formatTicks and formatClock
assert.equal(formatTicks(0), "0:00.0");
assert.equal(formatTicks(60 * 65.3), "1:05.3");
assert.equal(formatTicks(60 * 65.3, true), "00:01:05.3");
assert.equal(formatTicks(60 * 3665.4), "01:01:05.4");
assert.equal(formatClock(3665.4, true), "01:01:05");
// 200,000 steps * 4 ticks/step = 800,000 ticks = 13,333.33s = 03:42:13.3
assert.equal(formatTicks(800000), "03:42:13.3");
assert.equal(formatClock(800000 / 60, true), "03:42:13");

// 2. canonicalReplayRun & modelForReplay resolve nested BC->PPO pipeline runs (never bare "ppo")
const models = [
    {
        id: "local:hybrid_bc_ppo_strict_30k_50k_s1",
        name: "hybrid_bc_ppo_strict_30k_50k_s1",
        display_name: "Hybrid Pipeline BC30K PPO50K Ent0.005",
        hashes: { training: "460594c410d190c2", evaluation: "f0c55aeb063dd7cd" },
        replays: [],
    },
    {
        id: "reference:ref_standard",
        name: "ref_standard",
        display_name: "Standard Score 1Mil",
        hashes: { training: "1111111111111111", evaluation: "2222222222222222" },
        replays: [{ file: "final__sto_fixed__spread__ep0.json", recording_id: "/api/library/replay/reference:ref_standard/final__sto_fixed__spread__ep0.json" }],
    },
];

const legacyPipelineReplay = {
    source: {
        run: "ppo",
        training_hash: "460594c410d190c2",
        eval_hash: "96b3eb7dc4ff034e",
        training: { from: "runs/hybrid_bc_ppo_strict_30k_50k_s1/ppo/config.json" },
    },
    experiment: {
        artifacts: { run: "runs/hybrid_bc_ppo_strict_30k_50k_s1/ppo" },
    },
};
assert.equal(canonicalReplayRun(legacyPipelineReplay), "hybrid_bc_ppo_strict_30k_50k_s1");
assert.equal(
    modelForReplay(models, {
        file: "ppo_final_det_fixed_0_max25000.json",
        run: legacyPipelineReplay.source.run,
        configFrom: legacyPipelineReplay.source.training.from,
        artifactsRun: legacyPipelineReplay.experiment.artifacts.run,
        trainingHash: legacyPipelineReplay.source.training_hash,
    }),
    "local:hybrid_bc_ppo_strict_30k_50k_s1",
);
// Reference recording still resolves via scoped URL
assert.equal(
    modelForReplay(models, { url: "/api/library/replay/reference:ref_standard/final__sto_fixed__spread__ep0.json" }),
    "reference:ref_standard",
);

// 3. Verify real extended recording in WASM if present locally
const extPath = join(ROOT, "pacman_gym", "web", "replays", "ppo_final_det_fixed_0_max25000.json");
if (existsSync(extPath)) {
    const extData = JSON.parse(readFileSync(extPath, "utf8"));
    assert.equal(canonicalReplayRun(extData), "hybrid_bc_ppo_strict_30k_50k_s1");
    const wasmFile = extData.engine?.collision_mode === "strict" ? "pacman_core_strict.wasm" : "pacman_core.wasm";
    const game = await loadPacman(readFileSync(join(ROOT, "pacman_gym", "web", wasmFile)));
    const ver = await verifyReplay(game, extData);
    assert.equal(ver.ok, true, `WASM verification failed: ${ver.problems.join("; ")}`);
    console.log(`WASM_EXTENDED_OK (${extData.actions.length.toLocaleString("en-US")} steps, score ${ver.outcome.score.toLocaleString("en-US")})`);
}

// 4. Public Models Extended Evaluations helper checks (full + partial suites, replay linking, hiding when absent)
const stdOnlyModel = {
    id: "local:std_only",
    max_episode_steps: 10000,
    standalone_evaluations: [
        { file: "eval_final.json", max_episode_steps: 10000, configured_max_episode_steps: 10000, extended_evaluation: false, suites: { det_fixed: { episodes: 1, score: { mean: 500, max: 500 } } } },
    ],
};
assert.equal(extractExtendedEvaluations(stdOnlyModel).length, 0);

const bcPpoModel = {
    id: "local:hybrid_bc_ppo_strict_30k_50k_s1",
    max_episode_steps: 10000,
    standalone_evaluations: [
        {
            file: "eval_final_max25000.json", label: "final", max_episode_steps: 25000, configured_max_episode_steps: 10000,
            extended_evaluation: true, partial_evaluation: false, selected_suites: ["det_fixed", "sto_fixed", "det_noop30"],
            eval_hash: "96b3eb7dc4ff034e",
            recorded_replays: { det_fixed: "pacman_gym/web/replays/ppo_final_det_fixed_0_max25000.json", sto_fixed: "pacman_gym/web/replays/ppo_final_sto_fixed_0_max25000.json" },
            suites: {
                det_fixed: { episodes: 1, score: { mean: 56950, max: 56950 }, levels_cleared: { mean: 21 }, deaths: { mean: 0 }, truncated_episodes: 1, natural_end_episodes: 0 },
                sto_fixed: { episodes: 30, score: { mean: 21643.3, max: 54730 }, levels_cleared: { mean: 6.73 }, deaths: { mean: 2.97 }, truncated_episodes: 1, natural_end_episodes: 29 },
                det_noop30: { episodes: 30, score: { mean: 58181, max: 61390 }, levels_cleared: { mean: 21.03 }, deaths: { mean: 0.6 }, truncated_episodes: 30, natural_end_episodes: 0 },
            },
        },
        {
            file: "eval_final_max50000_det_fixed.json", label: "final", max_episode_steps: 50000, configured_max_episode_steps: 10000,
            extended_evaluation: true, partial_evaluation: true, selected_suites: ["det_fixed"], eval_hash: "f723efe18cbbe155",
            recorded_replays: { det_fixed: "pacman_gym/web/replays/ppo_final_det_fixed_0_max50000.json" },
            suites: { det_fixed: { episodes: 1, score: { mean: 107270, max: 107270 }, levels_cleared: { mean: 40 }, deaths: { mean: 0 }, truncated_episodes: 1, natural_end_episodes: 0 } },
        },
        {
            file: "eval_final_max100000_det_fixed.json", label: "final", max_episode_steps: 100000, configured_max_episode_steps: 10000,
            extended_evaluation: true, partial_evaluation: true, selected_suites: ["det_fixed"], eval_hash: "eb8be45f649e8207",
            recorded_replays: { det_fixed: "pacman_gym/web/replays/ppo_final_det_fixed_0_max100000.json" },
            suites: { det_fixed: { episodes: 1, score: { mean: 207000, max: 207000 }, levels_cleared: { mean: 78 }, deaths: { mean: 0 }, truncated_episodes: 1, natural_end_episodes: 0 } },
        },
        {
            file: "eval_final_max200000_det_fixed.json", label: "final", max_episode_steps: 200000, configured_max_episode_steps: 10000,
            extended_evaluation: true, partial_evaluation: true, selected_suites: ["det_fixed"], eval_hash: "450e471cffa82b47",
            recorded_replays: { det_fixed: "pacman_gym/web/replays/ppo_final_det_fixed_0_max200000.json" },
            suites: { det_fixed: { episodes: 1, score: { mean: 406940, max: 406940 }, levels_cleared: { mean: 155 }, deaths: { mean: 0 }, truncated_episodes: 1, natural_end_episodes: 0 } },
        },
    ],
};
const catReplays = [
    { file: "ppo_final_det_fixed_0_max25000.json", fetch_url: "/replays/ppo_final_det_fixed_0_max25000.json", suite: "det_fixed", max_episode_steps: 25000, eval_hash: "96b3eb7dc4ff034e", checkpoint: "final" },
    { file: "ppo_final_det_fixed_0_max50000.json", fetch_url: "/replays/ppo_final_det_fixed_0_max50000.json", suite: "det_fixed", max_episode_steps: 50000, eval_hash: "f723efe18cbbe155", checkpoint: "final" },
    { file: "ppo_final_det_fixed_0_max100000.json", fetch_url: "/replays/ppo_final_det_fixed_0_max100000.json", suite: "det_fixed", max_episode_steps: 100000, eval_hash: "eb8be45f649e8207", checkpoint: "final" },
    { file: "ppo_final_det_fixed_0_max200000.json", fetch_url: "/replays/ppo_final_det_fixed_0_max200000.json", suite: "det_fixed", max_episode_steps: 200000, eval_hash: "450e471cffa82b47", checkpoint: "final" },
];
const extList = extractExtendedEvaluations(bcPpoModel);
assert.equal(extList.length, 4);
const bySuite = extendedRowsBySuite(extList, catReplays);
assert.equal(defaultExtendedSuite(bySuite), "det_fixed");
const detRows = bySuite.get("det_fixed");
assert.deepEqual(detRows.map((r) => r.maxEpisodeSteps), [25000, 50000, 100000, 200000]);
assert.deepEqual(detRows.map((r) => r.partial), [false, true, true, true]);
assert.equal(partialSuiteBadgeText(detRows[0], ["det_fixed", "sto_fixed", "det_noop30"]), null);
assert.equal(partialSuiteBadgeText(detRows[1], ["det_fixed", "sto_fixed", "det_noop30"]), "1 of 3 suites");
assert.equal(partialSuiteBadgeText({ partial: true, selectedSuites: ["det_fixed", "sto_fixed"], configuredSuites: ["det_fixed", "sto_fixed", "det_noop30"] }), "2 of 3 suites");
assert.ok(detRows.every((r) => r.replayHref && r.replayHref.includes("mode=replay")));
const pts = progressionPoints(detRows);
assert.deepEqual(pts.map((p) => p.scoreMean), [56950, 107270, 207000, 406940]);
const stdPt = standardBaselinePoint({
    model: bcPpoModel,
    compareRun: { summary: { final_eval: { det_fixed: { episodes: 1, score: { mean: 22150, max: 22150 }, levels_cleared: { mean: 8 }, deaths: { mean: 0 }, truncated_rate: 1.0 } } } },
    suiteName: "det_fixed",
    extendedRows: detRows,
});
assert.equal(stdPt.isStandard, true);
assert.equal(stdPt.maxEpisodeSteps, 10000);
const ptsWithStd = progressionPoints(detRows, stdPt);
assert.deepEqual(ptsWithStd.map((p) => p.maxEpisodeSteps), [10000, 25000, 50000, 100000, 200000]);
assert.equal(ptsWithStd[0].isStandard, true);
assert.ok(ptsWithStd.slice(1).every((p) => !p.isStandard));
// Standard baseline stays out of Extended Evaluations table rows
assert.deepEqual(detRows.map((r) => r.maxEpisodeSteps), [25000, 50000, 100000, 200000]);
const stoRows = bySuite.get("sto_fixed");
assert.equal(stoRows.length, 1);
assert.equal(stoRows[0].naturalEpisodes, 29);
assert.equal(stoRows[0].truncatedEpisodes, 1);

// 5. Unpublished replays must NOT produce broken Watch links when only a subset of replays is published
const publishedOnlyReplays = [
    { file: "ppo_final_det_noop30_23_max25000.json", fetch_url: "/api/library/replay/reference:hybrid_bc_ppo_strict_30k_50k_s1/ppo_final_det_noop30_23_max25000.json", suite: "det_noop30", max_episode_steps: 25000, eval_hash: "96b3eb7dc4ff034e", checkpoint: "final" },
    { file: "ppo_final_det_fixed_0_max200000.json", fetch_url: "/api/library/replay/reference:hybrid_bc_ppo_strict_30k_50k_s1/ppo_final_det_fixed_0_max200000.json", suite: "det_fixed", max_episode_steps: 200000, eval_hash: "450e471cffa82b47", checkpoint: "final" },
];
const pubBySuite = extendedRowsBySuite(extList, publishedOnlyReplays);
const pubDetRows = pubBySuite.get("det_fixed");
assert.equal(pubDetRows.find((r) => r.maxEpisodeSteps === 25000).replayHref, null);
assert.equal(pubDetRows.find((r) => r.maxEpisodeSteps === 50000).replayHref, null);
assert.equal(pubDetRows.find((r) => r.maxEpisodeSteps === 100000).replayHref, null);
assert.ok(pubDetRows.find((r) => r.maxEpisodeSteps === 200000).replayHref.includes("ppo_final_det_fixed_0_max200000.json"));
assert.equal(pubBySuite.get("sto_fixed")[0].replayHref, null);
assert.ok(pubBySuite.get("det_noop30")[0].replayHref.includes("ppo_final_det_noop30_23_max25000.json"));

console.log("REPLAY_VIEWER_EXTENDED_CHECK_OK");
