// Replays a native trace (written by pacman_gym/parity.py) in pacman_core.wasm and compares
// every observation byte-for-byte (SHA-1) plus the baseline controller's choice at every step.
// usage: node parity.mjs trace.json
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { loadPacman } from "./pacman_wasm.js";

const trace = JSON.parse(readFileSync(process.argv[2], "utf8"));
const mode = trace.collision_mode === "strict" ? "strict" : "legacy";
const wasmFile = mode === "strict" ? "./pacman_core_strict.wasm" : "./pacman_core.wasm";
const game = await loadPacman(readFileSync(new URL(wasmFile, import.meta.url)));
if (game.collisionMode() !== mode) {
    console.error(`WASM collision_mode mismatch: got ${game.collisionMode()}, expected ${mode}`);
    process.exit(1);
}
const sha = (b) => createHash("sha1").update(b).digest("hex").slice(0, 16);
let obsMismatch = 0, baselineMismatch = 0, doneMismatch = 0, first = null, resets = 0, steps = 0;
const t0 = performance.now();
trace.entries.forEach(([kind, action, frameSkip, baseline, done, hash], i) => {
    let d = 0;
    if (kind === 0) { game.reset(); resets++; }
    else {
        if (game.baselineAction() !== baseline) { baselineMismatch++; first ??= `entry ${i}: baseline`; }
        d = game.step(action, frameSkip).done ? 1 : 0;
        steps++;
    }
    if (d !== done) { doneMismatch++; first ??= `entry ${i}: done`; }
    if (sha(game.obsBytes()) !== hash) { obsMismatch++; first ??= `entry ${i}: obs`; }
});
const ms = performance.now() - t0;
const final = game.obs();
console.log(`wasm replay: resets=${resets} steps=${steps} obs_mismatches=${obsMismatch} ` +
    `baseline_mismatches=${baselineMismatch} done_mismatches=${doneMismatch} first=${first ?? "none"} ` +
    `final_score=${final.score} (${Math.round(steps / ms * 1000)} steps/s)`);
process.exit(obsMismatch + baselineMismatch + doneMismatch ? 1 : 0);
