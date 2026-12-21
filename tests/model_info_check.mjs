// Unit check of pacman_gym/web/public/model_info.mjs (pure functions behind the public About panel and Models page). No browser, no server.
//   node tests/model_info_check.mjs [dump.json]
// With a dump.json ({entries, details} from the Lab library of a fresh checkout) it also checks the real reference models.
import { readFileSync } from "node:fs";
import { publicModels, modelForReplay, trainingLineage, trainingParams, effectiveReplayCapabilities, effectiveReplayLineage } from "../pacman_gym/web/public/model_info.mjs";

let failed = 0;
const check = (name, ok, info = "") => { console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : "  " + info}`); if (!ok) failed++; };

// ---- synthetic models: scratch, BC-initialised, continued PPO, BC -> PPO pipeline, unavailable parent -------------------------------------------------
const mk = (id, name, source, extra = {}) => ({ id, name, source, replays: [], ...extra });
const ppoStage = (run, steps, extra = {}) => ({ kind: "ppo", run, checkpoint: "final", ppo_steps: steps, verified: true, ...extra });
const scratch = mk("local:scratch", "scratch", "local", { lineage: { status: "complete", current_ppo_steps: 1000000, inherited_ppo_steps: 0, cumulative_ppo_steps: 1000000, bc_stages: 0, bc_samples: 0 } });
const scratchDetail = { lineage: { status: "complete", current_ppo_steps: 1000000, inherited_ppo_steps: 0, cumulative_ppo_steps: 1000000, stages: [ppoStage("runs/scratch", 1000000)], behaviour_cloning: { stages: 0, total_samples: 0 } },
                        config: { train: { seed: 3, n_envs: 8 }, ppo: { learning_rate: 0.00025, ent_coef: 0.05, gamma: 0.99, clip_range: 0.2, n_steps: 256, batch_size: 512 }, mask: { mode: "stationary" } }, config_status: { kind: "original", assumed: {} } };
const bcInit = mk("local:bcinit", "bcinit", "local", { lineage: { status: "complete", current_ppo_steps: 50000, inherited_ppo_steps: 0, cumulative_ppo_steps: 50000, bc_stages: 1, bc_samples: 15000 } });
const bcDetail = { lineage: { status: "complete", current_ppo_steps: 50000, inherited_ppo_steps: 0, cumulative_ppo_steps: 50000, behaviour_cloning: { stages: 1, total_samples: 15000 },
                              stages: [{ kind: "behaviour_cloning", run: "runs/bc_parent", checkpoint: "final", bc_samples: 15000 }, ppoStage("runs/bcinit", 50000)] }, config: {} };
const cont = mk("local:cont", "cont", "local", { lineage: { status: "complete", current_ppo_steps: 100000, inherited_ppo_steps: 50000, cumulative_ppo_steps: 150000, bc_stages: 1, bc_samples: 15000, parent_run: "runs/bcinit" } });
const contDetail = { lineage: { status: "complete", current_ppo_steps: 100000, inherited_ppo_steps: 50000, cumulative_ppo_steps: 150000, behaviour_cloning: { stages: 1, total_samples: 15000 },
                                parent: { source_run: "runs/bcinit", source_checkpoint: "final", init_model_verified: true },
                                stages: [{ kind: "behaviour_cloning", run: "runs/bc_parent" }, ppoStage("runs/bcinit", 50000), ppoStage("runs/cont", 100000)] }, config: {} };
const pipe = mk("reference:pipe", "pipe", "reference", { lineage: { status: "complete", current_ppo_steps: 100000, inherited_ppo_steps: 0, cumulative_ppo_steps: 100000, bc_stages: 1, bc_samples: 15000 },
                                                          pipeline: { demos_pairs: 15000, bc_epochs: 12, bc_best_epoch: 9, bc_val_acc: 0.8123, bc_val_nll: 0.4567, bc_samples: 15000 } });
const orphan = mk("local:orphan", "orphan", "local", { lineage: { status: "partial", current_ppo_steps: 20000, inherited_ppo_steps: null, cumulative_ppo_steps: null, bc_stages: 0, unknown_reasons: ["init_model file not found: runs/gone/model.zip"] } });
const orphanDetail = { lineage: { status: "partial", current_ppo_steps: 20000, inherited_ppo_steps: null, cumulative_ppo_steps: null, unknown_reasons: ["init_model file not found: runs/gone/model.zip"],
                                  stages: [{ kind: "unknown", artifact: "runs/gone/model.zip", ppo_steps: null, verified: false }, ppoStage("runs/orphan", 20000)] } };
const models = publicModels([scratch, bcInit, cont, pipe, orphan, mk("bundled:scratch", "x", "bundled", { original_run: "scratch" }), mk("reference:scratch", "scratch", "reference")]);

check("same-name local, bundled and reference experiments are retained unless the recording identities establish an alias", models.some((m) => m.id === "bundled:scratch") && models.some((m) => m.id === "reference:scratch") && models.length === 7);

let L = trainingLineage(scratch, scratchDetail, models);
check("scratch model: from scratch, cumulative = current, nothing inherited, no BC", L.init?.kind === "scratch" && L.cumulative === 1000000 && L.current === 1000000 && L.inherited === 0 && L.bcSamples === null && L.parent === null && L.mask === "stationary", JSON.stringify(L));
const P = trainingParams(scratchDetail);
check("training parameters come from the recorded configuration only", P.rows.map((r) => r[0]).join(",") === "Training seed,Learning rate,Entropy coefficient,Gamma,Clip range,Environments,Rollout length (steps per environment),Batch size" && P.rows[1][1] === "0.00025", JSON.stringify(P.rows));
check("a missing configuration yields no invented values", trainingParams({ config: null }).rows.length === 0 && trainingParams(bcDetail).rows.length === 0);
check("values a reconstruction filled in from defaults are left out", trainingParams({ config: scratchDetail.config, config_status: { kind: "reconstructed", assumed: { "ppo.ent_coef": 0.05 } } }).rows.every((r) => r[0] !== "Entropy coefficient"));

L = trainingLineage(bcInit, bcDetail, models);
check("BC-initialised model: BC samples kept apart from PPO steps", L.init?.kind === "bc" && L.bcSamples === 15000 && L.cumulative === 50000 && L.parent?.name === "bc_parent" && L.parent.modelId === null, JSON.stringify(L));

L = trainingLineage(cont, contDetail, models);
check("continued PPO: parent is the earlier model and is clickable", L.init?.kind === "ppo" && L.parent?.modelId === "local:bcinit" && L.cumulative === 150000 && L.inherited === 50000 && L.current === 100000, JSON.stringify(L));

L = trainingLineage(pipe, null, models);
check("BC -> PPO pipeline: demonstrations, epochs, selected epoch, validation numbers", L.init?.kind === "bc_pipeline" && L.pipeline.demos_pairs === 15000 && L.pipeline.bc_epochs === 12 && L.pipeline.bc_best_epoch === 9 && L.bcSamples === 15000, JSON.stringify(L));

L = trainingLineage(orphan, orphanDetail, models);
check("unavailable parent: cumulative stays unknown, nothing is guessed", L.cumulative === null && L.inherited === null && L.current === 20000 && L.init?.kind === "unknown" && L.parent?.modelId === null && L.reasons.length === 1, JSON.stringify(L));

L = trainingLineage(mk("local:nodata", "nodata", "local"), undefined, models);
check("a model with no lineage at all renders without throwing", L.init === null && L.cumulative === null);

// ---- replay -> model --------------------------------------------------------------------------------------------------------------------------
const withReplays = [mk("local:a", "run_a", "local", { replays: [{ file: "a1.json" }] }), mk("reference:a", "run_a", "reference", { replays: [{ file: "a1.json" }, { file: "ref.json" }] }),
                     mk("imported:pkg", "pkg run", "imported", { replays: [{ file: "p1.json" }], provenance: { original_name: "run_p" } })];
check("an ambiguous replay basename has no inferred owner", modelForReplay(withReplays, { file: "a1.json" }) === null);
check("the id the replay list carries wins", modelForReplay(withReplays, { file: "a1.json", modelId: "reference:a" }) === "reference:a");
check("a replay_url names its reference model exactly", modelForReplay(withReplays, { file: "ref.json", url: "/api/library/replay/reference:a/ref.json" }) === "reference:a");
check("a replay_url names its imported model exactly", modelForReplay(withReplays, { file: "p1.json", url: "/api/library/replay/imported:pkg/p1.json" }) === "imported:pkg");
check("a legacy imported url (no prefix) maps to the imported model", modelForReplay(withReplays, { file: "zz.json", url: "/api/library/replay/pkg/zz.json" }) === "imported:pkg");
check("falls back to the run name", modelForReplay(withReplays, { file: "unlisted.json", run: "run_p" }) === "imported:pkg");
check("no model: null (the button stays hidden)", modelForReplay(withReplays, { file: "nope.json", run: "nothing" }) === null);

// ---- About panel effective capabilities & lineage (authoritative model metadata fallback) -----------------------------------------------------
const skillCat = [
  { id: "lib:exp:exp_001:v1", kind: "library", skill_id: "exp_001", version: 1, sha256: "aaa", name: "ra_safe_pellet_0_s1", status: "experimental" },
  { id: "lib:ref:pred_002:v1", kind: "library", skill_id: "pred_002", version: 1, sha256: "bbb", name: "abstain_escape_h40", status: "human_reference" },
];
const hybridModel = mk("reference:hyb", "hyb", "reference", {
  hybrid: { skills: [{ skill_id: "exp_001", version: 1, sha256: "aaa" }, { skill_id: "pred_002", version: 1, sha256: "bbb" }] },
  lineage: { status: "complete", current_ppo_steps: 100352, inherited_ppo_steps: 51200, cumulative_ppo_steps: 151552, bc_stages: 1, bc_samples: 15000 },
});
const hybCaps = effectiveReplayCapabilities([], hybridModel, skillCat);
check("hybrid replay without embedded lineage resolves capabilities + links from model metadata",
  hybCaps.length === 2 && hybCaps[0].name === "ra_safe_pellet_0_s1" && hybCaps[0].id === "lib:exp:exp_001:v1" && hybCaps[0].status === "experimental"
  && hybCaps[1].name === "abstain_escape_h40" && hybCaps[1].status === "human_reference", JSON.stringify(hybCaps));
const stdCaps = effectiveReplayCapabilities([], scratch, skillCat);
check("standard PPO model yields no capabilities", stdCaps.length === 0);

const emptyReplayLin = { current: 100352, inherited: null, cumulative: null, status: null, verified: false, hasInherited: false, incomplete: false, reasons: [], bcStages: 0, bcSamples: null };
const effHyb = effectiveReplayLineage(emptyReplayLin, hybridModel);
check("continued hybrid replay resolves inherited PPO steps and separate BC samples from model metadata",
  effHyb.verified && effHyb.hasInherited && effHyb.current === 100352 && effHyb.inherited === 51200 && effHyb.cumulative === 151552 && effHyb.bcStages === 1 && effHyb.bcSamples === 15000, JSON.stringify(effHyb));
const effCkpt = effectiveReplayLineage({ ...emptyReplayLin, current: 25000 }, hybridModel);
check("non-final checkpoint preserves recording timesteps while adding inherited PPO steps",
  effCkpt.verified && effCkpt.current === 25000 && effCkpt.inherited === 51200 && effCkpt.cumulative === 76200 && effCkpt.bcSamples === 15000, JSON.stringify(effCkpt));
const effStd = effectiveReplayLineage({ ...emptyReplayLin, current: 1000000 }, scratch);
check("standard PPO model yields no BC samples", effStd.verified && effStd.cumulative === 1000000 && effStd.bcStages === 0 && effStd.bcSamples === null, JSON.stringify(effStd));

// ---- the real reference models of a fresh checkout ---------------------------------------------------------------------------------------------
const dump = process.argv[2];
if (dump) {
  const d = JSON.parse(readFileSync(dump, "utf8"));
  const pub = publicModels(d.entries);
  const refs = pub.filter((m) => m.source === "reference");
  check("fresh checkout: the reference models are the public catalogue", refs.length >= 2 && pub.every((m) => m.source === "reference" || m.source === "bundled"), pub.map((m) => m.id).join(","));
  for (const m of refs) {
    const det = d.details[m.id];
    const lin = trainingLineage(m, det, pub);
    const rows = trainingParams(det).rows;
    console.log(`      ${m.id}: init=${lin.init?.kind} cum=${lin.cumulative} cur=${lin.current} inh=${lin.inherited} bc=${lin.bcSamples} parent=${lin.parent?.label ?? "-"} (${lin.parent?.modelId ?? "no model"}) mask=${lin.mask} params=${rows.length}`);
    check(`${m.id}: lineage is complete and consistent`, lin.cumulative == null || (lin.current != null && lin.inherited != null && lin.cumulative === lin.current + lin.inherited), JSON.stringify(lin));
    check(`${m.id}: BC samples are never added to PPO steps`, lin.bcSamples == null || lin.cumulative !== lin.current + lin.inherited + lin.bcSamples || lin.bcSamples === 0);
    check(`${m.id}: recorded training parameters are present`, rows.length >= 5, JSON.stringify(rows));
    for (const r of m.replays || []) {
      check(`${m.id}: replay ${r.file} maps back to this model`, modelForReplay(pub, { file: r.file, url: r.url ? decodeURIComponent((/replay_url=([^&]+)/.exec(r.url) || [])[1] || "") : null }) === m.id, `${r.file} -> ${modelForReplay(pub, { file: r.file })}`);
    }
  }
}
console.log(failed ? `\n${failed} FAILED` : "\nall passed");
process.exit(failed ? 1 : 0);
