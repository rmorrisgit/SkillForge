// Shared by the public Replays page (viewer.mjs) and the public Models page (models.mjs): which catalogue entries are public models, which model a
// replay belongs to, and the training lineage of a model. Pure functions over the existing /api/library data (list entry, and the entry's detail
// from /api/library/<id> when loaded); nothing is computed that the library did not record, and nothing is invented for a missing value.

const SOURCE_RANK = { local: 0, reference: 1, imported: 2, bundled: 3 };
const rank = (m) => SOURCE_RANK[m.source] ?? 9;

// The models the public Models page lists: a bundled example or reference run is hidden when a local run of the same name exists.
export function publicModels(entries) {
  const all = (entries || []).filter((e) => ["local", "reference", "bundled", "imported"].includes(e.source));
  const localNames = new Set(all.filter((e) => e.source === "local").map((e) => e.name));
  return all.filter((e) => !((e.source === "bundled" && localNames.has(e.original_run || e.provenance?.original_name))
                            || (e.source === "reference" && localNames.has(e.name))));
}

// The catalogue id (local:<run>, reference:<run>, imported:<folder>, bundled:<run>) of the model a replay belongs to, or null.
// Order: the id the replay list already carries, the experiment named in a /api/library/replay/ URL, a model that lists this replay file, a model of
// the replay's run name. Among several matches a local model comes before a reference, imported and bundled one.
export function modelForReplay(models, { file = null, run = null, modelId = null, url = null } = {}) {
  if (modelId && models.some((m) => m.id === modelId)) return modelId;
  const u = /\/api\/library\/replay\/((?:(?:imported|reference):)?[A-Za-z0-9][A-Za-z0-9._-]*)\//.exec(url || "");
  if (u) {
    const id = u[1].includes(":") ? u[1] : `imported:${u[1]}`;
    if (models.some((m) => m.id === id)) return id;
  }
  const best = (list) => list.slice().sort((a, b) => rank(a) - rank(b))[0]?.id ?? null;
  if (file) {
    const byFile = best(models.filter((m) => (m.replays || []).some((r) => r.file === file)));
    if (byFile) return byFile;
  }
  if (run) return best(models.filter((m) => m.name === run || m.provenance?.original_name === run || m.original_run === run));
  return null;
}

// "runs/<name>", "reference_runs/<name>/ppo" -> "<name>"; a run inside another folder (runs/scratch/x) keeps its folder and so matches no model.
function runName(path) {
  if (!path) return null;
  return String(path).replace(/\\/g, "/").replace(/^(?:runs|reference_runs)\//, "").replace(/\/(?:ppo|bc)$/, "") || null;
}

const num = (x) => (typeof x === "number" && Number.isFinite(x) ? x : null);
const ckLabel = (c) => (c === "final" || c == null ? "final model" : `checkpoint ${c}`);

// Training lineage of one model: {status, cumulative, current, inherited, bcSamples, bcKnown, init:{kind,label}, parent, mask, pipeline, reasons}.
// m = the library list entry (compact lineage, pipeline, classification); detail = /api/library/<id> (full lineage with stages, configuration) or null.
export function trainingLineage(m, detail, models = []) {
  const full = detail?.lineage ?? null, compact = m?.lineage ?? null;
  const pick = (k) => num(full?.[k]) ?? num(compact?.[k]);
  const status = full?.status ?? compact?.status ?? null;
  const pipeline = m?.pipeline ?? detail?.pipeline ?? null;
  const stages = Array.isArray(full?.stages) ? full.stages : [];
  const bcStages = full?.behaviour_cloning?.stages ?? compact?.bc_stages ?? 0;
  const bcTotal = num(pipeline?.bc_samples) ?? num(full?.behaviour_cloning?.total_samples) ?? num(compact?.bc_samples);
  const out = {
    status, reasons: full?.unknown_reasons ?? compact?.unknown_reasons ?? [],
    cumulative: pick("cumulative_ppo_steps"), current: pick("current_ppo_steps") ?? num(m?.timesteps_done), inherited: pick("inherited_ppo_steps"),
    bcSamples: bcTotal != null && bcTotal > 0 ? bcTotal : null, bcStages, bcUnknown: bcStages > 0 && !(bcTotal > 0),
    pipeline, init: null, parent: null,
    mask: detail?.config?.mask?.mode ?? null,
  };

  // how the model was initialised: from the stage that comes right before the model's own PPO stage
  const prior = stages.slice(0, -1), prev = prior[prior.length - 1] ?? null;
  const fromRun = (path, checkpoint) => {
    const name = runName(path);
    const hit = name ? models.find((x) => x.name === name && x.source === m?.source) ?? models.find((x) => x.name === name) : null;
    return { path: path ?? null, name, checkpoint: checkpoint ?? null, modelId: hit && hit.id !== m?.id ? hit.id : null, inCatalogue: Boolean(hit) };
  };
  if (pipeline) {
    out.init = { kind: "bc_pipeline", label: "Behaviour cloning, then PPO (one pipeline run)" };
  } else if (!full && !compact) {
    out.init = null;
  } else if (!prev) {
    if (compact?.parent_run) {                       // only the compact summary is available: it names the parent but not how it was made
      out.init = { kind: "parent", label: "Initialised from an earlier model" };
      out.parent = fromRun(compact.parent_run, compact.parent_checkpoint);
    } else if ((status === "complete" || stages.length === 1) && !(out.inherited > 0)) {
      out.init = { kind: "scratch", label: "From scratch (random initial weights)" };
    }
  } else if (prev.kind === "behaviour_cloning") {
    out.init = { kind: "bc", label: "Initialised from a behaviour-cloned model" };
    out.parent = fromRun(prev.run, prev.checkpoint);
  } else if (prev.kind === "action_expansion" || prev.kind === "action_expansion_bc") {
    const acts = prev.from_actions != null && prev.to_actions != null ? ` (${prev.from_actions} → ${prev.to_actions} actions)` : "";
    out.init = { kind: prev.kind, label: `Warm start with an expanded action space${acts}${prev.kind === "action_expansion_bc" ? ", behaviour-cloning calibrated" : ""}` };
    const p = full?.parent;
    out.parent = fromRun(p?.source_run, p?.source_checkpoint);
  } else if (prev.kind === "ppo") {
    out.init = { kind: "ppo", label: "Continued from an earlier PPO model" };
    out.parent = fromRun(prev.run, prev.checkpoint);
  } else {
    out.init = { kind: "unknown", label: "Initialised from a model whose lineage could not be verified" };
    out.parent = fromRun(prev.run ?? prev.artifact ?? full?.parent?.source_run, prev.checkpoint);
  }
  if (out.parent) out.parent.label = `${out.parent.name ?? out.parent.path ?? "unknown model"} · ${ckLabel(out.parent.checkpoint)}`;
  return out;
}

// Recorded training settings of a model: [[label, value]] for what its own configuration has, never defaults. A reconstructed configuration
// (a replay-only example) marks the values it filled in from defaults as not recorded, and they are left out.
export function trainingParams(detail) {
  const cfg = detail?.config;
  if (!cfg || typeof cfg !== "object") return { rows: [], note: "No training configuration is recorded for this model." };
  const assumed = detail?.config_status?.assumed || {};
  const rows = [];
  const add = (label, path, fmt = String) => {
    const v = path.split(".").reduce((o, k) => (o == null ? undefined : o[k]), cfg);
    if (v === undefined || v === null || Object.prototype.hasOwnProperty.call(assumed, path)) return;
    rows.push([label, fmt(v)]);
  };
  const g = (v) => (typeof v === "number" ? String(Number(v.toPrecision(6))) : String(v));
  add("Training seed", "train.seed");
  add("Learning rate", "ppo.learning_rate", g);
  add("Entropy coefficient", "ppo.ent_coef", g);
  add("Gamma", "ppo.gamma", g);
  add("Clip range", "ppo.clip_range", g);
  add("Environments", "train.n_envs");
  add("Rollout length (steps per environment)", "ppo.n_steps");
  add("Batch size", "ppo.batch_size");
  add("Epochs per rollout", "ppo.n_epochs");
  add("GAE lambda", "ppo.gae_lambda", g);
  add("PPO budget (this run)", "train.total_timesteps", (v) => Number(v).toLocaleString("en-US"));
  const kind = detail?.config_status?.kind;
  const note = kind === "reconstructed" || kind === "partial"
    ? "Reconstructed from the replay's recorded metadata: only values the recording carries are shown."
    : null;
  return { rows, note };
}
