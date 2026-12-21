// Shared by the public Replays page (viewer.mjs) and the public Models page (models.mjs): which catalogue entries are public models, which model a
// replay belongs to, and the training lineage of a model. Pure functions over the existing /api/library data (list entry, and the entry's detail
// from /api/library/<id> when loaded); nothing is computed that the library did not record, and nothing is invented for a missing value.

import { catalogueRecordings, findRecording, recordingRef, recordingUrl } from "./replay_catalogue.mjs";

export function modelDisplayName(m) {
  return m?.display_name || m?.name || m?.id || "";
}

export function formatObjectiveLabel(objective) {
  if (!objective || typeof objective !== "string") return "";
  const raw = objective.trim().replace(/^profile_/, "");
  const words = raw.split(/[_\-\s]+/).filter(Boolean);
  return words.length ? words.map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(" ") : objective;
}

// Separate experiment IDs remain visible even when names match. Suppress bundled aliases only when their recordings are already owned.
export function publicModels(entries) {
  const all = (entries || []).filter((e) => ["local", "reference", "bundled", "imported"].includes(e.source));
  return all.filter(e => e.source !== "bundled" || !(e.replays || []).length || !all.some(other => other.source === "local"
      && (e.replays || []).every(r => { const id = recordingRef(r)?.recording_id; return id && (other.replays || []).some(x => recordingRef(x)?.recording_id === id); })));
}

// The catalogue id (local:<run>, reference:<run>, imported:<folder>, bundled:<run>) of the model a replay belongs to, or null.
// Scoped retrieval addresses identify the owner. Older references may fall back to provenance paths, an unambiguous recording, or run name.
export function modelForReplay(models, { file = null, run = null, modelId = null, url = null, configFrom = null, artifactsRun = null, trainingHash = null } = {}) {
  const canonical = recordingUrl(url);
  const u = /\/api\/library\/replay\/([^/]+)\//.exec(canonical || "");
  if (u) {
    return models.some(m => m.id === u[1]) ? u[1] : null;
  }
  if (modelId && models.some((m) => m.id === modelId)) return modelId;
  const pickUnique = (list) => {
    if (list.length === 1) return list[0].id;
    if (list.length > 1 && trainingHash) {
      const byHash = list.filter((m) => m.hashes?.training === trainingHash || m.hashes?.stored_training === trainingHash);
      if (byHash.length === 1) return byHash[0].id;
    }
    return null;
  };
  if (canonical) {
    const hit = findRecording(catalogueRecordings(models), canonical)?.owner_id ?? null;
    if (hit) return hit;
  }
  if (file) {
    const matches = models.filter(m => (m.replays || []).some(r => r.file === file));
    if (matches.length) {
      const id = pickUnique(matches);
      if (id) return id;
    }
  }
  const provRun = runName(configFrom) || runName(artifactsRun);
  if (provRun) {
    const id = pickUnique(models.filter((m) => m.name === provRun || m.provenance?.original_name === provRun || m.original_run === provRun));
    if (id) return id;
  }
  if (run) return pickUnique(models.filter((m) => m.name === run || m.provenance?.original_name === run || m.original_run === run));
  return null;
}

// "runs/<name>", "runs/<name>/ppo/config.json", "reference_runs/<name>/ppo" -> "<name>"; a run inside another folder keeps its folder.
function runName(path) {
  if (!path) return null;
  return String(path)
    .replace(/\\/g, "/")
    .replace(/\/config\.json$/, "")
    .replace(/^(?:runs|reference_runs)\//, "")
    .replace(/\/(?:ppo|bc)$/, "") || null;
}

// Authoritative run name for a replay JSON: prefers provenance paths (resolving nested runs/<name>/ppo -> <name>)
// over bare source.run (which older pipeline recordings wrote as "ppo").
export function canonicalReplayRun(data) {
  const s = data?.source || {};
  const exp = data?.experiment || {};
  const fromProv = runName(s.training?.from) || runName(exp.config_source?.from) || runName(exp.artifacts?.run);
  if (fromProv && fromProv !== "ppo" && fromProv !== "bc") return fromProv;
  return s.run || fromProv || null;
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
    return { path: path ?? null, name, displayName: hit ? modelDisplayName(hit) : name, checkpoint: checkpoint ?? null, modelId: hit && hit.id !== m?.id ? hit.id : null, inCatalogue: Boolean(hit) };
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
  if (out.parent) out.parent.label = `${out.parent.displayName ?? out.parent.name ?? out.parent.path ?? "unknown model"} · ${ckLabel(out.parent.checkpoint)}`;
  return out;
}

const ORIGIN_STATUS = {
  llm_experimental: "experimental",
  human_reference: "human_reference",
  llm_predictive: "predictive_dev",
  diagnostic: "diagnostic",
  llm: "registered_production",
};

// Resolve a model/replay skill reference ({skill_id, version, sha256, ...}) against /api/skills entries.
export function resolveSkillEntry(sk, skills = [], fallbackCaps = []) {
  if (!sk) return null;
  if (sk.sha256) {
    const bySha = skills.find((e) => e.kind === "library" && e.sha256 === sk.sha256)
      || skills.find((e) => e.sha256 === sk.sha256);
    if (bySha) return { ...bySha, skill_id: bySha.skill_id ?? sk.skill_id ?? null, version: bySha.version ?? sk.version ?? null };
  }
  if (sk.skill_id && sk.version != null) {
    const byVer = skills.find((e) => e.kind === "library" && e.skill_id === sk.skill_id && Number(e.version) === Number(sk.version));
    if (byVer) return { ...byVer, skill_id: byVer.skill_id ?? sk.skill_id, version: byVer.version ?? sk.version };
  }
  const fb = fallbackCaps.find((c) => c && ((sk.skill_id && c.skill_id === sk.skill_id && (sk.version == null || c.version == null || Number(c.version) === Number(sk.version)))
    || (sk.name && c.name === sk.name)));
  const origin = sk.origin ?? fb?.origin ?? null;
  return {
    id: sk.id ?? null,
    name: sk.name || fb?.name || sk.skill_id || "capability",
    skill_id: sk.skill_id ?? fb?.skill_id ?? null,
    version: sk.version ?? fb?.version ?? null,
    origin,
    status: sk.status ?? fb?.status ?? ORIGIN_STATUS[origin] ?? "registered_other",
    capability_kind: sk.capability_kind ?? fb?.capability_kind ?? null,
    description: sk.description ?? fb?.description ?? null,
    objective: sk.objective ?? fb?.objective ?? null,
  };
}

// Effective capabilities for a replay: prefers the owning model's authoritative hybrid.skills when present,
// falling back to embedded replay capability metadata. Standard PPO models (no hybrid skills) return [].
export function effectiveReplayCapabilities(replayCaps = [], model = null, skills = []) {
  const raw = Array.isArray(model?.hybrid?.skills) && model.hybrid.skills.length
    ? model.hybrid.skills
    : Array.isArray(replayCaps) ? replayCaps : [];
  return raw
    .filter((c) => c && (c.skill_id || c.name))
    .map((c) => resolveSkillEntry(c, skills, replayCaps))
    .filter(Boolean);
}

// Effective training lineage for a replay: preserves the replay's own checkpoint timesteps while filling in
// authoritative inherited PPO steps, verification status, and separate BC sample counts from the owning model.
export function effectiveReplayLineage(replayLin, model = null, detail = null) {
  const r = replayLin || {};
  if (!model && !detail) return r;
  const m = trainingLineage(model, detail);
  const current = num(r.current) ?? num(m.current);
  const inherited = num(r.inherited) ?? num(m.inherited);
  const status = r.status ?? m.status ?? null;
  const cumulative = r.verified && num(r.cumulative) != null
    ? r.cumulative
    : (status === "complete" && current != null && inherited != null ? current + inherited : (num(r.cumulative) ?? num(m.cumulative)));
  const verified = status === "complete" && current != null && inherited != null && cumulative != null && cumulative === current + inherited;
  const hasInherited = verified && inherited > 0;
  const incomplete = status != null && !verified;
  const reasons = Array.isArray(r.reasons) && r.reasons.length ? r.reasons : (m.reasons || []);
  const bcSamples = num(r.bcSamples) ?? num(m.bcSamples);
  const bcStages = (r.bcStages > 0 ? r.bcStages : 0) || (m.bcStages > 0 ? m.bcStages : 0) || (bcSamples != null && bcSamples > 0 ? 1 : 0);
  return { current, inherited, cumulative, status, verified, hasInherited, incomplete, reasons, bcStages, bcSamples };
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
