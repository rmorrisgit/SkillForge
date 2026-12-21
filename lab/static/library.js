// SkillForge Lab Library: browse bundled, local and imported experiments, inspect one, and act on it.
// Everything shown comes from /api/library (lab/library.py). Text from imported packages is untrusted: it is only ever
// inserted with el()/textContent, never as HTML.

let ENTRIES = [];
let selectedId = null;
let selectedReplay = null;
let picked = [];                 // ids ticked for Compare
let tab = "all";
let detailSeq = 0;
let evalSuite = null;
let chartMetrics = ["completion_rate", "first_level_fraction"];
const params = new URLSearchParams(location.search);

const SOURCE_LABEL = { bundled: "Bundled example", reference: "Reference", local: "Local", imported: "Imported" };
const STATUS_LABEL = { finished: "finished", running: "running", failed: "failed", cancelled: "cancelled", interrupted: "interrupted", incomplete: "incomplete", replay_only: "replay only" };
// What a Model Library entry is, from the artifacts it really has (never from its name): a complete model, a run still training, an incomplete run,
// a replay-only example (a recording and settings, no weights) or a configuration-only package (settings, no trained model or recording).
const KINDS = {
    complete: { label: "Complete model", badge: "done", help: "training finished and the final model is stored" },
    in_progress: { label: "Training in progress", badge: "running", help: "a training run that is still writing its files" },
    incomplete: { label: "Incomplete run", badge: "stopped", help: "training did not finish: no final model (checkpoints or logs may exist)" },
    replay_only: { label: "Replay-only example", badge: "", help: "a recorded replay and its settings; no model weights" },
    config_only: { label: "Configuration-only package", badge: "", help: "settings, hashes and recorded results only: no trained model weights, checkpoints or replay" },
};
function modelKind(e) {
    const a = e.artifacts || {}, replays = have(a, "replays"), weights = have(a, "model") || have(a, "checkpoints");
    if (e.status === "running") return "in_progress";
    if (e.status === "replay_only") return "replay_only";
    if (e.status === "finished") return have(a, "model") ? "complete" : replays ? "replay_only" : "config_only";
    if (!weights && e.source === "imported") return "config_only";
    return "incomplete";
}
let CAPSETS = {};                // manifest_hash -> capability set row (/api/capsets), to name and link the set a Hybrid model was trained with
const ARTIFACTS = [["config", "config"], ["model", "model"], ["checkpoints", "checkpoints"], ["training_progress", "progress log"],
                   ["evaluation_history", "eval history"], ["replays", "replays"]];

function have(a, key) { return Array.isArray(a[key]) ? a[key].length > 0 : !!a[key]; }
function na(text = "not available") { return el("span", { class: "na" }, text); }
function kv(rows) {
    return el("div", { class: "kv" }, rows.flatMap(([k, v]) => [el("div", {}, k), el("div", {}, v === null || v === undefined || v === "" ? na() : v)]));
}
function displayName(e) { return e?.display_name || e?.name || e?.id || ""; }
function compareKey(e) { return e.source === "local" ? e.name : e.id; }
function statusBadgeClass(s) { return s === "finished" ? "done" : s === "running" ? "running" : s === "failed" ? "failed" : s === "replay_only" ? "" : "stopped"; }
function levelBadge(level) { return level === "ok" ? "done" : level === "bad" ? "failed" : "stopped"; }

// ---- list and filters ------------------------------------------------------------------------------------------

function filtered() {
    const q = $("f-search").value.trim().toLowerCase();
    const f = { env: $("f-env").value, objective: $("f-objective").value, budget: $("f-budget").value, seed: $("f-seed").value,
                status: $("f-status").value, artifact: $("f-artifact").value, algo: $("f-algo").value, policy: $("f-policy").value,
                exec: $("f-exec").value, capset: $("f-capset").value, maxopt: $("f-maxopt").value };
    return ENTRIES.filter((e) => {
        if (tab !== "all" && e.source !== tab) return false;
        const c = e.classification;
        if (f.algo && (c?.algorithm?.name || "") !== f.algo) return false;
        if (f.policy && c?.variant !== f.policy) return false;
        if (f.exec && c?.execution !== f.exec) return false;
        if (f.capset && (f.capset === NO_CAPSET ? capsetKey(c) !== "" : capsetKey(c) !== f.capset)) return false;
        if (f.maxopt && String(c?.max_option_steps ?? "") !== f.maxopt) return false;
        if (f.env && e.environment !== f.env) return false;
        if (f.objective && e.objective !== f.objective) return false;
        if (f.budget && String(e.training_budget) !== f.budget) return false;
        if (f.seed && String(e.seed) !== f.seed) return false;
        if (f.status && modelKind(e) !== f.status) return false;
        if (f.artifact && !have(e.artifacts, f.artifact)) return false;
        if (q) {
            const hay = [e.display_name, e.name, e.id, e.objective, e.action_mask, e.hashes.training, e.hashes.evaluation, e.hashes.stored_training,
                         e.provenance.git_commit, ...e.replays.map((r) => r.title)].join(" ").toLowerCase();
            if (!q.split(/\s+/).every((w) => hay.includes(w))) return false;
        }
        return true;
    });
}

function fillSelect(id, values, label, text = (v) => v) {
    const sel = $(id), keep = sel.value;
    sel.replaceChildren(el("option", { value: "" }, `any ${label}`), ...values.map((v) => el("option", { value: String(v) }, text(v))));
    if ([...sel.options].some((o) => o.value === keep)) sel.value = keep;
}

function uniq(key, numeric) {
    const s = [...new Set(ENTRIES.map((e) => e[key]).filter((v) => v !== null && v !== undefined))];
    return numeric ? s.sort((a, b) => a - b) : s.sort();
}

function renderFilters() {
    fillSelect("f-env", uniq("environment"), "environment");
    fillSelect("f-objective", uniq("objective"), "objective");
    fillSelect("f-budget", uniq("training_budget", true), "budget", (v) => `${fmt.steps(v)} (${fmt.int(v)})`);
    fillSelect("f-seed", uniq("seed", true), "seed");
    fillSelect("f-status", [...new Set(ENTRIES.map(modelKind))].sort(), "kind", (v) => KINDS[v].label);
    const cls = ENTRIES.map((e) => e.classification).filter(Boolean);
    const set = (f) => [...new Set(cls.map(f).filter((v) => v !== null && v !== undefined && v !== ""))];
    fillSelect("f-algo", set((c) => c.algorithm?.name).sort(), "algorithm");
    // the four policy variants and the three execution modes are always offered, whether or not a model of that kind exists
    fillSelect("f-policy", MODEL_VARIANTS.map((v) => v.id), "policy", (id) => MODEL_VARIANTS.find((v) => v.id === id).label);
    fillSelect("f-exec", Object.keys(EXEC_LABEL), "execution", (v) => EXEC_LABEL[v]);
    const keys = new Map();
    for (const c of cls) { const k = capsetKey(c); if (k && !keys.has(k)) keys.set(k, capsetName(c)); }
    fillSelect("f-capset", [NO_CAPSET, ...[...keys.keys()].sort((a, b) => keys.get(a).localeCompare(keys.get(b)))], "capability set",
               (k) => (k === NO_CAPSET ? "no capability set" : keys.get(k)));
    fillSelect("f-maxopt", set((c) => c.max_option_steps).sort((a, b) => a - b), "duration", (v) => `${v} step${v === 1 ? "" : "s"}`);
}
const NO_CAPSET = "__none";
let CAPSET_BY_FILE = {};         // manifest file name -> capability set row: a skill-aware run records the manifest path, not its hash
function fileBase(p) { return String(p || "").split(/[\\/]/).pop(); }
// The capability set row (/api/capsets) a classification refers to: by manifest hash, else by manifest file name; null when not on this machine.
function capsetOf(c) {
    const s = c?.capability_set;
    if (!s) return null;
    return (s.manifest_hash && CAPSETS[s.manifest_hash]) || (s.manifest && CAPSET_BY_FILE[fileBase(s.manifest)]) || null;
}
// Filter key of the capability set: its hash (so one set is one entry however the model recorded it), else what the model recorded.
function capsetKey(c) { const k = modelCapsetKey(c); return k ? (capsetOf(c)?.manifest_hash || k) : ""; }
// Name of the capability set in a classification: the Lab's own name for its manifest hash, else the manifest file name, else a short hash.
function capsetName(c) {
    const s = c?.capability_set;
    if (!s) return "none";
    const known = capsetOf(c);
    if (known) return known.name;
    if (s.manifest) return String(s.manifest).split(/[\\/]/).pop();
    return s.manifest_hash ? `${s.manifest_hash.slice(0, 8)} (not on this machine)` : "not recorded";
}

function renderTabs() {
    const counts = { all: ENTRIES.length };
    for (const s of Object.keys(SOURCE_LABEL)) counts[s] = ENTRIES.filter((e) => e.source === s).length;
    const tabs = [["all", "All"], ["bundled", "Bundled examples"], ["reference", "Reference runs"], ["local", "Local models"], ["imported", "Imported"]].filter(([k]) => (k !== "bundled" || counts.bundled) && (k !== "reference" || counts.reference));   // no bundled examples or reference runs, no tab
    $("tabs").replaceChildren(...tabs.map(([k, label]) => el("button", {
        class: `small chip-btn${tab === k ? " on" : ""}`, type: "button", role: "tab", "aria-selected": String(tab === k),
        onclick: () => { tab = k; renderList(); renderTabs(); } }, `${label} (${counts[k] || 0})`)));
}

function artifactTags(a) {
    return ARTIFACTS.map(([k, label]) => {
        const n = Array.isArray(a[k]) ? a[k].length : a[k];
        return el("span", { class: `tag ${have(a, k) ? "have" : "missing"}`, title: have(a, k) ? "available" : "not available" },
                  typeof n === "number" && n > 1 ? `${label} ${n}` : label);
    });
}

// Card tags that keep observing capabilities apart from executing them. Standard models have none.
function capabilityTags(c) {
    if (!c || !c.capability_set) return [];
    const name = capsetName(c);
    if (c.variant === "skill_aware") {
        return [el("span", { class: "tag", "data-capset-role": "observed", title: "The capability set this model could observe. It cannot select or execute these capabilities." }, `observes capability set: ${name}`),
                el("span", { class: "tag", title: "Information-only control: primitive actions only" }, "executes none")];
    }
    return [el("span", { class: "tag", "data-capset-role": "executed", title: "the frozen capability set this model selects and executes" }, `capability set: ${name}`),
            el("span", { class: "tag", title: "longest a selected capability may run before the policy chooses again" }, `max option ${c.max_option_steps} step${c.max_option_steps === 1 ? "" : "s"}`)];
}

const MORE_FILTERS = ["f-env", "f-budget", "f-seed", "f-algo", "f-exec", "f-capset", "f-maxopt", "f-artifact"];   // inside "More filters"

function renderList() {
    const rows = filtered();
    const moreOn = MORE_FILTERS.filter((id) => $(id).value).length;      // a collapsed section never hides an active filter silently
    $("more-filters-note").textContent = moreOn ? ` · ${moreOn} active` : "";
    $("count").textContent = `${rows.length} of ${ENTRIES.length}`;
    const box = $("list");
    if (!ENTRIES.length) {
        box.replaceChildren(el("div", { class: "empty-state", id: "models-empty" },
            el("b", {}, "No models yet"),
            el("div", { class: "hint" }, "Models you train appear here with their configuration, evaluation results and replays. You can also import a model package a teammate exported."),
            el("div", { class: "actions" }, el("a", { class: "btn primary-link", href: "/experiments.html" }, "Train your first model"),
                el("button", { class: "small", type: "button", onclick: () => $("import-file").click() }, "Import a model"))));
        $("detail").replaceChildren(el("div", { class: "empty" }, "Train or import a model to see its configuration, evaluation, replays and provenance here."));
        return;
    }
    if (!rows.length) {
        const msg = tab === "local" && !ENTRIES.some((e) => e.source === "local")
            ? "No local models yet. Runs you train from the Lab (or with python -m skillforge.train) appear here automatically."
            : tab === "imported" && !ENTRIES.some((e) => e.source === "imported")
                ? "Nothing imported yet. Use Import model package… to add a package a teammate exported."
                : "No models match these filters.";
        box.replaceChildren(el("div", { class: "empty" }, msg));
        return;
    }
    box.replaceChildren(...rows.map((e) => {
        const label = displayName(e);
        const cb = el("input", { type: "checkbox", checked: picked.includes(e.id), "aria-label": `select ${label} for comparison` });
        cb.addEventListener("click", (ev) => ev.stopPropagation());
        cb.addEventListener("change", () => { picked = cb.checked ? [...picked, e.id] : picked.filter((x) => x !== e.id); renderCompareButton(); });
        const node = el("div", { class: `lib-item${e.id === selectedId ? " sel" : ""}`, tabindex: 0, role: "button", "data-id": e.id },
            el("div", { class: "t" }, cb, el("b", { title: e.name }, label),
                el("span", { class: "tag" }, SOURCE_LABEL[e.source] || e.source),
                el("span", { class: `badge ${KINDS[modelKind(e)].badge}`, title: KINDS[modelKind(e)].help }, KINDS[modelKind(e)].label),
                modelClassBadge(e.classification),
                ...capabilityTags(e.classification),
                el("span", { class: `badge ${levelBadge(e.config_status.level)}`, title: e.config_status.label }, e.config_status.verification === "match" ? "hashes verified" : e.config_status.verification === "mismatch" ? "hash mismatch" : e.config_status.verification === "none" ? "no config" : e.config_status.verification === "unsupported_schema" ? "unsupported schema" : "unverified")),
            el("div", { class: "m" }, `${e.environment} · ${e.objective ?? "?"} · seed ${e.seed ?? "?"} · budget ${e.training_budget ? fmt.steps(e.training_budget) : "?"}` +
                (e.action_mask && e.action_mask !== "none" ? ` · mask ${e.action_mask}` : "") +
                (e.lineage?.status === "complete" && e.lineage?.inherited_ppo_steps > 0 && e.lineage?.cumulative_ppo_steps != null
                    ? ` · Cumulative PPO: ${fmt.int(e.lineage.cumulative_ppo_steps)} steps` : "") +
                (e.timesteps_done && e.status !== "replay_only" ? ` · Current run: ${fmt.int(e.timesteps_done)} steps` : "") +
                (e.lineage?.status && e.lineage.status !== "complete" ? ` · Cumulative PPO: unknown (lineage ${e.lineage.status})` : "") +
                (e.notable.length ? ` · ${e.notable.map((n) => `${n.key.split(".").pop()} ${fmt.value(n.value)}`).join(", ")}` : "")),
            el("div", { class: "m" }, artifactTags(e.artifacts)));
        const open = () => select(e.id, null);
        node.addEventListener("click", open);
        node.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); open(); } });
        return node;
    }));
}

function renderCompareButton() {
    const b = $("compare-selected");
    b.textContent = `Compare selected (${picked.length})`;
    const ok = picked.length >= 1;
    b.classList.toggle("disabled", !ok);
    b.href = ok ? `/compare.html?runs=${encodeURIComponent(picked.map((id) => compareKey(ENTRIES.find((e) => e.id === id) || { id, source: "x" })).join(","))}` : "#";
}

// ---- detail ----------------------------------------------------------------------------------------------------
// The Library manages a model as an asset: what it is, how it was configured and verified, its files and where it came from, and what can be
// done with it. Training progress and evaluation analysis of a local run live on Runs › Training stats (View run). A model with no local run
// (an imported package, a bundled example) keeps its recorded training and evaluation here, read from its own files: nothing is recomputed.

async function select(id, replay) {
    selectedId = id;
    selectedReplay = replay;
    const p = new URLSearchParams({ id });
    if (replay) p.set("replay", replay);
    history.replaceState(null, "", `${location.pathname}?${p}`);
    renderList();
    await loadDetail();
}

async function loadDetail() {
    const seq = ++detailSeq;
    if (!selectedId) return;
    let e;
    try { e = await api(`library/${encodeURIComponent(selectedId)}`); }
    catch (err) { if (seq === detailSeq) $("detail").replaceChildren(el("div", { class: "msg bad" }, err.message)); return; }
    if (seq !== detailSeq) return;
    renderDetail(e);
}

// the Runs page lists local runs with a configuration (and the one training now): those are the models whose analysis lives there
let RUN_NAMES = new Set();
function runOf(e) { return e.source === "local" && RUN_NAMES.has(e.name) ? e.name : null; }
function runUrl(e) { return `/runs.html?run=${encodeURIComponent(runOf(e))}&tab=training`; }
function noRunReason(e) {
    if (e.source === "imported") return "An imported package has no local training run. Its recorded training and evaluation are under Recorded training and evaluation below.";
    if (e.source === "reference") return "A reference run is tracked in reference_runs/ and read-only here; it is not one of this machine's training runs.";
    if (e.source === "bundled") return "A bundled example has no local training run. What it ships is under Recorded training and evaluation below.";
    return `runs/${e.name} has no configuration (config.json), so it is not listed on Runs.`;
}

// accordion sections of the detail; which ones are open is kept while switching models and through refreshes
const OPEN = new Set(["policy"]);
let shown = null;                 // the entry the detail shows (charts are drawn when their section opens)
function acc(key, title, meta, body) {
    const d = el("details", { class: "acc detail-section", "data-acc": key },
        el("summary", {}, el("h3", { class: "acc-title" }, title), meta ? el("span", { class: "acc-meta" }, meta) : null),
        el("div", { class: "acc-body" }, ...[].concat(body).filter(Boolean)));
    d.open = OPEN.has(key);
    d.addEventListener("toggle", () => {
        if (d.open) OPEN.add(key); else OPEN.delete(key);
        if (d.open && key === "results" && shown) drawCharts(shown);
    });
    return d;
}
function sub(title, ...body) { return el("div", { class: "sub-section" }, el("h4", { class: "sub-head" }, title), ...body); }

function renderDetail(e) {
    shown = e;
    const box = $("detail");
    const kind = KINDS[modelKind(e)];
    if (selectedReplay) OPEN.add("artifacts");
    const recorded = runOf(e) ? null : recordedEvaluation(e);
    box.replaceChildren(...[      // replaceChildren turns null into the text "null", so absent sections are filtered out
        el("h2", { class: "lib-title band-head", title: e.name }, displayName(e),
            el("span", { class: "tag" }, SOURCE_LABEL[e.source] || e.source),
            el("span", { class: `badge ${kind.badge}`, title: kind.help }, kind.label),
            modelClassBadge(e.classification)),
        el("div", { class: "hint" }, `${e.environment_info?.label || e.environment} · ${e.algorithm || "algorithm unknown"} · id ${e.id}`),
        e.source === "bundled" ? el("div", { class: "msg info" }, e.bundled_evaluation
            ? "Bundled example: read-only. It ships with the repository as a replay, its stored training configuration and the original run's aggregate evaluation (training summary, evaluation history and checkpoint results, copied from that run). Model weights, per-episode evaluation results and training logs are not included. You can inspect it, compare it, watch its replay and use its settings to train a new model."
            : "Bundled example: read-only. It ships with the repository as a replay plus its stored training configuration; it has no evaluation history, model weights or training logs. You can inspect it, watch its replay and use its settings to train a new model.") : null,
        e.source === "imported" ? el("div", { class: "msg warn" }, "Imported from another SkillForge user. Everything here is shown as data: nothing from the package has been run, loaded as a model or queued for training.") : null,
        e.environment_claimed && e.environment_claimed !== e.environment ? el("div", { class: "msg warn" }, `The package says its environment is ${e.environment_claimed}, which this Lab does not know; it is shown with the default environment's labels.`) : null,
        e.notes ? el("div", { class: "hint" }, `Notes from exporter: ${e.notes}`) : null,
        toolbar(e),
        runOf(e) ? el("div", { class: "hint lib-runnote" }, "Training progress, evaluation results, learning curves, checkpoint performance and capability selection of this model are on ",
            el("a", { href: runUrl(e) }, "Runs › Training stats"), ".") : null,
        el("div", { class: "acc-list lib-accs" }, ...[
            acc("policy", "Policy and capabilities", e.classification ? modelClassLabel(e.classification) : null, policyBody(e)),
            acc("config", "Configuration", e.config ? `${e.config.reward?.objective ?? "?"} · ${fmt.steps(e.config.train?.total_timesteps)} steps · seed ${e.config.train?.seed ?? "?"}` : "not available", configBody(e)),
            acc("verify", "Verification", el("span", { class: `badge ${levelBadge(e.config_status.level)}` }, e.config_status.label), verificationBody(e)),
            recorded ? acc("results", "Recorded training and evaluation", recorded.meta, recorded.body) : null,
            e.source === "local" ? acc("weakness", "Policy weakness analysis", el("span", { id: "wk-meta" }, "failure evidence"), weaknessBody(e)) : null,
            acc("artifacts", "Artifacts and references", `${(e.artifacts.files || []).length} files · ${e.replays.length} replay${e.replays.length === 1 ? "" : "s"}`, artifactsBody(e)),
            acc("provenance", "Provenance", e.provenance.git_commit ? `commit ${String(e.provenance.git_commit).slice(0, 10)}` : null, provenanceBody(e)),
        ].filter(Boolean))].filter(Boolean));
    if (selectedReplay) box.querySelector(`[data-replay="${CSS.escape(selectedReplay)}"]`)?.scrollIntoView({ block: "center" });
    if (OPEN.has("results")) drawCharts(e);
}

// -- actions: one compact toolbar. An action that does not apply stays visible, disabled, with the reason as its tooltip.

function tbLink(label, href, opts = {}) {
    return el("a", { class: `btn${opts.primary ? " primary-link" : ""}`, href, title: opts.title || null, id: opts.id || null,
                     target: opts.blank ? "_blank" : null, rel: opts.blank ? "noopener" : null, download: opts.download ? "" : null }, label);
}
function tbOff(label, why, id) {
    return el("span", { class: "tb-off", title: why, tabindex: 0, role: "note", "aria-label": `${label}: ${why}`, id: id || null },
              el("span", { class: "btn disabled", "aria-disabled": "true" }, label));
}
function tbGroup(name, ...items) { return el("div", { class: "tb-group", role: "group", "aria-label": name }, el("span", { class: "tb-name" }, name), ...items.filter(Boolean)); }

function toolbar(e) {
    const replay = e.replays.find((r) => r.file === selectedReplay) || e.replays[0];
    const ma = e.actions || {};
    const rec = ma.record_replay || { ok: false, why: "unavailable" };
    const unsup = e.config_status.unsupported_sections || [];
    const unsupWhy = `The configuration has sections (${unsup.join(", ")}) written by a different SkillForge version; the training form cannot reproduce it. You can still download and inspect the configuration.`;
    const loadQ = (budget) => `/experiments.html?load=${encodeURIComponent(e.id)}${replay ? "&replay=" + encodeURIComponent(replay.file) : ""}&budget=${budget}`;

    const analyse = tbGroup("Analyse",
        runOf(e) ? tbLink("View run", runUrl(e), { primary: true, id: "view-run", title: "Progress, evaluations, learning curves, checkpoints and capability use: Runs › Training stats" })
                 : tbOff("View run", noRunReason(e), "view-run"),
        tbLink("Compare", `/compare.html?runs=${encodeURIComponent(compareKey(e))}`,
            { title: e.artifacts.evaluation_history ? "Open in Compare: has evaluation history, so curves and results are comparable" : "Open in Compare: no evaluation history, so Compare shows settings and individual replays only" }),
        replay ? tbLink("Watch replay", replay.url, { blank: true, title: `Open in the replay viewer: ${replay.title}` })
               : tbOff("Watch replay", "No replay is recorded for this model. Record a new replay from a model with weights."),
        rec.ok ? tbLink("Record a new replay", `/replay.html?tab=record&run=${encodeURIComponent(e.name)}`, { title: "Opens Replay › Record replay for this run's model (skillforge.replay record)" })
               : tbOff("Record a new replay", rec.why),
        (() => { const w = weaknessEligibility(e);
                 return w.ok ? el("a", { class: "btn", href: "#weakness", id: "analyze-weaknesses", onclick: (ev) => { ev.preventDefault(); openWeakness(); },
                                         title: "Measure this policy's weaknesses (failure evidence for failure-driven discovery): Policy weakness analysis, below" }, "Analyze weaknesses")
                             : tbOff("Analyze weaknesses", w.why, "analyze-weaknesses"); })());

    const opts = replay?.budget_options || e.budget_options || [];
    // a model trained from train.init_model weights retrains from those same weights (its configuration names them), not from scratch
    const fromInit = !!(e.lineage?.parent_run || e.lineage?.stage_count > 1);
    const newModel = fromInit ? "a new run initialized from the original run's recorded initialization weights (not this model's own final weights)" : "a new model from scratch";
    let retrain;
    if (unsup.length) retrain = tbOff("Retrain with these settings", unsupWhy);
    else if (!e.has_config || !opts.length) retrain = tbOff("Retrain with these settings", "Needs the model's configuration; model weights are not needed.");
    else if (opts.length === 1) retrain = tbLink("Retrain with these settings", loadQ(opts[0].key), { title: `${opts[0].label}. Trains ${newModel}; nothing is queued until you add it.${opts[0].note ? " " + opts[0].note : ""}` });
    else {
        const sel = el("select", { "aria-label": "training budget for the retrain", title: "Training budget" }, opts.map((o) => el("option", { value: o.key, title: o.note || "" }, o.label)));
        const go = tbLink("Retrain", loadQ(opts[0].key), { title: `Retrain with these settings: trains ${newModel} with the chosen budget; nothing is queued until you add it` });
        sel.addEventListener("change", () => { go.href = loadQ(sel.value); });
        retrain = el("span", { class: "tb-combo" }, sel, go);
    }
    const reuse = tbGroup("Reuse",
        unsup.length ? tbOff("Load settings", unsupWhy)
            : e.has_config ? tbLink("Load settings", loadQ("original"), { title: "Load settings into the Lab: fills the training form with every recoverable setting. Nothing is queued." })
            : tbOff("Load settings", "This model has no configuration (config.json is missing)."),
        retrain);

    const ev = ma.evaluate || { ok: false, why: "unavailable" };
    let evaluate;
    if (ev.ok) {
        const ck = el("select", { "aria-label": "model to evaluate" }, e.artifacts.model ? el("option", { value: "final" }, "final model") : null,
            e.artifacts.checkpoints.map((c) => el("option", { value: c }, `checkpoint ${fmt.steps(c)}`)));
        const btn = el("button", { class: "small", type: "button", title: "Evaluate a trained model: runs python -m skillforge.evaluate on the frozen evaluation suites" }, "Evaluate");
        btn.addEventListener("click", async () => {
            const status = $("eval-status");
            try { const job = await api("evaluate", { run: e.name, checkpoint: ck.value, progress: true }); status.textContent = `Queued evaluation job ${job.id}. Follow progress on Evaluation or in the Lab terminal.`; }
            catch (err) { status.textContent = err.message; }
        });
        const extLink = tbLink("Extended…", `/evaluation.html?run=${encodeURIComponent(e.name)}`, { title: "Open Evaluation page to run an extended episode-limit evaluation (10k / 25k / 50k / custom)" });
        evaluate = el("span", { class: "tb-combo" }, ck, btn, extLink);
    } else evaluate = tbOff("Evaluate", `Evaluate a trained model: ${ev.why}`);

    const hasModel = e.artifacts.model || e.artifacts.checkpoints.length > 0;
    const hasEvals = (e.artifacts.files || []).some((f) => f.name === "evals.jsonl") || (e.artifacts.standalone_evaluations || 0) > 0;
    const hasCaps = !!(e.hybrid?.enabled || e.shared_capabilities);
    const incl = el("input", { type: "checkbox", class: "switch", role: "switch", id: "incl-models", disabled: !hasModel });
    const inclEvals = el("input", { type: "checkbox", class: "switch", role: "switch", id: "incl-evals", disabled: !hasEvals });
    const inclCaps = el("input", { type: "checkbox", class: "switch", role: "switch", id: "incl-caps", checked: hasCaps, disabled: !hasCaps });
    const exportLink = el("a", { class: "btn primary-link", href: "#" }, "Export package (.zip)");
    exportLink.addEventListener("click", () => { exportLink.href = `/api/library/export?id=${encodeURIComponent(e.id)}&models=${incl.checked ? 1 : 0}&evals=${inclEvals.checked ? 1 : 0}&caps=${inclCaps.checked ? 1 : 0}`; });
    const exportBox = el("details", { class: "tb-menu" }, el("summary", { class: "btn", title: "Export model package: configuration, summaries, evaluation history, replays, provenance and hashes; weights optional" }, "Export model package"),
        el("div", { class: "tb-pop" },
            el("label", { class: "inline" }, incl, hasModel ? "include model weights and checkpoints (large)" : "no model weights to include"),
            el("label", { class: "inline" }, inclEvals, hasEvals ? "include full evaluation records (evals.jsonl)" : "no evaluation records to include"),
            el("label", { class: "inline" }, inclCaps, hasCaps ? "include the capability set and skill sources (inert on import)" : "no capability set (standard model)"),
            el("div", { class: "hint" }, "Lightweight by default: configuration, summaries, evaluation history, replays, provenance, hashes."), exportLink));
    const files = tbGroup("Files",
        e.has_config ? tbLink("Download configuration", `/api/library/config?id=${encodeURIComponent(e.id)}`, { download: true, title: "config.json: the complete resolved configuration" })
                     : tbOff("Download configuration", "No configuration available."),
        exportBox);
    return el("div", { class: "lib-toolbar", id: "lib-toolbar" }, analyse, reuse, tbGroup("Evaluate", evaluate), files, el("div", { class: "hint tb-status", id: "eval-status" }));
}

// -- policy weakness analysis (failure evidence for failure-driven discovery)
// The trained policy plays matched games beside the pathfinding controller; its deaths, death circumstances, situation table and a ranked list of
// objective pairs are written to an evidence file (`python -m skillforge.discovery evidence`). It reuses the Discovery endpoints and queue:
// /api/discovery/tool-plan (command preview), /api/discovery/tool (a job of kind "evidence" on the discovery queue), /api/discovery/options
// (the evidence files, each with its source run and checkpoint) and /api/state. Discovery selects a file with ?evidence=<file>.

function weaknessEligibility(e) {
    if (e.source !== "local") return { ok: false, why: "Needs a local run with model weights: failure evidence is measured by playing the trained model." };
    if ((e.classification?.policy ?? "standard") !== "standard")
        return { ok: false, why: `${modelClassLabel(e.classification)}: failure evidence is measured from a Standard PPO policy (five primitive actions), so this model cannot be analysed.` };
    if (!(e.artifacts.model || e.artifacts.checkpoints.length)) return { ok: false, why: `runs/${e.name} has no model.zip or checkpoints yet.` };
    return { ok: true };
}

function openWeakness() {
    OPEN.add("weakness");
    const d = document.querySelector('#detail details.acc[data-acc="weakness"]');
    if (!d) return;
    d.open = true;
    d.scrollIntoView({ behavior: "smooth", block: "start" });
}

let EVIDENCE = null;                       // /api/discovery/options evidence rows (null until loaded)
async function loadEvidence(force) {
    if (EVIDENCE && !force) return EVIDENCE;
    try { EVIDENCE = (await api("discovery/options?models=0")).evidence || []; } catch { EVIDENCE = EVIDENCE || []; }
    return EVIDENCE;
}
const evCk = (c) => (c === null || c === undefined || c === "" || c === "final" ? "final" : String(c));
const evCkLabel = (c, e) => (evCk(c) === "final" ? `final model${e?.timesteps_done ? ` (${fmt.steps(e.timesteps_done)})` : ""}` : `checkpoint ${fmt.steps(Number(c))}`);
const discoveryWith = (file) => `/discovery.html?evidence=${encodeURIComponent(file)}`;

function weaknessBody(e) {
    const w = weaknessEligibility(e);
    const intro = el("div", { class: "hint" }, "Measures where this policy fails and writes it to a failure evidence file for failure-driven discovery. This model is the ",
        el("b", {}, "evidence source policy"), ": its weaknesses inform which objectives Discovery's curriculum agent chooses. It is not the capability evaluation baseline (set by the "
        + "discovery evaluation protocol) and does not decide which PPO model is trained later with the discovered capabilities. Plays games with the model; no LLM is used.");
    const list = el("div", { id: "wk-evidence" }, el("div", { class: "hint" }, "Loading evidence files…"));
    const jobs = el("div", { id: "wk-jobs" });
    if (!w.ok) {
        const box = el("div", {}, el("div", { class: "msg info" }, w.why), intro, sub("Evidence of this model", list));
        renderEvidence(e, list, null);
        return box;
    }
    const ck = el("select", { id: "wk-ck", "aria-label": "model to analyse" }, e.artifacts.model ? el("option", { value: "final" }, evCkLabel("final", e)) : null,
        [...e.artifacts.checkpoints].sort((a, b) => b - a).map((c) => el("option", { value: String(c) }, evCkLabel(c))));
    const games = el("input", { type: "number", id: "wk-games", min: 1, max: 1000, value: 40 });
    const cmd = el("div", { class: "cmd", id: "wk-command" }, el("button", { type: "button", onclick: () => copyText(cmd.querySelector("span").textContent) }, "Copy"), el("span"));
    const msg = el("div", { id: "wk-msg" });
    const go = el("button", { class: "primary", type: "button", id: "wk-queue", disabled: true }, "Add evidence build to queue");
    const body = () => ({ tool: "evidence", run: e.name, checkpoint: ck.value === "final" ? "" : ck.value, games: games.value });
    let timer = null;
    const plan = () => {
        clearTimeout(timer);
        timer = setTimeout(async () => {
            msg.replaceChildren();
            try { const p = await api("discovery/tool-plan", body()); cmd.querySelector("span").textContent = p.command; go.disabled = false; }
            catch (err) {
                cmd.querySelector("span").textContent = ""; go.disabled = true;
                const have = (EVIDENCE || []).find((x) => x.source?.run === e.name && evCk(x.source?.checkpoint) === ck.value);
                msg.append(el("div", { class: "msg bad" }, err.message, have ? [" ", el("a", { href: discoveryWith(have.file) }, "Open the existing evidence in Discovery")] : null));
            }
            renderEvidence(e, list, ck.value);
        }, 200);
    };
    ck.addEventListener("input", plan);
    games.addEventListener("input", plan);
    go.addEventListener("click", async () => {
        go.disabled = true;
        try { const j = await api("discovery/tool", body()); toast(`Queued evidence build for ${j.name}`); }
        catch (err) { msg.replaceChildren(el("div", { class: "msg bad" }, err.message)); }
        refreshWeaknessJobs(e, true);
        plan();
    });
    loadEvidence().then(() => plan());
    setTimeout(() => refreshWeaknessJobs(e, true));               // once the section is on the page
    return el("div", { class: "wk" }, intro,
        sub("Measure weaknesses",
            el("div", { class: "row wk-row" },
                el("label", { class: "field" }, el("span", { class: "lbl" }, "Model"), ck),
                el("label", { class: "field", style: "flex:0 0 120px" }, el("span", { class: "lbl" }, "Games ", el("small", {}, "1 to 1000")), games)),
            el("div", { class: "hint" }, "Evidence from a checkpoint measures that point of training. An existing evidence file is never overwritten."),
            msg, el("div", { class: "hint" }, "Command (runs from the repo root):"), cmd,
            el("div", { class: "actions" }, go, el("span", { class: "hint" }, "Runs on the discovery queue (a few minutes)."))),
        sub("Evidence builds", jobs),
        sub("Evidence of this model", list));
}

// the evidence files whose source policy is this run, newest checkpoint first; the row of the chosen model is highlighted
async function renderEvidence(e, host, current) {
    const rows = (await loadEvidence()).filter((x) => x.source?.run === e.name);
    if (!host.isConnected) return;                                 // another model was opened meanwhile
    const meta = document.getElementById("wk-meta");
    if (meta) meta.textContent = rows.length ? `${rows.length} evidence file${rows.length === 1 ? "" : "s"}` : "no evidence yet";
    if (!rows.length) { host.replaceChildren(el("div", { class: "empty" }, "No failure evidence of this model yet.")); return; }
    const order = (x) => (evCk(x.source.checkpoint) === "final" ? Infinity : Number(x.source.checkpoint));
    rows.sort((a, b) => order(b) - order(a));
    host.replaceChildren(el("div", { class: "table-wrap" }, el("table", { class: "data compact" },
        el("thead", {}, el("tr", {}, ["model", "games", "seed", "objectives ranked", "file", ""].map((h) => el("th", {}, h)))),
        el("tbody", {}, rows.map((x) => el("tr", { class: current && evCk(x.source.checkpoint) === current ? "sel" : "" },
            el("td", {}, evCkLabel(x.source.checkpoint, e)), el("td", { class: "num" }, x.games ?? "—"), el("td", { class: "num" }, x.seed ?? "—"),
            el("td", {}, x.ranked ? "yes" : "no"), el("td", { class: "mono" }, x.file),
            el("td", {}, el("a", { class: "btn small", href: discoveryWith(x.file), title: "Open Discovery with the failure-driven methodology and this evidence file selected; nothing is queued" }, "Open in Discovery"))))))));
}

// this run's evidence jobs on the discovery queue; a finished one reloads the evidence list
const wkSeen = new Map();
let wkSig = null, wkHost = null;
async function refreshWeaknessJobs(e, force) {
    const host = document.getElementById("wk-jobs");
    if (!host || shown !== e) return;
    let st;
    try { st = await api("state"); window.SFShell?.state(st); } catch { return; }
    const jobs = (st.discovery_jobs || []).filter((j) => j.kind === "evidence" && j.info?.run === e.name).sort((a, b) => b.id - a.id);
    let finished = false;
    for (const j of jobs) { if (wkSeen.has(j.id) && wkSeen.get(j.id) !== j.status && j.status === "done") finished = true; wkSeen.set(j.id, j.status); }
    const sig = JSON.stringify(jobs.map((j) => [j.id, j.status, (j.log_tail || []).slice(-1)[0]])) + (jobs.some((j) => j.status === "running") ? Math.floor(Date.now() / 3000) : "");
    if (finished) { await loadEvidence(true); const ck = document.getElementById("wk-ck"); renderEvidence(e, document.getElementById("wk-evidence"), ck ? ck.value : null); ck?.dispatchEvent(new Event("input")); }
    if (sig === wkSig && host === wkHost && !force) return;
    wkSig = sig; wkHost = host;
    const act = async (j, a) => { try { await api(`jobs/${j.id}/${a}`, {}); } catch (err) { toast(err.message); } refreshWeaknessJobs(e, true); };
    host.replaceChildren(...(jobs.length ? jobs.map((j) => {
        const i = j.info || {}, file = i.out || i.written;
        const actions = [terminalButton({ job: j.id })];
        if (j.status === "running") { const b = el("button", { class: "small danger", type: "button" }, "Cancel"); armedClick(b, () => act(j, "stop")); actions.push(b); }
        else {
            if (j.status === "done" && file) actions.unshift(el("a", { class: "btn small primary-link", href: discoveryWith(file) }, "Open in Discovery"));
            actions.push(el("button", { class: "small", type: "button", onclick: () => act(j, "remove") }, j.status === "queued" ? "Remove" : "Dismiss"));
        }
        const last = (j.log_tail || []).filter((l) => l.trim()).slice(-1)[0];
        const elapsed = j.started ? fmt.dur((j.finished || Date.now() / 1000) - j.started) : null;
        return el("div", { class: `job ${j.status}` },
            el("div", { class: "head" }, el("span", { class: `badge ${j.status}` }, j.status === "stopped" ? "cancelled" : j.status),
               el("span", { class: "name" }, evCkLabel(i.checkpoint, e)), el("span", { class: "meta" }, `${i.games ? i.games + " games · " : ""}${file || ""}${elapsed ? " · " + elapsed : ""}`),
               el("div", { class: "actions" }, actions)),
            j.status === "running" && last ? el("div", { class: "hint" }, last.trim().slice(0, 160)) : null,
            j.status === "failed" ? el("div", { class: "err" }, j.error || last || `exit code ${j.exit_code}`) : null);
    }) : [el("div", { class: "empty" }, "No evidence builds queued for this model.")]));
}
setInterval(() => { if (!document.hidden && shown && document.getElementById("wk-jobs")) refreshWeaknessJobs(shown); }, 2500);

// -- policy and capabilities

// The policy variant and what it can do, derived from the stored configuration and metadata (lab/model_class.py), never from the name.
function classBody(e) {
    const c = e.classification;
    if (!c) return el("div", { class: "empty" }, "Not classified: no configuration or metadata to classify from.");
    const obsLevel = { none: "none", availability: "availability bit per capability", skill: "availability and the primitive action each would play", outcomes: "availability, action and simulated outcomes" };
    return sub("Policy variant", el("div", { id: "model-class" }, modelClassBadge(c), " ", el("span", { class: "variant-obs-exec" }, modelClassObserveExecute(c))),
        kv([["Action space", c.action_space === "primitive" ? "primitive actions only (5)" : "primitive actions and capability actions"],
            ["Capability observations", c.observations?.capabilities ? `yes: ${obsLevel[c.observations.level] || c.observations.level}` : "no"],
            ["Capability execution", `${EXEC_LABEL[c.execution] || c.execution}${c.max_option_steps && c.execution === "multi_step" ? ` (options of up to ${c.max_option_steps} steps)` : ""}`],
            ["Maximum option duration", c.max_option_steps ? `${c.max_option_steps} step${c.max_option_steps === 1 ? "" : "s"}` : null],
            ["Learning algorithm", c.algorithm?.name], ["Derived from", (c.derived_from || []).join(", ") || "nothing recorded"]]));
}

// The capability set the model was trained with (an asset). How the policy used it is selection telemetry: on Runs for a local run, here otherwise.
function hybridBody(e) {
    const h = e.hybrid;
    if (!h) return null;
    const observedOnly = e.classification?.variant === "skill_aware";      // capabilities observed, never selected: there is no selection telemetry
    const cs = capsetOf(e.classification) || (h.manifest_hash ? CAPSETS[h.manifest_hash] : null);
    const setRow = h.enabled ? el("div", { class: "msg info", id: "model-capset" }, observedOnly ? "Capability set (observed, not executed): " : "Capability set (executed): ",
        cs ? el("a", { href: `/skills.html?set=${encodeURIComponent(cs.id)}`, title: "open the capability set in the Skill Library" }, cs.name)
           : el("b", {}, h.manifest_hash ? `not on this machine (${h.manifest_hash.slice(0, 12)})` : "not recorded"),
        cs ? ` · ${cs.skill_count} skill${cs.skill_count === 1 ? "" : "s"} · ${cs.production ? "production" : "non-production"} · ${cs.integrity.ok ? "integrity verified" : "integrity check failed"}` : "") : null;
    let usage = null;
    if (h.enabled && observedOnly) usage = el("div", { class: "hint" }, "Skill-aware PPO never selects or executes capabilities, so there is no skill usage to show.");
    else if (h.enabled && runOf(e)) usage = el("div", { class: "hint" }, "How the policy selected these skills, in training and at each evaluation: ",
        el("a", { href: runUrl(e) }, "Runs › Training stats › Capabilities"), ".");
    else if (h.enabled) {
        // no local run: the recorded selection telemetry stays here (the same answer and renderer Runs uses)
        usage = el("div", { class: "hint" }, "Loading skill usage…");
        api("skills/experiment?id=" + encodeURIComponent(e.id)).then((d) => renderExperimentSkills(usage, d)).catch((err) => usage.replaceChildren(el("span", { class: "na" }, `Skill usage unavailable: ${err.message}`)));
    }
    return sub(observedOnly ? "Capability set (observations only)" : "Capability set and skills", setRow,
        el("div", { class: "hint" }, "Recorded as stored in the run's config.json and meta.json."),
        e.shared_capabilities ? el("div", { class: "msg info" }, `This package carries the capability set ${(e.shared_capabilities.manifest_hash || "?").slice(0, 12)} and ` +
            `${e.shared_capabilities.skills.filter((s) => s.source).length} capability source(s) as inert data: they are shown for inspection and are never executed, ` +
            "registered or used for training here.") : null,
        kv([["Capability set", h.enabled ? "in use" : "not in use (the hybrid section is present with an empty set: a standard-model control)"], ["Capability set file", h.manifest], ["Capability set hash", h.manifest_hash], ["Library holding the skills", h.library], ["Allow non-production skills", h.allow_non_production === null || h.allow_non_production === undefined ? null : String(h.allow_non_production)],
            ["Skill API", h.api_version], ["Action space", h.action_space_size ? `${h.action_space_size} actions (${h.n_primitive} primitive)` : null],
            ["Steps per selection", h.steps_per_selection], ["Action mask", h.mask_mode], ["Timer features in observation", h.timer_features === null || h.timer_features === undefined ? null : String(h.timer_features)],
            ["Skill information", h.skill_information], ["Action map", h.action_map ? h.action_map.join(", ") : null]]),
        h.skills.length ? el("div", { class: "table-wrap" }, el("table", { class: "data compact", style: "margin-top:8px" }, el("thead", {}, el("tr", {}, ["skill", "version", "sha256"].map((x) => el("th", {}, x)))),
            el("tbody", {}, h.skills.map((s) => el("tr", {}, el("td", { class: "mono" }, s.skill_id), el("td", {}, s.version), el("td", { class: "mono" }, s.sha256)))))) : null,
        h.enabled ? el("h4", { style: "margin-top:14px" }, "Skills used and how the policy used them ", el("a", { class: "btn", href: "/skills.html" }, "Open the Skill Library")) : null, usage);
}

function policyBody(e) { return [classBody(e), hybridBody(e)]; }

// -- configuration and verification

function weightsTable(e) {
    if (!e.weights) return na();
    // the environment's core terms, then any optional term this run recorded (skillforge/rewards.py: recorded only when non-zero);
    // in a table-wrap so a long row of terms scrolls inside the panel instead of widening it
    const core = e.environment_info?.reward_terms || [];
    const terms = [...core, ...Object.keys(e.weights).filter((t) => !core.includes(t))];
    return el("div", { class: "table-wrap" }, el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, terms.map((t) => el("th", { class: "num" }, t)))),
        el("tbody", {}, el("tr", {}, terms.map((t) => el("td", { class: "num" }, fmt.value(e.weights[t])))))));
}

function suitesText(suites) {
    if (!Array.isArray(suites)) return null;
    return suites.map((s) => `${s.name}: ${s.deterministic ? "argmax" : "sampled"} actions, ${s.episodes} game${s.episodes === 1 ? "" : "s"}, no-op starts 0–${s.noop_max}`).join(" · ");
}

function configBody(e) {
    const c = e.config;
    if (!c) return el("div", { class: "empty" }, "No configuration is available for this model, so settings and hyperparameters cannot be shown.");
    const ppo = c.ppo || {};
    return [
        sub("Training", kv([
            ["Reward objective", c.reward?.objective], ["Reward weights", weightsTable(e)],
            ["Training budget", `${fmt.int(c.train?.total_timesteps)} timesteps`], ["Training seed", c.train?.seed],
            ["Algorithm", e.algorithm], ["Action masking", c.mask?.mode ?? "none (not recorded: older config)"],
            ["Reward normalization", c.normalize ? String(c.normalize.reward) : null],
            ["Parallel environments", c.train?.n_envs], ["Checkpoint frequency", c.train?.checkpoint_freq ? `${fmt.int(c.train.checkpoint_freq)} steps (not covered by any hash)` : null]])),
        sub("Hyperparameters", kv([
            ["Network architecture", c.policy ? JSON.stringify(c.policy.net_arch) : null],
            ["Learning hyperparameters", el("div", { class: "kv-list" }, Object.entries(ppo).map(([k, v]) => el("div", {}, el("code", {}, k), ` = ${fmt.value(v)}`)))]])),
        sub("Environment and evaluation", kv([
            ["Environment settings", c.env ? `frame_skip ${c.env.frame_skip} · max_episode_steps ${fmt.int(c.env.max_episode_steps)} · training no-op max ${c.env.noop_max}` : null],
            ["Observation", e.environment_info ? `${e.environment_info.observation.id}: ${e.environment_info.observation.description}` : null],
            ["Actions", e.environment_info?.actions?.join(", ")],
            ["Evaluation", c.eval ? `seed ${c.eval.seed} · every ${fmt.int(c.eval.freq)} steps · ${suitesText(c.eval.suites) || "suites unknown"}` : null]])),
    ];
}

function verificationBody(e) {
    const cs = e.config_status;
    const parts = [el("div", { class: `msg ${cs.level === "ok" ? "ok" : cs.level === "bad" ? "bad" : "warn"}` }, el("b", {}, cs.label), el("div", {}, cs.detail))];
    const row = (label, h) => el("tr", {}, el("td", {}, label), el("td", { class: "mono" }, h.stored || na("not stored")), el("td", { class: "mono" }, h.computed || na("not computable"), h.note ? el("div", { class: "hint", style: "white-space:normal;overflow-wrap:anywhere" }, h.note) : null),
        el("td", {}, el("span", { class: `badge ${h.status === "match" ? "done" : h.status === "mismatch" ? "failed" : "stopped"}` }, h.status.replace("_", " "))));
    parts.push(el("div", { class: "table-wrap" }, el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, el("th", {}, "hash"), el("th", {}, "stored (original)"), el("th", {}, "recomputed here"), el("th", {}, "result"))),
            el("tbody", {}, row("training_hash", cs.training_hash), row("eval_hash", cs.eval_hash)))),
        el("div", { class: "hint", style: "margin-top:6px" }, `A training hash covers ${cs.covers}`));
    const assumed = Object.entries(cs.assumed || {});
    if (assumed.length) parts.push(el("details", { class: "advanced" }, el("summary", {}, `${assumed.length} settings were taken from configs/default.toml, not from the original (reconstruction)`),
        kv(assumed.map(([k, v]) => [k, fmt.value(v)]))));
    if (cs.missing?.length) parts.push(el("div", { class: "msg warn" }, `Could not be recovered: ${cs.missing.join(", ")}`));
    if (cs.notes?.length) parts.push(el("ul", { class: "hint" }, cs.notes.map((n) => el("li", {}, n))));
    const rc = cs.reconstruction;
    if (rc) {
        const d = Object.entries(rc.differs_from_original || {});
        parts.push(el("div", { class: "hint" }, `Independent reconstruction from the replay metadata and configs/default.toml: training hash ${rc.training_hash_match ? "matches" : "does not match"}, evaluation hash ${rc.evaluation_hash_match ? "matches" : "does not match"}.` +
            (d.length ? ` It differs from the stored configuration only in settings outside the hashes: ${d.map(([k, v]) => `${k} (original ${fmt.value(v.original)}, default ${fmt.value(v.reconstructed)})`).join("; ")}.` : "")));
    }
    return parts;
}

// -- recorded training and evaluation, for a model with no local run (imported, bundled). The same files the package carries; nothing recomputed.

function recordedEvaluation(e) {
    const h = e.history, s = e.summary;
    const hasData = (h && h.rows.length) || s || e.progress_curve?.length;
    const last = h?.rows?.[h.rows.length - 1];
    const meta = !hasData ? "none recorded" : last ? `${h.rows.length} evaluation${h.rows.length === 1 ? "" : "s"} · latest at ${fmt.steps(last.timesteps)} steps` : "training log only";
    const parts = [];
    if (!hasData) {
        parts.push(el("div", { class: "empty" }, e.source === "bundled"
            ? "This bundled example is replay-only: it ships no training log or aggregate evaluation. Train it yourself with “Retrain with these settings” to get curves."
            : "No training progress or evaluation history is recorded for this model."));
        return { meta, body: parts };
    }
    parts.push(el("div", { class: "hint" }, "This model has no local training run, so its own recorded results are shown here (for a run trained here they are on Runs › Training stats)."));
    if (e.bundled_evaluation) {
        const b = e.bundled_evaluation;
        parts.push(el("div", { class: "msg info" }, `Copied from the original run's own files (${b.file}, ${fmt.num(b.bytes / 1024, 0)} KiB, ${b.records} checkpoint evaluations). Omitted: ${b.omitted.join("; ")}. Source files: ${Object.entries(b.source_files).map(([n, f]) => `${n} sha256 ${String(f.sha256).slice(0, 10)}`).join(", ")}.`));
    }
    if (e.training_budget) {
        const done = e.timesteps_done;
        parts.push(el("div", {}, `Progress: ${done !== null && done !== undefined ? fmt.int(done) : "unknown"} / ${fmt.int(e.training_budget)} timesteps (${STATUS_LABEL[e.status] || e.status})`),
            el("div", { class: "progress" }, el("div", { style: `width:${Math.min(100, 100 * (done || 0) / e.training_budget).toFixed(1)}%` })));
    }
    if (s) parts.push(kv([["Training duration", s.wall_seconds ? `${fmt.dur(s.wall_seconds)} (${fmt.dur(s.eval_seconds)} of it evaluating)` : null],
        ["Throughput", s.steps_per_second ? `${fmt.int(s.steps_per_second)} steps/s (${fmt.int(s.steps_per_second_excluding_eval)} excluding evaluation)` : null],
        ["Training episodes", s.training_episodes ? `${fmt.int(s.training_episodes.episodes)}, of which ${fmt.int(s.training_episodes.episodes_clearing_a_level)} cleared a level` : null],
        ["First training level clear", s.training_episodes ? (s.training_episodes.first_level_clear_timesteps ? `${fmt.int(s.training_episodes.first_level_clear_timesteps)} steps` : "never") : null]]));
    if (h && h.rows.length) {
        const suites = [...new Set(h.columns.filter((c) => c.endsWith("_completion_rate")).map((c) => c.replace(/_completion_rate$/, "")))];
        if (!suites.includes(evalSuite)) evalSuite = suites.includes("sto_fixed") ? "sto_fixed" : suites[0];
        const sel = el("select", { style: "width:auto", "aria-label": "evaluation protocol" }, suites.map((x) => el("option", { value: x, selected: x === evalSuite }, suiteLabel(x))));
        sel.addEventListener("change", () => { evalSuite = sel.value; loadDetail(); });
        parts.push(el("h4", {}, "Aggregate evaluation (all test games of a protocol, not single episodes)"), el("label", { class: "inline" }, "Evaluation ", sel));
        const p = `${evalSuite}_`;
        parts.push(el("div", { class: "hint" }, `Latest evaluation: ${last.label === "final" ? "final model" : "checkpoint"} at ${fmt.int(last.timesteps)} steps.`),
            kv([["Average score", `${fmt.int(last[p + "score"])} ± ${fmt.int(last[p + "score_std"])} (max ${fmt.int(last[p + "score_max"])})`],
                ["Level completion rate", fmt.pct(last[p + "completion_rate"], 0)], ["Levels cleared (mean)", fmt.num(last[p + "levels_cleared"], 2)],
                ["Survival (mean agent steps)", fmt.num(last[p + "steps"], 0)], ["Deaths per game (mean, of 3 lives)", fmt.num(last[p + "deaths"], 2)],
                ["Pellets collected", `${fmt.pct(last[p + "first_level_fraction"])} of level 1 on average (mean pellets per level ${fmt.num(last[p + "pellets_per_level"], 0)})`],
                ["Level completion time", last[p + "first_level_clear_ticks"] !== null && last[p + "first_level_clear_ticks"] !== undefined ? `${fmt.num(last[p + "first_level_clear_ticks"], 0)} game ticks (mean over games that cleared it)` : "no game cleared the level"]]));
        const checks = Object.entries(METRICS).map(([k, m]) => { const cb = el("input", { type: "checkbox", checked: chartMetrics.includes(k) });
            cb.addEventListener("change", () => { chartMetrics = Object.keys(METRICS).filter((x) => (x === k ? cb.checked : chartMetrics.includes(x))); drawCharts(e); }); return el("label", {}, cb, m.label); });
        parts.push(el("div", { class: "checks", style: "margin:8px 0" }, checks), el("div", { class: "charts", id: "eval-charts" }));
        parts.push(el("h4", {}, "Checkpoint performance"),
            el("div", { class: "table-wrap" }, el("table", { class: "data compact" },
                el("thead", {}, el("tr", {}, ["evaluated at", "completion", "pellet fraction", "score", "deaths"].map((x, i) => el("th", { class: i ? "num" : "" }, x)))),
                el("tbody", {}, h.rows.map((r) => el("tr", {}, el("td", {}, `${r.label === "final" ? "final · " : ""}${fmt.int(r.timesteps)}`),
                    el("td", { class: "num" }, fmt.pct(r[p + "completion_rate"], 0)), el("td", { class: "num" }, fmt.pct(r[p + "first_level_fraction"])),
                    el("td", { class: "num" }, fmt.int(r[p + "score"])), el("td", { class: "num" }, fmt.num(r[p + "deaths"], 2))))))));
    } else parts.push(el("div", { class: "hint" }, "No evaluation was recorded."));
    return { meta, body: parts };
}

function drawCharts(e) {
    const box = $("eval-charts");
    if (!box || !e.history) return;
    box.replaceChildren();
    for (const key of chartMetrics) {
        const m = METRICS[key], c = el("div");
        box.append(c);
        requestAnimationFrame(() => drawChart(c, { title: `${m.label} · ${evalSuite}`, sub: m.help, min: m.min, max: m.max, format: m.format, xMax: e.training_budget,
            series: [{ name: displayName(e), color: RUN_COLORS[0], points: historyPoints(e.history, `${evalSuite}_${key}`) }] }));
    }
}

// -- artifacts, replays and references

function replaysBlock(e) {
    const parts = [el("div", { class: "hint" }, "Each replay is one recorded episode. Replays were often chosen because they show interesting or successful play, so they are not typical of the model's average performance; use the aggregate evaluation for that.")];
    if (!e.replays.length) { parts.push(el("div", { class: "empty" }, "No replays are associated with this model.")); return sub("Replays (single episodes)", ...parts); }
    parts.push(el("div", { class: "table-wrap" }, el("table", { class: "data compact" },
        el("thead", {}, el("tr", {}, ["model", "suite", "episode", "replay score", "levels", "pellets", "deaths", "duration", ""].map((x) => el("th", {}, x)))),
        el("tbody", {}, e.replays.map((r) => { const o = r.outcome; return el("tr", { "data-replay": r.file, class: r.file === selectedReplay ? "sel" : "" },
            el("td", {}, `${r.checkpoint === "final" ? "final model" : "checkpoint " + fmt.int(r.checkpoint)}`, el("div", { class: "hint" }, r.timesteps ? `${fmt.int(r.timesteps)} steps` : ""),
                replayExperiment(r, e)),
            el("td", {}, `${r.suite ?? "?"}`, el("div", { class: "hint" }, r.deterministic === null || r.deterministic === undefined ? "" : r.deterministic ? "deterministic (argmax)" : "stochastic (sampled)")),
            el("td", {}, `${r.episode ?? "?"}`, el("div", { class: "hint" }, r.selected_by ? `selected by ${r.selected_by}` : "")),
            el("td", { class: "num" }, fmt.int(o.score)), el("td", {}, o.levels_cleared ? `${o.levels_cleared} (first in ${fmt.int(o.level_clear_ticks?.[0])} ticks)` : "0"),
            el("td", {}, `${fmt.int(o.pellets_total)} (${(o.pellets_per_level || []).join(", ")})`), el("td", {}, fmt.int(o.deaths)),
            el("td", {}, `${fmt.int(o.steps)} steps · ${fmt.int(o.game_ticks)} ticks`,
                r.extended_evaluation ? el("div", {}, el("span", { class: "badge running" }, `Extended · ${fmt.int(r.max_episode_steps)} max steps`)) : null,
                o.truncated ? el("div", { class: "hint" }, "truncated at step limit") : (o.terminated ? el("div", { class: "hint" }, "natural game over") : null)),
            el("td", {}, el("a", { class: "btn", href: r.url, target: "_blank", rel: "noopener", title: "Watch replay in the replay viewer" }, "Watch"))); })))));
    return sub("Replays (single episodes)", ...parts);
}

// the aggregate evaluation of the same model on the replay's suite, from the experiment's evaluation history
function aggregateFor(e, r) {
    const rows = e.history?.rows;
    if (!rows?.length || !r.suite) return null;
    const row = r.checkpoint === "final" ? rows.find((x) => x.label === "final") : rows.find((x) => x.label !== "final" && x.timesteps === r.checkpoint);
    if (!row) return null;
    const p = `${r.suite}_`, games = e.config?.eval?.suites?.find((s) => s.name === r.suite)?.episodes;
    return `aggregate for this model on ${r.suite}${games ? ` (${games} games` : " ("}, not this episode): completion ${fmt.pct(row[p + "completion_rate"], 0)}, score mean ${fmt.int(row[p + "score"])} ± ${fmt.int(row[p + "score_std"])} (max ${fmt.int(row[p + "score_max"])})`;
}

function replayExperiment(r, e) {
    const x = r.experiment;
    if (!x) {
        const agg = aggregateFor(e, r);
        return el("div", { class: "hint" },
            el("div", { title: "recorded before replays embedded their configuration; the Library uses the stored or reconstructed configuration instead" }, "legacy replay: no embedded training record"),
            agg ? el("div", {}, agg) : null);
    }
    const a = x.aggregate;
    return el("div", { class: "hint" },
        (x.lineage_status === "complete" && x.inherited_ppo_steps > 0 && x.cumulative_ppo_steps != null
            ? `Cumulative PPO: ${fmt.int(x.cumulative_ppo_steps)} steps (${fmt.int(x.inherited_ppo_steps)} inherited) · ` : "") +
        `Current run: ${fmt.int(x.trained_timesteps)} steps (budget ${fmt.int(x.requested_budget)})` +
        (x.lineage_status && x.lineage_status !== "complete" ? ` · Cumulative PPO: unknown (lineage ${x.lineage_status})` : ""),
        a ? el("div", {}, `aggregate for this model on ${a.suite} (${fmt.int(a.episodes)} games, not this episode): completion ${fmt.pct(a.completion_rate, 0)}, score ${fmt.int(a.score_mean)}`)
          : el("div", {}, x.aggregate_unavailable ? `no aggregate evaluation: ${x.aggregate_unavailable}` : "no aggregate evaluation embedded"),
        x.problems.length ? el("div", { class: "msg bad", style: "margin:4px 0" }, `embedded metadata problems: ${x.problems.join("; ")}`) : null,
        x.extensions.length ? el("div", {}, `extensions: ${x.extensions.join(", ")}`) : null);
}

function standaloneEvaluationsBlock(e) {
    const list = e.standalone_evaluations || [];
    if (!list.length) return null;
    const cfgLimit = e.max_episode_steps ?? e.config?.env?.max_episode_steps ?? null;
    const isExt = (ev) => {
        if (ev.extended_evaluation) return true;
        const eff = ev.max_episode_steps ?? ev.eval_protocol?.max_episode_steps;
        const base = ev.configured_max_episode_steps ?? cfgLimit;
        return eff != null && base != null && Number(eff) !== Number(base);
    };
    const labelOf = (ev) => {
        const ck = ev.label === "final" ? "final" : `ckpt ${ev.label}`;
        const eff = ev.max_episode_steps ?? ev.eval_protocol?.max_episode_steps ?? cfgLimit;
        const limitTag = isExt(ev) ? `Extended ${fmt.int(eff)} steps` : (eff != null ? `Default ${fmt.int(eff)} steps` : "");
        const partTag = ev.partial_evaluation ? ` · Partial ${(ev.selected_suites || Object.keys(ev.suites || {})).length}/${(ev.configured_suites || []).length || "?"} suites` : "";
        const sha = ev.model_provenance?.model_sha256 ? ` · sha ${String(ev.model_provenance.model_sha256).slice(0, 8)}` : "";
        const when = ev.created || ev.evaluation_id || ev.file;
        return `${ck}${limitTag ? ` · [${limitTag}${partTag}]` : ""} · ${when}${sha} (${ev.evaluation_id})`;
    };
    const fmtEndings = (sm) => {
        const eps = sm?.episodes;
        if (!eps) return "—";
        const trunc = sm.truncated_episodes ?? Math.round((sm.truncated_rate || 0) * eps);
        const nat = sm.natural_end_episodes ?? (eps - trunc);
        return `${nat} natural / ${trunc} truncated`;
    };
    const sel = el("select", { "aria-label": "Standalone evaluation record", style: "width:auto;max-width:100%" },
        list.map((ev, i) => el("option", { value: String(i) }, labelOf(ev))));
    const detail = el("div", { style: "margin-top:8px" });
    const show = () => {
        const ev = list[Number(sel.value)] || list[0];
        const mp = ev.model_provenance || {};
        const eff = ev.max_episode_steps ?? ev.eval_protocol?.max_episode_steps ?? cfgLimit;
        const base = ev.configured_max_episode_steps ?? cfgLimit;
        const ext = isExt(ev);
        const suiteRows = Object.entries(ev.suites || {}).map(([sname, sm]) => el("tr", {},
            el("td", {}, suiteLabel(sname)),
            el("td", { class: "num" }, sm.episodes ?? "—"),
            el("td", { class: "num" }, sm.score?.mean != null ? `${fmt.int(sm.score.mean)} ± ${fmt.int(sm.score.std ?? 0)}` : "—"),
            el("td", { class: "num" }, sm.levels_cleared?.mean != null ? fmt.num(sm.levels_cleared.mean, 2) : "—"),
            el("td", { class: "num" }, sm.steps?.mean != null ? `${fmt.int(sm.steps.mean)} / ${fmt.int(sm.steps.max ?? sm.steps.mean)}` : "—"),
            el("td", {}, fmtEndings(sm)),
            el("td", { class: "num" }, sm.completion_rate != null ? fmt.pct(sm.completion_rate, 0) : "—"),
            el("td", { class: "num" }, sm.deaths?.mean != null ? fmt.num(sm.deaths.mean, 2) : "—")));
        detail.replaceChildren(
            ext ? el("div", { class: "msg info", style: "margin-bottom:8px" },
                el("span", { class: "badge running", style: "margin-right:6px" }, `Extended evaluation · ${fmt.int(eff)} steps`),
                `Evaluated with a ${fmt.int(eff)}-step episode limit (model default: ${base != null ? fmt.int(base) : "?"} steps). Do not compare directly with evaluations using a different episode limit.`)
                : null,
            kv([
                ["Evaluation ID", el("span", { class: "mono" }, ev.evaluation_id)],
                ["File", el("span", { class: "mono" }, ev.file)],
                ["Episode step limit", eff != null ? [el("span", { class: ext ? "badge running" : "tag" }, ext ? `Extended · ${fmt.int(eff)} steps` : `Default · ${fmt.int(eff)} steps`), ext && base != null ? ` (model default: ${fmt.int(base)} steps)` : ""] : null],
                ["Selected suites", ev.partial_evaluation
                    ? [el("span", { class: "badge diag", style: "margin-right:6px" }, `Partial · ${(ev.selected_suites || []).length}/${(ev.configured_suites || []).length || "?"}`), (ev.selected_suites || Object.keys(ev.suites || {})).join(", "), " (unselected suites were not evaluated)"]
                    : (ev.selected_suites?.length ? `All (${ev.selected_suites.join(", ")})` : null)],
                ["Checkpoint / steps", `${ev.label}${ev.timesteps != null ? ` (${fmt.int(ev.timesteps)} steps)` : ""}`],
                ["Recorded", ev.created],
                ["Evaluation seed", ev.eval_protocol?.seed],
                ["Evaluation hash", ev.eval_hash ? el("span", { class: "mono" }, ev.eval_hash) : null],
                ["Model SHA-256", mp.model_sha256 ? el("span", { class: "mono" }, mp.model_sha256) : null],
            ]),
            suiteRows.length ? el("div", { class: "table-wrap", style: "margin-top:8px" }, el("table", { class: "data compact" },
                el("thead", {}, el("tr", {}, ["suite", "episodes", "score", "levels", "steps (mean / max)", "episode endings", "completion", "deaths"].map((h, i) => el("th", { class: (i >= 1 && i <= 4) || i >= 6 ? "num" : "" }, h)))),
                el("tbody", {}, suiteRows))) : null);
    };
    sel.addEventListener("change", show);
    show();
    const extCount = list.filter(isExt).length;
    const title = extCount ? `Standalone evaluations (${list.length} · ${extCount} extended)` : `Standalone evaluations (${list.length})`;
    return sub(title,
        el("label", { class: "inline" }, "Evaluation record ", sel), detail);
}

function artifactsBody(e) {
    const files = e.artifacts.files || [];
    const refs = e.replays.filter((r) => r.experiment?.references?.run).map((r) => [r.file, r.experiment.references]);
    const exportText = { default: "included in exports", optional: "optional in exports", "optional (weights)": "optional in exports (model weights)", "not exported": "not exported" };
    return [
        standaloneEvaluationsBlock(e),
        sub("Files", el("div", { class: "m" }, artifactTags(e.artifacts)),
            files.length ? el("div", { class: "table-wrap" }, el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, ["file", "kind", "size", "export"].map((h, i) => el("th", { class: i === 2 ? "num" : "" }, h)))),
                el("tbody", {}, files.map((f) => el("tr", {}, el("td", { class: "mono" }, f.name), el("td", {}, f.kind), el("td", { class: "num" }, `${fmt.num(f.bytes / 1024, 0)} KiB`), el("td", {}, exportText[f.export] || f.export))))))
                : el("div", { class: "empty" }, "No files are listed for this model.")),
        replaysBlock(e),
        refs.length ? sub("References", el("div", { class: "hint" }, "Replays reference the run that produced them (recorded when the replay was made; the files may not exist on this machine):"),
            ...refs.map(([file, r]) => el("div", { class: "hint mono" }, `${file}: run ${r.run}${r.model ? `, model ${r.model.file} (sha256 ${String(r.model.sha256).slice(0, 12)}, ${fmt.num(r.model.bytes / 1024, 0)} KiB)` : ""}`))) : null,
    ];
}

function provenanceBody(e) {
    const p = e.provenance, cs = e.config_status;
    const v = p.versions;
    const rows = [
        ["Display name", e.display_name], ["Auto display name", e.custom_name ? e.auto_display_name : null],
        ["Experiment ID", e.name], ["Original model name", p.original_name !== e.name ? p.original_name : null],
        ["Lifecycle status", e.lifecycle ? `${e.lifecycle.status}${e.lifecycle.stage ? ` (stage: ${e.lifecycle.stage})` : ""}${e.lifecycle.error ? ` — ${e.lifecycle.error}` : ""}` : null],
        ["Training hash", e.hashes.stored_training || e.hashes.training], ["Evaluation hash", e.hashes.stored_evaluation || e.hashes.evaluation],
        ["Repository commit", p.git_commit ? `${p.git_commit}${p.git_dirty ? " (working tree was modified)" : ""}` : null],
        ["Package versions", v ? Object.entries(v).map(([k, x]) => `${k} ${x}`).join(" · ") : null],
        ["Original configuration source", `${cs.kind}: ${cs.detail}`], ["Training started", p.started],
        ["Checkpoint", p.checkpoint ? `${p.checkpoint.checkpoint === "final" ? "final model" : fmt.int(p.checkpoint.checkpoint)} (${fmt.int(p.checkpoint.timesteps)} steps)` +
            (p.checkpoint.requested_budget ? `; trained ${fmt.int(p.checkpoint.trained_timesteps)} of ${fmt.int(p.checkpoint.requested_budget)} requested` : "") : null],
        ["Environment and engine", p.engine ? `frame_skip ${p.engine.frame_skip} · max_episode_steps ${fmt.int(p.engine.max_episode_steps)} · engine source ${(p.engine.engine_source_sha256 || "?").slice(0, 12)} · native library ${(p.engine.native_library_sha256 || "?").slice(0, 12)}` : (p.native_library_sha256 ? `native library ${p.native_library_sha256.slice(0, 12)}` : null)],
        ["Exported", p.export ? `${p.export.exported_at || "?"} from ${p.export.id || "?"} (${p.export.source || "?"}) by ${p.export.exporter || "?"}` : null],
        ["Imported", p.import ? `${p.import.imported_at} · package sha256 ${p.import.package_sha256?.slice(0, 16)}… · ${p.import.includes_model_weights ? "includes" : "no"} model weights` : null],
        ["Location", e.folder],
    ];
    const nameInput = el("input", { type: "text", maxlength: 100, value: e.custom_name || "", placeholder: e.auto_display_name || "optional custom display name", spellcheck: "false", style: "min-width:220px;flex:1 1 220px;" });
    const saveBtn = el("button", { type: "button", class: "btn" }, "Save name");
    const clearBtn = e.custom_name ? el("button", { type: "button", class: "btn" }, "Reset auto") : null;
    const nameMsg = el("span", { class: "hint" });
    const saveName = async (val) => {
        saveBtn.disabled = true;
        if (clearBtn) clearBtn.disabled = true;
        try {
            await api("library/name", { id: e.id, name: val });
            await load();
            await loadDetail();
        } catch (err) {
            nameMsg.textContent = err.message;
        } finally {
            saveBtn.disabled = false;
            if (clearBtn) clearBtn.disabled = false;
        }
    };
    saveBtn.addEventListener("click", () => saveName(nameInput.value.trim()));
    if (clearBtn) clearBtn.addEventListener("click", () => saveName(""));
    const nameEditor = el("div", { class: "row", style: "gap:8px;align-items:center;margin-top:8px;flex-wrap:wrap;" },
        el("span", { class: "hint" }, "Custom display name:"), nameInput, saveBtn, clearBtn, nameMsg);
    const parts = [kv(rows), nameEditor];
    const pipe = e.pipeline;
    if (pipe && typeof pipe === "object") {
        const presentList = Object.values(pipe.present_artifacts || {});
        const pipeRows = [
            ["Demonstrations", pipe.demos_pairs != null ? `${fmt.int(pipe.demos_pairs)} pairs${pipe.demos_validation_pairs != null ? ` (${fmt.int(pipe.demos_validation_pairs)} validation)` : ""}${pipe.demos_reused ? " · reused" : ""}` : null],
            ["BC samples (separate)", pipe.bc_samples != null ? `${fmt.int(pipe.bc_samples)} samples${pipe.bc_validation_samples != null ? ` (${fmt.int(pipe.bc_validation_samples)} validation)` : ""} · never counted as PPO steps` : null],
            ["Selected BC epoch", pipe.bc_best_epoch != null ? `epoch ${pipe.bc_best_epoch}${pipe.bc_epochs ? ` of ${pipe.bc_epochs}` : ""}` : null],
            ["BC validation accuracy", pipe.bc_val_acc != null ? `${(100 * pipe.bc_val_acc).toFixed(1)}% joint${pipe.bc_val_acc5 != null ? ` · ${(100 * pipe.bc_val_acc5).toFixed(1)}% primitive` : ""}` : null],
            ["BC validation loss", pipe.bc_val_nll != null ? `${pipe.bc_val_nll} joint NLL${pipe.bc_val_nll5 != null ? ` · ${pipe.bc_val_nll5} primitive NLL` : ""}` : null],
            ["Teacher", pipe.teacher ? `${pipe.teacher.strategy || "priority"}${pipe.teacher.priority_labels?.length ? ` (${pipe.teacher.priority_labels.join(" > ")} > planner)` : ""}` : null],
            ["Intermediate artifacts", presentList.length ? presentList.join(", ") : null],
        ];
        parts.push(sub("Behaviour cloning → PPO pipeline", kv(pipeRows)));
    }
    const lin = e.lineage;
    if (lin && typeof lin === "object") {
        const parent = lin.parent;
        const bc = lin.behaviour_cloning || {};
        const sim = lin.predictive_simulation;
        const linRows = [
            ["Lineage status", `${lin.status || "unknown"}${lin.reconstructed ? " (reconstructed from verified disk artifacts)" : " (recorded)"}`],
            ["Cumulative PPO", lin.cumulative_ppo_steps != null ? `${fmt.int(lin.cumulative_ppo_steps)} steps` : (lin.status && lin.status !== "complete" ? `unknown (lineage ${lin.status})` : "unknown")],
            ["Current run", lin.current_ppo_steps != null ? `${fmt.int(lin.current_ppo_steps)} steps` : "not finished / unknown"],
            ["Inherited PPO", lin.inherited_ppo_steps != null ? `${fmt.int(lin.inherited_ppo_steps)} steps` : "unknown"],
            ["Parent run & checkpoint", parent ? `${parent.source_run || "unknown"} (${parent.source_checkpoint === "final" ? "final" : parent.source_checkpoint != null ? "checkpoint " + fmt.int(parent.source_checkpoint) : "unknown"})${parent.via_artifact ? ` via ${parent.via_artifact}` : ""}` : "none (trained from scratch)"],
            ["Behaviour cloning (separate)", bc.stages ? `${bc.stages} stage${bc.stages === 1 ? "" : "s"} · ${bc.total_samples != null ? fmt.int(bc.total_samples) + " samples" : "sample count unknown"} (never counted as PPO env steps)` : "none"],
            ["Predictive simulation (separate)", sim ? `${sim.uses_predictive_capabilities ? "active" : "none"}${sim.current_run_mean_interpreter_steps != null ? ` · ${fmt.num(sim.current_run_mean_interpreter_steps, 1)} mean interpreter steps/decision` : ""} (inference-time only, not PPO env steps)` : null],
            ["Capabilities & origins", lin.capabilities?.length ? lin.capabilities.map((c) => `[${c.action_index}] ${c.skill_id}@v${c.version}${c.name ? ` (${c.name})` : ""} [${c.origin || "unknown"}]`).join(" · ") : null],
        ];
        const block = [kv(linRows)];
        if (lin.unknown_reasons?.length) {
            block.push(el("div", { class: "msg warn", style: "margin-top:6px" }, `Unverified lineage details: ${lin.unknown_reasons.join("; ")}`));
        }
        if (Array.isArray(lin.stages) && lin.stages.length) {
            block.push(el("div", { class: "table-wrap", style: "margin-top:8px" }, el("table", { class: "data compact" },
                el("thead", {}, el("tr", {}, ["#", "Stage", "Run / Artifact", "Checkpoint", "PPO steps", "BC samples", "Actions", "Capabilities (origin)"].map((h, i) => el("th", { class: i === 4 || i === 5 || i === 6 ? "num" : "" }, h)))),
                el("tbody", {}, lin.stages.map((st, idx) => el("tr", {},
                    el("td", {}, String(idx + 1)),
                    el("td", {}, st.kind || "unknown"),
                    el("td", { class: "mono" }, st.run || st.artifact || "—"),
                    el("td", {}, st.checkpoint === "final" ? "final" : st.checkpoint != null ? fmt.int(st.checkpoint) : "—"),
                    el("td", { class: "num" }, st.ppo_steps != null ? fmt.int(st.ppo_steps) : "unknown"),
                    el("td", { class: "num" }, st.bc_samples != null ? fmt.int(st.bc_samples) : "—"),
                    el("td", { class: "num" }, st.from_actions && st.to_actions ? `${st.from_actions}→${st.to_actions}` : (st.action_space != null ? String(st.action_space) : "—")),
                    el("td", { class: "hint" }, st.capabilities?.length ? st.capabilities.map((c) => `${c.skill_id}@v${c.version} (${c.origin || "unknown"})`).join(", ") : "—")))))));
        }
        parts.push(sub("Training lineage", ...block));
    }
    if (p.unavailable?.length) parts.push(el("div", { class: "hint", style: "margin-top:6px" }, `Not available for this experiment: ${p.unavailable.join(", ")}.`));
    return parts;
}

// ---- import ----------------------------------------------------------------------------------------------------

async function importFile(file) {
    const msg = $("import-msg");
    msg.replaceChildren(el("div", { class: "msg info" }, `Importing ${file.name}…`));
    try {
        const res = await fetch("/api/library/import", { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: await file.arrayBuffer() });
        const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        msg.replaceChildren(el("div", { class: "msg ok" }, `Imported as ${data.id}. Nothing was run, loaded or queued.`,
            data.warnings?.length ? el("ul", {}, data.warnings.map((w) => el("li", {}, w))) : null));
        await load();
        tab = "imported";
        renderTabs();
        await select(data.id, null);
    } catch (e) { msg.replaceChildren(el("div", { class: "msg bad" }, `Import failed, nothing was stored: ${e.message}`)); }
}

// ---- start -----------------------------------------------------------------------------------------------------

function setLabel(h) {
    const cs = h.manifest_hash ? CAPSETS[h.manifest_hash] : null;
    return cs ? cs.name : h.manifest_hash ? `${h.manifest_hash.slice(0, 8)} (not on this machine)` : "not recorded";
}

async function loadCapsets() {
    try {
        const sets = (await api("capsets")).sets;
        CAPSETS = Object.fromEntries(sets.map((s) => [s.manifest_hash, s]));
        CAPSET_BY_FILE = {};
        for (const s of sets) { const b = fileBase(s.file); CAPSET_BY_FILE[b] = b in CAPSET_BY_FILE ? null : s; }       // two sets with one file name: ambiguous, not guessed
        for (const b of Object.keys(CAPSET_BY_FILE)) if (CAPSET_BY_FILE[b] === null) delete CAPSET_BY_FILE[b];
    } catch { CAPSETS = {}; CAPSET_BY_FILE = {}; }
}

// the runs the Runs page lists (same filter as runs.js: a configuration, training now, or persisted lifecycle), for View run
async function loadRunNames() {
    try { RUN_NAMES = new Set((await api("runs")).runs.filter((r) => r.has_config !== false || r.status === "running" || !!r.lifecycle).map((r) => r.name)); }
    catch { RUN_NAMES = new Set(); }
}

async function load() {
    await Promise.all([loadCapsets(), loadRunNames()]);
    try { const d = await api("library"); ENTRIES = d.entries; $("server-status").textContent = d.problems?.length ? `${d.problems.length} problem(s) reading the library` : ""; }
    catch { $("server-status").textContent = "server not reachable"; return; }
    renderFilters();
    renderTabs();
    renderList();
    renderCompareButton();
}

for (const id of ["f-search", "f-env", "f-objective", "f-budget", "f-seed", "f-status", "f-artifact", "f-algo", "f-policy", "f-exec", "f-capset", "f-maxopt"]) $(id).addEventListener("input", renderList);
$("clear-filters").addEventListener("click", () => {
    for (const id of ["f-search", "f-env", "f-objective", "f-budget", "f-seed", "f-status", "f-artifact", "f-algo", "f-policy", "f-exec", "f-capset", "f-maxopt"]) $(id).value = "";
    tab = "all"; renderTabs(); renderList();
});
$("import-btn").addEventListener("click", () => $("import-file").click());
$("import-file").addEventListener("change", (ev) => { const f = ev.target.files[0]; ev.target.value = ""; if (f) importFile(f); });

renderFilters();            // the policy variants and execution modes are listed before (and without) any model
load().then(() => {
    const id = params.get("id");
    // ?analyze=1 (Training, Overview, Discovery's old ?policy= links): open the model's Policy weakness analysis
    if (id && ENTRIES.some((e) => e.id === id)) select(id, params.get("replay")).then(() => { if (params.get("analyze") === "1") openWeakness(); });
    else if (id) $("detail").replaceChildren(el("div", { class: "msg bad" }, `No model ${id}.`));
});
setInterval(async () => {
    if (!ENTRIES.some((e) => e.status === "running")) return;
    await load();
    if (selectedId && ENTRIES.find((e) => e.id === selectedId)?.status === "running") loadDetail();
}, 8000);
