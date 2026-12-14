// SkillForge Lab, Evaluation: two analyses queued as Lab jobs (capabilities/evaluate), their queue and their results. Moved here from the Capabilities page unchanged.
//   Capability evaluation              one capability version (EVAL_PICK) against a trained Standard PPO policy: its usefulness relative to that reference policy
//   Hybrid PPO selection analysis      a trained Hybrid PPO policy's own capability set: how the policy selects its existing capabilities; no capability is chosen
// The two workflows share only the games / decisions / seed settings; the capability picked for the first never reaches the second.
// Links: ?library=<library>&ref=<skill_id>@vN preselects a capability; ?run=<policy run> a policy; ?job=<id> opens a queued or finished evaluation.
// Untrusted text is only inserted with el() / textContent.
"use strict";

const { plural, short, fmtNum, libName, libTitle, originBadge, eligBadge, entryUrl, setUrl, setKindBadge, msg: capMsg } = CAP;
let OVERVIEW = null, OPTIONS = null, CAPSETS = [], evalFilter = null;
let EVAL_PICK = null;                                         // {library, skill_id, version, ...version record}
const msg = (id, text, bad) => capMsg($(id), text, bad);
const libOf = (library) => OVERVIEW?.libraries.find((l) => l.library === library);
const qsp = new URLSearchParams(location.search);

// ---- Capability evaluation: the compact single-capability picker ------------------------------------------------------------------------------------------

function fillEvalLibraries() {
    const keep = EVAL_PICK?.library || $("e-lib").value;
    const libs = OVERVIEW.libraries.filter((l) => l.skills.some((s) => s.versions.length));
    $("e-lib").replaceChildren(el("option", { value: "" }, libs.length ? "Choose a library…" : "no capability library"),
        ...libs.map((l) => el("option", { value: l.library, title: libTitle(l) }, `${libName(l)} · ${l.kind}`)));
    if (libs.some((l) => l.library === keep)) $("e-lib").value = keep;
    fillEvalVersions();
}

function fillEvalVersions(want) {
    const lib = libOf($("e-lib").value);
    const keep = want || (EVAL_PICK && EVAL_PICK.library === lib?.library ? `${EVAL_PICK.skill_id}@v${EVAL_PICK.version}` : "");
    const opts = lib ? lib.skills.flatMap((s) => s.versions.map((v) => el("option", { value: `${s.skill_id}@v${v.version}`, disabled: !v.usable },
        `${v.name || s.name || s.skill_id} · ${s.skill_id}@v${v.version}${v.usable ? "" : " (not validated)"}`))) : [];
    $("e-ver").replaceChildren(el("option", { value: "" }, lib ? "Choose a capability version…" : "choose a library first"), ...opts);
    $("e-ver").disabled = !lib;
    if (keep && opts.some((o) => o.value === keep)) $("e-ver").value = keep;
    readEvalPick();
}

function readEvalPick() {
    const lib = libOf($("e-lib").value), ref = $("e-ver").value;
    const m = /^(.+)@v(\d+)$/.exec(ref || "");
    const skill = m && lib ? lib.skills.find((s) => s.skill_id === m[1]) : null;
    const v = skill ? skill.versions.find((x) => String(x.version) === m[2]) : null;
    EVAL_PICK = v && v.usable ? { library: lib.library, skill_id: skill.skill_id, version: v.version, name: v.name || skill.name || skill.skill_id, ...v } : null;
    $("e-ref").value = EVAL_PICK ? `${lib.library} ${ref}` : "";
    $("e-ref").dataset.library = EVAL_PICK ? lib.library : "";
    $("e-ref").dataset.ref = EVAL_PICK ? ref : "";
    const box = $("e-cap");
    box.classList.toggle("empty", !EVAL_PICK);
    if (v && !v.usable) box.replaceChildren("This version is imported and not validated on this machine, so it cannot be evaluated yet (Skill Library › library › Management › Validate imported versions).");
    else if (!EVAL_PICK) box.replaceChildren("No capability chosen.");
    else box.replaceChildren(el("b", {}, EVAL_PICK.name), el("span", { class: "mono" }, ref), originBadge(v.origin), eligBadge(v, lib.kind),
        el("a", { href: entryUrl(lib.library, skill.skill_id, v.version), title: "source, evaluation evidence and history" }, "Skill Library entry"),
        el("a", { href: "#", title: "Show only this version's results in Evaluation results", onclick: (ev) => { ev.preventDefault(); evalFilter = v.sha256; loadEvaluations().then(() => $("ev-panel").scrollIntoView({ behavior: "smooth", block: "start" })); } }, "Show its results"));
    updateEvalButton();
}

function updateEvalButton() {
    const policy = !!$("e-run").value;
    $("e-queue").disabled = !EVAL_PICK || !policy;
    $("e-why").textContent = !EVAL_PICK ? "Choose a capability version." : !policy ? "No Standard PPO policy with a model." : "";
}

const ckOptions = (r) => [...(r && r.has_model ? [el("option", { value: "final" }, "final model")] : []), ...((r && r.checkpoints) || []).map((c) => el("option", { value: c }, `${c} steps`))];

// the capability set a Hybrid PPO policy was trained with: its name and versions, linked to the Skill Library's inspector
function showHybridSet(r) {
    const box = $("h-set");
    box.hidden = !r;
    if (!r) { box.replaceChildren(); return; }
    const path = String(r.manifest || "");
    const set = CAPSETS.find((s) => (s.manifest_hash && path.includes(s.manifest_hash)) || (s.id && path.endsWith(String(s.id).split(":").slice(2).join(":"))));
    if (!set) { box.replaceChildren(el("div", {}, el("b", {}, "Capability set used by this policy")), el("div", { class: "mono" }, path || "not recorded"),
        el("div", { class: "hint" }, "This set was not found among the Skill Library's capability sets.")); return; }
    box.replaceChildren(el("div", {}, el("b", {}, "Capability set used by this policy: "), el("a", { href: setUrl(set.id), title: "Open this capability set in the Skill Library" }, set.name), " ", setKindBadge(set.production)),
        el("div", { class: "mono", title: set.versions.join("\n") }, `${plural(set.skill_count, "capability", "capabilities")}: ${set.versions.join(", ")}`),
        el("div", { class: "hint" }, `${set.action_space_size ?? "?"} policy actions · ${short(set.manifest_hash)}`));
}

function fillOptions() {
    const want = qsp.get("run");                                         // "Evaluate capabilities" from Training, Overview or Runs
    $("e-run").replaceChildren(...OPTIONS.policy_runs.map((r) => el("option", { value: r.run }, `${r.run} (${r.objective || "?"}${r.source === "reference" ? ", reference" : ""})`)));
    if (OPTIONS.policy_runs.some((r) => r.run === want)) $("e-run").value = want;
    const fillCk = () => {
        const r = OPTIONS.policy_runs.find((x) => x.run === $("e-run").value);
        $("e-ck").replaceChildren(...ckOptions(r));
        $("e-policy").textContent = r ? `${r.objective || "?"} reward, ${plural(r.checkpoints.length, "checkpoint")}. Only Standard (five-action) masked runs are offered.` : "No Standard masked PPO run with a model.";
        updateEvalButton();
    };
    $("e-run").onchange = fillCk;
    fillCk();
    const hy = OPTIONS.hybrid_runs || [];
    $("h-run").replaceChildren(...(hy.length ? hy.map((r) => el("option", { value: r.run }, `${r.run} (${r.objective || "?"}${r.source === "reference" ? ", reference" : ""}${r.options.length ? ", " + r.options.join(", ") : ""})`))
        : [el("option", { value: "" }, "no trained Hybrid PPO runs found")]));
    if (hy.some((r) => r.run === want)) $("h-run").value = want;
    const fillHck = () => {
        const r = hy.find((x) => x.run === $("h-run").value);
        $("h-ck").replaceChildren(...ckOptions(r));
        $("h-policy").textContent = r ? (r.options.includes("availability_only") ? "Primitive-only control: no selection probabilities exist." : "") : "";
        $("h-queue").disabled = !r;
        showHybridSet(r);
    };
    $("h-run").onchange = fillHck;
    fillHck();
    if (want && hy.some((r) => r.run === want)) $("h-run").scrollIntoView({ block: "nearest" });
}

// ---- results --------------------------------------------------------------------------------------------------------------------------------------------

async function loadEvaluations() {
    const d = await api(`capabilities/evaluations${evalFilter ? "?sha256=" + encodeURIComponent(evalFilter) : ""}`);
    $("ev-caveat").textContent = d.caveat;
    $("ev-count").textContent = `${d.evaluations.length}${evalFilter ? " for " + short(evalFilter) : ""}`;
    $("ev-all").hidden = !evalFilter;
    if (!d.evaluations.length) {
        $("evals").replaceChildren(el("div", { class: "empty" }, evalFilter
            ? "No saved evaluation of this capability version yet. Use Show all to see every result, or queue one above."
            : "No evaluation results yet. Choose a capability version in Capability evaluation and queue an evaluation against a Standard PPO policy, or queue a selection analysis of a trained Hybrid PPO run. Finished evaluations are listed here."));
        return;
    }
    // newest first: the Lab's own result folders start with a timestamp
    const folderOf = (r) => r.file.split("/").slice(-2)[0];
    const rows = [...d.evaluations].sort((a, b) => (folderOf(b) > folderOf(a) ? 1 : folderOf(b) < folderOf(a) ? -1 : 0));
    $("evals").replaceChildren(el("div", { class: "table-wrap" }, el("table", { class: "data compact" },
        el("thead", {}, el("tr", {}, ...["analysis", "capability", "policy · checkpoint", "settings", "available", "different", "n", "mean advantage (95% CI)", "better / worse", "always / perfect timing", "AUC", "file"].map((h) => el("th", {}, h)))),
        el("tbody", {}, ...rows.map((r) => el("tr", { "data-folder": folderOf(r), class: focusFolder && focusFolder === folderOf(r) ? "sel" : "" },
            el("td", {}, el("span", { class: "badge" }, analysisOfResult(r))),
            el("td", { class: "mono", title: r.sha256 || "" }, r.request && r.request.skill_id ? `${r.request.skill_id}@v${r.request.version}` : r.capability),
            el("td", {}, `${r.policy_run} · ${ckLabel(r.checkpoint)}`),
            el("td", { class: "hint" }, `${r.games ?? "?"} games · ${r.different_states ?? "?"} decisions · seed ${r.seed ?? "?"}`),
            el("td", {}, fmtNum(r.available_share, 3)), el("td", {}, fmtNum(r.different_share, 3)), el("td", {}, r.simulated ?? "—"),
            el("td", {}, `${fmtNum(r.advantage_mean)} (${fmtNum(r.advantage_ci[0])}, ${fmtNum(r.advantage_ci[1])})`),
            el("td", {}, `${r.confident_better ?? "—"} / ${r.confident_worse ?? "—"}`),
            el("td", {}, `${fmtNum(r.always_take_per_state, 3)} / ${fmtNum(r.oracle_per_state, 3)}`),
            el("td", {}, r.selection_auc === null || r.selection_auc === undefined ? "—" : fmtNum(r.selection_auc)),
            el("td", { class: "mono" }, r.file)))))));
    if (focusFolder) $("evals").querySelector("tr.sel")?.scrollIntoView({ block: "nearest" });
}

// ---- evaluation queue: the Lab's own job system. Capability evaluations are jobs of kind capability_eval in /api/state (eval_jobs); cancel (stop), remove and the
// terminal come from /api/jobs/<id>/... and the Lab terminal, exactly as on Runs. Finished jobs stay listed until removed; their results are kept either way. ------

const JOB_STATUS = { queued: "queued", running: "running", done: "completed", failed: "failed", stopped: "cancelled" };
const analysisOfInfo = (i) => (i && i.analysis === "hybrid" ? "Hybrid PPO selection" : "Capability vs Standard PPO");
function analysisOfResult(r) {
    if (r.request && r.request.kind === "hybrid_selection") return "Hybrid PPO selection";
    if (r.request) return "Capability vs Standard PPO";
    return r.policy_selects ? "Hybrid PPO selection" : "Capability vs Standard PPO";      // a result from the command line: told apart by whether the policy selects
}
const ckLabel = (c) => (c === null || c === undefined || c === "" || c === "final" ? "final model" : `${fmt.int(c)} steps`);
const jobParam = qsp.get("job");
let focusFolder = null, evalJobs = [], eqSig = null;
const jobSeen = new Map();

function jobFolder(j) { return (j.info && j.info.out ? j.info.out : "").split("/").pop(); }

function jobProgress(j) {
    if (j.status === "queued") return { text: `queued ${fmt.time(j.created)}` };
    if (j.status === "done") return { text: "results saved" };
    if (j.status === "stopped") return { text: "cancelled before it finished" };
    const lines = (j.log_tail || []).filter((l) => l.trim());
    if (j.status === "failed") return { text: j.error || (lines.length ? lines[lines.length - 1].trim().slice(0, 160) : `exit code ${j.exit_code}`), bad: true };
    for (let i = lines.length - 1; i >= 0; i--) {                                  // "  <capability>: 15/60 different decisions simulated, 12s"
        const m = lines[i].match(/(\d+)\/(\d+) different decisions simulated/);
        if (m) return { text: lines[i].trim().slice(0, 140), pct: Math.round(100 * Number(m[1]) / Math.max(1, Number(m[2]))) };
    }
    return { text: lines.length ? lines[lines.length - 1].trim().slice(0, 140) : "starting: playing the games that sample the states" };
}

async function jobAct(j, action) {
    try { await api(`jobs/${j.id}/${action}`, {}); } catch (e) { toast(e.message); }
    refreshQueue();
}

function viewResults(j) {
    focusFolder = jobFolder(j);
    loadEvaluations().then(() => $("ev-panel").scrollIntoView({ behavior: "smooth", block: "start" })).catch((e) => toast(e.message));
}

function queueRow(j) {
    const i = j.info || {}, p = jobProgress(j);
    const actions = [terminalButton({ job: j.id })];
    if (j.status === "done") actions.unshift(el("button", { class: "small primary", type: "button", "data-act": "results", onclick: () => viewResults(j) }, "View results"));
    if (j.status === "running") { const stop = el("button", { class: "small danger", type: "button", "data-act": "cancel" }, "Cancel"); armedClick(stop, () => jobAct(j, "stop")); actions.push(stop); }
    else actions.push(el("button", { class: "small", type: "button", "data-act": "remove", onclick: () => jobAct(j, "remove") }, "Remove"));
    const elapsed = j.started ? fmt.dur((j.finished || Date.now() / 1000) - j.started) : "—";
    return el("tr", { "data-job": j.id, class: jobParam && String(j.id) === jobParam ? "sel" : "" },
        el("td", {}, analysisOfInfo(i)),
        el("td", {}, i.policy_run ? `${i.policy_run} · ${ckLabel(i.checkpoint)}` : j.name),
        el("td", { class: "mono", title: i.capability_name || "" }, i.capability || (i.analysis === "hybrid" ? "the run's own capabilities" : "—")),
        el("td", {}, el("span", { class: `badge ${j.status}` }, JOB_STATUS[j.status] || j.status)),
        el("td", { class: p.bad ? "bad-text" : "" },
            p.pct !== undefined ? el("div", { class: "progress eq-bar", role: "progressbar", "aria-valuenow": p.pct, "aria-valuemin": 0, "aria-valuemax": 100 }, el("div", { style: `width:${p.pct}%` })) : null,
            el("span", { class: "hint" }, p.text)),
        el("td", { class: "num" }, elapsed),
        el("td", {}, el("div", { class: "actions" }, actions)));
}

function renderQueue() {
    const jobs = evalJobs;
    const live = jobs.filter((j) => j.status === "queued" || j.status === "running").length;
    $("eq-count").textContent = jobs.length ? `${live} active · ${jobs.length - live} finished` : "";
    $("eq-clear").hidden = live === jobs.length;
    if (!jobs.length) {
        $("eq").replaceChildren(el("div", { class: "empty" }, "No evaluations queued. Queue one above; it appears here with its progress, and its results are added below when it finishes."));
        return;
    }
    $("eq").replaceChildren(el("table", { class: "data compact eq-table" },
        el("thead", {}, el("tr", {}, ...["analysis", "policy · checkpoint", "capability", "status", "progress", "elapsed", ""].map((h) => el("th", {}, h)))),
        el("tbody", {}, ...jobs.map(queueRow))));
}

async function refreshQueue() {
    let st;
    try { st = await api("state"); } catch { return; }
    evalJobs = (st.eval_jobs || []).filter((j) => j.kind === "capability_eval").sort((a, b) => b.id - a.id);
    let completed = false;
    for (const j of evalJobs) {                                                    // a job that has just completed: its results are new
        if (jobSeen.has(j.id) && jobSeen.get(j.id) !== "done" && j.status === "done") completed = true;
        jobSeen.set(j.id, j.status);
    }
    const sig = JSON.stringify(evalJobs.map((j) => [j.id, j.status, (j.log_tail || []).slice(-1)[0], j.finished])) + (evalJobs.some((j) => j.status === "running") ? Math.floor(Date.now() / 3000) : "");
    if (sig !== eqSig) { eqSig = sig; renderQueue(); }
    if (completed) loadEvaluations().catch((e) => toast(e.message));
}

$("eq-clear").addEventListener("click", async () => {
    for (const j of evalJobs.filter((x) => x.status === "done" || x.status === "failed" || x.status === "stopped")) { try { await api(`jobs/${j.id}/remove`, {}); } catch { /* already gone */ } }
    refreshQueue();
});
setInterval(() => { if (!document.hidden) refreshQueue(); }, 2000);

// ---- start ----------------------------------------------------------------------------------------------------------------------------------------------

async function load() {
    [OVERVIEW, OPTIONS] = await Promise.all([api("capabilities/overview"), api("capabilities/options")]);
    try { CAPSETS = (await api("capsets")).sets; } catch { CAPSETS = []; }
    fillOptions();
    fillEvalLibraries();
    await loadEvaluations();
}

$("refresh").addEventListener("click", () => load().catch((e) => toast(e.message)));
$("ev-all").addEventListener("click", () => { evalFilter = null; loadEvaluations(); });
$("e-lib").addEventListener("change", () => fillEvalVersions());
$("e-ver").addEventListener("change", readEvalPick);

$("e-queue").addEventListener("click", async () => {
    try {
        const j = await api("capabilities/evaluate", { library: $("e-ref").dataset.library, ref: $("e-ref").dataset.ref, run: $("e-run").value, checkpoint: $("e-ck").value,
                                                       games: Number($("e-games").value), different_states: Number($("e-states").value), seed: Number($("e-seed").value) });
        msg("e-msg", `Queued job ${j.id}. Follow it in the Evaluation queue below; its results are added when it finishes.`);
        refreshQueue();
    } catch (e) { msg("e-msg", e.message, true); }
});
$("h-queue").addEventListener("click", async () => {
    try {
        const j = await api("capabilities/evaluate", { kind: "hybrid", run: $("h-run").value, checkpoint: $("h-ck").value, games: Number($("e-games").value),
                                                       different_states: Number($("e-states").value), seed: Number($("e-seed").value) });
        msg("h-msg", `Queued job ${j.id}. Follow it in the Evaluation queue below; its results are added when it finishes.`);
        refreshQueue();
    } catch (e) { msg("h-msg", e.message, true); }
});

load().then(() => {                                                 // ?library=&ref= (a registered capability's Evaluate link) preselects that capability
    const lib = qsp.get("library"), ref = qsp.get("ref");
    if (lib && libOf(lib)) { $("e-lib").value = lib; fillEvalVersions(ref || undefined); $("eval-cap").scrollIntoView({ block: "nearest" }); }
}).catch((e) => { $("evals").replaceChildren(el("div", { class: "msg bad" }, `Could not load the evaluation workspace: ${e.message}`)); })
    .then(refreshQueue)
    .then(() => {                                                   // ?job=<id> (Runs, Overview): the queue at that job, and its results when it finished
        if (!jobParam) return;
        const j = evalJobs.find((x) => String(x.id) === jobParam);
        if (j && j.status === "done") viewResults(j);
        else $("eq")?.querySelector("tr.sel")?.scrollIntoView({ block: "center" });
    });
