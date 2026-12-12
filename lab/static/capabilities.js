// Capability workspace: versions, lineage and identities; capability sets (frozen manifests) from chosen versions; evaluation against PPO; library packages.
// Three page-level tabs (shell.js, ?tab=sets|eval|manage): Create capability set, Evaluation, Library management. The capability libraries are one block above
// the tabs (its data-mode follows the open tab), so the ticked versions, the open libraries and the capability picked for evaluation survive a tab change.
// Training is configured and queued on the Training page; after a set is created this page links to it with the set selected.
// Untrusted text is only inserted with el() / textContent.
"use strict";

let OVERVIEW = null, OPTIONS = null, selected = new Map(), evalFilter = null;   // selected: "lib|sid@vN" -> {library, ref, name, origin, kind}
const openLibs = new Set();                                                       // libraries whose accordion is open (kept across reloads of the list)

const short = (h) => (h || "").slice(0, 12);
const fmtNum = (v, d = 2) => (v === null || v === undefined ? "—" : Number(v).toFixed(d));
const PRIMITIVE_ACTIONS = 5;                                  // the five primitive moves; every capability in a set adds one policy action
const isLlm = (o) => /llm/i.test(o || "");

function msg(id, text, bad) {
    $(id).replaceChildren(text ? el("div", { class: `msg ${bad ? "bad" : "ok"}` }, text) : "");
}

const setUrl = (id) => `/skills.html?tab=sets&set=${encodeURIComponent(id)}`;
const trainUrl = (m) => `/experiments.html?manifest=${encodeURIComponent(m.id)}${m.production ? "" : "&allow_non_production=1"}`;

// A version's expected eligibility for a production set: an LLM-discovered, usable version can be part of one; any other origin makes the set
// non-production (and needs "include non-LLM versions"). Indicative only: the set is checked again when it is created.
function eligibility(v) {
    if (!v.usable) return el("span", { class: "elig off", title: "imported and not validated on this machine: it cannot be put in a set yet" }, "not usable yet");
    return isLlm(v.origin) ? el("span", { class: "elig ok", title: "LLM-discovered: can be part of a production set" }, "production")
        : el("span", { class: "elig no", title: `origin ${v.origin || "not recorded"}: a set with it is non-production` }, "non-production");
}

function versionRow(lib, skill, v) {
    const key = `${lib.library}|${skill.skill_id}@v${v.version}`;
    const box = el("input", { type: "checkbox", "aria-label": `select ${skill.skill_id}@v${v.version} of ${lib.library}` });
    box.checked = selected.has(key);
    box.disabled = !v.usable;
    const entryId = `lib:${lib.library}:${skill.skill_id}:v${v.version}`;
    const row = el("tr", { "data-key": key, class: box.checked ? "picked" : "" });
    box.addEventListener("change", () => {
        if (box.checked) selected.set(key, { library: lib.library, ref: `${skill.skill_id}@v${v.version}`, name: v.name || skill.name || skill.skill_id, origin: v.origin || "", kind: lib.kind });
        else selected.delete(key);
        row.classList.toggle("picked", box.checked);
        showSelection();
    });
    const acc = v.acceptance || {};
    const parent = v.parent ? `${v.parent.skill_id}@v${v.parent.version}` : "—";
    const evalBtn = el("button", { class: "small b-eval", type: "button", onclick: () => pickForEvaluation(lib, skill, v) }, "Evaluate");
    const evBtn = el("button", { class: "small b-eval", type: "button", onclick: () => { evalFilter = v.sha256; window.SFShell?.showTab("cap", "eval"); loadEvaluations(); } }, "Results");
    const cmp = skill.versions.length > 1 ? el("a", { href: `/skills.html?q=${encodeURIComponent(skill.skill_id)}`,
        title: "every version of this capability in Library › Skills: tick two or more, then Compare (status, protocol, requirements, source difference)" }, "Compare versions") : null;
    const sha = `sha256 ${v.sha256 || "not recorded"}`;
    row.append(
        el("td", { class: "c-pick" }, box),
        el("td", { class: "mono", title: `${v.ref || ""}\n${sha}` }, `${skill.skill_id}@v${v.version}`),
        el("td", {}, el("a", { class: "cap-name", href: `/skills.html?id=${encodeURIComponent(entryId)}`, title: `Open ${skill.skill_id}@v${v.version} in the Skill Library: source, evaluation evidence and history\n${sha}` }, v.name || skill.name || skill.skill_id)),
        el("td", {}, lib.kind),
        el("td", {}, v.origin || ""),
        el("td", {}, eligibility(v)),
        el("td", {}, `${acc.mode || "—"}${acc.evidence_level ? " · " + acc.evidence_level : ""}`),
        el("td", { class: "c-deriv" }, v.derivation || ""),
        el("td", { class: "mono c-deriv" }, parent),
        el("td", {}, v.usable ? "usable" : el("span", { class: "warn" }, "imported, not validated")),
        el("td", {}, el("div", { class: "actions" }, evalBtn, evBtn, cmp)));
    return row;
}

function libraryCard(lib) {
    const rows = [];
    for (const s of lib.skills) for (const v of s.versions) rows.push(versionRow(lib, s, v));
    const head = [["", "c-pick"], ["version"], ["name"], ["type"], ["origin"], ["eligibility"], ["acceptance · evidence"], ["derivation", "c-deriv"], ["parent", "c-deriv"], ["status"], [""]];
    const table = el("div", { class: "table-wrap" }, el("table", { class: "data" },
        el("thead", {}, el("tr", {}, ...head.map(([h, c]) => el("th", c ? { class: c } : {}, h)))),
        el("tbody", {}, ...rows)));
    const manifests = lib.manifests.length ? el("details", { class: "cs-sets" }, el("summary", {}, `${lib.manifests.length} capability set${lib.manifests.length === 1 ? "" : "s"}`),
        el("ul", {}, ...lib.manifests.map((m) => el("li", { class: "mono" },
            `${short(m.manifest_hash)} ${m.production ? "production" : "non-production"}: ${m.capabilities.map((c) => c.skill_id + "@v" + c.version).join(", ")}`,
            el("span", { class: "actions" }, el("a", { href: setUrl(m.id) }, "View in Skill Library"), el("a", { href: trainUrl(m), title: "Opens Training with this set selected; nothing is queued" }, "Open in Training")))))) : "";
    const exportLink = el("a", { href: `/api/capabilities/export?library=${encodeURIComponent(lib.library)}` }, "Export package");
    const exportFull = el("a", { href: `/api/capabilities/export?library=${encodeURIComponent(lib.library)}&discovery=1` }, "with discovery records");
    const cfg = el("select", {}, ...(OPTIONS ? OPTIONS.configs : []).map((c) => el("option", { value: c }, c)));
    const validate = el("button", { class: "small", type: "button" }, "Validate imported versions");
    validate.addEventListener("click", async () => {
        try { const j = await api("capabilities/validate", { library: lib.library, config: cfg.value }); toast(`queued job ${j.id} (Runs page shows progress)`); }
        catch (e) { toast(e.message); }
    });
    const recover = el("button", { class: "small", type: "button" }, "Check interrupted registrations");
    const recoverOut = el("div", {});
    recover.addEventListener("click", async () => {
        try {
            const r = await api("capabilities/recover", { library: lib.library });
            recoverOut.replaceChildren(el("div", { class: `msg ${r.clean ? "ok" : "bad"}` }, r.clean ? "clean" :
                `leftovers: ${[...r.orphan_versions, ...r.temporary, ...r.unindexed_skills].join(", ") || "—"}${r.missing_versions.length ? "; missing: " + r.missing_versions.join(", ") : ""}`));
            if (!r.clean) {
                const apply = el("button", { class: "small", type: "button" }, "Remove leftovers (registered versions are never touched)");
                armedClick(apply, async () => { await api("capabilities/recover", { library: lib.library, apply: true }); recover.click(); });
                recoverOut.append(apply);
            }
        } catch (e) { recoverOut.replaceChildren(el("div", { class: "msg bad" }, e.message)); }
    });
    const skillSel = el("select", {}, ...lib.skills.map((s) => el("option", { value: s.skill_id }, `${s.skill_id} ${s.name}`)));
    const cand = el("input", { type: "text", placeholder: "runs/<library>/discovery/<run>/candidates/<id>", spellcheck: "false" });
    const refine = el("button", { class: "small", type: "button" }, "Evaluate and register as next version");
    refine.addEventListener("click", async () => {
        try { const j = await api("capabilities/refine", { library: lib.library, skill_id: skillSel.value, candidate: cand.value, config: cfg.value }); toast(`queued job ${j.id}`); }
        catch (e) { toast(e.message); }
    });
    const imp = lib.imported ? el("div", { class: "warn" }, `imported ${lib.imported.imported_at} from ${lib.imported.source_library_id} (${lib.imported.status})`) : "";
    const nCaps = lib.skills.length, nMan = lib.manifests.length;
    const acc = el("details", { class: "acc cap-lib", "data-lib": lib.library },
        el("summary", {},
            el("h3", { class: "acc-title" }, `runs/${lib.library}`),
            el("span", { class: `badge ${lib.kind === "predictive" ? "v-hybrid_multi_step" : "v-standard"}`, title: "capability type of this library" }, lib.kind),
            el("span", { class: "acc-meta" }, el("b", {}, nCaps), ` capabilit${nCaps === 1 ? "y" : "ies"}`),
            el("span", { class: "acc-meta" }, el("b", {}, nMan), ` capability set${nMan === 1 ? "" : "s"}`),
            lib.imported ? el("span", { class: "badge", title: `imported from ${lib.imported.source_library_id} (${lib.imported.status})` }, "imported") : null,
            el("span", { class: "acc-meta acc-sel acc-end", "data-sel": lib.library })),
        el("div", { class: "acc-body" },
            el("div", { class: "meta mono" }, `${lib.library_id || "no identity yet"} · ${lib.kind}`),
            imp, table, manifests,
            el("details", { class: "cap-manage" }, el("summary", {}, "Library tools"),
                el("div", { class: "actions" }, exportLink, exportFull),
                el("div", { class: "cap-form" }, el("label", {}, "Protocol configuration (validation and refinement re-run this evaluation)", cfg), validate,
                    el("label", {}, "Refine", skillSel), el("label", {}, "Candidate directory", cand), refine),
                el("div", {}, recover, recoverOut))));
    acc.open = openLibs.has(lib.library);
    acc.addEventListener("toggle", () => { if (acc.open) openLibs.add(lib.library); else openLibs.delete(lib.library); });
    return acc;
}

// ---- the one libraries block sits above the tabs; the open tab only decides which of its columns and controls show (data-mode) -------------------

function placeLibraries(tab) {
    $("libs-block").dataset.mode = tab;
}
document.addEventListener("sf:tab", (ev) => { if (ev.detail?.group === "cap") placeLibraries(ev.detail.tab); });

// "2 selected" in a library's header, so ticked versions stay visible while it is collapsed
function showLibrarySelection() {
    const per = new Map();
    for (const x of selected.values()) per.set(x.library, (per.get(x.library) || 0) + 1);
    for (const s of document.querySelectorAll("#libs [data-sel]")) {
        const n = per.get(s.dataset.sel) || 0;
        s.textContent = n ? `${n} selected` : "";
    }
}

// ---- create: the compatibility notes and the review of the ticked versions -------------------------------------------------------
// Indicative only: the server checks the selection again, and fixes the hash and action order, when the set is created.

function analyse(items) {
    const libs = new Set(items.map((x) => x.library));
    const nonLlm = items.filter((x) => !isLlm(x.origin)), origins = new Set(items.map((x) => x.origin)), predictive = items.some((x) => x.kind === "predictive");
    const notes = [], blockers = [];
    if (libs.size > 1) { const t = "These versions come from more than one library. A capability set comes from one library: combine them first (Library management › Combine versions)."; notes.push(["cs-bad", t]); blockers.push("versions of more than one library"); }
    if (nonLlm.length) {
        const which = [...new Set(nonLlm.map((x) => x.origin || "origin not recorded"))].join(", ");
        if ($("m-non-llm").checked) notes.push(["cs-warn", `Includes non-LLM versions (${which}): the set will be non-production. Training needs the explicit non-production opt-in to use it.`]);
        else { notes.push(["cs-bad", `Includes non-LLM versions (${which}). Turn on "Include non-LLM versions" to create a non-production set, or untick them for a production set.`]); blockers.push("non-LLM versions not allowed"); }
    }
    if (predictive && origins.size > 1) {
        if ($("m-mixed").checked) notes.push(["cs-warn", `Mixes origins (${[...origins].join(", ")}) on purpose.`]);
        else { notes.push(["cs-bad", `Mixes origins (${[...origins].join(", ")}). Turn on "mix origins on purpose" to create such a combination.`]); blockers.push("mixed origins not allowed"); }
    }
    if (items.length && !notes.length) notes.push(["cs-ok", "No compatibility problem found: every version is LLM-discovered and from one library, so the set is expected to be production."]);
    const elig = libs.size > 1 ? "not decided (more than one library)" : nonLlm.length ? "non-production" : "production";
    return { libs, notes, blockers, elig, nonProd: nonLlm.length > 0 };
}

function showSelection() {
    const items = [...selected.values()];
    const a = analyse(items);
    $("m-compat").replaceChildren(...(items.length ? a.notes.map(([c, t]) => el("div", { class: c }, t)) : []));
    if (items.length) {
        $("selection").replaceChildren(
            el("ul", { class: "cs-list" }, items.map((x) => el("li", { title: `${x.library}/${x.ref}` }, `${x.name} \u00b7 ${x.ref}`))),
            el("div", { class: "cs-facts" },
                el("span", {}, "Capabilities: ", el("b", {}, items.length)),
                el("span", { title: "primitive moves plus one action per capability" }, "Hybrid PPO actions: ", el("b", {}, PRIMITIVE_ACTIONS + items.length), ` (${PRIMITIVE_ACTIONS} primitive + ${items.length})`),
                el("span", {}, "Production eligibility: ", el("b", { class: a.nonProd ? "cs-warn" : "" }, a.elig)),
                el("span", {}, `Library: ${[...a.libs].join(", ")}`)),
            ...a.notes.filter(([c]) => c !== "cs-ok").map(([c, t]) => el("div", { class: c }, t)));
    } else $("selection").textContent = "Select capabilities from the libraries above.";
    $("m-build").disabled = !items.length || a.libs.size !== 1;
    $("m-why").textContent = !items.length ? "" : a.libs.size !== 1 ? "Select versions of one library." : a.blockers.length ? `The server will refuse it: ${a.blockers.join("; ")}.` : "";
    $("libs-sel").textContent = items.length ? `${items.length} version${items.length === 1 ? "" : "s"} selected` : "";
    $("c-selection").textContent = items.length ? items.map((x) => `${x.library}/${x.ref}`).join(", ") : "nothing selected";
    $("c-run").disabled = !items.length || ($("c-target").value === "" && !$("c-new").value.trim());
    showLibrarySelection();
}

function fillCombineTargets() {
    const keep = $("c-target").value;
    $("c-target").replaceChildren(el("option", { value: "" }, "a new library (recommended)"),
        ...OVERVIEW.libraries.filter((l) => !l.imported).map((l) => el("option", { value: l.library }, `runs/${l.library} (existing: adds versions to it)`)));
    if ([...$("c-target").options].some((o) => o.value === keep)) $("c-target").value = keep;
    $("c-new-wrap").hidden = $("c-target").value !== "";
}

function pickForEvaluation(lib, skill, v) {
    $("e-ref").value = `${lib.library} ${skill.skill_id}@v${v.version}`;
    $("e-ref").dataset.library = lib.library;
    $("e-ref").dataset.ref = `${skill.skill_id}@v${v.version}`;
    $("e-picked").textContent = `picked: ${skill.skill_id}@v${v.version}`;
    $("e-queue").disabled = false;
    window.SFShell?.showTab("cap", "eval");
    $("e-ref").scrollIntoView({ behavior: "smooth", block: "center" });
}

function fillOptions() {
    const want = new URLSearchParams(location.search).get("run");          // "Evaluate capabilities" from Experiments, Overview or Runs
    $("e-run").replaceChildren(...OPTIONS.policy_runs.map((r) => el("option", { value: r.run }, `${r.run} (${r.objective || "?"})`)));
    if (OPTIONS.policy_runs.some((r) => r.run === want)) $("e-run").value = want;
    const fillCk = () => {
        const r = OPTIONS.policy_runs.find((x) => x.run === $("e-run").value);
        $("e-ck").replaceChildren(...(r && r.has_model ? [el("option", { value: "final" }, "final model")] : []), ...((r && r.checkpoints) || []).map((c) => el("option", { value: c }, `${c} steps`)));
        $("e-policy").textContent = r ? `${r.run}: ${r.objective || "?"} reward, ${r.checkpoints.length} checkpoint(s). Only Standard (five-action) masked runs are offered here.` : "No Standard masked PPO run with a model.";
    };
    $("e-run").onchange = fillCk;
    fillCk();
    const hy = OPTIONS.hybrid_runs || [];
    $("h-run").replaceChildren(...(hy.length ? hy.map((r) => el("option", { value: r.run }, `${r.run} (${r.objective || "?"}${r.options.length ? ", " + r.options.join(", ") : ""})`))
        : [el("option", { value: "" }, "no trained Hybrid PPO runs under runs/")]));
    if (hy.some((r) => r.run === want)) $("h-run").value = want;
    const fillHck = () => {
        const r = hy.find((x) => x.run === $("h-run").value);
        $("h-ck").replaceChildren(...(r && r.has_model ? [el("option", { value: "final" }, "final model")] : []), ...((r && r.checkpoints) || []).map((c) => el("option", { value: c }, `${c} steps`)));
        $("h-policy").textContent = r ? `Capability set ${r.manifest}${r.options.includes("availability_only") ? " (primitive-only control: no selection probabilities exist)" : ""}.` : "";
        $("h-queue").disabled = !r;
    };
    $("h-run").onchange = fillHck;
    fillHck();
    if (want && hy.some((r) => r.run === want)) $("h-run").scrollIntoView({ block: "nearest" });
}

async function loadEvaluations() {
    const d = await api(`capabilities/evaluations${evalFilter ? "?sha256=" + encodeURIComponent(evalFilter) : ""}`);
    $("ev-caveat").textContent = d.caveat;
    $("ev-count").textContent = `${d.evaluations.length}${evalFilter ? " for " + short(evalFilter) : ""}`;
    $("ev-all").hidden = !evalFilter;
    if (!d.evaluations.length) {
        $("evals").replaceChildren(el("div", { class: "empty" }, evalFilter
            ? "No saved evaluation of this capability version yet. Use Show all to see every result, or queue one above."
            : "No evaluation results yet. Pick a capability version in the libraries above and queue an evaluation against a Standard PPO policy, or queue a selection analysis of a trained Hybrid PPO run. Finished evaluations are listed here."));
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
const jobParam = new URLSearchParams(location.search).get("job");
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
    window.SFShell?.showTab("cap", "eval");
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

async function load() {
    [OVERVIEW, OPTIONS] = await Promise.all([api("capabilities/overview"), api("capabilities/options")]);
    // every library is listed: the Capabilities page does not use the workspace focus
    $("lib-count").textContent = `${OVERVIEW.libraries.length} librar${OVERVIEW.libraries.length === 1 ? "y" : "ies"}`;
    $("server-status").textContent = OVERVIEW.note;
    // a ticked version that no longer exists (archived, deleted) leaves the selection
    const present = new Set(OVERVIEW.libraries.flatMap((l) => l.skills.flatMap((s) => s.versions.filter((v) => v.usable).map((v) => `${l.library}|${s.skill_id}@v${v.version}`))));
    for (const k of [...selected.keys()]) if (!present.has(k)) selected.delete(k);
    $("libs").replaceChildren(...OVERVIEW.libraries.map(libraryCard));
    fillCombineTargets();
    $("problems").replaceChildren(...OVERVIEW.problems.map((p) => el("div", { class: "msg bad" }, p)));
    fillOptions();
    showSelection();
    await loadEvaluations();
}

$("refresh").addEventListener("click", () => load().catch((e) => toast(e.message)));
WS.freshLibraryForm($("fresh-lib"), { noFocus: true, onCreated: (r) => { openLibs.add(r.library); load().catch((e) => toast(e.message)); },
    hint: "Name a new, empty library." });
$("ev-all").addEventListener("click", () => { evalFilter = null; loadEvaluations(); });

// Create: the manifest is frozen by the server (capabilities/manifest); the optional name and description are then saved beside it as labels (capsets/meta),
// which never changes the manifest or its hash.
$("m-build").addEventListener("click", async () => {
    const items = [...selected.values()];
    const name = $("m-name").value.trim(), desc = $("m-desc").value.trim();
    $("m-build").disabled = true;
    $("m-msg").replaceChildren(el("div", { class: "msg info" }, "Creating the capability set…"));
    let m;
    try {
        m = await api("capabilities/manifest", { library: items[0].library, selection: items.map((x) => x.ref), allow_non_llm: $("m-non-llm").checked, mixed_origins: $("m-mixed").checked });
    } catch (e) { msg("m-msg", e.message, true); showSelection(); return; }
    let labelNote = null;
    if (name || desc) {
        try { await api("capsets/meta", { manifest_hash: m.manifest_hash, name, description: desc }); labelNote = el("div", { class: "hint" }, "Name and description saved beside the set."); }
        catch (e) { labelNote = el("div", { class: "msg warn" }, `The set was created, but its name and description were not saved: ${e.message}. Add them in the Skill Library.`); }
    }
    selected.clear();
    $("m-name").value = ""; $("m-desc").value = "";
    await load().catch((e) => toast(e.message));
    $("m-msg").replaceChildren(el("div", { class: "msg ok cap-done" },
        el("div", {}, el("b", {}, `Created ${name || "capability set"} ${short(m.manifest_hash)}`), ` (${m.skills.join(", ")}; ${m.action_space_size} actions; ${m.production ? "production" : "non-production"}).`),
        el("div", { class: "mono hint" }, m.file),
        labelNote,
        el("div", { class: "actions" },
            el("a", { class: "btn primary-link", id: "m-view", href: setUrl(m.id) }, "View capability set in Skill Library"),
            el("a", { class: "btn", id: "m-train", href: trainUrl(m), title: "Opens Training with this set selected; nothing is queued" }, "Open in Training"))));
});

for (const id of ["m-non-llm", "m-mixed"]) $(id).addEventListener("change", showSelection);
$("c-target").addEventListener("change", () => { $("c-new-wrap").hidden = $("c-target").value !== ""; showSelection(); });
$("c-new").addEventListener("input", showSelection);
$("c-run").addEventListener("click", async () => {
    const items = [...selected.values()];
    const target = $("c-target").value ? { library: $("c-target").value } : { new: $("c-new").value.trim() };
    $("c-run").disabled = true;
    try {
        const r = await api("capabilities/combine", { selection: items.map(({ library, ref }) => ({ library, ref })), target, freeze: $("c-freeze").checked, allow_non_llm: $("c-non-llm").checked, mixed_origins: $("c-mixed").checked });
        selected.clear();
        await load();
        $("c-msg").replaceChildren(el("div", { class: "msg ok" }, `runs/${r.library}${r.created ? " (new)" : ""}: ${r.adopted.map((a) => `${a.from} → ${a.to} (${a.action})`).join("; ")}`
            + (r.manifest ? `; capability set ${r.manifest.file} created (${r.manifest.production ? "production" : "non-production"}) ` : ""),
            ...(r.manifest ? [el("a", { href: setUrl(r.manifest.id) }, "View in Skill Library"), " · ", el("a", { href: trainUrl(r.manifest) }, "Open in Training")] : [])));
    } catch (e) { msg("c-msg", e.message, true); }
    showSelection();
});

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
$("import-btn").addEventListener("click", () => $("import-file").click());
$("import-file").addEventListener("change", async (ev) => {
    const f = ev.target.files[0];
    ev.target.value = "";
    if (!f) return;
    try {
        const res = await fetch("/api/capabilities/import", { method: "POST", body: await f.arrayBuffer() });
        const d = await res.json();
        if (!res.ok) throw new Error(d.error || res.statusText);
        msg("import-msg", `imported ${d.versions.length} version(s) into runs/${d.library} (${d.status}); ${d.next}`);
        await load();
    } catch (e) { msg("import-msg", e.message, true); }
});

// the block starts in the tab that opens (shell.js announces it with sf:tab; this covers a page whose tab was chosen before this script ran)
placeLibraries(document.querySelector('[data-tabgroup="cap"][data-tabpane]:not([hidden])')?.dataset.tabpane || "sets");
load().catch((e) => { $("libs").replaceChildren(el("div", { class: "msg bad" }, `Could not load capabilities: ${e.message}`)); })
    .then(refreshQueue)
    .then(() => {                                                   // ?job=<id> (Runs, Overview): open the Evaluation tab at that job, and at its results when it finished
        if (!jobParam) return;
        window.SFShell?.showTab("cap", "eval");
        const j = evalJobs.find((x) => String(x.id) === jobParam);
        if (j && j.status === "done") viewResults(j);
        else $("eq")?.querySelector("tr.sel")?.scrollIntoView({ block: "center" });
    });
