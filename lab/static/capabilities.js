// Capability workspace: versions, lineage and identities; manifests from chosen versions; hybrid training; evaluation against PPO; library packages.
// Untrusted text is only inserted with el() / textContent.
"use strict";

let OVERVIEW = null, OPTIONS = null, selected = new Map(), evalFilter = null;   // selected: "lib|sid@vN" -> {library, ref}
const capFocus = { showAll: false };                                             // the workspace focus (one library) comes with the overview

const short = (h) => (h || "").slice(0, 12);
const fmtNum = (v, d = 2) => (v === null || v === undefined ? "—" : Number(v).toFixed(d));

function msg(id, text, bad) {
    $(id).replaceChildren(text ? el("div", { class: `msg ${bad ? "bad" : "ok"}` }, text) : "");
}

function versionRow(lib, skill, v) {
    const key = `${lib.library}|${skill.skill_id}@v${v.version}`;
    const box = el("input", { type: "checkbox" });
    box.checked = selected.has(key);
    box.disabled = !v.usable;
    box.addEventListener("change", () => {
        if (box.checked) selected.set(key, { library: lib.library, ref: `${skill.skill_id}@v${v.version}` });
        else selected.delete(key);
        showSelection();
    });
    const acc = v.acceptance || {};
    const parent = v.parent ? `${v.parent.skill_id}@v${v.parent.version}` : "—";
    const entryId = `lib:${lib.library}:${skill.skill_id}:v${v.version}`;
    const evalBtn = el("button", { class: "small", type: "button", onclick: () => pickForEvaluation(lib, skill, v) }, "Evaluate");
    const evBtn = el("button", { class: "small", type: "button", onclick: () => { evalFilter = v.sha256; window.SFShell?.showTab("cap", "eval"); loadEvaluations(); } }, "Results");
    const cmp = skill.versions.length > 1 ? el("a", { href: `/skills.html?q=${encodeURIComponent(skill.skill_id)}`,
        title: "every version of this capability in Library › Skills: tick two or more, then Compare (status, protocol, requirements, source difference)" }, "Compare versions") : null;
    return el("tr", {},
        el("td", {}, box),
        el("td", { class: "mono", title: v.ref }, `${skill.skill_id}@v${v.version}`),
        el("td", {}, v.name || skill.name || ""),
        el("td", {}, v.origin || ""),
        el("td", {}, `${acc.mode || "—"}${acc.evidence_level ? " · " + acc.evidence_level : ""}`),
        el("td", {}, v.derivation || ""),
        el("td", { class: "mono" }, parent),
        el("td", { class: "mono", title: v.sha256 }, short(v.sha256)),
        el("td", {}, v.usable ? "usable" : el("span", { class: "warn" }, "imported, not validated")),
        el("td", {}, el("div", { class: "actions" }, el("a", { href: `/skills.html?id=${encodeURIComponent(entryId)}` }, "Source & evidence"), evalBtn, evBtn, cmp)));
}

function libraryCard(lib) {
    const rows = [];
    for (const s of lib.skills) for (const v of s.versions) rows.push(versionRow(lib, s, v));
    const table = el("div", { class: "table-wrap" }, el("table", { class: "data" },
        el("thead", {}, el("tr", {}, ...["", "version", "name", "origin", "acceptance · evidence", "derivation", "parent", "sha256", "status", ""].map((h) => el("th", {}, h)))),
        el("tbody", {}, ...rows)));
    const manifests = lib.manifests.length ? el("details", {}, el("summary", {}, `${lib.manifests.length} manifest(s)`),
        el("ul", {}, ...lib.manifests.map((m) => el("li", { class: "mono" },
            `${short(m.manifest_hash)} ${m.production ? "production" : "non-production"}: ${m.capabilities.map((c) => c.skill_id + "@v" + c.version).join(", ")} `,
            el("button", { class: "small", type: "button", onclick: () => trainWith(m) }, "Train with this"))))) : "";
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
    const focused = OVERVIEW.workspace_view?.focus === lib.library;
    const focusBtn = el("button", { class: "small cap-focus-btn", type: "button", title: "show only this library in the catalogue, Discovery and Capabilities; new discovery runs target it",
        onclick: async () => { try { await WS.focus(focused ? null : lib.library); } catch (e) { toast(e.message); } capFocus.showAll = false; load().catch((e) => toast(e.message)); } },
        focused ? "Clear focus" : "Focus workspace here");
    return el("div", { class: "cap-lib" },
        el("h3", {}, `runs/${lib.library}`),
        el("div", { class: "meta mono" }, `${lib.library_id || "no identity yet"} · ${lib.kind} · ${lib.skills.length} capabilities `, focusBtn),
        imp, table, manifests,
        el("details", {}, el("summary", {}, "Share, validate, refine, recover"),
            el("div", { class: "actions" }, exportLink, exportFull),
            el("div", { class: "cap-form" }, el("label", {}, "Protocol configuration (validation and refinement re-run this evaluation)", cfg), validate,
                el("label", {}, "Refine", skillSel), el("label", {}, "Candidate directory", cand), refine),
            el("div", {}, recover, recoverOut)));
}

function showSelection() {
    const items = [...selected.values()];
    const libs = new Set(items.map((x) => x.library));
    $("selection").textContent = items.length ? `${[...libs][0]}: ${items.map((x) => x.ref).join(", ")}` : "nothing selected";
    $("m-build").disabled = !items.length || libs.size !== 1;
    if (libs.size > 1) $("selection").textContent = "versions from more than one library: a manifest comes from one library (combine them below first)";
    $("c-selection").textContent = items.length ? items.map((x) => `${x.library}/${x.ref}`).join(", ") : "nothing selected";
    $("c-run").disabled = !items.length || ($("c-target").value === "" && !$("c-new").value.trim());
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
    $("e-queue").disabled = false;
    window.SFShell?.showTab("cap", "eval");
    $("e-ref").scrollIntoView({ behavior: "smooth" });
}

// Training with a capability set happens on the Experiments page (one place for every training setting): this builds its ?manifest= link.
function trainUrl() {
    const q = new URLSearchParams();
    if (!$("t-manifest").value) return "/experiments.html";
    q.set("manifest", $("t-manifest").value);
    if ($("t-nonprod").checked) q.set("allow_non_production", "1");
    // the quick form's values (Expert mode) travel along when they differ from its defaults
    for (const [id, key] of [["t-objective", "objective"], ["t-timesteps", "timesteps"], ["t-seed", "seed"]]) {
        if ($(id).dataset.touched && $(id).value) q.set(key, $(id).value);
    }
    for (const k of OPTIONS?.hybrid_options || []) if ($(`t-${k}`)?.checked) q.set(k, "1");
    return `/experiments.html?${q}`;
}

function updateTrainLink() { $("t-open").href = trainUrl(); }

function trainWith(m) {
    $("t-manifest").value = m.id;
    if (!m.production) $("t-nonprod").checked = true;
    updateTrainLink();
    window.SFShell?.showTab("cap", "sets");
    $("train-panel").scrollIntoView({ behavior: "smooth" });
}

function fillOptions() {
    $("t-manifest").replaceChildren(...OPTIONS.manifests.map((m) => el("option", { value: m.id }, `${m.library} · ${short(m.manifest_hash)} · ${m.skills.join(", ")}${m.production ? "" : " (non-production)"}`)));
    $("t-objective").replaceChildren(...OPTIONS.objectives.map((o) => el("option", { value: o }, o)));
    $("t-options").replaceChildren(...OPTIONS.hybrid_options.map((k) => el("label", {}, el("input", { type: "checkbox", id: `t-${k}` }), ` hybrid.${k}`)));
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
        $("h-policy").textContent = r ? `Manifest ${r.manifest}${r.options.includes("availability_only") ? " (primitive-only control: no selection probabilities exist)" : ""}.` : "";
        $("h-queue").disabled = !r;
    };
    $("h-run").onchange = fillHck;
    fillHck();
    if (want && hy.some((r) => r.run === want)) $("h-run").scrollIntoView({ block: "nearest" });
    updateTrainLink();
}

async function loadEvaluations() {
    const d = await api(`capabilities/evaluations${evalFilter ? "?sha256=" + encodeURIComponent(evalFilter) : ""}`);
    $("ev-caveat").textContent = d.caveat;
    $("ev-count").textContent = `${d.evaluations.length}${evalFilter ? " for " + short(evalFilter) : ""}`;
    $("evals").replaceChildren(el("div", { class: "table-wrap" }, el("table", { class: "data" },
        el("thead", {}, el("tr", {}, ...["capability", "policy", "available", "different", "n", "mean advantage (95% CI)", "better / worse", "always / perfect timing", "AUC", "file"].map((h) => el("th", {}, h)))),
        el("tbody", {}, ...d.evaluations.map((r) => el("tr", {},
            el("td", { class: "mono", title: r.sha256 || "" }, (r.request && r.request.ref) || r.capability),
            el("td", {}, `${r.policy_run} (${r.checkpoint})`),
            el("td", {}, fmtNum(r.available_share, 3)), el("td", {}, fmtNum(r.different_share, 3)), el("td", {}, r.simulated ?? "—"),
            el("td", {}, `${fmtNum(r.advantage_mean)} (${fmtNum(r.advantage_ci[0])}, ${fmtNum(r.advantage_ci[1])})`),
            el("td", {}, `${r.confident_better ?? "—"} / ${r.confident_worse ?? "—"}`),
            el("td", {}, `${fmtNum(r.always_take_per_state, 3)} / ${fmtNum(r.oracle_per_state, 3)}`),
            el("td", {}, r.selection_auc === null || r.selection_auc === undefined ? "—" : fmtNum(r.selection_auc)),
            el("td", { class: "mono" }, r.file)))))));
}

async function load() {
    [OVERVIEW, OPTIONS] = await Promise.all([api("capabilities/overview"), api("capabilities/options")]);
    const view = OVERVIEW.workspace_view || {};
    const shown = OVERVIEW.libraries.filter((l) => !view.focus || capFocus.showAll || l.library === view.focus);
    $("lib-count").textContent = `${shown.length}${shown.length !== OVERVIEW.libraries.length ? ` of ${OVERVIEW.libraries.length}` : ""} libraries`;
    $("server-status").textContent = OVERVIEW.note;
    WS.focusBanner($("cap-focus"), view, capFocus, { what: "libraries", onToggle: () => load().catch((e) => toast(e.message)), onChange: () => load().catch((e) => toast(e.message)) });
    $("libs").replaceChildren(...shown.map(libraryCard));
    fillCombineTargets();
    $("problems").replaceChildren(...OVERVIEW.problems.map((p) => el("div", { class: "msg bad" }, p)));
    fillOptions();
    showSelection();
    await loadEvaluations();
}

$("refresh").addEventListener("click", () => load().catch((e) => toast(e.message)));
WS.freshLibraryForm($("fresh-lib"), { onCreated: () => load().catch((e) => toast(e.message)),
    hint: "A new, empty capability library under runs/ with its own identity. Target it from the Discovery page (Advanced settings › Target library) to discover without the old history." });
$("ev-all").addEventListener("click", () => { evalFilter = null; loadEvaluations(); });
$("m-build").addEventListener("click", async () => {
    const items = [...selected.values()];
    try {
        const m = await api("capabilities/manifest", { library: items[0].library, selection: items.map((x) => x.ref), allow_non_llm: $("m-non-llm").checked, mixed_origins: $("m-mixed").checked });
        msg("m-msg", `frozen ${m.file} (${m.skills.join(", ")}; ${m.production ? "production" : "non-production"})`);
        await load();
        $("t-manifest").value = m.id;
        if (!m.production) $("t-nonprod").checked = true;
        updateTrainLink();
    } catch (e) { msg("m-msg", e.message, true); }
});

$("c-target").addEventListener("change", () => { $("c-new-wrap").hidden = $("c-target").value !== ""; showSelection(); });
$("c-new").addEventListener("input", showSelection);
$("c-run").addEventListener("click", async () => {
    const items = [...selected.values()];
    const target = $("c-target").value ? { library: $("c-target").value } : { new: $("c-new").value.trim() };
    $("c-run").disabled = true;
    try {
        const r = await api("capabilities/combine", { selection: items, target, freeze: $("c-freeze").checked, allow_non_llm: $("c-non-llm").checked, mixed_origins: $("c-mixed").checked });
        msg("c-msg", `runs/${r.library}${r.created ? " (new)" : ""}: ${r.adopted.map((a) => `${a.from} → ${a.to} (${a.action})`).join("; ")}`
            + (r.manifest ? `; manifest ${r.manifest.file} frozen (${r.manifest.production ? "production" : "non-production"})` : ""));
        selected.clear();
        await load();
        if (r.manifest) { $("t-manifest").value = r.manifest.id; if (!r.manifest.production) $("t-nonprod").checked = true; updateTrainLink(); }
    } catch (e) { msg("c-msg", e.message, true); }
    showSelection();
});

for (const id of ["t-objective", "t-timesteps", "t-seed"]) $(id).addEventListener("input", () => { $(id).dataset.touched = "1"; });
$("train-panel").addEventListener("input", updateTrainLink);
$("train-panel").addEventListener("change", updateTrainLink);
$("t-open").addEventListener("click", (ev) => { ev.currentTarget.href = trainUrl(); });

function launchBody() {
    const b = { manifest: $("t-manifest").value, objective: $("t-objective").value, timesteps: Number($("t-timesteps").value), seed: Number($("t-seed").value),
                name: $("t-name").value.trim(), allow_non_production: $("t-nonprod").checked };
    for (const k of OPTIONS.hybrid_options) b[k] = $(`t-${k}`).checked;
    return b;
}
$("t-check").addEventListener("click", async () => {
    try {
        const p = await api("capabilities/launch-plan", launchBody());
        msg("t-msg", p.ok ? `ok: ${p.command}` : p.errors.join("; "), !p.ok);
    } catch (e) { msg("t-msg", e.message, true); }
});
$("t-queue").addEventListener("click", async () => {
    try { const j = await api("capabilities/launch", launchBody()); msg("t-msg", `queued training job ${j.id} (${j.name}); follow it on the Runs page`); }
    catch (e) { msg("t-msg", e.message, true); }
});
$("e-queue").addEventListener("click", async () => {
    try {
        const j = await api("capabilities/evaluate", { library: $("e-ref").dataset.library, ref: $("e-ref").dataset.ref, run: $("e-run").value, checkpoint: $("e-ck").value,
                                                       games: Number($("e-games").value), different_states: Number($("e-states").value), seed: Number($("e-seed").value) });
        msg("e-msg", `queued job ${j.id}; results appear under Evaluations when it finishes (${j.info.out})`);
    } catch (e) { msg("e-msg", e.message, true); }
});
$("h-queue").addEventListener("click", async () => {
    try {
        const j = await api("capabilities/evaluate", { kind: "hybrid", run: $("h-run").value, checkpoint: $("h-ck").value, games: Number($("e-games").value),
                                                       different_states: Number($("e-states").value), seed: Number($("e-seed").value) });
        msg("h-msg", `queued job ${j.id}; results appear under Evaluations when it finishes (${j.info.out}). Games, decisions and seed are taken from the form above.`);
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

load().catch((e) => { $("libs").replaceChildren(el("div", { class: "msg bad" }, `Could not load capabilities: ${e.message}`)); });
