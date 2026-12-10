// SkillForge Lab Library: the Skills collection. A read-only catalogue of skill discovery artifacts (lab/skills.py, /api/skills).
// Text from discovery artifacts and imported packages is untrusted: it is only ever inserted with el()/textContent. No skill is executed here.

let DATA = null, ENTRIES = [];
let picked = [], selectedId = null, tab = "catalogue", detailTab = "overview", shown = 100, seq = 0;
const statusOn = new Set();
const qs = new URLSearchParams(location.search);
const FILTERS = [["capability_kind", (e) => e.capability_kind], ["environment", (e) => e.environment], ["skill_class", (e) => e.skill_class], ["objective", (e) => e.objective.name], ["situation", (e) => e.objective.situation],
                 ["run", (e) => e.run_id], ["model", (e) => e.model], ["backend", (e) => e.backend], ["search_method", (e) => e.search], ["protocol", (e) => e.protocol.label],
                 ["optimization", (e) => e.optimization.status], ["version", (e) => e.version]];
const FILTER_LABEL = { environment: "environment", skill_class: "provenance", objective: "objective", situation: "situation", run: "run", model: "model", backend: "backend",
                       search_method: "methodology", protocol: "protocol", optimization: "optimization", version: "version" };

const na = (t = "not recorded") => el("span", { class: "na" }, t);
const line = (...c) => el("div", {}, ...c);
const link = (id, text) => el("a", { href: `/skills.html?id=${encodeURIComponent(id)}`, onclick: (ev) => { ev.preventDefault(); select(id); } }, text);

// ---- list ------------------------------------------------------------------------------------------------------------------------------------------

function filtered() {
    const q = $("f-search").value.trim().toLowerCase();
    const f = Object.fromEntries(FILTERS.map(([k]) => [k, $("f-" + k).value]));
    const dups = $("f-duplicates").checked;
    return ENTRIES.filter((e) => {
        if (statusOn.size ? !statusOn.has(e.status) : (e.status === "duplicate" && !dups)) return false;
        for (const [k, get] of FILTERS) if (f[k] && String(get(e) ?? "") !== f[k]) return false;
        if (q) {
            const hay = [e.name, e.description, e.id, e.objective.name, e.objective.situation, e.objective.metric, e.sha256, e.run_id, e.model, e.skill_id, ...e.reasons].join(" ").toLowerCase();
            if (!q.split(/\s+/).every((w) => hay.includes(w))) return false;
        }
        return true;
    });
}

function fillSelect(key, entries) {
    const sel = $("f-" + key), keep = sel.value;
    const get = FILTERS.find(([k]) => k === key)[1];
    const counts = {};
    for (const e of entries) { const v = get(e); if (v !== null && v !== undefined && v !== "") counts[String(v)] = (counts[String(v)] || 0) + 1; }
    const labels = key === "skill_class" ? DATA.skill_classes : {};
    sel.replaceChildren(el("option", { value: "" }, `any ${FILTER_LABEL[key]}`), ...Object.keys(counts).sort().map((v) => el("option", { value: v }, `${labels[v] || v} (${counts[v]})`)));
    if ([...sel.options].some((o) => o.value === keep)) sel.value = keep;
}

function renderChips() {
    const counts = DATA.status;
    $("status-chips").replaceChildren(...Object.entries(counts).filter(([, s]) => s.count).map(([k, s]) =>
        el("button", { class: `small chip-btn${statusOn.has(k) ? " on" : ""}`, type: "button", title: s.help, "aria-pressed": String(statusOn.has(k)),
            onclick: () => { statusOn.has(k) ? statusOn.delete(k) : statusOn.add(k); shown = 100; renderAll(); } }, `${s.label} (${s.count})`)));
}

function renderList() {
    const rows = filtered();
    $("count").textContent = `${rows.length} of ${ENTRIES.length}`;
    const box = $("list");
    if (!ENTRIES.length) {
        box.replaceChildren(el("div", { class: "empty" }, "No skill artifacts were found in runs/. Discovery runs (python -m skillforge.discovery run), skill libraries and diagnostic libraries appear here automatically; you can also import a skill package. The Experiments collection works without any of them."));
        return;
    }
    if (!rows.length) { box.replaceChildren(el("div", { class: "empty" }, "No skills match these filters.")); return; }
    const noProd = DATA.counts.production === 0;
    const problems = DATA.problems.length ? el("details", { class: "advanced" }, el("summary", {}, `${DATA.problems.length} artifact(s) could not be read completely`), el("pre", { class: "log" }, DATA.problems.join("\n"))) : null;
    box.replaceChildren(...(problems ? [problems] : []), ...(noProd ? [el("div", { class: "msg info" }, "No registered production skill exists in the libraries found here. Candidates below are development evidence, not accepted skills.")] : []),
        ...rows.slice(0, shown).map((e) => {
        const cb = el("input", { type: "checkbox", checked: picked.includes(e.id), "aria-label": `select ${e.name} for comparison` });
        cb.addEventListener("click", (ev) => ev.stopPropagation());
        cb.addEventListener("change", () => { picked = cb.checked ? [...picked, e.id].slice(0, 6) : picked.filter((x) => x !== e.id); renderCompareButton(); });
        const node = el("div", { class: `lib-item${e.id === selectedId ? " sel" : ""}`, tabindex: 0, role: "button", "data-id": e.id },
            el("div", { class: "t" }, cb, el("b", {}, e.name), statusBadge(e.status, DATA.status), el("span", { class: "tag" }, DATA.skill_classes[e.skill_class] || e.skill_class),
                e.version ? el("span", { class: "tag" }, `v${e.version}`) : null, e.problems.length ? el("span", { class: "badge stopped", title: e.problems.join("; ") }, "incomplete") : null),
            el("div", { class: "m" }, [e.environment, e.objective.name && `${e.objective.name}${e.objective.situation ? ` (${e.objective.situation})` : ""}`, e.model, e.search && `${e.search} search`, e.run_id && `run ${e.run_id}`].filter(Boolean).join(" · ")),
            el("div", { class: "m" }, [e.requirements ? `${e.requirements.met}/${e.requirements.total} requirements met` : "no requirement summary", e.last_stage && `last stage ${e.last_stage}`, e.optimization.status !== "none" && e.optimization.label,
                e.reasons[0]].filter(Boolean).join(" · ")));
        const open = () => select(e.id);
        node.addEventListener("click", open);
        node.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); open(); } });
        return node;
    }), ...(rows.length > shown ? [el("button", { class: "small", type: "button", onclick: () => { shown += 200; renderList(); } }, `Show ${Math.min(200, rows.length - shown)} more (${rows.length - shown} not shown)`)] : []));
}

function renderCompareButton() {
    const b = $("compare-selected");
    b.textContent = `Compare selected (${picked.length})`;
    b.disabled = picked.length < 2;
}

function renderAll() { renderChips(); renderList(); renderCompareButton(); }

// ---- detail ----------------------------------------------------------------------------------------------------------------------------------------

const DETAIL_TABS = [["overview", "Overview"], ["source", "Source"], ["evaluation", "Evaluation"], ["history", "Discovery history"], ["parameters", "Parameters"], ["experiments", "Experiments"]];

async function select(id) {
    selectedId = id;
    const my = ++seq;
    renderList();
    history.replaceState(null, "", `?id=${encodeURIComponent(id)}`);
    $("detail").replaceChildren(el("div", { class: "empty" }, "Loading…"));
    try {
        const d = await api("skills/detail?id=" + encodeURIComponent(id));
        if (my !== seq) return;
        renderDetail(d);
    } catch (err) { $("detail").replaceChildren(el("div", { class: "msg bad" }, String(err.message))); }
}

function renderDetail(d) {
    const body = el("div", { id: "tab-body" });
    const tabs = el("div", { class: "lib-tabs", role: "tablist" }, DETAIL_TABS.map(([k, label]) => el("button", { class: `small chip-btn${detailTab === k ? " on" : ""}`, type: "button", role: "tab", "data-tab": k,
        onclick: () => { detailTab = k; for (const b of tabs.children) b.classList.toggle("on", b.dataset.tab === k); loadTab(d, body); } }, label)));
    $("detail").replaceChildren(
        el("h2", { class: "detail-title" }, d.name, " ", statusBadge(d.status, DATA.status), " ", el("span", { class: "tag" }, DATA.skill_classes[d.skill_class] || d.skill_class)),
        el("div", { class: "hint" }, d.reasons.join(" · ")), tabs, body);
    loadTab(d, body);
}

async function loadTab(d, body) {
    const my = seq;
    body.replaceChildren(el("div", { class: "empty" }, "Loading…"));
    const get = (p) => api(`skills/${p}?id=${encodeURIComponent(d.id)}`);
    try {
        if (detailTab === "overview") { body.replaceChildren(overview(d)); return; }
        if (detailTab === "source") { body.replaceChildren(sourceTab(d)); return; }
        const data = await get({ evaluation: "evaluation", history: "history", parameters: "parameters", experiments: "experiments" }[detailTab]);
        if (my !== seq) return;
        const box = el("div");
        body.replaceChildren(box);
        ({ evaluation: () => renderEvaluation(box, data), history: () => historyTab(box, d, data), parameters: () => parametersTab(box, d, data), experiments: () => experimentsTab(box, data) })[detailTab]();
    } catch (err) { body.replaceChildren(el("div", { class: "msg bad" }, String(err.message))); }
}

function overview(d) {
    const a = d.source.analysis, f = d.fields, o = d.objective, api_ = d.skill_api;
    const nodes = [];
    if (d.status === "imported_unverified") nodes.push(el("div", { class: "msg warn" }, "Imported package. Everything below is what the package claims; the Lab verified only its checksums and recomputed the source hash. It is inert: it was not executed, accepted, registered or added to a manifest."));
    if (d.problems.length) nodes.push(el("div", { class: "msg warn" }, "Incomplete artifact: " + d.problems.join("; ")));
    nodes.push(sectionBox("Identity", kvTable([
        ["Name", d.name], ["Description", d.description], ["Status", el("span", {}, statusBadge(d.status, DATA.status), " ", d.reasons.join(" · "))],
        ["Environment", `${d.environment_info.label} (${d.environment_source})`], ["Skill API version", d.api_version], ["Skill version", d.version ? `v${d.version}` : null],
        ["Source hash (sha256)", d.sha256 ? el("span", { class: "mono" }, d.sha256) : null], ["Source hash check", d.source.hash_verified === null ? na("not checked") : d.source.hash_verified ? "recomputed from the stored source: matches" : el("b", {}, "MISMATCH with the recorded hash")],
        ["Behaviour fingerprint", f.behaviour_fingerprint], ["Code fingerprint (AST)", f.code_fingerprint ? shortHash(f.code_fingerprint, 24) : null]])));
    nodes.push(sectionBox("Objective and situation", kvTable([["Objective", o.name], ["Intended capability", d.objective_detail?.description], ["Situation (applicability)", o.situation], ["Metric", o.metric],
        ["Minimum coverage / effect", d.objective_detail ? `${valueText(d.objective_detail.min_coverage)} / ${valueText(d.objective_detail.min_effect)}` : null]])));
    nodes.push(sectionBox("What the code is (static scan, never executed)", a ? kvTable([
        ["Syntax", a.syntax_ok === null ? na() : a.syntax_ok ? "parses" : el("b", {}, a.syntax_error)], ["Size", `${a.lines} lines, ${a.bytes} bytes`],
        ["Actions it can return", `${a.returns.map((i) => d.environment_info.actions[i] ?? `action ${i}`).join(", ") || "no constant action"}${a.returns_none ? ", None (not applicable)" : ""}${a.returns_computed ? ", computed values" : ""}`],
        ["Helper functions used", a.helpers.length ? a.helpers.join(", ") : "none"], ["Other calls", a.calls.filter((c) => !a.helpers.includes(c)).join(", ") || "none"],
        ["Tunable parameters declared", a.parameters.length ? a.parameters.map((p) => `${p.name} = ${p.default} [${valueText(p.min)}, ${valueText(p.max)}]`).join("; ") : "none"],
        ["Skill API", api_ ? `${api_.entry} → ${api_.returns} (${api_.doc})` : na()]]) : el("div", { class: "hint" }, "No source is available.")));
    const p = d.protocol, run = d.run;
    nodes.push(sectionBox("Generation provenance and protocol", kvTable([["Provenance class", `${DATA.skill_classes[d.skill_class] || d.skill_class}${d.skill_class_source && d.skill_class_source !== "recorded" ? ` (${d.skill_class_source})` : ""}`],
        ["Origin", d.origin], ["LLM model", d.model], ["Discovery backend", d.backend], ["Search methodology", d.search], ["Knowledge bundle", d.knowledge], ["Discovery run", d.run_id],
        ["Evaluation protocol", d.protocol.label], ["Evaluator version", p.evaluator_version], ["Parameter optimization", d.optimization.label],
        ["Position in the run", d.revision ? `objective ${d.revision.objective}, proposal ${d.revision.proposal}, revision ${d.revision.revision}${d.revision.base ? `, optimized from ${d.revision.base}` : ""}` : null]])));
    nodes.push(sectionBox("Registration", kvTable([["Registered", d.registered ? `yes: library ${d.library}, ${d.skill_id} v${d.version}` : "no"], ["Production eligible", d.production_eligible ? "yes (accepted, LLM-discovered through the registered provider)" : "no"],
        ["Frozen manifests holding it", d.manifests.length ? d.manifests.map((m) => `${shortHash(m.manifest_hash, 14)} (${m.production ? "production" : "non-production"})`).join(", ") : "none"]]),
        d.registered ? null : el("div", { class: "hint" }, "Registration is a separate step performed by the discovery library after acceptance (python -m skillforge.discovery); this page cannot register, approve or edit anything.")));
    nodes.push(sectionBox("Related entries", d.related.length ? el("table", { class: "data compact" }, el("tbody", {}, d.related.map((r) => el("tr", {}, el("td", {}, link(r.id, r.name)), el("td", {}, statusBadge(r.status, DATA.status)), el("td", { class: "hint" }, r.why))))) : el("div", { class: "hint" }, "none")));
    nodes.push(sectionBox("Record completeness", kvTable([["Recorded", f.have.join(", ")], ["Not recorded", f.missing.length ? f.missing.join(", ") : "nothing missing"]]),
        el("div", { class: "actions" }, el("a", { class: "btn", href: `/api/skills/export?id=${encodeURIComponent(d.id)}` }, "Export skill package (.zip)"))));
    return el("div", {}, nodes);
}

function sourceTab(d) {
    if (!d.source.available) return el("div", { class: "msg warn" }, "No source file is available for this entry" + (d.has.source ? " (it may still be being written)." : "."));
    const nodes = [];
    if (d.source.truncated) nodes.push(el("div", { class: "msg warn" }, "The source is larger than the inspection limit and is shown truncated."));
    if (d.source.hash_verified === false) nodes.push(el("div", { class: "msg bad" }, `The stored source hashes to ${d.source.recomputed_sha256}, not the recorded ${d.source.recorded_sha256}.`));
    nodes.push(sourceViewer(d.source.text, { helpers: d.skill_api?.helpers, downloadUrl: `/api/skills/source?id=${encodeURIComponent(d.id)}`, filename: d.source.filename }),
        el("div", { class: "hint" }, `sha256 ${d.source.recomputed_sha256 ?? "not computed"} (normalized source). Helper functions of the skill API are highlighted.`));
    return el("div", {}, nodes);
}

// ---- history ---------------------------------------------------------------------------------------------------------------------------------------

function historyTab(box, d, h) {
    if (!h.available) { box.append(el("div", { class: "msg info" }, h.reason)); return; }
    if (h.note) box.append(el("div", { class: "msg warn" }, h.note));
    const independent = h.workflow === "independent";
    box.append(el("div", { class: "msg info" }, independent
        ? "Independent sampling run: candidates are separate samples from one prompt (s<k>), not revisions of each other; an optimized variant (…_p) is the same source with other parameter values."
        : h.workflow === "refine" ? `Iterative refinement run: candidates ${h.has_critic ? "were revised after evaluator and critic feedback" : "were revised after evaluator feedback; no critic ran"} (v<k> is revision k of the same proposal).` : "The workflow of this run is not recorded."));
    box.append(sectionBox("Run and generation settings", kvTable([["Run", `${h.run.run_id} (${h.run.rel})`], ["Outcome of the run", h.run_status], ["Model", h.run.model], ["Temperature", h.run.temperature], ["Backend / provider", `${h.run.backend ?? "?"} / ${h.run.provider ?? "?"}`],
        ["Knowledge bundle", h.run.knowledge], ["Objective source", h.run.objective_source], ["Evaluation mode", h.run.mode], ...Object.entries(h.settings).map(([k, v]) => [k, valueText(v)])])));
    if (h.objective) box.append(sectionBox("Original curriculum objective", kvTable([["Name", h.objective.name], ["Description", h.objective.description], ["Situation / metric", `${h.objective.situation} / ${h.objective.metric}`], ["Rationale", h.objective.rationale], ["Weakness addressed", h.objective.weakness]]),
        h.curriculum_response ? el("details", { class: "advanced" }, el("summary", {}, "Curriculum agent's raw reply"), el("pre", { class: "log" }, h.curriculum_response)) : null));
    if (h.proposal) box.append(sectionBox("Proposal", kvTable([["Name", h.proposal.name], ["Description", h.proposal.description], ["Applicability", h.proposal.applicability], ["Notes", h.proposal.notes]])));
    const c = h.candidate;
    box.append(sectionBox("Candidate record", kvTable([["Candidate", c.candidate_id], ["Outcome", c.outcome], ["Last stage", c.last_stage], ["Failed requirements", c.failed_requirements?.length ? c.failed_requirements.join(", ") : null],
        ["Generation / screening / evaluation seconds", [c.generation_s, c.screen_s, c.evaluation_s].map((x) => x ?? "—").join(" / ")], ["Format retries used", c.format_retries_used], ["Shortlist rank", c.shortlist_rank], ["Critic verdict", c.critic_verdict]])));
    if (h.search) box.append(sectionBox("Search budget and counters (objectives/<n>/search.json)", kvTable(Object.entries(h.search).map(([k, v]) => [k, valueText(v)]))));

    // lineage: independent proposals and revisions, with source diff against any related candidate
    const diffBox = el("div");
    box.append(sectionBox(`Related candidates of this objective (${h.lineage.length})`, el("div", { class: "table-wrap" }, el("table", { class: "data compact" },
        el("thead", {}, el("tr", {}, ["candidate", "relation", "outcome", "last stage", "sha256", "base / duplicate of", ""].map((x) => el("th", {}, x)))),
        el("tbody", {}, h.lineage.map((r) => el("tr", { class: r.id === h.candidate_id ? "sel" : "" }, el("td", { class: "mono" }, r.id), el("td", {}, r.relation), el("td", {}, r.outcome ?? "—"), el("td", {}, r.last_stage ?? "—"),
            el("td", { class: "mono" }, r.sha256 || "—"), el("td", { class: "mono" }, r.base || r.duplicate_of || "—"),
            el("td", {}, r.id === h.candidate_id ? null : el("button", { class: "small", type: "button", onclick: async () => {
                diffBox.replaceChildren(el("div", { class: "empty" }, "Loading…"));
                try { diffBox.replaceChildren(el("h4", {}, `Source difference: ${h.candidate_id} → ${r.id}`), diffViewer(await api(`skills/diff?a=${encodeURIComponent(d.id)}&b=${encodeURIComponent(r.entry_id)}`))); }
                catch (e) { diffBox.replaceChildren(el("div", { class: "msg warn" }, e.message)); } } }, "Diff source"))))))), diffBox));
    if (h.responses.length) box.append(sectionBox("Raw replies saved with the candidate", h.responses.map((r) => el("details", { class: "advanced" }, el("summary", {}, `${r.file}${r.truncated ? " (truncated)" : ""}`), el("pre", { class: "log" }, r.text ?? "")))));
    if (h.critique) box.append(sectionBox("Critic feedback", el("pre", { class: "log" }, JSON.stringify(h.critique, null, 1))));
    box.append(sectionBox(`LLM calls for this candidate (${h.calls.length} of ${h.calls_total} in the run)`, h.calls.length ? el("div", { class: "table-wrap" }, el("table", { class: "data compact" },
        el("thead", {}, el("tr", {}, ["#", "role", "model", "seed", "seconds", "tokens (prompt/completion)", "finish", "parsed", "problems", ""].map((x) => el("th", {}, x)))),
        el("tbody", {}, h.calls.map((x) => { const pr = el("div"); return el("tr", {}, el("td", { class: "num" }, x.index), el("td", {}, x.role), el("td", {}, x.model), el("td", {}, x.seed), el("td", { class: "num" }, x.duration_s),
            el("td", { class: "num" }, `${x.prompt_tokens ?? "?"}/${x.completion_tokens ?? "?"}`), el("td", {}, x.finish_reason), el("td", {}, x.parse_ok === null || x.parse_ok === undefined ? "—" : x.parse_ok ? "yes" : "no"),
            el("td", { class: "hint" }, (x.problems || []).join("; ")), el("td", {}, el("button", { class: "small", type: "button", onclick: async () => {
                if (pr.childNodes.length) { pr.replaceChildren(); return; }
                try { const m = await api(`skills/prompt?id=${encodeURIComponent(d.id)}&index=${x.index}`); pr.replaceChildren(...m.messages.map((mm) => el("details", { open: "" }, el("summary", {}, `${mm.role} (${fmt.int(mm.chars)} characters)`), el("pre", { class: "log" }, mm.content)))); }
                catch (e) { pr.replaceChildren(e.message); } } }, "Show prompt"), pr)); })))) : el("div", { class: "hint" }, h.calls_note || "no call is attributed to this candidate"),
        h.calls.length ? h.calls.map((x) => el("details", { class: "advanced" }, el("summary", {}, `Reply of call ${x.index}${x.response_truncated ? " (truncated)" : ""}`), el("pre", { class: "log" }, x.response))) : null));
    box.append(sectionBox(`Timeline events (${h.events.length}${h.event_lines_unreadable ? `, ${h.event_lines_unreadable} unreadable line(s) skipped` : ""})`, h.events.length ? el("details", { class: "advanced" }, el("summary", {}, "show"),
        el("pre", { class: "log" }, h.events.map((e) => JSON.stringify(e)).join("\n"))) : el("div", { class: "hint" }, "none")));
    if (h.final) box.append(sectionBox("Final discovery outcome for this objective", el("pre", { class: "log" }, JSON.stringify(h.final, null, 1))));
}

// ---- parameters ------------------------------------------------------------------------------------------------------------------------------------

function parametersTab(box, d, p) {
    box.append(el("div", { class: "hint" }, "Read from parameters.json and candidate.json; the optimizer is never re-run here."));
    if (p.static_declarations.length) box.append(sectionBox("Declarations found in the source (static scan)", el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, ["parameter", "default", "min", "max"].map((h) => el("th", {}, h)))),
        el("tbody", {}, p.static_declarations.map((x) => el("tr", {}, el("td", { class: "mono" }, x.name), el("td", {}, x.default), el("td", {}, valueText(x.min)), el("td", {}, valueText(x.max))))))));
    const el_ = p.eligibility;
    if (el_) box.append(sectionBox("Optimization eligibility", kvTable([["Declaration", el_.declaration ? `${el_.declaration.status} (${el_.declaration.attempts} attempt(s))${el_.declaration.messages?.length ? ": " + el_.declaration.messages.join(" ") : ""}` : null],
        ["Optimization record", el_.optimization ? `${el_.optimization.status}${el_.optimization.reason ? " — " + el_.optimization.reason : ""}` : null], ["Parameter sensitivity", el_.sensitivity ? valueText(el_.sensitivity) : null],
        ["Run-level counters", Object.keys(el_.run_level).length ? valueText(el_.run_level) : null]])));
    if (!p.available) { box.append(el("div", { class: "msg info" }, p.reason || "No parameter search is recorded for this entry.")); return; }
    box.append(sectionBox("Search result", kvTable([["Declared", p.declared ? p.declared.map((x) => `${x.name} default ${x.default} [${x.min}, ${x.max}] ${x.type ?? ""}`).join("; ") : null], ["Default values", valueText(p.base_values)], ["Selected values", valueText(p.chosen_values)],
        ["Changed", p.changed === null ? null : p.changed ? "yes" : "no: the defaults stayed the best"], ["Reason", p.reason], ["Evaluations / budget / grid", `${p.evaluations} / ${p.budget} / ${p.grid_points}`],
        ["Equivalent configurations skipped", p.equivalent_skipped], ["Unusable skipped", p.unusable_skipped], ["Seconds", p.seconds], ["Problems", p.problems?.length ? p.problems.join("; ") : "none"], ["Evidence used", p.evidence_note]])));
    const names = Object.keys(p.sweep);
    if (names.length) box.append(sectionBox("Evaluated parameter values and development fitness", el("div", { class: "charts" }, names.map((n) => sweepChart(
        p.sweep[n].map((pt) => ({ x: pt.value, y: pt.requirements_total ? pt.requirements_met / pt.requirements_total : null, label: pt.label, mark: pt.label === "defaults" ? "default" : (p.chosen_values?.[n] === pt.value ? "chosen" : null) })),
        { title: n, xLabel: n, yLabel: "share of development requirements met", yMin: 0, yMax: 1 }))),
        el("div", { class: "hint" }, "Orange: the declared default. Green: the selected value. Development evidence only; the frozen source is evaluated afterwards by the protocol.")));
    if (p.trace.length) box.append(el("details", { class: "advanced" }, el("summary", {}, `Every evaluated combination (${p.trace.length})`), el("div", { class: "table-wrap" }, el("table", { class: "data compact" },
        el("thead", {}, el("tr", {}, ["label", "values", "requirements met", "net benefit", "net lower bound", "failed", "sha256"].map((h) => el("th", {}, h)))),
        el("tbody", {}, p.trace.map((t) => el("tr", {}, el("td", {}, t.label ?? (t.skipped ? "skipped" : "")), el("td", { class: "mono" }, valueText(t.values)), el("td", {}, t.requirements_total ? `${t.requirements_met}/${t.requirements_total}` : "—"),
            el("td", {}, t.net ?? "—"), el("td", {}, t.net_lb ?? "—"), el("td", { class: "hint" }, (t.failed || []).join(", ")), el("td", { class: "mono" }, t.sha256 || "—"))))))));
    const ba = p.before_after;
    if (ba && Object.keys(ba).length) {
        const row = (k) => ba[k] ? [k === "base" ? "Original (LLM source, declared defaults)" : "Optimized (same source, selected values)", link(ba[k].entry_id, ba[k].candidate_id), ba[k].outcome, ba[k].evaluated ? (ba[k].requirements ? `${ba[k].requirements.met}/${ba[k].requirements.total}` : "—") : "not fully evaluated", ba[k].last_stage, ba[k].failed_requirements?.length ? ba[k].failed_requirements.join(", ") : "—"] : null;
        const diffBox = el("div");
        box.append(sectionBox("Before and after optimization", el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, ["", "candidate", "outcome", "requirements", "last stage", "failed"].map((h) => el("th", {}, h)))),
            el("tbody", {}, ["base", "optimized"].map(row).filter(Boolean).map((r) => el("tr", {}, r.map((c) => el("td", {}, c)))))),
            p.diff_ids.length === 2 ? el("button", { class: "small", type: "button", onclick: async () => diffBox.replaceChildren(diffViewer(await api(`skills/diff?a=${encodeURIComponent(p.diff_ids[0])}&b=${encodeURIComponent(p.diff_ids[1])}`))) }, "Show source difference") : el("div", { class: "hint" }, "Both sources are needed for a difference."),
            diffBox, el("div", { class: "hint" }, "Before/after outcomes come from each candidate's own record. Only candidates that reached the full evaluation have a report, and both use the same development pools.")));
    }
}

function experimentsTab(box, x) {
    box.append(el("div", { class: "hint" }, x.caveat));
    if (!x.experiments.length) { box.append(el("div", { class: "msg info" }, "No experiment on this machine recorded using this skill (matched by source hash in each run's hybrid metadata).")); return; }
    box.append(el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, ["experiment", "seed", "action", "role", "selection when training", "available", "mean run", ""].map((h) => el("th", {}, h)))),
        el("tbody", {}, x.experiments.map((r) => el("tr", {}, el("td", {}, r.name), el("td", {}, r.seed ?? "—"), el("td", { class: "num" }, r.skill.action_index ?? "—"), el("td", {}, r.role),
            el("td", { class: "num" }, r.usage_training ? fmt.pct(r.usage_training.chosen_share, 1) : "no telemetry"), el("td", { class: "num" }, r.usage_training ? fmt.pct(r.usage_training.available_share, 1) : "—"),
            el("td", { class: "num" }, r.usage_training ? fmt.num(r.usage_training.mean_run_length, 2) : "—"), el("td", {}, el("a", { href: `/library.html?id=${encodeURIComponent(r.experiment_id)}` }, "open experiment")))))));
}

// ---- compare ---------------------------------------------------------------------------------------------------------------------------------------

async function compareSelected() {
    const d = $("detail");
    d.replaceChildren(el("div", { class: "empty" }, "Comparing…"));
    try {
        const c = await api("skills/compare?ids=" + picked.map(encodeURIComponent).join(","));
        const nodes = [el("h2", {}, `Comparing ${c.rows.length} skills`)];
        for (const w of c.warnings) nodes.push(el("div", { class: "msg warn" }, w));
        nodes.push(el("div", { class: `msg ${c.comparable ? "info" : "warn"}` }, c.reading));
        const rows = [["Status", (r) => statusBadge(r.status, DATA.status)], ["Provenance", (r) => DATA.skill_classes[r.skill_class] || r.skill_class], ["Environment", (r) => r.environment],
            ["Objective", (r) => `${r.objective.name ?? "?"} / ${r.objective.situation ?? "?"} / ${r.objective.metric ?? "?"}`], ["Model", (r) => r.model], ["Search", (r) => r.search], ["Parameter optimization", (r) => r.optimization.label],
            ["Source hash", (r) => el("span", { class: "mono" }, shortHash(r.sha256, 14))], ["Behaviour fingerprint", (r) => el("span", { class: "mono" }, r.behaviour_fingerprint ?? "—")],
            ["Protocol", (r) => r.protocol.label || r.protocol.mode], ["Evaluated", (r) => r.evaluated ? "full report" : "no full report"], ["Accepted", (r) => r.accepted === null ? "—" : String(r.accepted)],
            ["Requirements met", (r) => r.requirements ? `${r.requirements.met}/${r.requirements.total}` : "—"], ["Last stage", (r) => r.last_stage ?? "—"], ["Failed requirements", (r) => (r.failed || []).join(", ") || "—"],
            ["Stages", (r) => r.stages.map((s) => `${s.key}: ${s.status}`).join("; ") || "—"], ["Measurements", (r) => valueText(r.measurements)]];
        nodes.push(el("div", { class: "table-wrap" }, el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, el("th", {}), c.rows.map((r) => el("th", {}, link(r.id, r.name))))),
            el("tbody", {}, rows.map(([label, f]) => el("tr", {}, el("td", { class: "key" }, label), c.rows.map((r) => el("td", {}, f(r)))))))));
        nodes.push(sectionBox("Source differences from the first skill", c.diffs.map((x) => el("div", {}, el("h4", {}, `${x.a.split(":").slice(-2).join(":")} → ${x.b.split(":").slice(-2).join(":")}`), diffViewer(x)))));
        nodes.push(el("div", { class: "actions" }, el("button", { class: "small", type: "button", onclick: () => { $("detail").replaceChildren(el("div", { class: "empty" }, "Select a skill.")); } }, "Close comparison")));
        d.replaceChildren(...nodes);
    } catch (err) { d.replaceChildren(el("div", { class: "msg bad" }, err.message)); }
}

// ---- manifests -------------------------------------------------------------------------------------------------------------------------------------

async function showManifests() {
    const box = $("manifest-list");
    box.replaceChildren(el("div", { class: "empty" }, "Loading…"));
    try {
        const m = await api("skills/manifests");
        box.replaceChildren(el("div", { class: "hint" }, "Frozen skill snapshots used by hybrid PPO (read-only). Building a manifest stays a discovery-library operation (python -m skillforge.discovery library snapshot)."),
            ...(m.manifests.length ? m.manifests.map((x) => el("div", { class: "lib-item", tabindex: 0, role: "button", onclick: () => openManifest(x.id) },
                el("div", { class: "t" }, el("b", {}, shortHash(x.manifest_hash, 16) || x.file), el("span", { class: `badge ${x.production ? "done" : "stopped"}` }, x.production ? "production" : "non-production")),
                el("div", { class: "m" }, `${x.skills.length} skills: ${x.skills.map((s) => s.name || s.skill_id).join(", ")} · ${x.library}`))) : [el("div", { class: "empty" }, "No manifest found. Manifests appear in <library>/manifests/ after a library snapshot.")]));
    } catch (err) { box.replaceChildren(el("div", { class: "msg bad" }, err.message)); }
}

async function openManifest(id) {
    const d = $("detail");
    d.replaceChildren(el("div", { class: "empty" }, "Loading…"));
    try {
        const m = await api("skills/manifest?id=" + encodeURIComponent(id));
        d.replaceChildren(el("h2", {}, "Manifest ", el("span", { class: "mono" }, shortHash(m.manifest_hash, 16)), " ", el("span", { class: `badge ${m.production ? "done" : "stopped"}` }, m.production ? "production" : "non-production")),
            el("div", { class: "hint" }, m.note), ...m.problems.map((p) => el("div", { class: "msg warn" }, p)),
            sectionBox("Overview", kvTable([["File", m.file], ["Skill API / language", `${m.api_version} / ${m.language}`], ["Action space", `${m.action_space_size} actions (${m.n_primitive} primitive)`], ["Environment", `${m.environment.id} — ${m.environment.source}`],
                ["Production eligibility", m.eligibility.reason], ["Skill information", m.skill_information]])),
            sectionBox("Action map", el("table", { class: "data compact" }, el("tbody", {}, m.action_map.map((a) => el("tr", {}, el("td", { class: "num" }, a.index), el("td", {}, a.kind), el("td", { class: "mono" }, a.name)))))),
            sectionBox("Skills, versions and hashes", el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, ["action", "skill", "version", "sha256", "origin", "status", "library check"].map((h) => el("th", {}, h)))),
                el("tbody", {}, m.skills.map((s) => el("tr", {}, el("td", { class: "num" }, s.action_index), el("td", {}, s.entry_id ? link(s.entry_id, s.name || s.skill_id) : (s.name || s.skill_id)), el("td", {}, s.version),
                    el("td", { class: "mono" }, shortHash(s.sha256, 14)), el("td", {}, s.origin), el("td", {}, s.entry_status ? statusBadge(s.entry_status, DATA.status) : "—"), el("td", { class: "hint" }, s.check)))))),
            sectionBox("Experiments that trained with it", m.experiments.length ? m.experiments.map((x) => el("div", {}, el("a", { href: `/library.html?id=${encodeURIComponent(x.id)}` }, x.name))) : el("div", { class: "hint" }, "none recorded on this machine")));
    } catch (err) { d.replaceChildren(el("div", { class: "msg bad" }, err.message)); }
}

// ---- import ----------------------------------------------------------------------------------------------------------------------------------------

async function importFile(file) {
    const msg = $("import-msg");
    msg.replaceChildren(el("div", { class: "msg info" }, `Validating ${file.name}…`));
    try {
        const res = await fetch("/api/skills/import", { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: await file.arrayBuffer() });
        const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        msg.replaceChildren(el("div", { class: "msg ok" }, `Imported as ${data.id}: unverified and inert (checksums verified; source hash ${data.verification.hash_matches_claim === false ? "does NOT match the package's claim" : "recomputed"}). It was not executed, accepted or registered.`));
        await load(data.id);
    } catch (err) { msg.replaceChildren(el("div", { class: "msg bad" }, `Import failed: ${err.message}`)); }
}

// ---- start -----------------------------------------------------------------------------------------------------------------------------------------

function setTab(t) {
    tab = t;
    $("catalogue").hidden = t !== "catalogue";
    $("manifest-list").hidden = t !== "manifests";
    $("title").textContent = t === "catalogue" ? "Skills" : "Skill manifests";
    $("tabs").replaceChildren(...[["catalogue", `Catalogue (${ENTRIES.length})`], ["manifests", "Manifests"]].map(([k, label]) => el("button", {
        class: `small chip-btn${tab === k ? " on" : ""}`, type: "button", role: "tab", "aria-selected": String(tab === k), onclick: () => { setTab(k); if (k === "manifests") showManifests(); } }, label)));
}

async function load(openId) {
    DATA = await api("skills");
    ENTRIES = DATA.entries;
    for (const [k] of FILTERS) fillSelect(k, ENTRIES);
    setTab(tab);
    renderAll();
    const s = DATA.sources;
    $("server-status").textContent = `${DATA.counts.total} entries · ${DATA.counts.registered} registered · ${DATA.counts.production} production · ${s.runs} discovery runs`;
    const want = openId || qs.get("id");
    if (want && ENTRIES.some((e) => e.id === want)) select(want);
}

collectionSwitch("skills");
for (const id of ["f-search", ...FILTERS.map(([k]) => "f-" + k), "f-duplicates"]) $(id).addEventListener("input", () => { shown = 100; renderList(); });
$("clear-filters").addEventListener("click", () => { for (const [k] of FILTERS) $("f-" + k).value = ""; $("f-search").value = ""; $("f-duplicates").checked = false; statusOn.clear(); shown = 100; renderAll(); });
$("compare-selected").addEventListener("click", compareSelected);
$("import-btn").addEventListener("click", () => $("import-file").click());
$("import-file").addEventListener("change", (ev) => { if (ev.target.files[0]) importFile(ev.target.files[0]); ev.target.value = ""; });
if (qs.get("q")) $("f-search").value = qs.get("q");
load().catch((err) => { $("list").replaceChildren(el("div", { class: "msg bad" }, `Could not load the skill catalogue: ${err.message}`)); });
