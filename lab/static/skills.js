// SkillForge Lab Library: the Skills collection. A read-only catalogue of skill discovery artifacts (lab/skills.py, /api/skills).
// Text from discovery artifacts and imported packages is untrusted: it is only ever inserted with el()/textContent. No skill is executed here.

let DATA = null, ENTRIES = [];
let picked = [], tab = "registered", shown = 100, mseq = 0;
let firstLoad = true;
const statusOn = new Set();
const qs = new URLSearchParams(location.search);
const FILTERS = [["capability_kind", (e) => e.capability_kind], ["environment", (e) => e.environment], ["skill_class", (e) => e.skill_class], ["objective", (e) => e.objective.name], ["situation", (e) => e.objective.situation],
                 ["run", (e) => e.run_id], ["model", (e) => e.model], ["backend", (e) => e.backend], ["search_method", (e) => e.search], ["protocol", (e) => e.protocol.label],
                 ["optimization", (e) => e.optimization.status], ["version", (e) => e.version], ["origin", (e) => e.origin]];
// workspace management (workspace.js): manage mode adds selection for archiving / deletion, age and protection filters from /api/workspace/inventory
let manage = false, INV = null;
const managed = new Set();
const ADVANCED = ["environment", "situation", "run", "model", "backend", "search_method", "protocol", "optimization", "version", "origin"];   // filters kept inside "Advanced filters"
const focusState = { showAll: false };                       // the workspace view (hidden entries, focused library) comes with /api/skills
// The five tabs of the Skill Library. Entries (skills and attempts) sort into the first three by what they are; capability sets and archived items have their own panels.
const TABS = [["registered", "Registered Skills"], ["candidates", "Discovery Candidates"], ["failed", "Failed Attempts"], ["sets", "Capability Sets"], ["archived", "Archived"]];
const ENTRY_TABS = new Set(["registered", "candidates", "failed"]);
const TAB_ALIAS = { catalogue: "registered", manifests: "sets" };                       // links and bookmarks from before the tabs were reorganized
const FAILED_STATUS = new Set(["rejected", "invalid", "duplicate"]);
const tabOf = (e) => (e.registered || e.kind === "library" ? "registered" : FAILED_STATUS.has(e.status) ? "failed" : "candidates");
const TAB_TITLE = { registered: "Registered skills", candidates: "Discovery candidates", failed: "Failed attempts", sets: "Capability sets", archived: "Archived" };
const TAB_EMPTY = {
    registered: "No registered skill is in the libraries found here. A skill is registered when a discovery library accepts and records it.",
    candidates: "No discovery candidate is waiting: candidates are attempts that passed screening or were accepted but are not registered.",
    failed: "No failed attempt is recorded: rejected, invalid and duplicate candidates appear here.",
};
const FILTER_LABEL = { capability_kind: "capability type", origin: "origin", environment: "environment", skill_class: "provenance", objective: "objective", situation: "situation", run: "run", model: "model", backend: "backend",
                       search_method: "methodology", protocol: "protocol", optimization: "optimization", version: "version" };

const na = (t = "not recorded") => el("span", { class: "na" }, t);
const line = (...c) => el("div", {}, ...c);
const link = (id, text) => el("a", { href: `/skills.html?id=${encodeURIComponent(id)}`, onclick: (ev) => { ev.preventDefault(); openSkill(id); } }, text);

// ---- card vocabulary -------------------------------------------------------------------------------------------------------------------------------

// Colour group of a card: registered, discovery candidate, reference/diagnostic, failed attempt, duplicate or unclassified.
const STATUS_GROUP = { registered_production: "registered", registered_other: "registered", accepted_unregistered: "candidate", screened: "candidate", predictive_dev: "candidate", imported_unverified: "candidate",
                       diagnostic: "reference", human_reference: "reference", rejected: "failed", invalid: "failed", duplicate: "other", unclassified: "other" };
const FAILED_STATUSES = new Set(["rejected", "invalid"]);
const groupOf = (e) => STATUS_GROUP[e.status] || "other";
const KIND_LABEL = { reactive: "Reactive", predictive: "Predictive" };
const kindLabel = (e) => KIND_LABEL[e.capability_kind] || (e.capability_kind ? String(e.capability_kind) : "Reactive");
function originLabel(e) {
    const c = e.skill_class;
    if (c === "pure_llm") return "LLM-generated";
    if (c === "llm_parameter_optimized") return "LLM-generated, tuned";
    if (c === "human_reference") return "Human reference";
    if (c === "diagnostic") return "Diagnostic";
    if (c === "mock_predictive") return "Scripted";
    return DATA.skill_classes[c] || c || "Origin not recorded";
}
const strategicObjective = (e) => e.objective.name ? `${e.objective.name}${e.objective.situation ? ` (${e.objective.situation})` : ""}` : null;
const discoveryText = (e) => {
    if (e.skill_class === "human_reference" || e.skill_class === "diagnostic") return "written by hand, not discovered";
    return [e.model, e.search && `${e.search} search`].filter(Boolean).join(" · ") || null;
};

function sortRows(rows) {
    const mode = $("f-sort").value;
    if (mode === "default") return rows;
    const ratio = (e) => e.requirements && e.requirements.total ? e.requirements.met / e.requirements.total : -1;
    const by = { name: (a, b) => (a.name || "").localeCompare(b.name || ""), requirements: (a, b) => ratio(b) - ratio(a) || (a.name || "").localeCompare(b.name || ""),
        version: (a, b) => (Number(b.version) || 0) - (Number(a.version) || 0) || (a.name || "").localeCompare(b.name || ""), run: (a, b) => String(b.run_id || "").localeCompare(String(a.run_id || "")) };
    return [...rows].sort(by[mode]);
}

// ---- list ------------------------------------------------------------------------------------------------------------------------------------------

function filtered() {
    const q = $("f-search").value.trim().toLowerCase();
    const f = Object.fromEntries(FILTERS.map(([k]) => [k, $("f-" + k).value]));
    const dups = $("f-duplicates").checked;
    const ageF = manage ? $("f-age").value : "", protF = manage ? $("f-protected").value : "";
    const now = Date.now() / 1000;
    const view = DATA.workspace_view || {}, showHidden = $("f-hidden").checked;
    const rows = ENTRIES.filter((e) => {
        if (tabOf(e) !== tab) return false;
        if (e.hidden && !showHidden) return false;
        if (view.focus && !focusState.showAll && e.workspace_library !== view.focus) return false;
        if (statusOn.size ? !statusOn.has(e.status) : (e.status === "duplicate" && !dups)) return false;
        if (manage && INV) {
            const w = INV[e.id];
            if (protF && (!w || w.protected !== (protF === "yes"))) return false;
            if (ageF) {
                const days = Number(ageF.slice(1)), t = w?.created;
                if (!t || (ageF[0] === "o" ? now - t < days * 86400 : now - t > days * 86400)) return false;
            }
        }
        for (const [k, get] of FILTERS) if (f[k] && String(get(e) ?? "") !== f[k]) return false;
        if (q) {
            const hay = [e.name, e.description, e.id, e.objective.name, e.objective.situation, e.objective.metric, e.sha256, e.run_id, e.model, e.skill_id, ...e.reasons].join(" ").toLowerCase();
            if (!q.split(/\s+/).every((w) => hay.includes(w))) return false;
        }
        return true;
    });
    return sortRows(rows);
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
    const counts = {};
    for (const e of ENTRIES) if (tabOf(e) === tab && !e.hidden) counts[e.status] = (counts[e.status] || 0) + 1;
    const order = Object.keys(DATA.status).sort((a, b) => DATA.status[a].order - DATA.status[b].order);
    $("status-chips").replaceChildren(...order.filter((k) => counts[k]).map((k) => [k, { ...DATA.status[k], count: counts[k] }]).map(([k, s]) =>
        el("button", { class: `small chip-btn${statusOn.has(k) ? " on" : ""}`, type: "button", title: s.help, "aria-pressed": String(statusOn.has(k)),
            onclick: () => { statusOn.has(k) ? statusOn.delete(k) : statusOn.add(k); shown = 100; renderAll(); } }, `${s.label} (${s.count})`)));
}

// ---- Code mode of a card: the saved source, loaded on demand, read-only, one state per card ------------------------------------------------------------------

const codeOn = new Set();                       // ids of cards currently showing code
const codeView = new Map();                     // id -> chosen view (saved | normalized | original | repaired)
const codeCache = new Map();                    // "id|view" -> /api/skills/code answer
const MAX_CARD_LINES = 800;

function codePanel(e) {
    const panel = el("div", { class: "sk-codepanel" });
    for (const ev of ["click", "dblclick", "mousedown", "keydown", "keyup"]) panel.addEventListener(ev, (x) => x.stopPropagation());     // never opens the details tab or changes the selection
    const paint = (d, err) => {
        if (err) { panel.replaceChildren(el("div", { class: "msg bad" }, err)); return; }
        if (!d) { panel.replaceChildren(el("div", { class: "empty" }, "Loading source\u2026")); return; }
        const view = d.view, helpers = new Set(d.helpers || []);
        const pick = el("select", { "aria-label": `source version of ${e.name}`, title: "which stored text to show" },
            d.views.map((v) => el("option", { value: v.key, selected: v.key === view, disabled: !v.available }, v.available ? v.label : `${v.label} (none stored)`)));
        pick.addEventListener("change", () => { codeView.set(e.id, pick.value); show(); });
        const lines = d.text === null ? null : String(d.text).replace(/\r\n/g, "\n").replace(/\n$/, "").split("\n");
        const copy = el("button", { class: "small sk-copy", type: "button", disabled: lines === null, onclick: () => copyText(d.text) }, "Copy code");
        const bar = el("div", { class: "sk-codebar" }, pick, el("span", { class: "tag", title: d.variant_note }, d.variant), copy,
            el("span", { class: "hint" }, lines === null ? "not available" : `${lines.length} lines${d.truncated ? " (truncated)" : ""} \u00b7 read-only`));
        const scroll = lines === null ? el("div", { class: "empty" }, `No ${d.label.toLowerCase()} is stored for this entry.`)
            : el("div", { class: "src-code sk-codescroll", role: "region", "aria-label": `${d.label} of ${e.name} (read only)`, tabindex: 0 },
                lines.slice(0, MAX_CARD_LINES).map((l, i) => el("div", { class: "src-line" }, el("span", { class: "src-no" }, String(i + 1)), el("span", { class: "src-text" }, highlightLine(l, helpers)))),
                lines.length > MAX_CARD_LINES ? el("div", { class: "hint", style: "padding:4px 12px" }, `${lines.length - MAX_CARD_LINES} more lines: open the details for the whole file.`) : null);
        panel.replaceChildren(bar, scroll);
    };
    const show = async () => {
        const view = codeView.get(e.id) || "saved", key = `${e.id}|${view}`;
        if (codeCache.has(key)) { paint(codeCache.get(key)); return; }
        paint(null);
        try { const d = await api(`skills/code?id=${encodeURIComponent(e.id)}&view=${view}`); codeCache.set(key, d); if (codeOn.has(e.id)) paint(d); }
        catch (err) { paint(null, `Could not load the source: ${err.message}`); }
    };
    show();
    return panel;
}

function skillCard(e) {
    const w = manage && INV ? INV[e.id] : null;
    const cb = manage
        ? el("input", { type: "checkbox", class: "ws-pick", checked: managed.has(e.id), "aria-label": `select ${e.name} for archiving or deletion` })
        : el("input", { type: "checkbox", class: "cmp-pick", checked: picked.includes(e.id), "aria-label": `select ${e.name} for comparison`, title: "select for comparison" });
    const req = e.requirements, pct = req && req.total ? Math.round(100 * req.met / req.total) : null;
    const fact = (k, v) => el("div", { class: "sk-fact", title: v ? `${k}: ${v}` : `${k}: not recorded` }, el("span", { class: "k" }, k), v ? el("span", { class: "v" }, v) : el("span", { class: "v na" }, "not recorded"));
    const evalText = [req ? `${req.met}/${req.total} requirements met` : "no requirement summary", e.last_stage && `stage ${e.last_stage}`, e.optimization.status !== "none" && e.optimization.label].filter(Boolean).join(" · ");
    const detailsNodes = [
        el("div", { class: "sk-facts" }, fact("Objective", strategicObjective(e)), fact("Discovery", discoveryText(e)), fact("Protocol", e.protocol.label)),
        el("div", { class: "sk-desc", title: e.description || "" }, e.description || e.reasons[0] || "No description recorded."),
        el("div", { class: "sk-eval", title: e.failed_requirements?.length ? `not met: ${e.failed_requirements.join(", ")}` : evalText },
            el("div", { class: "sk-bar" }, el("i", { style: `width:${pct ?? 0}%` })), el("span", {}, evalText))];
    const body = el("div", { class: "sk-body" });
    const hasSource = !!(e.has && e.has.source);
    const mkBtn = (key, label) => el("button", { type: "button", class: "sk-tg", "data-mode": key, disabled: key === "code" && !hasSource, title: key === "code" ? (hasSource ? "show the saved source in this card" : "no source is stored for this entry") : "show the card's details",
        onclick: (ev) => { ev.stopPropagation(); key === "code" ? codeOn.add(e.id) : codeOn.delete(e.id); paintBody(); } }, label);
    const toggle = el("div", { class: "sk-toggle", role: "group", "aria-label": `View of ${e.name}` }, mkBtn("details", "Details"), mkBtn("code", "Code"));
    toggle.addEventListener("click", (ev) => ev.stopPropagation());
    toggle.addEventListener("keydown", (ev) => ev.stopPropagation());
    function paintBody() {
        const on = codeOn.has(e.id) && hasSource;
        node.classList.toggle("is-code", on);
        for (const b of toggle.children) { const active = (b.dataset.mode === "code") === on; b.classList.toggle("on", active); b.setAttribute("aria-pressed", String(active)); }
        body.replaceChildren(...(on ? [codePanel(e)] : detailsNodes));
    }
    const node = el("div", { class: `lib-item sk-card g-${groupOf(e)}${isOpen(e.id) ? " sel" : ""}${manage && managed.has(e.id) ? " is-selected" : ""}${w ? (w.protected ? " is-protected" : " is-removable") : ""}${e.hidden ? " is-hidden" : ""}`,
        tabindex: 0, role: "button", "data-id": e.id, "aria-label": `${e.name}: open details` },
        el("div", { class: "t" },
            el("div", { class: "sk-name" }, cb, el("b", { title: e.name }, e.name), e.version ? el("span", { class: "tag sk-ver" }, `v${e.version}`) : null, toggle),
            el("div", { class: "sk-badges" }, statusBadge(e.status, DATA.status), el("span", { class: "tag" }, kindLabel(e)), el("span", { class: "tag" }, originLabel(e)),
                e.problems.length ? el("span", { class: "badge stopped", title: e.problems.join("; ") }, "incomplete") : null,
                e.hidden ? el("span", { class: "badge stopped", title: "hidden from the active workspace; its files are untouched" }, "hidden") : null,
                w && w.protected ? el("span", { class: "badge protected", title: w.reasons.slice(0, 6).map(WS.reasonText).join("\n") }, `protected: ${w.reasons[0].label}`) : null,
                w && !w.protected ? el("span", { class: "badge done", title: "no dependency found; it can be archived or deleted" }, "removable") : null,
                w ? el("span", { class: "hint" }, `${WS.size(w.bytes)} · ${WS.age(w.created)} old`) : null)),
        body);
    paintBody();
    cb.addEventListener("click", (ev) => ev.stopPropagation());
    cb.addEventListener("change", () => {
        if (manage) { cb.checked ? managed.add(e.id) : managed.delete(e.id); node.classList.toggle("is-selected", cb.checked); renderManageBar(); return; }
        picked = cb.checked ? [...picked, e.id].slice(0, 6) : picked.filter((x) => x !== e.id); renderCompareButton();
    });
    node.addEventListener("click", () => openSkill(e.id));
    node.addEventListener("keydown", (ev) => { if (ev.target === node && (ev.key === "Enter" || ev.key === " ")) { ev.preventDefault(); openSkill(e.id); } });
    return node;
}

// an empty catalogue or tab: what it will hold and the two ways to fill it
function emptyState(title, text) {
    return el("div", { class: "empty-state sk-full", id: "skills-empty" }, el("b", {}, title), text ? el("div", { class: "hint" }, text) : null,
        el("div", { class: "actions" }, el("a", { class: "btn primary-link", href: "/discovery.html" }, "Discover your first skill"),
            el("button", { class: "small", type: "button", onclick: () => $("import-file").click() }, "Import a skill")));
}

function renderList() {
    if (!ENTRY_TABS.has(tab)) { $("count").textContent = ""; return; }
    const rows = filtered();
    const inTab = ENTRIES.filter((e) => tabOf(e) === tab).length;
    $("count").textContent = `${rows.length} of ${inTab}`;
    const box = $("list");
    if (!ENTRIES.length) {
        box.replaceChildren(emptyState("No skills yet", "Discovery runs write their candidates and accepted skills here: registered skills, discovery candidates and failed attempts each get a tab. You can also import a skill package; it stays unverified until it is evaluated here."));
        return;
    }
    if (!inTab) { box.replaceChildren(emptyState(TAB_EMPTY[tab])); return; }
    if (!rows.length) { box.replaceChildren(el("div", { class: "empty sk-full" }, "No skills match these filters.")); return; }
    const noProd = tab === "registered" && DATA.counts.production === 0;
    const problems = DATA.problems.length ? el("details", { class: "advanced sk-full" }, el("summary", {}, `${DATA.problems.length} artifact(s) could not be read completely`), el("pre", { class: "log" }, DATA.problems.join("\n"))) : null;
    box.replaceChildren(...(problems ? [problems] : []), ...(noProd ? [el("div", { class: "msg info sk-full" }, "No registered production skill exists in the libraries found here. The skills below are registered but are not production skills.")] : []),
        ...rows.slice(0, shown).map(skillCard),
        ...(rows.length > shown ? [el("button", { class: "small sk-full", type: "button", onclick: () => { shown += 200; renderList(); } }, `Show ${Math.min(200, rows.length - shown)} more (${rows.length - shown} not shown)`)] : []));
}

function renderCompareButton() {
    const b = $("compare-selected");
    b.textContent = `Compare selected (${picked.length})`;
    b.disabled = picked.length < 2;
    refreshDocActions();                        // the comparison buttons of open skill tabs follow the selection
}

function renderAdvancedSummary() {
    const active = FILTERS.filter(([k]) => ADVANCED.includes(k) && $("f-" + k).value).length;
    $("adv-summary").textContent = active ? `Advanced filters (${active} active)` : "Advanced filters";
}

function renderTabBar() {
    const n = { registered: 0, candidates: 0, failed: 0 };
    for (const e of ENTRIES) if (!e.hidden) n[tabOf(e)]++;
    const counts = { ...n, sets: CapSets.isLoaded() ? CapSets.sets().length : null, archived: ARCHIVED_COUNT };
    $("tabs").replaceChildren(...TABS.map(([k, label]) => el("button", { class: `small chip-btn${tab === k ? " on" : ""}`, type: "button", role: "tab", "data-tab": k, "aria-selected": String(tab === k),
        onclick: () => { setTab(k); } }, counts[k] === null || counts[k] === undefined ? label : `${label} (${counts[k]})`)));
}

function renderChrome() {
    const entryTab = ENTRY_TABS.has(tab);
    $("catalogue").hidden = !entryTab;
    $("sets-list").hidden = tab !== "sets";
    $("archive-list").hidden = tab !== "archived";
    $("title").textContent = TAB_TITLE[tab];
    $("dup-label").hidden = tab !== "failed";
    $("compare-selected").hidden = manage || !entryTab;
    $("manage-bar").hidden = !(manage && entryTab);
    renderTabBar();
}

function renderAll() { renderChrome(); renderChips(); renderList(); renderCompareButton(); renderManageBar(); renderAdvancedSummary(); }

// ---- workspace management ---------------------------------------------------------------------------------------------------------------------

async function loadInventory() {
    $("m-usage").textContent = "checking dependencies…";
    try {
        const inv = await api("workspace/inventory");
        INV = Object.fromEntries(inv.entries.map((e) => [e.id, e]));
        const t = inv.totals;
        $("m-usage").textContent = `${t.protected_entries} of ${t.entries} entries protected · discovery runs ${WS.size(t.discovery_bytes)} · archived ${t.archived_items} item(s), ${WS.size(t.archive_bytes)}`
            + (inv.jobs_checked ? "" : " · Lab jobs not checked");
    } catch (e) { INV = null; $("m-usage").textContent = `inventory failed: ${e.message}`; }
    for (const id of [...managed]) if (!ENTRIES.some((x) => x.id === id)) managed.delete(id);
    renderAll();
}

function setManage(on) {
    manage = on;
    $("manage-toggle").textContent = on ? "Leave manage mode" : "Manage workspace…";
    $("legend-manage").hidden = !on;
    CapSets.setManage(on);
    if (on && !INV) loadInventory(); else renderAll();
}

function renderManageBar() {
    if (!$("manage-bar")) return;
    const ids = [...managed];
    const prot = INV ? ids.filter((id) => INV[id]?.protected).length : 0;
    const bytes = INV ? ids.reduce((s, id) => s + (INV[id]?.bytes || 0), 0) : 0;
    $("bulk-bar").hidden = !manage || !ids.length || !ENTRY_TABS.has(tab);
    $("m-count").textContent = `${ids.length} selected${ids.length ? ` (${WS.size(bytes)}${prot ? `, ${prot} protected: ${prot > 1 ? "they" : "it"} will be skipped by archive and delete` : ""})` : ""}`;
    $("m-archive").disabled = $("m-delete").disabled = !ids.length;
    $("m-hide").disabled = !ids.some((id) => !ENTRIES.find((e) => e.id === id)?.hidden);
    $("m-unhide").disabled = !ids.some((id) => ENTRIES.find((e) => e.id === id)?.hidden);
}

function renderView() {
    const v = DATA.workspace_view || {};
    $("hidden-count").textContent = v.hidden ? `(${v.hidden})` : "";
    WS.focusBanner($("ws-focus"), v, focusState, { what: "entries", onToggle: () => { shown = 100; renderList(); }, onChange: () => afterChange() });
}

async function hideSelected(unhide) {
    const ids = [...managed];
    try {
        const r = unhide ? await WS.unhide(ids) : await WS.hide(ids);
        toast(unhide ? `Unhid ${ids.length} entr(ies)` : `Hid ${ids.length - (r.refused || []).length} entr(ies)${(r.refused || []).length ? `; ${r.refused.length} not hideable (registered versions)` : ""}`);
    } catch (e) { toast(e.message); }
    await afterChange();
}

async function afterChange() {
    managed.clear();
    INV = null;
    await load();
    if (manage) await loadInventory();
}

// ---- detail ----------------------------------------------------------------------------------------------------------------------------------------

// The sections of a skill's details tab. "Models" lists the experiments that used the skill; "Provenance" collects identity hashes, generation provenance, related entries and record completeness.
const DETAIL_TABS = [["overview", "Overview"], ["source", "Source code"], ["evaluation", "Evaluation results"], ["history", "Discovery history"], ["parameters", "Parameters"], ["provenance", "Provenance"], ["experiments", "Models"]];

// ---- page views (skills.html #doc-tabs): the Catalogue tab, one closable tab per opened skill and one for the comparison --------------------------------
// Switching views only hides and shows panes: the catalogue (search, filters, chips, selection, loaded cards, Code toggles) is never rebuilt by it, and each
// view keeps its own scroll position. Each opened view keeps its own state: data, section and a request token that drops late answers.

const DOCS = [];                       // opened views, in tab order: { key, kind: "skill" | "compare", id, label, pane, title, sub, actions, tabs, body, d, section, seq, scrollY }
let activeDoc = "catalogue", catalogueY = 0;
const docOf = (key) => DOCS.find((x) => x.key === key);
const isOpen = (id) => DOCS.some((x) => x.kind === "skill" && x.id === id);
const skillLabel = (x) => `${x.name || x.id}${x.version ? ` v${x.version}` : ""}`;

function renderDocTabs() {
    const item = (key, label, title, closable) => {
        const on = key === activeDoc;
        return el("span", { class: `subtab sk-doctab${on ? " on" : ""}`, "data-doc": key },
            el("button", { type: "button", class: "sk-doctab-btn", role: "tab", "aria-selected": String(on), tabindex: on ? 0 : -1, title, onclick: () => showDoc(key) }, label),
            closable ? el("button", { type: "button", class: "sk-doctab-x", "aria-label": `Close ${label}`, title: `Close ${label}`, onclick: (ev) => { ev.stopPropagation(); closeDoc(key); } }, "\u00d7") : null);
    };
    $("doc-tabs").replaceChildren(item("catalogue", "Catalogue", "skills, discovery candidates, failed attempts, capability sets and the archive", false),
        ...DOCS.map((x) => item(x.key, x.label, x.kind === "skill" ? `${x.label}: skill details` : x.label, true)));
}

function focusDocTab(key) {
    const t = [...$("doc-tabs").children].find((c) => c.dataset.doc === key);
    if (t) t.querySelector(".sk-doctab-btn").focus({ preventScroll: true });
}

function syncUrl() {
    const p = new URLSearchParams(location.search), cur = docOf(activeDoc);
    p.delete("id");
    p.delete("set");
    if (cur && cur.kind === "skill") p.set("id", cur.id);
    history.replaceState(null, "", location.pathname + (p.toString() ? `?${p}` : ""));
}

function showDoc(key) {
    if (key !== "catalogue" && !docOf(key)) key = "catalogue";
    if (key !== activeDoc) {
        if (activeDoc === "catalogue") catalogueY = window.scrollY; else if (docOf(activeDoc)) docOf(activeDoc).scrollY = window.scrollY;
        activeDoc = key;
        $("doc-catalogue").hidden = key !== "catalogue";
        for (const x of DOCS) x.pane.hidden = x.key !== key;
        window.scrollTo(0, key === "catalogue" ? catalogueY : docOf(key).scrollY);
    }
    renderDocTabs();
    syncUrl();
}

function closeDoc(key) {
    const i = DOCS.findIndex((x) => x.key === key);
    if (i < 0) return;
    const [x] = DOCS.splice(i, 1);
    x.seq++;                                   // a reply still on its way finds no view
    x.pane.remove();
    if (activeDoc === key) {                   // closing the open view shows the tab to its left (the catalogue for the first one)
        activeDoc = null;
        showDoc(i > 0 ? DOCS[i - 1].key : "catalogue");
        focusDocTab(activeDoc);
    } else renderDocTabs();
    markOpen();
}

function makeDoc(key, kind, label) {
    const x = { key, kind, label, d: null, section: "overview", seq: 0, scrollY: 0,
        title: el("h2", { class: "detail-title" }), sub: el("div", { class: "sk-m-sub hint" }), actions: el("div", { class: "sk-doc-actions" }),
        tabs: el("div", { class: "lib-tabs sk-doc-tabs", role: "tablist", "aria-label": "sections", hidden: true }), body: el("div", { class: "sk-tab-body" }) };
    x.pane = el("section", { class: "panel sk-doc", role: "tabpanel", "data-doc": key, "aria-label": label, hidden: true },
        el("div", { class: "sk-doc-head" }, el("div", { class: "sk-m-titles" }, x.title, x.sub), x.actions), x.tabs, x.body);
    $("doc-panes").append(x.pane);
    DOCS.push(x);
    return x;
}

function setDocHead(x, title, sub, ...badges) {
    x.title.replaceChildren(title, ...badges.filter(Boolean).flatMap((b) => [" ", b]));
    x.sub.textContent = sub || "";
}

// cards of skills that are open in a tab are outlined
function markOpen() {
    for (const c of document.querySelectorAll("#list .lib-item")) c.classList.toggle("sel", isOpen(c.dataset.id));
}

$("doc-tabs").addEventListener("keydown", (ev) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(ev.key) || !ev.target.classList.contains("sk-doctab-btn")) return;
    const keys = ["catalogue", ...DOCS.map((x) => x.key)], i = keys.indexOf(ev.target.parentElement.dataset.doc);
    const j = ev.key === "Home" ? 0 : ev.key === "End" ? keys.length - 1 : (i + (ev.key === "ArrowRight" ? 1 : -1) + keys.length) % keys.length;
    ev.preventDefault();
    showDoc(keys[j]);
    focusDocTab(keys[j]);
});

// ---- the capability-set dialog (skills.html #sk-modal), driven by capsets.js through window.SKM: header, section tabs, scrollable body #detail, footer;
// Escape, the close button and a click on the backdrop close it. Skill details and the comparison open as page tabs instead. --------------------------------

const M = { opener: null, scrollY: 0 };

function modalShow() {
    const root = $("sk-modal");
    if (!root.hidden) return;
    M.opener = document.activeElement;
    M.scrollY = window.scrollY;
    root.hidden = false;
    document.body.classList.add("sk-modal-open");
    $("sk-m-close").focus({ preventScroll: true });
}

function modalClose() {
    const root = $("sk-modal");
    if (root.hidden) return;
    mseq++;
    root.hidden = true;
    document.body.classList.remove("sk-modal-open");
    CapSets.closed();
    syncUrl();                                     // drops ?set=, keeps the open skill tab's ?id=
    window.scrollTo(0, M.scrollY);                 // the catalogue, its filters and its search text were never touched
    if (M.opener && M.opener.isConnected) M.opener.focus({ preventScroll: true });
    M.opener = null;
}

function setModalHead(title, sub, ...badges) {
    $("sk-m-title").replaceChildren(title, ...badges.filter(Boolean).flatMap((b) => [" ", b]));
    $("sk-m-sub").textContent = sub || "";
}

function setModalFoot(...nodes) {
    $("sk-m-foot").replaceChildren(el("span", { class: "hint sk-foot-hint" }, "Esc closes"), el("span", { class: "sk-spacer" }), ...nodes.filter(Boolean),
        el("button", { type: "button", class: "small", onclick: modalClose }, "Close"));
}

document.addEventListener("keydown", (ev) => {
    const root = $("sk-modal");
    if (root.hidden || document.querySelector(".ws-backdrop")) return;            // a workspace preview dialog on top handles its own keys
    if (ev.key === "Escape") { ev.preventDefault(); modalClose(); return; }
    if (ev.key !== "Tab") return;
    const f = [...root.querySelectorAll("button:not([disabled]), a[href], input:not([disabled]), select, textarea, [tabindex='0']")].filter((n) => n.offsetParent !== null);
    if (!f.length) return;
    const first = f[0], last = f[f.length - 1];
    if (ev.shiftKey && (document.activeElement === first || !root.contains(document.activeElement))) { ev.preventDefault(); last.focus(); }
    else if (!ev.shiftKey && document.activeElement === last) { ev.preventDefault(); first.focus(); }
});
$("sk-modal").addEventListener("mousedown", (ev) => { if (ev.target === $("sk-modal")) modalClose(); });
$("sk-m-close").addEventListener("click", modalClose);

// ---- one skill -------------------------------------------------------------------------------------------------------------------------------------

// Opens the skill in its own tab, or shows its tab when it is already open.
function openSkill(id) {
    const key = "skill:" + id;
    if (!docOf(key)) {
        const e = ENTRIES.find((x) => x.id === id);
        const x = makeDoc(key, "skill", e ? skillLabel(e) : id);
        x.id = id;
        loadSkill(x, e);
    }
    showDoc(key);
    markOpen();
}

async function loadSkill(x, e) {
    setDocHead(x, e ? e.name : x.id, e ? e.reasons.join(" · ") : "", e ? statusBadge(e.status, DATA.status) : null, e ? el("span", { class: "tag" }, originLabel(e)) : null);
    renderSections(x);
    x.body.replaceChildren(el("div", { class: "empty" }, "Loading…"));
    const my = ++x.seq;
    try {
        const d = await api("skills/detail?id=" + encodeURIComponent(x.id));
        if (my !== x.seq) return;
        x.d = d;
        x.pane.dataset.loaded = "1";
        renderSkill(x);
    } catch (err) { if (my === x.seq) x.body.replaceChildren(el("div", { class: "msg bad" }, String(err.message))); }
}

function renderSkill(x) {
    const d = x.d;
    setDocHead(x, d.name, d.reasons.join(" · "), statusBadge(d.status, DATA.status), el("span", { class: "tag" }, DATA.skill_classes[d.skill_class] || d.skill_class), d.version ? el("span", { class: "tag" }, `v${d.version}`) : null);
    x.label = skillLabel(d);
    x.pane.setAttribute("aria-label", x.label);
    renderDocTabs();
    renderSections(x);
    renderSkillActions(x);
    loadSection(x);
}

function renderSections(x) {
    x.tabs.hidden = false;
    x.tabs.replaceChildren(...DETAIL_TABS.map(([k, label]) => el("button", { class: `small chip-btn${x.section === k ? " on" : ""}`, type: "button", role: "tab", "aria-selected": String(x.section === k), "data-tab": k,
        onclick: () => {
            x.section = k;
            for (const b of x.tabs.children) { const on = b.dataset.tab === k; b.classList.toggle("on", on); b.setAttribute("aria-selected", String(on)); }
            if (x.d) loadSection(x, true);
        } }, label)));
}

// The management controls of one skill tab. Archive and delete open the workspace preview dialog, which asks for confirmation before anything changes.
function renderSkillActions(x) {
    const d = x.d, w = manage && INV ? INV[d.id] : null, inCompare = picked.includes(d.id);
    x.actions.replaceChildren(...[
        w ? el("button", { class: "small", type: "button", onclick: () => WS.preview("archive", { ids: [d.id] }, { onDone: () => { closeDoc(x.key); afterChange(); } }) }, "Archive…") : null,
        w ? el("button", { class: "small danger", type: "button", onclick: () => WS.preview("delete", { ids: [d.id] }, { onDone: () => { closeDoc(x.key); afterChange(); } }) }, "Permanent delete…") : null,
        el("button", { class: "small", type: "button", title: "add this skill to the comparison (up to 6)", onclick: () => {
            picked = picked.includes(d.id) ? picked.filter((v) => v !== d.id) : [...picked, d.id].slice(0, 6);
            renderList(); renderCompareButton();
        } }, inCompare ? "Remove from comparison" : "Add to comparison"),
        picked.length >= 2 ? el("button", { class: "small", type: "button", onclick: compareSelected }, `Compare selected (${picked.length})`) : null,
        el("a", { class: "btn small", href: `/api/skills/export?id=${encodeURIComponent(d.id)}`, title: "download this skill as a package (.zip)" }, "Export skill package")].filter(Boolean));
}

function refreshDocActions() {
    for (const x of DOCS) if (x.kind === "skill" && x.d) renderSkillActions(x);
}

async function loadSection(x, chosen) {
    const d = x.d, body = x.body, my = ++x.seq, section = x.section;
    if (chosen) {                              // a section picked further down the page starts at the top of the details
        const top = x.pane.getBoundingClientRect().top - $("doc-tabs").offsetHeight;
        if (top < 0) window.scrollTo(0, window.scrollY + top - 8);
    }
    body.replaceChildren(el("div", { class: "empty" }, "Loading…"));
    const get = (p) => api(`skills/${p}?id=${encodeURIComponent(d.id)}`);
    try {
        if (section === "overview") { body.replaceChildren(overview(d)); return; }
        if (section === "source") { body.replaceChildren(sourceTab(d)); return; }
        if (section === "provenance") { body.replaceChildren(provenance(d)); return; }
        const data = await get({ evaluation: "evaluation", history: "history", parameters: "parameters", experiments: "experiments" }[section]);
        if (my !== x.seq) return;
        const box = el("div");
        body.replaceChildren(box);
        ({ evaluation: () => renderEvaluation(box, data), history: () => historyTab(box, d, data), parameters: () => parametersTab(box, d, data), experiments: () => experimentsTab(box, data) })[section]();
    } catch (err) { if (my === x.seq) body.replaceChildren(el("div", { class: "msg bad" }, String(err.message))); }
}

function overview(d) {
    const a = d.source.analysis, o = d.objective, api_ = d.skill_api, e = ENTRIES.find((x) => x.id === d.id) || d, req = e.requirements;
    const nodes = [];
    if (d.status === "imported_unverified") nodes.push(el("div", { class: "msg warn" }, "Imported package. Everything below is what the package claims; the Lab verified only its checksums and recomputed the source hash. It is inert: it was not executed, accepted, registered or added to a manifest."));
    if (d.problems.length) nodes.push(el("div", { class: "msg warn" }, "Incomplete artifact: " + d.problems.join("; ")));
    nodes.push(sectionBox("Summary", kvTable([
        ["Name", d.name], ["Description", d.description], ["Status", el("span", {}, statusBadge(d.status, DATA.status), " ", d.reasons.join(" · "))],
        ["Capability type", kindLabel(e)], ["Origin", originLabel(e)], ["Environment", `${d.environment_info.label} (${d.environment_source})`], ["Skill version", d.version ? `v${d.version}` : null], ["Skill API version", d.api_version]])));
    nodes.push(sectionBox("Objective and situation", kvTable([["Objective", o.name], ["Intended capability", d.objective_detail?.description], ["Situation (applicability)", o.situation], ["Metric", o.metric],
        ["Minimum coverage / effect", d.objective_detail ? `${valueText(d.objective_detail.min_coverage)} / ${valueText(d.objective_detail.min_effect)}` : null]])));
    nodes.push(sectionBox("Evaluation summary", kvTable([["Evaluation protocol", d.protocol.label], ["Requirements met", req ? `${req.met} of ${req.total}` : null], ["Last stage reached", e.last_stage],
        ["Failed requirements", e.failed_requirements?.length ? e.failed_requirements.join(", ") : (req ? "none" : null)], ["Parameter optimization", d.optimization.label]]),
        el("div", { class: "hint" }, "The full stage-by-stage report is in the Evaluation results tab.")));
    nodes.push(sectionBox("Registration", kvTable([["Registered", d.registered ? `yes: library ${d.library}, ${d.skill_id} v${d.version}` : "no"], ["Production eligible", d.production_eligible ? "yes (accepted, LLM-discovered through the registered provider)" : "no"],
        ["Capability sets holding it", d.manifests.length ? el("div", {}, d.manifests.map((m) => { const cs = CapSets.byId(m.manifest_hash);
            return el("div", {}, cs ? el("a", { href: `/skills.html?set=${encodeURIComponent(cs.id)}`, onclick: (ev) => { ev.preventDefault(); showDoc("catalogue"); setTab("sets", true); CapSets.open(cs.id); } }, cs.name)
                : el("span", { class: "mono" }, shortHash(m.manifest_hash, 14)), ` (${m.production ? "production" : "non-production"})`); })) : "none"]]),
        d.registered ? null : el("div", { class: "hint" }, "Registration is a separate step performed by the discovery library after acceptance (python -m skillforge.discovery); this page cannot register, approve or edit anything.")));
    nodes.push(sectionBox("What the code is (static scan, never executed)", a ? kvTable([
        ["Syntax", a.syntax_ok === null ? na() : a.syntax_ok ? "parses" : el("b", {}, a.syntax_error)], ["Size", `${a.lines} lines, ${a.bytes} bytes`],
        ["Actions it can return", `${a.returns.map((i) => d.environment_info.actions[i] ?? `action ${i}`).join(", ") || "no constant action"}${a.returns_none ? ", None (not applicable)" : ""}${a.returns_computed ? ", computed values" : ""}`],
        ["Helper functions used", a.helpers.length ? a.helpers.join(", ") : "none"], ["Other calls", a.calls.filter((c) => !a.helpers.includes(c)).join(", ") || "none"],
        ["Tunable parameters declared", a.parameters.length ? a.parameters.map((p) => `${p.name} = ${p.default} [${valueText(p.min)}, ${valueText(p.max)}]`).join("; ") : "none"],
        ["Skill API", api_ ? `${api_.entry} → ${api_.returns} (${api_.doc})` : na()]]) : el("div", { class: "hint" }, "No source is available.")));
    return el("div", {}, nodes);
}

function provenance(d) {
    const f = d.fields, p = d.protocol;
    const nodes = [];
    nodes.push(sectionBox("Generation provenance and protocol", kvTable([["Provenance class", `${DATA.skill_classes[d.skill_class] || d.skill_class}${d.skill_class_source && d.skill_class_source !== "recorded" ? ` (${d.skill_class_source})` : ""}`],
        ["Origin", d.origin], ["LLM model", d.model], ["Discovery backend", d.backend], ["Search methodology", d.search], ["Knowledge bundle", d.knowledge], ["Discovery run", d.run_id],
        ["Evaluation protocol", d.protocol.label], ["Evaluator version", p.evaluator_version], ["Parameter optimization", d.optimization.label],
        ["Position in the run", d.revision ? `objective ${d.revision.objective}, proposal ${d.revision.proposal}, revision ${d.revision.revision}${d.revision.base ? `, optimized from ${d.revision.base}` : ""}` : null]])));
    nodes.push(sectionBox("Hashes and fingerprints", kvTable([
        ["Source hash (sha256)", d.sha256 ? el("span", { class: "mono" }, d.sha256) : null], ["Source hash check", d.source.hash_verified === null ? na("not checked") : d.source.hash_verified ? "recomputed from the stored source: matches" : el("b", {}, "MISMATCH with the recorded hash")],
        ["Behaviour fingerprint", f.behaviour_fingerprint], ["Code fingerprint (AST)", f.code_fingerprint ? shortHash(f.code_fingerprint, 24) : null]])));
    nodes.push(sectionBox("Related entries", d.related.length ? el("table", { class: "data compact" }, el("tbody", {}, d.related.map((r) => el("tr", {}, el("td", {}, link(r.id, r.name)), el("td", {}, statusBadge(r.status, DATA.status)), el("td", { class: "hint" }, r.why))))) : el("div", { class: "hint" }, "none")));
    nodes.push(sectionBox("Record completeness", kvTable([["Recorded", f.have.join(", ")], ["Not recorded", f.missing.length ? f.missing.join(", ") : "nothing missing"]])));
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
    if (!x.experiments.length) { box.append(el("div", { class: "msg info" }, "No model on this machine recorded using this skill (matched by source hash in each run's hybrid metadata).")); return; }
    box.append(el("table", { class: "data compact" }, el("thead", {}, el("tr", {}, ["experiment", "seed", "action", "role", "selection when training", "available", "mean run", ""].map((h) => el("th", {}, h)))),
        el("tbody", {}, x.experiments.map((r) => el("tr", {}, el("td", {}, r.name), el("td", {}, r.seed ?? "—"), el("td", { class: "num" }, r.skill.action_index ?? "—"), el("td", {}, r.role),
            el("td", { class: "num" }, r.usage_training ? fmt.pct(r.usage_training.chosen_share, 1) : "no telemetry"), el("td", { class: "num" }, r.usage_training ? fmt.pct(r.usage_training.available_share, 1) : "—"),
            el("td", { class: "num" }, r.usage_training ? fmt.num(r.usage_training.mean_run_length, 2) : "—"), el("td", {}, el("a", { href: `/library.html?id=${encodeURIComponent(r.experiment_id)}` }, "open model")))))));
}

// ---- compare ---------------------------------------------------------------------------------------------------------------------------------------

// The comparison opens in one "Comparison" tab; comparing again replaces its contents.
async function compareSelected() {
    const ids = [...picked];
    const x = docOf("compare") || makeDoc("compare", "compare", "Comparison");
    const d = x.body, my = ++x.seq;
    x.label = `Comparison (${ids.length})`;
    x.pane.setAttribute("aria-label", x.label);
    x.pane.dataset.loaded = "";
    setDocHead(x, `Comparing ${ids.length} skills`, "Read-only comparison of the selected catalogue entries.");
    d.replaceChildren(el("div", { class: "empty" }, "Comparing…"));
    showDoc("compare");
    try {
        const c = await api("skills/compare?ids=" + ids.map(encodeURIComponent).join(","));
        if (my !== x.seq) return;
        setDocHead(x, `Comparing ${c.rows.length} skills`, "Read-only comparison of the selected catalogue entries.");
        const nodes = [];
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
        d.replaceChildren(...nodes);
        x.pane.dataset.loaded = "1";
    } catch (err) { if (my === x.seq) d.replaceChildren(el("div", { class: "msg bad" }, err.message)); }
}

// ---- capability sets (capsets.js) ---------------------------------------------------------------------------------------------------------------------

// What capsets.js needs from this page's dialog and catalogue. A skill linked from a capability set opens in its own page tab.
window.SKM = {
    show: () => modalShow(), close: () => modalClose(), head: (...a) => setModalHead(...a), foot: (...a) => setModalFoot(...a), body: () => $("detail"),
    token: () => ++mseq, current: () => mseq, statuses: () => DATA.status, openSkill: (id) => { modalClose(); openSkill(id); },
    afterSets: () => { renderTabBar(); renderList(); loadArchivedCount(); },
};
let ARCHIVED_COUNT = null;
async function loadArchivedCount() {
    try {
        const [w, c] = await Promise.all([api("workspace/archives"), api("capsets/archived")]);
        ARCHIVED_COUNT = (w.archived_items || 0) + (c.archived_items || 0);
    } catch { ARCHIVED_COUNT = null; }
    renderTabBar();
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

function archivedPanels() {
    WS.archivesPanel($("arch-skills"), { onChange: () => { afterChange(); loadArchivedCount(); } });
    CapSets.archivedPanel($("arch-sets"), () => { afterChange(); loadArchivedCount(); });
}

function setTab(t, keepUrl) {
    t = TAB_ALIAS[t] || t;
    if (!TABS.some(([k]) => k === t)) t = "registered";
    tab = t;
    shown = 100;
    if (!keepUrl && !$("sk-modal").hidden) modalClose();
    renderAll();
    if (t === "sets") CapSets.mount($("sets-list"));
    if (t === "archived") archivedPanels();
}

async function load(openId) {
    DATA = await api("skills");
    ENTRIES = DATA.entries;
    for (const [k] of FILTERS) fillSelect(k, ENTRIES);
    renderView();
    await CapSets.load();
    renderAll();
    if (tab === "sets") CapSets.mount($("sets-list"));
    loadArchivedCount();
    const s = DATA.sources;
    $("server-status").textContent = `${DATA.counts.total} entries · ${DATA.counts.registered} registered · ${DATA.counts.production} production · ${s.runs} discovery runs`;
    for (const x of [...DOCS]) if (x.kind === "skill" && !ENTRIES.some((e) => e.id === x.id)) closeDoc(x.key);     // archived or deleted meanwhile
    const want = openId || (firstLoad ? qs.get("id") : null);          // a deep link opens its tab once; refreshes after a change must not reopen it
    const wantSet = firstLoad ? qs.get("set") : null;
    firstLoad = false;
    if (want && ENTRIES.some((e) => e.id === want)) {
        const e = ENTRIES.find((x) => x.id === want);
        if (!ENTRY_TABS.has(tab) || tabOf(e) !== tab) setTab(tabOf(e), true);       // the catalogue behind the tab shows the entry's own section
        openSkill(want);
    } else if (wantSet && CapSets.byId(wantSet)) {
        setTab("sets", true);
        CapSets.open(wantSet);
    }
}

$("m-hide").addEventListener("click", () => hideSelected(false));
$("m-unhide").addEventListener("click", () => hideSelected(true));
for (const id of ["f-search", ...FILTERS.map(([k]) => "f-" + k), "f-sort", "f-duplicates", "f-age", "f-protected", "f-hidden"]) $(id).addEventListener("input", () => { shown = 100; renderList(); renderAdvancedSummary(); });
$("clear-filters").addEventListener("click", () => { for (const [k] of FILTERS) $("f-" + k).value = ""; $("f-search").value = ""; $("f-sort").value = "default"; $("f-duplicates").checked = false; $("f-age").value = ""; $("f-protected").value = ""; statusOn.clear(); shown = 100; renderAll(); });
$("manage-toggle").addEventListener("click", () => setManage(!manage));
$("m-select-shown").addEventListener("click", () => { for (const e of filtered()) managed.add(e.id); renderList(); renderManageBar(); });
$("m-select-failed").addEventListener("click", () => { for (const e of filtered()) if (FAILED_STATUSES.has(e.status)) managed.add(e.id); renderList(); renderManageBar(); });
$("m-select-none").addEventListener("click", () => { managed.clear(); renderList(); renderManageBar(); });
$("m-clear").addEventListener("click", () => { managed.clear(); renderList(); renderManageBar(); });
$("m-archive").addEventListener("click", () => WS.preview("archive", { ids: [...managed] }, { onDone: afterChange }));
$("m-delete").addEventListener("click", () => WS.preview("delete", { ids: [...managed] }, { onDone: afterChange }));
$("compare-selected").addEventListener("click", compareSelected);
$("import-btn").addEventListener("click", () => $("import-file").click());
$("import-file").addEventListener("change", (ev) => { if (ev.target.files[0]) importFile(ev.target.files[0]); ev.target.value = ""; });
if (qs.get("q")) $("f-search").value = qs.get("q");
tab = TAB_ALIAS[qs.get("tab")] || (TABS.some(([k]) => k === qs.get("tab")) ? qs.get("tab") : "registered");
renderDocTabs();
load().then(() => {
    if (qs.get("manage") === "1") setManage(true);
    if (tab === "archived") archivedPanels();
}).catch((err) => { $("list").replaceChildren(el("div", { class: "msg bad" }, `Could not load the skill catalogue: ${err.message}`)); });
