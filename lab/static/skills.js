// SkillForge Lab Library: the Skills collection. A read-only catalogue of skill discovery artifacts (lab/skills.py, /api/skills).
// Text from discovery artifacts and imported packages is untrusted: it is only ever inserted with el()/textContent. No skill is executed here.

let DATA = null, ENTRIES = [];
let picked = [], tab = "sets", shown = 100;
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
// The six catalogue categories, in this order. Entries (skills and attempts) sort into registered, candidates and failed by what they are; capability sets and archived items have their own panels.
const TABS = [["libraries", "Libraries"], ["sets", "Capability Sets"], ["registered", "Registered Capabilities"], ["candidates", "Discovery Candidates"], ["failed", "Failed Attempts"], ["archived", "Archived"]];
const ENTRY_TABS = new Set(["registered", "candidates", "failed"]);
const TAB_ALIAS = { catalogue: "registered", manifests: "sets" };                       // links and bookmarks from before the tabs were reorganized
const FAILED_STATUS = new Set(["rejected", "invalid", "duplicate"]);
const tabOf = (e) => (e.registered || e.kind === "library" ? "registered" : FAILED_STATUS.has(e.status) ? "failed" : "candidates");
const TAB_TITLE = { libraries: "Libraries", registered: "Registered capabilities", candidates: "Discovery candidates", failed: "Failed attempts", sets: "Capability sets", archived: "Archived" };
// what each category holds: shown in an information tooltip beside the result count, not as a heading or paragraph
const TAB_INFO = {
    libraries: "Capability libraries: each holds registered capability versions and the capability sets frozen from them. Select one for its capabilities, sets and management; create sets and combine, import or create libraries with Create capability set and Library actions.",
    sets: "Frozen collections of exact skill versions that Hybrid models train with. Names and descriptions are optional labels kept beside the set; the set itself, its hash and its action order never change. A different composition is a new set (Create capability set).",
    registered: "Capabilities that a discovery library accepted and recorded.",
    candidates: "Attempts that passed screening or were accepted but are not registered.",
    failed: "Rejected, invalid and duplicate candidates.",
    archived: "Skills and capability sets moved out of the active workspace. Their files are kept and can be restored.",
};
const TAB_EMPTY = {
    registered: "No registered capability is in the libraries found here. A capability is registered when a discovery library accepts and records it.",
    candidates: "No discovery candidate is waiting: candidates are attempts that passed screening or were accepted but are not registered.",
    failed: "No failed attempt is recorded: rejected, invalid and duplicate candidates appear here.",
};
const FILTER_LABEL = { capability_kind: "capability type", origin: "origin", environment: "environment", skill_class: "provenance", objective: "objective", situation: "situation", run: "run", model: "model", backend: "backend",
                       search_method: "methodology", protocol: "protocol", optimization: "optimization", version: "version" };

const na = (t = "not recorded") => el("span", { class: "na" }, t);
const line = (...c) => el("div", {}, ...c);
const link = (id, text) => el("a", { href: `/skills.html?id=${encodeURIComponent(id)}`, onclick: (ev) => { ev.preventDefault(); gotoSkill(id); } }, text);

// ---- card vocabulary -------------------------------------------------------------------------------------------------------------------------------

// Colour group of a card: registered, discovery candidate, reference/diagnostic, failed attempt, duplicate or unclassified.
const STATUS_GROUP = { registered_production: "registered", registered_other: "registered", accepted_unregistered: "candidate", screened: "candidate", predictive_dev: "candidate", imported_unverified: "candidate",
                       diagnostic: "reference", human_reference: "reference", rejected: "failed", invalid: "failed", duplicate: "other", unclassified: "other" };
const FAILED_STATUSES = new Set(["rejected", "invalid"]);
const groupOf = (e) => STATUS_GROUP[e.status] || "other";
const KIND_LABEL = { reactive: "Reactive", predictive: "Predictive" };
const kindLabel = (e) => KIND_LABEL[e.capability_kind] || (e.capability_kind ? String(e.capability_kind) : "Type not recorded");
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
            onclick: () => { statusOn.has(k) ? statusOn.delete(k) : statusOn.add(k); shown = 100; renderAll(); syncUrl(); } }, `${s.label} (${s.count})`)));
}

// ---- compact rows: one selectable row per entry --------------------------------------------------------------------------------------------------------
// A click on the row shows its details on the right. The checkbox is separate: it picks the entry for comparison (or, in manage mode, for archiving and deletion).

// "7/10 met": the evaluation requirements of an entry as a coloured pill (green: all met, amber: some, red: none)
function reqPill(e) {
    const r = e.requirements;
    if (!r || !r.total) return el("span", { class: "req-pill req-none", title: "no requirement summary is recorded for this entry" }, "no requirements recorded");
    const cls = r.met === r.total ? "req-all" : r.met === 0 ? "req-zero" : "req-part";
    return el("span", { class: `req-pill ${cls}`, title: `${r.met} of ${r.total} evaluation requirements met${e.failed_requirements?.length ? "\nnot met: " + e.failed_requirements.join(", ") : ""}` }, `${r.met}/${r.total} met`);
}

// the discovery run (its date and short id) and the candidate's own id: told apart when names and versions are identical
function runText(e) {
    const m = e.run_id ? /^(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)(\d\d)(?:-(\w+))?/.exec(String(e.run_id)) : null;
    const run = !e.run_id ? null : m ? `run ${m[1]}-${m[2]}-${m[3]} ${m[4]}:${m[5]}${m[7] ? " \u00b7 " + m[7] : ""}` : `run ${e.run_id}`;
    const cand = String(e.id).startsWith("cand:") ? `candidate ${String(e.id).split(":").pop()}` : null;
    return [run, cand].filter(Boolean).join(" \u00b7 ");
}

function skillRow(e) {
    const w = manage && INV ? INV[e.id] : null;
    const cb = manage
        ? el("input", { type: "checkbox", class: "ws-pick", checked: managed.has(e.id), "aria-label": `select ${e.name} for archiving or deletion` })
        : el("input", { type: "checkbox", class: "cmp-pick", checked: picked.includes(e.id), "aria-label": `select ${e.name} for comparison`, title: "select for comparison" });
    const req = e.requirements;
    const meta = [kindLabel(e), originLabel(e), strategicObjective(e), e.last_stage && `stage ${e.last_stage}`].filter(Boolean).join(" \u00b7 ");
    const open = isOpen(e.id);
    const node = el("div", { class: `lib-item sk-row g-${groupOf(e)}${open ? " sel" : ""}${manage && managed.has(e.id) ? " is-selected" : ""}${w ? (w.protected ? " is-protected" : " is-removable") : ""}${e.hidden ? " is-hidden" : ""}`,
        tabindex: 0, role: "button", "data-id": e.id, "aria-current": open ? "true" : "false", "aria-label": `${e.name}: show details`, title: [e.description, e.failed_requirements?.length ? `not met: ${e.failed_requirements.join(", ")}` : ""].filter(Boolean).join("\n") },
        cb,
        el("div", { class: "sk-rmain" },
            el("div", { class: "sk-name" },
                window.SkillForgeIcons ? window.SkillForgeIcons.createIconBadge(e, { className: "sk-ico-sm", size: 15 }) : null,
                el("b", { title: e.name }, e.name), e.version ? el("span", { class: "tag sk-ver" }, `v${e.version}`) : null),
            el("div", { class: "sk-rmeta", title: meta }, meta),
            runText(e) ? el("div", { class: "sk-rmeta sk-run", title: `${e.run_id || ""}\n${e.id}` }, runText(e)) : null,
            el("div", { class: "sk-badges" }, statusBadge(e.status, DATA.status), reqPill(e),
                e.problems.length ? el("span", { class: "badge stopped", title: e.problems.join("; ") }, "incomplete") : null,
                e.hidden ? el("span", { class: "badge stopped", title: "hidden from the active workspace; its files are untouched" }, "hidden") : null,
                w && w.protected ? el("span", { class: "badge protected", title: w.reasons.slice(0, 6).map(WS.reasonText).join("\n") }, `protected: ${w.reasons[0].label}`) : null,
                w && !w.protected ? el("span", { class: "badge done", title: "no dependency found; it can be archived or deleted" }, "removable") : null,
                w ? el("span", { class: "hint" }, `${WS.size(w.bytes)} \u00b7 ${WS.age(w.created)} old`) : null)));
    cb.addEventListener("click", (ev) => ev.stopPropagation());
    cb.addEventListener("change", () => {
        if (manage) { cb.checked ? managed.add(e.id) : managed.delete(e.id); node.classList.toggle("is-selected", cb.checked); renderManageBar(); return; }
        picked = cb.checked ? [...picked, e.id].slice(0, 6) : picked.filter((x) => x !== e.id); renderCompareButton(); saveState();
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
    const box = $("list"), y = box.scrollTop;                // the list keeps its scroll position when it is redrawn
    paintList();
    box.scrollTop = y;
}

function paintList() {
    if (!ENTRY_TABS.has(tab)) return;
    const rows = filtered();
    const inTab = ENTRIES.filter((e) => tabOf(e) === tab).length;
    $("count").textContent = `${rows.length} of ${inTab}`;
    const box = $("list");
    if (!ENTRIES.length) {
        box.replaceChildren(emptyState("No skills yet", "Discovery runs write their candidates and accepted skills here: registered capabilities, discovery candidates and failed attempts each get a category. You can also import a skill package; it stays unverified until it is evaluated here."));
        return;
    }
    if (!inTab) { box.replaceChildren(emptyState(TAB_EMPTY[tab])); return; }
    if (!rows.length) { box.replaceChildren(el("div", { class: "empty sk-full" }, "No skills match these filters.")); return; }
    const noProd = tab === "registered" && DATA.counts.production === 0;
    const problems = DATA.problems.length ? el("details", { class: "advanced sk-full" }, el("summary", {}, `${DATA.problems.length} artifact(s) could not be read completely`), el("pre", { class: "log" }, DATA.problems.join("\n"))) : null;
    box.replaceChildren(...(problems ? [problems] : []), ...(noProd ? [el("div", { class: "msg info sk-full" }, "No registered production skill exists in the libraries found here. The skills below are registered but are not production skills.")] : []),
        ...rows.slice(0, shown).map(skillRow),
        ...(rows.length > shown ? [el("button", { class: "small sk-full", type: "button", onclick: () => { shown += 200; renderList(); } }, `Show ${Math.min(200, rows.length - shown)} more (${rows.length - shown} not shown)`)] : []));
}

function renderCompareButton() {
    const b = $("compare-selected");
    b.textContent = `Compare selected (${picked.length})`;
    b.disabled = picked.length < 2;
    saveState();
    refreshDocActions();                        // the comparison buttons of open skill tabs follow the selection
}

function renderAdvancedSummary() {
    const active = FILTERS.filter(([k]) => ADVANCED.includes(k) && $("f-" + k).value).length;
    $("adv-summary").textContent = active ? `Advanced filters (${active} active)` : "Advanced filters";
}

function renderTabBar() {
    const n = { registered: 0, candidates: 0, failed: 0 };
    for (const e of ENTRIES) if (!e.hidden) n[tabOf(e)]++;
    const counts = { ...n, libraries: Libs.count(), sets: CapSets.isLoaded() ? CapSets.sets().length : null, archived: ARCHIVED_COUNT };
    // one Catalogue help icon beside the heading explains every category (renderCatalogueHelp); the pills carry only their label and count
    $("tabs").replaceChildren(...TABS.map(([k, label]) => el("button", { class: `small chip-btn${tab === k ? " on" : ""}`, type: "button", role: "tab", "data-tab": k, "aria-selected": String(tab === k),
        onclick: () => { setTab(k); } }, counts[k] === null || counts[k] === undefined ? label : `${label} (${counts[k]})`)));
}

function renderCatalogueHelp() {
    $("catalogue-help").replaceChildren(helpTip("the catalogue categories", el("span", {}, ...TABS.flatMap(([k], i) => [i ? el("br") : null, el("b", {}, TAB_TITLE[k]), `: ${TAB_INFO[k]}`]))));
}

const PICK_NOUN = { libraries: "library", sets: "capability set", registered: "registered capability", candidates: "discovery candidate", failed: "failed attempt" };

function renderChrome() {
    const entryTab = ENTRY_TABS.has(tab);
    $("catalogue").hidden = !entryTab;
    $("list").hidden = !entryTab;
    $("libs-list").hidden = tab !== "libraries";
    $("sets-list").hidden = tab !== "sets";
    $("archive-list").hidden = tab !== "archived";
    $("sk-ms").classList.toggle("no-detail", tab === "archived");       // the archive is a wide table: no details beside it
    $("count").parentElement.hidden = !entryTab;           // capability sets show their own count above their grid (capsets.js); the archive has none
    if (PICK_NOUN[tab]) $("sk-empty-title").textContent = `Select a ${PICK_NOUN[tab]}`;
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

// ---- the detail panel (skills.html #sk-detail) ---------------------------------------------------------------------------------------------------------
// One view at a time: a skill, a capability set (capsets.js, through window.SKM) or the comparison. Choosing another entry replaces it; the list on the left
// is never rebuilt by that, so its filters, checkboxes and scroll position stay. Narrow screens show the list or the details (data-view); Back to list returns.

const DET = { kind: null, id: null, key: null, label: "", d: null, section: "overview", seq: 0,
    pane: $("sk-detail"), title: $("sk-m-title"), sub: $("sk-m-sub"), actions: $("sk-m-foot"), tabs: $("sk-m-tabs"), body: $("detail") };
const isOpen = (id) => DET.kind === "skill" && DET.id === id;
const skillLabel = (x) => `${x.name || x.id}${x.version ? ` v${x.version}` : ""}`;
const STACK_PX = 960;                                    // the container width below which the list and the details take turns (style.css)
const STORE_KEY = "sf.skills.view";
const lastSel = {};                                      // the entry last shown in each category (sets, registered, candidates, failed): switching categories brings it back
const scrolls = {};                                      // scrollTop of the results list, per category
let pageY = 0, prevSel = null, saveTimer = null;

// the independently scrolling results of the current category
function scroller() { return tab === "sets" ? document.getElementById("cs-grid") : tab === "libraries" ? document.getElementById("lib-grid") : ENTRY_TABS.has(tab) ? $("list") : null; }
function rememberScroll() { const s = scroller(); if (s) scrolls[tab] = s.scrollTop; }
function restoreScroll() { const s = scroller(); if (s) s.scrollTop = scrolls[tab] || 0; }
const isStacked = () => document.querySelector("main.sk-page").clientWidth < STACK_PX;

function setView(v) {
    const ms = $("sk-ms");
    if (ms.dataset.view === v) return;
    const narrow = isStacked();
    if (v === "detail" && narrow) { rememberScroll(); pageY = window.scrollY; }
    ms.dataset.view = v;
    if (!narrow) return;
    if (v === "detail") window.scrollTo(0, 0); else { restoreScroll(); window.scrollTo(0, pageY); }
}

function showPane(quiet) {
    DET.pane.hidden = false;
    $("sk-empty").hidden = true;
    $("sk-ms").classList.toggle("view-full", DET.kind === "view");        // a dedicated view (Create capability set, Combine libraries…) takes the whole area
    if (!quiet) setView("detail");
}

function clearDetail() {
    DET.seq++;                                 // a reply still on its way finds no view
    DET.kind = DET.id = DET.key = null;
    DET.d = null;
    DET.pane.hidden = true;
    delete DET.pane.dataset.doc;
    delete DET.pane.dataset.loaded;
    $("sk-empty").hidden = false;
    CapSets.closed();
    Libs.closed();
    markOpen();
    setView("list");
    syncUrl();
}

function setDocHead(x, title, sub, ...badges) {
    const titleNode = title instanceof Node ? title : document.createTextNode(String(title ?? ""));
    x.title.replaceChildren(titleNode, ...badges.filter(Boolean).flatMap((b) => [" ", b]));
    x.sub.textContent = sub || "";
}

function titleWithIcon(entry, fallbackText) {
    const name = (entry && entry.name) || fallbackText || "";
    if (!entry || !window.SkillForgeIcons) return name;
    return el("span", { class: "sk-title-ico-wrap" },
        window.SkillForgeIcons.createIconBadge(entry, { className: "sk-ico-lg", size: 22 }),
        el("span", {}, name));
}

// the row of the entry shown on the right is highlighted (capsets.js marks its own rows)
function markOpen() {
    for (const c of document.querySelectorAll("#list .lib-item")) { const on = isOpen(c.dataset.id); c.classList.toggle("sel", on); c.setAttribute("aria-current", String(on)); }
}

// ?tab=, ?q=, ?id= (skill) and ?set= (capability set) always describe the view, so a reload or a copied link returns to it
function syncUrl() {
    const p = new URLSearchParams(location.search);
    p.delete("id"); p.delete("set"); p.delete("lib"); p.delete("view"); p.delete("library");
    p.set("tab", tab);
    const q = $("f-search").value.trim();
    q ? p.set("q", q) : p.delete("q");
    if (DET.kind === "skill") p.set("id", DET.id); else if (DET.kind === "set") p.set("set", DET.id);
    else if (DET.kind === "library") p.set("lib", DET.id); else if (DET.kind === "view") p.set("view", DET.id);
    history.replaceState(null, "", `${location.pathname}?${p}`);
    saveState();
}

// ---- state kept for the browser session: category, search, filters, comparison picks, the open entry and the scroll positions ------------------------------------

function readState() { try { return JSON.parse(sessionStorage.getItem(STORE_KEY) || "null"); } catch { return null; } }
function saveNow() {
    if (!DATA) return;
    rememberScroll();
    try {
        sessionStorage.setItem(STORE_KEY, JSON.stringify({ tab, search: $("f-search").value, filters: Object.fromEntries(FILTERS.map(([k]) => [k, $("f-" + k).value])), sort: $("f-sort").value,
            status: [...statusOn], dups: $("f-duplicates").checked, hidden: $("f-hidden").checked, picked, section: DET.section,
            sel: DET.kind === "skill" || DET.kind === "set" || DET.kind === "library" ? { kind: DET.kind, id: DET.id } : null, scrolls, lastSel, sets: CapSets.getState() }));
    } catch { /* storage unavailable: the view is simply not remembered */ }
}
function saveState() { clearTimeout(saveTimer); saveTimer = setTimeout(saveNow, 150); }
window.addEventListener("pagehide", saveNow);

function applyState(st) {
    $("f-search").value = st.search || "";
    for (const [k] of FILTERS) { const sel = $("f-" + k), v = st.filters?.[k]; if (v && [...sel.options].some((o) => o.value === v)) sel.value = v; }
    if ([...$("f-sort").options].some((o) => o.value === st.sort)) $("f-sort").value = st.sort;
    for (const s of st.status || []) if (DATA.status[s]) statusOn.add(s);
    $("f-duplicates").checked = !!st.dups;
    $("f-hidden").checked = !!st.hidden;
    picked = (st.picked || []).filter((id) => ENTRIES.some((e) => e.id === id)).slice(0, 6);
    if (st.section && DETAIL_TABS.some(([k]) => k === st.section)) DET.section = st.section;
    Object.assign(scrolls, st.scrolls || {});
    Object.assign(lastSel, st.lastSel || {});
    CapSets.setState(st.sets);
}

// ---- the comparison --------------------------------------------------------------------------------------------------------------------------------------

function enterCompare() {
    if (DET.kind === "skill" || DET.kind === "set") prevSel = { kind: DET.kind, id: DET.id };
    DET.seq++;
    DET.kind = "compare"; DET.id = DET.key = "compare"; DET.d = null;
    DET.tabs.replaceChildren();
    DET.tabs.hidden = true;
    DET.pane.dataset.doc = "compare";
    DET.pane.dataset.loaded = "";
    DET.actions.replaceChildren(el("button", { class: "small", type: "button", id: "cmp-close", onclick: closeCompare }, "Close comparison"));
    CapSets.closed();
    Libs.closed();
    markOpen();
    showPane();
    syncUrl();
}

function closeCompare() {
    const p = prevSel;
    prevSel = null;
    if (p && p.kind === "skill" && ENTRIES.some((e) => e.id === p.id)) openSkill(p.id);
    else if (p && p.kind === "set" && CapSets.byId(p.id)) CapSets.open(p.id);
    else clearDetail();
}

$("sk-back").addEventListener("click", () => setView("list"));

// ---- one skill -------------------------------------------------------------------------------------------------------------------------------------

// A link inside the details: show the skill and, when it belongs to another category, switch the list to that category so the highlighted row, the details and the URL agree.
function gotoSkill(id) {
    const e = ENTRIES.find((x) => x.id === id);
    if (e && tab !== tabOf(e)) setTab(tabOf(e), true);
    openSkill(id);
}

// Switching category shows that category's last selected entry, or the empty prompt when there is none (or it is gone).
function restoreSelection(t) {
    const id = lastSel[t];
    if (t === "libraries" && id && Libs.byKey(id)) { if (!(DET.kind === "library" && DET.id === id)) Libs.open(id, undefined, true); return; }
    if (t === "sets" && id && CapSets.byId(id)) { if (!(DET.kind === "set" && DET.id === id)) CapSets.open(id, undefined, true); return; }
    if (t !== "sets" && t !== "libraries" && t !== "archived" && id && ENTRIES.some((e) => e.id === id)) { openSkill(id, { quiet: true }); return; }
    if (DET.kind) clearDetail();
}

// Shows the skill in the detail panel. quiet: on a narrow screen stay on the list (a selection restored after a reload).
function openSkill(id, opts = {}) {
    const key = "skill:" + id;
    if (DET.key !== key) {
        const e = ENTRIES.find((x) => x.id === id);
        DET.seq++;
        DET.kind = "skill"; DET.id = id; DET.key = key; DET.d = null; DET.label = e ? skillLabel(e) : id;
        DET.pane.dataset.doc = key;
        DET.pane.dataset.loaded = "";
        CapSets.closed();
        Libs.closed();
        if (e) lastSel[tabOf(e)] = id;
        $("detail-panel").scrollTop = 0;
        loadSkill(DET, e);
    }
    showPane(opts.quiet);
    markOpen();
    syncUrl();
}

async function loadSkill(x, e) {
    setDocHead(x, titleWithIcon(e, x.id), e ? e.reasons.join(" · ") : "", e ? statusBadge(e.status, DATA.status) : null, e ? el("span", { class: "tag" }, originLabel(e)) : null);
    x.actions.replaceChildren();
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
    setDocHead(x, titleWithIcon(d, d.id), d.reasons.join(" · "), statusBadge(d.status, DATA.status), el("span", { class: "tag" }, DATA.skill_classes[d.skill_class] || d.skill_class), d.version ? el("span", { class: "tag" }, `v${d.version}`) : null);
    x.label = skillLabel(d);
    x.pane.setAttribute("aria-label", x.label);
    renderSections(x);
    renderSkillActions(x);
    loadSection(x);
}

function renderSections(x) {
    x.tabs.hidden = false;
    x.tabs.replaceChildren(...DETAIL_TABS.map(([k, label]) => el("button", { class: `small chip-btn${x.section === k ? " on" : ""}`, type: "button", role: "tab", "aria-selected": String(x.section === k), "data-tab": k,
        onclick: () => {
            x.section = k;
            saveState();
            for (const b of x.tabs.children) { const on = b.dataset.tab === k; b.classList.toggle("on", on); b.setAttribute("aria-selected", String(on)); }
            if (x.d) loadSection(x, true);
        } }, label)));
}

// The management controls of one skill tab. Archive and delete open the workspace preview dialog, which asks for confirmation before anything changes.
function renderSkillActions(x) {
    const d = x.d, w = manage && INV ? INV[d.id] : null, inCompare = picked.includes(d.id);
    x.actions.replaceChildren(...[
        w ? el("button", { class: "small", type: "button", onclick: () => WS.preview("archive", { ids: [d.id] }, { onDone: () => { clearDetail(); afterChange(); } }) }, "Archive…") : null,
        w ? el("button", { class: "small danger", type: "button", onclick: () => WS.preview("delete", { ids: [d.id] }, { onDone: () => { clearDetail(); afterChange(); } }) }, "Permanent delete…") : null,
        el("button", { class: "small", type: "button", title: "add this skill to the comparison (up to 6)", onclick: () => {
            picked = picked.includes(d.id) ? picked.filter((v) => v !== d.id) : [...picked, d.id].slice(0, 6);
            renderList(); renderCompareButton();
        } }, inCompare ? "Remove from comparison" : "Add to comparison"),
        picked.length >= 2 ? el("button", { class: "small", type: "button", onclick: compareSelected }, `Compare selected (${picked.length})`) : null,
        ...registeredLinks(d),
        el("a", { class: "btn small", href: `/api/skills/export?id=${encodeURIComponent(d.id)}`, title: "download this skill as a package (.zip)" }, "Export skill package")].filter(Boolean));
}

// a registered capability: Evaluate (opens Evaluation with it selected) and its library's details
function registeredLinks(d) {
    const m = d.registered ? /^lib:(.+):([^:]+):v(\d+)$/.exec(d.id || "") : null;
    if (!m) return [];
    const lib = Libs.byKey(m[1]);
    return [el("a", { class: "btn small", id: "evaluate-skill", href: CAP.evalUrl(m[1], m[2], m[3]), title: "Open Evaluation with this capability version selected; nothing is queued" }, "Evaluate"),
        lib ? el("a", { class: "btn small", href: CAP.libUrl(m[1]), title: "Show this capability's library", onclick: (ev) => { ev.preventDefault(); SKM.openLibrary(m[1]); } }, "Open library") : null].filter(Boolean);
}

function refreshDocActions() {
    if (DET.kind === "skill" && DET.d) renderSkillActions(DET);
}

async function loadSection(x, chosen) {
    const d = x.d, body = x.body, my = ++x.seq, section = x.section;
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
    nodes.push(sectionBox("Registration", kvTable([["Registered", d.registered ? `yes: library ${d.library}${String(d.library).startsWith("capabilities/") ? " (bundled, read-only)" : ""}, ${d.skill_id} v${d.version}` : "no"], ["Production eligible", d.production_eligible ? "yes (accepted, LLM-discovered through the registered provider)" : "no"],
        ["Capability sets holding it", d.manifests.length ? el("div", {}, d.manifests.map((m) => { const cs = CapSets.byId(m.manifest_hash);
            return el("div", {}, cs ? el("a", { href: `/skills.html?set=${encodeURIComponent(cs.id)}`, onclick: (ev) => { ev.preventDefault(); setTab("sets", true); CapSets.open(cs.id); } }, cs.name)
                : el("span", { class: "mono" }, shortHash(m.manifest_hash, 14)), ` (${m.production ? "production" : "non-production"})`); })) : "none"]]),
        d.registered ? null : el("div", { class: "hint" }, "Registration is a separate step performed by the discovery library after acceptance (python -m skillforge.discovery); an unregistered candidate cannot be registered, approved or edited here.")));
    const refine = d.registered ? Libs.refineBox(d) : null;           // queue the library's own refine job: it evaluates a candidate and registers it only if accepted
    if (refine) nodes.push(refine);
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
                try {
                    const m = await api(`skills/prompt?id=${encodeURIComponent(d.id)}&index=${x.index}`);
                    const items = m.messages.map((mm) => el("details", { open: "" }, el("summary", {}, `${mm.role} (${fmt.int(mm.chars)} characters)`), el("pre", { class: "log" }, mm.content)));
                    if (m.schema) items.push(el("details", {}, el("summary", {}, `Structured output schema${m.schema_sha256 ? ` (sha256 ${String(m.schema_sha256).slice(0, 12)})` : ""}`), el("pre", { class: "log" }, JSON.stringify(m.schema, null, 2))));
                    pr.replaceChildren(...items);
                }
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
    const x = DET;
    enterCompare();
    const d = x.body, my = ++x.seq;
    x.label = `Comparison (${ids.length})`;
    x.pane.setAttribute("aria-label", x.label);
    x.pane.dataset.loaded = "";
    setDocHead(x, `Comparing ${ids.length} skills`, "Read-only comparison of the selected catalogue entries.");
    d.replaceChildren(el("div", { class: "empty" }, "Comparing…"));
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

// What capsets.js needs from this page: the detail panel and the catalogue. A skill linked from a capability set opens in the same panel.
window.SKM = {
    // kind: "set" (capsets.js), "library" or "view" (libraries.js)
    show: (id, quiet, kind = "set") => {
        if (kind === "set") lastSel.sets = id; else if (kind === "library") lastSel.libraries = id;
        if (kind !== "set") CapSets.closed();
        if (kind === "set") Libs.closed();
        $("detail-panel").scrollTop = 0; DET.kind = kind; DET.id = id; DET.key = `${kind}:${id}`; DET.d = null; DET.pane.dataset.doc = DET.key; DET.pane.dataset.loaded = ""; showPane(quiet); syncUrl();
    },
    close: () => clearDetail(), closeView: () => { clearDetail(); restoreSelection(tab); },
    openSet: (id) => { setTab("sets", true); CapSets.open(id); },
    openLibrary: (key, section) => { setTab("libraries", true); Libs.open(key, section); }, head: (...a) => setDocHead(DET, ...a), foot: (...a) => DET.actions.replaceChildren(...a.filter(Boolean)), body: () => DET.body,
    token: () => ++DET.seq, current: () => DET.seq, statuses: () => DATA.status, openSkill: (id) => gotoSkill(id), loaded: () => { DET.pane.dataset.loaded = "1"; },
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

function setTab(t, noRestore) {
    t = TAB_ALIAS[t] || t;
    if (!TABS.some(([k]) => k === t)) t = "sets";
    rememberScroll();
    tab = t;
    shown = 100;
    renderAll();
    if (t === "sets") CapSets.mount($("sets-list"));
    if (t === "libraries") Libs.mount($("libs-list"));
    if (t === "archived") archivedPanels();
    restoreScroll();
    if (!noRestore) restoreSelection(t);
    syncUrl();
}

async function load(openId) {
    DATA = await api("skills");
    ENTRIES = DATA.entries;
    for (const [k] of FILTERS) fillSelect(k, ENTRIES);
    if (firstLoad) { if (RESTORE) applyState(RESTORE); if (qs.get("q")) $("f-search").value = qs.get("q"); }
    renderView();
    await Promise.all([CapSets.load(), Libs.load()]);
    if (DET.kind === "set" && !CapSets.byId(DET.id)) clearDetail();
    renderAll();
    if (tab === "sets") CapSets.mount($("sets-list"));
    if (tab === "libraries") Libs.mount($("libs-list"));
    loadArchivedCount();
    const s = DATA.sources;
    $("server-status").textContent = `${DATA.counts.total} entries · ${DATA.counts.registered} registered · ${DATA.counts.production} production · ${s.runs} discovery runs`;
    if (DET.kind === "skill" && !ENTRIES.some((e) => e.id === DET.id)) clearDetail();              // archived or deleted meanwhile
    const want = openId || (firstLoad ? qs.get("id") : null);          // a deep link opens its entry once; refreshes after a change must not reopen it
    const wantSet = firstLoad ? qs.get("set") : null;
    const wantLib = firstLoad ? qs.get("lib") : null, wantView = firstLoad ? qs.get("view") : null;
    const restored = firstLoad && !want && !wantSet && !wantLib && !wantView && RESTORE ? RESTORE.sel : null;       // the entry that was open before a reload or a visit to another page
    firstLoad = false;
    if (want && ENTRIES.some((e) => e.id === want)) {
        const e = ENTRIES.find((x) => x.id === want);
        if (!ENTRY_TABS.has(tab) || tabOf(e) !== tab) setTab(tabOf(e), true);       // the list beside the details shows the entry's own category
        openSkill(want);
    } else if (wantSet && CapSets.byId(wantSet)) {
        setTab("sets", true);
        CapSets.open(wantSet);
    } else if (wantView && Libs.hasView(wantView)) {                  // ?view=create|combine|fresh|import|references (&library=<library> prefills)
        Libs.openView(wantView, { library: qs.get("library") || "" });
    } else if (wantLib && Libs.byKey(wantLib)) {
        setTab("libraries", true);
        Libs.open(wantLib, qs.get("section") || undefined);
    } else if (restored?.kind === "library" && Libs.byKey(restored.id)) Libs.open(restored.id, undefined, true);
    else if (restored?.kind === "skill" && ENTRIES.some((e) => e.id === restored.id)) openSkill(restored.id, { quiet: true });
    else if (restored?.kind === "set" && CapSets.byId(restored.id)) CapSets.open(restored.id, undefined, true);
    restoreScroll();
}

$("m-hide").addEventListener("click", () => hideSelected(false));
$("m-unhide").addEventListener("click", () => hideSelected(true));
for (const id of ["f-search", ...FILTERS.map(([k]) => "f-" + k), "f-sort", "f-duplicates", "f-age", "f-protected", "f-hidden"]) $(id).addEventListener("input", () => { shown = 100; renderList(); $("list").scrollTop = 0; scrolls[tab] = 0; renderAdvancedSummary(); syncUrl(); });
$("clear-filters").addEventListener("click", () => { for (const [k] of FILTERS) $("f-" + k).value = ""; $("f-search").value = ""; $("f-sort").value = "default"; $("f-duplicates").checked = false; $("f-age").value = ""; $("f-protected").value = ""; statusOn.clear(); shown = 100; renderAll(); syncUrl(); });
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
// Start. A link (?q=, ?id=, ?set=, ?tab=) decides the view; a visit without one returns to the view kept for this browser session; the default is Capability Sets.
const stored = readState();
const hasLink = qs.has("q") || qs.has("id") || qs.has("set") || qs.has("lib") || qs.has("view");
const sameLink = !!stored && (qs.get("q") || "") === (stored.search || "") && (!qs.get("id") || qs.get("id") === stored.sel?.id) && (!qs.get("set") || qs.get("set") === stored.sel?.id)
    && (!qs.get("lib") || qs.get("lib") === stored.sel?.id) && !qs.has("view");
const RESTORE = stored && (!hasLink || sameLink) ? stored : null;
const urlTab = TAB_ALIAS[qs.get("tab")] || (TABS.some(([k]) => k === qs.get("tab")) ? qs.get("tab") : null);
tab = urlTab || (qs.has("set") ? "sets" : qs.has("lib") ? "libraries" : qs.has("view") ? (RESTORE && TABS.some(([k]) => k === RESTORE.tab) ? RESTORE.tab : "libraries") : hasLink ? "registered" : RESTORE && TABS.some(([k]) => k === RESTORE.tab) ? RESTORE.tab : "sets");
renderCatalogueHelp();
load().then(() => {
    if (qs.get("manage") === "1") setManage(true);
    if (tab === "archived") archivedPanels();
}).catch((err) => { $("list").replaceChildren(el("div", { class: "msg bad" }, `Could not load the skill catalogue: ${err.message}`)); });
